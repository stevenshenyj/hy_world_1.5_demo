"""Two R9700s: contiguous sequence shards, full K/V visibility, one process."""

from copy import deepcopy
from functools import cache, partial
from pathlib import Path
from unittest.mock import patch

import torch
from worldplay_ops import _modulate, enable_fast, finish_block


def heads(x):
    return x.unflatten(-1, (24, 128)).transpose(1, 2)


@cache
def _rope_extension():
    from torch.utils.cpp_extension import load

    return load(
        name="worldplay_rope_gfx1201",
        sources=[str(Path(__file__).with_name("relative_rope.hip"))],
        extra_cuda_cflags=["-O3", "--offload-arch=gfx1201", "-ffp-contract=off"],
    )


def rotate(x, cos, sin):
    if (
        not torch.is_grad_enabled()
        and torch.version.hip
        and x.is_cuda
        and torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]
        == "gfx1201"
    ):
        out = _rope_extension().try_rotate(x, cos, sin)
        if out is not None:
            return out
    return _rotate_eager(x, cos, sin)


def _rotate_eager(x, cos, sin):
    a, b = x.unflatten(-1, (64, 2)).unbind(-1)
    out = torch.empty_like(x)
    out[..., ::2] = a * cos - b * sin
    out[..., 1::2] = a * sin + b * cos
    return out


class SequencePair:
    def __init__(self, net, serial, kv_tail):
        import wan.models.dits.arwan_w_action_w_mem_relative_rope as dit

        if torch.cuda.device_count() != 2 or not all(
            torch.cuda.can_device_access_peer(i, 1 - i) for i in (0, 1)
        ):
            raise RuntimeError("Sequence parallelism requires two peer-connected GPUs")
        self.blocks = (net.blocks, [deepcopy(b).to("cuda:1") for b in net.blocks])
        self.attend = dit.sageattn
        self.compute = [torch.cuda.current_stream(i) for i in (0, 1)]
        self.transfer = [torch.cuda.Stream(device=i) for i in (0, 1)]
        self.serial = serial
        self.kv_tail = kv_tail
        self.buffers = {}

    def join(self):
        for i in (0, 1):
            self.compute[i].wait_stream(self.transfer[i])

    def exchange(self, pair, label):
        # Both source and destination must use their communication streams;
        # PyTorch inserts cross-device dependencies on both for a peer copy.
        if (
            label not in self.buffers
            or self.buffers[label][0].numel() < pair[0].numel()
        ):
            self.buffers[label] = [x.new_empty(x.numel()) for x in pair]
        remote = [
            buf[: x.numel()].view(x.shape)
            for buf, x in zip(self.buffers[label], pair, strict=True)
        ]
        for i in (0, 1):
            self.transfer[i].wait_stream(self.compute[i])
        with (
            torch.profiler.record_function(label),
            torch.cuda.stream(self.transfer[0]),
            torch.cuda.stream(self.transfer[1]),
        ):
            for i in (0, 1):
                remote[1 - i].copy_(pair[i], non_blocking=True)
                # Both sources stay alive on their allocation streams until join().
                # The next exchange waits for both consumers before reusing the buffers.
        if self.serial:
            self.join()
        return remote

    def prepare(self, hidden, text, temb, rotary, views, intrinsics):
        from hyvideo.prope.camera_rope import _prepare_apply_fns_all_dim

        if hidden.shape != (1, temb.size(0) * 880, 3072) or temb.size(0) % 2:
            raise ValueError(f"Cannot split WorldPlay hidden state {hidden.shape}")
        self.conditions = []
        for i in (0, 1):
            with torch.cuda.device(i):
                view = views.to(i)
                k = intrinsics.to(i)
                proj = partial(
                    _prepare_apply_fns_all_dim,
                    head_dim=128,
                    patches_x=40,
                    patches_y=22,
                    image_width=None,
                    image_height=None,
                )
                q_fn, _, out_fn = proj(
                    viewmats=view.chunk(2, 1)[i], Ks=k.chunk(2, 1)[i]
                )
                _, kv_fn, _ = proj(viewmats=view, Ks=k)
                cos, sin = (t[..., ::2].contiguous().to(i) for t in rotary)
                self.conditions.append(
                    (text.to(i), temb.chunk(2)[i].to(i), cos, sin, q_fn, kv_fn, out_fn)
                )
        return [hidden.chunk(2, dim=1)[i].contiguous().to(i) for i in (0, 1)]

    def block(
        self,
        layer,
        hidden_states,
        encoder_hidden_states,
        temb,
        rotary_emb,
        kv_cache,
        is_cache,
        idx,
        viewmats,
        Ks,
        context_frames_list=None,
    ):
        if torch.is_grad_enabled() or idx != layer or context_frames_list is not None:
            raise RuntimeError("Unexpected sequence-parallel block call")
        h = hidden_states
        if layer == 0:
            h = self.prepare(h, encoder_hidden_states, temb, rotary_emb, viewmats, Ks)
        blocks = [side[layer] for side in self.blocks]
        inputs, tables, values, keys, queries = [], [], [], [], []
        for i, b in enumerate(blocks):
            with torch.cuda.device(i):
                table = (b.scale_shift_table + self.conditions[i][1].float()).chunk(
                    6, 1
                )
                tables.append(table)
                x = _modulate(b.norm1, h[i], table[0], table[1])
                inputs.append(x)
                values.append(b.attn1.to_v(x))
        remote_v = self.exchange(values, "SP.P2P.V")
        for i, b in enumerate(blocks):
            with torch.cuda.device(i):
                with torch.profiler.record_function(f"SP.GEMM.K.rank{i}"):
                    key = b.attn1.to_k(inputs[i])
                keys.append(b.attn1.norm_k(key))
        remote_k = self.exchange(keys, "SP.P2P.K")
        for i, b in enumerate(blocks):
            with torch.cuda.device(i):
                with torch.profiler.record_function(f"SP.GEMM.Q.rank{i}"):
                    query = b.attn1.to_q(inputs[i])
                q = heads(b.attn1.norm_q(query))
                _, _, cos, sin, q_fn, _, _ = self.conditions[i]
                rotated = rotate(q, cos.chunk(2, 2)[i], sin.chunk(2, 2)[i])
                queries.append(torch.cat([rotated, q_fn(q)]))
        self.join()
        caches, outputs = [], []
        for i, b in enumerate(blocks):
            with torch.cuda.device(i):
                text, _, cos, sin, _, kv_fn, out_fn = self.conditions[i]
                # Concatenate by global sequence position, never by local rank first.
                key = heads(
                    torch.cat(
                        [keys[0], remote_k[0]] if i == 0 else [remote_k[1], keys[1]],
                        dim=1,
                    )
                )
                value = heads(
                    torch.cat(
                        [values[0], remote_v[0]]
                        if i == 0
                        else [remote_v[1], values[1]],
                        dim=1,
                    )
                )
                if self.kv_tail and is_cache:
                    # Never expose the unwritten tail to history attention.
                    shape = (2, 24, key.size(2) + 3520, 128)
                    buffers = (key.new_empty(shape), value.new_empty(shape))
                    caches.append(buffers)
                    k, v = (buf[:, :, :-3520] for buf in buffers)
                    torch.cat([rotate(key, cos, sin), kv_fn(key)], out=k)
                    torch.cat([value, kv_fn(value)], out=v)
                elif self.kv_tail and isinstance(kv_cache, list):
                    if key.size(2) != 3520:
                        raise ValueError(
                            "WorldPlay cache tail requires one full current chunk"
                        )
                    k, v = kv_cache[i]
                    torch.cat([rotate(key, cos, sin), kv_fn(key)], out=k[:, :, -3520:])
                    torch.cat([value, kv_fn(value)], out=v[:, :, -3520:])
                else:
                    k = torch.cat([rotate(key, cos, sin), kv_fn(key)])
                    v = torch.cat([value, kv_fn(value)])
                    if is_cache:
                        caches.append((k, v))
                    elif isinstance(kv_cache, list):
                        k = torch.cat([kv_cache[i][0], k], dim=2)
                        v = torch.cat([kv_cache[i][1], v], dim=2)
                    elif kv_cache["k"] is not None:
                        raise RuntimeError("Unrecognized history cache")
                if is_cache and layer == 29:
                    # The history forward returns K/V, never the final hidden state.
                    continue
                y = self.attend(queries[i], k, v, tensor_layout="HND", is_causal=False)
                rope, camera = y.chunk(2)
                a = b.attn1
                rope = a.to_out[1](a.to_out[0](rope.transpose(1, 2).flatten(2)))
                camera = a.to_out_prope[0](out_fn(camera).transpose(1, 2).flatten(2))
                outputs.append(
                    finish_block(b, h[i], rope + camera, text, *tables[i][2:])
                )
        if layer == 29 and not is_cache:
            return torch.cat([outputs[0], outputs[1].to(0)], dim=1), {}
        return outputs, caches


def install(stack, net, args):
    strategy = getattr(args, "strategy", "sp")
    if strategy == "sp":
        pair = SequencePair(net, args.serial_comm, args.kv_tail)
    else:
        from strategies import ParallelPair

        pair = ParallelPair(net, args.serial_comm, args.kv_tail, strategy)
    if args.fast:
        for blocks in pair.blocks:
            enable_fast(stack, blocks)
    for idx, block in enumerate(net.blocks):
        stack.enter_context(patch.object(block, "forward", partial(pair.block, idx)))
