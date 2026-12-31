"""Alternative two-rank layouts for the same WorldPlay DiT and temporal window."""

import torch
import torch.nn.functional as F
from sequence import SequencePair, heads, rotate
from worldplay_ops import _modulate, finish_block, gated_residual


def _both(fn):
    values = []
    for i in (0, 1):
        with torch.cuda.device(i):
            values.append(fn(i))
    return values


def _column(linear, x, i):
    return F.linear(x, linear.weight.chunk(2)[i], linear.bias.chunk(2)[i])


def _row(linear, x, i):
    return F.linear(x, linear.weight.chunk(2, dim=1)[i])


def _merge(a, b):
    # AITER returns natural-log LSE. Local softmaxes must be renormalized
    # together over both KV partitions, per query and per head.
    x, lx = a
    y, ly = b
    alpha = (ly - lx).sigmoid().transpose(1, 2).unsqueeze(-1)
    return torch.lerp(x.float(), y.float(), alpha).to(x.dtype).transpose(1, 2)


class ParallelPair(SequencePair):
    def __init__(self, net, serial, kv_tail, strategy):
        super().__init__(net, serial, kv_tail)
        self.strategy = strategy

    def _prepare(self, h, text, temb, rotary, views, intrinsics):
        from hyvideo.prope.camera_rope import _prepare_apply_fns_all_dim

        def prepare_rank(i):
            local = self.strategy == "ring"
            view = views.chunk(2, 1)[i] if local else views
            k = intrinsics.chunk(2, 1)[i] if local else intrinsics
            funcs = _prepare_apply_fns_all_dim(
                head_dim=128,
                viewmats=view.to(i),
                Ks=k.to(i),
                patches_x=40,
                patches_y=22,
                image_width=None,
                image_height=None,
            )
            trig = tuple(
                (v.chunk(2, 2)[i] if local else v)[..., ::2].contiguous().to(i)
                for v in rotary
            )
            times = temb if self.tp else temb.chunk(2)[i]
            return text.to(i), times.to(i), trig, funcs

        self.conditions = _both(prepare_rank)
        return _both(lambda i: (h if self.tp else h.chunk(2, 1)[i]).contiguous().to(i))

    def _sum(self, xs, name):
        remote = self.exchange(xs, name)
        self.join()
        return _both(lambda i: xs[i] + remote[i])

    def _tp_norm(self, pair, norms, label):
        # Q/K RMSNorm uses all 3072 channels, not an independent RMS per 12 heads.
        sums = _both(lambda i: pair[i].float().square().sum(-1, keepdim=True))
        total = self._sum(sums, label)

        def normalize(i):
            inv = torch.rsqrt(total[i] / 3072 + norms[i].eps)
            return (pair[i] * inv).to(pair[i].dtype) * norms[i].weight.chunk(2)[i]

        return _both(normalize)

    def _all_to_all(self, xs, split_dim, concat_dim, label):
        # For two peers the self half stays local; only the other half travels.
        send = _both(lambda i: xs[i].chunk(2, split_dim)[1 - i].contiguous())
        remote = self.exchange(send, label)
        self.join()

        def restore(i):
            own = xs[i].chunk(2, split_dim)[i]
            return torch.cat(
                (own, remote[i]) if i == 0 else (remote[i], own), dim=concat_dim
            )

        return _both(restore)

    def _qkv(self, attns, inputs):
        result = {}
        for letter in ("V", "K", "Q"):

            def project(i, letter=letter):
                a = attns[i]
                linear = getattr(a, "to_" + letter.lower())
                tag = (
                    f"SP.GEMM.{letter}.rank{i}"
                    if letter != "V"
                    else f"SP.Value.rank{i}"
                )
                with torch.profiler.record_function(tag):
                    return (
                        _column(linear, inputs[i], i) if self.tp else linear(inputs[i])
                    )

            pair = _both(project)
            if letter != "V":
                norms = [getattr(a, "norm_" + letter.lower()) for a in attns]
                if self.tp:
                    pair = self._tp_norm(pair, norms, "TP.RMS." + letter)
                else:
                    pair = _both(lambda i, pair=pair, norms=norms: norms[i](pair[i]))
            if self.strategy == "ulysses":
                pair = self._all_to_all(pair, 2, 1, "Ulysses.S2H." + letter)
            result[letter] = pair
        return result

    def _attention_inputs(self, i, parts, cache, rebuild):
        _, _, trig, (q_fn, kv_fn, _) = self.conditions[i]
        q, k, v = (
            parts[name][i].unflatten(-1, (-1, 128)).transpose(1, 2) for name in "QKV"
        )
        q = torch.cat([rotate(q, *trig), q_fn(q)])
        k = torch.cat([rotate(k, *trig), kv_fn(k)])
        v = torch.cat([v, kv_fn(v)])
        tail = 1760 if self.strategy == "ring" else 3520
        history = None
        if rebuild:
            if self.kv_tail:
                shape = (2, k.size(1), k.size(2) + tail, 128)
                history = k.new_empty(shape), v.new_empty(shape)
                history[0][:, :, :-tail].copy_(k)
                history[1][:, :, :-tail].copy_(v)
            else:
                history = k, v
        elif isinstance(cache, list):
            old_k, old_v = cache[i]
            if self.kv_tail:
                old_k[:, :, -tail:].copy_(k)
                old_v[:, :, -tail:].copy_(v)
                k, v = old_k, old_v
            else:
                k, v = torch.cat((old_k, k), 2), torch.cat((old_v, v), 2)
        elif cache["k"] is not None:
            raise RuntimeError("Unexpected cache layout")
        return q, k, v, history

    def _ring(self, tensors):
        from aiter.ops.flash_attn_fwd_gfx1201 import flash_attn_fwd_gfx1201

        def attend(i, k, v):
            return flash_attn_fwd_gfx1201(
                tensors[i][0].transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            )

        # Two ranks require exactly one hop. Compute local attention in flight.
        remote_k = self.exchange([t[1] for t in tensors], "Ring.K")
        remote_v = self.exchange([t[2] for t in tensors], "Ring.V")
        with torch.profiler.record_function("Ring.Local"):
            local = _both(lambda i: attend(i, tensors[i][1], tensors[i][2]))
        self.join()
        with torch.profiler.record_function("Ring.RemoteAndMerge"):
            return _both(
                lambda i: _merge(local[i], attend(i, remote_k[i], remote_v[i]))
            )

    def _tp_finish(self, blocks, h, y, tables):
        def visual(i):
            a = blocks[i].attn1
            return _row(a.to_out[0], y[i][:1], i) + _row(a.to_out_prope[0], y[i][1:], i)

        summed = self._sum(_both(visual), "TP.Reduce.Visual")

        def residual(i):
            a = blocks[i].attn1
            x = summed[i] + a.to_out[0].bias + a.to_out_prope[0].bias
            return gated_residual(h[i], x, tables[i][2])

        after = _both(residual)
        cross = [b.attn2 for b in blocks]
        queries = _both(lambda i: _column(cross[i].to_q, blocks[i].norm2(after[i]), i))
        queries = self._tp_norm(queries, [a.norm_q for a in cross], "TP.RMS.TextQ")

        def text_branch(i):
            text = self.conditions[i][0]
            a = cross[i]
            # The fixed prompt projections are cached per rank in enable_fast.
            k = heads(a.norm_k(a.to_k(text))).chunk(2, 1)[i]
            v = heads(a.to_v(text)).chunk(2, 1)[i]
            q = queries[i].unflatten(-1, (12, 128)).transpose(1, 2)
            result = self.attend(q, k, v, tensor_layout="HND", is_causal=False)
            return _row(a.to_out[0], result.transpose(1, 2).flatten(2), i)

        text_sum = self._sum(_both(text_branch), "TP.Reduce.Text")
        state = _both(lambda i: after[i] + (text_sum[i] + cross[i].to_out[0].bias))

        def ffn(i):
            b = blocks[i]
            x = _modulate(b.norm3, state[i], tables[i][3], tables[i][4])
            proj, _, down = b.ffn.net
            x = F.gelu(_column(proj.proj, x, i), approximate=proj.approximate)
            return _row(down, x, i)

        ffn_sum = self._sum(_both(ffn), "TP.Reduce.FFN")
        return _both(
            lambda i: gated_residual(
                state[i], ffn_sum[i] + blocks[i].ffn.net[2].bias, tables[i][5]
            )
        )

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
            raise RuntimeError("Unexpected WorldPlay block invocation")
        if self.strategy == "hybrid" and is_cache:
            h, caches = super().block(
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
            )
            # The SP pass has both head halves. Each TP rank keeps only its half.
            return h, _both(
                lambda i: tuple(x.chunk(2, 1)[i].contiguous() for x in caches[i])
            )

        if layer == 0:
            self.tp = self.strategy in ("tp", "hybrid")
            hidden_states = self._prepare(
                hidden_states, encoder_hidden_states, temb, rotary_emb, viewmats, Ks
            )
        h = hidden_states
        blocks = [side[layer] for side in self.blocks]
        tables = _both(
            lambda i: (
                blocks[i].scale_shift_table + self.conditions[i][1].float()
            ).chunk(6, 1)
        )
        inputs = _both(lambda i: _modulate(blocks[i].norm1, h[i], *tables[i][:2]))
        parts = self._qkv([b.attn1 for b in blocks], inputs)
        tensors = _both(lambda i: self._attention_inputs(i, parts, kv_cache, is_cache))
        caches = [t[3] for t in tensors] if is_cache else {}
        if is_cache and layer == 29:
            return h, caches
        if self.strategy == "ring":
            attn = self._ring(tensors)
        else:
            attn = _both(
                lambda i: self.attend(
                    *tensors[i][:3], tensor_layout="HND", is_causal=False
                )
            )

        def project_back(i):
            rope, camera = attn[i].chunk(2)
            camera = self.conditions[i][3][2](camera)
            return torch.cat((rope, camera)).transpose(1, 2).flatten(2)

        y = _both(project_back)
        if self.tp:
            outputs = self._tp_finish(blocks, h, y, tables)
        else:
            if self.strategy == "ulysses":
                y = self._all_to_all(y, 1, 2, "Ulysses.H2S")

            def finish(i):
                a = blocks[i].attn1
                visual = a.to_out[0](y[i][:1]) + a.to_out_prope[0](y[i][1:])
                return finish_block(
                    blocks[i], h[i], visual, self.conditions[i][0], *tables[i][2:]
                )

            outputs = _both(finish)
        if layer == 29 and not is_cache:
            return outputs[0] if self.tp else torch.cat(
                (outputs[0], outputs[1].to(0)), 1
            ), {}
        return outputs, caches
