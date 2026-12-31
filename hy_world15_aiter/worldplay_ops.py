"""Inference-only AITER substitutions for WorldPlay WAN-5B."""

from contextlib import ExitStack, contextmanager
from functools import lru_cache, partial
from types import MethodType
from unittest.mock import patch

import torch
import triton
from aiter.ops.triton._triton_kernels.fusions.fused_indexed_gated_residual import (
    _fused_indexed_gated_residual_kernel,
    _get_config,
)
from aiter.ops.triton.normalization.channel_rmsnorm import channel_rmsnorm
from aiter.ops.triton.normalization.norm import layer_norm
from aiter.ops.triton.normalization.rmsnorm import rmsnorm_forward_inference


@lru_cache(maxsize=12)
def _frame_ids(device, frames):
    return torch.arange(frames, dtype=torch.int32, device=device).repeat_interleave(880)


def gated_residual(residual, branch, gate):
    if (
        residual.ndim != 3
        or residual.shape[0] != 1
        or residual.shape[-1] != 3072
        or residual.dtype != torch.bfloat16
        or branch.dtype != residual.dtype
        or branch.shape != residual.shape
        or not residual.is_cuda
        or branch.device != residual.device
        or gate.device != residual.device
        or gate.dtype != torch.float32
        or gate.stride(-1) != 1
    ):
        raise ValueError(
            "Expected single-video BF16 residual and branch with FP32 gates on one GPU"
        )
    _, rows, dim = residual.shape
    frames, tail = divmod(rows, 880)
    if tail or frames not in (2, 4, 6, 8, 12, 16) or gate.shape != (frames, 1, dim):
        raise ValueError(
            f"Invalid WorldPlay frame layout: {residual.shape}, {gate.shape}"
        )
    indices = _frame_ids(residual.device, frames)
    r = residual[0].contiguous()
    x = branch[0].contiguous()
    out = torch.empty_like(r)
    config = _get_config()
    grid = (triton.cdiv(rows, config["BLOCK_M"]), triton.cdiv(dim, config["BLOCK_N"]))
    # The public wrapper requires a BF16 gate. Launch the AITER kernel with the
    # original FP32 table and separate mul/add to match PyTorch's rounding.
    _fused_indexed_gated_residual_kernel[grid](
        out,
        r,
        x,
        gate,
        indices,
        rows,
        dim,
        r.stride(0),
        x.stride(0),
        out.stride(0),
        gate.stride(0),
        ROUND_INTERMEDIATE=False,
        enable_fp_fusion=False,
        **config,
    )
    return out.unsqueeze(0)


def _modulate(norm, h, shift, scale):
    # One table row per latent, broadcast across its 880 patches.
    y = norm(h.float()).reshape(shift.size(0), 880, 3072)
    return (y * (1 + scale) + shift).reshape_as(h).to(h.dtype)


@lru_cache(maxsize=2)
def _ones(device):
    return torch.ones(3072, device=device, dtype=torch.bfloat16)


def qk_rms(norm, x):
    # Diffusers rounds normalized x to BF16 before multiplying the learned weight.
    with torch.profiler.record_function("AITER.QK.RMSNorm"):
        y = rmsnorm_forward_inference(x.reshape(-1, 3072), _ones(x.device), norm.eps)
        return y.reshape_as(x) * norm.weight


def _text_norm(norm, x):
    with torch.profiler.record_function("AITER.CrossAttention.LayerNorm"):
        return layer_norm(
            x.reshape(-1, 3072), norm.weight, norm.bias, norm.eps
        ).reshape_as(x)


def _cached_projection(linear):
    # The trial holds one prompt fixed. The closure expires with this trajectory.
    project = linear.forward
    value = None

    def forward(x):
        nonlocal value
        if value is None:
            value = project(x)
        return value

    return forward


def enable_fast(stack, blocks):
    for block in blocks:
        for attn in (block.attn1, block.attn2):
            for norm in (attn.norm_q, attn.norm_k):
                if norm.weight.shape != (3072,) or norm.bias is not None:
                    raise ValueError("Expected a bias-free 3072-wide Q/K normalization")
                stack.enter_context(
                    patch.object(norm, "forward", partial(qk_rms, norm))
                )
        for linear in (block.attn2.to_k, block.attn2.to_v):
            stack.enter_context(
                patch.object(linear, "forward", _cached_projection(linear))
            )
        stack.enter_context(
            patch.object(block.norm2, "forward", partial(_text_norm, block.norm2))
        )


def finish_block(
    block,
    hidden_states,
    visual,
    encoder_hidden_states,
    gate,
    ff_shift,
    ff_scale,
    ff_gate,
):
    with torch.profiler.record_function("AITER.SelfAttention.GatedResidual"):
        h = gated_residual(hidden_states, visual, gate)
    h = h + block.attn2(
        hidden_states=block.norm2(h).to(h.dtype),
        encoder_hidden_states=encoder_hidden_states,
    )
    branch = block.ffn(_modulate(block.norm3, h, ff_shift, ff_scale))
    with torch.profiler.record_function("AITER.FFN.GatedResidual"):
        return gated_residual(h, branch, ff_gate)


def _block_forward(
    self,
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
    if torch.is_grad_enabled() or self.training:
        raise RuntimeError("WorldPlay AITER requires eval mode with gradients disabled")
    shift, scale, gate, ff_shift, ff_scale, ff_gate = (
        self.scale_shift_table + temb.float()
    ).chunk(6, dim=1)
    visual, cache = self.attn1(
        hidden_states=_modulate(self.norm1, hidden_states, shift, scale),
        rotary_emb=rotary_emb,
        kv_cache=kv_cache,
        is_cache=is_cache,
        idx=idx,
        viewmats=viewmats,
        Ks=Ks,
        context_frames_list=context_frames_list,
    )
    return finish_block(
        self,
        hidden_states,
        visual,
        encoder_hidden_states,
        gate,
        ff_shift,
        ff_scale,
        ff_gate,
    ), cache


def _pack_conv3d(self, x, cache_x=None):
    # Preserve both the distributed wrapper's one-column halo and Wan's own pad.
    # Removing the halo changes MIOpen's selected convolution and BF16 results.
    b, c, t, h, w = x.shape
    padded = x.new_zeros(b, c, t + 2, h + 2, w + 4)
    padded[:, :, 2:, 1:-1, 2:-2].copy_(x)
    if cache_x is not None:
        n = cache_x.shape[2]
        if n not in (1, 2) or cache_x.shape != (b, c, n, h, w):
            raise ValueError(f"Unexpected causal history {cache_x.shape} for {x.shape}")
        padded[:, :, 2 - n : 2, 1:-1, 2:-2].copy_(cache_x)
    return self._conv_forward(padded, self.weight, self.bias)[..., 1:-1]


def _channel_silu(self, x):
    if self.training or torch.is_grad_enabled() or not self.channel_first:
        raise RuntimeError("Expected inference-only channel-first WanRMS_norm")
    with torch.profiler.record_function("AITER.VAE.ChannelRMSNormSiLU"):
        bias = self.bias if isinstance(self.bias, torch.Tensor) else None
        return channel_rmsnorm(x.contiguous(), self.gamma, bias=bias, activation="silu")


def _vae_conv(self, x, cache_x=None):
    from aiter.ops.triton.conv.conv3d import conv3d_ndhwc_3x3x3

    with torch.profiler.record_function("AITER.VAE.Conv3d"):
        if cache_x is not None:
            x = torch.cat((cache_x, x), dim=2)
        pad = 2 if cache_x is None else 2 - cache_x.size(2)
        if pad:
            x = torch.nn.functional.pad(x, (0, 0, 0, 0, pad, 0))
        return conv3d_ndhwc_3x3x3(
            x, self.weight, self.bias, padding=(0, 1, 1)
        ).contiguous()


@contextmanager
def decoder_ops(decoder, mode):
    from diffusers.models.autoencoders.autoencoder_kl_wan import (
        WanCausalConv3d,
        WanDecoder3d,
        WanResidualBlock,
        WanRMS_norm,
    )

    if torch.distributed.get_world_size() != 1:
        raise RuntimeError("Cannot remove VAE halo exchanges in distributed decoding")
    with ExitStack() as stack:
        for module in list(decoder.modules()):
            if mode == "packed":
                if isinstance(module, WanCausalConv3d) and hasattr(
                    module, "old_forward"
                ):
                    if module._padding != (1, 1, 1, 1, 2, 0):
                        raise ValueError(f"Unexpected Wan padding {module._padding}")
                    stack.enter_context(
                        patch.object(
                            module, "forward", MethodType(_pack_conv3d, module)
                        )
                    )
                continue
            if isinstance(module, (WanCausalConv3d, torch.nn.Conv2d)) and hasattr(
                module, "old_forward"
            ):
                forward = module.old_forward
                if (
                    mode == "conv"
                    and isinstance(module, WanCausalConv3d)
                    and module.kernel_size == (3, 3, 3)
                ):
                    if (
                        module._padding != (1, 1, 1, 1, 2, 0)
                        or module.stride != (1, 1, 1)
                        or module.groups != 1
                    ):
                        raise ValueError("Unexpected decoder convolution geometry")
                    forward = MethodType(_vae_conv, module)
                stack.enter_context(patch.object(module, "forward", forward))
            if mode not in ("fused", "conv") or not isinstance(
                module, (WanResidualBlock, WanDecoder3d)
            ):
                continue
            if not isinstance(module.nonlinearity, torch.nn.SiLU):
                raise TypeError("Expected Wan decoder SiLU")
            norms = (
                (module.norm_out,)
                if isinstance(module, WanDecoder3d)
                else (module.norm1, module.norm2)
            )
            for norm in norms:
                if not isinstance(norm, WanRMS_norm):
                    raise TypeError("Expected WanRMS_norm before SiLU")
                stack.enter_context(
                    patch.object(norm, "forward", MethodType(_channel_silu, norm))
                )
            stack.enter_context(
                patch.object(module, "nonlinearity", torch.nn.Identity())
            )
        yield


@contextmanager
def _park_decode_state(pipe):
    # Keep temporal VAE state intact but out of the full-window DiT working set.
    restore = pipe.decode_next_latent
    buffers = {}
    parked = False

    def park(module, inputs, kwargs):
        nonlocal parked
        if not kwargs["is_cache"] or kwargs["hidden_states"].size(2) != 16:
            return
        with torch.profiler.record_function("SP.ParkVAE"):
            for i, state in enumerate(pipe.vae._feat_map):
                if not isinstance(state, torch.Tensor):
                    continue
                if i not in buffers:
                    buffers[i] = torch.empty_like(state, device="cpu", pin_memory=True)
                buffers[i].copy_(state, non_blocking=True)
                pipe.vae._feat_map[i] = buffers[i]
            parked = True

    def decode(*args, **kwargs):
        nonlocal parked
        if parked:
            with torch.profiler.record_function("SP.RestoreVAE"):
                for i, buffer in buffers.items():
                    pipe.vae._feat_map[i] = buffer.to("cuda:0", non_blocking=True)
            parked = False
        return restore(*args, **kwargs)

    with (
        pipe.transformer.register_forward_pre_hook(park, with_kwargs=True),
        patch.object(pipe, "decode_next_latent", decode),
    ):
        yield


@contextmanager
def use_aiter(pipe, args):
    transformer = pipe.transformer
    if len(transformer.blocks) != 30 or torch.distributed.get_world_size() != 1:
        raise ValueError(
            "This substitution requires a single-process WAN-5B with 30 blocks"
        )
    with ExitStack() as stack:
        if args.vae != "native":
            stack.enter_context(decoder_ops(pipe.vae.decoder, args.vae))
        if args.flash:
            import wan.models.dits.arwan_w_action_w_mem_relative_rope as dit
            from flash import flash

            stack.enter_context(patch.object(dit, "sageattn", flash))
        if args.mode == "sp":
            from sequence import install

            if args.kv_tail:
                stack.enter_context(_park_decode_state(pipe))
            install(stack, transformer, args)
            yield
            return
        if args.fast:
            enable_fast(stack, transformer.blocks)
        for block in transformer.blocks:
            stack.enter_context(
                patch.object(block, "forward", MethodType(_block_forward, block))
            )
        yield
