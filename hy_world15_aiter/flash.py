"""Replay WorldPlay's BF16 attention shapes and strides with the gfx1201 HIP forward."""

import gzip
import json
import math
import statistics

import torch
from aiter.ops.flash_attn_fwd_gfx1201 import flash_attn_fwd_gfx1201
from torch.nn.functional import scaled_dot_product_attention


def flash(q, k, v, *, tensor_layout="HND", is_causal=False):
    if tensor_layout != "HND" or is_causal:
        raise ValueError("Expected non-causal HND WorldPlay attention")
    out, _ = flash_attn_fwd_gfx1201(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    )
    return out.transpose(1, 2)


def measure(fn, args, path):
    for _ in range(50):
        fn(*args)
        torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as prof:
        fn(*args)
        torch.cuda.synchronize()
        with torch.profiler.record_function("measure_100"):
            for _ in range(100):
                fn(*args)
                torch.cuda.synchronize()
        fn(*args)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    with gzip.open(path) as f:
        events = json.load(f)["traceEvents"]
    (span,) = [
        e
        for e in events
        if e.get("cat") == "user_annotation" and e["name"] == "measure_100"
    ]
    launches = {
        e["args"]["correlation"]
        for e in events
        if e.get("cat") == "cuda_runtime"
        and span["ts"] <= e["ts"] < span["ts"] + span["dur"]
        and "correlation" in e["args"]
    }
    kernels = [
        e
        for e in events
        if e.get("cat") == "kernel" and e["args"]["correlation"] in launches
    ]
    if len(kernels) != 100:
        raise RuntimeError(
            f"Expected one attention kernel per call: {len(kernels)} kernels in {path}"
        )
    return statistics.mean(e["dur"] for e in kernels) / 1000, kernels[0]["name"]


@torch.no_grad()
def evaluate(folder):
    torch.manual_seed(42)
    results = []
    for batch, q_len, kv_len in [
        (2, 14080, 14080),
        (2, 3520, 17600),
        (2, 3520, 3520),
        (1, 14080, 512),
        (1, 3520, 512),
    ]:

        def make(n, batch=batch):
            dims = (24, n) if batch == 2 else (n, 24)
            x = torch.randn(batch, *dims, 128, device="cuda", dtype=torch.bfloat16)
            return x if batch == 2 else x.transpose(1, 2)

        q, k, v = make(q_len), make(kv_len), make(kv_len)
        label = f"B{batch}_Q{q_len}_K{kv_len}"
        print("Checking", label)
        out, lse = flash_attn_fwd_gfx1201(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        native = scaled_dot_product_attention(q, k, v)
        torch.cuda.synchronize()
        if out.shape != (batch, q_len, 24, 128) or lse.shape != (batch, 24, q_len):
            raise ValueError(f"Invalid HIP output shapes: {out.shape}, {lse.shape}")
        if not (out.isfinite().all() and lse.isfinite().all()):
            raise ValueError("Non-finite HIP output")
        kf, vf = k.float().transpose(-2, -1), v.float()
        for start in range(0, q_len, 256):
            span = slice(start, start + 256)
            scores = q[:, :, span].float() @ kf / math.sqrt(128)
            ref = (scores.softmax(dim=-1) @ vf).bfloat16()
            torch.testing.assert_close(
                out[:, span].transpose(1, 2), ref, atol=1e-2, rtol=1e-2
            )
            torch.testing.assert_close(
                lse[:, :, span], scores.logsumexp(-1), atol=1e-2, rtol=0
            )
        del scores, ref, kf, vf
        baseline, base_kernel = measure(
            scaled_dot_product_attention, (q, k, v), folder / f"{label}_sdpa.json.gz"
        )
        candidate, kernel = measure(flash, (q, k, v), folder / f"{label}_hip.json.gz")
        if "flash_attn_fwd_gfx1201_kernel" not in kernel:
            raise RuntimeError(f"Unexpected AITER kernel {kernel}")
        relative_l2 = (
            out.transpose(1, 2).float() - native.float()
        ).norm() / native.float().norm()
        results.append(
            {
                "shape": label,
                "sdpa_ms": baseline,
                "hip_ms": candidate,
                "speedup": baseline / candidate,
                "relative_l2_vs_sdpa": relative_l2.item(),
                "sdpa_kernel": base_kernel,
                "hip_kernel": kernel,
            }
        )
        print(
            label,
            "SDPA ms",
            baseline,
            "HIP ms",
            candidate,
            "speedup",
            baseline / candidate,
        )
        (folder / "flash.json").write_text(json.dumps(results, indent=2) + "\n")
