"""Check the AITER substitution against the stock WorldPlay WAN-5B implementation."""

import argparse
import gc
import hashlib
import json
import os
import statistics
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from stage_trace import capture, capture_sp
from worldplay_ops import gated_residual, qk_rms, use_aiter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import worldplay_rocm as wp

POSE = "w-12, right-8, w-8, left-8, s-11"
STRATEGIES = ("sp", "ulysses", "tp", "hybrid", "ring")


@torch.no_grad()
def check_ops(fast=False):
    torch.manual_seed(42)
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    for frames in (4, 8, 12, 16):
        rows = frames * 880
        r = torch.randn(1, 3072, rows, **opts).transpose(1, 2)
        x = torch.randn(1, rows, 3072, **opts)
        gate = torch.randn(frames, 6, 3072, device="cuda")[:, 2:3]
        want = (r.float() + x * gate[:, 0].repeat_interleave(880, dim=0)).bfloat16()
        for residual in (r, r.contiguous()):
            torch.testing.assert_close(
                gated_residual(residual, x, gate), want, atol=0, rtol=0
            )
        print(f"gated_residual: {rows} tokens, strided and contiguous, exact")
    if fast:
        from diffusers.models.normalization import RMSNorm

        norm = RMSNorm(3072, eps=1e-6).to(**opts)
        norm.weight.normal_(1.0, 0.25)
        for rows in (512, 1760, 3520, 5280, 7040, 10560, 14080):
            x = torch.randn(1, rows, 3072, **opts)
            ref, got = norm(x), qk_rms(norm, x)
            torch.testing.assert_close(got, ref, atol=0.01, rtol=0.01)
            print(
                "Q/K RMSNorm",
                rows,
                "relative L2",
                ((got.float() - ref).norm() / ref.float().norm()).item(),
            )


@torch.no_grad()
def check_rotate():
    from sequence import _rotate_eager, heads, rotate

    opts = {"device": "cuda", "dtype": torch.bfloat16}
    for rows in (1760, 3520, 5280, 7040, 10560, 14080):
        x = heads(torch.randn(1, rows, 3072, **opts))
        phase = torch.randn(1, 1, 2 * rows, 64, **opts)
        cos, sin = (t[:, :, rows:] for t in (phase.cos(), phase.sin()))
        ref = _rotate_eager(x, cos, sin)
        got = rotate(x, cos, sin)
        torch.testing.assert_close(
            got.view(torch.int16),
            ref.view(torch.int16),
            rtol=0,
            atol=0,
            check_stride=True,
        )
        print(f"RoPE: {rows} tokens, offset tables, bitwise exact")


@contextmanager
def forward_times(net):
    events = []
    result = {}

    def before(module, args, kwargs):
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        events.append((kwargs["is_cache"], start, torch.cuda.Event(enable_timing=True)))

    def after(module, args, output):
        events[-1][2].record()

    with (
        net.register_forward_pre_hook(before, with_kwargs=True),
        net.register_forward_hook(after),
    ):
        yield result
    if [cached for cached, _, _ in events] not in ([False] * 4, [True] + [False] * 4):
        raise RuntimeError(
            "Expected optional KV rebuild followed by four denoising steps"
        )
    for phase, key in ((True, "kv_s"), (False, "denoise4_s")):
        result[key] = (
            sum(a.elapsed_time(b) for cached, a, b in events if cached == phase) / 1000
        )


def serial(engine, backend, moves, args, folder):
    for i in range(args.chunks):
        n = 3 if i == 0 else 4
        traced = i == args.trace_chunk
        tracing = nullcontext()
        if traced:
            if backend == "sp":
                tracing = capture_sp(engine.pipe, folder, i)
            else:
                tracing = capture(folder / f"{backend}_Chunk{i:02}.json.gz")
        if backend == "sp":
            torch.cuda.reset_peak_memory_stats(1)
        with (
            tracing,
            forward_times(engine.pipe.transformer) as times,
        ):
            start = time.perf_counter()
            result = engine.step(moves[:n])
            times["step_s"] = time.perf_counter() - start
            if backend == "sp":
                times["peer_peak_gib"] = torch.cuda.max_memory_allocated(1) / 2**30
        moves = moves[n:]
        yield (
            result.frames,
            {
                "chunk": i,
                "traced": traced,
                "dit_s": result.denoise_seconds,
                **times,
                "vae_s": result.decode_seconds,
                "peak_gib": result.peak_vram_gib,
            },
        )


def run(engine, backend, args, folder):
    scene = wp.load_scenes()["5"]
    moves = wp.parse_pose(POSE)
    np.random.seed(0)
    engine.start(scene["prompt"], scene["image"], seed=0, max_chunks=12)
    records = []
    frames = []
    if backend == "dual":
        from dual import pipeline

        outputs = pipeline(engine, moves, args.chunks, forward_times)
    else:
        outputs = serial(engine, backend, moves, args, folder)
    with use_aiter(engine.pipe, args) if backend != "native" else nullcontext():
        for rgb, record in outputs:
            i = record["chunk"]
            tag = f"{backend}_Chunk{i:02}"
            latent = engine.pipe.ctx["latents"][:, :, 4 * i : 4 * i + 4]
            if not torch.isfinite(latent).all() or len(rgb) != (13 if i == 0 else 16):
                raise RuntimeError(f"{tag}: invalid latent or frame count")
            if args.mode == "compare":
                raw_path = folder / f"native_{i}.npy"
                if backend == "native":
                    np.save(raw_path, rgb)
                else:
                    delta = rgb.astype(np.float32) - np.load(raw_path, mmap_mode="r")
                    record["rgb_mae"] = float(np.abs(delta).mean())
                    mse = float(np.mean(np.square(delta)))
                    record["rgb_psnr_db"] = (
                        float(10 * np.log10(255**2 / mse)) if mse else None
                    )
                    raw_path.unlink()
                    del delta
            frames.append(np.ascontiguousarray(rgb))
            record["latent_sha256"] = hashlib.sha256(
                latent.contiguous().view(torch.uint8).cpu().numpy()
            ).hexdigest()
            record["rgb_sha256"] = hashlib.sha256(frames[-1]).hexdigest()
            records.append(record)
            print(
                f"{tag} KV={record['kv_s']:.3f}s denoise4={record['denoise4_s']:.3f}s "
                f"DiT total={record['dit_s']:.3f}s VAE={record['vae_s']:.3f}s traced={record['traced']}"
            )
    imageio.mimwrite(
        folder / f"{backend}.mp4", np.concatenate(frames), fps=wp.FPS, quality=8
    )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["check", "native", "aiter", "compare", "dual", "flash", "sp"]
    )
    parser.add_argument(
        "--strategy",
        choices=(*STRATEGIES, "all", "verify"),
        default="sp",
        help="DiT layout for two same-NUMA GPUs; all reuses one engine for five trials",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use AITER Q/K RMSNorm, text LayerNorm and cached text projections",
    )
    parser.add_argument(
        "--flash",
        action="store_true",
        help="Use the local gfx1201 HIP Flash Attention in DiT",
    )
    parser.add_argument(
        "--serial-comm",
        action="store_true",
        help="SP control: wait on each peer exchange before the next GEMM",
    )
    parser.add_argument(
        "--kv-tail",
        action="store_true",
        help="Reserve 3,520 current K/V slots in SP history",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="Compare dual outputs to native hashes in a previous metrics.json",
    )
    parser.add_argument("--chunks", type=int, choices=range(1, 13), default=8)
    parser.add_argument(
        "--trace-chunk",
        type=int,
        help="Zero-based chunk to profile; SP exports two DiT device views and one VAE trace",
    )
    parser.add_argument(
        "--vae",
        choices=["native", "packed", "single", "fused", "conv"],
        default="packed",
        help="Decoder: stock, packed causal padding or experimental single/fused/conv variants",
    )
    args = parser.parse_args()
    if args.strategy != "sp" and args.mode != "sp":
        parser.error("--strategy requires sp mode")
    if args.strategy in ("ring", "all", "verify") and not args.flash:
        parser.error("Ring uses the HIP FA log-sum-exp output and requires --flash")
    if args.strategy == "verify" and (args.chunks != 8 or args.trace_chunk is not None):
        parser.error("Use --chunks 8 without profiling to replay the C7 block")
    if (args.mode != "sp" and (args.serial_comm or args.kv_tail)) or (
        args.mode == "native" and (args.fast or args.flash)
    ):
        parser.error("Invalid backend flags for this mode")
    if args.mode == "dual" and args.trace_chunk is not None:
        parser.error("Use single-GPU compare for per-chunk profiling")
    if args.reference and args.mode != "dual":
        parser.error("--reference is for dual mode")
    if args.trace_chunk is not None and not 0 <= args.trace_chunk < args.chunks:
        parser.error("--trace-chunk must be within the requested trajectory")
    if args.mode == "flash":
        from flash import evaluate

        folder = ROOT / "results" / time.strftime("run-%Y%m%d-%H%M%S")
        folder.mkdir(parents=True, exist_ok=False)
        print("Output:", folder)
        evaluate(folder)
        return
    if args.mode != "native":
        check_ops(args.fast)
    if args.mode == "check":
        check_rotate()
        return
    generator = wp.MODELS_DIR / "HY-WorldPlay/wan_distilled_model/generator_bf16.safetensors"
    if not generator.is_file():
        raise FileNotFoundError(
            f"Missing preconverted WorldPlay generator: {generator}. Run the baseline once first."
        )
    folder = ROOT / "results" / time.strftime("run-%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    print("Output:", folder)
    data = {
        "torch": torch.__version__,
        "aiter_version": os.environ["WORLDPLAY_AITER_REVISION"],
        "gpu": os.environ["ROCR_VISIBLE_DEVICES"],
        "pci": os.getenv("WORLDPLAY_PCI"),
        "numa": os.getenv("WORLDPLAY_NUMA"),
        "scene": 5,
        "seed": 0,
        "pose": POSE,
        "chunks": args.chunks,
        "trace_chunk": args.trace_chunk,
        "vae": "native" if args.mode == "native" else args.vae,
        "fast": args.fast,
        "flash": args.flash,
        "serial_comm": args.serial_comm,
        "kv_tail": args.kv_tail,
    }
    engine = wp.WorldPlayEngine()
    if args.strategy == "verify":
        from verify_parallel import verify

        verify(engine, args, folder, data, STRATEGIES, run)
        return
    if args.mode == "sp":
        for strategy in STRATEGIES if args.strategy == "all" else [args.strategy]:
            dest = folder
            if args.strategy == "all":
                dest = folder / strategy
                dest.mkdir()
            gc.collect()
            torch.cuda.empty_cache()
            print("Strategy:", strategy, flush=True)
            opts = argparse.Namespace(**{**vars(args), "strategy": strategy})
            records = run(engine, "sp", opts, dest)
            result = {**data, "strategy": strategy, "sp": records}
            (dest / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
            full = [r for r in records if r["chunk"] >= 4 and not r["traced"]]
            if full:
                print(
                    "Full-window median (s):",
                    {
                        key: round(statistics.median(r[key] for r in full), 4)
                        for key in ("kv_s", "denoise4_s", "dit_s", "vae_s", "step_s")
                    },
                )
        return
    for backend in ["native", "aiter"] if args.mode == "compare" else [args.mode]:
        data[backend] = run(engine, backend, args, folder)
        (folder / "metrics.json").write_text(json.dumps(data, indent=2) + "\n")
    if args.mode == "dual":
        records = data["dual"]
        data["decoder_peak_gib"] = torch.cuda.max_memory_allocated(1) / 2**30
        data["pipeline_s"] = records[-1]["ready_s"]
        if len(records) >= 5:
            data["full_period_s"] = statistics.median(
                records[i]["ready_s"] - records[i - 1]["ready_s"]
                for i in range(4, len(records))
            )
        (folder / "metrics.json").write_text(json.dumps(data, indent=2) + "\n")
    if args.mode == "compare" or args.reference:
        native = (
            json.loads(args.reference.read_text())["native"][: args.chunks]
            if args.reference
            else data["native"]
        )
        bit_exact = True
        for before, after in zip(
            native, data["dual" if args.reference else "aiter"], strict=True
        ):
            for key in ("latent_sha256", "rgb_sha256"):
                if before[key] != after[key]:
                    if not (
                        args.fast
                        or args.flash
                        or (
                            key == "rgb_sha256"
                            and args.vae in ("single", "fused", "conv")
                        )
                    ):
                        raise RuntimeError(f"Chunk {before['chunk']} differs: {key}")
                    bit_exact = False
        print(
            "PASS: all chunk latents and decoded RGB frames are byte-identical"
            if bit_exact
            else "NOT BIT-EXACT: experimental mode; see raw RGB metrics, not a quality pass"
        )
    if args.mode == "compare":
        for backend in ("native", "aiter"):
            full = [c for c in data[backend] if c["chunk"] >= 4 and not c["traced"]]
            if full:
                dit = statistics.median(c["dit_s"] for c in full)
                total = statistics.median(c["dit_s"] + c["vae_s"] for c in full)
                print(
                    f"{backend}: full-window median DiT={dit:.3f}s DiT+VAE={total:.3f}s ({len(full)} chunks)"
                )


if __name__ == "__main__":
    main()
