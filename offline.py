#!/usr/bin/env python3
"""Generate a WorldPlay video along a preset camera path and record timings."""
import argparse
import json
import math
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from worldplay_rocm import FPS, LATENTS_PER_CHUNK, ROOT, Move, WorldPlayEngine, load_scenes, parse_pose


def main():
    scenes = load_scenes()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="1", choices=sorted(scenes), help="upstream example scene")
    parser.add_argument("--image", help="start image; overrides --scene")
    parser.add_argument("--prompt", help="scene description; overrides --scene")
    parser.add_argument(
        "--pose",
        default="w-15, right-8, w-8",
        help="camera path, one step per latent: w/s/a/d move, left/right/up/down turn",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="output directory (default: results/<timestamp>)")
    args = parser.parse_args()

    moves = parse_pose(args.pose)
    chunks = math.ceil((len(moves) + 1) / LATENTS_PER_CHUNK)
    moves += [Move()] * (chunks * LATENTS_PER_CHUNK - 1 - len(moves))
    image = args.image or scenes[args.scene]["image"]
    prompt = args.prompt or scenes[args.scene]["prompt"]
    out = Path(args.out) if args.out else ROOT / "results" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    began = time.time()
    engine = WorldPlayEngine()
    load_seconds = time.time() - began

    engine.start(prompt, image_path=image, seed=args.seed, max_chunks=chunks)
    frames, records = [], []
    for index in range(chunks):
        count = LATENTS_PER_CHUNK - 1 if index == 0 else LATENTS_PER_CHUNK
        result = engine.step(moves[:count])
        moves = moves[count:]
        frames.append(result.frames)
        seconds = result.denoise_seconds + result.decode_seconds
        records.append(
            {
                "chunk": index,
                "frames": len(result.frames),
                "denoise_seconds": round(result.denoise_seconds, 3),
                "decode_seconds": round(result.decode_seconds, 3),
                "peak_vram_gib": round(result.peak_vram_gib, 2),
            }
        )
        print(
            f"chunk {index:3d}: {len(result.frames)} frames in {seconds:6.2f}s "
            f"(denoise {result.denoise_seconds:.2f}s, decode {result.decode_seconds:.2f}s), "
            f"peak VRAM {result.peak_vram_gib:.1f} GiB",
            flush=True,
        )

    video = np.concatenate(frames)
    imageio.mimwrite(out / "video.mp4", video, fps=FPS, quality=8)
    # The attention context grows for the first chunks and is full (16 latents) from chunk 4 on.
    steady = records[4:] or records[1:] or records
    seconds_per_chunk = sum(r["denoise_seconds"] + r["decode_seconds"] for r in steady) / len(steady)
    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "resolution": [engine.width, engine.height],
        "image": image,
        "prompt": prompt,
        "pose": args.pose,
        "seed": args.seed,
        "model_load_seconds": round(load_seconds, 1),
        "frames": int(len(video)),
        "video_seconds": round(len(video) / FPS, 2),
        "steady_chunks": [r["chunk"] for r in steady],
        "steady_seconds_per_chunk": round(seconds_per_chunk, 3),
        "steady_denoise_seconds": round(sum(r["denoise_seconds"] for r in steady) / len(steady), 3),
        "steady_decode_seconds": round(sum(r["decode_seconds"] for r in steady) / len(steady), 3),
        "steady_generated_fps": round(LATENTS_PER_CHUNK * 4 / seconds_per_chunk, 2),
        "steady_realtime_factor": round(LATENTS_PER_CHUNK * 4 / seconds_per_chunk / FPS, 3),
        "peak_vram_gib": max(r["peak_vram_gib"] for r in records),
        "chunks": records,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(
        f"\n{summary['frames']} frames ({summary['video_seconds']}s of video) -> {out / 'video.mp4'}\n"
        f"chunks {steady[0]['chunk']}-{steady[-1]['chunk']}: {seconds_per_chunk:.2f}s per 16 frames = "
        f"{summary['steady_generated_fps']} fps, {summary['steady_realtime_factor']}x real time; "
        f"peak VRAM {summary['peak_vram_gib']} GiB"
    )


if __name__ == "__main__":
    main()
