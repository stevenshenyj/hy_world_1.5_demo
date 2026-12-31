"""Pipeline a single WorldPlay trajectory across two GPUs without splitting the history."""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import worldplay_rocm as wp


@torch.no_grad()
def generate(engine, i, moves):
    session = engine._session
    views, ids = [], []
    if not i:
        views.append(np.linalg.inv(session["c2w"]))
        ids.append(0)
        torch.manual_seed(session["seed"])
    for move in moves:
        prev = session["c2w"]
        session["c2w"] = wp.advance_camera(prev, move)
        views.append(np.linalg.inv(session["c2w"]))
        ids.append(wp.action_label(prev, session["c2w"]))

    pipe = engine.pipe
    pipe(
        prompt_embeds=session["prompt_embeds"],
        height=engine.height,
        width=engine.width,
        num_frames=session["max_chunks"] * 16 - 3,
        guidance_scale=1.0,
        few_step=True,
        first_chunk_size=4,
        return_dict=False,
        image_path=session["image_path"],
        use_memory=True,
        context_window_length=16,
        chunk_i=i,
        output_type="latent",
        viewmats=torch.as_tensor(np.array(views)).unsqueeze(0),
        Ks=torch.as_tensor(np.array([wp.INTRINSIC] * 4)).unsqueeze(0),
        action=torch.as_tensor(ids).unsqueeze(0),
    )
    pipe.init_kv_cache()
    pipe.ctx.update(kv_cache=pipe._kv_cache, kv_cache_neg=pipe._kv_cache_neg)
    session["chunk"] += 1
    # The pipeline will overwrite its decode state on the next iteration.
    return pipe._decode_state["all_latents"].contiguous()


@torch.no_grad()
def decode(pipe, i, z, mean, inv_std, ready):
    with torch.cuda.device(1):
        ready.synchronize()
        start = time.perf_counter()
        output = []
        for j in range(4):
            x = z[:, :, j : j + 1].to(pipe.vae.dtype) / inv_std + mean
            rgb = pipe.vae.decode(
                x.to(pipe.vae.dtype),
                return_dict=False,
                is_first_chunk=i == 0 and j == 0,
            )[0]
            output.append(pipe.video_processor.postprocess_video(rgb, output_type="pt"))
        video = torch.cat(output, dim=1)[0]
        rgb = (
            (video.float().clamp(0, 1) * 255)
            .round()
            .byte()
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
        return rgb, start, time.perf_counter()


def pipeline(engine, moves, chunks, timer):
    if torch.cuda.device_count() != 2 or not torch.cuda.can_device_access_peer(0, 1):
        raise RuntimeError("Two visible GPUs with peer access are required")
    pipe = engine.pipe
    pipe.vae.decoder.to("cuda:1")
    pipe.vae.post_quant_conv.to("cuda:1")
    transfer = torch.cuda.Stream(device=0)
    torch.cuda.synchronize(1)
    torch.cuda.synchronize(0)
    pending = None
    begin = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as worker:
        for i in range(chunks):
            torch.cuda.reset_peak_memory_stats(0)
            start = time.perf_counter()
            n = 3 if i == 0 else 4
            with timer(engine.pipe.transformer) as timings:
                src = generate(engine, i, moves[:n])
                torch.cuda.synchronize(0)
            end = time.perf_counter()
            moves = moves[n:]
            if not i:
                mean = pipe._decode_state["latents_mean"].to(
                    "cuda:1", dtype=pipe.vae.dtype
                )
                inv_std = pipe._decode_state["latents_std"].to(
                    "cuda:1", dtype=pipe.vae.dtype
                )
            copy_begin = torch.cuda.Event(enable_timing=True)
            copy_done = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(transfer):
                copy_begin.record()
                dest = src.to("cuda:1", non_blocking=True)
                src.record_stream(transfer)
                copy_done.record()
            job = worker.submit(decode, pipe, i, dest, mean, inv_std, copy_done)
            current = (
                i,
                start,
                end,
                timings,
                copy_begin,
                copy_done,
                job,
                torch.cuda.max_memory_allocated(0) / 2**30,
            )
            if pending is not None:
                yield _collect(pending, begin)
            pending = current
        yield _collect(pending, begin)


def _collect(pending, origin):
    i, start, end, timings, copy_begin, copy_done, job, peak = pending
    frames, decode_start, done = job.result()
    return frames, {
        "chunk": i,
        "traced": False,
        "dit_s": end - start,
        **timings,
        "vae_s": done - decode_start,
        "peak_gib": peak,
        "p2p_ms": copy_begin.elapsed_time(copy_done),
        "dit_start": start - origin,
        "dit_end": end - origin,
        "vae_start": decode_start - origin,
        "ready_s": done - origin,
    }
