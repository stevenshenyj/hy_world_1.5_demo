"""Stage-separated Kineto traces for the single-process, two-device SP runner."""

import gzip
import json
import warnings
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function


@contextmanager
def capture(path):
    torch.cuda.synchronize()
    with (
        profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
            with_stack=True,
            experimental_config=torch._C._profiler._ExperimentalConfig(verbose=True),
        ) as prof,
        record_function(path.name.split(".")[0]),
    ):
        yield
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))


def _check_order(events, rank):
    streams = defaultdict(list)
    for e in events:
        if e.get("cat") == "kernel":
            streams[e["tid"]].append(e)
    if not streams:
        raise RuntimeError(f"No GPU kernels for SP rank{rank}")
    for stream, kernels in streams.items():
        kernels.sort(key=lambda e: e["args"]["correlation"])
        # The SP runner submits both cards from one thread. Ignore timestamp rounding below 10 ns.
        overlaps = sum(
            a["ts"] + a["dur"] > b["ts"] + 0.01 for a, b in pairwise(kernels)
        )
        if overlaps:
            warnings.warn(
                f"rank{rank} stream {stream}: {overlaps} same-stream timestamp conflicts. "
                "Do not infer overlap from this trace.",
                RuntimeWarning,
                stacklevel=2,
            )


def _label_device(events, rank, pid):
    labels = {f"SP.GEMM.{projection}.rank{rank}" for projection in ("K", "Q")}
    actual = {
        e["name"]
        for e in events
        if e.get("cat") == "gpu_user_annotation" and e["name"].startswith("SP.GEMM.")
    }
    devices = {
        e["pid"]
        for e in events
        if e.get("cat") in ("kernel", "gpu_user_annotation", "gpu_memcpy")
    }
    if actual != labels or devices != {pid}:
        raise RuntimeError(
            f"rank{rank} has inconsistent GPU tracks: {devices}, {actual}"
        )
    for e in events:
        if e.get("ph") == "M" and e["name"] == "process_name" and e["pid"] == pid:
            e["args"]["name"] = f"DiT rank{rank} / GPU track {pid}"
            return
    raise RuntimeError(f"Missing process metadata for GPU track {pid}")


def _device_views(source, folder):
    with source.open() as f:
        trace = json.load(f)
    events = trace.pop("traceEvents")
    gpu_pids = {
        e["pid"]
        for e in events
        if e["name"] == "process_labels" and e["args"]["labels"].startswith("GPU ")
    }
    # ROCm can use physical device IDs in the timeline even for a remapped pair.
    pids = []
    for rank in range(2):
        matches = {
            e["pid"]
            for e in events
            if e.get("cat") == "gpu_user_annotation"
            and e["name"] == f"SP.GEMM.Q.rank{rank}"
        }
        if len(matches) != 1 or not matches.issubset(gpu_pids):
            raise RuntimeError(
                f"Cannot identify rank {rank} in the DiT trace: {matches}"
            )
        pids.append(matches.pop())
    if pids[0] == pids[1]:
        raise RuntimeError("Both sequence shards resolved to the same GPU")

    for rank, pid in enumerate(pids):
        correlations = {
            e["args"]["correlation"]
            for e in events
            if e["pid"] == pid and "correlation" in e.get("args", {})
        }
        # Keep the common CPU stack, but not the other GPU's launches or flow arrows.
        selected = []
        for e in events:
            if e["pid"] in gpu_pids and e["pid"] != pid:
                continue
            if e.get("cat") == "ac2g" and e["id"] not in correlations:
                continue
            if (
                e.get("cat") == "cuda_runtime"
                and e["args"].get("correlation") not in correlations
            ):
                continue
            selected.append(e)
        _label_device(selected, rank, pid)
        _check_order(selected, rank)
        path = folder / f"{source.stem}_rank{rank}.json.gz"
        view = dict(
            trace,
            traceName=path.name,
            sp_device=pid,
            sp_rank=rank,
            traceEvents=selected,
        )
        with gzip.open(path, "wt", compresslevel=6) as f:
            json.dump(view, f, separators=(",", ":"))
        print(f"DiT rank{rank}: GPU track {pid} -> {path}")


@contextmanager
def capture_sp(pipe, folder, chunk):
    decode = pipe.decode_next_latent
    forward = pipe.transformer.forward
    steps = decoded = 0
    vae = folder / f"VAE_Decode_Chunk{chunk:02}.json.gz"
    with TemporaryDirectory(dir=folder) as directory, ExitStack() as active:
        dit = Path(directory) / f"DiT_Chunk{chunk:02}.json"

        def traced_forward(*args, **kwargs):
            nonlocal steps
            if kwargs["is_cache"]:
                label = "DiT.RebuildKV"
            else:
                steps += 1
                label = f"DiT.Denoise[{steps}]"
            with record_function(label):
                return forward(*args, **kwargs)

        def traced_decode(*args, **kwargs):
            nonlocal decoded
            if not decoded:
                torch.cuda.synchronize(1)
                active.close()
                active.enter_context(capture(vae))
            decoded += 1
            with record_function(f"VAE.DecodeNextLatent[{decoded}]"):
                return decode(*args, **kwargs)

        torch.cuda.synchronize(1)
        active.enter_context(capture(dit))
        with (
            patch.object(pipe.transformer, "forward", traced_forward),
            patch.object(pipe, "decode_next_latent", traced_decode),
        ):
            yield
        active.close()
        if steps != 4 or decoded != 4:
            raise RuntimeError(
                f"Unexpected SP profile: {steps} denoising steps / {decoded} VAE calls"
            )
        print(f"VAE decode -> {vae}")
        _device_views(dit, folder)
