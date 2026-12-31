#!/usr/bin/env python3
"""Download the weights needed by the WAN-5B WorldPlay demo.

Files are pulled with parallel HTTP range requests, from ModelScope when the
repo is mirrored there and from Hugging Face otherwise, and checked against
the SHA256 published in the Hugging Face repo metadata.
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# (local dir, Hugging Face repo, ModelScope repo or None, [file path | "folder/" | "*"])
REPOS = [
    (
        "Wan2.2-TI2V-5B-Diffusers",
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        ["model_index.json", "scheduler/", "tokenizer/", "text_encoder/", "transformer/config.json", "vae/"],
    ),
    (
        "HY-WorldPlay",
        "tencent/HY-WorldPlay",
        "Tencent-Hunyuan/HY-WorldPlay",
        ["wan_transformer/config.json", "wan_distilled_model/model.pt"],
    ),
]

PART_BYTES = 256 << 20


def http_json(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def hf_metadata(repo):
    """Return {path: (size, sha256 or None)} from the Hugging Face tree API."""
    entries = http_json(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true")
    meta = {}
    for entry in entries:
        if entry.get("type") == "file":
            lfs = entry.get("lfs") or {}
            sha256 = lfs.get("oid") or ""
            # Gated repos list their files but mask the hash.
            if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
                sha256 = None
            meta[entry["path"]] = (lfs.get("size", entry.get("size")), sha256)
    return meta


def fetch_range(url, start, end, fd, progress, retries=8):
    offset = start
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{end}"})
            with urllib.request.urlopen(request, timeout=60) as response:
                # ModelScope answers small files with a plain 200 and the whole body.
                if response.status != 206 and not (response.status == 200 and offset == 0):
                    raise OSError(f"range request returned HTTP {response.status}")
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    os.pwrite(fd, block, offset)
                    offset += len(block)
                    progress(len(block))
            if offset == end + 1:
                return
            raise OSError("connection closed early")
        except Exception as error:
            if attempt == retries - 1:
                raise RuntimeError(f"bytes {start}-{end} failed: {error}") from error
            time.sleep(2 * (attempt + 1))


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(16 << 20):
            digest.update(block)
    return digest.hexdigest()


def download(url, target, size, workers):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    done_bytes = 0
    lock = threading.Lock()
    began = time.time()

    def progress(count):
        nonlocal done_bytes
        with lock:
            done_bytes += count

    fd = os.open(partial, os.O_RDWR | os.O_CREAT)
    try:
        os.ftruncate(fd, size)
        ranges = [(start, min(start + PART_BYTES, size) - 1) for start in range(0, size, PART_BYTES)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fetch_range, url, start, end, fd, progress) for start, end in ranges]
            reported = began
            while any(not future.done() for future in futures):
                time.sleep(0.2)
                if time.time() - reported < 5:
                    continue
                reported = time.time()
                elapsed = reported - began
                print(
                    f"    {done_bytes / 1e9:6.2f} / {size / 1e9:.2f} GB  "
                    f"{done_bytes / 1e6 / max(elapsed, 1e-6):6.1f} MB/s",
                    flush=True,
                )
            for future in futures:
                future.result()
    finally:
        os.close(fd)
    return partial


def modelscope_hashes(repo):
    """Return {path: sha256} as published by ModelScope for its copy of a repo."""
    listing = http_json(f"https://modelscope.cn/api/v1/models/{repo}/repo/files?Recursive=true&PageSize=1000")
    return {entry["Path"]: entry.get("Sha256") for entry in listing["Data"]["Files"] if entry.get("Type") == "blob"}


def source_url(hf_repo, ms_repo, path):
    if ms_repo is None:
        return f"https://huggingface.co/{hf_repo}/resolve/main/{urllib.parse.quote(path)}"
    query = urllib.parse.urlencode({"Revision": "master", "FilePath": path})
    return f"https://modelscope.cn/api/v1/models/{ms_repo}/repo?{query}"


def matches(path, item):
    """``item`` is a file path, a ``folder/`` prefix, or ``*`` for the whole repo."""
    return item == "*" or path == item or (item.endswith("/") and path.startswith(item))


def fetch(repos, models_dir, workers=12):
    """Download every listed file that is missing; return the paths that failed verification."""
    failed = []
    for local_name, hf_repo, ms_repo, wanted in repos:
        try:
            meta = hf_metadata(hf_repo)
        except Exception as error:
            sys.exit(f"Cannot read Hugging Face metadata for {hf_repo}: {error}")
        paths = sorted(path for path in meta if any(matches(path, item) for item in wanted))
        for item in wanted:
            if not any(matches(path, item) for path in paths):
                sys.exit(f"{hf_repo} has no file matching {item!r}")
        mirror_hashes = None
        for path in paths:
            size, sha256 = meta[path]
            if sha256 is None and ms_repo is not None and size > 1 << 20:
                # Hugging Face masks hashes of gated repos; fall back to the mirror's own.
                if mirror_hashes is None:
                    mirror_hashes = modelscope_hashes(ms_repo)
                sha256 = mirror_hashes.get(path)
            target = Path(models_dir) / local_name / path
            if target.exists() and target.stat().st_size == size:
                print(f"ok      {local_name}/{path}")
                continue
            print(f"fetch   {local_name}/{path} ({size / 1e9:.2f} GB)", flush=True)
            partial = download(source_url(hf_repo, ms_repo, path), target, size, workers)
            if sha256 and sha256_of(partial) != sha256:
                partial.unlink()
                failed.append(f"{local_name}/{path}")
                print("    SHA256 mismatch, removed", flush=True)
                continue
            partial.rename(target)
            print("    done, " + ("SHA256 verified" if sha256 else "no published SHA256 to check against"), flush=True)
    return failed


def main(repos=REPOS, root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    default_dir = os.environ.get("HY_WORLD_MODELS", ROOT / "models") if root is None else root / "models"
    parser.add_argument("--models-dir", default=Path(default_dir).expanduser().resolve(), type=Path)
    parser.add_argument("--workers", type=int, default=12, help="parallel range requests per file")
    args = parser.parse_args()
    failed = fetch(repos, args.models_dir, args.workers)
    if failed:
        sys.exit("Failed: " + ", ".join(failed))
    print("All model files are in place.")


if __name__ == "__main__":
    main()
