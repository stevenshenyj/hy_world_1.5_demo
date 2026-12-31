"""Serve the interactive WorldPlay demo on two R9700s with the AITER + SP2 backend."""

import argparse
import asyncio
import gc
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch
from aiohttp import web
from worldplay_ops import use_aiter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import server  # the stock demo's page, protocol and recording
import worldplay_rocm as wp

# The default two-card configuration:
# ./run.sh sp --fast --flash --kv-tail --vae conv
BACKEND = SimpleNamespace(
    mode="sp", fast=True, flash=True, kv_tail=True, serial_comm=False, vae="conv"
)


def keep_backend(engine):
    """Install the backend when a world starts; it caches the text K/V of one prompt."""
    start = engine.start
    stack = ExitStack()
    installed = None

    def begin(prompt, *args):
        nonlocal installed
        if prompt != installed:
            stack.close()
            gc.collect()
            torch.cuda.empty_cache()
            stack.enter_context(use_aiter(engine.pipe, BACKEND))
            installed = prompt
        return start(prompt, *args)

    engine.start = begin


async def info(request):
    data = json.loads((await server.info(request)).body)
    data["gpu"] = f"2 × {data['gpu']} · AITER + SP2"
    return web.json_response(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8189)
    parser.add_argument("--max-chunks", type=int, default=60)
    args = parser.parse_args()
    if torch.cuda.device_count() != 2:
        parser.error("Two visible GPUs are required; start with ./run.sh serve")

    server.ROOT = ROOT  # record sessions under this trial, not the stock demo
    engine = wp.WorldPlayEngine()
    keep_backend(engine)
    app = web.Application()
    app["engine"] = engine
    app["gpu"] = ThreadPoolExecutor(max_workers=1)
    app["scenes"] = wp.load_scenes()
    app["max_chunks"] = args.max_chunks
    app["lock"] = asyncio.Lock()
    app.add_routes(
        [
            web.get("/", server.index),
            web.get("/api/info", info),
            web.get("/scenes/{name}", server.scene_image),
            web.get("/ws", server.websocket),
        ]
    )
    print(f"open http://{args.host}:{args.port}/", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
