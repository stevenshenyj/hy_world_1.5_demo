#!/usr/bin/env python3
"""Interactive WorldPlay demo: steer the camera from a browser, one chunk at a time."""
import argparse
import asyncio
import base64
import binascii
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import torch
from aiohttp import WSMsgType, web
from PIL import Image

from worldplay_rocm import FPS, ROOT, Move, WorldPlayEngine, load_scenes

WEB = ROOT / "web"
MAX_UPLOAD_BYTES = 12 << 20
IDLE = Move()
AXES = ("forward", "right", "yaw", "pitch")


def read_move(message) -> Move:
    values = {}
    for name in AXES:
        value = message.get(name, 0)
        values[name] = value if value in (-1, 0, 1) else 0
    return Move(**values)


def decode_upload(data_url: str) -> Image.Image:
    try:
        payload = base64.b64decode(data_url.split(",", 1)[1], validate=True)
    except (IndexError, binascii.Error) as error:
        raise ValueError("The uploaded image is not a valid data URL") from error
    if len(payload) > MAX_UPLOAD_BYTES:
        raise ValueError("The uploaded image is larger than 12 MB")
    try:
        return Image.open(io.BytesIO(payload)).convert("RGB")
    except OSError as error:
        raise ValueError("The uploaded file is not a readable image") from error


class Controller:
    """Drives the engine for one browser connection."""

    def __init__(self, app, socket):
        self.engine = app["engine"]
        self.gpu = app["gpu"]
        self.scenes = app["scenes"]
        self.max_chunks = app["max_chunks"]
        self.socket = socket
        self.held = IDLE
        self.tapped = None
        self.evolve = False
        self.request = None
        self.active = False
        self.wake = asyncio.Event()
        self.recording = None
        self.last_frame = None

    def receive(self, message):
        kind = message.get("type")
        if kind in ("start", "stop"):
            self.request = message
        elif kind == "keys":
            move = read_move(message)
            # Only a newly pressed key counts as a tap; releasing one of two keys does not.
            if any(getattr(move, axis) not in (0, getattr(self.held, axis)) for axis in AXES):
                self.tapped = move
            self.held = move
        elif kind == "evolve":
            self.evolve = bool(message.get("on"))
        self.wake.set()

    def next_move(self):
        """Held keys win; a key tapped while a chunk was generating still counts once."""
        tapped, self.tapped = self.tapped, None
        if self.held != IDLE:
            return self.held
        if tapped:
            return tapped
        return IDLE if self.evolve else None

    async def send(self, **message):
        await self.socket.send_json(message)

    async def run(self):
        while True:
            await self.wake.wait()
            self.wake.clear()
            if self.request:
                request, self.request = self.request, None
                self.finish()
                if request["type"] == "stop":
                    await self.send(type="ended", reason="stopped")
                    continue
                try:
                    await self.begin(request)
                except ValueError as error:
                    await self.send(type="error", message=str(error))
                    continue
            while self.active and self.request is None:
                move = self.next_move()
                if move is None:
                    await self.send(type="waiting")
                    break
                await self.generate(move)

    async def begin(self, request):
        scene = self.scenes.get(request.get("scene"))
        prompt = str(request.get("prompt") or (scene or {}).get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Describe the scene or pick an example")
        try:
            seed = int(request.get("seed") or 0)
        except (TypeError, ValueError) as error:
            raise ValueError("Seed must be an integer") from error

        folder = ROOT / "results" / ("interactive-" + time.strftime("%Y%m%d-%H%M%S"))
        if request.get("continue") and self.last_frame is not None:
            start_image = Image.fromarray(self.last_frame)
        elif request.get("image"):
            start_image = decode_upload(request["image"])
        else:
            start_image = None
        folder.mkdir(parents=True, exist_ok=True)
        if start_image is not None:
            image_path = folder / "start.png"
            start_image.save(image_path)
        else:
            image_path = scene["image"] if scene else None

        await self.send(type="starting")
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            self.gpu, self.engine.start, prompt, str(image_path) if image_path else None, seed, self.max_chunks
        )
        self.recording = {
            "folder": folder,
            "writer": imageio.get_writer(folder / "video.mp4", fps=FPS, quality=8),
            "summary": {"prompt": prompt, "image": str(image_path) if image_path else None, "seed": seed},
            "chunks": [],
        }
        self.active = True
        await self.generate(self.next_move() or IDLE)

    def step(self, move):
        result = self.engine.step(move)
        jpegs = []
        for frame in result.frames:
            self.recording["writer"].append_data(frame)
            buffer = io.BytesIO()
            Image.fromarray(frame).save(buffer, "JPEG", quality=88)
            jpegs.append(buffer.getvalue())
        self.last_frame = result.frames[-1]
        return result, jpegs

    async def generate(self, move):
        await self.send(type="generating", move=asdict(move))
        result, jpegs = await asyncio.get_running_loop().run_in_executor(self.gpu, self.step, move)
        stats = {
            "chunk": result.index,
            "frames": len(jpegs),
            "denoise_seconds": round(result.denoise_seconds, 2),
            "decode_seconds": round(result.decode_seconds, 2),
            "peak_vram_gib": round(result.peak_vram_gib, 1),
            "move": asdict(move),
        }
        self.recording["chunks"].append(stats)
        await self.send(type="chunk", left=self.engine.chunks_left, position=result.camera_position, **stats)
        for jpeg in jpegs:
            await self.socket.send_bytes(jpeg)
        if self.engine.chunks_left == 0:
            self.finish()
            await self.send(type="ended", reason="limit")

    def finish(self):
        """Close the recording of the current world, if any."""
        self.active = False
        recording, self.recording = self.recording, None
        if recording is None:
            return
        recording["writer"].close()
        summary = {**recording["summary"], "gpu": torch.cuda.get_device_name(0), "chunks": recording["chunks"]}
        (recording["folder"] / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        print(f"saved {recording['folder']}", flush=True)


async def websocket(request):
    socket = web.WebSocketResponse(max_msg_size=MAX_UPLOAD_BYTES * 2, heartbeat=30)
    await socket.prepare(request)
    lock = request.app["lock"]
    if lock.locked():
        await socket.send_json({"type": "busy"})
        await socket.close()
        return socket
    async with lock:
        controller = Controller(request.app, socket)
        task = asyncio.create_task(controller.run())
        try:
            async for message in socket:
                if message.type != WSMsgType.TEXT:
                    continue
                try:
                    payload = json.loads(message.data)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    controller.receive(payload)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            # A chunk may still be running on the GPU thread; let it finish before closing its recording.
            await asyncio.get_running_loop().run_in_executor(request.app["gpu"], controller.finish)
    return socket


async def info(request):
    app = request.app
    return web.json_response(
        {
            "gpu": torch.cuda.get_device_name(0),
            "width": app["engine"].width,
            "height": app["engine"].height,
            "fps": FPS,
            "max_chunks": app["max_chunks"],
            "scenes": [{"name": name, "prompt": scene["prompt"]} for name, scene in app["scenes"].items()],
        }
    )


async def scene_image(request):
    scene = request.app["scenes"].get(request.match_info["name"])
    if scene is None:
        raise web.HTTPNotFound()
    return web.FileResponse(scene["image"])


async def index(request):
    return web.FileResponse(WEB / "index.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: local only, use port forwarding)")
    parser.add_argument("--port", type=int, default=8188)
    parser.add_argument("--max-chunks", type=int, default=60, help="world length limit; one chunk is one second")
    args = parser.parse_args()

    app = web.Application()
    app["engine"] = WorldPlayEngine()
    app["gpu"] = ThreadPoolExecutor(max_workers=1)
    app["scenes"] = load_scenes()
    app["max_chunks"] = args.max_chunks
    app["lock"] = asyncio.Lock()
    app.add_routes(
        [
            web.get("/", index),
            web.get("/api/info", info),
            web.get("/scenes/{name}", scene_image),
            web.get("/ws", websocket),
        ]
    )
    print(f"open http://{args.host}:{args.port}/ (forward the port if this machine is remote)", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
