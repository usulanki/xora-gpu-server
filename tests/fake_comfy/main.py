"""A stand-in for ComfyUI, for tests on a computer without a graphics card.

It speaks the same language as the real one, reads the files a workflow names, and saves results of the size and length
the workflow asks for. It uses no model: pictures and videos come back as they were sent, and a picture becomes a still video.
Set FAKE_SLOW to the seconds every workflow should take.
"""

import argparse
import asyncio
import json
import os
import struct
import subprocess
from pathlib import Path

from aiohttp import WSMsgType, web
from PIL import Image, ImageDraw, ImageOps

ask = argparse.ArgumentParser()
for name in ("listen", "port", "input-directory", "output-directory"):
    ask.add_argument(f"--{name}")
args, _ = ask.parse_known_args()
IN, OUT, FFMPEG = Path(args.input_directory), Path(args.output_directory), os.environ.get("XORA_FFMPEG", "ffmpeg")
SLOW = float(os.environ.get("FAKE_SLOW", "0"))
sockets: dict[str, web.WebSocketResponse] = {}
history: dict[str, dict] = {}
stop = asyncio.Event()
count = 0
UP = (
    "latent_image", "samples", "latents", "latent", "images", "image", "input", "mask", "video", "source", "upscaled_images",
    "resized_images", "original_image", "pixels", "tiles", "parts",
)  # fmt: skip


class Graph:
    def __init__(self, nodes: dict):
        self.nodes = nodes

    def follow(self, link):
        return self.nodes[link[0]]

    def size(self, node: dict) -> tuple[int, int, int]:
        """Width, height and number of frames that come out of a node."""
        kind, x = node["class_type"], node["inputs"]
        if kind == "LoadImage":
            return *Image.open(IN / x["image"]).size, 1
        if kind == "LoadVideo":
            return seen(IN / x["file"])
        if kind == "ImageFromBatch":
            return *self.size(self.follow(x["image"]))[:2], x["length"]
        if kind == "BatchImagesNode":
            parts = [self.size(self.follow(v)) for v in x.values()]
            return *parts[0][:2], sum(p[2] for p in parts)
        if kind == "FrameInterpolate":
            w, h, n = self.size(self.follow(x["images"]))
            return w, h, (n - 1) * x["multiplier"] + 1
        if "resize_type.width" in x:
            return x["resize_type.width"], x["resize_type.height"], self.size(self.follow(x["input"]))[2]
        if isinstance(x.get("width"), int) and isinstance(x.get("height"), int):
            return x["width"], x["height"], x.get("length", 1)
        for key in UP:
            if isinstance(x.get(key), list):
                return self.size(self.follow(x[key]))
        raise ValueError(f"The size of {kind} is unknown, it has {list(x)}")

    def first_picture(self) -> Image.Image | None:
        for n in self.nodes.values():
            if n["class_type"] == "LoadImage":
                return Image.open(IN / n["inputs"]["image"]).convert("RGB")
        return None

    def files(self) -> None:
        """Every file a workflow names must have arrived."""
        for n in self.nodes.values():
            for key, kind in (("image", "LoadImage"), ("file", "LoadVideo"), ("audio", "LoadAudio")):
                if n["class_type"] == kind and not (IN / n["inputs"][key]).exists():
                    raise web.HTTPBadRequest(text=f"{n['inputs'][key]} is not in the input folder")


def seen(path: Path) -> tuple[int, int, int]:
    import re

    said = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    w, h = re.search(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b", said).groups()
    a, b, c = re.search(r"Duration: (\d+):(\d+):([\d.]+)", said).groups()
    fps = float(re.search(r"([\d.]+) fps", said)[1])
    return int(w), int(h), round((int(a) * 3600 + int(b) * 60 + float(c)) * fps)


def box() -> bytes:
    """A simple 3D box, 1 × 2 × 1, in the middle of the scene."""
    corners = [(x, y, z) for x in (-0.5, 0.5) for y in (-1.0, 1.0) for z in (-0.5, 0.5)]
    sides = [0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3]
    numbers = b"".join(struct.pack("<3f", *c) for c in corners) + b"".join(struct.pack("<H", i) for i in sides)
    table = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3", "min": [-0.5, -1, -0.5], "max": [0.5, 1, 0.5]},
            {"bufferView": 1, "componentType": 5123, "count": 36, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 96}, {"buffer": 0, "byteOffset": 96, "byteLength": 72},
        ],
        "buffers": [{"byteLength": len(numbers)}],
    }  # fmt: skip
    text = json.dumps(table).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(numbers), b"BIN\0") + numbers
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def words(prompt: str, seen: Image.Image | None) -> str:
    if "film shots" in prompt:
        shot = {"title": "She waits", "people": ["Maya"], "place": "Station", "type": "Drama", "frame": "Wide",
                "action": "Maya waits.", "lines": [{"who": "Maya", "text": "You are late."}]}  # fmt: skip
        return "Here it is:\n```json\n" + json.dumps([shot]) + "\n```"
    if "collected for a movie" in prompt and seen and seen.getpixel((seen.width // 2, seen.height // 3))[0] > 240:
        return '<think>Red means a person here.</think>\n{"group": "person", "name": "Woman in red"}'
    if "collected for a movie" in prompt:
        return '{"group": "place", "name": "Empty street"}'
    return "The person looks into the camera, soft light."


def save(g: Graph, node: dict) -> tuple[str, str]:
    """Writes the result of one saving node. Returns the key and file name ComfyUI would report."""
    kind, x = node["class_type"], node["inputs"]
    start = x["filename_prefix"]
    if kind == "SaveImage":
        w, h, _ = g.size(g.follow(x["images"]))
        if g.follow(x["images"])["class_type"] == "MaskToImage":
            im = Image.new("L", (w, h), 0)
            ImageDraw.Draw(im).ellipse((w * 0.2, h * 0.06, w * 0.8, h * 0.98), fill=255)
        else:
            im = g.first_picture()
            im = ImageOps.fit(im, (w, h)) if im else Image.linear_gradient("L").resize((w, h)).convert("RGB")
        name = f"{start}_00001_.png"
        im.save(OUT / name)
        return "images", name
    if kind == "SaveVideo":
        made = g.follow(x["video"])["inputs"]
        w, h, n = g.size(g.follow(made["images"]))
        name = f"{start}_00001_.mov"
        sound = ["-f", "lavfi", "-i", "sine=440:r=48000"] if "audio" in made else []
        fps, film = (
            str(made["fps"]),
            next((v["inputs"]["file"] for v in g.nodes.values() if v["class_type"] == "LoadVideo"), None),
        )
        still = next((v["inputs"]["image"] for v in g.nodes.values() if v["class_type"] == "LoadImage"), None)
        if film:
            seen_as, form = ["-i", str(IN / film)], f"scale={w}:{h},tpad=stop=-1:stop_mode=clone"
        else:
            seen_as = ["-loop", "1", "-r", fps, "-i", str(IN / still)]
            form = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
        subprocess.run(
            [FFMPEG, "-loglevel", "error", "-y", *seen_as, *sound, "-map", "0:v", *(["-map", "1:a"] if sound else []),
             "-vf", form, "-r", fps, "-frames:v", str(n), "-t", str(n / made["fps"]),
             "-c:a", "pcm_s16le", "-c:v", "prores_ks", "-profile:v", "0", str(OUT / name)], check=True,
        )  # fmt: skip
        return "images", name
    if kind == "SaveGLB":
        name = f"{start}_00001_.glb"
        (OUT / name).write_bytes(box())
        return "3d", name
    name = f"{start}_00001_.txt"
    (OUT / name).write_text(words(g.follow(x["text"])["inputs"]["prompt"], g.first_picture()), "utf-8")
    return "text", name


async def tell(client: str, kind: str, **data) -> None:
    if client in sockets:
        await sockets[client].send_json({"type": kind, "data": data})


async def work(pid: str, client: str, g: Graph) -> None:
    try:
        await steps(pid, client, g)
    except Exception as e:
        said = {"prompt_id": pid, "node_type": "stand-in", "exception_type": type(e).__name__, "exception_message": str(e)}
        await tell(client, "execution_error", **said)


async def steps(pid: str, client: str, g: Graph) -> None:
    outputs = {}
    for n, node in g.nodes.items():
        await tell(client, "executing", prompt_id=pid, node=n)
        if "ampler" in node["class_type"]:
            for i in range(4):
                await tell(client, "progress", prompt_id=pid, node=n, value=i + 1, max=4)
                try:
                    await asyncio.wait_for(stop.wait(), max(0.001, SLOW / 4))
                    return await tell(client, "execution_interrupted", prompt_id=pid)
                except TimeoutError:
                    pass
        if node["class_type"].startswith("Save"):
            key, name = await asyncio.to_thread(save, g, node)
            outputs[n] = {key: [{"filename": name, "subfolder": "", "type": "output"}]}
    history[pid] = {"outputs": outputs}
    await tell(client, "execution_success", prompt_id=pid)


async def prompt(req: web.Request) -> web.Response:
    global count
    body = await req.json()
    g = Graph(body["prompt"])
    g.files()
    count += 1
    stop.clear()
    pid = f"p{count}"
    app["work"] = asyncio.create_task(work(pid, body["client_id"], g))
    return web.json_response({"prompt_id": pid, "node_errors": {}})


async def ws(req: web.Request) -> web.WebSocketResponse:
    s = web.WebSocketResponse()
    await s.prepare(req)
    sockets[req.query["clientId"]] = s
    async for m in s:
        if m.type is WSMsgType.ERROR:
            break
    return s


async def ok(req: web.Request) -> web.Response:
    if req.path == "/interrupt":
        stop.set()
    if req.path == "/history":
        history.clear()
    return web.json_response({"exec_info": {"queue_remaining": 0}})


async def look_back(req: web.Request) -> web.Response:
    pid = req.match_info["pid"]
    return web.json_response({pid: history[pid]} if pid in history else {})


app = web.Application(client_max_size=1 << 30)
app.add_routes([
    web.get("/ws", ws), web.post("/prompt", prompt), web.get("/prompt", ok), web.get("/history/{pid}", look_back),
    web.get("/system_stats", ok), web.post("/history", ok), web.post("/queue", ok), web.post("/free", ok),
    web.post("/interrupt", ok),
])  # fmt: skip
web.run_app(app, host="127.0.0.1", port=int(args.port), print=None)
