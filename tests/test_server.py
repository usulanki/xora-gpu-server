"""The whole server from the outside, the way Xora on your PC uses it. No graphics card and no model files needed.

pytest -q
"""

import asyncio
import hashlib
import io
import json
import time
import uuid
import wave
from pathlib import Path

import jwt
import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from PIL import Image, ImageDraw
from stand_ins import MISSING

from xora import catalog, flows, pics, train, web, words
from xora.comfy import Comfy
from xora.jobs import Jobs, files_left
from xora.passes import EMPTY_SHA, Gate
from xora.settings import RAM

CODE = "ABCD-EFGH-IJKL-MNOP"
OWN = Ed25519PrivateKey.generate()


def public(key: Ed25519PrivateKey) -> str:
    return key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    ).decode()  # fmt: skip


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def picture(w: int = 320, h: int = 400, colour: str = "#884422") -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (w, h), colour).save(out, "PNG")
    return out.getvalue()


def sound(sec: float = 3) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 24000, 0, "NONE", ""))
        w.writeframes(b"\x00\x10\x00\xf0" * int(12000 * sec))
    return out.getvalue()


async def movie(sec: float = 2, w: int = 320, h: int = 192, fps: int = 24) -> bytes:
    with pics.Room() as r:
        await pics.ffmpeg(
            "-f", "lavfi", "-i", f"testsrc=s={w}x{h}:r={fps}:d={sec}", "-f", "lavfi", "-i", f"sine=300:d={sec}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "o.mp4", cwd=r,
        )  # fmt: skip
        return (r / "o.mp4").read_bytes()


async def facts(data: bytes) -> dict:
    with pics.Room() as r:
        (r / "f").write_bytes(data)
        return await pics.probe(r / "f")


class Pc:
    """Plays Xora on your PC."""

    def __init__(self, client: TestClient):
        self.http, self.key = client, OWN
        self.marks: dict[str, list[str]] = {}  # What the results of the last job said about commercial use.

    def sign(self, method: str, path: str, scope: str, body: bytes = b"", job: str = "server", **change) -> dict:
        now = int(time.time())
        p = {
            "iss": "xora-studio", "aud": CODE, "sub": job, "scope": scope, "req": f"{method} {path}",
            "body": sha(body) if body else EMPTY_SHA, "jti": uuid.uuid4().hex, "iat": now, "exp": now + 60, **change,
        }  # fmt: skip
        return {"Authorization": "Bearer " + jwt.encode(p, self.key, algorithm="EdDSA")}

    async def ask(self, method: str, path: str, scope: str, body: bytes = b"", job: str = "server", good: int = 200):
        r = await self.http.request(method, path, data=body or None, headers=self.sign(method, path, scope, body, job))
        data = await r.read()
        assert r.status == good, data[:300]
        return json.loads(data) if r.content_type == "application/json" else data

    async def send(self, kind: str, model: str, params: dict, files: dict[str, bytes], keep: bool = False) -> str:
        job = uuid.uuid4().hex[:16]
        spec = {
            "protocol": 1, "kind": kind, "model": model, "params": params,
            "files": [
                {"role": r, "sha256": sha(d), "bytes": len(d), "type": "x", **({"keep": True} if keep else {})}
                for r, d in files.items()
            ],
        }  # fmt: skip
        answer = await self.ask("POST", f"/v1/jobs/{job}", "create", json.dumps(spec).encode(), job)
        assert answer["state"] == "receiving"
        by = {sha(d): d for d in files.values()}
        for name in answer["need"]:
            await self.ask("PUT", f"/v1/jobs/{job}/files/{name}", "create", by[name], job)
        await self.ask("POST", f"/v1/jobs/{job}/start", "create", b"", job)
        return job

    async def end(self, job: str, longest: float = 90) -> dict:
        begun, last = time.monotonic(), 0
        while time.monotonic() - begun < longest:
            s = await self.ask("GET", f"/v1/jobs/{job}", "read", b"", job)
            assert s["progress"] >= last, "The bar went back"
            last = s["progress"]
            if s["state"] in ("done", "failed"):
                return s
            await asyncio.sleep(0.05)
        raise AssertionError(f"Too slow: {s}")

    async def do(self, kind: str, model: str, params: dict, files: dict[str, bytes]) -> tuple[dict[str, bytes], dict]:
        """A whole job: send, wait, fetch, wipe. Afterwards nothing may be left in memory."""
        job = await self.send(kind, model, params, files)
        s = await self.end(job)
        assert s["state"] == "done", s
        got = {}
        self.marks = {}
        for r in s["results"]:
            data = await self.ask("GET", f"/v1/jobs/{job}/results/{r['name']}", "read", b"", job)
            assert sha(data) == r["sha256"] and len(data) == r["bytes"]
            self.marks[r["name"]] = r.get("notCommercial", [])
            got[r["name"]] = data
        receipt = await self.ask("DELETE", f"/v1/jobs/{job}", "wipe", b"", job)
        assert receipt["files"] == len({sha(d) for d in files.values()}) + len(got), receipt
        assert receipt["left"] == 0 and receipt["disk"] is False and files_left() == 0
        await self.ask("GET", f"/v1/jobs/{job}", "read", b"", job, good=404)
        return got, s["meta"]


def server(test):
    """Runs an async test with a whole server around it."""

    def run(*args, **more):
        async def inside():
            comfy = Comfy()
            await comfy.start()
            jobs = Jobs(comfy, 24)
            jobs.open()
            machine = {"gpu": "Test card", "vram": 24, "ram": 64}
            door = web.Door(Gate(public(OWN), CODE), jobs, machine)
            client = TestClient(TestServer(door.app()))
            await client.start_server()
            try:
                await test(Pc(client), *args, **more)
            finally:
                await client.close()
                await door.close()
                await jobs.close()
                await comfy.stop()

        asyncio.run(inside())

    run.__name__ = test.__name__
    run.__doc__ = test.__doc__
    return run


# ---------- The door ----------
@server
async def test_passes(pc: Pc):
    """No pass, no answer. A pass works once, for one request, on this server only."""
    r = await pc.http.get("/v1/time")
    assert r.status == 200 and set(await r.json()) == {"now", "protocol"}

    async def no(status: int, why: str, method="GET", path="/v1/info", headers=None, body=None):
        r = await pc.http.request(method, path, headers=headers or {}, data=body)
        said = await r.json()
        assert (r.status, said["error"]) == (status, why)

    info = ("GET", "/v1/info", "read")
    await no(401, "No pass")
    await no(401, "No pass", "DELETE", "/v1/jobs/abcdef12")
    await no(401, "No pass", "GET", "/anything")
    once = pc.sign(*info)
    assert (await pc.http.get("/v1/info", headers=once)).status == 200
    await no(401, "Pass already used", headers=once)
    now = int(time.time())
    await no(401, "Pass has run out", headers=pc.sign(*info, iat=now - 200, exp=now - 100))
    await no(401, "Pass has run out", headers=pc.sign(*info, iat=now - 200, exp=now + 9000))
    await no(401, "Pass is for another server", headers=pc.sign(*info, aud="AAAA-BBBB-CCCC-DDDD"))
    await no(403, "Pass is for something else", headers=pc.sign("DELETE", "/v1/memory", "wipe"))
    await no(403, "Pass is for something else", headers=pc.sign("GET", "/v1/info", "wipe"))
    await no(403, "Pass is for something else", headers=pc.sign(*info, job="abcdef12"))
    await no(400, "Content does not match the pass", headers=pc.sign(*info, body=b"x"))
    await no(404, "Nothing here", path="/anything", headers=pc.sign("GET", "/anything", "read"))
    await no(403, "Pass is for something else", path="/v1/info?x=1", headers=pc.sign("GET", "/v1/info", "read"))
    other = Pc(pc.http)
    other.key = Ed25519PrivateKey.generate()
    await no(401, "Signed by another key", headers=other.sign(*info))
    none = jwt.encode({"iss": "xora-studio", "aud": CODE, "jti": "x"}, None, algorithm="none")
    await no(401, "Signed by another key", headers={"Authorization": f"Bearer {none}"})

    said = await pc.ask(*info)
    assert said["protocol"] == 1 and said["models"]["qwen"]["state"] == "ready" and said["models"]["swap"]["state"] == "missing"
    assert len(said["refused"]) == 13 and said["refused"][0]["why"] == "Signed by another key"
    assert said["refused"][0]["at"] > said["refused"][-1]["at"] - 1 > 1.7e12


@server
async def test_new_key(pc: Pc, tmp_path=Path(RAM)):
    """Only the old key can bring a new one."""
    web.KEY = tmp_path / "key.pub"
    new = Ed25519PrivateKey.generate()
    body = json.dumps({"publicKey": public(new)}).encode()
    await pc.ask("PUT", "/v1/key", "key", b'{"publicKey": "nonsense"}', good=400)
    await pc.ask("PUT", "/v1/key", "key", body)
    await pc.ask("GET", "/v1/info", "read", good=401)
    pc.key = new
    await pc.ask("GET", "/v1/info", "read")
    assert "PUBLIC KEY" in web.KEY.read_text()


@server
async def test_files_and_shape(pc: Pc):
    """Damaged, unknown and missing files, and jobs that are none."""
    data, job = picture(), "abcdef123456"
    path = f"/v1/jobs/{job}"
    spec = {"protocol": 1, "kind": "check", "model": "aura", "params": {"people": [], "place": False},
            "files": [{"role": "subject-0", "sha256": sha(data), "bytes": len(data), "type": "image/png"}]}  # fmt: skip
    for bad in (
        b"[]",
        b"{",
        json.dumps({**spec, "files": [{"role": 1}]}).encode(),
        json.dumps({**spec, "kind": "steal"}).encode(),
    ):
        await pc.ask("POST", path, "create", bad, job, good=400)
    await pc.ask("POST", path, "create", json.dumps({**spec, "protocol": 9}).encode(), job, good=400)
    much = {**spec, "files": [{**spec["files"][0], "bytes": 10**15}]}
    await pc.ask("POST", path, "create", json.dumps(much).encode(), job, good=413)
    for _ in range(2):
        assert await pc.ask("POST", path, "create", json.dumps(spec).encode(), job) == {"state": "receiving", "need": [sha(data)]}
    await pc.ask("POST", f"{path}/start", "create", b"", job, good=409)
    await pc.ask("PUT", f"{path}/files/{sha(data)}", "create", data[:-9], job, good=400)
    await pc.ask("PUT", f"{path}/files/{sha(data)}", "create", data + b"more", job, good=413)
    await pc.ask("PUT", f"{path}/files/{sha(b'other')}", "create", b"other", job, good=400)
    await pc.ask("PUT", f"{path}/files/{sha(data)}", "create", data, job)
    assert (await pc.ask("POST", path, "create", json.dumps(spec).encode(), job))["need"] == []
    await pc.ask("PATCH", path, "create", b"", job, good=405)
    # The face check is not installed in this test, and the job says so in plain words.
    await pc.ask("POST", f"{path}/start", "create", b"", job)
    s = await pc.end(job)
    assert s["state"] == "failed" and "AuraFace" in s["error"] and "not installed" in s["error"]
    await pc.ask("GET", f"{path}/results/none.webp", "read", b"", job, good=404)
    assert (await pc.ask("DELETE", path, "wipe", b"", job))["files"] == 1
    assert (await pc.ask("DELETE", path, "wipe", b"", job))["files"] == 0


@server
async def test_stop_and_keep(pc: Pc):
    """Deleting a running job stops it. Trained files may stay in memory, and leave when asked."""
    pc.comfy = None
    params = {"prompt": "x", "width": 320, "height": 192, "seed": 1, "count": 4, "refs": [], "loras": []}
    lora = train.write({"__metadata__": {"format": "pt"}}, b"")
    params["loras"] = [{"role": "lora-maya", "name": "xora_maya", "weight": 1}]
    job = await pc.send("still", "flux", params, {"lora-maya": lora}, keep=True)
    waiting = await pc.send("still", "flux", {**params, "loras": []}, {})
    while (await pc.ask("GET", f"/v1/jobs/{job}", "read", b"", job))["state"] != "running":
        await asyncio.sleep(0.02)
    assert (await pc.ask("GET", f"/v1/jobs/{waiting}", "read", b"", waiting))["state"] == "waiting"
    begun = time.monotonic()
    receipt = await pc.ask("DELETE", f"/v1/jobs/{job}", "wipe", b"", job)
    assert receipt["left"] == 0 and files_left() == 0 and time.monotonic() - begun < 5
    assert (await pc.ask("DELETE", f"/v1/jobs/{waiting}", "wipe", b"", waiting))["left"] == 0
    assert (await pc.ask("GET", "/v1/info", "read"))["kept"] == len(lora)
    again = await pc.send("still", "flux", {**params, "count": 1}, {"lora-maya": lora}, keep=True)
    assert (await pc.end(again))["state"] == "done"
    assert await pc.ask("DELETE", "/v1/memory", "wipe") | {"at": 0} == {
        "files": 1, "bytes": len(lora), "left": 0, "at": 0, "disk": False,
    }  # fmt: skip
    assert (await pc.ask("GET", "/v1/info", "read"))["kept"] == 0


# ---------- Every kind of job ----------
WHO = {"name": "Maya Sen", "about": "A woman, 27", "style": "Very realistic", "note": ""}
CARD = {*words.VIEWS, "portrait"}


@server
async def test_people(pc: Pc):
    """Cards, a changed character, a look, the 3D figure and an item."""
    face, body = picture(600, 720), picture(500, 1000, "#225577")
    got, _ = await pc.do("cards", "qwen", WHO, {"photo-f1": face, "photo-b1": body, "photo-f3": picture(300, 300)})
    assert set(got) == {f"{k}.webp" for k in CARD}
    assert pics.opened(got["f1.webp"]).size == (960, 1152) and pics.opened(got["b1.webp"]).size == (800, 1536)
    assert pics.opened(got["d1.webp"]).size == (1024, 1024) and pics.opened(got["portrait.webp"]).size == (928, 1152)
    cards = {f"card-{k}": got[f"{k}.webp"] for k in ("f1", "f2", "b1", "b2", "x1")}
    # A new body only: the face pictures come along and do not come back.
    new_body = {"photo-b1": body, **{f"card-{k}": got[f"{k}.webp"] for k in ("f1", "f2", "x1", "d1")}}
    again, _ = await pc.do("cards", "qwen", {**WHO, "part": "body"}, new_body)
    assert set(again) == {*(f"b{n}.webp" for n in range(1, 6)), "portrait.webp"}
    change = {**WHO, "ask": "short red hair", "scope": "Hair", "only": []}
    assert set((await pc.do("edit", "qwen", change, cards))[0]) == {f"{k}.webp" for k in CARD}
    assert set((await pc.do("edit", "qwen", {**change, "only": ["f2", "b2"]}, cards))[0]) == {"f2.webp", "b2.webp"}
    # A body kept apart from the face also comes without the head.
    bare = {f"n{k}.webp" for k in range(1, 6)}
    assert bare < set((await pc.do("cards", "qwen", {**WHO, "apart": True}, {"photo-f1": face, "photo-b1": body}))[0])
    only = {**change, "only": ["f2", "b2"], "apart": True}
    assert set((await pc.do("edit", "qwen", only, cards))[0]) == {"f2.webp", "b2.webp", "n2.webp"}
    items = [
        {"role": f"item-{i}", "name": n, "layer": x}
        for i, (n, x) in enumerate((("Coat", "Outer"), ("Jeans", "Bottom"), ("Hat", "Accessories")))
    ]
    look = {"about": "", "style": "Natural", "note": "", "items": items}
    files = {"f1": face, "b1": body, "b2": body, **{i["role"]: picture(200, 200, "#111") for i in items}}
    assert set((await pc.do("look", "qwen", look, files))[0]) == {
        "b1.webp",
        "b2.webp",
        "b3.webp",
        "b4.webp",
        "b5.webp",
        "portrait.webp",
    }
    # With the other face pictures of the card, those are dressed too.
    sides = {"f2": face, "f7": face, "x2": face, "d1": face, "d4": face, "item-0-back": picture(200, 200, "#111")}
    assert set((await pc.do("look", "qwen", look, {**files, **sides}))[0]) == {
        f"{k}.webp" for k in ("b1", "b2", "b3", "b4", "b5", "f1", "f2", "f7", "x2", "d1", "d4", "portrait")
    }
    # A hair style from four sides, then a look with only hair and lipstick: the clothes stay, the pictures are new.
    hair = (await pc.do("hair", "qwen", {"name": "Waves", "note": "dark"}, {"photo-0": picture(400, 400, "#5a3a22")}))[0]
    assert set(hair) == {"h1.webp", "h2.webp", "h3.webp", "h4.webp"} and pics.opened(hair["h1.webp"]).size == (1024, 1024)
    styled = {**look, "items": [], "lips": {"name": "Classic red", "hex": "#c4161c"}}
    files = {"f1": face, "b1": body, **{f"hair-{i}": hair[f"h{i + 1}.webp"] for i in range(4)}}
    assert "portrait.webp" in (await pc.do("look", "qwen", styled, files))[0]
    glb = (await pc.do("figure", "trellis", {"cm": 166}, {"b1": body, "f1": face}))[0]["figure.glb"]
    table = json.loads(glb[20 : 20 + int.from_bytes(glb[12:16], "little")])
    # The test box is 2 high and stands around 0, so it is scaled by 0.83 and lifted onto the floor.
    assert table["nodes"][-1]["scale"] == [0.83] * 3 and abs(table["nodes"][-1]["translation"][1] - 0.83) < 1e-9
    game = {"cm": 166, "what": "person", "pose": True, "faces": 15_000}
    assert set((await pc.do("figure", "trellis", game, {"b1": body}))[0]) == {"figure.glb", "front.webp"}
    four = {"b1": body, "left": body, "back": body, "right": body}
    got = (await pc.do("figure", "pixal", game, four))[0]
    assert set(got) == {"figure.glb", "front.webp", "left.webp", "back.webp", "right.webp"}
    house = {"cm": 600, "what": "place", "faces": 40_000, "note": ""}
    assert set((await pc.do("figure", "trellis", house, {"b1": face}))[0]) == {"figure.glb", "front.webp"}
    shirt = {"name": "Red shirt", "category": "Shirts", "layer": "Top", "prompt": "silk"}
    assert pics.opened((await pc.do("item", "flux", shirt, {}))[0]["item.webp"]).mode == "RGBA"
    made = (await pc.do("item", "qwen", shirt, {"photo-0": face}))[0]
    assert set(made) == {"item.webp", "left.webp", "right.webp", "back.webp"} and pics.opened(made["back.webp"]).mode == "RGBA"
    many = {f"photo-{i}": picture(300 + 40 * i, 500) for i in range(8)}
    assert "back.webp" in (await pc.do("item", "qwen", shirt, many))[0]
    job = await pc.send("cards", "qwen", WHO, {"photo-f1": face})
    assert "front body" in (await pc.end(job))["error"]
    job = await pc.send("cards", "qwen", WHO, {"photo-f1": b"not a picture", "photo-b1": body})
    assert "cannot be read" in (await pc.end(job))["error"]


@server
async def test_places(pc: Pc):
    """Camera positions from photos and video, another time of day, and the 3D set."""
    keys = ["d0h1r1", "d2h1r1", "d4h2r0", "d7h3r2"]
    place = {"name": "Lantern lane", "style": "Cinematic", "note": "wet street", "tod": "As shot", "views": keys}
    got, _ = await pc.do("views", "angles", place, {"photo-0": picture(900, 600), "photo-1": await movie(1)})
    assert set(got) == {f"{k}.webp" for k in keys} and pics.opened(got["d2h1r1.webp"]).size == (1664, 928)
    views = {f"view-{k}": got[f"{k}.webp"] for k in keys}
    assert set((await pc.do("views", "angles", {**place, "tod": "Dusk"}, views))[0]) == set(got)
    many = {f"view-d{d}h1r{r}": picture(320, 180, f"#{d}{r}4455") for d in range(4) for r in (1, 2)}
    assert (await pc.do("set3d", "mirror", {"name": "Lantern lane"}, many))[0]["set.ply"].startswith(b"ply")


@server
async def test_stills(pc: Pc):
    """Stills with references and trained files, and Playground pictures."""
    refs = [{"role": "place", "what": "place", "name": "Lantern lane"}, {"role": "maya-body", "what": "body", "name": "Maya Sen"},
            {"role": "maya-face", "what": "face", "name": "Maya Sen"}]  # fmt: skip
    lora = train.signed(train.write({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"\0\0\0\0"), "klein-9b")
    still = {"prompt": "She waits. Cinematic look.", "width": 320, "height": 192, "seed": 5, "count": 2, "refs": refs,
             "loras": [{"role": "lora-maya", "name": "xora_maya", "weight": 1}]}  # fmt: skip
    files = {"place": picture(640, 360), "maya-body": picture(), "maya-face": picture(300, 360)}
    got, _ = await pc.do("still", "flux", still, {**files, "lora-maya": lora})
    assert set(got) == {"pic-0.webp", "pic-1.webp"} and pics.opened(got["pic-0.webp"]).size == (480, 288)
    assert pc.marks["pic-0.webp"] == ["FLUX.2 klein 9B"]
    got, _ = await pc.do("still", "qwen", {**still, "loras": [], "prompt": "Anime look."}, files)
    assert pics.opened(got["pic-0.webp"]).size == (320, 192) and not pc.marks["pic-0.webp"]
    job = await pc.send("still", "flux", still, {**files, "lora-maya": train.signed(lora, "klein-4b")})
    assert "FLUX.2 klein 4B" in (await pc.end(job))["error"]
    play = {"prompt": "Dusk", "width": 320, "height": 192, "seed": 1, "count": 3}
    assert len((await pc.do("image", "qwen", play, {"pic-0": picture()}))[0]) == 3
    assert len((await pc.do("image", "flux", {**play, "count": 1}, {}))[0]) == 1


SHOT = {
    "prompt": "<Picture 1> waits at <Picture 2>. Cinematic look.", "width": 320, "height": 192, "seed": 3, "sec": 2, "fps": 24,
    "passes": 1, "sound": True, "loras": [], "voices": [{"role": "voice-maya", "name": "Maya Sen"}],
    "refs": [
        {"role": "place", "what": "place", "name": "Lane"}, {"role": "maya-body", "what": "body", "name": "Maya Sen"},
        {"role": "maya-face", "what": "face", "name": "Maya Sen"},
    ],
}  # fmt: skip


def same(info: dict, sec: float) -> None:
    assert abs(info["sec"] - sec) < 0.06 and info["fps"] == 24 and info["sound"], info


@server
async def test_video(pc: Pc):
    """Takes with H3 and Wan, longer than one pass, and Playground clips."""
    files = {
        "first": picture(320, 192),
        "place": picture(),
        "maya-body": picture(),
        "maya-face": picture(),
        "voice-maya": sound(),
    }
    got, meta = await pc.do("video", "h3", SHOT, files)
    info = await facts(got["take.mp4"])
    same(info, 2)
    assert meta["sec"] == 2 and min(info["w"], info["h"]) == 1088
    MISSING.add("detail")
    pair = train.pack(*[train.write({k: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"\0\0\0\1") for k in "ab"])
    wan = {
        **SHOT,
        "sound": False,
        "voices": [],
        "passes": 2,
        "sec": 3,
        "loras": [{"role": "lora-maya", "name": "xora_maya", "weight": 1}],
        # A video with moments: each pass hears only its own.
        "prompts": ["Part 1 of 2. Moment 1, 0 to 1.5 s: close-up on xora_maya.", "Part 2 of 2. Moment 2, 0 to 1.5 s: wide."],
    }
    got, _ = await pc.do("video", "wan", wan, {"first": picture(320, 192), "last": picture(320, 192), "lora-maya": pair})
    same(await facts(got["take.mp4"]), 3)
    clip = {k: SHOT[k] for k in ("prompt", "width", "height", "seed", "fps", "passes")} | {"sec": 1.5, "sound": True}
    for model in ("h3", "wan"):
        same(await facts((await pc.do("clip", model, clip, {"first": picture(320, 192)}))[0]["take.mp4"]), 1.5)


@server
async def test_talking(pc: Pc):
    """A spoken line and its lips."""
    line = {
        "text": "You are late, and the last train is gone.",
        "lang": "English",
        "feeling": "Calm",
        "sampleText": "Hello there",
    }
    got, meta = await pc.do("speak", "tts", line, {"sample": sound()})
    assert abs(meta["sec"] - len(line["text"]) / 14) < 0.05
    said = got["line.wav"]
    hindi = {**line, "lang": "Hindi", "text": "तुम देर से आए हो।", "sampleText": "नमस्ते। आप कैसे हैं? मैं ठीक हूँ।"}
    assert (await pc.do("speak", "indic", hindi, {"sample": sound(40)}))[0]["line.wav"]
    MISSING.add("detail")
    lips = {"lines": [{"role": "line-0", "name": "Maya", "sec": 1}, {"role": "line-1", "name": "Arjun", "sec": 1}]}
    got, _ = await pc.do("lips", "talk", lips, {"take": await movie(3), "line-0": said, "line-1": sound(1)})
    same(await facts(got["take.mp4"]), 3)
    # Lines of moments start at their second. A speaker out of the picture is heard, but moves no mouth.
    timed = {
        "lines": [
            {"role": "line-0", "name": "Arjun", "sec": 1, "at": 0, "show": False},
            {"role": "line-1", "name": "Maya", "sec": 1, "at": 1.5},
        ]
    }
    got, _ = await pc.do("lips", "talk", timed, {"take": await movie(3), "line-0": sound(1), "line-1": said})
    same(await facts(got["take.mp4"]), 3)


@server
async def test_reading(pc: Pc):
    """Sorting images and reading a script."""
    _, meta = await pc.do("sort", "writer", {"idea": "a night in the city"}, {"img-0": picture(), "img-1": picture(100, 90)})
    assert meta["groups"] == [{"role": f"img-{i}", "group": "place", "name": "Empty street"} for i in range(2)]
    script = {
        "text": "Maya waits at the station.\n\nMAYA: You are late.",
        "lang": "English",
        "people": ["Maya"],
        "places": [],
        "note": "",
    }
    _, meta = await pc.do("script", "writer", script, {})
    assert meta["shots"][0]["lines"] == [{"who": "Maya", "text": "You are late."}]


@server
async def test_training(pc: Pc):
    """Two files for each engine. They name their model, and carry no captions."""
    files = {f"img-{i}": picture(300 + i, 400, f"#4455{i}{i}") for i in range(5)}
    order = {"subject": "person", "trigger": "xora_maya", "note": ""}
    got, meta = await pc.do("train", "h3", {**order, "engine": "h3"}, files)
    assert train.made_for(got["image.safetensors"]) == "klein-9b" and train.made_for(got["video.safetensors"]) == "h3"
    assert b"private" not in got["image.safetensors"] and meta["steps"] == 3800
    assert pc.marks == {"image.safetensors": ["FLUX.2 klein 9B"], "video.safetensors": []}
    got, _ = await pc.do("train", "wan", {**order, "engine": "wan", "subject": "place"}, files)
    assert train.made_for(got["video.safetensors"]) == "wan"
    high, low = train.unpack(got["video.safetensors"])
    assert (
        set(train.head(high)[0])
        == set(train.head(low)[0])
        == {"__metadata__", "blocks.0.lora_A.weight", "blocks.0.lora_B.weight"}
    )
    assert high[-32:] != low[-32:] and len(high) == len(low)
    job = await pc.send("train", "h3", {**order, "engine": "h3"}, {"img-0": picture()})
    assert "at least 4" in (await pc.end(job))["error"]


# ---------- Faces and places ----------
RED, BLUE, OFF = "#ff0000", "#0000ff", "#5aff00"  # Maya, Arjun, and Maya after she drifted.


def person(*colours: str, w: int = 600, h: int = 720, back: str = "#889078") -> bytes:
    """A picture with one disc for each face, side by side."""
    im = Image.new("RGB", (w, h), back)
    step, r = w / len(colours), min(w / len(colours), h) * 0.22
    for i, colour in enumerate(colours):
        x, y = step * (i + 0.5), h * 0.36
        ImageDraw.Draw(im).ellipse((x - r, y - r, x + r, y + r), fill=colour)
    out = io.BytesIO()
    im.save(out, "PNG")
    return out.getvalue()


async def still_movie(picture: bytes, sec: float = 2) -> bytes:
    with pics.Room() as r:
        (r / "p.png").write_bytes(picture)
        await pics.ffmpeg(
            "-loop", "1", "-r", "24", "-i", "p.png", "-f", "lavfi", "-i", "sine=300", "-t", str(sec), "-c:v", "libx264",
            "-preset", "ultrafast", "-crf", "10", "-pix_fmt", "yuv420p", "-c:a", "aac", "o.mp4", cwd=r,
        )  # fmt: skip
        return (r / "o.mp4").read_bytes()


@pytest.mark.usefixtures("painted_faces")
@server
async def test_face_card(pc: Pc):
    """The card says how close it is to the person, and refuses photos of somebody else."""
    good = {"photo-f1": person(RED), "photo-b1": person(RED, w=500, h=1000)}
    _, meta = await pc.do("cards", "qwen", WHO, good)
    assert meta["match"] > 0.95 and meta["pass"] == 0.7
    side = next(k for k in ("f2", "f8") if k in words.VIEWS)
    job = await pc.send("cards", "qwen", WHO, {**good, f"photo-{side}": person(BLUE)})
    assert "another person" in (await pc.end(job))["error"]
    job = await pc.send("cards", "qwen", WHO, {**good, "photo-f1": person("#998877")})
    assert "No face" in (await pc.end(job))["error"]
    _, meta = await pc.do("sort", "writer", {"idea": ""}, {"img-0": person(RED), "img-1": picture(), "img-2": person(RED, w=700)})
    assert [g["name"] for g in meta["groups"]] == ["Person 1", "Empty street", "Person 1"]


@pytest.mark.usefixtures("painted_faces")
@server
async def test_check(pc: Pc):
    """The same face and place pass, a drifted face does not, and nobody seen means not checked."""
    street = person("#889078", w=640, h=360)
    files = {
        "face-maya-0": person(RED), "face-arjun-0": person(BLUE), "place": street, "subject-0": person(RED, w=640, h=360),
        "subject-1": await still_movie(person(OFF, w=640, h=360)), "subject-2": person(RED, BLUE, w=640, h=360, back="#203050"),
    }  # fmt: skip
    _, meta = await pc.do("check", "aura", {"people": ["maya", "arjun"], "place": True}, files)
    first, second, third = meta["scores"]
    assert first["faces"]["maya"] > 0.95 and first["faces"]["arjun"] is None and first["place"] > 0.9
    assert 0.3 < second["faces"]["maya"] < 0.6 and second["faces"]["arjun"] is None
    assert third["faces"]["maya"] > 0.95 and third["faces"]["arjun"] > 0.95 and third["place"] < 0.5
    _, meta = await pc.do("check", "aura", {"people": ["maya"], "place": False}, {**files, "subject-0": street})
    assert meta["scores"][0] == {"faces": {"maya": None}, "place": None}


@pytest.mark.usefixtures("painted_faces")
@server
async def test_repair(pc: Pc):
    """Only the face changes. Length, size and sound stay."""
    MISSING.add("detail")
    before = await still_movie(person(OFF, w=640, h=360))
    got, _ = await pc.do("repair", "aura", {"people": ["maya"]}, {"take": before, "face-maya-0": person(RED)})
    info = await facts(got["take.mp4"])
    same(info, 2)
    assert (info["w"], info["h"]) == (640, 360) and pc.marks["take.mp4"] == ["HyperSwap"]
    old, new = [np.asarray(pics.rgb((await pics.frames_of(x, 1))[0]), int) for x in (before, got["take.mp4"])]
    moved = np.abs(old - new).max(2)
    x, y, r = 320, round(360 * 0.36), round(360 * 0.22)
    assert moved[y - r // 2 : y + r // 2, x - r // 2 : x + r // 2].mean() > 20, "The face did not change"
    assert moved[:, : x - 3 * r].mean() < 4 and moved[:, x + 3 * r :].mean() < 4, "The rest of the picture changed"
    job = await pc.send("repair", "aura", {"people": ["maya"]}, {"take": await movie(1), "face-maya-0": person("#776655")})
    assert "cannot be repaired" in (await pc.end(job))["error"]


@pytest.mark.usefixtures("painted_faces")
@server
async def test_two_speakers(pc: Pc):
    """Each voice moves its own mouth: Arjun stands on the left here, although Maya speaks first."""
    from xora import kinds

    MISSING.add("detail")
    seen, before = [], kinds.speakers

    async def listen(*args):
        seen.append(await before(*args))
        return seen[-1]

    kinds.speakers = listen
    try:
        lines = [
            {"role": "line-0", "name": "Maya", "sec": 1, "who": "maya"},
            {"role": "line-1", "name": "Arjun", "sec": 1, "who": "arjun"},
        ]
        files = {"take": await still_movie(person(BLUE, RED, w=640, h=360), 3), "line-0": sound(1), "line-1": sound(1.2)}
        faces = {"face-maya-0": person(RED), "face-arjun-0": person(BLUE)}
        same(await facts((await pc.do("lips", "talk", {"lines": lines}, {**files, **faces}))[0]["take.mp4"]), 3)
        assert seen[-1][0][0] > 200 and seen[-1][1] == (0, seen[-1][0][0]), seen
        # Without faces to compare, the first speaker is the one on the left.
        await pc.do("lips", "talk", {"lines": [{k: v for k, v in x.items() if k != "who"} for x in lines]}, files)
        assert seen[-1][0][0] == 0
    finally:
        kinds.speakers = before


@pytest.mark.usefixtures("painted_faces")
@server
async def test_real_still(pc: Pc):
    """Light, faces and detail after a still in a realistic style."""
    refs = [{"role": "place", "what": "place", "name": "Lane"}, {"role": "maya-body", "what": "body", "name": "Maya"},
            {"role": "maya-face", "what": "face", "name": "Maya"}]  # fmt: skip
    still = {
        "prompt": "She waits. Very realistic look.",
        "width": 640,
        "height": 384,
        "seed": 5,
        "count": 1,
        "refs": refs,
        "loras": [],
    }
    files = {"place": person(OFF, w=640, h=360), "maya-body": person(RED), "maya-face": person(RED)}
    got, _ = await pc.do("still", "flux", still, files)
    assert pics.opened(got["pic-0.webp"]).size == (960, 576)


# ---------- Small parts ----------
def test_every_picture_of_a_person_stays_large():
    """On a sheet with others a picture keeps the pixels it would have alone, so skin and hair stay readable."""
    card = lambda: Image.new("RGB", (1216, 1600), (90, 90, 90))  # noqa: E731
    for n, across, down in ((1, 1, 1), (2, 2, 1), (4, 4, 1), (5, 3, 2), (8, 4, 2)):
        im = pics.person_sheet([card() for _ in range(n)], 1_000_000)
        one = (im.width / across) * (im.height / down)
        assert 0.9e6 < one < 1.06e6, (n, im.size)
        assert n == 1 or not (im.width % 32 or im.height % 32), "H3 takes a sheet as it is"
    assert pics.person_sheet([card()], 9_000_000).size == (1216, 1600), "never drawn larger than it is"


async def test_a_part_that_came_out_darker_is_corrected():
    """Each part of a long video starts from the last frame of the one before, so darker skin would add up."""
    given = picture(320, 192, "#c89678")
    given = pics.opened(given).convert("RGB")
    dark = pics.tint(given, (0.93, 0.92, 0.91))
    gain = pics.drift(given, dark)
    assert gain and all(1.05 < k < 1.12 for k in gain)
    assert pics.drift(given, given) is None, "nothing to correct"
    assert pics.drift(given, Image.new("RGB", (320, 192), (0, 0, 0))) is None
    half = Image.new("RGB", (320, 192), (250, 250, 250))
    half.paste((10, 10, 10), (0, 0, 160, 192))
    assert pics.drift(half, half.transpose(Image.Transpose.FLIP_LEFT_RIGHT)) is None, "another picture"


def test_a_long_h3_shot_keeps_to_its_seconds():
    """Every part gives the frames of its own seconds, so later moments and words are not late."""
    assert flows.h3_share([4, 4, 4]) == [96, 97, 97] and flows.h3_share([5]) == [120]
    for longs in ([3, 3.5, 4.2], [10 / 3] * 3):
        keep = flows.h3_share(longs)
        assert sum(keep) - (len(keep) - 1) == round(sum(longs) * 24)
        assert all(flows.h3_frames(k / 24) >= k for k in keep)


def test_the_licence_is_the_one_of_the_files_that_are_here(monkeypatch):
    flux, kit = catalog.BY_ID["flux"], catalog.BY_ID["train-flux"]
    assert flux.terms()["commercial"] == kit.terms()["commercial"] == "no"
    monkeypatch.setattr(catalog.File, "here", lambda self: "9b" not in self.name)
    monkeypatch.setattr(catalog.Repo, "here", lambda self: "8B" not in self.repo)
    assert flux.terms() == {"name": "FLUX.2 klein 4B", "licence": "Apache 2.0", "commercial": "yes"}
    assert kit.terms()["commercial"] == "yes" and catalog.klein()[2] == "klein-4b"


def test_each_training_kit_brings_only_what_its_engine_needs(monkeypatch):
    h3, wan, stills = (catalog.BY_ID[k] for k in ("train-h3", "train-wan", "train-flux"))
    names = lambda m: {getattr(x, "path", x.repo) for x in m.files}  # noqa: E731
    assert not any("wan" in n.lower() or "klein" in n.lower() or "Qwen3" in n for n in names(h3))
    assert not any("h3" in n.lower() or "klein" in n.lower() for n in names(wan))
    assert catalog.kit_for("h3") == "train-h3" and catalog.kit_for("wan") == "train-wan"
    assert catalog.KITS["trainer"] == ("train-h3", "train-wan", "train-flux")
    # What the H3 engine brought already is not counted again: the H3 kit is then about 6 GB.
    monkeypatch.setattr(catalog.File, "here", lambda self: self in catalog.BY_ID["h3"].files)
    monkeypatch.setattr(catalog.Repo, "here", lambda self: False)
    assert 5 < catalog.missing_gb(h3) < 7, catalog.missing_gb(h3)
    assert stills.env == h3.env == wan.env == "train", "one training program for all kits"


def test_one_install_brings_several_models_together_and_shared_files_once(monkeypatch, tmp_path):
    from xora import envs, fetch

    sha = hashlib.sha256(b"x").hexdigest()
    monkeypatch.setitem(catalog.PINS, "t/t", {"rev": "r", "files": {f"f{n}": [1, sha] for n in range(8)}})
    monkeypatch.setattr(fetch, "MODELS", tmp_path)
    monkeypatch.setattr(catalog, "MODELS", tmp_path)
    monkeypatch.setattr(fetch, "part_of", lambda f: tmp_path / "in")
    files = [catalog.File("t/t", f"f{n}", "unet") for n in range(8)]
    a = catalog.Model("a", "A", "", "", "", "yes", tuple(files[:5]))
    b = catalog.Model("b", "B", "", "", "", "yes", tuple(files[3:]), env="train")
    asked, live, most = [], [0], [0]

    def download(f):
        asked.append(f.path)
        live[0] += 1
        most[0] = max(most[0], live[0])
        time.sleep(0.2)
        live[0] -= 1
        (tmp_path / "in").mkdir(exist_ok=True)
        (tmp_path / "in" / f.path).write_bytes(b"x")
        return tmp_path / "in" / f.path

    monkeypatch.setattr(fetch, "download", download)
    monkeypatch.setattr(envs, "make", lambda env: None)
    said = []
    monkeypatch.setattr(fetch, "report", lambda **w: said.append(w))
    assert fetch.Fetch([a, b]).run() == {}
    assert sorted(asked) == [f"f{n}" for n in range(8)], "the shared files came once"
    assert most[0] > 1, "files arrive at the same time"
    assert all(f.here() for f in files) and {w["model"] for w in said if w.get("ready")} == {"a", "b"}
    assert web.MODEL.match("/v1/models/h3,aura,train-h3")[1] == "h3,aura,train-h3"
    assert not web.MODEL.match("/v1/models/h3,../x")


def test_uninstall_deletes_only_what_no_other_model_needs(monkeypatch, tmp_path):
    sha = hashlib.sha256(b"x").hexdigest()
    monkeypatch.setitem(catalog.PINS, "t/t", {"rev": "r", "files": {f"f{n}": [1, sha] for n in range(4)}})
    monkeypatch.setattr(catalog, "MODELS", tmp_path)
    monkeypatch.setattr(catalog, "BIG", tmp_path)
    monkeypatch.setitem(catalog.PINS, "o/r", {"rev": "r"})
    f0, f1, f2, f3 = (catalog.File("t/t", f"f{n}", "unet") for n in range(4))
    repo = catalog.Repo("o/r", 2.0)
    a = catalog.Model("a", "A", "", "", "", "yes", (f0, f1, repo))
    b = catalog.Model("b", "B", "", "", "", "yes", (f1, f2))
    d = catalog.Model("d", "D", "", "", "", "yes", (f0, f3))  # f3 never came, so D is not installed.
    monkeypatch.setattr(catalog, "ALL", [a, b, d])
    (tmp_path / "unet").mkdir()
    for x in (f0, f1, f2):
        x.full.write_bytes(b"x")
    mine = tmp_path / "unet" / "my-own.safetensors"
    mine.write_bytes(b"x")
    folder = tmp_path / "hf" / "hub" / "models--o--r"
    folder.mkdir(parents=True)
    repo.mark.parent.mkdir(parents=True)
    repo.mark.write_text("x")
    assert not repo.here(), "marked, but its files are somewhere else"
    (folder / "snapshots" / "r").mkdir(parents=True)
    assert catalog.owned(a)[0] == [f0, repo] and catalog.owned(a)[2] == ["B"]
    assert catalog.owned(a, coming=["d"])[0] == [repo], "a model on its way needs its files too"
    assert catalog.uninstall(a) > 2
    assert not a.here() and not f0.here() and not folder.exists() and b.here() and mine.exists()
    catalog.uninstall(b)
    assert not f1.here() and not f2.here() and mine.exists()


def test_pack_keeps_the_numbers():
    a, b = (train.write({"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}, bytes(range(n, n + 8))) for n in (0, 8))
    high, low = train.unpack(train.pack(a, b))
    assert high[train.head(high)[1] :] == bytes(range(8)) and low[train.head(low)[1] :] == bytes(range(8, 16))
    for broken in (b"", b"\xff" * 40, b"\x05\0\0\0\0\0\0\0{{{{{"):
        with pytest.raises(train.Failed):
            train.head(broken)


def test_words_are_cut_at_a_phrase():
    text = "Good evening. The train is late, again. We should walk home now, before it rains."
    assert pics.cut_words(text, 0.5) == "Good evening. The train is late, again."
    assert pics.cut_words("one two three four", 0.45) == "one two"
    assert pics.cut_words("", 0.5) == ""


def test_long_videos_are_cut_and_joined_without_losing_frames():
    async def go():
        parts = await pics.split(await movie(8), 81, 5)
        assert len(parts) == 3
        info = await facts(await pics.blend(parts, 24, 5))
        assert round(info["sec"] * 24) == 192

    asyncio.run(go())
