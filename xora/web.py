"""The only door of the server. No page, no login. Every request except the clock needs a pass signed by your PC."""

import asyncio
import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import deque

from aiohttp import web

from . import PROTOCOL, VERSION
from . import catalog as c
from . import community
from .jobs import Jobs, now_ms
from .meter import Meter
from .passes import EMPTY_SHA, Gate, No, read_key
from .settings import BIG, COMFY, HERE, KEY, MODELS, QWEN21

JOB = re.compile(r"^/v1/jobs/([a-z0-9]{6,40})(?:/(start|files|results)(?:/([\w.%-]+))?)?$", re.ASCII)
# One model, or several separated by commas: those come together, see fetch.py.
MODEL = re.compile(r"^/v1/models/([\w-]{1,20}(?:,[\w-]{1,20}){0,39})$", re.ASCII)
LORA = re.compile(r"^/v1/loras/([a-z0-9][a-z0-9_-]{0,39})$", re.ASCII)
SMALL = 8_000_000  # Bytes of a request that is not a file.


def setup() -> dict:
    """What the server itself is built from, for the setup box on the Engines screen."""
    from . import envs

    disk = shutil.disk_usage(MODELS if MODELS.exists() else BIG if BIG.exists() else "/")
    comfy = COMFY / ".xora-version"
    return {
        "tools": {t: bool(shutil.which(t)) for t in ("git", "curl", "ffmpeg")}
        | {"uv": bool(shutil.which("uv") or (BIG / "bin" / "uv").exists())},
        "comfy": comfy.read_text().strip() if comfy.exists() else None,
        "envs": {e: (envs.ENVS / e / ".xora-ready").exists() for e in envs.VERSION},
        "token": bool(os.environ.get("HF_TOKEN") or (BIG / "hf" / "token").exists()),
        "folder": str(BIG),
        "free": round(disk.free / 1e9, 1),
        "total": round(disk.total / 1e9, 1),
    }


class Door:
    def __init__(self, gate: Gate, jobs: Jobs, machine: dict):
        self.gate, self.jobs, self.machine = gate, jobs, machine
        self.refused: deque[dict] = deque(maxlen=200)
        self.coming: dict[str, int] = {}
        # Why a model could not be installed the last time, until it is asked for again.
        self.failed: dict[str, str] = {}
        self.fetching: asyncio.Task | None = None
        # Community LoRAs on their way, by source: how far, or why they could not come.
        self.loras: dict[str, dict] = {}
        self.meter = Meter()

    def app(self) -> web.Application:
        app = web.Application(client_max_size=SMALL)
        app.router.add_route("*", "/{path:.*}", self.handle)
        return app

    async def handle(self, req: web.Request) -> web.StreamResponse:
        try:
            return await self.answer(req)
        except No as e:
            if e.status in (401, 403):
                self.refused.appendleft({"at": now_ms(), "why": str(e), "ip": req.remote or ""})
            return web.json_response({"error": str(e)}, status=e.status)
        except (ConnectionError, asyncio.CancelledError):
            raise
        except Exception as e:
            print(f"{time.strftime('%H:%M:%S')}  A request failed: {type(e).__name__}", flush=True)
            return web.json_response({"error": "The server stumbled"}, status=500)

    # ---------- Reading ----------
    async def body(self, req: web.Request, pass_: dict, most: int = SMALL) -> bytes:
        """The content of a request, checked against its pass while it comes in."""
        parts, size, sum_ = [], 0, hashlib.sha256()
        async for piece in req.content.iter_chunked(1 << 20):
            size += len(piece)
            if size > most:
                raise No(413, "This is larger than agreed")
            sum_.update(piece)
            parts.append(piece)
        self.gate.matches(pass_, sum_.hexdigest() if size else EMPTY_SHA)
        return b"".join(parts)

    async def answer(self, req: web.Request) -> web.StreamResponse:
        path, method = req.raw_path, req.method
        if method == "GET" and path == "/v1/time":
            return web.json_response({"now": time.time(), "protocol": PROTOCOL})

        def allow(scope: str, job: str = "server") -> dict:
            return self.gate.check(req.headers.get("Authorization"), method, path, scope, job)

        if method == "GET" and path == "/v1/info":
            await self.body(req, allow("read"))
            return web.json_response(self.info())
        if method == "GET" and path == "/v1/metrics":
            await self.body(req, allow("read"))
            return web.json_response(await self.meter.read())
        if method == "PUT" and path == "/v1/key":
            return await self.new_key(await self.body(req, allow("key")))
        if method == "DELETE" and path == "/v1/memory":
            await self.body(req, allow("wipe"))
            return web.json_response(self.jobs.drop_kept())
        if method == "POST" and (m := MODEL.match(path)):
            await self.body(req, allow("model"))
            return self.install(m[1].split(","))
        if method == "DELETE" and (m := MODEL.match(path)):
            await self.body(req, allow("model"))
            return await self.uninstall(m[1])
        if method == "GET" and path == "/v1/loras":
            await self.body(req, allow("read"))
            return web.json_response({"loras": community.listed(), "coming": list(self.loras.values())})
        if method == "POST" and path == "/v1/loras":
            return self.add_lora(await self.body(req, allow("model")))
        if method == "DELETE" and (m := LORA.match(path)):
            await self.body(req, allow("model"))
            return web.json_response({"removed": community.remove(m[1])})
        m = JOB.match(path)
        if not m:
            allow("read")
            raise No(404, "Nothing here")
        return await self.job(req, allow, *m.groups())

    async def job(self, req: web.Request, allow, id: str, part: str | None, name: str | None) -> web.StreamResponse:
        jobs = self.jobs
        match req.method, part:
            case "POST", None:
                data = await self.body(req, allow("create", id))
                try:
                    spec = json.loads(data)
                except ValueError:
                    raise No(400, "This is not a job") from None
                return web.json_response(jobs.create(id, spec))
            case "PUT", "files" if name:
                pass_, job = allow("create", id), jobs.get(id)
                if job.state != "receiving":
                    raise No(409, "This job has already started")
                data = await self.body(req, pass_, jobs.size_of(job, name))
                if hashlib.sha256(data).hexdigest() != name:
                    raise No(400, "The file arrived damaged")
                jobs.put(job, name, data)
                return web.json_response({})
            case "POST", "start":
                await self.body(req, allow("create", id))
                return web.json_response(jobs.start(jobs.get(id)))
            case "GET", None:
                await self.body(req, allow("read", id))
                return web.json_response(jobs.get(id).status())
            case "GET", "results":
                await self.body(req, allow("read", id))
                data = jobs.get(id).out.get(name or "")
                if data is None:
                    raise No(404, "No such result")
                return web.Response(body=data, content_type="application/octet-stream")
            case "DELETE", None:
                await self.body(req, allow("wipe", id))
                return web.json_response(await jobs.wipe(id))
        raise No(405, "Not allowed")

    # ---------- About the server ----------
    def info(self) -> dict:
        models = {}
        for m in c.ALL:
            if m.id in self.coming:
                models[m.id] = {"state": "downloading", "progress": self.coming[m.id]}
            elif c.have(m.id):
                models[m.id] = {"state": "ready", **m.terms()}
            else:
                # A missing engine says how much it still needs, without what other engines brought already.
                models[m.id] = {"state": "missing", "gb": round(c.missing_gb(m), 1)}
                if m.id in self.failed:
                    models[m.id]["error"] = self.failed[m.id]
            models[m.id]["parts"] = c.parts(m)
            # What uninstalling it makes free. Files that other models need stay.
            _, gb, shared = c.owned(m, self.coming)
            models[m.id] |= {"frees": round(gb, 2), "shared": shared}
        return {
            "protocol": PROTOCOL, "version": VERSION, **self.machine, "models": models,
            "refused": list(self.refused)[:20], "kept": sum(map(len, self.jobs.kept.values())),
            # Which Qwen draws: 2.1 Turbo only when the server was started with it and has it.
            "qwen": "2.1" if QWEN21 and c.have("qwen21") else "2511",
            "setup": setup(),
        }  # fmt: skip

    async def new_key(self, body: bytes) -> web.Response:
        """Your PC has a new key, for example after a new PIN. Only the old key can bring the new one."""
        try:
            pem = json.loads(body)["publicKey"]
            key = read_key(pem)
        except Exception:
            raise No(400, "This is not a key") from None
        KEY.write_text(pem.strip() + "\n")
        self.gate.key = key
        return web.json_response({})

    def install(self, ids: list[str]) -> web.Response:
        """Starts bringing these models, all together. "trainer" means the three training kits."""
        ids = [k for i in ids for k in c.KITS.get(i, (i,))]
        if any(i not in c.BY_ID for i in ids):
            raise No(404, "This server does not know that model")
        new = [i for i in dict.fromkeys(ids) if i not in self.coming and not c.have(i)]
        if new:
            for i in new:
                self.coming[i] = 0
                self.failed.pop(i, None)
            before = self.fetching
            self.fetching = asyncio.create_task(self.fetch(new, before))
        return web.json_response({})

    async def uninstall(self, id: str) -> web.Response:
        """Deletes the files of one model, except those another installed model needs."""
        m = c.BY_ID.get(id)
        if not m:
            raise No(404, "This server does not know that model")
        if self.coming or (self.fetching and not self.fetching.done()):
            raise No(409, "The server is still downloading. Uninstall when it is done.")
        if self.jobs.busy():
            raise No(409, "The server is working. Uninstall when the queue is empty.")
        mine, _, shared = c.owned(m)
        if not mine:
            raise No(409, f"Its files are also used by {', '.join(shared)}. Uninstall that first." if shared else "It is not installed.")
        await self.jobs.let_go()
        gb = await asyncio.to_thread(c.uninstall, m)
        self.failed.pop(id, None)
        print(f"{time.strftime('%H:%M:%S')}  {m.name} is uninstalled, {gb:.1f} GB are free again", flush=True)
        return web.json_response({"gb": round(gb, 2)})

    async def fetch(self, ids: list[str], before: asyncio.Task | None) -> None:
        """The models of one request come together, in a program of their own. A later request waits for it."""
        try:
            if before:
                await asyncio.wait({before})
            print(f"{time.strftime('%H:%M:%S')}  Installing {', '.join(c.BY_ID[i].name for i in ids)}", flush=True)
            p = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "xora.fetch", *ids, "--json", cwd=HERE, stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
            )  # fmt: skip
            assert p.stdout
            try:
                while line := await p.stdout.readline():
                    with contextlib.suppress(ValueError, KeyError, TypeError, AttributeError):
                        said = json.loads(line)
                        i = said.get("model", ids[0])
                        if said.get("error"):
                            self.failed[i] = str(said["error"])[:300]
                            self.coming.pop(i, None)
                        elif i in self.coming:
                            self.coming[i] = int(said["progress"])
                await p.wait()
            finally:
                if p.returncode is None:
                    p.kill()
            for i in ids:
                ok = c.have(i)
                if not ok and i not in self.failed:
                    self.failed[i] = "It could not be installed. Look at the server window, then try again."
                print(f"{time.strftime('%H:%M:%S')}  {c.BY_ID[i].name} {'is installed' if ok else 'could not be installed'}", flush=True)
        finally:
            for i in ids:
                self.coming.pop(i, None)

    def add_lora(self, body: bytes) -> web.Response:
        """Starts bringing a community LoRA: {"source": link, "name": optional, "weight": optional}."""
        try:
            ask = json.loads(body)
            source = str(ask["source"]).strip()
            name = community.name_of(str(ask["name"])) if ask.get("name") else None
            weight = float(ask.get("weight", 1.0))
        except (ValueError, KeyError, TypeError):
            raise No(400, "Say where the LoRA is") from None
        if not source or len(source) > 600:
            raise No(400, "Say where the LoRA is")
        if self.loras.get(source, {}).get("state") == "downloading":
            return web.json_response({})
        self.loras[source] = {"source": source, "state": "downloading", "progress": 0}
        before = self.fetching
        self.fetching = asyncio.create_task(self.fetch_lora(source, name, weight, before))
        return web.json_response({})

    async def fetch_lora(self, source: str, name: str | None, weight: float, before: asyncio.Task | None) -> None:
        """One download after the other, like the models, in a program of its own."""
        coming = self.loras[source]
        try:
            if before:
                await asyncio.wait({before})
            more = [*(["--name", name] if name else []), "--weight", str(weight)]
            p = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "xora.community", "add", source, *more, "--json", cwd=HERE,
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            )  # fmt: skip
            assert p.stdout
            try:
                while line := await p.stdout.readline():
                    with contextlib.suppress(ValueError, KeyError, TypeError):
                        said = json.loads(line)
                        if "error" in said:
                            coming["error"] = str(said["error"])[:300]
                        if "progress" in said:
                            coming["progress"] = int(said["progress"])
                code = await p.wait()
            finally:
                if p.returncode is None:
                    p.kill()
            if code:
                coming.update(state="failed", error=coming.get("error") or "It could not be added. Try again.")
            else:
                self.loras.pop(source, None)
            print(f"{time.strftime('%H:%M:%S')}  LoRA {source} {'is added' if not code else 'could not be added'}", flush=True)
        except asyncio.CancelledError:
            self.loras.pop(source, None)
            raise

    async def close(self) -> None:
        if self.fetching:
            self.fetching.cancel()
            await asyncio.wait({self.fetching})
