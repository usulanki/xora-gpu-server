"""The only door of the server. No page, no login. Every request except the clock needs a pass signed by your PC."""

import asyncio
import contextlib
import hashlib
import json
import re
import sys
import time
from collections import deque

from aiohttp import web

from . import PROTOCOL, VERSION
from . import catalog as c
from .jobs import Jobs, now_ms
from .passes import EMPTY_SHA, Gate, No, read_key
from .settings import HERE, KEY

JOB = re.compile(r"^/v1/jobs/([a-z0-9]{6,40})(?:/(start|files|results)(?:/([\w.%-]+))?)?$", re.ASCII)
MODEL = re.compile(r"^/v1/models/(\w{1,20})$", re.ASCII)
SMALL = 8_000_000  # Bytes of a request that is not a file.


class Door:
    def __init__(self, gate: Gate, jobs: Jobs, machine: dict):
        self.gate, self.jobs, self.machine = gate, jobs, machine
        self.refused: deque[dict] = deque(maxlen=200)
        self.coming: dict[str, int] = {}
        self.fetching: asyncio.Task | None = None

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
        if method == "PUT" and path == "/v1/key":
            return await self.new_key(await self.body(req, allow("key")))
        if method == "DELETE" and path == "/v1/memory":
            await self.body(req, allow("wipe"))
            return web.json_response(self.jobs.drop_kept())
        if method == "POST" and (m := MODEL.match(path)):
            await self.body(req, allow("model"))
            return self.install(m[1])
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
            else:
                models[m.id] = {"state": "ready", **m.terms()} if c.have(m.id) else {"state": "missing"}
        return {
            "protocol": PROTOCOL, "version": VERSION, **self.machine, "models": models,
            "refused": list(self.refused)[:20], "kept": sum(map(len, self.jobs.kept.values())),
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

    def install(self, id: str) -> web.Response:
        if id not in c.BY_ID:
            raise No(404, "This server does not know that model")
        if id not in self.coming and not c.have(id):
            self.coming[id] = 0
            before = self.fetching
            self.fetching = asyncio.create_task(self.fetch(id, before))
        return web.json_response({})

    async def fetch(self, id: str, before: asyncio.Task | None) -> None:
        """One download after the other, in a program of its own."""
        try:
            if before:
                await asyncio.wait({before})
            p = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "xora.fetch", id, "--json", cwd=HERE, stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
            )  # fmt: skip
            assert p.stdout
            try:
                while line := await p.stdout.readline():
                    with contextlib.suppress(ValueError, KeyError, TypeError):
                        self.coming[id] = int(json.loads(line)["progress"])
                code = await p.wait()
            finally:
                if p.returncode is None:
                    p.kill()
            print(f"{time.strftime('%H:%M:%S')}  {id} {'is installed' if not code else 'could not be installed'}", flush=True)
        finally:
            self.coming.pop(id, None)

    async def close(self) -> None:
        if self.fetching:
            self.fetching.cancel()
            await asyncio.wait({self.fetching})
