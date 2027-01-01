"""Runs ComfyUI in the background, without its page, and hands it one workflow at a time.

ComfyUI listens on this machine only. Its input, output, temp and user folders are in memory.
"""

import asyncio
import contextlib
import json
import os
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path

import aiohttp

from .settings import COMFY, COMFY_PORT, MODELS, RAM, python


class Failed(Exception):
    """Something the user should read. Everything else becomes a general message."""


class Out:
    """One output of a node, used as an input of another."""

    def __init__(self, node: str, slot: int = 0):
        self.node, self.slot = node, slot

    def __getitem__(self, slot: int) -> "Out":
        return Out(self.node, slot)

    def link(self) -> list:
        return [self.node, self.slot]


DRAWERS = ("KSampler", "KSamplerAdvanced", "SamplerCustomAdvanced")
LOADERS = ("UNETLoader", "CLIPLoader", "VAELoader", "LoraLoaderModelOnly")


class Flow:
    """A ComfyUI workflow, written as code: flow("VAEDecode", samples=x, vae=v)."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict] = {}
        self.wanted: dict[str, str] = {}

    def __call__(self, kind: str, more: dict | None = None, **inputs) -> Out:
        node = str(len(self.nodes) + 1)
        every = {**inputs, **(more or {})}
        self.nodes[node] = {
            "class_type": kind,
            "inputs": {k: v.link() if isinstance(v, Out) else v for k, v in every.items() if v is not None},
        }
        return Out(node)

    def loads(self) -> dict[str, dict]:
        """The steps that bring models from the disk, with the LoRAs on them."""
        found: dict[str, dict] = {}
        for id, n in self.nodes.items():
            links = [v[0] for v in n["inputs"].values() if isinstance(v, list)]
            if n["class_type"] in LOADERS and all(x in found for x in links):
                found[id] = n
        return found

    def keep(self, loads: dict[str, dict]) -> None:
        """Names models of an earlier workflow without using them. ComfyUI forgets every model that the workflow at hand
        does not name, and reads it from the disk again for the next picture: some 20 GB after each small step between."""
        for id, n in loads.items():
            inputs = {k: [f"keep-{v[0]}", v[1]] if isinstance(v, list) else v for k, v in n["inputs"].items()}
            self.nodes[f"keep-{id}"] = {**n, "inputs": inputs}

    def _save(self, name: str, kind: str, **inputs) -> None:
        # A new prefix every time: ComfyUI skips a saving step it has seen before.
        node = self(kind, filename_prefix=f"x{uuid.uuid4().hex[:12]}", **inputs)
        self.wanted[name] = node.node

    def pictures(self, name: str, images: Out) -> None:
        self._save(name, "SaveImage", images=images)

    def movie(self, name: str, images: Out, fps: float, audio: Out | None = None) -> None:
        """ProRes, so that later steps do not lose quality."""
        video = self("CreateVideo", images=images, fps=float(fps), audio=audio)
        node = self(
            "SaveVideo",
            {"format": "mov", "format.codec": "prores"},
            video=video,
            filename_prefix=f"x{uuid.uuid4().hex[:12]}",
        )
        self.wanted[name] = node.node

    def model_3d(self, name: str, mesh: Out) -> None:
        self._save(name, "SaveGLB", mesh=mesh)

    def words(self, name: str, text: Out) -> None:
        self._save(name, "SaveText", text=text, format="txt")


Tell = Callable[[float], None]
# Said when the graphics card is full. Only this error gets one more try, after everything is unloaded.
GPU_FULL = "The graphics memory of this server is too small for this step."


class Comfy:
    def __init__(self) -> None:
        self.base = f"http://127.0.0.1:{COMFY_PORT}"
        self.client = uuid.uuid4().hex
        self.process: asyncio.subprocess.Process | None = None
        self.web: aiohttp.ClientSession | None = None
        self.last: list[str] = []
        self.busy: str | None = None

    # ---------- Starting and stopping ----------
    async def start(self) -> None:
        for d in ("in", "out", "temp", "user", "loras"):
            (RAM / d).mkdir(parents=True, exist_ok=True)
        # A server set up without models (install.sh none) has no models folder yet, and ComfyUI wants one.
        MODELS.mkdir(parents=True, exist_ok=True)
        # Your trained files are read from memory, next to the public add-ons on the disk.
        paths = RAM / "paths.yaml"
        paths.write_text(json.dumps({"xora": {"base_path": str(RAM), "loras": "loras"}}))
        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "DO_NOT_TRACK": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TMPDIR": str(RAM / "temp"),
        }
        self.process = await asyncio.create_subprocess_exec(
            str(python("main")), "main.py",
            "--listen", "127.0.0.1", "--port", str(COMFY_PORT),
            "--models-directory", str(MODELS),
            "--input-directory", str(RAM / "in"), "--output-directory", str(RAM / "out"),
            "--temp-directory", str(RAM / "temp"), "--user-directory", str(RAM / "user"),
            "--database-url", "sqlite:///:memory:",
            "--disable-metadata", "--disable-auto-launch", "--disable-all-custom-nodes", "--offline",
            # The face tools of the server share the card with ComfyUI, so a little stays free for them.
            "--reserve-vram", "1.5", "--preview-method", "none", "--extra-model-paths-config", str(paths),
            cwd=COMFY, env=env, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )  # fmt: skip
        self._reading = asyncio.create_task(self._read())
        self.web = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, connect=10))
        for _ in range(600):
            if self.process.returncode is not None:
                raise Failed("ComfyUI stopped while starting:\n" + "\n".join(self.last[-15:]))
            with contextlib.suppress(aiohttp.ClientError, OSError):
                async with self.web.get(self.base + "/system_stats") as r:
                    if r.status == 200:
                        return
            await asyncio.sleep(0.5)
        raise Failed("ComfyUI did not start within 5 minutes.")

    async def _read(self) -> None:
        """Keeps the last lines in memory for an error message. Nothing is written to a log file."""
        assert self.process and self.process.stdout
        while line := await self.process.stdout.readline():
            self.last = [*self.last[-60:], line.decode(errors="replace").rstrip()]

    async def stop(self) -> None:
        if self.web:
            await self.web.close()
        if self.process and self.process.returncode is None:
            self.process.terminate()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.process.wait(), 15)
            if self.process.returncode is None:
                self.process.kill()

    async def alive(self) -> None:
        if self.process and self.process.returncode is not None:
            await self.stop()
            await self.start()

    # ---------- One workflow ----------
    async def run(self, flow: Flow, tell: Tell = lambda _: None) -> dict[str, list[bytes]]:
        await self.alive()
        try:
            return await self._run(flow, tell)
        except Failed as e:
            # Only a full graphics card gets one more chance, and only while ComfyUI still runs. A ComfyUI that was
            # stopped (for lack of RAM, say) is started again by the next step, not retried on here.
            if not str(e).startswith(GPU_FULL) or not self.running():
                raise
            await self.free()
            try:
                return await self._run(flow, tell)
            except aiohttp.ClientError:
                raise Failed(await self._gone()) from None
        except aiohttp.ClientError:
            # ComfyUI stopped answering in the middle of the work: it was stopped, or it crashed.
            raise Failed(await self._gone()) from None

    def running(self) -> bool:
        return bool(self.process) and self.process.returncode is None  # type: ignore[union-attr]

    async def _gone(self) -> str:
        """Why ComfyUI could not be reached: it stopped, and its exit code says why. Started again by the next step."""
        if self.process and self.process.returncode is None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.process.wait(), 5)
        if not self.process:
            return "ComfyUI is not running. Try again; if it keeps happening, restart the server."
        if not self.running():
            return await self._why_stopped()
        return "ComfyUI did not answer. Try again; if it keeps happening, restart the server."

    async def _run(self, flow: Flow, tell: Tell) -> dict[str, list[bytes]]:
        assert self.web
        # Nearly all the time goes to the drawing itself. Counted like the small steps around it, the bar stood still for
        # minutes and looked stuck.
        weight = {id: 60 if n["class_type"] in DRAWERS else 1 for id, n in flow.nodes.items()}
        whole, done, now = max(1, sum(weight.values())), set(), ""

        def far(part: float = 0) -> None:
            """Tells how much is behind us, with this part of the step that runs."""
            tell(min(0.99, (sum(weight.get(x, 0) for x in done - {now}) + weight.get(now, 0) * part) / whole))

        async with self.web.ws_connect(f"{self.base}/ws?clientId={self.client}", max_msg_size=0, heartbeat=30) as ws:
            async with self.web.post(
                self.base + "/prompt", json={"prompt": flow.nodes, "client_id": self.client}
            ) as r:
                answer = await r.json()
            if r.status != 200 or answer.get("node_errors"):
                raise Failed("ComfyUI did not accept the workflow: " + why_not(answer))
            pid = self.busy = answer["prompt_id"]
            try:
                async for m in ws:
                    if m.type is not aiohttp.WSMsgType.TEXT:
                        continue
                    e = json.loads(m.data)
                    kind, d = e.get("type"), e.get("data", {})
                    if d.get("prompt_id") not in (None, pid):
                        continue
                    if kind == "progress" and d.get("max"):
                        now = d.get("node") or now
                        far(d["value"] / d["max"])
                    elif kind == "executing" and d.get("prompt_id") == pid:
                        if d.get("node") is None:
                            break
                        now = d["node"]
                        done.add(now)
                    elif kind == "execution_cached" and d.get("prompt_id") == pid:
                        done.update(d.get("nodes") or [])
                    elif kind == "execution_success":
                        break
                    elif kind == "execution_interrupted":
                        raise asyncio.CancelledError
                    elif kind == "execution_error":
                        text = f"{d.get('exception_type', '')} {d.get('exception_message', '')}"
                        if "OutOfMemory" in text or "out of memory" in text.lower():
                            raise Failed(GPU_FULL)
                        raise Failed(f"{d.get('node_type', 'A step')} failed: {d.get('exception_message', '').strip()}")
                else:
                    raise Failed(await self._why_stopped())
            finally:
                self.busy = None
            outputs = await self._outputs(pid)
            got = {name: self._collect(outputs.get(node) or {}) for name, node in flow.wanted.items()}
            async with self.web.post(self.base + "/history", json={"clear": True}):
                pass
            missing = [n for n, files in got.items() if not files]
            if missing:
                raise Failed(f"ComfyUI made nothing for {', '.join(missing)}.")
            return got

    async def _outputs(self, pid: str) -> dict:
        """What the workflow made. ComfyUI says it is done a moment before its history holds the outputs, and in between
        the entry may be missing or have none yet: a quick step, such as a cutout, lands right there. So it waits."""
        assert self.web
        outputs: object = None
        for _ in range(150):
            async with self.web.get(f"{self.base}/history/{pid}") as r:
                entry = (await r.json()).get(pid) or {}
            outputs, status = entry.get("outputs"), entry.get("status") or {}
            if isinstance(outputs, dict) and (status.get("completed") or (not status and outputs)):
                return outputs
            await asyncio.sleep(0.1)
        return outputs if isinstance(outputs, dict) else {}

    async def _why_stopped(self) -> str:
        """ComfyUI went away without an error of its own: its exit code says who stopped it."""
        assert self.process
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self.process.wait(), 10)
        code, tail = self.process.returncode, " ".join(self.last[-3:])
        if code in (-9, 137, -15, 143):
            # Killed (-9) or asked to end (-15) from outside, while Xora itself kept running: on a rented machine that
            # is its memory guard taking the biggest program away when the RAM runs out.
            return (
                f"ComfyUI was stopped from outside (code {code}), most likely because the server ran out of memory "
                "(RAM, not the graphics card). Pick a server with more RAM, or make a shorter or smaller video. " + tail
            )
        if code in (-11, 139):
            return "ComfyUI crashed (code 139). " + tail
        return f"ComfyUI stopped in the middle of the work (code {code}). " + tail

    def _collect(self, output: dict) -> list[bytes]:
        files = []
        for value in output.values():
            for x in value if isinstance(value, list) else []:
                if isinstance(x, dict) and "filename" in x and x.get("type") == "output":
                    path = RAM / "out" / x.get("subfolder", "") / x["filename"]
                    files.append(path.read_bytes())
                    path.unlink()
        return files

    async def free(self) -> None:
        """Takes every model out of the graphics memory, for the helpers that run beside ComfyUI."""
        if not self.web or not self.process or self.process.returncode is not None:
            return
        async with self.web.post(self.base + "/free", json={"unload_models": True, "free_memory": True}):
            pass
        for _ in range(40):
            async with self.web.get(self.base + "/prompt") as r:
                if (await r.json()).get("exec_info", {}).get("queue_remaining", 0) == 0:
                    break
            await asyncio.sleep(0.25)
        await asyncio.sleep(1)

    async def interrupt(self) -> None:
        if self.web and self.busy:
            with contextlib.suppress(aiohttp.ClientError, OSError):
                async with self.web.post(self.base + "/interrupt", json={}):
                    pass

    async def forget(self) -> None:
        """Nothing of the last job stays: no history, no cached pictures, no files."""
        if self.web and self.process and self.process.returncode is None:
            with contextlib.suppress(aiohttp.ClientError, OSError):
                async with self.web.post(self.base + "/free", json={"unload_models": False, "free_memory": True}):
                    pass
                async with self.web.post(self.base + "/queue", json={"clear": True}):
                    pass
                async with self.web.post(self.base + "/history", json={"clear": True}):
                    pass
        for d in ("in", "out", "temp", "loras"):
            for x in (RAM / d).glob("*"):
                shutil.rmtree(x, ignore_errors=True) if x.is_dir() else x.unlink(missing_ok=True)


def why_not(answer: dict) -> str:
    said = [answer.get("error", {}).get("message", "")] if isinstance(answer.get("error"), dict) else []
    for node in (answer.get("node_errors") or {}).values():
        said += [f"{node.get('class_type')}: {e.get('message')} ({e.get('details')})" for e in node.get("errors", [])]
    return "; ".join(s for s in said if s)[:600] or "no reason given"


def put(name: str, data: bytes, where: str = "in") -> str:
    """Lays a file into one of ComfyUI's folders in memory. Returns the name to load it by."""
    folder: Path = RAM / where
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(data)
    return name
