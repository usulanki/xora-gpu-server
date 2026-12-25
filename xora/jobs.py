"""Holds the jobs, runs them one at a time, and wipes them. Everything is in memory."""

import asyncio
import contextlib
import gc
import hashlib
import mimetypes
import shutil
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from . import PROTOCOL
from . import catalog as c
from .comfy import Comfy, Failed
from .faces import EYES
from .kinds import KINDS, Work
from .passes import No
from .settings import KEEP_GB, RAM, WIPE_AFTER_S, small

# The folder of Xora's own code. A data folder that is also named xora, such as /workspace/xora, is not it.
HERE = Path(__file__).resolve().parent

KEEP_BYTES = int(KEEP_GB * 1e9)
TYPES = {
    ".webp": "image/webp", ".mp4": "video/mp4", ".wav": "audio/wav", ".glb": "model/gltf-binary",
    ".ply": "application/octet-stream", ".safetensors": "application/octet-stream",
}  # fmt: skip
# Kinds that need another model than the one Xora names in the job.
NEEDS = {"repair": ("swap", "aura"), "cards": ("qwen",), "edit": ("qwen",), "look": ("qwen",)}


class Stopped(Exception):
    """The job was wiped while it ran."""


def now_ms() -> int:
    return int(time.time() * 1000)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def files_left() -> int:
    """Files of a job that are still in the memory folder. Must be 0 after a wipe."""
    places = [RAM / d for d in ("in", "out", "temp", "loras", "work")]
    return sum(1 for p in places if p.exists() for x in p.rglob("*") if x.is_file())


@dataclass
class Job:
    id: str
    spec: dict
    files: dict[str, bytes] = field(default_factory=dict)
    out: dict[str, bytes] = field(default_factory=dict)
    state: str = "receiving"
    progress: int = 0
    step: str = "Receiving files"
    error: str = ""
    results: list[dict] = field(default_factory=list)
    # Parts of a long video that are ready to watch while the job still runs. They are not results.
    previews: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    touched: float = field(default_factory=time.monotonic)
    gone: bool = False

    def status(self) -> dict:
        said = {"error": self.error} if self.error else {}
        return {
            "state": self.state, "progress": self.progress, "step": self.step, **said, "results": self.results,
            "previews": self.previews, "meta": self.meta,
        }  # fmt: skip

    def offer(self, data: bytes) -> None:
        if self.gone:
            return
        name = f"preview-{len(self.previews) + 1}.mp4"
        self.out[name] = data
        self.previews.append({"name": name, "sha256": sha(data), "bytes": len(data), "type": "video/mp4"})


def checked(spec: object) -> dict:
    """Only a job in the agreed shape gets in."""
    if not isinstance(spec, dict):
        raise No(400, "This is not a job")
    if spec.get("protocol", PROTOCOL) != PROTOCOL:
        raise No(400, "This Xora and this server are from different versions. Upload the server folder again.")
    if spec.get("kind") not in KINDS:
        raise No(400, f"Unknown kind of job: {str(spec.get('kind'))[:40]}")
    files = spec.get("files")
    good = isinstance(files, list) and all(
        isinstance(f, dict)
        and isinstance(f.get("role"), str)
        and isinstance(f.get("sha256"), str)
        and len(f["sha256"]) == 64
        and isinstance(f.get("bytes"), int)
        and f["bytes"] >= 0
        for f in files
    )
    if not good or not isinstance(spec.get("params"), dict) or not isinstance(spec.get("model"), str):
        raise No(400, "This is not a job")
    return spec


class Jobs:
    def __init__(self, comfy: Comfy, vram: int, ram: int = 0):
        self.comfy, self.vram, self.ram = comfy, vram, ram
        self.last = ""  # The model of the job before, so a small server can unload it when the next needs another.
        self.all: dict[str, Job] = {}
        self.kept: OrderedDict[str, bytes] = OrderedDict()
        self.waiting: asyncio.Queue[Job] = asyncio.Queue()
        self.now: tuple[Job, asyncio.Task] | None = None
        self.tasks: list[asyncio.Task] = []

    def busy(self) -> bool:
        """Is anything running, waiting, or on its way here?"""
        return bool(self.now) or any(j.state in ("receiving", "waiting", "running") for j in self.all.values())

    async def let_go(self) -> None:
        """Takes the models out of memory, so that deleted files really give their space back."""
        self.last = ""
        with contextlib.suppress(Exception):
            await self.comfy.free()

    # ---------- The queue ----------
    def open(self) -> None:
        self.tasks = [asyncio.create_task(self._work()), asyncio.create_task(self._tidy())]

    async def close(self) -> None:
        for t in self.tasks:
            t.cancel()
        for job in list(self.all):
            await self.wipe(job)

    async def _work(self) -> None:
        while True:
            job = await self.waiting.get()
            if job.gone:
                continue
            task = asyncio.create_task(self._run(job))
            self.now = job, task
            try:
                await asyncio.wait({task})
            finally:
                self.now = None

    async def _tidy(self) -> None:
        while True:
            await asyncio.sleep(60)
            for job in list(self.all.values()):
                if time.monotonic() - job.touched > WIPE_AFTER_S:
                    await self.wipe(job.id)

    async def _run(self, job: Job) -> None:
        kind, begun = job.spec["kind"], time.monotonic()
        job.state, job.step = "running", "Starting"

        def say(percent: int, step: str) -> None:
            if job.gone:
                raise Stopped
            job.progress, job.step = min(99, max(job.progress, percent)), step

        word = "ready"
        try:
            await self._ready(job)
            files = {}
            for f in job.spec["files"]:
                data = job.files.get(f["sha256"]) or self.kept.get(f["sha256"])
                if data is None:
                    raise Failed("Some files of this job are no longer here. Send it again.")
                files[f["role"]] = data
            model = job.spec["model"]
            if small(self.ram) and self.last and model != self.last and self.comfy.running():
                await self.comfy.free()  # Below 64 GB the models of the job before leave too little room.
            self.last = model
            w = Work(kind, model, job.spec["params"], files, self.comfy, self.vram, say, ram=self.ram, offer=job.offer)
            await KINDS[kind](w)
            if job.gone:
                return
            for name, data in w.out.items():
                job.out[name] = data
                form = TYPES.get(Path(name).suffix) or mimetypes.guess_type(name)[0] or "application/octet-stream"
                result = {"name": name, "sha256": sha(data), "bytes": len(data), "type": form}
                # Models with a non-commercial licence that took part. Xora marks the file with it.
                if w.marks and name not in w.unmarked:
                    result["notCommercial"] = sorted(w.marks)
                job.results.append(result)
            job.meta, job.progress, job.step, job.state = w.meta, 100, "Ready", "done"
        except (asyncio.CancelledError, Stopped):
            word = "stopped"
            if not job.gone:
                job.state, job.error = "failed", "The job was stopped."
        except Failed as e:
            word, job.state, job.error = "failed", "failed", str(e)
        except Exception as e:
            # The log gets the place in the code, never the content of a job.
            at = traceback.extract_tb(e.__traceback__)[-1]
            word = f"failed: {type(e).__name__} at {Path(at.filename).name}:{at.lineno}"
            job.state = "failed"
            # The place in the code goes to Xora too, so a fault can be found from the app. It holds nothing of the job.
            # The last line of Xora's own code that led there is named too: the fault may lie inside a library.
            frames = traceback.extract_tb(e.__traceback__)
            ours = next((f for f in reversed(frames) if Path(f.filename).resolve().parent == HERE), at)
            place = f"{Path(at.filename).name}:{at.lineno}"
            if ours is not at:
                place += f", from {Path(ours.filename).name}:{ours.lineno}"
            job.error = f"The server stumbled in this step ({type(e).__name__} at {place}). Try again, or restart the server."
        finally:
            files = w = None  # Nothing of the job stays behind in this function.
            await self._clean()
            print(f"{time.strftime('%H:%M:%S')}  {kind}, {time.monotonic() - begun:.0f} s, {word}", flush=True)

    async def _ready(self, job: Job) -> None:
        """Every model the job needs must be here before the work begins."""
        kind = job.spec["kind"]
        # Training needs the kit of the engine it trains for. The kit for stills is optional.
        needs = (c.kit_for(job.spec["model"]),) if kind == "train" else NEEDS.get(kind, (job.spec["model"],))
        for m in needs:
            if m in c.BY_ID and not c.have(m):
                raise Failed(f"{c.BY_ID[m].name} is not installed on this server. Install it on the Engines screen.")

    async def _clean(self) -> None:
        with contextlib.suppress(Exception):
            await self.comfy.forget()
        for d in ("in", "out", "temp", "loras", "work"):
            for x in (RAM / d).glob("*"):
                shutil.rmtree(x, ignore_errors=True) if x.is_dir() else x.unlink(missing_ok=True)
        EYES.close()
        gc.collect()

    # ---------- What the PC asks for ----------
    def get(self, id: str) -> Job:
        job = self.all.get(id)
        if not job:
            raise No(404, "No such job")
        job.touched = time.monotonic()
        return job

    def missing(self, job: Job) -> list[str]:
        every = dict.fromkeys(f["sha256"] for f in job.spec["files"])
        return [s for s in every if s not in job.files and s not in self.kept]

    def create(self, id: str, spec: object) -> dict:
        job = self.all.get(id)
        if not job:
            spec = checked(spec)
            size = sum(f["bytes"] for f in {f["sha256"]: f for f in spec["files"]}.values())
            if size > shutil.disk_usage(RAM).free * 0.6:
                raise No(413, "The files of this job are larger than the free memory of this server")
            job = self.all[id] = Job(id, spec)
        job.touched = time.monotonic()
        return {"state": job.state, "need": self.missing(job) if job.state == "receiving" else []}

    def size_of(self, job: Job, name: str) -> int:
        """How large this file may be: exactly what the job said."""
        for f in job.spec["files"]:
            if f["sha256"] == name:
                return f["bytes"]
        raise No(400, "This job has no such file")

    def put(self, job: Job, name: str, data: bytes) -> None:
        job.files[name] = data
        if any(f["sha256"] == name and f.get("keep") for f in job.spec["files"]) and len(data) <= KEEP_BYTES:
            self.kept[name] = data
            self.kept.move_to_end(name)
            while sum(map(len, self.kept.values())) > KEEP_BYTES:
                self.kept.popitem(last=False)

    def start(self, job: Job) -> dict:
        if job.state == "receiving":
            if self.missing(job):
                raise No(409, "Some files are still missing")
            for f in job.spec["files"]:
                if f["sha256"] in self.kept:
                    # Used now, so it is the last one to be dropped. The job holds its own hand on it.
                    self.kept.move_to_end(f["sha256"])
                    job.files.setdefault(f["sha256"], self.kept[f["sha256"]])
            job.state, job.step = "waiting", "Waiting for its turn"
            self.waiting.put_nowait(job)
        return job.status()

    async def wipe(self, id: str) -> dict:
        job = self.all.pop(id, None)
        if not job:
            return {"files": 0, "bytes": 0, "left": 0, "at": now_ms(), "disk": False}
        every = [*job.files.values(), *job.out.values()]
        receipt = {"files": len(every), "bytes": sum(map(len, every)), "left": 0, "at": now_ms(), "disk": False}
        job.gone = True
        running = self.now if self.now and self.now[0] is job else None
        if running:
            await self.comfy.interrupt()
            running[1].cancel()
            # The step in hand ends first. Then the folders in memory are emptied.
            await asyncio.wait({running[1]}, timeout=40)
        job.files.clear()
        job.out.clear()
        job.spec = {"kind": job.spec["kind"], "files": [], "params": {}, "model": ""}
        job.meta, job.results, job.previews = {}, [], []
        if not self.now or self.now[0] is job:
            receipt["left"] = files_left()
        return receipt

    def drop_kept(self) -> dict:
        size = sum(map(len, self.kept.values()))
        receipt = {"files": len(self.kept), "bytes": size, "left": 0, "at": now_ms(), "disk": False}
        self.kept.clear()
        return receipt
