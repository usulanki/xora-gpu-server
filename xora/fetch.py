"""Downloads public model files, checks them against their SHA-256, and puts them where they belong.

Used by install.sh and by the "Install" button in Xora:

    python -m xora.fetch --list      every model, its size and what its licence allows
    python -m xora.fetch h3 qwen     only these
    python -m xora.fetch all         everything this card can use
"""

import contextlib
import hashlib
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from . import envs
from .catalog import ALL, BY_ID, COMMERCIAL, KITS, File, Model, Repo
from .settings import BIG, MODELS

os.environ.setdefault("HF_HOME", str(BIG / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# Many connections per file instead of a few, for files that Hugging Face keeps in its Xet storage. It is read when
# huggingface_hub is first imported, so it is set here, before that.
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
# How many files come at the same time. Each one is checked as soon as it is there, while the others still arrive.
AT_ONCE = max(1, int(os.environ.get("XORA_FETCH_AT_ONCE", "6") or 6))

LOUD = "--json" not in sys.argv


def say(text: str) -> None:
    if LOUD:
        print(text, flush=True)


def report(**what) -> None:
    if not LOUD:
        print(json.dumps(what), flush=True)


def token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    try:
        return (BIG / "hf" / "token").read_text().strip() or None
    except OSError:
        return None


class Closed(Exception):
    """The files need a token, or the licence was not accepted yet."""


def gb(n: float) -> str:
    return f"{n / 1e9:.1f} GB"


class Damaged(Exception):
    """A file arrived with another SHA-256 than the one Xora pinned."""


def key(x: File | Repo) -> tuple[str, str]:
    return (x.repo, getattr(x, "path", ""))


def bytes_of(x: File | Repo) -> float:
    return x.size if isinstance(x, File) else x.gb * 1e9


def part_of(file: File) -> Path:
    """Where a file of this repository arrives before it is checked."""
    return BIG / "downloads" / file.repo.replace("/", "--")


def download(file: File) -> Path:
    from huggingface_hub import hf_hub_download

    say(f"   {file.name}, {gb(file.size)}")
    return Path(hf_hub_download(file.repo, file.path, revision=file.rev, local_dir=part_of(file), token=token()))


def check(file: File, came: Path) -> None:
    """Runs on a checker of its own, so the download slot already takes the next file."""
    sha = hashlib.sha256()
    with open(came, "rb") as src:
        while piece := src.read(1 << 24):
            sha.update(piece)
    if sha.hexdigest() != file.sha256:
        os.remove(came)
        raise Damaged(f"{file.name} arrived damaged, or was changed since. Nothing was kept. Try again.")
    file.full.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(came, file.full)


def get_repo(repo: Repo) -> None:
    from huggingface_hub import snapshot_download

    say(f"   {repo.repo}, about {repo.gb:.1f} GB")
    folder = snapshot_download(repo.repo, revision=repo.rev, allow_patterns=list(repo.only) or None, token=token())
    # The code of these models asks for the newest version. It gets this one.
    main = Path(folder).parent.parent / "refs" / "main"
    main.parent.mkdir(exist_ok=True)
    main.write_text(repo.rev)
    repo.mark.parent.mkdir(parents=True, exist_ok=True)
    repo.mark.write_text(time.strftime("%Y-%m-%d"))


def closed(e: Exception) -> bool:
    """True when Hugging Face wants a token, or the licence of the files was not accepted yet."""
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    status = getattr(getattr(e, "response", None), "status_code", None)
    return isinstance(e, GatedRepoError) or (isinstance(e, HfHubHTTPError) and status in (401, 403))


# A broken connection is tried again this often, for this one file. What arrived so far is kept and continued.
TRIES = 4
# Checkers read files that are on the disk already. Two keep up with many downloads.
CHECKERS = 2


class Fetch:
    """Brings the files of several models at the same time: AT_ONCE files arrive together, each is checked on a
    checker while the next one already comes, and the Python environments are built meanwhile. A file that two
    models share comes once. Each model reports its own progress, and is ready as soon as all of its own parts are."""

    def __init__(self, models: list[Model]):
        self.models = models
        self.pull = ThreadPoolExecutor(max_workers=AT_ONCE, thread_name_prefix="get")
        self.checks = ThreadPoolExecutor(max_workers=CHECKERS, thread_name_prefix="check")
        self.builds = ThreadPoolExecutor(max_workers=1, thread_name_prefix="env")
        self.lock = threading.Lock()
        self.futures: dict[tuple[str, str], Future] = {}
        self.envs: dict[str, Future] = {}
        self.parts: dict[str, list] = {}
        self.landed: set[tuple[str, str]] = set()
        self.moving: dict[tuple[str, str], File] = {}
        self.shown: dict[str, int] = {}

    # ---------- Starting ----------
    def plan(self, m: Model) -> list:
        """The files a model needs. Without a token, the free files of a closed model."""
        return list(m.instead if m.instead and not token() else m.files)

    def start(self, x: File | Repo) -> Future:
        k = key(x)
        with self.lock:
            if k in self.futures:
                return self.futures[k]
            done: Future = Future()
            self.futures[k] = done
        if x.here():
            self.land(k, done)
        else:
            self.pull.submit(self.bring, x, done)
        return done

    def land(self, k: tuple[str, str], done: Future) -> None:
        with self.lock:
            self.landed.add(k)
            self.moving.pop(k, None)
        done.set_result(None)
        self.tell()

    def bring(self, x: File | Repo, done: Future) -> None:
        k = key(x)
        for n in range(TRIES):
            try:
                if isinstance(x, Repo):
                    get_repo(x)
                    return self.land(k, done)
                with self.lock:
                    self.moving[k] = x
                came = download(x)
                break
            except Exception as e:
                if closed(e) or n == TRIES - 1:
                    with self.lock:
                        self.moving.pop(k, None)
                    return done.set_exception(e)
                say(f"   Connection trouble with {getattr(x, 'name', x.repo)}, trying again ({type(e).__name__})")
                time.sleep(10 * (n + 1))

        def checked(f: Future) -> None:
            if f.exception() is None:
                self.land(k, done)
            else:
                done.set_exception(f.exception())

        self.checks.submit(check, x, came).add_done_callback(checked)

    def env(self, name: str) -> Future:
        with self.lock:
            if name not in self.envs:
                self.envs[name] = self.builds.submit(envs.make, name)
            return self.envs[name]

    # ---------- Progress ----------
    def arrived(self, x: File | Repo) -> float:
        """Bytes of a file that are here: all of it once it is checked, else what the download wrote so far."""
        k = key(x)
        if k in self.landed:
            return bytes_of(x)
        if k not in self.moving:
            return 0
        come = 0
        for f in part_of(x).rglob("*.incomplete"):
            with contextlib.suppress(OSError):
                come += f.stat().st_size
        # Files of one repository arrive in the same folder: each gets its share, and never more than its size.
        with self.lock:
            together = sum(1 for y in self.moving.values() if y.repo == x.repo) or 1
        return min(come / together, bytes_of(x) * 0.99)

    def tell(self) -> None:
        for m in self.models:
            things = self.parts.get(m.id)
            if not things:
                continue
            total = sum(bytes_of(x) for x in things) or 1
            p = min(99, int(sum(self.arrived(x) for x in things) / total * 100))
            if self.shown.get(m.id) != p:
                self.shown[m.id] = p
                report(model=m.id, progress=p)

    # ---------- Running ----------
    def run(self) -> dict[str, str]:
        """Installs every model. Gives back the ones that could not be installed, with the reason."""
        MODELS.mkdir(parents=True, exist_ok=True)
        for m in self.models:
            self.parts[m.id] = self.plan(m)
        missing = {key(x): x for things in self.parts.values() for x in things if not x.here()}
        need, free = sum(map(bytes_of, missing.values())), shutil.disk_usage(MODELS).free
        if missing and free < need + 2e9:
            raise SystemExit(f"The disk is too full for this. It needs {gb(need + 2e9)} free, and {gb(free)} are.")
        if missing:
            say(f"   {len(missing)} files, {gb(need)}, {AT_ONCE} at a time")
        for m in self.models:
            if m.env:
                self.env(m.env)
        # The biggest first, so the last minutes are not one large file on its own.
        for x in sorted({key(x): x for t in self.parts.values() for x in t}.values(), key=bytes_of, reverse=True):
            self.start(x)
        ticking = threading.Event()

        def tick() -> None:
            while not ticking.wait(3):
                self.tell()

        threading.Thread(target=tick, daemon=True).start()
        failed = {}
        try:
            for m in self.models:
                why = self.finish(m)
                if why:
                    failed[m.id] = why
                    say(f"\n{m.name}: {why}")
                    report(model=m.id, error=why)
                else:
                    say(f"\n{m.name}: ready")
                    report(model=m.id, progress=100, ready=True)
        finally:
            ticking.set()
            for pool in (self.pull, self.checks, self.builds):
                pool.shutdown(wait=True, cancel_futures=True)
        return failed

    def finish(self, m: Model) -> str:
        """Waits for one model. Its parts were coming all along, together with those of the others."""
        try:
            try:
                self.wait(self.parts[m.id])
            except Exception as e:
                if not closed(e):
                    raise
                if not m.instead or self.parts[m.id] == list(m.instead):
                    return (
                        f"It needs a Hugging Face token. Open {m.link}, accept the licence, "
                        "then start install.sh again with HF_TOKEN set."
                    )
                say(f"   {m.name} is closed without a token. Using the free files instead.")
                self.parts[m.id] = list(m.instead)
                for x in m.instead:
                    self.start(x)
                self.wait(self.parts[m.id])
            if m.env:
                self.env(m.env).result()
            return ""
        except (Damaged, SystemExit) as e:
            return str(e) or "It stopped."
        except Exception as e:
            return f"Stopped: {type(e).__name__}: {e}"[:300]

    def wait(self, things: list) -> None:
        for x in things:
            self.start(x).result()


def get(model: Model) -> bool:
    """Downloads one model. Returns True when the files that need no token were used."""
    failed = Fetch([model]).run()
    if failed:
        raise SystemExit(failed[model.id])
    return bool(model.instead) and not token()


def size(models: list[Model]) -> float:
    """GB of these models. Files that several of them share count once."""
    things = {(x.repo, getattr(x, "path", "")): x for m in models for x in m.files}
    return sum(x.size / 1e9 if isinstance(x, File) else x.gb for x in things.values())


# Left out of a full install for now: Qwen-Image-Edit makes the stills. To add one later, name it:
#   ./install.sh flux        (or use Install on the Engines screen in Xora)
#   ./install.sh qwen21      Qwen-Image-2.1 Turbo, for research only: start the server with XORA_QWEN=2.1 to use it
LATER = ("flux", "qwen21")


def for_card() -> list[Model]:
    """Everything that fits this card. The full-size Wan 2.2 needs a big one, where it replaces nothing."""
    import subprocess

    try:
        said = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True
        ).stdout
        vram = round(int(said.split()[0]) / 1024)
    except (OSError, ValueError, IndexError):
        vram = 24
    return [m for m in ALL if m.vram <= max(24, vram) and m.id not in LATER]


def show(models: list[Model]) -> None:
    for m in models:
        print(f"{m.id:9}{m.name:29}{size([m]):6.1f} GB   {m.licence}, {COMMERCIAL[m.commercial]}")
    print(f"\nTogether {size(models):.0f} GB, because some files are shared.")


def main() -> None:
    # "trainer" is the one training kit of older versions: now the three kits, for H3, Wan and stills.
    ids = [k for a in sys.argv[1:] if not a.startswith("-") for k in KITS.get(a, (a,))]
    if "--list" in sys.argv:
        return show(ALL)
    if ids == ["all"]:
        ids = [m.id for m in for_card()]
        show([BY_ID[i] for i in ids])
        print(flush=True)
    bad = [i for i in ids if i not in BY_ID]
    if bad:
        raise SystemExit(f"Unknown model: {', '.join(bad)}. Known: {', '.join(BY_ID)}")
    models = [BY_ID[i] for i in dict.fromkeys(ids)]
    for m in models:
        say(f"\n{m.name}: {m.job}\n   {m.licence}, {COMMERCIAL[m.commercial]}" + (f"\n   {m.note}" if m.note else ""))
    say("")
    failed = Fetch(models).run()
    if failed:
        names = ", ".join(BY_ID[i].name for i in failed)
        raise SystemExit(f"\nNot installed: {names}. Start install.sh again to continue." if len(models) > 1 else 1)


if __name__ == "__main__":
    main()
