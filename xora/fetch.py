"""Downloads public model files, checks them against their SHA-256, and puts them where they belong.

Used by install.sh and by the "Install" button in Xora:

    python -m xora.fetch --list      every model, its size and what its licence allows
    python -m xora.fetch h3 qwen     only these
    python -m xora.fetch all         everything this card can use
"""

import hashlib
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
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
AT_ONCE = max(1, int(os.environ.get("XORA_FETCH_AT_ONCE", "4") or 4))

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


def get_file(file: File) -> None:
    from huggingface_hub import hf_hub_download

    if file.here():
        return
    say(f"   {file.name}, {gb(file.size)}")
    if shutil.disk_usage(MODELS).free < file.size + 2e9:
        raise SystemExit(f"The disk is too full for {file.name}. It needs {gb(file.size + 2e9)} free.")
    part = BIG / "downloads" / file.repo.replace("/", "--")
    came = hf_hub_download(file.repo, file.path, revision=file.rev, local_dir=part, token=token())
    sha = hashlib.sha256()
    with open(came, "rb") as src:
        while piece := src.read(1 << 24):
            sha.update(piece)
    if sha.hexdigest() != file.sha256:
        os.remove(came)
        raise SystemExit(f"{file.name} arrived damaged, or was changed since. Nothing was kept. Try again.")
    file.full.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(came, file.full)


def get_repo(repo: Repo) -> None:
    from huggingface_hub import snapshot_download

    if repo.here():
        return
    say(f"   {repo.repo}, about {repo.gb:.1f} GB")
    folder = snapshot_download(repo.repo, revision=repo.rev, allow_patterns=list(repo.only) or None, token=token())
    # The code of these models asks for the newest version. It gets this one.
    main = Path(folder).parent.parent / "refs" / "main"
    main.parent.mkdir(exist_ok=True)
    main.write_text(repo.rev)
    repo.mark.parent.mkdir(parents=True, exist_ok=True)
    repo.mark.write_text(time.strftime("%Y-%m-%d"))


def get(model: Model) -> bool:
    """Downloads one model. Returns True when the files that need no token were used."""
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    MODELS.mkdir(parents=True, exist_ok=True)
    bytes_of = lambda x: x.size if isinstance(x, File) else x.gb * 1e9  # noqa: E731

    def one(x) -> None:
        try:
            get_file(x) if isinstance(x, File) else get_repo(x)
        except (GatedRepoError, HfHubHTTPError) as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if isinstance(e, GatedRepoError) or status in (401, 403):
                raise Closed(x.repo) from None
            raise

    def every(things: tuple) -> None:
        missing = [x for x in things if not x.here()]
        size = sum(bytes_of(x) for x in things) or 1
        # Several files arrive at once, so the room for all of them is checked before the first one starts.
        need = sum(bytes_of(x) for x in missing)
        free = shutil.disk_usage(MODELS).free
        if missing and free < need + 2e9:
            raise SystemExit(f"The disk is too full for {model.name}. It needs {gb(need + 2e9)} free, and {gb(free)} are.")
        done, lock = size - need, threading.Lock()
        report(progress=round(done / size * 100))

        def counted(x) -> None:
            nonlocal done
            one(x)
            with lock:
                done += bytes_of(x)
                report(progress=round(done / size * 100))

        # The biggest first, so the last minutes are not one large file on its own.
        with ThreadPoolExecutor(max_workers=AT_ONCE) as pool:
            jobs = [pool.submit(counted, x) for x in sorted(missing, key=bytes_of, reverse=True)]
            finished, _ = wait(jobs, return_when=FIRST_EXCEPTION)
            broken = next((j for j in finished if j.exception() is not None), None)
            if broken:
                # Files that have not started yet are not started. Those on their way finish, so nothing is lost.
                for j in jobs:
                    j.cancel()
                wait(jobs)
                broken.result()
        report(progress=100)

    try:
        every(model.files)
        return False
    except Closed as e:
        if model.instead:
            say(f"   {e} is closed without a token. Using the free files instead.")
            every(model.instead)
            return True
        raise SystemExit(
            f"{model.name} needs a Hugging Face token. Open {model.link}, accept the licence, "
            "then start install.sh again with HF_TOKEN set."
        ) from None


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
    failed = []
    for i in ids:
        m = BY_ID[i]
        say(f"\n{m.name}: {m.job}\n   {m.licence}, {COMMERCIAL[m.commercial]}" + (f"\n   {m.note}" if m.note else ""))
        for n in range(4):
            try:
                if m.env:
                    envs.make(m.env)
                get(m)
                say("   Ready")
                break
            except SystemExit as e:
                if len(ids) == 1:
                    raise
                say(f"   {e}")
                failed.append(m.name)
                break
            except Exception as e:  # A broken connection. What arrived so far is kept and continued.
                if n == 3:
                    say(f"   Stopped: {type(e).__name__}: {e}")
                    failed.append(m.name)
                    if len(ids) == 1:
                        raise SystemExit(1) from None
                else:
                    say(f"   Connection trouble, trying again ({type(e).__name__})")
                    time.sleep(10 * (n + 1))
    if failed:
        raise SystemExit(f"\nNot installed: {', '.join(failed)}. Start install.sh again to continue.")


if __name__ == "__main__":
    main()
