"""Models that need a Python environment of their own. Each one runs as a separate program that ends with its job."""

import asyncio
import contextlib
import json
import os
import re
import signal
import sys
from collections import deque
from collections.abc import Callable
from pathlib import Path

from .. import pics
from ..comfy import Failed
from ..settings import BIG, WORLD, python

SCRIPTS = Path(__file__).parent


class Full(Failed):
    """The graphics memory was too small."""


async def program(
    env: str,
    args: list[str],
    cwd: Path,
    room: Path,
    heard: Callable[[str], None] | None = None,
    more: dict[str, str] | None = None,
) -> None:
    """Runs a program of another environment until it ends. A cancelled job takes the program down with it.

    What it prints is only kept in memory, for an error message.
    """
    p = await asyncio.create_subprocess_exec(
        str(python(env)), *args, cwd=cwd, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT, start_new_session=sys.platform != "win32",
        env={
            **os.environ,
            "HF_HOME": str(BIG / "hf"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "DO_NOT_TRACK": "1",
            "WANDB_MODE": "disabled", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1",
            "TMPDIR": str(room), "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            **(more or {}),
        },
    )  # fmt: skip
    last: deque[str] = deque(maxlen=60)
    try:
        assert p.stdout
        rest = b""
        while piece := await p.stdout.read(1 << 16):
            *lines, rest = re.split(rb"[\r\n]+", rest + piece)
            for line in lines:
                text = line.decode(errors="replace").strip()
                if text:
                    last.append(text)
                    if heard:
                        heard(text)
        code = await p.wait()
    finally:
        if p.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                if sys.platform == "win32":
                    p.kill()
                else:
                    os.killpg(p.pid, signal.SIGKILL)
            await p.wait()
    if code:
        said = "\n".join(last)
        if re.search(r"out of memory|OutOfMemory", said, re.I):
            raise Full("The graphics memory of this server is too small for this step.")
        reason = next((x for x in reversed(last) if re.match(r"\w*(Error|Exception)\b", x)), last[-1] if last else "")
        raise Failed(f"A separate program stopped (code {code}). {reason[:300]}")


# ---------- Voices ----------
LONGEST = {"indic": 14.0, "tts": 30.0}
VOICES = {"indic": ("indic", "voice_indic.py"), "tts": ("voice", "voice_english.py")}


async def speak(model: str, text: str, lang: str, feeling: str, sample_text: str, sample: bytes) -> bytes:
    """Says a line with the voice of the sample. Neither model takes instructions together with a cloned voice, so the
    feeling comes from the sample itself. `feeling` is accepted because it is part of the contract."""
    env, script = VOICES[model]
    sample, sample_text = await pics.shorter(sample, sample_text, LONGEST[model])
    with pics.Room() as r:
        (r / "sample.wav").write_bytes(sample)
        ask = {"text": text.strip(), "lang": lang, "sample_text": sample_text.strip()}
        (r / "ask.json").write_text(json.dumps(ask), "utf-8")
        await program(env, [str(SCRIPTS / script), str(r)], r, r)
        return (r / "line.wav").read_bytes()


# ---------- Places ----------
async def world(views: dict[str, bytes]) -> bytes:
    """Rebuilds a place from its views as a cloud of Gaussian splats (PLY). Falls back to fewer and smaller views."""
    near = {k: v for k, v in views.items() if k.endswith("r1")} or views
    for chosen, size in ((views, 952), (near, 952), (near, 700), (near, 518)):
        with pics.Room() as r:
            (r / "in").mkdir()
            for name, data in chosen.items():
                (r / "in" / f"{name}.png").write_bytes(pics.png(pics.rgb(data)))
            try:
                await program("world", [str(SCRIPTS / "place_3d.py"), str(r / "in"), str(r / "out"), str(size)], WORLD, r)
            except Full:
                continue
            return (r / "out" / "gaussians.ply").read_bytes()
    raise Full("The graphics memory of this server is too small to rebuild this place in 3D.")
