"""Makes the separate Python environments. The models need different versions of the same libraries.

    python -m xora.envs main      ComfyUI, which runs most of the models
    python -m xora.envs voice indic world train
"""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from .settings import BIG, COMFY, ENVS, TRAINER, WORLD, python

PYTORCH = "https://download.pytorch.org/whl/"
NEW = ("torch==2.13.0", "torchvision==0.28.0", "torchaudio==2.11.0")
OLD = ("torch==2.7.1", "torchvision==0.22.1", "torchaudio==2.7.1")
# Code that is not a Python package: where it comes from, its exact version, where it goes.
CODE = {
    "main": ("https://github.com/comfyanonymous/ComfyUI", "v0.49.0", COMFY),
    "train": ("https://github.com/ostris/ai-toolkit", "8aec1735c5db768e4f186093c6391dd565238c50", TRAINER),
    "world": ("https://github.com/Tencent-Hunyuan/HY-World-2.0", "df9988efb87bfc0f4947eb3889411cf957478b06", WORLD),
}
VERSION = {"main": "3.12", "train": "3.12", "voice": "3.12", "indic": "3.10", "world": "3.11"}
NEEDS = {
    "main": ("-r", str(COMFY / "requirements.txt")),
    "train": ("-r", str(TRAINER / "requirements.txt")),
    "voice": ("qwen-tts==0.1.1", "soundfile==0.14.0"),
    "indic": (
        "f5_tts @ git+https://github.com/ai4bharat/IndicF5.git@13f7c4d627cc10111aea8fe9c0039462cacacdc7",
        "transformers==4.49.0", "numpy==1.26.4", "soundfile",
        # Left open, these came as a pair that does not work together: PyTorch brings a new fsspec, which only a very old
        # datasets accepts, and that one stops with the pyarrow of today.
        "datasets==4.0.0", "pyarrow==20.0.0",
    ),
    # Only what rebuilding a place imports. The full list of the project also holds its training tools.
    "world": (
        "numpy==1.26.4", "opencv-python-headless==4.10.0.84", "pillow", "pillow-heif", "matplotlib==3.10.3",
        "scipy==1.14.1", "safetensors", "omegaconf", "einops", "huggingface_hub", "moviepy", "plyfile", "requests",
        "trimesh", "pycolmap==3.10.0", "onnxruntime", "tqdm",
    ),
}  # fmt: skip
# What the mark of a finished environment says. Another word here makes the next install bring an older one up to date.
RECIPE = {"indic": "ok 2"}


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def driver() -> int:
    """The main version of the NVIDIA driver, for example 580. 0 when there is none."""
    try:
        said = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=30
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return 0
    found = re.match(r"\s*(\d+)", said)
    return int(found[1]) if found else 0


def torch_for(env: str) -> tuple[str, ...]:
    """CUDA 13 needs a driver from 580 on. Older drivers get CUDA 12, which newer cards also understand."""
    if env in ("main", "train"):
        return (*NEW, "--index-url", PYTORCH + ("cu130" if driver() >= 580 else "cu129"))
    return (*OLD, "--index-url", PYTORCH + "cu128")


def uv() -> str:
    found = shutil.which("uv") or shutil.which("uv", path=str(BIG / "bin"))
    if not found:
        raise SystemExit("uv is missing. Start install.sh once more.")
    return found


def run(*args: str, cwd: Path | None = None) -> None:
    env = {
        **os.environ,
        # Everything on the large disk. Libraries that two environments share are stored only once.
        "UV_CACHE_DIR": str(BIG / "uv" / "cache"), "UV_PYTHON_INSTALL_DIR": str(BIG / "uv" / "python"),
        "UV_HTTP_TIMEOUT": "300", "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1",
    }  # fmt: skip
    # Whatever these programs print belongs on the screen, not between the progress lines of fetch.py.
    done = subprocess.run(args, cwd=cwd, env=env, stdout=sys.stderr)
    if done.returncode:
        raise SystemExit(f"This step failed: {' '.join(args)[:200]}")


def get_code(url: str, version: str, to: Path) -> None:
    mark = to / ".xora-version"
    if mark.exists() and mark.read_text() == version:
        return
    say(f"   Getting {url.rsplit('/', 1)[-1]}")
    to.mkdir(parents=True, exist_ok=True)
    if not (to / ".git").exists():
        run("git", "init", "--quiet", cwd=to)
        run("git", "remote", "add", "origin", url, cwd=to)
    run("git", "fetch", "--quiet", "--depth", "1", "origin", version, cwd=to)
    run("git", "checkout", "--quiet", "--force", "FETCH_HEAD", cwd=to)
    mark.write_text(version)


def make(env: str) -> None:
    mark = ENVS / env / ".xora-ready"
    recipe = RECIPE.get(env, "ok")
    if mark.exists() and mark.read_text() == recipe and python(env).exists() and (env not in CODE or (CODE[env][2] / ".xora-version").exists()):
        return
    if sys.platform != "linux":
        raise SystemExit("The models can only be installed on a Linux server with an NVIDIA card.")
    say(f"\nPreparing the environment \"{env}\"")
    if env in CODE:
        get_code(*CODE[env])
    run(uv(), "venv", "--quiet", "--allow-existing", "--python", VERSION[env], str(ENVS / env))
    pip = (uv(), "pip", "install", "--quiet", "--python", str(python(env)))
    say("   PyTorch")
    run(*pip, *torch_for(env))
    say("   Libraries")
    run(*pip, *NEEDS[env])
    mark.write_text(recipe)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        make(name)
