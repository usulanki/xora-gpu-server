"""Where things are, and the few choices a server has. Everything can be changed with an environment variable."""

import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def _big() -> Path:
    """Public model files need about 350 GB. Rented servers often keep a large disk at /workspace."""
    if os.environ.get("XORA_BIG"):
        return Path(os.environ["XORA_BIG"]).resolve()
    work = Path("/workspace")
    if sys.platform == "linux" and work.is_dir() and os.access(work, os.W_OK) and work not in HERE.parents:
        return work / "xora"
    return HERE / "big"


BIG = _big()
MODELS = BIG / "models"
# Whole repositories from Hugging Face are downloaded to and read from this one folder, in every program Xora starts.
# Rental images bring a folder of their own (Vast.ai sets HF_HOME), and then a model arrived where nobody looked for it.
os.environ["HF_HOME"] = str(BIG / "hf")
for _name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
    os.environ.pop(_name, None)
COMFY = BIG / "comfyui"
TRAINER = BIG / "ai-toolkit"
WORLD = BIG / "hy-world"
ENVS = BIG / "envs"
STATE = HERE / "state"
KEY = HERE / "key.pub"

PORT = int(os.environ.get("XORA_PORT", "8443"))
HOST = os.environ.get("XORA_HOST", "0.0.0.0")
COMFY_PORT = int(os.environ.get("XORA_COMFY_PORT", "8188"))
# "best" adds the slow finishing steps: light matching, face repair on stills, detail and smoothing.
BEST = os.environ.get("XORA_QUALITY", "best") != "fast"
# How strongly the Realism People add-on works in H3 videos, 0 to 1. It brings the light of films along, which can make
# skin darker than in the pictures of the person, so it is off unless it is asked for.
try:
    H3_REALISM = min(1.0, max(0.0, float(os.environ.get("XORA_H3_REAL", "0"))))
except ValueError:
    H3_REALISM = 0.0
# How far the skin in H3 videos is brought back to the tone of the person's pictures, 0 (off) to 1.
try:
    SKIN = min(1.0, max(0.0, float(os.environ.get("XORA_SKIN", "0.8"))))
except ValueError:
    SKIN = 0.8
# "2.1" draws Qwen pictures with Qwen-Image-2.1 Turbo when it is installed: quicker, but for research only.
# The angle add-on and community LoRAs were made for Qwen-Image-Edit-2511, so those pictures stay on it.
QWEN21 = os.environ.get("XORA_QWEN", "2511").strip().lower() in ("2.1", "21", "turbo", "qwen21")
# Trained files that may stay in memory between jobs, in GB.
KEEP_GB = float(os.environ.get("XORA_KEEP_GB", "4"))
# A job nobody asked about for this long is wiped.
WIPE_AFTER_S = 3600

# Everything that belongs to a job lives here. It is memory, not a disk.
RAM = Path(os.environ.get("XORA_RAM", "/dev/shm/xora"))


# Below this much memory (GB) models are unloaded between jobs that use different ones, and before a video's
# detail pass. Keeping them loaded saves minutes on big machines but makes small ones run out of memory.
ROOMY_GB = 64


def small(ram_gb: float) -> bool:
    """True on a machine with too little memory to keep the models of one job while the next loads its own."""
    return 0 < ram_gb < ROOMY_GB


def python(env: str) -> Path:
    """The Python of one of the separate environments that install.sh makes."""
    folder = ENVS / env
    return folder / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def ram_free() -> int:
    """Bytes free in the memory folder."""
    RAM.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(RAM).free


def in_memory(path: Path) -> bool:
    """True when this folder is really memory (tmpfs) and not a disk."""
    try:
        mounts = Path("/proc/mounts").read_text().splitlines()
    except OSError:
        return False
    path, best, kind = path.resolve(), "", ""
    for line in mounts:
        _, where, fs, *_ = line.split(" ")
        if (path == Path(where) or Path(where) in path.parents) and len(where) >= len(best):
            best, kind = where, fs
    return kind in ("tmpfs", "ramfs")
