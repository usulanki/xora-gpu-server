"""Stand-ins for everything that needs a graphics card or a model file, for the tests and for serve.py.

Import this before anything from xora: it chooses the temporary folder that the server works in.
"""

import os
import shutil
import socket
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
BOX = Path(tempfile.mkdtemp(prefix="xora-server-test-"))
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    free_port = s.getsockname()[1]
os.environ |= {"XORA_BIG": str(BOX / "big"), "XORA_RAM": str(BOX / "ram"), "XORA_COMFY_PORT": str(free_port)}
if "XORA_FFMPEG" not in os.environ:
    own = HERE.parent.parent / "studio/node_modules/ffmpeg-static" / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
    os.environ["XORA_FFMPEG"] = shutil.which("ffmpeg") or str(own)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from xora import catalog, comfy, faces, helpers, train  # noqa: E402

MISSING: set[str] = set()  # Models that count as not installed.


def clear_up() -> None:
    shutil.rmtree(BOX, ignore_errors=True)


def models(put: Callable = setattr) -> None:
    """ComfyUI, the voices, the 3D tool and the trainer."""

    def python(_env):
        return Path(sys.executable)

    put(comfy, "python", python)
    put(comfy, "COMFY", HERE / "fake_comfy")
    put(helpers, "python", python)
    put(helpers, "SCRIPTS", HERE / "fake_helpers")
    put(helpers, "WORLD", HERE)
    put(train, "TRAINER", HERE / "fake_trainer")
    put(catalog, "have", lambda m: m not in MISSING)
    put(catalog.File, "here", lambda self: True)


class SwapNet:
    """Paints stripes where the repair model would paint a face."""

    class In:
        def __init__(self, name, shape):
            self.name, self.shape = name, shape

    def get_inputs(self):
        return [self.In("target", [1, 3, 256, 256]), self.In("source", [1, 512])]

    def run(self, _, given):
        out = given["target"].copy()
        out[:, :, ::8] = -out[:, :, ::8]
        return [out]


def _find(self, image, sure=0.5):
    strong = (image.max(2).astype(int) - image.min(2) > 150).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(strong)
    found = []
    for x, y, w, h, area in stats[1:n]:
        if area > 150:
            points = faces.KNOW * [w, h] + [x, y]
            found.append(faces.Face(np.array([x, y, x + w, y + h], float), points.astype(np.float32), 0.9))
    return sorted(found, key=lambda f: -f.width)


def _read(self, file, image, face):
    (x0, y0), (x1, y1) = (face.box[i : i + 2] * 0.6 + face.box[2 - i : 4 - i] * 0.4 for i in (0, 2))
    line = np.zeros(512, np.float32)
    line[:3] = image[int(y0) : int(y1) + 1, int(x0) : int(x1) + 1].reshape(-1, 3).mean(0)
    return faces.unit(line)


def _patches(self, image):
    small = cv2.resize(image, (28, 16), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1, 3)
    return faces.unit(small - 127)


def painted_faces(put: Callable = setattr) -> None:
    """The face and place models. A face is a disc in a strong colour, and its colour is the person."""
    put(faces.Eyes, "find", _find)
    put(faces.Eyes, "_read", _read)
    put(faces.Eyes, "_patches", _patches)
    put(faces.Eyes, "model", lambda self, file: SwapNet())
