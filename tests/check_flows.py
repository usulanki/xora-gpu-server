"""Checks every workflow against the real ComfyUI, without a GPU and without any model file.

    python tests/check_flows.py path/to/ComfyUI

ComfyUI itself decides: unknown nodes, missing inputs, wrong types and unknown choices are all errors.
Empty files stand in for the models, so nothing is loaded or run.
"""

import asyncio
import os
import shutil
import sys
import tempfile
import wave
from pathlib import Path

comfy_root = Path(sys.argv[1]).resolve()
box = Path(tempfile.mkdtemp(prefix="xora-flows-"))
os.environ["XORA_BIG"], os.environ["XORA_RAM"] = str(box / "big"), str(box / "ram")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from xora import catalog, flows  # noqa: E402
from xora.settings import MODELS, RAM  # noqa: E402

for m in catalog.ALL:
    for f in (*m.files, *m.instead):
        if isinstance(f, catalog.File):
            f.full.parent.mkdir(parents=True, exist_ok=True)
            f.full.write_bytes(b"")
for d in ("in", "out", "temp", "user", "loras"):
    (RAM / d).mkdir(parents=True, exist_ok=True)
for name in ("mine.safetensors", "mine-high.safetensors", "mine-low.safetensors"):
    (RAM / "loras" / name).write_bytes(b"")
from PIL import Image  # noqa: E402

for name in ("a.png", "b.png", "c.png"):
    Image.new("RGB", (64, 64)).save(RAM / "in" / name)
with wave.open(str(RAM / "in" / "v.wav"), "wb") as w:
    w.setparams((1, 2, 16000, 0, "NONE", ""))
    w.writeframes(b"\0\0" * 16000)
(RAM / "in" / "t.mp4").write_bytes(b"")

os.chdir(comfy_root)
sys.path.insert(0, str(comfy_root))
sys.argv = ["main.py", "--cpu", "--offline"]
import comfy.options  # noqa: E402

comfy.options.enable_args_parsing()
import folder_paths  # noqa: E402

folder_paths.models_dir = str(MODELS)
for key, (_, kinds) in list(folder_paths.folder_names_and_paths.items()):
    folder_paths.folder_names_and_paths[key] = ([str(MODELS / key)], kinds)
folder_paths.add_model_folder_path("loras", str(RAM / "loras"))
folder_paths.set_input_directory(str(RAM / "in"))
folder_paths.set_output_directory(str(RAM / "out"))
folder_paths.set_temp_directory(str(RAM / "temp"))
import execution  # noqa: E402
import nodes  # noqa: E402

asyncio.run(nodes.init_extra_nodes(init_custom_nodes=False, init_api_nodes=False))

mine, pair = [("mine.safetensors", 0.8)], [("mine-high.safetensors", "mine-low.safetensors", 1.0)]
ALL = {
    "klein, words only": flows.klein("x", [], 1344, 768, 1),
    "klein, pictures and trained": flows.klein("x", ["a.png", "b.png", "c.png"], 1344, 768, 1, mine),
    "qwen, full": flows.qwen("x", ["a.png", "b.png", "c.png"], 1024, 1024, 1, full=True),
    "qwen, fast": flows.qwen("x", ["a.png"], 1024, 1024, 1),
    "qwen, angle": flows.qwen("<sks> front view eye-level shot medium shot", ["a.png"], 1280, 720, 1, angle=True),
    "relight": flows.relight("a.png", "b.png", 1344, 768, 1),
    "detail, picture": flows.detail_picture("a.png", 2016, 1152, 1),
    "detail, video": flows.detail_movie("t.mp4", 1920, 1088, 24, 1, False),
    "h3, first frame": flows.h3("x", 1344, 768, 5, 1, "a.png", "b.png", [], [], [], True),
    "h3, references": flows.h3("x", 1344, 768, 15, 1, "a.png", "b.png", ["b.png", "c.png"], ["v.wav"], mine, True),
    "h3, fast and silent": flows.h3("x", 768, 1344, 5, 1, "a.png", None, ["b.png"], [], mine, False, fast=True),
    "wan, first frame": flows.wan("x", 1344, 768, 5, 1, "a.png", None, pair, False),
    "wan, first and last": flows.wan("x", 1344, 768, 3, 1, "a.png", "b.png", [], True),
    "wan, fast": flows.wan("x", 1344, 768, 5, 1, "a.png", None, pair, False, fast=True),
    "talk, one voice": flows.talk("x", "t.mp4", 832, 480, 200, ["v.wav"], [], 1),
    "talk, two voices": flows.talk("x", "t.mp4", 832, 480, 60, ["v.wav", "v.wav"], ["a.png", "b.png"], 1),
    "cutout": flows.cutout("a.png"),
    "3D figure": flows.figure("a.png", 1),
    "3D figure, light": flows.figure("a.png", 1, 15_000),
    "3D figure, four sides": flows.figure("a.png", 1, 15_000, {"left": "b.png", "back": "c.png", "right": "b.png"}),
    "3D figure, two sides": flows.figure("a.png", 1, 15_000, {"back": "c.png"}),
    "read pictures": flows.read("x", ["a.png", "b.png"], 800, 1),
    "read words": flows.read("x", [], 800, 1),
}


async def main() -> int:
    bad = 0
    for name, flow in ALL.items():
        ok, error, outputs, node_errors = await execution.validate_prompt("p", flow.nodes, None)
        # ComfyUI quietly drops a saving step it does not like, so all of them must have survived.
        lost = set(flow.wanted.values()) - set(outputs)
        said = [
            f"      {n} {e['class_type']}: {x['message']} ({x['details']})" for n, e in node_errors.items() for x in e["errors"]
        ]
        # Inputs a node does not know are ignored by ComfyUI. Here they are mistakes.
        for n, node in flow.nodes.items():
            cls = nodes.NODE_CLASS_MAPPINGS[node["class_type"]]
            known = cls.INPUT_TYPES()
            names = {k for part in ("required", "optional") for k in known.get(part, {})}
            said += [
                f"      {n} {node['class_type']}: no input called {k}" for k in node["inputs"] if k.split(".")[0] not in names
            ]
        good = ok and not lost and not said
        bad += not good
        print(f"{'ok ' if good else 'BAD'} {name}, {len(flow.nodes)} nodes")
        if not good:
            print("\n".join(said) or f"      {error}")
    return bad


try:
    bad = asyncio.run(main())
finally:
    shutil.rmtree(box, ignore_errors=True)
sys.exit(bad)
