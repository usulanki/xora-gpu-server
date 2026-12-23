"""Stands in for ai-toolkit: reads the settings, shows the same progress bar and saves small files."""

import json
import struct
import sys
from pathlib import Path

name = json.loads(Path(sys.argv[1]).read_text("utf-8"))["config"]
own = name["process"][0]
folder, steps, arch = Path(own["datasets"][0]["folder_path"]), own["train"]["steps"], own["model"]["arch"]
pictures = sorted(folder.glob("*.png"))
assert len(pictures) >= 4 and all(p.with_suffix(".txt").read_text("utf-8").startswith("xora_") for p in pictures)
for i in range(0, steps + 1, steps // 4):
    sys.stderr.write(f"\r{name['name']}:  {100 * i // steps}%|██   | {i}/{steps} [00:01<00:02, lr: 1.0e-04]")
    sys.stderr.flush()


def save(end: str, keys: list[str]) -> None:
    table, at = {"__metadata__": {"format": "pt", "captions": "private words"}}, 0
    for k in keys:
        table[k] = {"dtype": "F32", "shape": [2, 2], "data_offsets": [at, at + 16]}
        at += 16
    text = json.dumps(table).encode()
    out = Path(own["training_folder"]) / name["name"]
    out.mkdir(parents=True, exist_ok=True)
    numbers = b"".join(struct.pack("<4f", *(hash((end, k, i)) % 97 for i in range(4))) for k in keys)
    (out / f"{name['name']}{end}.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + numbers)


keys = ["blocks.0.lora_A.weight", "blocks.0.lora_B.weight"]
if arch.startswith("wan22"):
    save("_high_noise", keys)
    save("_low_noise", keys)
else:
    save("", keys)
