"""Trains a face or a place, with ai-toolkit. One job makes two files: one for stills and one for the video engine.

Everything the training reads and writes is in memory. The trained files go back to your PC and are then wiped.
"""

import json
import re
import struct
from pathlib import Path

from PIL import Image

from . import catalog as c
from . import flows, helpers, pics
from .comfy import Failed
from .settings import BEST, MODELS, TRAINER

NAMES = {
    "klein-9b": "FLUX.2 klein 9B", "klein-4b": "FLUX.2 klein 4B", "h3": "MiniMax H3", "wan": "Wan 2.2",
}  # fmt: skip
STEPS = {"klein-9b": 2000, "klein-4b": 2000, "h3": 1800, "wan": 2400}
MARK = "xora_made_for"
LONGEST = 1536


# ---------- Trained files (safetensors) ----------
def head(data: bytes) -> tuple[dict, int]:
    """The table of contents of a safetensors file, and where its numbers start."""
    size = struct.unpack_from("<Q", data)[0] if len(data) > 8 else 0
    if not 1 < size <= min(100_000_000, len(data) - 8):
        raise Failed("A trained file is damaged. Train again, or send another version.")
    try:
        return json.loads(data[8 : 8 + size]), 8 + size
    except ValueError:
        raise Failed("A trained file is damaged. Train again, or send another version.") from None


def write(table: dict, *numbers: bytes) -> bytes:
    text = json.dumps(table, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    return b"".join((struct.pack("<Q", len(text)), text, *numbers))


def signed(data: bytes, made_for: str) -> bytes:
    """Writes into the file which model it belongs to. Drops everything else the trainer noted, such as captions."""
    table, at = head(data)
    table["__metadata__"] = {"format": "pt", MARK: made_for}
    return write(table, data[at:])


def made_for(data: bytes) -> str:
    """Which model a trained file belongs to. Empty when the file does not say."""
    return head(data)[0].get("__metadata__", {}).get(MARK, "")


def pack(high: bytes, low: bytes) -> bytes:
    """Wan 2.2 has two halves with a trained file each. Your PC keeps them as one."""
    table: dict = {"__metadata__": {"format": "pt", MARK: "wan"}}
    parts, at = [], 0
    for name, data in (("high", high), ("low", low)):
        own, start = head(data)
        for key, x in own.items():
            if key != "__metadata__":
                table[f"{name}/{key}"] = {**x, "data_offsets": [n + at for n in x["data_offsets"]]}
        parts.append(data[start:])
        at += len(data) - start
    return write(table, *parts)


def unpack(data: bytes) -> tuple[bytes, bytes]:
    table, start = head(data)
    done = []
    for name in ("high", "low"):
        own = {k[len(name) + 1 :]: x for k, x in table.items() if k.startswith(name + "/")}
        if not own:
            raise Failed("This trained file does not have both halves that Wan 2.2 needs. Train again.")
        first = min(x["data_offsets"][0] for x in own.values())
        last = max(x["data_offsets"][1] for x in own.values())
        fixed = {k: {**x, "data_offsets": [n - first for n in x["data_offsets"]]} for k, x in own.items()}
        done.append(write({"__metadata__": {"format": "pt", MARK: "wan"}, **fixed}, data[start + first : start + last]))
    return done[0], done[1]


# ---------- Settings for the trainer ----------
def settings(base: str, name: str, pictures: Path, out: Path, steps: int) -> dict:
    """What ai-toolkit gets. The numbers follow its own examples for cards with 24 GB."""
    adapters = MODELS / "training" / "adapters"
    data = {
        "folder_path": str(pictures), "caption_ext": "txt", "caption_dropout_rate": 0.05, "num_frames": 1,
        "cache_latents": True, "shrink_video_to_frames": True, "resolution": [512, 768, 1024],
    }  # fmt: skip
    learn = {
        "batch_size": 1, "steps": steps, "gradient_accumulation": 1, "train_unet": True, "train_text_encoder": False,
        "gradient_checkpointing": True, "noise_scheduler": "flowmatch", "optimizer": "adamw8bit", "lr": 1e-4,
        "optimizer_params": {"weight_decay": 1e-4}, "dtype": "bf16", "disable_sampling": True,
        # The words are read once. After that the text model leaves the graphics memory.
        "cache_text_embeddings": True,
    }  # fmt: skip
    size, extra = 32, {}
    if base.startswith("klein"):
        learn["timestep_type"] = "weighted"
        model = {
            "name_or_path": str(MODELS / "training" / base), "arch": f"flux2_{base.replace('-', '_')}",
            "quantize": True, "qtype": "qfloat8", "quantize_te": True, "qtype_te": "qfloat8", "low_vram": True,
            "model_kwargs": {"match_target_res": False},
        }  # fmt: skip
    elif base == "h3":
        size, extra = 16, {"network_kwargs": {"ignore_if_contains": ["adaln_proj"]}}
        learn["timestep_type"] = "shift"
        model = {
            "name_or_path": "Comfy-Org/MiniMax-H3", "arch": "minimax_h3_ref2va", "quantize": True, "qtype": "convrot8",
            "quantize_te": True, "qtype_te": "nvfp4", "low_vram": True,
            "assistant_lora_path": str(adapters / c.H3_ADAPTER.name),
        }  # fmt: skip
    else:
        learn |= {"timestep_type": "linear", "switch_boundary_every": 10}
        model = {
            "name_or_path": "ai-toolkit/Wan2.2-I2V-A14B-Diffusers-bf16", "arch": "wan22_14b_i2v", "quantize": True,
            "qtype": f"uint4|{adapters / c.WAN_ARA.name}", "quantize_te": True, "qtype_te": "qfloat8", "low_vram": True,
            "model_kwargs": {"train_high_noise": True, "train_low_noise": True},
        }  # fmt: skip
    return {
        "job": "extension",
        "config": {
            "name": name,
            "process": [
                {
                    "type": "sd_trainer", "training_folder": str(out), "device": "cuda:0",
                    "network": {"type": "lora", "linear": size, "linear_alpha": size, **extra},
                    # One save at the end. Nothing in between.
                    "save": {"dtype": "float16", "save_every": steps * 10, "max_step_saves_to_keep": 1},
                    "logging": {"log_every": 100, "use_ui_logger": False},
                    "datasets": [data], "train": learn, "model": model,
                }
            ],
        },
        "meta": {"name": "[name]", "version": "1.0"},
    }  # fmt: skip


# ---------- The job ----------
def small(im: Image.Image) -> Image.Image:
    im = im.copy()
    im.thumbnail((LONGEST, LONGEST), Image.Resampling.LANCZOS)
    return im


ASK = {
    "person": (
        "Describe this picture in one short sentence for a picture model: the framing and direction of the view, the "
        "expression, pose, clothes, light and background. Call them only \"the person\". Do not describe the face, hair, "
        "skin, age or body, and do not guess who it is. Answer with the sentence only."
    ),
    "place": (
        "Describe this picture in one short sentence for a picture model: the camera height and direction, how close it "
        "is, the time of day, weather and light. Call the location only \"the place\". Do not describe its buildings or "
        "objects. Answer with the sentence only."
    ),
}
PLAIN = {"person": "a picture of the person", "place": "a picture of the place"}


async def captions(w, pictures: list[Image.Image], subject: str, trigger: str) -> list[str]:
    """Words for every picture. What is described can later be changed, what is not described becomes the character."""
    if not c.have("writer"):
        return [f"{trigger}, {PLAIN[subject]}" for _ in pictures]
    out = []
    for i, im in enumerate(pictures):
        w.part(1 + 7 * i / len(pictures), 1 + 7 * (i + 1) / len(pictures), f"Describing picture {i + 1} of {len(pictures)}")
        try:
            got = (await w.run(flows.read(ASK[subject], [w.lay(im)], 120, 7 + i)))["out"][0].decode(errors="replace")
        except Failed:
            got = ""
        got = re.sub(r"<think>.*?</think>", "", got, flags=re.S).strip().strip('"')
        line = " ".join(got.split())[:300] or PLAIN[subject]
        out.append(f"{trigger}, {line}")
    return out


async def one(w, base: str, folder: Path, room: Path, steps: int, low: float, high: float, step: str) -> dict[str, bytes]:
    """Trains one file. Returns everything it saved, by the end of the name."""
    w.part(low, high, f"{step}: loading the model")
    config, out = room / f"{base}.json", room / f"out-{base}"
    config.write_text(json.dumps(settings(base, "xora", folder, out, steps)), "utf-8")

    def heard(line: str) -> None:
        # The progress bar of the trainer: "xora:  12%|█▏ | 240/2000 [05:10<37:50, …"
        found = re.search(rf"\b(\d+)/{steps} \[", line)
        if found:
            w.step = f"{step}: step {found[1]} of {steps}"
            w.tell(int(found[1]) / steps)

    await helpers.program("train", ["run.py", str(config)], TRAINER, room, heard, {"MODELS_PATH": str(MODELS)})
    saved = {p.stem.removeprefix("xora").lstrip("_"): p.read_bytes() for p in (out / "xora").glob("*.safetensors")}
    if not saved:
        raise Failed("The training ended without a file. The graphics memory or the memory of this server may be too small.")
    return saved


async def run(w) -> None:
    p, video = w.params, "wan" if w.params["engine"] == "wan" else "h3"
    kit = c.BY_ID[c.kit_for(video)]
    if not c.have(kit.id):
        raise Failed(f"The {kit.name} is not installed on this server. Install it on the Engines screen.")
    # The file for stills is made only with the kit for stills, and it must fit the FLUX.2 klein this server draws
    # with. Without it, the training makes the video file alone: stills drawn by Qwen do not use the other one anyway.
    still = c.klein()[2]
    stills = c.have("train-flux") and (c.KLEIN9_BASE if still == "klein-9b" else c.KLEIN4_BASE).here()
    if c.have("train-flux") and not stills:
        w.meta["stills"] = f"The kit for stills lacks the base of {NAMES[still]}, so only the video file was trained."
    pictures = [small(w.pic(r)) for r in w.many("img-")]
    if len(pictures) < 4:
        raise Failed("Training needs at least 4 pictures. 15 to 40 work best.")
    subject = "place" if p["subject"] == "place" else "person"
    w.part(0, 1, "Reading the pictures")
    lines = await captions(w, pictures, subject, p["trigger"])
    # The trainer needs all of the memory.
    await w.comfy.stop()
    share = 1.0 if BEST else 0.5
    if subject == "place":
        share *= 0.75
    with pics.Room() as r:
        folder = r / "pictures"
        folder.mkdir()
        for i, (im, line) in enumerate(zip(pictures, lines, strict=True)):
            (folder / f"{i:03}.png").write_bytes(pics.png(im))
            (folder / f"{i:03}.txt").write_text(line, "utf-8")
        a, b = (round(STEPS[still] * share) if stills else 0), round(STEPS[video] * share)
        w.unmarked.add("video.safetensors")
        if stills:
            made = await one(w, still, folder, r, a, 8, 48, "Training the image file")
            w.out["image.safetensors"] = signed(next(iter(made.values())), still)
            if still == "klein-9b":
                w.marks.add(c.BY_ID["flux"].name)
        made = await one(w, video, folder, r, b, 48 if stills else 8, 99, "Training the video file")
    if video == "wan":
        if "high_noise" not in made or "low_noise" not in made:
            raise Failed("The training of Wan 2.2 ended without both of its files. Try again.")
        w.out["video.safetensors"] = pack(made["high_noise"], made["low_noise"])
    else:
        w.out["video.safetensors"] = signed(next(iter(made.values())), video)
    w.meta["steps"] = a + b
