"""Every model this server can use: where it comes from, where it goes, and what its licence allows.

`commercial` is one of
  "yes"     free for commercial use
  "limits"  commercial use is allowed, with limits written in `note`
  "no"      not for commercial use
"""

import json
import shutil
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from .settings import BIG, MODELS

HF = "https://huggingface.co/"
PINS: dict = json.loads((Path(__file__).parent / "pins.json").read_text())


@dataclass(frozen=True)
class File:
    repo: str
    path: str
    to: str  # Folder inside `models`, in ComfyUI's own layout.

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    @property
    def full(self) -> Path:
        return MODELS / self.to / self.name

    @property
    def rev(self) -> str:
        return PINS[self.repo]["rev"]

    @property
    def size(self) -> int:
        return PINS[self.repo]["files"][self.path][0]

    @property
    def sha256(self) -> str:
        return PINS[self.repo]["files"][self.path][1]

    def here(self) -> bool:
        try:
            return self.full.stat().st_size == self.size
        except OSError:
            return False


@dataclass(frozen=True)
class Repo:
    """A whole repository, kept in Hugging Face's own cache because its code looks for it there."""

    repo: str
    gb: float
    only: tuple[str, ...] = ()

    @property
    def rev(self) -> str:
        return PINS[self.repo]["rev"]

    @property
    def mark(self) -> Path:
        return BIG / "hf" / "done" / (self.repo.replace("/", "--") + ".ok")

    @property
    def folder(self) -> Path:
        return BIG / "hf" / "hub" / f"models--{self.repo.replace('/', '--')}"

    def here(self) -> bool:
        """The mark alone is not enough: the files must lie where the programs look for them."""
        return self.mark.exists() and (self.folder / "snapshots" / self.rev).is_dir()


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    job: str
    licence: str
    link: str
    commercial: str
    files: tuple = ()
    note: str = ""
    env: str = ""  # A separate Python environment it needs.
    gated: bool = False
    instead: tuple = field(default=())  # Files that do the same job when the best ones cannot be had.
    plain: tuple[str, str, str] = ("", "", "")  # Name, licence and commercial use with those files.
    vram: int = 24

    def here(self) -> bool:
        return all(f.here() for f in self.files) or bool(self.instead and all(f.here() for f in self.instead))

    def terms(self) -> dict[str, str]:
        """Name, licence and commercial use of what this server really has."""
        name, licence, commercial = self.name, self.licence, self.commercial
        if self.instead and not all(f.here() for f in self.files) and all(f.here() for f in self.instead):
            name, licence, commercial = self.plain
        return {"name": name, "licence": licence, "commercial": commercial}


def f(repo: str, path: str, to: str) -> File:
    return File(repo, path, to)


DIFF, TEXT, VAE, LORA = "diffusion_models", "text_encoders", "vae", "loras"
_H3, _TURBO = "Comfy-Org/MiniMax-H3", "lightx2v/Minimax-h3-Turbo"
_QE, _QI = "Comfy-Org/Qwen-Image-Edit_ComfyUI", "Comfy-Org/Qwen-Image_ComfyUI"
_W22, _W21 = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "Comfy-Org/Wan_2.1_ComfyUI_repackaged"
_K9, _K4, _KB = "Comfy-Org/flux2-klein-9B", "Comfy-Org/flux2-klein", "black-forest-labs/FLUX.2-klein-"

KLEIN9 = f(_KB + "9b-fp8", "flux-2-klein-9b-fp8.safetensors", DIFF)
KLEIN9_TEXT = f(_K9, "split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors", TEXT)
KLEIN4 = f(_K4, "split_files/diffusion_models/flux-2-klein-4b.safetensors", DIFF)
KLEIN4_TEXT = f(_K4, "split_files/text_encoders/qwen_3_4b.safetensors", TEXT)
KLEIN_VAE = f(_K4, "split_files/vae/flux2-vae.safetensors", VAE)
KLEIN9_BASE = f(_KB + "base-9B", "flux-2-klein-base-9b.safetensors", "training/klein-9b")
KLEIN4_BASE = f(_KB + "base-4B", "flux-2-klein-base-4b.safetensors", "training/klein-4b")

QWEN = f(_QE, "split_files/diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors", DIFF)
QWEN_TEXT = f(_QI, "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", TEXT)
QWEN_VAE = f(_QI, "split_files/vae/qwen_image_vae.safetensors", VAE)
_FAST = "lightx2v/Qwen-Image-Edit-2511-Lightning"
QWEN_FAST = f(_FAST, "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors", LORA)
QWEN_FAST4 = f(_FAST, "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors", LORA)
ANGLES = f(
    "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA", "qwen-image-edit-2511-multiple-angles-lora.safetensors", LORA
)

_Q21 = "Comfy-Org/Qwen-Image-2.1"
QWEN21 = f(_Q21, "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors", DIFF)
QWEN21_TEXT = f(_Q21, "text_encoders/qwen3vl_8b_int8_convrot.safetensors", TEXT)
QWEN21_VAE = f(_Q21, "vae/qwen_image_2.1_vae_bf16.safetensors", VAE)
# Its own 8-step schedule, from the official Turbo template.
QWEN21_SIGMAS = "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0"

LIGHT = f(_QE,"split_files/diffusion_models/qwen_image_edit_2509_fp8mixed.safetensors", DIFF)
LIGHT_MOVE = f(_QE, "split_files/loras/Qwen-Image-Edit-2509-Light-Migration.safetensors", LORA)
LIGHT_SET = f(_QE, "split_files/loras/Qwen-Image-Edit-2509-Relight.safetensors", LORA)
LIGHT_FAST = f(
    "lightx2v/Qwen-Image-Lightning",
    "Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-4steps-V1.0-bf16.safetensors",
    LORA,
)

H3_FIRST = f(_H3, "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", DIFF)
H3_REFS = f(_H3, "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", DIFF)
H3_TEXT = f(_H3, "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", TEXT)
H3_VAE = f(_H3, "vae/minimax_h3_video_vae_int8_convrot.safetensors", VAE)
H3_SOUND = f(_H3, "vae/minimax_h3_audio_vae_fp32.safetensors", VAE)
H3_VAE_TRAIN = f(_H3, "vae/minimax_h3_video_vae_fp16.safetensors", VAE)
H3_FIRST_FAST = f(_TURBO, "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors", LORA)
H3_REFS_FAST = f(_TURBO, "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors", LORA)
H3_REAL = f("fal/MiniMax-H3-Realism-People-LoRA", "h3-realism-people-t2v-i2v-r2v.safetensors", LORA)
H3_ADAPTER = f(
    "ostris/minimax_h3_training_adapter", "minimax_h3_ref2va_training_adapter_v3.safetensors", "training/adapters"
)

WAN_TEXT = f(_W22, "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", TEXT)
WAN_VAE = f(_W22, "split_files/vae/wan_2.1_vae.safetensors", VAE)
WAN = tuple(
    f(_W22, f"split_files/diffusion_models/wan2.2_i2v_{x}_noise_14B_fp8_scaled.safetensors", DIFF)
    for x in ("high", "low")
)
WAN_FULL = tuple(
    f(_W22, f"split_files/diffusion_models/wan2.2_i2v_{x}_noise_14B_fp16.safetensors", DIFF) for x in ("high", "low")
)
WAN_FAST = tuple(
    f(_W22, f"split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_{x}_noise.safetensors", LORA)
    for x in ("high", "low")
)
WAN_ARA = f(
    "ostris/accuracy_recovery_adapters", "wan22_14b_i2v_torchao_uint4.safetensors", "training/adapters"
)
SMOOTH = f("Comfy-Org/frame_interpolation", "frame_interpolation/film_net_fp16.safetensors", "frame_interpolation")

TALK = f(_W21, "split_files/diffusion_models/wan2.1_i2v_480p_14B_fp8_scaled.safetensors", DIFF)
TALK_ONE = f(_W21, "split_files/model_patches/wan2.1_infiniteTalk_single_fp16.safetensors", "model_patches")
TALK_TWO = f(_W21, "split_files/model_patches/wan2.1_infiniteTalk_multi_fp16.safetensors", "model_patches")
TALK_EAR = f("Kijai/wav2vec2_safetensors", "wav2vec2-chinese-base_fp16.safetensors", "audio_encoders")
TALK_FAST = f(
    "Kijai/WanVideo_comfy", "Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors", LORA
)

DETAIL = f("Comfy-Org/SeedVR2", "diffusion_models/seedvr2_7b_int8_convrot.safetensors", DIFF)
DETAIL_SMALL = f("Comfy-Org/SeedVR2", "diffusion_models/seedvr2_3b_int8_convrot.safetensors", DIFF)
DETAIL_VAE = f("Comfy-Org/SeedVR2", "vae/seedvr2_ema_vae_fp16.safetensors", VAE)

SHAPE = f("Comfy-Org/TRELLIS.2", "diffusion_models/trellis_2_int8_convrot.safetensors", DIFF)
SHAPE_VAE = f("Comfy-Org/TRELLIS.2", "vae/trellis_2_shape_vae_bf16.safetensors", VAE)
SHAPE_PAINT = f("Comfy-Org/TRELLIS.2", "vae/trellis_2_texture_vae_bf16.safetensors", VAE)
SHAPE_EYE = f("Comfy-Org/TRELLIS.2", "clip_vision/dino_v3_vit_l.safetensors", "clip_vision")
VIEWS4 = f("Comfy-Org/Pixal3D", "diffusion_models/pixal3d_multiview_int8_convrot.safetensors", DIFF)
VIEWS4_EYE = f("Comfy-Org/Pixal3D", "clip_vision/dino_v3_L_naf_fp32.safetensors", "clip_vision")
CUTOUT = f("Comfy-Org/BiRefNet", "background_removal/birefnet.safetensors", "background_removal")

FACE_FIND = f("fal/AuraFace-v1", "scrfd_10g_bnkps.onnx", "faces")
FACE_KNOW = f("fal/AuraFace-v1", "glintr100.onnx", "faces")
PLACE_KNOW = f("onnx-community/dinov2-base-ONNX", "onnx/model.onnx", "places")
SWAP = f("facefusion/models-3.3.0", "hyperswap_1a_256.onnx", "faces")
SWAP_KNOW = f("facefusion/models-3.0.0", "arcface_w600k_r50.onnx", "faces")
WRITER = f("Comfy-Org/Qwen3-VL", "text_encoders/qwen3vl_8b_fp8_scaled.safetensors", TEXT)

H3_LICENCE = "MiniMax H3 community licence"
H3_NOTE = (
    "Free for commercial use up to US$20 million yearly revenue. Not for use or release in the US, EU, UK or South Korea."
)

ALL = [
    Model(
        "flux", "FLUX.2 klein 9B", "Stills with your trained faces", "FLUX non-commercial licence",
        HF + "black-forest-labs/FLUX.2-klein-9B", "no", (KLEIN9, KLEIN9_TEXT, KLEIN_VAE),
        "Needs your Hugging Face token. Without one the server uses FLUX.2 klein 4B (Apache 2.0).",
        gated=True, instead=(KLEIN4, KLEIN4_TEXT, KLEIN_VAE), plain=("FLUX.2 klein 4B", "Apache 2.0", "yes"),
    ),
    Model(
        "qwen", "Qwen-Image-Edit-2511", "Cards, looks and edits", "Apache 2.0",
        HF + "Qwen/Qwen-Image-Edit-2511", "yes", (QWEN, QWEN_TEXT, QWEN_VAE, QWEN_FAST, CUTOUT),
    ),
    Model(
        "qwen21", "Qwen-Image-2.1 Turbo", "Cards, looks and edits in 8 steps", "Qwen Research Licence",
        HF + "Qwen/Qwen-Image-2.1-Turbo", "no", (QWEN21, QWEN21_TEXT, QWEN21_VAE, CUTOUT),
        "For research and evaluation only. Used instead of Qwen-Image-Edit-2511 when the server starts with "
        "XORA_QWEN=2.1. Pictures with the angle add-on or community LoRAs still use 2511.",
    ),
    Model(
        "angles", "Multiple-Angles add-on", "96 camera positions of a place", "Apache 2.0",
        HF + "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA", "yes",
        (QWEN, QWEN_TEXT, QWEN_VAE, QWEN_FAST4, ANGLES),
    ),
    Model(
        "light", "Qwen light add-ons", "Matches the light on people to the place", "Apache 2.0",
        HF + "Comfy-Org/Qwen-Image-Edit_ComfyUI", "yes",
        (LIGHT, LIGHT_MOVE, LIGHT_SET, LIGHT_FAST, QWEN_TEXT, QWEN_VAE),
    ),
    Model(
        "h3", "MiniMax H3", "Video with sound", H3_LICENCE, HF + "MiniMaxAI/MiniMax-H3", "limits",
        (H3_FIRST, H3_REFS, H3_TEXT, H3_VAE, H3_SOUND, H3_FIRST_FAST, H3_REFS_FAST), H3_NOTE,
    ),
    Model(
        "real", "H3 Realism People", "Film look for people in H3 videos. Optional: off unless XORA_H3_REAL is set", H3_LICENCE,
        HF + "fal/MiniMax-H3-Realism-People-LoRA", "limits", (H3_REAL,), H3_NOTE,
    ),
    Model(
        "wan", "Wan 2.2 I2V 14B, compressed", "Video, second engine", "Apache 2.0",
        HF + "Wan-AI/Wan2.2-I2V-A14B", "yes", (*WAN, *WAN_FAST, WAN_TEXT, WAN_VAE, SMOOTH),
    ),
    Model(
        "wanf", "Wan 2.2 I2V 14B", "Video on big servers", "Apache 2.0",
        HF + "Wan-AI/Wan2.2-I2V-A14B", "yes", (*WAN_FULL, *WAN_FAST, WAN_TEXT, WAN_VAE, SMOOTH), vram=80,
    ),
    Model(
        "talk", "InfiniteTalk", "Lip-sync", "Apache 2.0", "https://github.com/MeiGen-AI/InfiniteTalk", "yes",
        (TALK, TALK_ONE, TALK_TWO, TALK_EAR, TALK_FAST, WAN_TEXT, WAN_VAE),
    ),
    Model(
        "detail", "SeedVR2", "Sharp detail in stills and video", "Apache 2.0",
        HF + "ByteDance-Seed/SeedVR2-7B", "yes", (DETAIL, DETAIL_SMALL, DETAIL_VAE),
    ),
    Model(
        "aura", "AuraFace and DINOv2", "Face and place check", "Apache 2.0", HF + "fal/AuraFace-v1", "yes",
        (FACE_FIND, FACE_KNOW, PLACE_KNOW),
    ),
    Model(
        "swap", "HyperSwap", "Repairs a face that drifted", "ResearchRAIL", HF + "facefusion/models-3.3.0", "no",
        (SWAP, SWAP_KNOW), "For research and private use. Its face reader (InsightFace) is also non-commercial.",
    ),
    Model(
        "trellis", "TRELLIS.2", "3D models for games", "MIT", HF + "microsoft/TRELLIS.2-4B", "yes",
        (SHAPE, SHAPE_VAE, SHAPE_PAINT, SHAPE_EYE, CUTOUT),
    ),
    Model(
        "pixal", "Pixal3D multi-view", "3D models for games, from 2 to 4 sides", "MIT", HF + "TencentARC/Pixal3D", "yes",
        (VIEWS4, SHAPE_VAE, SHAPE_PAINT, VIEWS4_EYE, CUTOUT), "Its makers do not offer it in the EU.",
    ),
    Model(
        "tts", "Qwen3-TTS", "English voices", "Apache 2.0", HF + "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "yes",
        (Repo("Qwen/Qwen3-TTS-12Hz-1.7B-Base", 4.6),), env="voice",
    ),
    Model(
        "indic", "IndicF5", "Indian-language voices", "MIT", HF + "ai4bharat/IndicF5", "yes",
        (Repo("ai4bharat/IndicF5", 1.5), Repo("charactr/vocos-mel-24khz", 0.1)),
        "Needs your Hugging Face token.", env="indic", gated=True,
    ),
    Model(
        "mirror", "WorldMirror 2.0", "3D location set", "Tencent HY-World community licence",
        HF + "tencent/HY-World-2.0", "limits", (Repo("tencent/HY-World-2.0", 5.1, ("HY-WorldMirror-2.0/*",)),),
        "Not for use in the EU, UK or South Korea.", env="world",
    ),
    Model(
        "writer", "Qwen3-VL 8B", "Sorts images, reads scripts, describes pictures", "Apache 2.0",
        HF + "Qwen/Qwen3-VL-8B-Instruct", "yes", (WRITER,),
    ),
    # Training comes in three kits, so each engine downloads only what its own training needs. Files they share with
    # each other or with the engines, and the training program itself, are downloaded once and then found again.
    Model(
        "train-h3", "Training kit for MiniMax H3", "Trains faces and places for H3 videos", H3_LICENCE,
        "https://github.com/ostris/ai-toolkit", "limits",
        (H3_REFS, H3_TEXT, H3_VAE_TRAIN, H3_SOUND, H3_ADAPTER, Repo("MiniMaxAI/MiniMax-H3", 0.1, ("*.json", "*.txt", "*.jinja", "*.model"))),
        H3_NOTE, env="train",
    ),
    Model(
        "train-wan", "Training kit for Wan 2.2", "Trains faces and places for Wan videos", "Apache 2.0",
        "https://github.com/ostris/ai-toolkit", "yes",
        (
            WAN_ARA, WAN_TEXT, Repo("ai-toolkit/Wan2.2-I2V-A14B-Diffusers-bf16", 57.2), Repo("ai-toolkit/wan2.1-vae", 0.3),
            # Only the word list and settings of this text model. Its weights are WAN_TEXT.
            Repo("ai-toolkit/umt5_xxl_encoder", 0.01, ("*.json", "*.model")),
        ),
        env="train",
    ),
    Model(
        "train-flux", "Training kit for stills", "Trains the file that FLUX.2 klein stills use. Optional", "FLUX non-commercial licence",
        "https://github.com/ostris/ai-toolkit", "no",
        (KLEIN9_BASE, Repo("Qwen/Qwen3-8B", 16.4), Repo("ai-toolkit/flux2_vae", 0.4)),
        "Without it, training makes only the video file. A still file trained on FLUX.2 klein 9B keeps its "
        "non-commercial licence. Without a token it trains on klein 4B.",
        env="train", gated=True, plain=("Training kit for stills", "Apache 2.0", "yes"),
        instead=(KLEIN4_BASE, Repo("Qwen/Qwen3-4B", 8.1), Repo("ai-toolkit/flux2_vae", 0.4)),
    ),
]
BY_ID = {m.id: m for m in ALL}
# The one training kit of older versions is now three. Its name still installs all of them.
KITS = {"trainer": ("train-h3", "train-wan", "train-flux")}


def missing_gb(m: Model) -> float:
    """GB of this engine that are not on the disk yet. Files another engine already brought count as here."""
    import os

    token = os.environ.get("HF_TOKEN") or (BIG / "hf" / "token").exists()
    things = m.instead if m.instead and not token else m.files
    return sum((x.size / 1e9 if isinstance(x, File) else x.gb) for x in things if not x.here())


def parts(m: Model) -> list[dict]:
    """The files of a model as this server would bring them, for the Engines screen: name, folder, size, here."""
    import os

    token = os.environ.get("HF_TOKEN") or (BIG / "hf" / "token").exists()
    things = m.instead if m.instead and not token and not all(x.here() for x in m.files) else m.files
    return [
        {"name": x.name, "to": x.to, "gb": round(x.size / 1e9, 2), "here": x.here()}
        if isinstance(x, File)
        else {"name": x.repo, "to": "hf", "gb": round(x.gb, 2), "here": x.here()}
        for x in things
    ]


# ---------- Taking a model off the disk ----------
def _used(but: Model, coming: Iterable[str] = ()) -> dict[File | Repo, list[str]]:
    """The files that the other models on this server need, and the names of those models."""
    used: dict[File | Repo, list[str]] = {}
    for m in ALL:
        if m.id == but.id:
            continue
        for things in (m.files, m.instead):
            if things and (m.id in coming or all(x.here() for x in things)):
                for x in things:
                    used.setdefault(x, []).append(m.name)
    return used


def owned(m: Model, coming: Iterable[str] = ()) -> tuple[list[File | Repo], float, list[str]]:
    """What goes when this model is uninstalled: its files that no other installed model needs, their GB, and the names
    of the models it shares the rest with."""
    used = _used(m, coming)
    here = [x for x in dict.fromkeys((*m.files, *m.instead)) if x.here()]
    mine = [x for x in here if x not in used]
    shared = dict.fromkeys(name for x in here if x in used for name in used[x])
    return mine, sum(x.size / 1e9 if isinstance(x, File) else x.gb for x in mine), list(shared)


def uninstall(m: Model, coming: Iterable[str] = ()) -> float:
    """Deletes those files for good, and gives back how many GB that made free. Only files of Xora's own list go."""
    mine, gb, _ = owned(m, coming)
    for x in mine:
        if isinstance(x, File):
            x.full.unlink(missing_ok=True)
        else:
            # The mark goes first: half a repository must never count as installed.
            x.mark.unlink(missing_ok=True)
            shutil.rmtree(x.folder, ignore_errors=True)
    return gb


def kit_for(video: str) -> str:
    """The training kit that trains for this video engine."""
    return "train-wan" if video == "wan" else "train-h3"


@cache
def _fixed(model_id: str) -> Model:
    return BY_ID[model_id]


def have(model_id: str) -> bool:
    """Is this model on the server, with everything it needs?"""
    from .settings import python

    m = _fixed(model_id)
    return m.here() and (not m.env or python(m.env).exists())


def klein() -> tuple[File, File, str]:
    """The best FLUX.2 klein this server has: model, text reader, short name."""
    if KLEIN9.here() and KLEIN9_TEXT.here():
        return KLEIN9, KLEIN9_TEXT, "klein-9b"
    return KLEIN4, KLEIN4_TEXT, "klein-4b"


COMMERCIAL = {"yes": "commercial use: yes", "limits": "commercial use: with limits", "no": "NOT FOR COMMERCIAL USE"}
