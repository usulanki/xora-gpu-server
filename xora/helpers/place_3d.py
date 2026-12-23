"""Rebuilds a place from pictures with WorldMirror 2.0. Runs in the environment `world`, inside its own folder.

    python place_3d.py <folder with pictures> <folder for the result> <longest side>

WorldMirror imports two libraries that have to be compiled on the server. One of them (flash_attn) does the same as a
function PyTorch already has, and the other (gsplat) is only needed to draw preview videos, which Xora does not use. So
both get a small stand-in here, and nothing has to be compiled.
"""

import sys
import types

import torch.nn.functional as F


def flash_attn_func(q, k, v, dropout_p=0.0, **_):
    """Its tensors are (batch, length, heads, size). PyTorch wants (batch, heads, length, size)."""
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=dropout_p)
    return out.transpose(1, 2)


def rasterization(*_, **__):
    raise RuntimeError("Xora does not draw preview videos.")


class DefaultStrategy:
    def __init__(self, *_, **__):
        pass


def stand_in(name: str, **parts) -> None:
    module = types.ModuleType(name)
    module.__dict__.update(parts)
    module.__path__ = []
    sys.modules[name] = module


stand_in("flash_attn")
stand_in("flash_attn.flash_attn_interface", flash_attn_func=flash_attn_func)
stand_in("gsplat", rasterization=rasterization)
stand_in("gsplat.rendering", rasterization=rasterization)
stand_in("gsplat.strategy", DefaultStrategy=DefaultStrategy)

if __name__ == "__main__":
    pictures, result, size = sys.argv[1:4]
    sys.path.insert(0, ".")
    from hyworld2.worldrecon.pipeline import WorldMirrorPipeline

    pipeline = WorldMirrorPipeline.from_pretrained(
        pretrained_model_name_or_path="tencent/HY-World-2.0", subfolder="HY-WorldMirror-2.0", enable_bf16=True
    )
    pipeline(
        pictures,
        strict_output_path=result,
        target_size=int(size),
        save_depth=False,
        save_normal=False,
        save_camera=False,
        save_points=False,
        sky_mask_source="model",
        compress_gs_max_points=2_000_000,
    )
