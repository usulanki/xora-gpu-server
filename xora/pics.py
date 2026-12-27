"""Small jobs on pictures, sound and video that need no AI. Files are only ever written to memory."""

import asyncio
import io
import json
import os
import re
import shutil
import struct
import subprocess
import uuid
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps, ImageStat

from .comfy import Failed
from .settings import RAM

FFMPEG = os.environ.get("XORA_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"
Image.MAX_IMAGE_PIXELS = 120_000_000
GREY = (214, 214, 212)  # The plain studio background of every card.


# ---------- Pictures ----------
def opened(data: bytes) -> Image.Image:
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception:
        raise Failed("One of the pictures cannot be read. Use JPG, PNG or WEBP.") from None
    return ImageOps.exif_transpose(im)


def rgb(data: bytes) -> Image.Image:
    im = opened(data)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (*GREY, 255)), im)
    return im.convert("RGB")


def png(im: Image.Image) -> bytes:
    out = io.BytesIO()
    im.save(out, "PNG", compress_level=1)
    return out.getvalue()


def webp(im: Image.Image, quality: int = 93) -> bytes:
    out = io.BytesIO()
    im.save(out, "WEBP", quality=quality, method=4)
    return out.getvalue()


def fit(im: Image.Image, w: int, h: int, top: bool = False) -> Image.Image:
    """Fills the frame. With `top` the cut is taken from the bottom, so heads stay in."""
    return ImageOps.fit(im, (w, h), Image.Resampling.LANCZOS, centering=(0.5, 0.0 if top else 0.5))


def inside(im: Image.Image, w: int, h: int, colour: tuple = GREY) -> Image.Image:
    """Shows the whole picture inside the frame, on a plain background."""
    small = ImageOps.contain(im, (w, h), Image.Resampling.LANCZOS)
    base = Image.new("RGB", (w, h), colour)
    base.paste(small, ((w - small.width) // 2, (h - small.height) // 2))
    return base


def head_crop(im: Image.Image, box, shape: tuple[int, int]) -> Image.Image:
    """Head and chest around a face, from above the hair down to mid-chest, in this shape. `box` is the face
    (x0, y0, x1, y1), roughly brows to chin. A photo that shows little more than that stays as it is."""
    x0, y0, x1, y1 = (float(v) for v in box)
    fh = max(1.0, y1 - y0)
    # Mid-chest, just above the nipple line, is about 1.7 face heights below the chin.
    top, bottom = y0 - 0.8 * fh, y1 + 1.7 * fh
    h = bottom - top
    w = h * shape[0] / shape[1]
    left = (x0 + x1) / 2 - w / 2
    # Inside the picture: moved in where it can be, cut where the picture ends.
    left = min(max(0.0, left), max(0.0, im.width - w))
    top = min(max(0.0, top), max(0.0, im.height - h))
    right, bottom = min(im.width, left + w), min(im.height, top + h)
    if (bottom - top) > 0.88 * im.height and (right - left) > 0.88 * im.width:
        return im
    return im.crop((round(left), round(top), round(right), round(bottom)))


def body_halves(im: Image.Image, mask: Image.Image) -> Image.Image:
    """The body in the photo, large: the upper half on the left, the lower half on the right, a little of the middle on
    both. In a photo of the whole person the hands, chest and legs are small, and picture models then make them up."""
    mask = mask.convert("L").resize(im.size, Image.Resampling.LANCZOS)
    x0, y0, x1, y1 = mask.point(lambda v: 255 if v > 40 else 0).getbbox() or (0, 0, *im.size)
    base = Image.new("RGB", im.size, GREY)
    base.paste(im, (0, 0), mask)
    pad = round(0.03 * (y1 - y0))
    x0, x1, half = max(0, x0 - pad), min(im.width, x1 + pad), max(1, round((y1 - y0) * 0.55))
    parts = [base.crop((x0, y0, x1, y0 + half)), base.crop((x0, y1 - half, x1, y1))]
    parts = [ImageOps.contain(x, (900, 1100), Image.Resampling.LANCZOS) for x in parts]
    sheet = Image.new("RGB", (sum(x.width for x in parts) + 24, max(x.height for x in parts)), GREY)
    sheet.paste(parts[0], (0, 0))
    sheet.paste(parts[1], (parts[0].width + 24, 0))
    return sheet


def body_stage(
    im: Image.Image, mask: Image.Image, w: int, h: int, head: bool | None = None
) -> tuple[Image.Image, Image.Image, int, bool] | None:
    """The user's own body photo as a card: the real pixels, cut out on the plain background, with room for a head where
    the photo has none. Gives the picture, its outline, the row where the body starts below the head, and whether there
    is a head. Nothing when the photo does not show a standing body, neck to feet."""
    mask = mask.convert("L").resize(im.size, Image.Resampling.LANCZOS)
    solid = mask.point(lambda v: 255 if v > 90 else 0)
    box = solid.getbbox()
    if not box:
        return None
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if bh < 1.7 * bw or bh < 0.35 * im.height:
        return None
    if head is None:
        # A head is much narrower than the shoulders below it. Without one, the shoulders come at once.
        rows = np.asarray(solid)[y0:y1] > 0
        wide = rows.sum(axis=1)
        head = bool(wide[round(0.05 * bh) : round(0.09 * bh) + 1].mean() < 0.68 * wide[round(0.15 * bh) : round(0.3 * bh)].max())
    top, bottom = (0.03 if head else 0.155) * h, 0.97 * h
    k = min((bottom - top) / bh, 0.94 * w / bw)
    size = (max(1, round(im.width * k)), max(1, round(im.height * k)))
    at = (round(w / 2 - (x0 + x1) / 2 * k), round(bottom - y1 * k))
    small, line = im.resize(size, Image.Resampling.LANCZOS), mask.resize(size, Image.Resampling.LANCZOS)
    stage, outline = Image.new("RGB", (w, h), GREY), Image.new("L", (w, h), 0)
    stage.paste(small, at, line)
    outline.paste(line, at)
    start = round(at[1] + (y0 + (0.16 if head else 0.02) * bh) * k)
    return stage, outline, min(max(start, 0), h - 1), head


def head_box(im: Image.Image, mask: Image.Image, face, shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Where the head is in a full-body picture, with the hair and the shoulders, in this shape. `face` is the box of
    the face, roughly brows to chin. Without one, as from behind, the top of the outline says where it is."""
    if face is not None:
        x0, y0, x1, y1 = (float(v) for v in face)
        fh = max(1.0, y1 - y0)
        top, tall, middle = y0 - 0.95 * fh, 2.9 * fh, (x0 + x1) / 2
    else:
        solid = np.asarray(mask.convert("L").resize(im.size, Image.Resampling.LANCZOS)) > 90
        rows = np.flatnonzero(solid.any(axis=1))
        if not len(rows):
            return None
        y0, body = int(rows[0]), int(rows[-1] - rows[0]) + 1
        head = solid[y0 : y0 + max(1, round(0.1 * body))]
        middle = float(np.flatnonzero(head.any(axis=0)).mean())
        top, tall = y0 - 0.03 * body, 0.24 * body
    wide = tall * shape[0] / shape[1]
    if tall < 40 or wide > im.width or tall > im.height:
        return None
    left = min(max(0.0, middle - wide / 2), im.width - wide)
    top = min(max(0.0, top), im.height - tall)
    return round(left), round(top), round(left + wide), round(top + tall)


def put_head(im: Image.Image, head: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    """The redrawn head back in its place. It fades out at the edges, and early below the neck, so the body stays."""
    w, h = box[2] - box[0], box[3] - box[1]
    x = np.minimum(np.arange(w) + 0.5, w - np.arange(w) - 0.5) / (0.1 * w)
    y = np.arange(h) + 0.5
    # At the very top of the picture there is nothing to fade into.
    up = y / (0.06 * h) if box[1] > 0 else np.ones(h)
    fade = np.clip(np.minimum(up, (0.88 * h - y) / (0.18 * h)), 0, 1)[:, None] * np.clip(x, 0, 1)[None, :]
    out = im.copy()
    small = head.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    out.paste(small, box[:2], Image.fromarray((fade * 255).astype(np.uint8)))
    return out


def same_outline(real: Image.Image, drawn: Image.Image, start: int) -> float:
    """How well two outlines lie on each other from this row down: 1 is exactly."""
    a = np.asarray(real.convert("L"))[start:] > 90
    b = np.asarray(drawn.convert("L").resize(real.size, Image.Resampling.LANCZOS))[start:] > 90
    either = int((a | b).sum())
    return float((a & b).sum()) / either if either else 0.0


def shrink(im: Image.Image, pixels: int) -> Image.Image:
    """The picture with at most this many pixels, same shape. A smaller one stays as it is."""
    if im.width * im.height <= pixels:
        return im
    k = (pixels / (im.width * im.height)) ** 0.5
    return im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.Resampling.LANCZOS)


def sheet_height(images: list[Image.Image], pixels: int, gap: int = 16) -> int:
    """The height at which a sheet of these pictures, side by side, has this many pixels. Never above the pictures."""
    k = sum(im.width / im.height for im in images)
    g = gap * (len(images) - 1)
    h = (-g + (g * g + 4 * k * pixels) ** 0.5) / (2 * k)
    return max(64, min(int(h), min(im.height for im in images)) // 32 * 32)


def side_by_side(images: list[Image.Image], height: int = 1024) -> Image.Image:
    """One sheet from several pictures: the face and body card that H3 reads as one person."""
    row = [im.resize((max(1, round(im.width * height / im.height)), height), Image.Resampling.LANCZOS) for im in images]
    sheet = Image.new("RGB", (sum(im.width for im in row) + 16 * (len(row) - 1), height), (255, 255, 255))
    x = 0
    for im in row:
        sheet.paste(im, (x, 0))
        x += im.width + 16
    return sheet


def person_sheet(images: list[Image.Image], each: int) -> Image.Image:
    """All pictures of one person on one sheet, each as large as if it went alone with `each` pixels. More than four
    go in two rows, since H3 does not know very wide pictures."""
    if len(images) == 1:
        return shrink(images[0], each)
    half = len(images) if len(images) <= 4 else (len(images) + 1) // 2
    rows = [side_by_side(r, sheet_height(r, each * len(r))) for r in (images[:half], images[half:]) if r]
    # White up to whole blocks of 32 pixels: H3 would resize any other sheet, and blur it a little.
    wide, high = max(r.width for r in rows), sum(r.height for r in rows) + 16 * (len(rows) - 1)
    sheet = Image.new("RGB", (-(-wide // 32) * 32, -(-high // 32) * 32), (255, 255, 255))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 16
    return sheet


def snap(w: float, h: float, step: int = 16, pixels: int | None = None) -> tuple[int, int]:
    """A size the models accept, close to this shape and, if given, this many pixels."""
    k = (pixels / (w * h)) ** 0.5 if pixels else 1
    return max(step, round(w * k / step) * step), max(step, round(h * k / step) * step)


def with_mask(im: Image.Image, mask: Image.Image, margin: float = 0.06) -> Image.Image:
    """The item alone, on a transparent background, cropped to itself."""
    mask = mask.convert("L").resize(im.size, Image.Resampling.LANCZOS)
    box = mask.point(lambda v: 255 if v > 24 else 0).getbbox()
    if not box:
        raise Failed("Nothing could be cut out of this picture. Use one where the item stands out.")
    cut = im.convert("RGBA")
    cut.putalpha(mask)
    cut = cut.crop(box)
    pad = round(max(cut.size) * margin)
    out = Image.new("RGBA", (cut.width + 2 * pad, cut.height + 2 * pad), (0, 0, 0, 0))
    out.paste(cut, (pad, pad))
    out.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    return out


def on_studio(im: Image.Image, mask: Image.Image, w: int, h: int, body: bool) -> Image.Image:
    """Your own photo as a card: the person untouched, on the plain background, framed like the other cards."""
    mask = mask.convert("L").resize(im.size, Image.Resampling.LANCZOS)
    x0, y0, x1, y1 = mask.point(lambda v: 255 if v > 40 else 0).getbbox() or (0, 0, *im.size)
    if body:
        # Head to feet, with a little air.
        k = min(w * 0.92 / (x1 - x0), h * 0.94 / (y1 - y0))
        left, top = (x0 + x1) / 2 - w / k / 2, (y0 + y1) / 2 - h / k / 2
    else:
        # Head and shoulders. The bottom of the photo stays the bottom of the card, so nobody floats.
        k = max(w / (x1 - x0) * 0.98, h * 0.93 / (y1 - y0))
        left, top = (x0 + x1) / 2 - w / k / 2, y0 - 0.07 * h / k
        top = min(top, im.height - h / k) if h / k <= im.height else top
    base = Image.new("RGB", im.size, GREY)
    base.paste(im, (0, 0), mask)
    room = Image.new("RGB", (max(1, round(w / k)), max(1, round(h / k))), GREY)
    room.paste(base, (round(-left), round(-top)))
    return room.resize((w, h), Image.Resampling.LANCZOS)


# ---------- Sound and video ----------
class Room:
    """A folder in memory that is gone when the work is done."""

    def __enter__(self) -> Path:
        self.path = RAM / "work" / uuid.uuid4().hex
        self.path.mkdir(parents=True)
        return self.path

    def __exit__(self, *_: object) -> None:
        shutil.rmtree(self.path, ignore_errors=True)


LONGEST_STEP = 1800  # Seconds. A step that hangs must not block every job behind it.


async def ffmpeg(*args: str, cwd: Path) -> None:
    p = await asyncio.create_subprocess_exec(
        FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", *args,
        cwd=cwd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
    )  # fmt: skip
    try:
        _, err = await asyncio.wait_for(p.communicate(), LONGEST_STEP)
    except (asyncio.CancelledError, TimeoutError) as e:
        p.kill()
        if isinstance(e, TimeoutError):
            raise Failed("A video step took far too long, so it was stopped. Try again.") from None
        raise
    if p.returncode:
        raise Failed("A video step failed: " + err.decode(errors="replace").strip()[-300:])


async def heard(name: str, look_for: str, cwd: Path) -> str:
    """Runs a sound filter that only reports something, and returns what it said."""
    p = await asyncio.create_subprocess_exec(
        FFMPEG, "-hide_banner", "-nostats", "-nostdin", "-i", name, "-af", look_for, "-f", "null", "-",
        cwd=cwd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
    )  # fmt: skip
    _, said = await p.communicate()
    return said.decode(errors="replace")


RATES = {23.98: 24000 / 1001, 29.97: 30000 / 1001, 59.94: 60000 / 1001}


async def probe(path: Path) -> dict:
    """Width, height, frames per second, seconds, and whether there is sound. FFmpeg says it when it opens a file."""
    p = await asyncio.create_subprocess_exec(
        FFMPEG, "-hide_banner", "-nostdin", "-i", str(path),
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
    )  # fmt: skip
    said = (await p.communicate())[1].decode(errors="replace")
    pictures = re.search(r"Stream #.*?Video:.*?\b(\d{2,5})x(\d{2,5})\b(.*)", said)
    sound = re.search(r"Stream #.*?Audio:", said)
    if not pictures and not sound:
        raise Failed("A sound or video file cannot be read.")
    rate = re.search(r"([\d.]+) fps", pictures[3]) if pictures else None
    long = re.search(r"Duration: (\d+):(\d+):([\d.]+)", said)
    fps = float(rate[1]) if rate else 0.0
    return {
        "w": int(pictures[1]) if pictures else 0,
        "h": int(pictures[2]) if pictures else 0,
        "fps": RATES.get(fps, fps),
        "sec": int(long[1]) * 3600 + int(long[2]) * 60 + float(long[3]) if long else 0.0,
        "sound": bool(sound),
    }


def is_video(data: bytes) -> bool:
    if data[4:8] == b"ftyp":
        return data[8:12] not in (b"avif", b"avis", b"heic", b"heix", b"mif1")
    return data[:4] == b"\x1a\x45\xdf\xa3"


SOUND = ("-c:a", "aac", "-b:a", "256k", "-ac", "2", "-ar", "48000")
FINE = (
    "-c:v", "libx264", "-preset", "slow", "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
)  # fmt: skip
PRORES = ("-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le")
QUIET = ("-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo")


async def finish(video: bytes, sec: float, sound_from: bytes | None = None, silent: bool = False) -> bytes:
    """The take as Xora wants it: H.264, 24 frames a second, exact length, always with a sound track."""
    with Room() as r:
        (r / "v").write_bytes(video)
        (r / "s").write_bytes(sound_from or video)
        sound = "2:a" if silent or not (await probe(r / "s"))["sound"] else "1:a"
        fade = max(0.0, sec - 0.12)
        await ffmpeg(
            "-i", "v", "-i", "s", *QUIET, "-filter_complex",
            f"[0:v]fps=24,tpad=stop_mode=clone:stop_duration=1,trim=duration={sec:.3f},setpts=PTS-STARTPTS[v];"
            f"[{sound}]aresample=48000,apad=whole_dur={sec:.3f},atrim=duration={sec:.3f},afade=t=out:st={fade:.3f}:d=0.12[a]",
            "-map", "[v]", "-map", "[a]", "-t", f"{sec:.3f}", *FINE, *SOUND, "out.mp4", cwd=r,
        )  # fmt: skip
        return (r / "out.mp4").read_bytes()


TAIL = 0.25  # How long the sound of a part rings on under the next one, so no word is cut off.


async def join(parts: list[bytes], fps: float = 24, sound: bool = False, keep: list[int] | None = None) -> bytes:
    """Puts passes behind each other. The first frame of a pass repeats the last one of the pass before.
    With `sound` the sound of each pass comes along, cut by the same frame. `keep`: how many frames of each pass count,
    the repeated one included. What a model made beyond them is left out, so every pass starts on its second."""
    if len(parts) == 1:
        return parts[0]
    n = len(parts)
    with Room() as r:
        names: list[str] = []
        for i, p in enumerate(parts):
            (r / f"p{i}").write_bytes(p)
            names += ["-i", f"p{i}"]
        heard = sound and all([(await probe(r / f"p{i}"))["sound"] for i in range(n)])
        upto = [f":end_frame={k}" for k in keep] if keep else [""] * n
        chain = "".join(f"[{i}:v]trim=start_frame={min(i, 1)}{upto[i]},setpts=PTS-STARTPTS[v{i}];" for i in range(n))
        if heard and keep:
            at = 0.0
            for i, k in enumerate(keep):
                long = (k - min(i, 1)) / fps
                more = TAIL if i < n - 1 else 0
                fade = f"afade=t=out:st={long:.4f}:d={TAIL}," if more else ""
                chain += (
                    f"[{i}:a]aresample=48000,atrim=start={min(i, 1) / fps:.4f}:duration={long + more:.4f},"
                    f"asetpts=PTS-STARTPTS,{fade}adelay={round(at * 1000)}:all=1[a{i}];"
                )
                at += long
            chain += "".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v];"
            chain += "".join(f"[a{i}]" for i in range(n)) + f"amix=inputs={n}:duration=longest:normalize=0[a]"
            maps = ["-map", "[v]", "-map", "[a]", "-c:a", "pcm_s16le"]
        elif heard:
            cut = 1 / fps
            chain += "".join(
                f"[{i}:a]aresample=48000,{f'atrim=start={cut:.4f},' if i else ''}asetpts=PTS-STARTPTS[a{i}];"
                for i in range(n)
            )
            chain += "".join(f"[v{i}][a{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[v][a]"
            maps = ["-map", "[v]", "-map", "[a]", "-c:a", "pcm_s16le"]
        else:
            chain += "".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]"
            maps = ["-map", "[v]"]
        await ffmpeg(*names, "-filter_complex", chain, *maps, *PRORES, "out.mov", cwd=r)
        return (r / "out.mov").read_bytes()


async def preview(video: bytes, after: bool, fps: float = 24, keep: int = 0) -> bytes:
    """A small copy of one part for watching while the rest is made: H.264, which every browser plays without help.
    A part `after` another starts with that part's last frame again, so it is left out here, as is all beyond `keep`."""
    with Room() as r:
        (r / "v").write_bytes(video)
        heard = (await probe(r / "v"))["sound"]
        skip = int(after)
        end, stop = (f":end_frame={keep}", f":end={keep / fps:.4f}") if keep else ("", "")
        cut = f"trim=start_frame={skip}{end},setpts=PTS-STARTPTS," if after or keep else ""
        more = ["-af", f"atrim=start={skip / fps:.4f}{stop},asetpts=PTS-STARTPTS"] if heard and (after or keep) else []
        await ffmpeg(
            "-i", "v", "-vf", f"{cut}format=yuv420p", *more, "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-movflags", "+faststart", *(["-c:a", "aac", "-b:a", "160k", "-ac", "2", "-ar", "48000"] if heard else ["-an"]),
            "out.mp4", cwd=r,
        )  # fmt: skip
        return (r / "out.mp4").read_bytes()


async def at_size(video: bytes, w: int, h: int, fps: float) -> bytes:
    """The same video in another size and speed, filling the frame."""
    with Room() as r:
        (r / "v").write_bytes(video)
        shape = f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}"
        await ffmpeg("-i", "v", "-an", "-vf", shape, *PRORES, "o.mov", cwd=r)
        return (r / "o.mov").read_bytes()


def drift(given: Image.Image, made: Image.Image) -> tuple[float, float, float] | None:
    """How much red, green and blue a video has to gain to look like the frame it was started from. None when they are
    alike, or when they show different things, so there is nothing to compare."""
    a, b = (im.convert("RGB").resize((64, 64), Image.Resampling.BOX) for im in (given, made))
    was, now = ImageStat.Stat(a).mean, ImageStat.Stat(b).mean
    if min(was) < 4 or min(now) < 4:
        return None  # Nearly black: a tiny difference would become a huge gain.
    gain = tuple(min(1.2, max(0.84, x / y)) for x, y in zip(was, now, strict=True))
    if max(abs(k - 1) for k in gain) < 0.008:
        return None
    apart = ImageStat.Stat(ImageChops.difference(a, tint(b, gain))).mean
    return gain if max(apart) < 20 else None


def tint(im: Image.Image, gain: tuple[float, ...]) -> Image.Image:
    return im.convert("RGB").point([min(255, round(v * k)) for k in gain for v in range(256)])


async def tint_video(video: bytes, gain: tuple[float, ...]) -> bytes:
    """The same video with this much more red, green and blue. The sound stays."""
    with Room() as r:
        (r / "v").write_bytes(video)
        look = ":".join(f"{c}='clip(val*{k:.4f},0,maxval)'" for c, k in zip("rgb", gain, strict=True))
        await ffmpeg(
            "-i", "v", "-map", "0:v", "-map", "0:a?", "-c:a", "copy", "-vf",
            f"scale=in_color_matrix=bt709:in_range=tv,format=gbrp10le,lutrgb={look},scale=out_color_matrix=bt709:out_range=tv",
            *PRORES, "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "o.mov", cwd=r,
        )  # fmt: skip
        return (r / "o.mov").read_bytes()


LIGHT = np.array([0.2126, 0.7152, 0.0722])


def skin_goal(own: np.ndarray, seen: np.ndarray, share: float, most: float) -> np.ndarray | None:
    """The tone the skin in a video should have: `share` of the way from what is seen to the person's own tone. It is
    never made darker, at most `most` times brighter, and its colour moves only a little: that part is the light of the
    scene. None when it is close enough already."""
    was, now = float(own @ LIGHT), float(seen @ LIGHT)
    lift = min(most, max(1.0, 1 + (was / now - 1) * share)) if now > 0.02 else 1.0
    tint = np.clip((own / was) / (seen / now), 0.92, 1.08) if now > 0.02 else np.ones(3)
    tint = 1 + (tint - 1) * share * 0.6
    if lift < 1.03 and np.abs(tint - 1).max() < 0.02:
        return None
    return np.clip(seen * lift * tint, 0.02, 0.95)


def around(size: tuple[int, int], box) -> np.ndarray:
    """1 on a face, 0 well outside it, soft in between. `box` is the face, brows to chin."""
    x0, y0, x1, y1 = (float(v) for v in box)
    v, h = np.mgrid[0 : size[1], 0 : size[0]].astype(np.float32)
    far = np.hypot((h - (x0 + x1) / 2) / max(1.0, (x1 - x0) * 0.62), (v - (y0 + y1) / 2) / max(1.0, (y1 - y0) * 0.66))
    return np.clip((1.35 - far) / 0.35, 0, 1)


def skin_to(im: Image.Image, where: np.ndarray, seen: np.ndarray, goal: np.ndarray) -> Image.Image:
    """Skin of the tone `seen` brought to `goal`, lighter or darker, with its own texture, light and shade. `where`, 0 to
    1 for each pixel, is how much may change. Colours unlike this skin stay: eyes, dark hair, most clothes."""
    if np.abs(goal / seen - 1).max() < 0.02:
        return im
    x = np.asarray(im.convert("RGB")).astype(np.float32) / 255
    safe = np.clip(x, 1e-3, 1)
    a = np.log(safe[..., 0] / safe[..., 1]) - np.log(seen[0] / seen[1])
    b = np.log(safe[..., 2] / safe[..., 1]) - np.log(seen[2] / seen[1])
    near = np.exp(-0.5 * ((a / 0.2) ** 2 + (b / 0.28) ** 2))
    # Much darker than the skin is hair or a pupil, and near black there is no colour to go by.
    dark = (x @ LIGHT) / max(0.02, float(seen @ LIGHT))
    near *= np.clip((dark - 0.32) / 0.18, 0, 1) * np.clip((safe.max(axis=2) - 0.05) / 0.1, 0, 1)
    # Soft, so that no single pixel stands out from the skin beside it.
    soft = Image.fromarray((near * where * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(max(im.size) / 900))
    near = np.asarray(soft).astype(np.float32) / 255
    # Bright spots move less than the skin around them, so they neither burn out nor turn grey.
    gain = np.clip(goal / seen, 0.3, 2.8) - 1
    calm = np.clip((1 - x) / np.maximum(1 - seen, 0.05), 0.1, 1)
    out = np.clip(x * (1 + near[..., None] * gain * calm), 0, 1)
    return Image.fromarray((out * 255).round().astype(np.uint8))


def skin_table(pairs: list[tuple[np.ndarray, np.ndarray]], size: int = 33) -> str:
    """A colour table that moves only skin: for each pair the seen tone goes to its goal, in light and shade alike, and
    colours that are not like it stay. One table for the whole video, so nothing flickers."""
    step = np.linspace(0, 1, size)
    b, g, r = np.meshgrid(step, step, step, indexing="ij")
    rgb = np.stack([r, g, b], -1).reshape(-1, 3)
    safe = np.clip(rgb, 1e-3, 1)
    move, total = np.zeros_like(rgb), np.zeros(len(rgb))
    for seen, goal in pairs:
        # How like this skin a colour is, whatever its brightness: by the balance of red, green and blue.
        a = np.log(safe[:, 0] / safe[:, 1]) - np.log(seen[0] / seen[1])
        c = np.log(safe[:, 2] / safe[:, 1]) - np.log(seen[2] / seen[1])
        near = np.exp(-0.5 * ((a / 0.14) ** 2 + (c / 0.2) ** 2))
        # Near black there is no colour to go by.
        near *= np.clip((safe.max(axis=1) - 0.1) / 0.2, 0, 1)
        # Above the seen tone a curve, so that bright spots stay below white. Below it a factor, so that shade stays shade.
        bend = np.clip(np.log(goal) / np.log(np.clip(seen, 0.02, 0.97)), 0.55, 1.2)
        move += near[:, None] * (np.where(safe > seen, safe**bend, safe * goal / seen) - rgb)
        total += near
    out = np.clip(rgb + move / np.maximum(1, total)[:, None], 0, 1)
    return f"LUT_3D_SIZE {size}\n" + "\n".join(f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in out) + "\n"


async def skin_video(video: bytes, table: str) -> bytes:
    """The video with its skin moved by `skin_table`. The sound stays."""
    with Room() as r:
        (r / "v").write_bytes(video)
        (r / "skin.cube").write_text(table)
        await ffmpeg(
            "-i", "v", "-map", "0:v", "-map", "0:a?", "-c:a", "copy", "-vf",
            "scale=in_color_matrix=bt709:in_range=tv,format=gbrp10le,lut3d=skin.cube:interp=tetrahedral,"
            "scale=out_color_matrix=bt709:out_range=tv",
            *PRORES, "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "o.mov", cwd=r,
        )  # fmt: skip
        return (r / "o.mov").read_bytes()


async def split(video: bytes, frames: int, overlap: int) -> list[bytes]:
    """Cuts a long video into pieces that share a few frames."""
    with Room() as r:
        (r / "v").write_bytes(video)
        info = await probe(r / "v")
        total = max(1, round(info["sec"] * info["fps"]))
        out, start = [], 0
        while True:
            cut = f"trim=start_frame={start}:end_frame={start + frames},setpts=PTS-STARTPTS"
            await ffmpeg("-i", "v", "-an", "-vf", cut, *PRORES, "p.mov", cwd=r)
            out.append((r / "p.mov").read_bytes())
            if start + frames >= total:
                return out
            start += frames - overlap


async def blend(parts: list[bytes], fps: float, overlap: int) -> bytes:
    """Puts the pieces of `split` together again, with a soft change over the shared frames."""
    if len(parts) == 1:
        return parts[0]
    with Room() as r:
        names: list[str] = []
        at, chain, last, soft = 0.0, "", "0:v", overlap / fps
        for i, p in enumerate(parts):
            (r / f"p{i}").write_bytes(p)
            names += ["-i", f"p{i}"]
        for i in range(1, len(parts)):
            # Counted in frames, so that no part drifts.
            at += round((await probe(r / f"p{i - 1}"))["sec"] * fps) / fps - soft
            chain += f"[{last}][{i}:v]xfade=transition=fade:duration={soft:.4f}:offset={at:.4f}[x{i}];"
            last = f"x{i}"
        await ffmpeg(
            *names, "-filter_complex", chain.rstrip(";"), "-map", f"[{last}]", *PRORES, "out.mov", cwd=r
        )
        return (r / "out.mov").read_bytes()


async def frames_of(video: bytes, count: int) -> list[bytes]:
    """A few frames, spread evenly over the video."""
    with Room() as r:
        (r / "v").write_bytes(video)
        sec = (await probe(r / "v"))["sec"]
        out = []
        for i in range(count):
            await ffmpeg("-ss", f"{sec * (i + 0.5) / count:.3f}", "-i", "v", "-frames:v", "1", "f.png", cwd=r)
            if (r / "f.png").exists():
                out.append((r / "f.png").read_bytes())
                (r / "f.png").unlink()
        return out


async def wav(data: bytes, rate: int = 24000, longest: float | None = None) -> bytes:
    with Room() as r:
        (r / "a").write_bytes(data)
        cut = ["-t", str(longest)] if longest else []
        await ffmpeg("-i", "a", *cut, "-vn", "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", "o.wav", cwd=r)
        return (r / "o.wav").read_bytes()


async def shorter(sound: bytes, words: str, longest: float) -> tuple[bytes, str]:
    """Voice models take short samples. A long one is cut in a pause, and its words are cut at the matching place."""
    with Room() as r:
        (r / "a").write_bytes(sound)
        sec = (await probe(r / "a"))["sec"]
        if sec <= longest:
            return sound, words
        said = await heard("a", "silencedetect=noise=-32dB:d=0.25", r)
        starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", said)]
        ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", said)]
        quiet = [(a, b) for a, b in zip(starts, [*ends, sec], strict=False) if b > a]
        inside = [(a, b) for a, b in quiet if a >= 3 and (a + b) / 2 <= longest]
        at = sum(inside[-1]) / 2 if inside else longest

        def speaking(until: float) -> float:
            return until - sum(max(0.0, min(b, until) - a) for a, b in quiet if a < until)

        share = speaking(at) / max(0.01, speaking(sec))
        return await wav(sound, 24000, at), cut_words(words, share)


def cut_words(words: str, share: float) -> str:
    """The first part of a text: at the end of a sentence or phrase when one is near, otherwise between two words."""
    near, reach = share * len(words), 0.15 * len(words)
    phrases = [m.end() for m in re.finditer(r"[.!?,;:।॥…](?=\s|$)", words)]
    spaces = [m.start() for m in re.finditer(r"\s", words)] + [len(words)]
    good = [i for i in phrases if abs(i - near) <= reach] or spaces
    return words[: min(good, key=lambda i: abs(i - near))].strip()


LEAD = 0.3  # Seconds before the first word.


async def tracks(
    lines: list[tuple[int, bytes, float | None]], sec: float, speakers: int
) -> tuple[list[bytes], bytes]:
    """One sound track per speaker, as long as the video, silent while the others speak. And all of them together.
    A line with a start second begins there, the others follow each other. A speaker of -1 is only in the mix."""
    with Room() as r:
        names: list[str] = []
        at, chain = LEAD, ""
        mine: dict[int, list[int]] = {i: [] for i in range(speakers)}
        for i, (who, data, start) in enumerate(lines):
            (r / f"l{i}").write_bytes(data)
            names += ["-i", f"l{i}"]
            if start is not None:
                at = float(start) + LEAD
            chain += (
                f"[{i}:a]aresample=48000,aformat=channel_layouts=mono,adelay={round(at * 1000)}:all=1,"
                f"asplit[a{i}][b{i}];"
            )
            if who >= 0:
                mine[who].append(i)
            else:
                chain += f"[a{i}]anullsink;"
            at += (await probe(r / f"l{i}"))["sec"]
        n, end = len(lines), f"apad=whole_dur={sec:.3f},atrim=duration={sec:.3f}"
        chain += "".join(f"[b{i}]" for i in range(n)) + f"amix=inputs={n}:normalize=0,{end}[all]"
        maps = ["-map", "[all]", "all.wav"]
        for who, own in mine.items():
            chain += ";" + "".join(f"[a{i}]" for i in own)
            chain += f"amix=inputs={len(own)}:normalize=0,{end},aresample=16000[s{who}]"
            maps += ["-map", f"[s{who}]", f"s{who}.wav"]
        await ffmpeg(*names, "-filter_complex", chain, *maps, cwd=r)
        return [(r / f"s{i}.wav").read_bytes() for i in range(speakers)], (r / "all.wav").read_bytes()


async def speak_over(video: bytes, take: bytes, voice: bytes, sec: float) -> bytes:
    """The new pictures with the spoken lines over the sound the take already had."""
    with Room() as r:
        (r / "v").write_bytes(video)
        (r / "t").write_bytes(take)
        (r / "s").write_bytes(voice)
        under = "1:a" if (await probe(r / "t"))["sound"] else "3:a"
        await ffmpeg(
            "-i", "v", "-i", "t", "-i", "s", *QUIET, "-filter_complex",
            "[2:a]aresample=48000,aformat=channel_layouts=stereo,asplit[s][k];"
            f"[{under}]aresample=48000,aformat=channel_layouts=stereo,apad=whole_dur={sec:.3f}[u];"
            "[u][k]sidechaincompress=threshold=0.03:ratio=6:attack=40:release=300[low];"
            f"[low][s]amix=inputs=2:normalize=0,atrim=duration={sec:.3f}[a];"
            f"[0:v]fps=24,tpad=stop_mode=clone:stop_duration=1,trim=duration={sec:.3f},setpts=PTS-STARTPTS[v]",
            "-map", "[v]", "-map", "[a]", "-t", f"{sec:.3f}", *FINE, *SOUND, "out.mp4", cwd=r,
        )  # fmt: skip
        return (r / "out.mp4").read_bytes()


def frames(path: Path, w: int, h: int) -> Iterator[np.ndarray]:
    """Reads a video frame by frame, as arrays."""
    p = subprocess.Popen(
        [FFMPEG, "-loglevel", "error", "-nostdin", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )
    assert p.stdout
    try:
        size = w * h * 3
        while len(raw := p.stdout.read(size)) == size:
            yield np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()
    finally:
        p.kill()
        p.wait()


def writer(path: Path, w: int, h: int, fps: float) -> subprocess.Popen:
    """Takes frames on its input and writes a video."""
    return subprocess.Popen(
        [
            FFMPEG, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
            "-r", f"{fps:.6f}", "-i", "-", *PRORES, str(path),
        ],
        stdin=subprocess.PIPE,
    )  # fmt: skip


# ---------- 3D ----------
def rig(views: list[tuple[Image.Image, Image.Image]], size: int = 1024) -> list[Image.Image]:
    """The same thing from several sides, each with its mask, as the 3D model wants them: alone on black, in the middle of a
    square, and equally tall in every picture, however far away each photo was taken."""
    cut = []
    for im, mask in views:
        mask = mask.convert("L").resize(im.size, Image.Resampling.LANCZOS)
        box = mask.point(lambda v: 255 if v > 127 else 0).getbbox()
        if not box:
            raise Failed("Nothing stands out in one of the pictures. Use one with a plain background.")
        alone = Image.new("RGB", im.size)
        alone.paste(im.convert("RGB"), (0, 0), mask)
        cut.append(alone.crop(box))
    tall = size / 1.1 / max(1.0, *(x.width / x.height for x in cut))
    out = []
    for x in cut:
        w, h = max(1, round(x.width * tall / x.height)), max(1, round(tall))
        base = Image.new("RGB", (size, size))
        base.paste(x.resize((w, h), Image.Resampling.LANCZOS), ((size - w) // 2, (size - h) // 2))
        out.append(base)
    return out


def stand(glb: bytes, cm: float) -> bytes:
    """Gives a figure its real height in metres and puts its feet on the floor, without touching the mesh."""
    if glb[:4] != b"glTF":
        raise Failed("The 3D model did not come out as a figure.")
    length = struct.unpack_from("<I", glb, 12)[0]
    j = json.loads(glb[20 : 20 + length])
    rest = glb[20 + length :]
    low, high = np.full(3, np.inf), np.full(3, -np.inf)

    def own(n: dict) -> np.ndarray:
        if "matrix" in n:
            return np.array(n["matrix"], float).reshape(4, 4).T
        x, y, z, w = n.get("rotation", [0, 0, 0, 1])
        turn = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])  # fmt: skip
        m = np.eye(4)
        m[:3, :3] = turn * np.array(n.get("scale", [1, 1, 1]), float)
        m[:3, 3] = n.get("translation", [0, 0, 0])
        return m

    def walk(i: int, above: np.ndarray) -> None:
        n = j["nodes"][i]
        here = above @ own(n)
        for prim in j["meshes"][n["mesh"]]["primitives"] if "mesh" in n else []:
            a = j["accessors"][prim["attributes"]["POSITION"]]
            for corner in range(8):
                p = [a["max" if corner >> k & 1 else "min"][k] for k in range(3)]
                q = (here @ np.array([*p, 1.0]))[:3]
                low[:], high[:] = np.minimum(low, q), np.maximum(high, q)
        for child in n.get("children", []):
            walk(child, here)

    scene = j["scenes"][j.get("scene", 0)]
    for i in scene["nodes"]:
        walk(i, np.eye(4))
    tall = float(high[1] - low[1])
    if not np.isfinite(tall) or tall <= 0:
        raise Failed("The 3D model came out empty.")
    k = cm / 100 / tall
    where = [-k * (low[0] + high[0]) / 2, -k * low[1], -k * (low[2] + high[2]) / 2]
    j["nodes"].append(
        {"name": "figure", "children": scene["nodes"], "scale": [k] * 3, "translation": [float(x) for x in where]}
    )
    scene["nodes"] = [len(j["nodes"]) - 1]
    text = json.dumps(j, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<I4s", len(text), b"JSON") + text + rest
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


# ---------- Extending a picture beyond its edges ----------
def padded(src: Image.Image, w: int, h: int, box: tuple[int, int, int, int]) -> Image.Image:
    """The picture in `box` (x, y, width, height) of a w×h canvas, on a blurred stretch of itself, so the model sees
    the colours that belong around it."""
    from PIL import ImageFilter

    src = src.convert("RGB")
    x, y, bw, bh = box
    canvas = src.resize((w, h), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(max(w, h) / 28))
    canvas.paste(src.resize((bw, bh), Image.Resampling.LANCZOS), (x, y))
    return canvas


def growth(sw: int, sh: int, w: int, h: int, grow: float, toward: str) -> tuple[float, float, float, float]:
    """Where the picture ends up in the final w×h frame, and how much the scene grows across and down.
    `toward` "all" grows every side, "wide" only left and right, "tall" only up and down, as far as the frame's
    shape allows: a frame of another shape grows the other way too, so it is filled. Returns width, height, gx, gy."""
    a = sw / sh
    room_w = w / grow if toward != "tall" else w
    room_h = h / grow if toward != "wide" else h
    bw = min(room_w, room_h * a)
    bh = bw / a
    return bw, bh, w / bw, h / bh


def steps_of(gx: float, gy: float) -> int:
    """Steps of at most 2x, so far-out views stay sharp: each step keeps the last one in its middle."""
    import math

    return max(1, math.ceil(math.log(max(gx, gy), 2) - 1e-9))


def window(bw: float, bh: float, gx: float, gy: float, k: int, steps: int) -> tuple[float, float]:
    """The part of the final frame that step k shows, growing from the picture to the whole frame."""
    return bw * gx ** (k / steps), bh * gy ** (k / steps)


def keep_middle(made: Image.Image, src: Image.Image, box: tuple[int, int, int, int]) -> tuple[Image.Image, float]:
    """Puts the original pixels back in the middle, with a soft edge, so the main frame stays exactly as it was.
    Only when the model kept the picture where it was: otherwise a seam would show, and its own picture is kept.
    Returns the picture and how alike the middle was, from -1 to 1."""
    x, y, w, h = box
    made = made.convert("RGB")
    if x + w > made.width or y + h > made.height:
        return made, 0.0
    orig = src.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)

    def small(im: Image.Image) -> np.ndarray:
        a = np.asarray(im.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
        return a - a.mean()

    a, b = small(made.crop((x, y, x + w, y + h))), small(orig)
    alike = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
    if alike < 0.8:
        return made, alike
    edge = max(6, round(min(w, h) * 0.05))
    ramp = lambda n: np.clip(np.minimum(np.arange(n) + 1, n - np.arange(n)) / edge, 0, 1)
    mask = np.outer(ramp(h), ramp(w))[..., None]
    out = np.asarray(made, dtype=np.float32).copy()
    part = out[y : y + h, x : x + w]
    out[y : y + h, x : x + w] = part * (1 - mask) + np.asarray(orig, dtype=np.float32) * mask
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), alike
