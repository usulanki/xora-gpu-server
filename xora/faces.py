"""Knows people by their face and places by their look. Runs on ONNX, beside ComfyUI.

Scores go from 0 to 1. 0.6 is where "the same person" begins, so it matches the pass mark in Xora.
"""

from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
from PIL import Image

from . import catalog as c
from .catalog import File

SMALLEST = 44  # A face narrower than this, in pixels, cannot be judged. It counts as "not checked".

# Raw likeness (cosine) at which two faces count as the same person, and at which there is no doubt left.
SAME, SURE = 0.38, 0.80
# The same for places: DINOv2 patches of one place seen again, and of the very same view.
PLACE_SAME, PLACE_SURE = 0.74, 0.93

# Where the eyes, nose and mouth corners sit in an aligned face, as parts of its size.
KNOW = np.array([[0.34191607, 0.46157411], [0.65653393, 0.45983393], [0.500225, 0.64050536],
                 [0.37097589, 0.82469196], [0.63151696, 0.82325089]], np.float32)  # fmt: skip
PUT = np.array([[0.36167656, 0.40387734], [0.63696719, 0.40235469], [0.50019687, 0.56044219],
                [0.38710391, 0.72160547], [0.61507734, 0.72034453]], np.float32)  # fmt: skip


@dataclass
class Face:
    box: np.ndarray  # x0, y0, x1, y1
    points: np.ndarray  # 5 × 2
    sure: float

    @property
    def width(self) -> float:
        return float(min(self.box[2] - self.box[0], self.box[3] - self.box[1]))


def skin_of(image: np.ndarray, face: Face) -> np.ndarray | None:
    """The colour of the skin on both cheeks, 0 to 1. Eyes, lips, beard shadow and bright spots do not count."""
    p, w = face.points, face.width
    size, tones = max(2, round(0.09 * w)), []
    for eye, mouth in ((0, 3), (1, 4)):
        x, y = p[eye] * 0.45 + p[mouth] * 0.55
        x += 0.06 * w * (-1 if eye == 0 else 1)
        spot = image[max(0, round(y) - size) : round(y) + size, max(0, round(x) - size) : round(x) + size].reshape(-1, 3)
        if len(spot) >= 12:
            tones.append(np.median(spot.astype(np.float32) / 255, axis=0))
    if not tones:
        return None
    tone = np.mean(tones, axis=0)
    # Skin is always more red than blue. Anything else is hair, a hand or coloured light.
    return tone if tone[0] > tone[2] * 1.05 and tone.max() > 0.08 else None


def unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def scale(raw: float, starts: float, full: float, mark: float) -> float:
    """Turns a raw likeness into a score where `starts` becomes the pass mark and `full` becomes 1."""
    if raw <= starts:
        return float(max(0.0, mark * raw / starts))
    return float(min(1.0, mark + (1 - mark) * (raw - starts) / (full - starts)))


def low_half(values: list[float]) -> float:
    """The weaker half decides, so something that drifts away near the end of a take is noticed."""
    return float(np.mean(sorted(values)[: max(1, (len(values) + 1) // 2)]))


def aligned(image: np.ndarray, points: np.ndarray, template: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    goal = template * size
    m, _ = cv2.estimateAffinePartial2D(np.asarray(points, np.float32), goal, method=cv2.LMEDS)
    if m is None:
        m = cv2.getAffineTransform(np.asarray(points[:3], np.float32), goal[:3])
    how = cv2.INTER_AREA if np.hypot(m[0, 0], m[1, 0]) < 1 else cv2.INTER_CUBIC
    return cv2.warpAffine(image, m, (size, size), flags=how, borderMode=cv2.BORDER_REPLICATE), m


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    both = w * h
    return float(both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both))


def array(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB"))


class Eyes:
    """Loads each model the first time it is needed. `close()` gives the memory back."""

    def __init__(self) -> None:
        self.nets: dict[str, object] = {}

    def close(self) -> None:
        self.nets.clear()

    def model(self, file: File):
        if file.name not in self.nets:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.log_severity_level = 3
            if "CUDAExecutionProvider" in ort.get_available_providers():
                # The CUDA libraries come from Python packages, so the server does not need its own.
                ort.preload_dlls(directory="")
            wanted = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
            self.nets[file.name] = ort.InferenceSession(str(file.full), options, providers=wanted)
        return self.nets[file.name]

    def ask(self, file: File, x: np.ndarray) -> list[np.ndarray]:
        net = self.model(file)
        return net.run(None, {net.get_inputs()[0].name: x.astype(np.float32)})

    # ---------- Finding ----------
    def find(self, image: np.ndarray, sure: float = 0.5) -> list[Face]:
        """Every face in an RGB picture, largest first."""
        size, h, w = 640, *image.shape[:2]
        k = min(size / w, size / h)
        small = cv2.resize(
            image, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR
        )
        board = np.zeros((size, size, 3), np.uint8)
        board[: small.shape[0], : small.shape[1]] = small
        out = self.ask(c.FACE_FIND, ((board.astype(np.float32) - 127.5) / 128).transpose(2, 0, 1)[None])
        boxes, points, scores = [], [], []
        for i, stride in enumerate((8, 16, 32)):
            s = out[i].reshape(-1)
            keep = np.where(s > sure)[0]
            if not len(keep):
                continue
            n = size // stride
            grid = np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2).repeat(2, 0)
            at = grid[keep] * stride
            d = out[i + 3].reshape(-1, 4)[keep] * stride
            q = out[i + 6].reshape(-1, 5, 2)[keep] * stride
            boxes.append(np.concatenate([at - d[:, :2], at + d[:, 2:]], 1))
            points.append(at[:, None] + q)
            scores.append(s[keep])
        if not boxes:
            return []
        b, p, s = np.concatenate(boxes) / k, np.concatenate(points) / k, np.concatenate(scores)
        faces: list[Face] = []
        for i in s.argsort()[::-1]:
            if all(overlap(b[i], f.box) < 0.4 for f in faces):
                faces.append(Face(b[i], p[i], float(s[i])))
        return sorted(faces, key=lambda f: -f.width)

    # ---------- Knowing ----------
    def _read(self, file: File, image: np.ndarray, face: Face) -> np.ndarray:
        crop, _ = aligned(image, face.points, KNOW, 112)
        x = ((crop.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
        # The mirrored face is read too, which makes light from one side matter less.
        return unit((self.ask(file, x)[0] + self.ask(file, x[..., ::-1])[0]).reshape(-1))

    def learn(self, pictures: list[np.ndarray]) -> np.ndarray:
        """What a person looks like, from their card: one line of numbers for every picture with a face."""
        known = [self._read(c.FACE_KNOW, im, f[0]) for im in pictures if (f := self.find(im, 0.45))]
        return np.stack(known) if known else np.zeros((0, 512), np.float32)

    @staticmethod
    def alike(a: np.ndarray, known: np.ndarray) -> float:
        """0 to 1. The best matching card picture counts most, so a side view is compared with side views."""
        if not len(known):
            return 0.0
        raw = np.sort(known @ a)[::-1]
        return scale(float(0.75 * raw[0] + 0.25 * raw[: min(3, len(raw))].mean()), SAME, SURE, 0.6)

    def match(self, image: np.ndarray, people: dict[str, np.ndarray]) -> dict[str, tuple[Face, float]]:
        """Who is who in this picture. Every face belongs to one person at most."""
        faces = [f for f in self.find(image) if f.width >= SMALLEST]
        lines = [self._read(c.FACE_KNOW, image, f) for f in faces]
        pairs = sorted(
            ((self.alike(v, k), p, i) for p, k in people.items() if len(k) for i, v in enumerate(lines)), reverse=True
        )
        out: dict[str, tuple[Face, float]] = {}
        taken: set[int] = set()
        for s, p, i in pairs:
            if p not in out and i not in taken:
                out[p] = (faces[i], s)
                taken.add(i)
        return out

    def score(self, frames: list[np.ndarray], people: dict[str, np.ndarray]) -> dict[str, float | None]:
        """One score for a picture or a take. Nobody seen large enough: None, which means "not checked"."""
        seen: dict[str, list[float]] = {p: [] for p in people}
        for im in frames:
            for p, (_, s) in self.match(im, people).items():
                seen[p].append(s)
        return {p: round(low_half(v), 3) if v else None for p, v in seen.items()}

    # ---------- Places ----------
    def _patches(self, image: np.ndarray) -> np.ndarray:
        """The picture as 28 × 16 small pieces, each described by numbers."""
        im = cv2.resize(image, (392, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        x = ((im - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None]
        return unit(self.ask(c.PLACE_KNOW, x)[0][0, 1:])

    def place_raw(self, image: np.ndarray, want: np.ndarray) -> float:
        best = np.sort((self._patches(image) @ want.T).max(1))[::-1]
        # The better 60 %: the rest is usually a person in front of the place.
        return float(best[: round(len(best) * 0.6)].mean())

    def place(self, frames: list[np.ndarray], view: np.ndarray) -> float:
        """How much of the approved view is still there. People in front of it do not count against it."""
        want = self._patches(view)
        return round(scale(low_half([self.place_raw(im, want) for im in frames]), PLACE_SAME, PLACE_SURE, 0.75), 3)

    # ---------- Repairing ----------
    @cached_property
    def _soft(self) -> np.ndarray:
        """A soft edge, so the new face melts into the old picture."""
        m = np.zeros((256, 256), np.float32)
        cv2.ellipse(m, (128, 134), (92, 112), 0, 0, 360, 1.0, -1)
        return cv2.GaussianBlur(m, (0, 0), 11)

    def identity(self, pictures: list[np.ndarray]) -> np.ndarray | None:
        """What the repair model needs to know, averaged over the front pictures of the card."""
        lines = [self._read(c.SWAP_KNOW, im, f[0]) for im in pictures if (f := self.find(im, 0.45))]
        return unit(np.mean(lines, 0)) if lines else None

    def mend(self, image: np.ndarray, points: np.ndarray, identity: np.ndarray) -> np.ndarray:
        """Gives one face in the picture back its owner's features. Pose, light and expression stay."""
        crop, m = aligned(image, points, PUT, 256)
        net = self.model(c.SWAP)
        x = ((crop.astype(np.float32) / 255 - 0.5) / 0.5).transpose(2, 0, 1)[None]
        who = identity.reshape(1, -1).astype(np.float32)
        out = net.run(None, {i.name: x if len(i.shape) == 4 else who for i in net.get_inputs()})
        new = (out[0][0].transpose(1, 2, 0) * 0.5 + 0.5).clip(0, 1).astype(np.float32) * 255
        mask = self._soft
        if len(out) > 1 and out[1].size == 256 * 256:
            own = cv2.GaussianBlur(out[1].reshape(256, 256).astype(np.float32).clip(0, 1), (0, 0), 3)
            mask = np.minimum(mask, own)
        # The same brightness and colour as the face it replaces.
        inner = mask > 0.5
        if inner.any():
            for ch in range(3):
                old, mine = crop[..., ch][inner].astype(np.float32), new[..., ch][inner]
                gain = float(np.clip(old.std() / (mine.std() + 1e-3), 0.8, 1.25))
                new[..., ch] = (new[..., ch] - mine.mean()) * gain + old.mean()
        h, w = image.shape[:2]
        reach = 2.4 * float(np.ptp(points, 0).max())
        x0, y0 = (max(0, int(v)) for v in np.floor(points.min(0) - reach))
        x1, y1 = int(min(w, np.ceil(points[:, 0].max() + reach))), int(min(h, np.ceil(points[:, 1].max() + reach)))
        if x1 <= x0 or y1 <= y0:
            return image
        local = m.copy()
        local[:, 2] += m[:, :2] @ np.array([x0, y0], float)
        size, back = (x1 - x0, y1 - y0), cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        face = cv2.warpAffine(new, local, size, flags=back, borderMode=cv2.BORDER_REPLICATE)
        soft = cv2.warpAffine(mask, local, size, flags=back)[..., None]
        done = image.copy()
        part = done[y0:y1, x0:x1].astype(np.float32)
        done[y0:y1, x0:x1] = (part * (1 - soft) + face * soft).clip(0, 255).astype(np.uint8)
        return done


EYES = Eyes()
