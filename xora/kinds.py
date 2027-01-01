"""What the server does for each kind of job. The names of files and results are fixed in Xora's protocol."""

import asyncio
import contextlib
import json
import math
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import catalog as c
from . import community, flows, helpers, pics, train, words
from .comfy import Comfy, Failed, Flow, put
from .faces import EYES, SAME, array, skin_of
from .settings import BEST, H3_REALISM, QWEN21, SKIN, small

# People are drawn in whole blocks of 32 pixels, the way H3 reads them, so H3 never has to resize them.
FACE_SIZE, BODY_SIZE, PORTRAIT_SIZE, VIEW_SIZE = (960, 1152), (800, 1536), (928, 1152), (1664, 928)
# The size a view of a place is kept at: it fills the screen.
BIG_VIEW = (1920, 1080)
# Shop items are only ever reference pictures for Qwen, which brings every reference to 1 megapixel. They are drawn at
# that size, and the cut-out is never larger, so no detail is made that Qwen throws away.
ITEM_SIZE, REF_PIXELS = (912, 1136), 1024 * 1024
FACE_MARK = 0.6


@dataclass
class Work:
    """One job while it runs: its files, its results, and the way to the models."""

    kind: str
    model: str
    params: dict
    files: dict[str, bytes]
    comfy: Comfy
    vram: int
    say: Callable[[int, str], None]
    out: dict[str, bytes] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    marks: set[str] = field(default_factory=set)  # Non-commercial models that took part.
    unmarked: set[str] = field(default_factory=set)  # Results they had nothing to do with.
    step: str = "Starting"
    low: float = 0
    high: float = 100
    laid: int = 0
    picked: tuple[list[tuple[str, float]], str] | None = None  # The community LoRAs asked for, and their words.
    ram: float = 0  # GB of memory on this machine; 0 when unknown.
    loaded: dict[str, dict] = field(default_factory=dict)  # What loads the picture model of this job.
    brisk: bool = False  # A card on a server set to "fast": fewer steps and tries a picture.
    # Hands over a finished part of a long video while the rest is made, so Xora can show it at once.
    offer: Callable[[bytes], None] = lambda _: None

    # ---------- Files ----------
    def pic(self, role: str) -> Image.Image:
        if role not in self.files:
            raise Failed(f"The picture {role} did not arrive.")
        return pics.rgb(self.files[role])

    def many(self, start: str) -> list[str]:
        """Roles like photo-0, photo-1 … in the right order."""
        found = [r for r in self.files if re.fullmatch(re.escape(start) + r"\d+", r)]
        return sorted(found, key=lambda r: int(r[len(start) :]))

    def lay(self, im: Image.Image | bytes, end: str = "png") -> str:
        self.laid += 1
        return put(f"i{self.laid}.{end}", im if isinstance(im, bytes) else pics.png(im))

    def give(self, name: str, im: Image.Image) -> None:
        self.out[f"{name}.webp"] = pics.webp(im)

    # ---------- Progress ----------
    def part(self, low: float, high: float, step: str) -> None:
        """The next steps move the bar from `low` to `high` percent."""
        self.low, self.high, self.step = low, high, step
        self.tell(0)

    def tell(self, done: float) -> None:
        self.say(round(self.low + (self.high - self.low) * min(1.0, max(0.0, done))), self.step)

    # ---------- Models ----------
    async def run(self, flow: Flow) -> dict[str, list[bytes]]:
        if any(c.KLEIN9.name in n["inputs"].values() for n in flow.nodes.values()):
            self.marks.add(c.BY_ID["flux"].name)
        loads = flow.loads()
        if any(n["class_type"] == "UNETLoader" for n in loads.values()):
            self.loaded = loads
        return await self.comfy.run(flow, self.tell)

    async def draw(self, flow: Flow) -> Image.Image:
        return pics.rgb((await self.run(flow))["out"][0])

    async def qwen(self, prompt: str, refs: list[Image.Image], size: tuple[int, int], seed: int, **more) -> Image.Image:
        """Every Qwen picture of a job takes the community LoRAs it asked for, and their trigger words in front."""
        if self.picked is None:
            try:
                self.picked = community.chosen(self.params.get("community") or [], self.files, put)
            except community.Refused as e:
                raise Failed(str(e)) from None
        loras, words = self.picked
        if words:
            prompt = f"{words}. {prompt}"
        # Where the picture must keep a real body line for line, the model with all the steps draws, also on a Turbo server.
        strict, first = more.pop("strict", False) and c.have("qwen"), more.pop("first", False)
        if self.brisk:
            # Only the bodies, and the first face that all others are drawn from, still take the slow way: in 8 steps a
            # body loses its build. A head put back on a body, a dressed face and the cover do not change it.
            if size == BODY_SIZE or first:
                more["steps"] = min(25, more.get("steps", 40))
            else:
                more["full"] = False
        if turbo(loras, more) and not strict:
            return await self.qwen21(prompt, refs, size, seed)
        return await self.draw(flows.qwen(prompt, [self.lay(r) for r in refs], *size, seed, loras=loras, **more))

    async def qwen21(self, prompt: str, refs: list[Image.Image], size: tuple[int, int], seed: int) -> Image.Image:
        """Qwen-Image-2.1 Turbo draws at a size of whole blocks of 32 pixels, so the picture is brought to the size asked."""
        self.marks.add(c.BY_ID["qwen21"].name)
        w, h = (max(256, round(x / 32) * 32) for x in size)
        im = await self.draw(flows.qwen21(as_21(prompt), [self.lay(r) for r in refs], w, h, seed))
        return im if im.size == size else pics.fit(im, *size)

    def tries(self, most: int) -> int:
        """How often a picture that is not good enough is drawn, at most."""
        return min(2, most) if self.brisk else most

    async def cut(self, im: Image.Image) -> Image.Image:
        flow = flows.cutout(self.lay(im))
        flow.keep(self.loaded)
        return pics.opened((await self.run(flow))["out"][0]).convert("L")


def turbo(loras: list, more: dict) -> bool:
    """Qwen-Image-2.1 Turbo draws, when the server is set to it and has it. The angle add-on and community LoRAs
    were made for Qwen-Image-Edit-2511, so those pictures stay on it."""
    return QWEN21 and not loras and not more.get("angle") and c.have("qwen21")


def as_21(prompt: str) -> str:
    """Qwen-Image-2.1 knows its pictures as <image1>, <image2> …, where 2511 reads "image 1", "image 2"."""
    return re.sub(r"\b[Ii]mage (\d{1,2})\b", r"<image\1>", prompt)


def seed_of(w: Work) -> int:
    given = w.params.get("seed")
    return int(given) if given else int.from_bytes(np.random.bytes(5))


async def think(work: Callable, *args):
    """Runs heavy Python beside the server, so that it keeps answering."""
    return await asyncio.to_thread(work, *args)


# ---------- People ----------
def sizes(key: str) -> tuple[int, int]:
    return BODY_SIZE if key[0] == "b" else (1024, 1024) if key[0] == "d" else FACE_SIZE


async def true_face(w: Work, im: Image.Image, known: np.ndarray, identity) -> tuple[Image.Image, float]:
    """Repairs the largest face when that brings it closer to the person. Returns the better picture and its score."""

    if not len(known):
        return im, 0.0

    def look() -> tuple[Image.Image, float]:
        image = array(im)
        found = EYES.match(image, {"p": known}).get("p")
        if not found:
            return im, 0.0
        face, before = found
        if identity is None or before > 0.85:
            return im, before
        mended = EYES.mend(image, face.points, identity)
        after = EYES.match(mended, {"p": known}).get("p", (None, 0.0))[1]
        if after <= before + 0.03:
            return im, before
        w.marks.add(c.BY_ID["swap"].name)
        return Image.fromarray(mended), after

    return await think(look)


async def draw_person(
    w: Work, key: str, prompt: str, refs: list[Image.Image], known: np.ndarray, identity, seed: int, full: bool = False,
    steps: int = 40, strict: bool = False,
) -> tuple[Image.Image, float]:
    """Draws one card picture. A face that does not look like the person is drawn again, up to three times."""
    best: tuple[Image.Image, float] | None = None
    checked = len(known) and (key in words.FACES or key in words.SIDES)
    # An expression changes the face, so it passes at the plain mark: higher, the flattest of the tries won.
    goal = (FACE_MARK if key in words.MOODS else FACE_MARK + 0.08) if key in words.FACES else 0.45
    for n in range(w.tries(3) if checked else 1):
        im = await w.qwen(prompt, refs, sizes(key), seed + n * 977, full=full, steps=steps, strict=strict)
        if not checked:
            return im, 1.0
        im, score = await true_face(w, im, known, identity if key in words.FACES else None)
        if not best or score > best[1]:
            best = im, score
        if best[1] >= goal:
            break
    assert best
    return best


async def true_head(
    w: Work, key: str, im: Image.Image, faces: dict[str, Image.Image], known: np.ndarray, identity, seed: int, tail: str,
    own_hair: bool = True,
) -> Image.Image:
    """Gives a full-body picture the face of the person: the head is drawn again, large, from the face picture of the
    same side, and put back. `own_hair`: off when a look has its own hair style, which then stays."""
    side = faces.get(words.BODY_HEAD[key])
    if side is None and "f1" not in faces:
        return im
    back = key == "b4"
    if back and side is None:
        return im
    if back and not own_hair:
        return im
    found = await think(EYES.find, array(im)) if c.have("aura") and not back else []
    box = await think(pics.head_box, im, await w.cut(im), found[0].box if found else None, FACE_SIZE)
    if not box:
        return im
    crop = im.crop(box).resize(FACE_SIZE, Image.Resampling.LANCZOS)
    refs = [crop] + ([side] if side is not None else []) + ([faces["f1"]] if key != "b1" and not back and "f1" in faces else [])
    if back:
        shows, what = "Image 2 shows this person's head from behind.", ", with the same hair: its colour, length and cut"
    else:
        shows = "Image 2 shows this person's real face" + (" from the same side, and image 3 from the front." if len(refs) > 2 else ".")
        what = ": the same face shape, forehead, eyes, eyebrows, nose, lips, jaw, ears, age and skin tone"
        what += ", and the same hair" if own_hair else ", while the hair stays as in image 1"
    said = f"{words.HEAD_AGAIN.format(shows=shows, what=what)} {tail}"
    best, score = None, -1.0
    # Only where the face can be compared is a second try worth it.
    look = bool(len(known)) and key in ("b1", "b2")
    for n in range(w.tries(3) if look else 1):
        head = await w.qwen(said, refs, FACE_SIZE, seed + n * 977, full=True, strict=True)
        now = 0.0
        if look:
            head, now = await true_face(w, head, known, identity)
        if now > score:
            best, score = head, now
        if score >= FACE_MARK + 0.08:
            break
    assert best
    return await think(pics.put_head, im, best, box)


def with_swap(style: str) -> bool:
    return BEST and style in words.REAL and c.have("swap")


async def read_body(w: Work, photos: list[Image.Image]) -> tuple[str, bool]:
    """What the body in the photos is like, part by part, and whether the first photo shows it standing, with the feet.
    Nothing when it cannot be read: the photos still lead."""
    if not photos or not c.have("writer"):
        return "", True
    try:
        got = await ask(w, words.READ_BODY, photos[:5], 800)
    except Failed:
        return "", True
    no = isinstance(got, dict) and any(str(got.get(k, "")).strip().lower().startswith("no") for k in ("stands", "both feet seen"))
    return words.body_read(got), not no


async def on_outline(w: Work, outline: Image.Image, start: int, draw: Callable, tries: int, goal: float) -> Image.Image:
    """Draws on a real body and measures how well the outline stayed. Below the goal it is drawn again, and the drawing
    that lies closest on the real body is kept. `draw` takes what to add to the seed."""
    best, score = None, -1.0
    for n in range(w.tries(tries)):
        im = await draw(n * 977)
        now = await think(pics.same_outline, outline, await w.cut(im), start)
        if now > score:
            best, score = im, now
        if score >= goal:
            break
    assert best
    return best


async def true_body(w: Work, real: Image.Image, draw: Callable, tries: int) -> Image.Image:
    """Draws a front body and compares it with the real one, part by part. Where a part is wrong, it is drawn again with
    that said, and the closest drawing is kept. `draw` takes the words to add and what to add to the seed."""
    best, wrong, fix = None, 99, ""
    for n in range(w.tries(tries) if c.have("writer") else 1):
        im = await draw(fix, n * 977)
        if not c.have("writer"):
            return im
        try:
            off = words.body_off(await ask(w, words.check_body(w.params.get("note") or ""), [real, im], 400))
        except Failed:
            return best or im
        if len(off) < wrong:
            best, wrong = im, len(off)
        if not off:
            break
        fix = words.body_fix(off)
    assert best
    return best


async def give_bare(w: Work, bodies: dict[str, Image.Image], front: Image.Image) -> None:
    """For a character whose body is kept apart from the face: every body picture again, cut under the chin, as n1…n5.
    Shots use these; the whole ones stay for the stage. `front` is the front body, whose chin line serves where no face is
    seen, as from behind: all sides are framed alike."""
    if not w.params.get("apart") or not bodies:
        return

    async def chin(im: Image.Image, mask: Image.Image) -> int | None:
        return neck_line(im, mask, await think(EYES.find, array(im)) if c.have("aura") else [])

    line = None
    for key, im in bodies.items():
        mask = await w.cut(im)
        if key == "b4":
            if line is None:
                line = await chin(front, await w.cut(front))
            neck = line
        else:
            neck = await chin(im, mask)
            if key == "b1":
                line = neck
        if neck is None or not 0 < neck < im.height * 0.4:
            neck = round(im.height * 0.16)
        w.give(f"n{key[1]}", headless(im, mask, neck))


async def card_set(
    w: Work, source: dict[str, Image.Image], own: set[str], change: str, kept: dict[str, Image.Image] | None = None
) -> None:
    """The whole card: 8 faces, 5 bodies, 4 expressions, 4 close-ups and a portrait.

    `source` holds pictures of the person by card key, `own` the keys that are real photos of the user.
    `kept`: the face pictures of the card there is. They stay as they are, and only the body and the cover are drawn.
    """
    kept = kept or {}
    # A card is some thirty pictures, so on a server set to "fast" the bodies take 25 steps, not 40,
    # the rest 8, and each gets two tries at most.
    w.brisk = not BEST
    p, seed = w.params, seed_of(w)
    style, about = p["style"], words.person(p)
    # No jewellery or accessories from the photos. Only accessories chosen from the shop are worn, put on later.
    chosen = bool([x for x in p.get("items") or [] if x["layer"] == "Accessories"]) and not change
    look = f"{words.style(style)} {words.ONLY_CHOSEN if chosen else words.BARE} {words.CARD}"
    done: dict[str, Image.Image] = dict(kept)
    # The real front face photo is the best start there is. It only gets the plain background, so the face is exactly
    # the person's. Every other picture is drawn new from it: the other photos are references, never the card itself.
    untouched = style in words.REAL and not p["note"].strip() and not change and "f1" in own
    w.part(0, 14, "Preparing your photos")
    real = None
    if untouched:
        real = await think(pics.on_studio, source["f1"], await w.cut(source["f1"]), *FACE_SIZE, False)
        # The photo itself is kept, without its jewellery: one edit takes it off. The face is checked below.
        done["f1"] = await w.qwen(f"{words.TAKE_OFF} {words.VIEWS['f1']}. {look}", [real], FACE_SIZE, seed + 3, full=True, first=True)
    if change:
        first = f"Change only this about the person in image 1: {change} Everything else stays exactly as it is: "
        first += "the same person, age, pose, framing, light and background. "
    else:
        first = "Make a character reference picture of the person in image 1. Keep the same face, age, skin and hair. "
    # The user's body photos are read part by part, and every body picture is told what they show.
    real_body = source["b1"] if "b1" in own and not change else None
    build, halves, stage, sides = "", None, None, {}
    if real_body is not None:
        w.part(14, 16, "Reading the body photos")
        halves = await think(pics.body_halves, real_body, await w.cut(real_body))
        build, stands = await read_body(w, [real_body, halves, *(source[k] for k in sorted(own) if k[0] == "b" and k != "b1")])
        # The real body photo is the picture that is worked on. A photo of somebody who sits, or without the feet, cannot
        # be: from that one a standing body is drawn, as close as it goes.
        if stands:
            stage = await think(pics.body_stage, real_body, await w.cut(real_body), *BODY_SIZE)
        for k in sorted(own):
            if stage and k[0] == "b" and k != "b1":
                side = await think(pics.body_stage, source[k], await w.cut(source[k]), *BODY_SIZE, stage[3])
                if side:
                    sides[k] = side
    shape = " ".join(x for x in (words.SHAPE, build, words.SAME_SKIN if real_body is not None else "") if x)
    w.part(16, 24, "Building the front face and body")
    for key in ("f1", "b1"):
        if key not in done:
            refs = [source[key]] + ([done["f1"]] if key == "b1" else [])
            same = "The face is the one in image 2. " if len(refs) > 1 else ""
            ask = f"{first}{same}"
            if key == "b1" and key in own and not change:
                ask = words.BODY_ONLY
                refs.append(halves)
            said = f"{ask}{words.VIEWS[key]}.{f' {shape}' if key == 'b1' else ''}"

            async def first_draw(fix: str, more: int, said=said, refs=refs, key=key) -> Image.Image:
                return await w.qwen(f"{said}{fix} {about} {look}", refs, sizes(key), seed + more, full=True, strict=key == "b1")

            if key == "b1" and stage:
                photo, outline, start, head = stage
                said = f"{words.HEAD_ON.format(what='replace it with' if head else 'add')} {build} {about} {look}"

                async def head_on(more: int, said=said, photo=photo) -> Image.Image:
                    return await w.qwen(said, [photo, done["f1"]], BODY_SIZE, seed + more, full=True, strict=True)

                done[key] = await on_outline(w, outline, start, head_on, 3, 0.95)
            elif key == "b1" and real_body is not None:
                done[key] = await true_body(w, real_body, first_draw, 3)
            else:
                done[key] = await first_draw("", 0)
    # What the person looks like from now on. After a change it is the new face, not the old one.
    # The user's own face photos show the real person from more sides, so new views are checked against all of them.
    faces = [real or done["f1"]] + ([source[k] for k in sorted(own) if k[0] == "f" and k != "f1"] if untouched else [])
    known = await think(EYES.learn, [array(im) for im in faces]) if c.have("aura") else np.zeros((0, 512))
    identity = await think(EYES.identity, [array(real or done["f1"])]) if with_swap(style) else None
    if real is not None:
        done["f1"], _ = await true_face(w, done["f1"], known, identity)
    # The card wears only what was chosen in the shop. The first step takes off every piece of the photos' clothes,
    # so none of it stays. Where no chosen piece covers the upper or lower body, the person wears a plain white T-shirt
    # or black denim shorts instead: with nothing chosen, that is the whole outfit. Shop pieces go on two at a time.
    wear = sorted(p.get("items") or [], key=lambda i: words.WEAR.get(i["layer"], (5, ""))[0])
    dressed = not change
    fill = words.plain_fill({x["layer"] for x in wear}) if dressed else []
    layers = {x["layer"] for x in wear}

    def worn_as(layer: str) -> str:
        # Inner wear with nothing chosen over it is what shows on the upper body.
        if layer == "Inner" and not layers & {"One-piece", "Top", "Outer"}:
            return "as the only piece on the upper body, with nothing over it"
        return words.WEAR.get(layer, (5, "as usual"))[1]

    if dressed:
        groups = [wear[i : i + 2] for i in range(0, len(wear), 2)] or [[]]
        for g, group in enumerate(groups):
            w.part(24 + 6 * g / len(groups), 24 + 6 * (g + 1) / len(groups), "Dressing the front body")
            pieces = " ".join(
                f"Put on the {x['name']} from image {n + 2}, worn {worn_as(x['layer'])}." for n, x in enumerate(group)
            )
            if g == 0:
                plain = (
                    f" They wear {' and '.join(fill)}{' where no other piece is named' if group else ''}." if fill else ""
                )
                ask = (
                    "Dress the person in image 1 in a new outfit. Take off every piece of clothing they wear now: nothing "
                    f"of their old clothes stays.{plain} {pieces} Their shoes stay unless new ones are named."
                )
            else:
                ask = f"Dress the person in image 1. {pieces}"
            said = (
                f"{ask} Copy the cut, colour, pattern and fabric of each piece exactly, with natural folds and a good fit. "
                "The person keeps the same face, hair, body shape, pose and framing"
                f"{', and everything else they wear' if g else ''}. "
                + (f"{words.ON_BODY} {build}" if stage else f"{shape} {words.VIEWS['b1']}.")
            )
            refs = [done["b1"], *(w.pic(x["role"]) for x in group)]

            async def dress(fix: str, more: int, said=said, refs=refs, g=g) -> Image.Image:
                return await w.qwen(f"{said}{fix} {about} {look}", refs, sizes("b1"), seed + 5 + g + more, full=True, strict=True)

            if stage:
                # Measured against the photo itself, not against the drawing before, so small changes do not add up.
                # A loose piece from the shop has an outline of its own, so less is asked there.
                tries, goal = (2, 0.85) if group else (3, 0.92)
                done["b1"] = await on_outline(w, stage[1], stage[2], lambda n, dress=dress: dress("", n), tries, goal)
                continue
            # New clothes often come with a slimmer body, so the dressed body is compared with the one before it.
            done["b1"] = await true_body(w, done["b1"], dress, 2) if real_body is not None else await dress("", 0)
    done["b1"] = await true_head(w, "b1", done["b1"], {"f1": done["f1"]}, known, identity, seed + 40, f"{about} {look}")
    # Head-and-chest pictures show the outermost piece on the upper body. They get its own shop picture, not only the
    # dressed body, where it is small: from the body alone, the face pictures kept the top of the photos. Without a
    # chosen piece there, it is the plain white T-shirt, under an open jacket too.
    upper = [x for x in wear if x["layer"] in ("Inner", "One-piece", "Top", "Outer")] if dressed else []
    top = max(upper, key=lambda x: words.WEAR[x["layer"]][0]) if upper else None
    top_pic = w.pic(top["role"]) if top else None
    under = words.PLAIN_TOP if words.PLAIN_TOP in fill else ""
    wears = (f"the {top['name']} of image 2" + (f" over {under}" if under else "")) if top else under
    keep = (
        "Only what is worn changes: the face, expression, hair, skin, pose, framing, light and background stay exactly "
        f"as in image 1. {words.VIEWS['f1']}. {about} {look}"
    )
    if dressed and not kept:
        w.part(30, 32, "Dressing the front face")
        refs = [done["f1"], top_pic, done["b1"]] if top_pic else [done["f1"], done["b1"]]
        shows = (f"Image 2 is a {top['name']}. Image 3" if top else "Image 2") + " shows the same person as image 1 in "
        done["f1"], _ = await draw_person(
            w, "f1",
            f"{shows}their new outfit. Take off everything the person in image 1 wears on the upper body, and dress them "
            f"exactly as in image {len(refs)}, in {wears}: the same cut, neckline, collar, colour, pattern and fabric. "
            f"Nothing of the old clothes stays. {keep}",
            refs, known, identity, seed + 6, full=True,
        )  # fmt: skip
    # Jewellery and accessories go onto the front face from their own shop pictures, two at a time: on the full body
    # they are too small to carry over. Every other face picture copies them from the front face.
    accs = [x for x in wear if x["layer"] == "Accessories"] if dressed and not kept else []
    pairs = [accs[i : i + 2] for i in range(0, len(accs), 2)]
    for g, pair in enumerate(pairs):
        w.part(32 + 2 * g / len(pairs), 32 + 2 * (g + 1) / len(pairs), "Adding the accessories")
        pieces = " ".join(f"Put on the {x['name']} from image {n + 2}." for n, x in enumerate(pair))
        done["f1"], _ = await draw_person(
            w, "f1",
            f"Add accessories to the person in image 1. {pieces} Each one is worn in its usual place, such as earrings "
            "on the ears and a necklace or neck piece around the neck, and copies the shape, metal, stones and colour of "
            f"its picture exactly. The clothes stay as they are. {keep}",
            [done["f1"], *(w.pic(x["role"]) for x in pair)], known, identity, seed + 7 + g, full=True,
        )  # fmt: skip
    clothes = (
        f" Wearing exactly the clothes{', jewellery and accessories' if chosen else ''} of image 2, not the clothes of "
        "image 1."
        if dressed
        else ""
    )
    scores: list[float] = []
    todo = [k for k in words.VIEWS if k not in done and (not kept or k[0] == "b")]
    if w.brisk:
        # Shots show a person by the cover, the faces and the bodies. Expressions and close-ups are never sent to a video,
        # so a fast server draws them only for a card that has them already.
        todo = [k for k in todo if k[0] not in "xd" or k in source]
    # The heads are put back after all the bodies: going from one way of drawing to the other each time costs a while.
    heads: list[tuple[str, int]] = []
    for i, key in enumerate(todo):
        name = {"f": "face views", "b": "body views", "x": "expressions", "d": "close-ups"}[key[0]]
        low = 34 if dressed else 24
        step = (84 - low) / len(todo)
        w.part(low + step * i, low + step * (i + 1), f"Building {name}, {i + 1} of {len(todo)}")
        lead = done["b1"] if key[0] == "b" else done["f1"]
        refs = [lead, done["f1"]] if key[0] == "b" else [lead]
        ask = (
            "Show the person in image 1 again: the same face, hair, skin, build"
            f"{', clothes, jewellery and accessories' if chosen else ' and clothes'}. "
            f"{words.VIEWS[key]}."
        )
        if key in words.MOODS:
            # An expression is an edit of the front face: everything stays but the face's expression, which is said
            # first and plainly, so it is not lost behind "the same face".
            kept = ", clothes, jewellery and accessories" if chosen else " and clothes"
            ask = (
                f"Change only the facial expression of the person in image 1 to {words.MOODS[key]}. It is the same "
                f"person: the same identity, face shape, hair, skin{kept}, framing, light and background as in image 1. "
                f"{words.FACE}, facing the camera."
            )
        elif dressed and key[0] in "fd" and key in source:
            # A photo or an old card picture of this side still wears the old clothes. The dressed front face is the
            # picture that is drawn on; the other one only shows how the head looks from this side.
            refs = [lead, source[key]]
            ask = (
                "Image 1 shows the person and the clothes they wear now. Image 2 shows the same person from another "
                "side: take from it only how the face, head and hair look from that side, never its clothes, jewellery "
                f"or background. Show the person of image 1 from that side, wearing exactly the clothes of image 1. "
                f"{words.VIEWS[key]}."
            )
        elif key in source and key not in own:
            # A picture of this side exists already. It keeps details that the front does not show.
            refs = [source[key], *refs][:3]
            ask = (
                "Image 1 shows this side of a person. Image 2 shows how the person looks now. Redraw image 1 so that it "
                f"is exactly the person in image 2.{clothes} {words.VIEWS[key]}."
            )
        elif key in own and key[0] == "b":
            refs = [source[key], *refs][:3]
            worn = "clothes, shoes, jewellery and accessories" if chosen else "clothes and shoes"
            ask = f"{words.BODY_DRESSED.format(worn=worn) if dressed else words.BODY_SIDE} {words.VIEWS[key]}."
        elif key in own:
            refs = [source[key], *refs][:3]
            ask = (
                "Image 1 and image 2 show the same person. Redraw image 1 in the look of image 2."
                f"{clothes} {words.VIEWS[key]}."
            )
        if top_pic and key[0] in "fx" and len(refs) < 3:
            refs = [*refs, top_pic]
            ask += (
                f" The person wears the {top['name']} of image {len(refs)}"
                f"{f' over {under}' if under else ''}, exactly: the same cut, neckline, collar, colour, pattern and "
                "fabric, not the top of any other image."
            )  # fmt: skip
        elif under and key[0] in "fx":
            ask += f" The person wears {under}, not the top of any other image."
        # The sides of the body get all the steps too: in the quick mode they lost the build of the front.
        body = key[0] == "b"
        if key in sides and dressed:
            photo, outline, start, head = sides[key]
            worn = "clothes, jewellery and accessories" if chosen else "clothes"
            said = words.SIDE_ON.format(worn=worn, what="replace it with" if head else "add")
            refs = [photo, done["b1"], done["f1"]]

            async def side_on(more: int, said=said, refs=refs, at=seed + i + 1) -> Image.Image:
                return await w.qwen(f"{said} {build} {about} {look}", refs, BODY_SIZE, at + more, full=True, strict=True)

            done[key] = await on_outline(w, outline, start, side_on, 2, 0.92)
            heads.append((key, seed + 41 + i))
            continue
        im, score = await draw_person(
            w, key, f"{ask}{f' {shape}' if body else ''} {about} {look}", refs, known, identity, seed + i + 1, full=body,
            strict=body,
        )  # fmt: skip
        if body:
            heads.append((key, seed + 41 + i))
        done[key] = im
        if key in words.FACES and len(known):
            scores.append(score)
    for i, (key, at) in enumerate(heads):
        w.part(84 + 8 * i / len(heads), 84 + 8 * (i + 1) / len(heads), f"Giving the bodies their face, {i + 1} of {len(heads)}")
        done[key] = await true_head(w, key, done[key], done, known, identity, at, f"{about} {look}")
    w.part(92, 99, "Making the cover picture")
    # The cover: an editorial portrait, always in a plain white top. Women wear a white tank top, men and everyone
    # else a white T-shirt. The body shape comes from the front body, the face from the front face.
    portrait, score = await draw_person(
        w, "f1",
        f"{words.COVER.format(wearing=words.cover_top(p), jewellery=words.COVER_JEWELLERY[chosen])} {about} "
        f"{words.style(style)} No text.",
        [done["f1"], done["b1"]], known, identity, seed + 99, full=True,
    )  # fmt: skip
    for key, im in done.items():
        if key not in kept:
            w.give(key, im)
    await give_bare(w, {k: done[k] for k in sorted(done) if k[0] == "b"}, done["b1"])
    w.give("portrait", pics.fit(portrait, *PORTRAIT_SIZE, top=True))
    if scores:
        mean = float(np.mean(scores))
        w.meta["match"] = round(mean, 3)
        # The pass mark of this person: a little below what their own card reaches.
        w.meta["pass"] = round(min(0.7, max(0.5, mean - 0.15)), 3)


async def cards(w: Work) -> None:
    source, own = {}, set()
    for key in words.VIEWS:
        if f"photo-{key}" in w.files:
            source[key] = w.pic(f"photo-{key}")
            own.add(key)
        elif f"card-{key}" in w.files:
            source[key] = w.pic(f"card-{key}")
    if "f1" not in source or "b1" not in source:
        raise Failed("A character needs a picture of the front face and one of the front body.")
    # A face photo is used from above the hair to mid-chest only, even when it shows the whole person.
    if c.have("aura"):
        w.part(0, 1, "Framing the face photos")
        for key in sorted(k for k in own if k[0] == "f"):
            found = await think(EYES.find, array(source[key]))
            if found:
                source[key] = pics.head_crop(source[key], found[0].box, FACE_SIZE)
    if own and c.have("aura"):
        await same_person(w, {k: source[k] for k in own})
    # Only a new body: the face pictures of the card come along and are not drawn again.
    kept = {k: im for k, im in source.items() if k[0] != "b"} if w.params.get("part") == "body" else None
    await card_set(w, source, own, "", kept)


async def same_person(w: Work, photos: dict[str, Image.Image]) -> None:
    """Photos of two different people would give a face that belongs to nobody."""
    w.part(0, 2, "Checking that every photo shows the same person")
    front = await think(EYES.learn, [array(photos["f1"])]) if "f1" in photos else []
    if "f1" in photos and not len(front):
        raise Failed("No face was found in the front face photo. Use a sharp photo from the front, in good light.")
    if not len(front):
        return
    for key, im in photos.items():
        if key not in ("f2", "f8", "f5", "f6"):
            continue
        one = await think(EYES.learn, [array(im)])
        if len(one) and float(one[0] @ front[0]) < SAME * 0.55:
            raise Failed(f"The photo \"{key}\" seems to show another person than the front face. Replace one of them.")


async def edit(w: Work) -> None:
    p = w.params
    scope = {
        "Face": "Only the face changes, not the hair or the body.",
        "Hair": "Only the hair changes, not the face or the body.",
        "Body": "Only the body and clothes change, not the face or the hair.",
    }.get(p["scope"], "")
    ask = f"{p['ask'].strip().rstrip('.')}. {scope}".strip()
    source = {k: w.pic(f"card-{k}") for k in words.VIEWS if f"card-{k}" in w.files}
    only = [k for k in p.get("only", []) if k in source]
    if not only:
        return await card_set(w, source, set(), ask)
    seed, look = seed_of(w), f"{words.style(p['style'])} {words.CARD}"
    for i, key in enumerate(only):
        w.part(100 * i / len(only), 100 * (i + 1) / len(only), f"Changing picture {i + 1} of {len(only)}")
        lead = source.get("b1" if key[0] == "b" else "f1", source[key])
        im = await w.qwen(
            f"Change only this in image 1: {ask} Image 2 shows the same person from the front. Everything else in image 1 "
            f"stays exactly as it is: the person, pose, framing, light and background. {look}",
            [source[key], lead], sizes(key), seed + i, full=True,
        )  # fmt: skip
        w.give(key, im)
        if key[0] == "b":
            await give_bare(w, {key: im}, source.get("b1", im))


UPPER = ("Inner", "One-piece", "Top", "Outer")


async def look_faces(
    w: Work, keys: list[str], face: Image.Image, body: Image.Image, items: list[dict], hair: list[Image.Image],
    styled: str, known: np.ndarray, identity, seed: int, tail: str,
) -> None:
    """The face pictures and expressions of a look, in its clothes. `body` is the front body in the look."""
    upper = [x for x in items if x["layer"] in UPPER]
    top = upper[-1] if upper else None
    accs = [x for x in items if x["layer"] == "Accessories"]
    if not (top or accs or styled):
        # Nothing that shows on the head or chest changed.
        for key in ("f1", *keys):
            w.give(key, w.pic(key))
        return
    keep = (
        "The face, expression, skin, pose, framing, light and background stay exactly as in image 1. "
        f"{words.VIEWS['f1']}. {tail}"
    )
    w.part(66, 69, "Dressing the front face")
    front = face
    if top:
        front, _ = await draw_person(
            w, "f1",
            f"Image 2 is a {top['name']}. Image 3 shows the same person as image 1 in their new outfit. Take off everything "
            "the person in image 1 wears on the upper body, and dress them exactly as in image 3, in the "
            f"{top['name']} of image 2: the same cut, neckline, collar, colour, pattern and fabric. Nothing of the old "
            f"clothes stays. The hair stays. {keep}",
            [front, w.pic(top["role"]), body], known, identity, seed, full=True,
        )  # fmt: skip
    for g in range(0, len(accs), 2):
        pair = accs[g : g + 2]
        pieces = " ".join(f"Put on the {x['name']} from image {n + 2}." for n, x in enumerate(pair))
        front, _ = await draw_person(
            w, "f1",
            f"Add accessories to the person in image 1. {pieces} Each one is worn in its usual place and copies the shape, "
            f"metal, stones and colour of its picture exactly. The clothes and hair stay. {keep}",
            [front, *(w.pic(x["role"]) for x in pair)], known, identity, seed + 1 + g, full=True,
        )  # fmt: skip
    if styled:
        front, _ = await draw_person(
            w, "f1", f"{styled} The clothes and accessories stay. {keep}", [front, *hair[:2]], known, identity, seed + 9,
            full=True,
        )  # fmt: skip
    w.give("f1", front)
    # An older Xora sends no close-ups: then only those of a new hair style or lipstick are made.
    lips = w.params.get("lips")
    new = [*(["d2"] if hair else []), *(["d3"] if lips else [])]
    todo = [*keys, *(k for k in new if k not in keys)]
    for i, key in enumerate(todo):
        w.part(69 + 17 * i / len(todo), 69 + 17 * (i + 1) / len(todo), f"Dressing the face pictures, {i + 1} of {len(todo)}")
        if key in words.MOODS:
            refs = [front]
            ask = (
                f"Change only the facial expression of the person in image 1 to {words.MOODS[key]}. It is the same person: "
                "the same identity, face shape, hair, skin, clothes, jewellery and accessories, framing, light and "
                f"background as in image 1. {words.FACE}, facing the camera."
            )
        elif key[0] == "d":
            refs = [front]
            ask = (
                f"A new close-up of the person in image 1, as they look now. {words.VIEWS[key]}. The same face, hair, skin and "
                "makeup. Any clothes, jewellery or accessories in the frame are exactly those of image 1."
            )
            if key in w.files and key not in new:
                refs.append(w.pic(key))
                ask += (
                    " Image 2 is an older close-up of the same person: take from it only the framing and the fine detail of "
                    "the eyes, lips, hair and skin, never its clothes, jewellery or background."
                )
        else:
            refs = [front, w.pic(key)]
            ask = (
                "Image 1 shows the person and the clothes they wear now. Image 2 shows the same person from another side: "
                f"take from it only how the face{' and head look' if hair else ', head and hair look'} from that side, "
                "never its clothes, jewellery or background. Show the person of image 1 from that side, wearing exactly "
                f"the clothes{', hair style' if hair else ''} and accessories of image 1. {words.VIEWS[key]}."
            )
        # The piece on the upper body, large: from behind its own back, where Xora has that picture.
        piece = (f"{top['role']}-back" if key == "f7" else top["role"]) if top and key[0] in "fx" else ""
        if piece in w.files:
            refs.append(w.pic(piece))
            ask += (
                f" The person wears the {top['name']} of image {len(refs)} exactly: the same cut, collar, colour, pattern "
                "and fabric, not the top of any other image."
            )
        im, _ = await draw_person(w, key, f"{ask} {tail}", refs, known, identity, seed + 10 + i)
        w.give(key, im)


async def look(w: Work) -> None:
    p, seed = w.params, seed_of(w)
    style, tail = p["style"], f"{words.person(p)} {words.style(p['style'])} {words.CARD}"
    items = sorted(p["items"], key=lambda i: words.WEAR.get(i["layer"], (5, ""))[0])
    face, body = w.pic("f1"), w.pic("b1")
    # Hair and makeup only: the clothes stay as they are, so there is nothing to dress.
    hair, lips = [w.pic(r) for r in w.many("hair-")], p.get("lips")
    groups = [items[i : i + 2] for i in range(0, len(items), 2)] or ([] if hair or lips else [[]])
    known = await think(EYES.learn, [array(face)]) if c.have("aura") else np.zeros((0, 512))
    identity = await think(EYES.identity, [array(face)]) if with_swap(style) else None
    for i, group in enumerate(groups):
        w.part(45 * i / len(groups), 45 * (i + 1) / len(groups), "Dressing the front view")
        pieces = " ".join(
            f"Put on the {x['name']} from image {n + 2}, worn {words.WEAR.get(x['layer'], (5, 'as usual'))[1]}."
            for n, x in enumerate(group)
        )
        body = await w.qwen(
            f"Dress the person in image 1. {pieces or 'Dress them as described.'} Copy the cut, colour, pattern and fabric "
            "of each piece exactly, with natural folds and a good fit. The person keeps the same face, hair, body shape, "
            f"pose and framing, and everything they wear that was not mentioned. {words.SHAPE} {tail}",
            [body, *(w.pic(x["role"]) for x in group)], BODY_SIZE, seed + i, full=True, strict=True,
        )  # fmt: skip
    styled = style_words(bool(hair), lips)
    if styled:
        w.part(45, 50, "Doing the hair and makeup")
        body = await w.qwen(
            f"{styled} The person keeps the same face, body, clothes, pose and framing, and the background stays as it is. "
            f"{tail}", [body, *hair[:2]], BODY_SIZE, seed + 9, full=True, strict=True,
        )  # fmt: skip
    # The faces of the card, so that every body picture of the look shows this person.
    heads = {k: w.pic(k) for k in ("f1", "f2", "f3", "f4", "f7") if k in w.files}
    body = await true_head(w, "b1", body, heads, known, identity, seed + 60, tail, not styled)
    w.give("b1", body)
    dressed = {"b1": body}
    faces = [k for k in words.VIEWS if k[0] in "fxd" and k in w.files and k != "f1"]
    # Without the other face pictures (an older Xora) only the body is dressed.
    low, high = (50, 66) if faces else (50, 85)
    step = (high - low) / 4
    for i, key in enumerate(("b2", "b3", "b4", "b5")):
        w.part(low + step * i, low + step * (i + 1), f"Dressing side {i + 2} of 5")
        # The dressed front leads. The old picture of this side still wears other clothes: drawn on, it kept them.
        refs = [body, w.pic(key) if key in w.files else face]
        ask = (
            "Image 1 shows a person in the outfit they wear now. Image 2 is an older picture of the same person from "
            "another side, in other clothes: take from it only how the body and the head look from that side, never its "
            "clothes, shoes or accessories. Show the person of image 1 from that side, wearing exactly the outfit of "
            f"image 1, every piece of it{', with the hair and makeup of image 1' if styled else ''}."
            if key in w.files
            else "Show the person in image 1 again in exactly the same outfit. Image 2 is their face."
        )
        back = next((x for x in reversed(items) if f"{x['role']}-back" in w.files and x["layer"] in UPPER), None)
        if key == "b4" and back:
            refs.append(w.pic(f"{back['role']}-back"))
            ask += f" Image 3 shows the {back['name']} from behind: copy its back exactly."
        side = await w.qwen(f"{ask} {words.VIEWS[key]}. {words.SHAPE} {tail}", refs, BODY_SIZE, seed + 20 + i, full=True, strict=True)
        dressed[key] = await true_head(w, key, side, heads, known, identity, seed + 61 + i, tail, not styled)
        w.give(key, dressed[key])
    await give_bare(w, dressed, body)
    if faces:
        await look_faces(w, faces, face, body, items, hair, styled, known, identity, seed + 40, tail)
    w.part(85, 99, "Making the portrait of this look")
    portrait, _ = await draw_person(
        w, "f1",
        f"A portrait of the person in image 1 from the waist up, wearing exactly the outfit of image 2{', with the hair and makeup of image 2' if styled else ''}, relaxed, looking "
        f"into the camera. A softly blurred, simple background. {words.person(p)} {words.style(style)} No text.",
        [face, body], known, identity, seed + 30, full=True,
    )  # fmt: skip
    w.give("portrait", pics.fit(portrait, *PORTRAIT_SIZE, top=True))


def style_words(hair: bool, lips: dict | None) -> str:
    """What the hair and makeup pass asks for. Image 2 is the hair style from the front, image 3 from the side."""
    said = []
    if hair:
        said.append(
            "Give the person in image 1 exactly the hair style of image 2, which image 3 shows from the side: the same cut, "
            "length, colour, parting, volume and texture, falling naturally."
        )
    if lips:
        said.append(f"Their lips wear {lips['name'].lower()} lipstick, colour {lips['hex']}, evenly and neatly applied.")
    return " ".join(said)


HAIR_SIZE = (1024, 1024)
HAIR_SIDES = {"h1": "from the front", "h2": "from the left side, in profile", "h3": "from the right side, in profile", "h4": "from behind"}


async def hair(w: Work) -> None:
    """A hair style from photos, on a plain mannequin head, from four sides: front, left, right and back."""
    p, seed = w.params, seed_of(w)
    photos = [w.pic(r) for r in w.many("photo-")][:3]
    if not photos:
        raise Failed("A hair style needs at least one photo.")
    # The mannequin is a woman's or a man's, as the style is made for: the same cut sits differently on each.
    head = {
        "Woman": "a woman's mannequin head and neck, with soft feminine features",
        "Man": "a man's mannequin head and neck, with a masculine jaw and brow",
    }.get(p.get("gender", ""), "a mannequin head and neck")
    look = (
        f"A studio photo of {head}, smooth, featureless and light grey, wearing this hair style. Plain light grey "
        "background, soft even light, true colours, real hair texture, no text."
    )
    note = f" {p['note'].strip()}" if p.get("note", "").strip() else ""
    w.part(0, 30, "Making the hair style from the front")
    front = await w.qwen(
        f"Take the hair style from the photo{'s' if len(photos) > 1 else ''} and show it on a mannequin head, seen from the "
        f"front. Copy its cut, length, colour, parting, volume and texture exactly.{note} {look}",
        photos, HAIR_SIZE, seed, full=True,
    )  # fmt: skip
    w.give("h1", front)
    for i, key in enumerate(("h2", "h3", "h4")):
        w.part(30 + 23 * i, 53 + 23 * i, f"The hair style {HAIR_SIDES[key]}")
        w.give(key, await w.qwen(
            f"Show the same mannequin head and hair style as image 1, seen {HAIR_SIDES[key]}. Image 2 is the real hair "
            f"style: keep its cut, length, colour and texture exactly. {look}",
            [front, photos[0]], HAIR_SIZE, seed + i + 1, full=True,
        ))  # fmt: skip


# The least and the most triangles a 3D model comes with.
FACES = (5_000, 120_000)


async def figure(w: Work) -> None:
    """A figure from one picture: a person, or with `what` "place" a building or a piece of a place. `pose` has the person
    drawn in an A-pose first, which rigging programs need. `faces` is how fine the mesh is. With pictures of other sides
    (left, back, right) it is built from all of them."""
    p, seed = w.params, seed_of(w)
    place = p.get("what") == "place"
    sides = [k for k in words.SIDE_OF if k in w.files]
    if sides and not c.have("pixal"):
        raise Failed(f"{c.BY_ID['pixal'].name} is not installed on this server. Install it on the Engines screen.")
    size = (1024, 1024) if place else BODY_SIZE
    views = {"front": pics.inside(w.pic("b1"), 1024, 1024 if place else 1536)}
    views |= {k: pics.shrink(w.pic(k), REF_PIXELS) for k in sides}
    # Only the Apache 2.0 model draws here, so that a figure can go into a game that is sold.
    draws = (place or p.get("pose")) and c.have("qwen")
    note = f" {p['note'].strip()}" if p.get("note", "").strip() else ""
    start = 0
    if draws:
        start = 12 * len(views) + 13
        for i, k in enumerate(views):
            step = "Setting the place apart" if place else "Putting the person in an A-pose"
            w.part(start * i / len(views), start * (i + 1) / len(views), f"{step}{f', {k}' if sides else ''}")
            refs = [views[k]]
            if place:
                refs = [pics.shrink(w.pic("b1"), REF_PIXELS)] if k == "front" else refs
                said = words.apart_side(k) if sides else words.APART
            elif k == "front":
                said = words.A_POSE
            else:
                said, refs = words.pose_side(k), [views[k], views["front"]]
            views[k] = await w.qwen(said + note, refs, size, seed, full=True, strict=True)
            w.give(k, views[k])
    others = None
    if sides:
        w.part(start, start + 5, "Cutting out every side")
        cut = await think(pics.rig, [(im, await w.cut(im)) for im in views.values()])
        views, start = dict(zip(views, cut, strict=True)), start + 5
        others = {k: w.lay(views[k]) for k in sides}
    w.part(start, 98, "Building the 3D model" if p.get("what") else "Building the 3D figure")
    faces = min(FACES[1], max(FACES[0], int(p.get("faces") or FACES[1])))
    glb = (await w.run(flows.figure(w.lay(views["front"]), seed, faces, others)))["out"][0]
    w.out["figure.glb"] = await think(pics.stand, glb, float(w.params["cm"]))


def gathered(photos: list[Image.Image], room: int) -> list[Image.Image]:
    """All photos in at most `room` pictures: what does not fit alone shares a sheet.
    The first photos matter most, so they are the last to share."""
    if len(photos) <= room:
        return photos
    least, more = divmod(len(photos), room)
    out, at = [], 0
    for i in range(room):
        n = least + (i >= room - more)
        out.append(pics.person_sheet(photos[at : at + n], REF_PIXELS))
        at += n
    return out


async def item(w: Work) -> None:
    p, seed = w.params, seed_of(w)
    what = f"{p['name']} ({p['category'].lower()})"
    shot = (
        f"A product photo of one {what} on its own. {p['prompt'].strip()} Front view, the whole piece in the picture, "
        "nobody wearing it, shaped as if worn, on a plain light grey background, soft even light, true colours, real fabric "
        "texture, no text."
    )
    photos = [w.pic(r) for r in w.many("photo-")]
    w.part(0, 75, "Making the picture of the item")
    if photos:
        # Qwen takes three pictures. The first photo is the front and stays alone, so its detail is not lost.
        seen = [photos[0], *gathered(photos[1:], 2)]
        many = (
            " Image 1 is the front. The other pictures show the very same piece from other sides or closer, sometimes several "
            "photos next to each other: take the details from them, but show the piece only once."
            if len(photos) > 1 else ""
        )  # fmt: skip
        im = await w.qwen(
            f"Take the {what} from the picture{'s' if len(photos) > 1 else ''} and show it alone. {shot} Keep its cut, "
            f"colour, pattern and details exactly.{many}",
            seen, ITEM_SIZE, seed, full=True,
        )  # fmt: skip
    else:
        im = await w.draw(flows.klein(shot, [], *ITEM_SIZE, seed))
    sides = c.have("qwen")
    w.part(*((40, 50) if sides else (75, 99)), "Cutting out the item")
    w.give("item", pics.shrink(await think(pics.with_mask, im, await w.cut(im)), REF_PIXELS))
    if not sides:
        return
    # The same piece from the other three sides, like a hair style. The front on its grey background leads.
    refs = [im, *gathered(photos, 2)]
    if len(photos) > 1:
        real = (
            f". {'Images 2 and 3 are' if len(refs) > 2 else 'Image 2 is'} real photos of this very piece, sometimes several next "
            "to each other. Where one of them shows this side, copy the side from it exactly, with its closures, seams, "
            "neckline and pattern. Show the piece only once"
        )
    else:
        real = ", as image 2 shows them" if photos else ""
    for i, (key, side) in enumerate(ITEM_SIDES.items()):
        w.part(50 + 16 * i, 66 + 16 * i, f"The item {side}")
        turned = await w.qwen(
            f"Show the same {what} as image 1, seen {side}. Keep its cut, colour, pattern, fabric and details exactly"
            f"{real}. Nobody wearing it, shaped as if worn, the whole "
            "piece in the picture, on a plain light grey background, soft even light, true colours, no text.",
            refs, ITEM_SIZE, seed + i + 1, full=True,
        )  # fmt: skip
        w.give(key, pics.shrink(await think(pics.with_mask, turned, await w.cut(turned)), REF_PIXELS))


ITEM_SIDES = {"left": "from its left side", "right": "from its right side", "back": "from the back"}


# ---------- Places ----------
async def views(w: Work) -> None:
    p, seed, size = w.params, seed_of(w), VIEW_SIZE
    keys, tod = p["views"], words.TIMES.get(p["tod"], "")
    # A place is sharp all the way back, whatever the look style says about the lens.
    look = words.style(p["style"]).replace("shallow depth of field", "deep focus")
    before = {k: w.pic(f"view-{k}") for k in keys if f"view-{k}" in w.files}
    main = "d0h1r1"
    if before:
        # Another time of day. The main view is changed first, and every other view takes its light from it.
        lead_key = main if main in before else next(iter(before))
        w.part(0, 6, f"Making the first view at {p['tod'].lower()}")
        keep = "Nothing else changes: the same place, buildings, objects, camera and framing, no people added."
        lead = await w.qwen(f"Change the time of day in image 1 to {tod}. {keep} {words.CLEAR}", [before[lead_key]], size, seed, full=True)
        w.give(lead_key, await sharp_view(w, lead, seed))
        rest = [k for k in keys if k in before and k != lead_key]
        for i, k in enumerate(rest):
            w.part(6 + 93 * i / len(rest), 6 + 93 * (i + 1) / len(rest), f"View {i + 2} of {len(rest) + 1}")
            ask = f"Give image 1 the time of day, sky, light and colours of image 2: {tod}. {keep} {words.CLEAR}"
            w.give(k, await sharp_view(w, await w.qwen(ask, [before[k], lead], size, seed + i + 1), seed + i + 1))
        return
    shots: list[Image.Image] = []
    w.part(0, 3, "Reading your photos")
    for role in w.many("photo-"):
        data = w.files[role]
        shots += [pics.rgb(f) for f in await pics.frames_of(data, 6)] if pics.is_video(data) else [pics.rgb(data)]
    if not shots:
        raise Failed("A location needs at least one photo or video.")
    first = pics.fit(shots[0], *size)
    # Untouched, the main view is the photo itself, taken at full size: not made small first and enlarged again.
    photo = pics.fit(shots[0], *BIG_VIEW)
    if p["note"].strip() or p["style"] not in words.REAL or tod:
        w.part(3, 8, "Making the main view")
        time = f" The time of day is {tod}." if tod else ""
        first = await w.qwen(
            f"{p['note'].strip()}{time} Keep the place, its buildings, objects and the camera of image 1 as they are. No "
            f"people. {look} {words.CLEAR}", [first], size, seed, full=True,
        )  # fmt: skip
        photo = None
    todo = [k for k in keys if k != main]
    if main in keys:
        # The main view is the photo itself.
        w.give(main, await sharp_view(w, photo or first, seed))
    for i, k in enumerate(todo):
        w.part(8 + 91 * i / len(todo), 8 + 91 * (i + 1) / len(todo), f"Camera position {i + 2} of {len(todo) + 1}")
        refs, ask = [first], words.view(k)
        if len(shots) > 1 and k[1] in "23456":
            # The far sides are not in the first photo. Another photo of the place helps the model not to invent them.
            refs.append(pics.fit(shots[1 + (int(k[1]) - 2) % (len(shots) - 1)], *size))
            ask += ". Image 2 shows another part of the same place"
        ask += f". {words.CLEAR}"
        # Eight steps where the server has the 8-step add-on: four left the views soft.
        made = await w.qwen(ask, refs, size, seed, angle=True, fine=c.have("qwen"))
        w.give(k, await sharp_view(w, made, seed + i + 1))


async def sharp_view(w: Work, im: Image.Image, seed: int) -> Image.Image:
    """The fine-detail pass, when the server has it. A view fills the screen, so it comes back at full screen size,
    1920 by 1080 for a wide view. A photo that is that large already only gets its detail restored."""
    if not c.have("detail"):
        return im
    k = max(1.0, min(BIG_VIEW[0] / im.width, BIG_VIEW[1] / im.height))
    return await w.draw(flows.detail_picture(w.lay(im), *pics.snap(im.width * k, im.height * k), seed))


async def set3d(w: Work) -> None:
    w.part(0, 95, "Rebuilding the place in 3D")
    await w.comfy.free()
    # Eye level and raised views agree best with each other. The extreme angles would tear holes into the set.
    good = [r for r in w.files if re.fullmatch(r"view-d\dh[12]r[12]", r)] or list(w.files)
    w.out["set.ply"] = await helpers.world({r: w.files[r] for r in sorted(good)})


# ---------- Stills ----------
async def finish_stills(w: Work, images: list[Image.Image], style: str, low: float) -> list[Image.Image]:
    """The realism steps after a still: the light of the place, true faces, fine detail. A step that hurts is undone."""
    refs = w.params.get("refs", [])
    real = BEST and style in words.REAL
    if not real:
        return images
    place = next((w.pic(r["role"]) for r in refs if r["what"] == "place" and r["role"] in w.files), None)
    people: dict[str, np.ndarray] = {}
    identity: dict[str, np.ndarray | None] = {}
    if c.have("aura"):
        for name in dict.fromkeys(r["name"] for r in refs if r["what"] == "face"):
            faces = [array(w.pic(r["role"])) for r in refs if r["what"] == "face" and r["name"] == name]
            people[name] = await think(EYES.learn, faces)
            identity[name] = await think(EYES.identity, faces) if c.have("swap") else None
    n, seed = len(images), seed_of(w)
    span = (99 - low) / 3

    def rate(im: Image.Image) -> tuple[float, float]:
        frame = [array(im)]
        faces = [s for s in EYES.score(frame, people).values() if s is not None]
        return (min(faces) if faces else 1.0), (EYES.place(frame, array(place)) if place else 1.0)

    if place and people and c.have("light"):
        for i, im in enumerate(images):
            w.part(low + span * i / n, low + span * (i + 1) / n, f"Matching the light, {i + 1} of {n}")
            lit = await w.draw(flows.relight(w.lay(im), w.lay(place), *im.size, seed + i))
            (f0, p0), (f1, p1) = await think(rate, im), await think(rate, lit)
            if f1 >= f0 - 0.06 and p1 >= p0 - 0.05:
                images[i] = lit
    if any(v is not None for v in identity.values()):
        w.part(low + span, low + span * 1.4, "Checking the faces")
        images = [await think(mend_all, w, im, people, identity) for im in images]
    if c.have("detail"):
        for i, im in enumerate(images):
            w.part(low + span * (1.4 + 1.6 * i / n), low + span * (1.4 + 1.6 * (i + 1) / n), f"Adding detail, {i + 1} of {n}")
            images[i] = await w.draw(flows.detail_picture(w.lay(im), *pics.snap(im.width * 1.5, im.height * 1.5), seed + i))
    return images


def mend_all(w: Work, im: Image.Image, people: dict[str, np.ndarray], identity: dict, below: float = 0.8) -> Image.Image:
    """Repairs every face that is not close enough to its owner, if the repair really helps."""
    image = array(im)
    for name, (face, score) in EYES.match(image, people).items():
        who = identity.get(name)
        if who is None or score >= below or score < 0.25:
            continue
        mended = EYES.mend(image, face.points, who)
        after = EYES.match(mended, {name: people[name]}).get(name)
        if after and after[1] > score + 0.03:
            image = mended
            w.marks.add(c.BY_ID["swap"].name)
    return Image.fromarray(image)


def own_loras(w: Work, base: str) -> list[tuple[str, float]]:
    """Trained files, checked against the model they were made for and laid next to the public add-ons."""
    out = []
    for i, x in enumerate(w.params.get("loras", [])):
        data = w.files.get(x["role"])
        if not data:
            continue
        made_for = train.made_for(data)
        if made_for and made_for != base:
            raise Failed(
                f"The training of {x['name'].removeprefix('xora_')} was made for {train.NAMES.get(made_for, made_for)}, but "
                f"this server uses {train.NAMES.get(base, base)}. Train it again here, or use a server with the other model."
            )
        out.append((put(f"mine-{i}.safetensors", data, "loras"), float(x["weight"])))
    return out


async def still(w: Work) -> None:
    p, seed = w.params, seed_of(w)
    refs = [r for r in p["refs"] if r["role"] in w.files]
    size, style, n = (p["width"], p["height"]), words.style_in(p["prompt"]), p["count"]
    prompt = f"{p['prompt']}\n{words.legend(refs, p['loras'])}\n{words.style(style)} No text, no borders."
    pictures = [w.pic(r["role"]) for r in refs]
    made: list[Image.Image] = []
    low = 45 if BEST and style in words.REAL else 98
    loras = own_loras(w, c.klein()[2]) if w.model == "flux" else []
    for i in range(n):
        w.part(low * i / n, low * (i + 1) / n, f"Making still {i + 1} of {n}")
        if w.model == "flux":
            made.append(await w.draw(flows.klein(prompt, [w.lay(x) for x in pictures], *size, seed + i, loras)))
        else:
            made.append(await w.qwen(prompt, pictures[:3], size, seed + i, full=True, avoid=words.avoid(style)))
    for i, im in enumerate(await finish_stills(w, made, style, low)):
        w.give(f"pic-{i}", im)


async def image(w: Work) -> None:
    """Playground pictures. Quality: "medium" takes the fast 8-step add-on and no finishing, "average" 25 full steps
    and no finishing, "high" 40 steps and the fine-detail pass for every style, "auto" 40 steps and what the server is
    set to: detail for realistic styles."""
    if w.params.get("card") == "face":
        return await face_card(w)
    if w.params.get("card") == "body":
        return await body_card(w)
    if w.params.get("card") == "swap":
        return await face_swap(w)
    if w.params.get("card") == "skin":
        return await complexion(w)
    p, seed = w.params, seed_of(w)
    n, size, style = p["count"], (p["width"], p["height"]), words.style_in(p["prompt"])
    quality = p.get("quality", "auto")
    avoid = words.avoid(style, str(p.get("avoid") or ""))
    pictures = [w.pic(r) for r in w.many("pic-")]
    finish = c.have("detail") and (quality == "high" or (quality == "auto" and BEST and style in words.REAL))
    low = 70 if finish else 98
    # Extend: the first picture, smaller on a bigger canvas. Qwen fills the border, the original middle is put back.
    grow = float(p.get("extend") or 0)
    # Far-out views (10x, 50x) are made in steps of at most 2x: each step keeps the last one in its middle.
    # Each step shows more of the final frame, growing only the way it was asked (and the frame's shape needs).
    if grow > 1 and pictures:
        wish, toward, (W, H) = p.get("wish") or "", p.get("toward", "all"), size
        bw, bh, gx, gy = pics.growth(*pictures[0].size, W, H, grow, toward)
        steps = pics.steps_of(gx, gy)
        for i in range(n):
            last = pictures[0]
            for k in range(1, steps + 1):
                part = (i * steps + k - 1) / (n * steps)
                w.part(low * part, low * (part + 1 / (n * steps)), f"Extending, step {k} of {steps}" if steps > 1 else "Extending the picture")
                rw, rh = pics.window(bw, bh, gx, gy, k, steps)
                pw, ph = pics.window(bw, bh, gx, gy, k - 1, steps)
                work = size if k == steps else pics.snap(rw, rh, pixels=W * H)
                sx, sy = work[0] / rw, work[1] / rh
                bx, by = max(16, round(pw * sx)), max(16, round(ph * sy))
                box = ((work[0] - bx) // 2, (work[1] - by) // 2, bx, by)
                canvas = pics.padded(last, *work, box)
                made = await w.qwen(f"{words.extend(wish)}\n{words.style(style)}", [canvas], work, seed + i + k, full=quality != "medium", steps=25 if quality == "average" else 40, avoid=avoid)
                last, _ = pics.keep_middle(made.resize(work), last, box)
            w.out[f"pic-{i}.webp"] = pics.webp(last)
        pictures = []
    for i in range(n if pictures or grow <= 1 else 0):
        w.part(low * i / n, low * (i + 1) / n, f"Making picture {i + 1} of {n}")
        prompt = f"{p['prompt']}\n{words.style(style)}"
        if w.model == "flux":
            im = await w.draw(flows.klein(prompt, [w.lay(x) for x in pictures], *size, seed + i))
        else:
            im = await w.qwen(prompt, pictures[:3], size, seed + i, full=quality != "medium", steps=25 if quality == "average" else 40, avoid=avoid)
        w.out[f"pic-{i}.webp"] = pics.webp(im)
    if finish:
        for i in range(n):
            w.part(low + 29 * i / n, low + 29 * (i + 1) / n, f"Adding detail, {i + 1} of {n}")
            im = pics.rgb(w.out[f"pic-{i}.webp"])
            big = pics.snap(im.width * 1.5, im.height * 1.5)
            w.give(f"pic-{i}", await w.draw(flows.detail_picture(w.lay(im), *big, seed + i)))


# ---------- Face card (Playground) ----------
# The views, in the order of the card, left to right and top to bottom. The last tile is the user's own photo.
FACE_CARD = (
    ("f1", "Front", "facing the camera straight on, neutral expression, eyes looking into the lens"),
    ("f2", "3/4 left", "head turned three-quarters towards the left edge of the picture, neutral expression"),
    ("f8", "3/4 right", "head turned three-quarters towards the right edge of the picture, neutral expression"),
    ("f3", "Left side", "exact side profile, looking towards the left edge of the picture"),
    ("f4", "Right side", "exact side profile, looking towards the right edge of the picture"),
    ("f5", "Slightly up", "facing the camera, chin raised slightly, about 15 degrees, eyes looking a little upwards"),
    ("f6", "Slightly down", "facing the camera, chin lowered slightly, about 15 degrees, eyes looking a little downwards"),
)
CELL, SHEET = (960, 1080), (3840, 2160)


def trim_faces(photos: list[Image.Image]) -> list[tuple[Image.Image, np.ndarray | None]]:
    """The largest face of each photo with its hair, framed like a card picture, largest first. Only faces: no
    background beyond the head, no other people. Each comes with what the face looks like, to compare."""
    found = []
    for im in photos:
        im = pics.rgb(im) if not isinstance(im, Image.Image) else im.convert("RGB")
        faces = EYES.find(array(im))
        if not faces or faces[0].width < 44:
            continue
        x0, y0, x1, y1 = faces[0].box
        side = max(x1 - x0, y1 - y0)
        cw, ch = side * 2.0, side * 2.4
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - side * 0.08
        cw, ch = min(cw, im.width), min(ch, im.height)
        left = min(max(0, cx - cw / 2), im.width - cw)
        top = min(max(0, cy - ch / 2), im.height - ch)
        crop = im.crop((round(left), round(top), round(left + cw), round(top + ch)))
        learnt = EYES.learn([array(crop)])
        found.append((faces[0].width, crop, learnt[0] if len(learnt) else None))
    found.sort(key=lambda x: -x[0])
    return [(crop, face) for _, crop, face in found]


def face_sheet(views: list[tuple[str, Image.Image]]) -> Image.Image:
    """One fixed card, 3840 × 2160: four tiles across, two down, each 960 × 1080 with its name."""
    from PIL import ImageDraw, ImageFont, ImageOps

    try:
        font = ImageFont.load_default(size=34)
    except TypeError:  # an older Pillow
        font = ImageFont.load_default()
    sheet = Image.new("RGB", SHEET, (218, 218, 220))
    for i, (name, im) in enumerate(views[:8]):
        tile = ImageOps.fit(im.convert("RGB"), CELL, Image.Resampling.LANCZOS, centering=(0.5, 0.4))
        d = ImageDraw.Draw(tile)
        box = d.textbbox((0, 0), name, font=font)
        tw, th = box[2] - box[0], box[3] - box[1]
        x, y = (CELL[0] - tw) // 2, CELL[1] - th - 44
        d.rounded_rectangle((x - 20, y - 12, x + tw + 20, y + th + 16), radius=14, fill=(255, 255, 255))
        d.text((x, y - box[1]), name, fill=(40, 40, 46), font=font)
        sheet.paste(tile, ((i % 4) * CELL[0], (i // 4) * CELL[1]))
    lines = ImageDraw.Draw(sheet)
    for k in (1, 2, 3):
        lines.line((k * CELL[0], 0, k * CELL[0], SHEET[1]), fill=(190, 190, 194), width=4)
    lines.line((0, CELL[1], SHEET[0], CELL[1]), fill=(190, 190, 194), width=4)
    return sheet


async def face_card(w: Work) -> None:
    """A consistent face card from the user's photos: seven views of the same face, each checked against the photos
    and drawn again when it drifts. Out: pic-0 the card, pic-1 to pic-7 each view on its own."""
    p, seed = w.params, seed_of(w)
    quality, style = p.get("quality", "high"), words.style_in(p["prompt"])
    full, steps = quality != "medium", 25 if quality == "average" else 40
    keep = (p.get("wish") or "").strip()
    keep = f" Keep exactly: {keep.rstrip('.')}." if keep else ""
    tail = f"{words.style(style)} {words.CARD}"
    photos = [w.pic(r) for r in w.many("pic-")]
    if not photos:
        raise Failed("Add at least one photo of the face.")
    w.part(0, 6, "Finding the face in your photos")
    if c.have("aura"):
        trimmed = await think(trim_faces, photos)
        if not trimmed:
            raise Failed("No face was found in your photos. Use sharp photos where the face is clear and not too small.")
        first = trimmed[0][1]
        for n, (_, face) in enumerate(trimmed[1:], 2):
            if first is not None and face is not None and float(face @ first) < SAME * 0.55:
                raise Failed(f"Photo {n} seems to show another person than photo 1. Use photos of one person only.")
        faces = [crop for crop, _ in trimmed]
        known = np.stack([f for _, f in trimmed if f is not None]) if any(f is not None for _, f in trimmed) else np.zeros((0, 512))
        identity = await think(EYES.identity, [array(faces[0])]) if with_swap(style) else None
    else:
        # Without the face models the photos go in whole, and nothing is checked.
        faces, known, identity = photos, np.zeros((0, 512)), None
    refs = faces[:3]
    which = ", ".join(f"image {i + 1}" for i in range(len(refs)))
    done: list[tuple[str, Image.Image]] = []
    for i, (key, name, view) in enumerate(FACE_CARD):
        w.part(6 + 74 * i / len(FACE_CARD), 6 + 74 * (i + 1) / len(FACE_CARD), f"Drawing the face: {name.lower()}, {i + 1} of 7")
        if key == "f1":
            ask = (
                f"Make an accurate face reference picture of the person in {which}. Copy the face exactly: the same face "
                "shape, eyes, eyebrows, nose, lips, ears, skin tone and texture, freckles, moles and marks, age, hairline "
                "and hair. Take nothing else from the photos: no background, no other people, no hands, no props."
            )
            use = refs
        else:
            ask = (
                "Show the person in image 1 again, exactly the same face, hair and skin, in the same light and on the same "
                "plain background, framed the same way. The other images are photos of the same person, for the details."
            )
            use = [done[0][1], *refs][:3]
        im, _ = await draw_person(
            w, key, f"{ask} Head and shoulders, the whole head in the picture, {view}.{keep} {tail}",
            use, known, identity, seed + i * 31, full=full, steps=steps,
        )  # fmt: skip
        done.append((name, im))
    if c.have("detail") and quality in ("high", "auto"):
        for i, (name, im) in enumerate(done):
            w.part(80 + 17 * i / len(done), 80 + 17 * (i + 1) / len(done), f"Adding fine detail, {i + 1} of 7")
            big = pics.snap(im.width * 1.5, im.height * 1.5)
            sharp = await w.draw(flows.detail_picture(w.lay(im), *big, seed + i))
            done[i] = (name, sharp.resize(im.size, Image.Resampling.LANCZOS))
    w.part(97, 100, "Putting the card together")
    sheet = await think(face_sheet, [*done, ("Your photo", faces[0])])
    w.out["pic-0.webp"] = pics.webp(sheet)
    for i, (_, im) in enumerate(done, 1):
        w.out[f"pic-{i}.webp"] = pics.webp(im)


# ---------- Face swap (Playground) ----------
async def face_swap(w: Work) -> None:
    """pic-0 a face, pic-1 a full-body photo. The body photo comes back at its own size with that face. Only the head is
    drawn, large, and put back; everything else is the photo itself. The skin of the new face gets the tone the face
    had before, which is the tone of the body."""
    p, seed = w.params, seed_of(w)
    if len(w.many("pic-")) < 2:
        raise Failed("Add a photo of the face and a photo of the whole body.")
    if not c.have("aura"):
        raise Failed("The face swap needs the face check. Install AuraFace and DINOv2 on the Engines screen.")
    quality, wish = p.get("quality", "high"), (p.get("wish") or "").strip()
    w.part(0, 8, "Finding the faces")
    shown, body = w.pic("pic-0"), w.pic("pic-1")
    trimmed = await think(trim_faces, [shown])
    if not trimmed or trimmed[0][1] is None:
        raise Failed("No face was found in photo 1. Use a sharp photo where the face is clear and not too small.")
    face, line = trimmed[0]
    known = line[None]
    identity = await think(EYES.identity, [array(face)]) if c.have("swap") else None
    found = await think(EYES.find, array(body))
    if not found:
        raise Failed("No face was found in photo 2. The face of the body photo must be seen, from the front or half turned.")
    old = found[0]
    box = pics.head_box(body, None, old.box, FACE_SIZE)
    if not box:
        raise Failed("Photo 2 shows too little around the head. Use a photo of the whole body with some space above the head.")
    tone = await think(skin_of, array(body), old)
    crop = body.crop(box).resize(FACE_SIZE, Image.Resampling.LANCZOS)
    k = FACE_SIZE[0] / (box[2] - box[0])
    middle = (((old.box[:2] + old.box[2:]) / 2) - np.array(box[:2])) * k
    said = words.NEW_FACE + (f" Follow this too: {wish.rstrip('.')}." if wish else "") + f" {words.style('Realistic')}"
    best, score, tries = None, -1.0, 1 if quality == "medium" else 3
    for n in range(tries):
        w.part(8 + 82 * n / tries, 8 + 82 * (n + 1) / tries, f"Drawing the face, try {n + 1} of up to {tries}")
        head = await w.qwen(
            said, [crop, face], FACE_SIZE, seed + n * 977, full=quality != "medium", steps=25 if quality == "average" else 40,
            strict=quality != "medium",
        )  # fmt: skip
        head, now = await true_face(w, head, known, identity)
        seen = await think(EYES.find, array(head))
        # A head that moved or changed its size would not sit on the neck.
        if not seen or np.hypot(*((seen[0].box[:2] + seen[0].box[2:]) / 2 - middle)) > 0.22 * old.width * k:
            now -= 0.4
        elif not 0.8 < seen[0].width / (old.width * k) < 1.25:
            now -= 0.4
        if now > score:
            best, score = head, now
        if score >= FACE_MARK + 0.08:
            break
    assert best
    if score < FACE_MARK and identity is not None:
        # None of them is close enough: the face alone is changed in the photo itself, which keeps the head as it was.
        near = [f for f in await think(EYES.find, array(crop))][:1]
        if near:
            plain = Image.fromarray(await think(EYES.mend, array(crop), near[0].points, identity))
            now = (await think(EYES.match, array(plain), {"p": known})).get("p", (None, 0.0))[1]
            if now > score:
                best, score = plain, now
                w.marks.add(c.BY_ID["swap"].name)
    w.part(90, 99, "Matching the skin to the body")
    seen = await think(EYES.find, array(best))
    if seen and tone is not None:
        now_tone = await think(skin_of, array(best), seen[0])
        if now_tone is not None:
            best = await think(pics.skin_to, best, pics.around(best.size, seen[0].box), now_tone, tone)
    w.out["pic-0.webp"] = pics.webp(await think(pics.put_head, body, best, box))


# ---------- Skin complexion (Playground) ----------
async def complexion(w: Work) -> None:
    """pic-0 the photo to change, pic-1 someone with the skin tone to give it. Nothing is drawn: the skin of the person in
    the photo is measured on the cheeks and all skin like it moves to the other tone. Face, body and texture stay."""
    if len(w.many("pic-")) < 2:
        raise Failed("Add the photo to change and a photo with the skin tone you want.")
    if not c.have("aura"):
        raise Failed("The skin tone is read from the face. Install AuraFace and DINOv2 on the Engines screen.")
    w.part(0, 30, "Reading both skin tones")
    im, other = w.pic("pic-0"), w.pic("pic-1")
    tones = []
    for n, x in enumerate((im, other), 1):
        found = await think(EYES.find, array(x))
        tone = await think(skin_of, array(x), found[0]) if found else None
        if tone is None:
            raise Failed(f"The skin tone of photo {n} could not be read. Use a photo in normal light where the face is seen.")
        tones.append(tone)
    w.part(30, 80, "Finding the person")
    mask = (await w.cut(im)).resize(im.size, Image.Resampling.LANCZOS)
    w.part(80, 99, "Changing the skin")
    where = np.asarray(mask).astype(np.float32) / 255
    w.out["pic-0.webp"] = pics.webp(await think(pics.skin_to, im, where, *tones))


# ---------- Body card (Playground) ----------
# The views, left to right. Each is drawn head to feet, then cut under the chin: the card shows the body, not the face.
BODY_CARD = (
    ("b1", "Front", "facing the camera straight on, arms relaxed at the sides"),
    ("b2", "3/4 left", "turned three-quarters towards the left edge of the picture, arms relaxed"),
    ("b6", "3/4 right", "turned three-quarters towards the right edge of the picture, arms relaxed"),
    ("b3", "Left side", "exact side view, facing the left edge of the picture, arms relaxed"),
    ("b5", "Right side", "exact side view, facing the right edge of the picture, arms relaxed"),
    ("b4", "Back", "seen from directly behind, arms relaxed"),
)
BODY_DRAW, BODY_CELL = (832, 1792), (640, 2160)


def neck_line(im: Image.Image, mask: Image.Image | None, faces: list) -> int | None:
    """Where the chin is, in pixels from the top: under the face when one is found, else from the outline of the person.
    The head of a standing adult is about an eighth of the height."""
    if faces:
        x0, y0, x1, y1 = faces[0].box
        return round(y1 + (y1 - y0) * 0.06)
    box = mask.point(lambda v: 255 if v > 128 else 0).getbbox() if mask else None
    if not box:
        return None
    return round(box[1] + (box[3] - box[1]) * 0.135)


def headless(im: Image.Image, mask: Image.Image | None, neck: int) -> Image.Image:
    """The body from the chin down to the feet, with a little room around it."""
    box = mask.point(lambda v: 255 if v > 128 else 0).crop((0, neck, im.width, im.height)).getbbox() if mask else None
    if box:
        x0, _, x1, y1 = box  # y1 counts from the chin
        room = round(y1 * 0.04)
        return im.crop((max(0, x0 - room), neck, min(im.width, x1 + room), min(im.height, neck + y1 + room)))
    return im.crop((0, neck, im.width, im.height))


def body_sheet(views: list[tuple[str, Image.Image]]) -> Image.Image:
    """One fixed card, 3840 × 2160: six tall tiles of 640 × 2160 in a row, each with its name. Nothing is cut off."""
    from PIL import ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=34)
    except TypeError:  # an older Pillow
        font = ImageFont.load_default()
    grey = (218, 218, 220)
    sheet = Image.new("RGB", SHEET, grey)
    for i, (name, im) in enumerate(views[:6]):
        tile = pics.inside(im.convert("RGB"), BODY_CELL[0] - 40, BODY_CELL[1] - 150, grey)
        cell = Image.new("RGB", BODY_CELL, grey)
        cell.paste(tile, (20, 30))
        d = ImageDraw.Draw(cell)
        box = d.textbbox((0, 0), name, font=font)
        tw, th = box[2] - box[0], box[3] - box[1]
        x, y = (BODY_CELL[0] - tw) // 2, BODY_CELL[1] - th - 44
        d.rounded_rectangle((x - 20, y - 12, x + tw + 20, y + th + 16), radius=14, fill=(255, 255, 255))
        d.text((x, y - box[1]), name, fill=(40, 40, 46), font=font)
        sheet.paste(cell, (i * BODY_CELL[0], 0))
    lines = ImageDraw.Draw(sheet)
    for k in range(1, 6):
        lines.line((k * BODY_CELL[0], 0, k * BODY_CELL[0], SHEET[1]), fill=(190, 190, 194), width=4)
    return sheet


async def body_card(w: Work) -> None:
    """A consistent body card from the user's photos: six views of the same body, clothes and shoes, without the face.
    Out: pic-0 the card, pic-1 to pic-6 each view on its own."""
    p, seed = w.params, seed_of(w)
    quality, style = p.get("quality", "high"), words.style_in(p["prompt"])
    full, steps = quality != "medium", 25 if quality == "average" else 40
    keep = (p.get("wish") or "").strip()
    keep = f" Keep exactly: {keep.rstrip('.')}." if keep else ""
    tail = f"{words.style(style)} {words.CARD}"
    photos = [w.pic(r) for r in w.many("pic-")]
    if not photos:
        raise Failed("Add at least one photo of the body.")
    refs = photos[:3]
    which = ", ".join(f"image {i + 1}" for i in range(len(refs)))
    drawn: list[tuple[str, Image.Image]] = []
    for i, (key, name, view) in enumerate(BODY_CARD):
        w.part(74 * i / len(BODY_CARD), 74 * (i + 1) / len(BODY_CARD), f"Drawing the body: {name.lower()}, {i + 1} of 6")
        if key == "b1":
            ask = (
                f"Make an accurate full-body reference picture of the person in {which}. Copy the body exactly: the same "
                "build, height and proportions, shoulders, chest, waist, hips, arms, hands, legs and feet, the same skin "
                "tone, marks and tattoos, and the same clothes and shoes with every colour, pattern, seam and fold. Take "
                "nothing else from the photos: no background, no other people, no props."
            )
            use = refs
        else:
            ask = (
                "Show the person in image 1 again, exactly the same body, skin, clothes and shoes, in the same light and on "
                "the same plain background, at the same size and framed the same way. The other images are photos of the "
                "same person, for the details."
            )
            use = [drawn[0][1], *refs][:3]
        prompt = f"{ask} {words.BODY}, {view}.{keep} {tail}"
        drawn.append((name, await w.qwen(prompt, use, BODY_DRAW, seed + i * 31, full=full, steps=steps)))
    if c.have("detail") and quality in ("high", "auto"):
        for i, (name, im) in enumerate(drawn):
            w.part(74 + 20 * i / len(drawn), 74 + 20 * (i + 1) / len(drawn), f"Adding fine detail, {i + 1} of 6")
            big = pics.snap(im.width * 1.5, im.height * 1.5)
            sharp = await w.draw(flows.detail_picture(w.lay(im), *big, seed + i))
            drawn[i] = (name, sharp.resize(im.size, Image.Resampling.LANCZOS))
    w.part(94, 100, "Taking the faces out")
    done, front_neck = [], None
    for name, im in drawn:
        mask = await w.cut(im)
        faces = await think(EYES.find, array(im)) if c.have("aura") and name != "Back" else []
        neck = neck_line(im, mask, faces)
        # The views share the framing, so the front's chin line serves where none is found, like the back.
        if name == "Front" and neck is not None:
            front_neck = neck
        if neck is None or (name == "Back" and front_neck is not None):
            neck = front_neck if front_neck is not None else round(im.height * 0.16)
        done.append((name, headless(im, mask, neck)))
    sheet = await think(body_sheet, done)
    w.out["pic-0.webp"] = pics.webp(sheet)
    for i, (_, im) in enumerate(done, 1):
        w.out[f"pic-{i}.webp"] = pics.webp(im)


# ---------- Video ----------
CHUNK, SHARED = 81, 5


async def sharpen(w: Work, video: bytes, width: int, height: int, fps: float, low: float, high: float) -> bytes:
    """Adds real detail to a video, piece by piece so that long shots fit into memory."""
    parts = await pics.split(video, CHUNK, SHARED)
    if small(w.ram) and w.comfy.running():
        await w.comfy.free()  # The video model still fills the memory a small machine needs for this pass.
    done = []
    for i, part in enumerate(parts):
        span = (high - low) / len(parts)
        w.part(low + span * i, low + span * (i + 1), f"Adding detail, part {i + 1} of {len(parts)}")
        flow = flows.detail_movie(w.lay(part, "mov"), width, height, fps, 7, w.vram >= 32)
        done.append((await w.run(flow))["out"][0])
    return await pics.blend(done, fps, SHARED)


def finished_size(width: int, height: int) -> tuple[int, int]:
    """1344 × 768 becomes 1904 × 1088: enough for a 1080p film."""
    k = 1088 / min(width, height)
    return pics.snap(width * k, height * k)


async def video(w: Work) -> None:
    """Quality, from the Playground: "high" full steps and the fine-detail pass, "average" full steps without it,
    "medium" the fast add-on. "auto" follows what the server is set to. The studio's "Fast" is "medium" with a smaller
    frame and `fast`, which also makes the reference pictures smaller."""
    p, seed, sec = w.params, seed_of(w), float(w.params["sec"])
    style, quality = words.style_in(p["prompt"]), p.get("quality", "auto")
    fast = quality == "medium" or (quality == "auto" and not BEST)
    real = style in words.REAL
    detail = c.have("detail") and (quality == "high" or (quality == "auto" and BEST))
    top = 70 if detail else 97
    if w.model == "h3":
        made = await video_h3(w, p, seed, sec, real, top, fast)
    else:
        made = await video_wan(w, p, seed, sec, top, fast)
    sound = made if w.model == "h3" and p["sound"] else None
    if detail:
        made = await sharpen(w, made, *finished_size(p["width"], p["height"]), 24, top, 97)
    w.part(97, 99, "Finishing the take")
    if w.model == "h3" and real and SKIN and c.have("aura"):
        with contextlib.suppress(Failed):  # The video is made: a colour step that fails must not cost it.
            made = await own_skin(w, made)
    w.out["take.mp4"] = await pics.finish(made, sec, sound, silent=sound is None)
    w.meta["sec"] = sec


# Words that ask for little light. Skin is then meant to be darker than in the pictures.
LOW_LIGHT = re.compile(
    r"\b(?:(?:mid)?night|dark|darkness|dimly|dim light|candle\w*|moonli\w+|silhouettes?|low[- ]light|neon|torch\w*)\b", re.I
)


async def own_skin(w: Work, video: bytes) -> bytes:
    """H3 tends to make skin darker than in the pictures it was given, whatever the words say. So the skin of every
    known person is measured in the video and brought back towards their own tone. Nothing else in the picture changes."""
    refs = [r for r in w.params.get("refs", []) if r["role"] in w.files]
    named = [r for r in refs if r["what"] == "face"] or [r for r in refs if r["what"] == "body"]
    # In the Playground nobody has a name: the largest face of each photo is somebody. The approved first frame is
    # already in the light of the scene, so its skin is the better goal where it shows a known face.
    loose = [] if named else [r["role"] for r in refs if r["what"] == "picture"]

    def learn() -> tuple[dict, dict]:
        lines, tones = {}, {}
        for name, role in [*((r["name"], r["role"]) for r in named), *((x, x) for x in loose)]:
            image = array(w.pic(role))
            found, line = EYES.find(image), EYES.learn([image])
            tone = skin_of(image, found[0]) if found else None
            if len(line) and tone is not None:
                lines.setdefault(name, []).append(line)
                tones.setdefault(name, []).append(tone)
        lines = {k: np.concatenate(v) for k, v in lines.items()}
        goals = {k: (np.median(v, axis=0), False) for k, v in tones.items()}
        if "first" in w.files:
            image = array(w.pic("first"))
            if lines:
                seen = {k: f for k, (f, s) in EYES.match(image, lines).items() if s >= SAME}
            else:
                line, found = EYES.learn([image]), EYES.find(image)
                lines, seen = ({"first": line}, {"first": found[0]}) if len(line) and found else ({}, {})
            for k, face in seen.items():
                tone = skin_of(image, face)
                if tone is not None:
                    goals[k] = tone, True
        return {k: v for k, v in lines.items() if k in goals}, goals

    people, goals = await think(learn)
    if not people:
        return video
    frames = [array(pics.opened(x).convert("RGB")) for x in await pics.frames_of(video, 12)]

    def measure() -> tuple[dict[str, list], float]:
        seen: dict[str, list] = {}
        for image in frames:
            for name, (face, score) in EYES.match(image, people).items():
                tone = skin_of(image, face) if score >= SAME * 0.7 else None
                if tone is not None:
                    seen.setdefault(name, []).append(tone)
        return seen, float(np.mean([image.mean() for image in frames])) / 255 if frames else 0.0

    seen, bright = await think(measure)
    low = bright < 0.2 or bool(LOW_LIGHT.search(w.params["prompt"]))
    pairs = []
    for name, tones in seen.items():
        own, framed = goals[name]
        now = np.median(tones, axis=0)
        # With the approved frame the light is known. Without it a dark scene keeps most of its darkness.
        share, most = (SKIN, 1.5) if framed or not low else (SKIN * 0.35, 1.15)
        goal = pics.skin_goal(own, now, share, most)
        if goal is not None:
            pairs.append((now, goal))
    return await pics.skin_video(video, pics.skin_table(pairs)) if pairs else video


async def video_h3(w: Work, p: dict, seed: int, sec: float, real: bool, top: float, fast: bool) -> bytes:
    limit = 1_050_000 if w.vram < 32 else 2_000_000
    size = pics.snap(p["width"], p["height"], 32, min(p["width"] * p["height"], limit))
    prompt, sheets = p["prompt"], []
    refs = [r for r in p.get("refs", []) if r["role"] in w.files]
    # Xora numbers the people first and the place after them. Every person becomes one sheet of face and body.
    names = list(dict.fromkeys(r["name"] for r in refs if r["what"] in ("body", "face")))
    # Every picture gets its own share of pixels, also on a sheet with others: skin and hair need a large face.
    # They cost little beside the video itself, but many pictures share what the card can hold.
    # Beside a small frame they do cost time, so a fast video gets smaller ones.
    each = min(700_000 if p.get("fast") else 2_000_000, (8_000_000 if w.vram < 32 else 16_000_000) // max(1, len(refs)))
    for name in names:
        own = [w.pic(r["role"]) for kind in ("face", "body") for r in refs if r["name"] == name and r["what"] == kind]
        sheets.append(pics.person_sheet(own, each))
    sheets += [pics.shrink(w.pic(r["role"]), each) for r in refs if r["what"] not in ("body", "face")]
    voices, more = [], []
    for i, v in enumerate(p.get("voices", [])[:3]):
        if v["role"] in w.files:
            voices.append(w.lay(await pics.wav(w.files[v["role"]], 32000, 12), "wav"))
            who = names.index(v["name"]) + 1 if v["name"] in names else None
            more.append(f"<Audio {i + 1}> is the voice of {f'<Subject {who}>' if who else v['name']}.")
    loras = own_loras(w, "h3")
    handles = {r["role"].rsplit("-", 1)[0]: r["name"] for r in refs if r["what"] in ("body", "face")}
    for x in p.get("loras", []):
        name = handles.get(x["name"].removeprefix("xora_"))
        if name in names:
            more.append(f"<Subject {names.index(name) + 1}> is {x['name']}.")
    lead = ""
    if real and H3_REALISM and c.have("real"):
        loras.append((c.H3_REAL.name, H3_REALISM))
        lead = "r34l1sm "
    # A long shot may come in parts, each with its own moments. Each part starts from the last frame of the one
    # before, and is handed over as soon as it is made, so Xora shows the video while the rest is still coming.
    parts = h3_parts(p, prompt, sec)
    n, sound, made = len(parts), bool(p["sound"]), []
    # Without a keyframe the first part starts from the reference pictures and the words alone.
    frame = pics.fit(w.pic("first"), *size) if "first" in w.files else None
    last = None
    if "last" in w.files:
        last = w.lay(pics.fit(w.pic("last"), *size))
    shown = [w.lay(s) for s in sheets]
    keep = flows.h3_share([long for long, _ in parts])
    for i, (_, said) in enumerate(parts):
        w.part(top * i / n, top * (i + 1) / n, f"Making the video{f', part {i + 1} of {n}' if n > 1 else ''}")
        words = lead + "\n".join([said, *more])
        flow = flows.h3(
            words, *size, keep[i] / 24, seed + i, w.lay(frame) if frame else None, last if i == n - 1 else None, shown,
            voices, loras, sound,
            fast, end=keep[i] if i < n - 1 else 0,
        )  # fmt: skip
        got = await w.run(flow)
        part, end = got["out"][0], pics.rgb(got["end"][0]) if i < n - 1 else None
        # A part that came out darker than the frame it started from would make the next one darker still.
        gain = pics.drift(frame, pics.rgb(got["start"][0])) if frame else None
        if gain:
            part, end = await pics.tint_video(part, gain), end and pics.tint(end, gain)
        made.append(part)
        if n > 1:
            w.offer(await pics.preview(part, after=i > 0, keep=keep[i]))
        frame = end
    return await pics.join(made, 24, sound, keep)


def h3_parts(p: dict, prompt: str, sec: float) -> list[tuple[float, str]]:
    """The parts of an H3 shot: seconds and words for each. Xora sends them when the shot has moments to cut at."""
    parts = []
    for x in p.get("parts") or []:
        with contextlib.suppress(KeyError, TypeError, ValueError):
            long = float(x["sec"])
            if 0.5 <= long <= sec and str(x["prompt"]).strip():
                parts.append((long, str(x["prompt"])))
    # Parts that do not add up to the shot are not used: the shot is made in one go, as before.
    if len(parts) < 2 or abs(sum(s for s, _ in parts) - sec) > 0.3:
        return [(sec, prompt)]
    return parts


async def video_wan(w: Work, p: dict, seed: int, sec: float, top: float, fast: bool) -> bytes:
    big = w.model == "wanf"
    size = pics.snap(p["width"], p["height"], 16, min(p["width"] * p["height"], 1_050_000 if big else 925_000))
    loras = []
    for i, x in enumerate(p.get("loras", [])):
        data = w.files.get(x["role"])
        if not data:
            continue
        if train.made_for(data) not in ("", "wan"):
            raise Failed(f"The training of {x['name'].removeprefix('xora_')} was made for another engine. Train it for Wan 2.2.")
        high, low = await think(train.unpack, data)
        names = (put(f"mine-{i}-high.safetensors", high, "loras"), put(f"mine-{i}-low.safetensors", low, "loras"))
        loras.append((*names, float(x["weight"])))
    passes = max(1, int(p["passes"]))
    # A video with moments brings one prompt for each pass, so each part hears only its own moments.
    prompts = [str(x) for x in p.get("prompts") or []]
    parts, frame = [], pics.fit(w.pic("first"), *size)
    for i in range(passes):
        w.part(top * i / passes, top * (i + 1) / passes, f"Making the video{f', part {i + 1} of {passes}' if passes > 1 else ''}")
        end = w.lay(pics.fit(w.pic("last"), *size)) if "last" in w.files and i == passes - 1 else None
        said = prompts[i] if i < len(prompts) else p["prompt"]
        flow = flows.wan(said, *size, sec / passes, seed + i, w.lay(frame), end, loras, big, fast)
        got = await w.run(flow)
        parts.append(await pics.at_size(got["out"][0], *size, 24))
        frame = pics.rgb(got["end"][0])
    return await pics.join(parts)


async def lips(w: Work) -> None:
    lines, take = w.params["lines"], w.files["take"]
    with pics.Room() as r:
        (r / "t").write_bytes(take)
        info = await pics.probe(r / "t")
    sec, area = info["sec"], 832 * 480 if w.vram < 40 else 1280 * 720
    size = pics.snap(info["w"], info["h"], 16, min(area, info["w"] * info["h"]))
    frames = max(5, math.ceil(sec * 25))
    w.part(0, 4, "Preparing the voices")
    small = await pics.at_size(take, *size, 25)
    # A speaker who is not in the picture moves no mouth: their line is only heard.
    shown = [x for x in lines if x.get("show", True)]
    names = list(dict.fromkeys(x["name"] for x in shown))
    boxes = await speakers(w, small, names) if len(names) == 2 else []
    who = {n: i for i, n in enumerate(names)} if boxes else dict.fromkeys(names, 0)
    sounds, together = await pics.tracks(
        [(who[x["name"]] if x.get("show", True) else -1, w.files[x["role"]], x.get("at")) for x in lines],
        frames / 25, 2 if boxes else 1,
    )  # fmt: skip
    masks = []
    for x0, x1 in boxes:
        m = Image.new("L", size, 0)
        m.paste(255, (x0, 0, x1, size[1]))
        masks.append(w.lay(m.convert("RGB")))
    detail = BEST and c.have("detail")
    w.part(4, 70 if detail else 96, "Matching the lips")
    flow = flows.talk(
        "The person speaks with natural movement of the lips, jaw and face. The camera, the light and the place stay the same.",
        w.lay(small, "mov"), *size, frames, [w.lay(s, "wav") for s in sounds], masks, seed_of(w),
    )  # fmt: skip
    made = (await w.run(flow))["out"][0]
    if detail:
        made = await sharpen(w, made, *pics.snap(info["w"], info["h"]), 25, 70, 97)
    w.part(97, 99, "Finishing the take")
    w.out["take.mp4"] = await pics.speak_over(made, take, together, sec)


async def speakers(w: Work, take: bytes, names: list[str]) -> list[tuple[int, int]]:
    """Which side of the picture belongs to whom. Empty when two people cannot be told apart."""
    if not c.have("aura"):
        return []
    shown = [array(pics.rgb(f)) for f in await pics.frames_of(take, 4)]
    handles = {x["name"]: x.get("who", "") for x in w.params["lines"]}
    known = {}
    for n in names:
        faces = [array(w.pic(r)) for r in w.files if handles[n] and r.startswith(f"face-{handles[n]}-")]
        known[n] = await think(EYES.learn, faces) if faces else np.zeros((0, 512))
    for frame in shown:
        at: dict[str, float] = {}
        if all(len(k) for k in known.values()):
            at = {n: float(f.points[:, 0].mean()) for n, (f, _) in (await think(EYES.match, frame, known)).items()}
        else:
            found = sorted(float(f.points[:, 0].mean()) for f in (await think(EYES.find, frame))[:2])
            at = dict(zip(names, found, strict=False))
        if len(at) == 2:
            wide, middle = frame.shape[1], round(sum(at.values()) / 2)
            return [(0, middle) if at[n] == min(at.values()) else (middle, wide) for n in names]
    return []


async def clip(w: Work) -> None:
    """Playground clips: up to 10 photos. The clip starts from the first. H3 keeps the others as references (up to 9).
    Wan starts from one picture only, so with more photos Qwen first makes the opening picture from all of them."""
    p = w.params
    p.setdefault("refs", [])
    p.setdefault("loras", [])
    p["refs"] = [r for r in p["refs"] if r["role"] in w.files]
    if w.model != "h3" and p["refs"]:
        w.part(0, 12, "Making the opening picture from your photos")
        w.files["first"] = pics.webp(await opening(w, p))
        p["refs"] = []
    await video(w)


async def opening(w: Work, p: dict) -> Image.Image:
    """One picture with what all the photos show, in the clip's shape. Qwen reads up to 3 pictures, so the first photo
    stays on its own and the others share two sheets."""
    first, others = w.pic("first"), [w.pic(r["role"]) for r in p["refs"]]
    half = (len(others) + 1) // 2
    sheets = [first] + [pics.side_by_side(g) for g in (others[:half], others[half:]) if g]
    size = pics.snap(p["width"], p["height"], 16, 1_048_576)
    ask = (
        f"{p['prompt']}\n"
        "The opening picture of a film shot. Picture 1 is the scene and the way it is framed. Put every person, "
        "thing and place shown in the other pictures into it, each exactly as shown: the same face, hair, clothes and "
        "body. Natural light, one consistent scene."
    )
    return await w.qwen(ask, sheets, size, seed_of(w), full=p.get("quality", "auto") != "medium")


# ---------- Checking and repairing ----------
async def known_people(w: Work, handles: list[str]) -> dict[str, list[np.ndarray]]:
    return {h: [array(w.pic(r)) for r in w.files if r.startswith(f"face-{h}-")] for h in handles}


async def check(w: Work) -> None:
    w.part(0, 98, "Comparing faces and place")
    faces = await known_people(w, w.params["people"])
    people = {h: await think(EYES.learn, p) for h, p in faces.items()}
    place = array(w.pic("place")) if w.params["place"] and "place" in w.files else None
    subjects, scores = w.many("subject-"), []
    for i, role in enumerate(subjects):
        data = w.files[role]
        shown = await pics.frames_of(data, 10) if pics.is_video(data) else [data]
        frames = [array(pics.rgb(f)) for f in shown]
        scores.append({
            "faces": await think(EYES.score, frames, people),
            "place": await think(EYES.place, frames, place) if place is not None else None,
        })  # fmt: skip
        w.tell((i + 1) / len(subjects))
    w.meta["scores"] = scores


async def repair(w: Work) -> None:
    if not c.have("swap"):
        raise Failed("Face repair is not installed on this server. Install HyperSwap, or try another seed.")
    take, handles = w.files["take"], w.params["people"]
    faces = await known_people(w, handles)
    people = {h: await think(EYES.learn, p) for h, p in faces.items()}
    identity = {h: await think(EYES.identity, p) for h, p in faces.items()}
    w.part(0, 45, "Repairing the face")
    with pics.Room() as r:
        (r / "t").write_bytes(take)
        info = await pics.probe(r / "t")
        size, total = (info["w"], info["h"]), max(1, round(info["sec"] * info["fps"]))

        def mend_take() -> int:
            sink, mended, last = pics.writer(r / "o.mov", *size, info["fps"]), 0, {}
            assert sink.stdin
            try:
                for i, frame in enumerate(pics.frames(r / "t", *size)):
                    for name, (face, score) in EYES.match(frame, people).items():
                        points, before = face.points, last.get(name)
                        # Small jumps of the found points would make the face tremble.
                        if before is not None and np.abs(points - before).mean() < 0.05 * face.width:
                            points = 0.6 * points + 0.4 * before
                        last[name] = points
                        if identity[name] is not None and score >= 0.15:
                            frame = EYES.mend(frame, points, identity[name])
                            mended += 1
                    sink.stdin.write(frame.tobytes())
                    if i % 8 == 0:
                        w.tell(i / total)
            finally:
                sink.stdin.close()
                sink.wait()
            return mended

        if not await think(mend_take):
            raise Failed("The face is too small or turned away in this take, so it cannot be repaired. Try another seed.")
        made = (r / "o.mov").read_bytes()
    w.marks.add(c.BY_ID["swap"].name)
    if BEST and c.have("detail"):
        made = await sharpen(w, made, *pics.snap(*size), info["fps"], 45, 97)
    w.part(97, 99, "Finishing the take")
    w.out["take.mp4"] = await pics.finish(made, info["sec"], take)


# ---------- Voices ----------
async def speak(w: Work) -> None:
    p = w.params
    w.part(5, 95, "Speaking the line")
    await w.comfy.free()
    sample = await pics.wav(w.files["sample"], 24000)
    w.out["line.wav"] = await helpers.speak(w.model, p["text"], p["lang"], p["feeling"], p["sampleText"], sample)
    with pics.Room() as r:
        (r / "l.wav").write_bytes(w.out["line.wav"])
        w.meta["sec"] = round((await pics.probe(r / "l.wav"))["sec"], 2)


# ---------- Reading ----------
async def ask(w: Work, prompt: str, pictures: list[Image.Image], longest: int) -> dict | list:
    """Asks the text model and expects JSON. Two tries, because models sometimes talk around it."""
    for n in range(2):
        got = (await w.run(flows.read(prompt, [w.lay(x) for x in pictures], longest, 11 + n)))["out"][0].decode()
        found = re.search(r"[\[{].*[\]}]", re.sub(r"<think>.*?</think>", "", got, flags=re.S), re.S)
        try:
            if found:
                return json.loads(found[0])
        except ValueError:
            pass
    raise Failed("The text model gave an answer that Xora cannot use. Try again.")


async def sort(w: Work) -> None:
    roles, groups, people = w.many("img-"), [], []
    idea = w.params.get("idea", "").strip()
    for i, role in enumerate(roles):
        w.part(98 * i / len(roles), 98 * (i + 1) / len(roles), f"Sorting image {i + 1} of {len(roles)}")
        im = w.pic(role)
        got = await ask(
            w,
            "This image was collected for a movie. Answer with JSON only: "
            '{"group": "person" | "clothes" | "place" | "still", "name": "2 to 4 words"}. '
            '"person": it shows one person, to be used as a character. "clothes": a piece of clothing or an accessory '
            'without a person. "place": a location, with nobody important in it. "still": a finished scene with people '
            "in a place. The name says what is seen, without guessing who a person is."
            + (f" The movie idea: {idea[:600]}" if idea else ""),
            [im], 120,
        )  # fmt: skip
        got = got if isinstance(got, dict) else {}
        group = got.get("group") if got.get("group") in ("person", "clothes", "place", "still") else "still"
        name = str(got.get("name", ""))[:40].strip()
        if group == "person":
            name = await same_name(im, people)
        groups.append({"role": role, "group": group, "name": name or f"{group.capitalize()} {i + 1}"})
    w.meta["groups"] = groups


async def same_name(im: Image.Image, people: list[np.ndarray]) -> str:
    """Pictures of one face get one name: Person 1, Person 2 …"""
    line = await think(EYES.learn, [array(im)]) if c.have("aura") else []
    if len(line):
        for n, known in enumerate(people):
            if len(known) and float((known @ line[0]).max()) > SAME:
                people[n] = np.concatenate([known, line])
                return f"Person {n + 1}"
    people.append(line if len(line) else np.zeros((0, 512)))
    return f"Person {len(people)}"


FRAMES = (
    "Extreme wide", "Wide", "Full body", "Medium wide", "Medium", "Medium close-up", "Close-up", "Extreme close-up",
    "Insert detail", "Two shot", "Group shot",
)  # fmt: skip
TYPES = (
    "Emotional", "Romantic", "Action", "Suspense", "Horror", "Comedy", "Drama", "Dialogue", "Chase", "Fight", "Dream",
    "Flashback", "Montage", "Establishing", "Reveal", "Musical",
)  # fmt: skip


async def script(w: Work) -> None:
    p, shots = w.params, []
    # Long texts are read scene by scene.
    pieces, piece = [], ""
    for block in re.split(r"\n\s*\n", p["text"].strip()):
        if len(piece) + len(block) > 3500 and piece:
            pieces.append(piece)
            piece = ""
        piece += block + "\n\n"
    pieces.append(piece)
    for i, text in enumerate(pieces):
        w.part(98 * i / len(pieces), 98 * (i + 1) / len(pieces), f"Reading part {i + 1} of {len(pieces)}")
        got = await ask(
            w,
            "Break this text into film shots. Answer with JSON only, a list of "
            '{"title": "3 to 6 words", "people": [names], "place": "name", "type": one type, "frame": one framing, '
            '"action": "what is seen, one or two sentences in English", "lines": [{"who": name, "text": "the exact words"}]}. '
            f"Types: {', '.join(TYPES)}. Framings: {', '.join(FRAMES)}. "
            f"Known people: {', '.join(p['people']) or 'none'}. Known places: {', '.join(p['places']) or 'none'}. "
            f"Dialogue stays in {p['lang']}, word for word. {p['note'].strip()}\n\nText:\n{text}",
            [], 6000,
        )  # fmt: skip
        for s in got if isinstance(got, list) else got.get("shots", []):
            if not isinstance(s, dict) or not str(s.get("title", "")).strip():
                continue
            lines = [x for x in s.get("lines") or [] if isinstance(x, dict) and str(x.get("text", "")).strip()]
            shots.append({
                "title": str(s["title"])[:80],
                "people": [str(n) for n in s.get("people") or []][:8],
                "place": str(s.get("place") or "")[:80],
                "type": s.get("type") if s.get("type") in TYPES else "Drama",
                "frame": s.get("frame") if s.get("frame") in FRAMES else "Medium",
                "action": str(s.get("action") or "")[:1000],
                "lines": [{"who": str(x.get("who", "")), "text": str(x["text"])} for x in lines],
            })  # fmt: skip
    if not shots:
        raise Failed("No shots were found in this text.")
    w.meta["shots"] = shots[:100]


KINDS: dict[str, Callable[[Work], Awaitable[None]]] = {
    "cards": cards, "edit": edit, "figure": figure, "look": look, "item": item, "hair": hair, "views": views, "set3d": set3d,
    "train": train.run, "speak": speak, "still": still, "video": video, "lips": lips, "check": check, "repair": repair,
    "image": image, "clip": clip, "sort": sort, "script": script,
}  # fmt: skip
