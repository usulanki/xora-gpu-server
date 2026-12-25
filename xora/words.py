"""The words the picture and video models receive."""

# Styles where the result should pass for a photograph. Only these get realism add-ons and face repair.
REAL = ("Very realistic", "Realistic", "Natural", "Cinematic")
LOOKS = {
    "Very realistic": "A real photograph taken with a full-frame camera and an 85 mm lens: healthy skin with its own "
    "fine, natural texture and colour, separate strands of hair, crisp focus, no retouching.",
    "Realistic": "A realistic photograph with natural skin texture, true colours and believable light.",
    "Natural": "A natural, unposed photograph in soft daylight, plain colours, no retouching.",
    "Cinematic": "A still from a feature film: motivated soft light, gentle contrast, shallow depth of field, fine grain, "
    "real skin texture.",
    "Animated": "A frame of a high-quality animated feature film with clean shapes and expressive features.",
    "Anime": "A frame of an anime film with clean line art and painted shading.",
    "Stylised 3D": "A frame of a stylised 3D animated film with soft materials and rounded shapes.",
    "Graphic novel": "A graphic novel panel with inked lines and flat, considered colours.",
}
CARD = "Plain light grey studio background, soft even light, one person only, no text."

# Every face picture is framed the same: a little air above the hair, down to mid-chest, just above the nipple line.
FACE = (
    "A head-and-chest portrait framed from a little above the top of the hair down to mid-chest, cut just above the "
    "nipple line, with the whole head, the neck, both shoulders and the upper chest in the picture, the face not "
    "filling the frame"
)
# Close-ups magnify the skin: every pore reads as harsh, and skin without any texture as wax. This asks for the middle.
SOFT = (
    "Close-up in soft, even daylight, in crisp focus: healthy, real skin with a fine natural texture, small changes of "
    "tone and fine facial hair, no enlarged pores, no blemishes, no skin smoothing, no haze or glow"
)
# What a realistic picture stays away from, for the models that listen to it: low quality, bent limbs and fingers, too
# much colour, the look of wax, faces without detail, skin that is too smooth, the look of AI. Qwen's own list.
AVOID = (
    "低分辨率，低画质，肢体畸形，手指畸形，画面过饱和，蜡像感，人脸无细节，过度光滑，塑料感皮肤，磨皮，柔光朦胧，画面具有AI感"
)
# Every body picture stands the same way, whatever the pose in the photos: straight, like a fitting or a lineup.
STAND = (
    "standing straight and upright in a neutral stance: the weight even on both feet, the feet flat on the floor about "
    "hip-width apart, the legs straight, the back straight, the shoulders and hips level, the head level, the arms "
    "hanging straight down, relaxed at the sides; no leaning, no tilt, no hand on the hip, no crossed legs, no posing"
)
BODY = f"The whole body from head to feet, {STAND}, the feet in the picture"
# Picture models make people slimmer with every redraw. Each body picture says plainly that the shape stays.
SHAPE = (
    "Keep the body shape exactly as it is: the same weight and build, the same width of the shoulders, chest, "
    "waist, belly, hips, thighs and arms in proportion to the height. Do not make the person thinner, slimmer, "
    "taller, longer-legged or more muscular."
)
# Body photos show the body only, from the neck down, often with no head at all. The head comes from the face.
BODY_ONLY = (
    "Make a character reference picture of one whole person. Image 1 shows the body: take only the body from the neck "
    "down from it, exactly: the build, proportions, skin, clothes and shoes. It may show no head. Image 2 is the face: "
    "take the head, face, hair and skin tone only from it. Join them naturally, with a head in proportion to the body. "
    f"Whatever the pose in image 1, the person is {STAND}. {SHAPE} "
)
BODY_SIDE = (
    "Image 1 shows this side of the body, from the neck down, perhaps without a head. Image 2 is the whole person, "
    "image 3 the face. Draw the whole person from head to feet, turned to the same side as in image 1 but "
    f"{STAND}, with the body, clothes and shoes of image 1 and the head, face and hair of images 2 and 3. {SHAPE}"
)
# The cover picture of a character: an editorial portrait. Image 1 is the face, image 2 the front body.
COVER = (
    "An editorial magazine cover portrait of the person in image 1, from the head down to the middle of the torso, "
    "wearing only {wearing} on the upper body, clean and well fitted, {jewellery}. Their own face, hair and skin tone "
    "exactly as in image 1, with the body shape of image 2. A three-quarter pose: the shoulders and body turned "
    "three-quarters towards the left edge of the picture, the face turned back towards the camera, the eyes looking "
    "straight into the lens, a gentle, natural closed-mouth smile, arms relaxed at the sides and out of the frame. A "
    "smooth warm gradient studio backdrop from peach to dusty rose, softly blurred. Soft beauty light from the front "
    "and one side, healthy, real skin with a fine natural texture, separate strands of hair, the face in crisp focus."
)
COVER_JEWELLERY = {
    False: "with no jewellery and no accessories",
    True: "with exactly the jewellery and accessories worn in image 1",
}
# Card pictures carry no jewellery or accessories from the photos: a character is dressed in them later, on purpose.
BARE = (
    "No jewellery and no accessories at all: no earrings, necklace, neck piece, choker, nose ring or stud, rings, "
    "bracelets, bangles, watch, hair pins or clips, and no glasses, even where the photos show them."
)
ONLY_CHOSEN = (
    "No jewellery or accessories from the photos: no earrings, necklace, neck piece, nose ring, rings, bangles, watch "
    "or glasses, only the accessories that are put on from their own pictures."
)
TAKE_OFF = (
    "Take every piece of jewellery and every accessory off the person in image 1: earrings, necklace, neck piece, "
    "choker, nose ring or stud, rings, bracelets, bangles, watch, hair pins or clips and glasses. Where they were, "
    "show the bare ears, neck, skin and hair as they naturally are. Everything else stays exactly as in image 1: the "
    "face, expression, hair, skin, clothes, pose, framing, light and background."
)
COVER_TOPS = {
    "woman": "a plain white ribbed sleeveless tank top with a scoop neckline and wide shoulder straps",
    "other": "a plain white short-sleeved crew-neck cotton T-shirt",
}


def cover_top(p: dict) -> str:
    """The top of the cover picture: by gender, from Xora, or from the words about the person for older jobs."""
    gender = str(p.get("gender") or "").lower() or ("woman" if " woman" in f" {p.get('about', '').lower()}" else "")
    return COVER_TOPS["woman" if gender == "woman" else "other"]


# What a character wears where no shop piece covers that part of the body. The clothes of the photos never stay.
PLAIN_TOP = "a plain white short-sleeved crew-neck cotton T-shirt"
PLAIN_BOTTOM = "black denim shorts"
# Which parts of the body a shop piece covers. Inner wear that is chosen is what shows where nothing goes over it.
COVERS_UPPER = ("Inner", "One-piece", "Top")
COVERS_LOWER = ("Inner", "One-piece", "Bottom")


def plain_fill(layers: set[str]) -> list[str]:
    """The plain pieces a character wears because the chosen shop pieces leave that part of the body bare."""
    return [x for x, cover in ((PLAIN_TOP, COVERS_UPPER), (PLAIN_BOTTOM, COVERS_LOWER)) if not layers & set(cover)]


# The same, when the card wears clothes from the shop: only the turn and the build come from the photo.
BODY_DRESSED = (
    "Image 1 shows this side of the body, from the neck down, perhaps without a head. Image 2 is the whole person in "
    "their outfit, image 3 the face. Draw the whole person from head to feet, turned to the same side as in image 1 "
    f"but {STAND}, with the build of image 1, wearing exactly the {{worn}} of image 2, not those of image 1, and the "
    f"head, face and hair of images 2 and 3. {SHAPE}"
)
VIEWS = {
    "f1": f"{FACE}, facing the camera straight on, neutral expression",
    "f2": f"{FACE}, head and shoulders turned three-quarters towards the left edge of the picture, neutral expression",
    "f8": f"{FACE}, head and shoulders turned three-quarters towards the right edge of the picture, neutral expression",
    "f3": f"{FACE}, exact side profile, looking towards the left edge of the picture",
    "f4": f"{FACE}, exact side profile, looking towards the right edge of the picture",
    "f5": f"{FACE}, facing the camera with the chin raised, looking up",
    "f6": f"{FACE}, facing the camera with the chin lowered, looking down",
    "f7": f"{FACE}, seen from directly behind, only the back of the head and the hair",
    "b1": f"{BODY}, facing the camera straight on",
    "b2": f"{BODY}, turned three-quarters towards the left edge of the picture",
    "b3": f"{BODY}, exact side view, facing the left edge of the picture",
    "b4": f"{BODY}, seen from directly behind",
    "b5": f"{BODY}, exact side view, facing the right edge of the picture",
    "x1": f"{FACE}, facing the camera, calm and neutral expression",
    "x2": f"{FACE}, facing the camera with a warm, natural smile",
    "x3": f"{FACE}, facing the camera with a serious, determined expression",
    "x4": f"{FACE}, facing the camera with a worried, tense expression",
    "d1": f"Close-up of one eye with the eyebrow, clear iris and lashes. {SOFT}",
    "d2": f"Close-up of the hair and hairline from the front. {SOFT}",
    "d3": f"Close-up of the lips and chin. {SOFT}",
    "d4": f"Close-up of the cheek and nose. {SOFT}",
}
# What each expression does to the face, said plainly: "a smile" alone often came back as the neutral front face.
MOODS = {
    "x1": "a calm, relaxed, neutral expression: mouth gently closed, soft and steady eyes, relaxed brows",
    "x2": (
        "a big, warm, genuine smile: the mouth open in a wide smile that shows the upper teeth, the cheeks lifted, the "
        "eyes narrowed and crinkled at the corners"
    ),
    "x3": (
        "a serious, determined expression: the brows drawn down and together, the eyes focused and intense, the lips "
        "pressed firmly together, the jaw set"
    ),
    "x4": (
        "a worried, tense expression: the inner ends of the brows raised and pinched together, the forehead creased, "
        "the eyes wide and anxious, the lips slightly parted and tight"
    ),
}
# Pictures in which the face can be compared with the front face.
FACES = ("f1", "f2", "f8", "f5", "f6", "x1", "x2", "x3", "x4")
SIDES = ("f3", "f4")

AZIMUTH = (
    "front view", "front-right quarter view", "right side view", "back-right quarter view",
    "back view", "back-left quarter view", "left side view", "front-left quarter view",
)  # fmt: skip
HEIGHT = ("low-angle shot", "eye-level shot", "elevated shot", "high-angle shot")
DISTANCE = ("close-up", "medium shot", "wide shot")
# Said for every picture of a place: close-ups otherwise come with a soft background, and far things in a haze.
CLEAR = "Everything in sharp focus from the front to the far distance, crisp fine detail, clear air, full contrast."
TIMES = {
    "Dawn": "early dawn: low, soft pink and pale blue light, long faint shadows, clear air",
    "Dusk": "dusk: the last warm orange light low on the horizon, deep blue sky above, lamps just switched on",
    "Night": "night: dark sky, moonlight and the practical lamps of the place, deep shadows, still readable",
}
# Which piece goes on first, and how it is worn.
WEAR = {
    "Inner": (0, "under everything else"),
    "Bottom": (1, "from the waist down"),
    "One-piece": (1, "over the whole body, instead of the top and bottom worn now"),
    "Top": (2, "over the upper body, instead of the top worn now"),
    "Outer": (3, "open over the clothes worn now"),
    "Footwear": (4, "on the feet, instead of the shoes worn now"),
    "Accessories": (5, "in the usual place, together with everything worn now"),
}


def style(name: str) -> str:
    return LOOKS.get(name, LOOKS["Cinematic"])


def avoid(name: str) -> str:
    """The words a picture in this style stays away from. Drawn styles may be as smooth as they like."""
    return AVOID if name in REAL else " "


def style_in(prompt: str) -> str:
    """The style named in a prompt that Xora wrote ("Cinematic look.")."""
    return next((s for s in sorted(LOOKS, key=len, reverse=True) if f"{s} look" in prompt), "Cinematic")


def person(p: dict) -> str:
    said = [p.get("about", "").strip(), p.get("note", "").strip()]
    return " ".join(f"{s.rstrip('.')}." for s in said if s)


def view(prompt: str) -> str:
    """d2h1r0 → the words the angles add-on was trained with."""
    return f"<sks> {AZIMUTH[int(prompt[1])]} {HEIGHT[int(prompt[3])]} {DISTANCE[int(prompt[5])]}"


def legend(refs: list[dict], loras: list[dict]) -> str:
    """Says what every reference picture shows, in the order they are given to the model."""
    says = {
        "place": "shows the location, {}. Keep its buildings, objects, colours and light",
        "body": "shows the body, height and clothes of {}",
        "face": "shows the face of {}. Keep this exact face",
        "item": "shows {}",
        "picture": "is a reference picture, {}",
    }
    out = [f"Image {i + 1} {says[r['what']].format(r['name'] or 'as given')}." for i, r in enumerate(refs)]
    handles = {r["role"].rsplit("-", 1)[0]: r["name"] for r in refs if r["what"] in ("face", "body")}
    for x in loras:
        handle = x["name"].removeprefix("xora_")
        out.append(f"{handles.get(handle, 'The place' if x['weight'] < 1 else handle)} is {x['name']}.")
    return " ".join(out)


def extend(wish: str) -> str:
    """For a picture that is extended beyond its edges: the middle stays, the blurred border becomes more of the scene."""
    more = f" In the new parts: {wish.strip()}" if wish.strip() else ""
    return (
        "Zoom out and extend this photograph beyond its edges. The sharp picture in the middle stays exactly as it is: "
        "the same people, place, camera angle, lens, height and perspective, the same light and colours. Replace the "
        "blurred border with more of the same scene, continuing every line, surface, shadow and object naturally out "
        "to the new edges, as if the camera had always seen this much. Keep every character consistent: where a "
        "person reaches past the old edge, continue the same body, clothes and pose, and anyone new matches the "
        "scene. Never change a face. No frame, no border, no blur, no seams, no repeated objects or people." + more
    )
