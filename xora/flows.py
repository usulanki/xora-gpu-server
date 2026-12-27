"""The ComfyUI workflows. Settings come from the official templates of each model."""

from . import catalog as c
from .catalog import File
from .comfy import Flow, Out

# Wan was trained with this Chinese list of things to avoid. It belongs to the model.
WAN_AVOID = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
    "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
    "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走，蜡像感，过度光滑的皮肤，塑料感皮肤"
)


def unet(g: Flow, file: File) -> Out:
    return g("UNETLoader", unet_name=file.name, weight_dtype="default")


def text(g: Flow, file: File, kind: str) -> Out:
    return g("CLIPLoader", clip_name=file.name, type=kind, device="default")


def vae(g: Flow, file: File) -> Out:
    return g("VAELoader", vae_name=file.name)


def lora(g: Flow, model: Out, name: str, weight: float = 1.0) -> Out:
    return g("LoraLoaderModelOnly", model=model, lora_name=name, strength_model=weight)


def picture(g: Flow, name: str) -> Out:
    return g("LoadImage", image=name)


def near(g: Flow, image: Out, megapixels: float, step: int = 16) -> Out:
    return g(
        "ImageScaleToTotalPixels", image=image, upscale_method="lanczos", megapixels=megapixels, resolution_steps=step
    )


# ---------- FLUX.2 klein ----------
def klein(
    prompt: str, refs: list[str], width: int, height: int, seed: int, loras: list[tuple[str, float]] | None = None
) -> Flow:
    """A still from words, reference pictures and trained files. Four steps, as this model was made for."""
    g = Flow()
    file, reader, _ = c.klein()
    model, clip, v = unet(g, file), text(g, reader, "flux2"), vae(g, c.KLEIN_VAE)
    for name, weight in loras or []:
        model = lora(g, model, name, weight)
    yes = g("CLIPTextEncode", clip=clip, text=prompt)
    no = g("ConditioningZeroOut", conditioning=yes)
    for i, r in enumerate(refs):
        # The first pictures matter most, so they get the most room.
        seen = g("VAEEncode", pixels=near(g, picture(g, r), 1.0 if i < 2 else 0.6), vae=v)
        yes = g("ReferenceLatent", conditioning=yes, latent=seen)
        no = g("ReferenceLatent", conditioning=no, latent=seen)
    made = g(
        "SamplerCustomAdvanced",
        noise=g("RandomNoise", noise_seed=seed),
        guider=g("CFGGuider", model=model, positive=yes, negative=no, cfg=1.0),
        sampler=g("KSamplerSelect", sampler_name="euler"),
        sigmas=g("Flux2Scheduler", steps=4, width=width, height=height),
        latent_image=g("EmptyFlux2LatentImage", width=width, height=height, batch_size=1),
    )
    g.pictures("out", g("VAEDecode", samples=made, vae=v))
    return g


# ---------- Qwen-Image-Edit ----------
def qwen(
    prompt: str, refs: list[str], width: int, height: int, seed: int, full: bool = False, angle: bool = False,
    steps: int = 40, loras: list[tuple[str, float]] | None = None, fine: bool = False,
    avoid: str = " ",
) -> Flow:  # fmt: skip
    """Edits up to three pictures into one. `full` takes `steps` (40, or 25 for "average"), otherwise 8 with the fast add-on.
    `loras`: community add-ons, laid on the model first, under the fast and angle add-ons. With `angle`, `fine` draws
    in 8 steps with the 8-step add-on instead of 4: sharper camera positions of a place, a little slower. `avoid`: what
    the picture stays away from; only `full` listens to it."""
    g = Flow()
    model, clip, v = unet(g, c.QWEN), text(g, c.QWEN_TEXT, "qwen_image"), vae(g, c.QWEN_VAE)
    for name, weight in loras or []:
        model = lora(g, model, name, weight)
    quick = angle and not fine
    steps, cfg = (steps, 4.0) if full else (4, 1.0) if quick else (8, 1.0)
    if angle:
        model = lora(g, model, c.ANGLES.name, 0.9)
    if not full:
        model = lora(g, model, (c.QWEN_FAST4 if quick else c.QWEN_FAST).name)
    model = g("CFGNorm", model=g("ModelSamplingAuraFlow", model=model, shift=3.1), strength=1.0)
    images = {f"image{i + 1}": near(g, picture(g, r), 1.0) for i, r in enumerate(refs[:3])}

    def read(words: str) -> Out:
        return g(
            "FluxKontextMultiReferenceLatentMethod",
            conditioning=g("TextEncodeQwenImageEditPlus", images, clip=clip, vae=v, prompt=words),
            reference_latents_method="index_timestep_zero",
        )

    made = g(
        "KSampler", model=model, seed=seed, steps=steps, cfg=cfg, sampler_name="euler", scheduler="simple",
        positive=read(prompt), negative=read(avoid if full else " "), denoise=1.0,
        latent_image=g("EmptySD3LatentImage", width=width, height=height, batch_size=1),
    )  # fmt: skip
    g.pictures("out", g("VAEDecode", samples=made, vae=v))
    return g


# ---------- Qwen-Image-2.1 Turbo ----------
def qwen21(prompt: str, refs: list[str], width: int, height: int, seed: int) -> Flow:
    """Edits up to ten pictures into one, in 8 steps. As the official Turbo template, with the size set by Xora.
    `width` and `height` must be multiples of 32. Pictures are named <image1>, <image2> … in the prompt."""
    g = Flow()
    model = g("QwenImage21Cache", model=unet(g, c.QWEN21), device="auto", dtype="default")
    clip, v = text(g, c.QWEN21_TEXT, "qwen_image"), vae(g, c.QWEN21_VAE)
    images = {f"images.image_{i + 1}": picture(g, r) for i, r in enumerate(refs[:10])}
    # The reference pictures are brought near 1024 × 1024 pixels, keeping their shape.
    said = g("TextEncodeQwenImage21", images, clip=clip, vae=v, prompt=prompt, negative_prompt="", resolution=1024)
    made = g(
        "SamplerCustomAdvanced",
        noise=g("RandomNoise", noise_seed=seed),
        guider=g("CFGGuider", model=model, positive=said[0], negative=said[1], cfg=1.0),
        sampler=g("KSamplerSelect", sampler_name="euler"),
        sigmas=g("ManualSigmas", sigmas=c.QWEN21_SIGMAS),
        latent_image=g("EmptyLatentImage", width=width, height=height, batch_size=1),
    )
    g.pictures("out", g("VAEDecode", samples=made, vae=v))
    return g


def relight(name: str, light_from: str, width: int, height: int, seed: int) -> Flow:
    """Keeps the picture and gives it the light of another one."""
    g = Flow()
    clip, v = text(g, c.QWEN_TEXT, "qwen_image"), vae(g, c.QWEN_VAE)
    model = lora(g, unet(g, c.LIGHT), c.LIGHT_MOVE.name)
    model = g("CFGNorm", model=g("ModelSamplingAuraFlow", model=model, shift=3.1), strength=1.0)
    images = {"image1": near(g, picture(g, name), 1.0), "image3": near(g, picture(g, light_from), 1.0)}

    def read(words: str) -> Out:
        return g("TextEncodeQwenImageEditPlus", images, clip=clip, vae=v, prompt=words)

    made = g(
        "KSampler", model=model, seed=seed, steps=20, cfg=4.0, sampler_name="euler", scheduler="simple",
        positive=read(
            "Match the light in image 1 to the light in image 3: the same direction, colour, softness and shadows. "
            "Keep every person, face, pose, piece of clothing and the framing of image 1 exactly as they are."
        ),
        negative=read(""), denoise=1.0,
        latent_image=g("EmptySD3LatentImage", width=width, height=height, batch_size=1),
    )  # fmt: skip
    g.pictures("out", g("VAEDecode", samples=made, vae=v))
    return g


# ---------- SeedVR2 ----------
def _detail(g: Flow, images: Out, width: int, height: int, seed: int, file: File) -> Out:
    v, model = vae(g, c.DETAIL_VAE), unet(g, file)
    big = g(
        "ResizeImageMaskNode",
        {"resize_type": "scale dimensions", "resize_type.width": width, "resize_type.height": height,
         "resize_type.crop": "center"},
        input=images, scale_method="lanczos",
    )  # fmt: skip
    seen = g("VAEEncode", pixels=g("SeedVR2Preprocess", resized_images=big), vae=v)
    chunks = g("SeedVR2TemporalChunk", latent=seen, temporal_overlap=2, chunking_mode="auto")
    hints = g("SeedVR2Conditioning", model=model, vae_conditioning=chunks)
    made = g(
        "KSampler", model=model, seed=seed, steps=1, cfg=1.0, sampler_name="euler", scheduler="simple",
        positive=hints, negative=hints[1], latent_image=chunks, denoise=1.0,
    )  # fmt: skip
    whole = g("SeedVR2TemporalMerge", latents=made, temporal_overlap=chunks[1])
    return g(
        "SeedVR2PostProcessing",
        images=g("VAEDecode", samples=whole, vae=v), original_resized_images=big, color_correction_method="lab",
    )  # fmt: skip


def detail_picture(name: str, width: int, height: int, seed: int) -> Flow:
    g = Flow()
    g.pictures("out", _detail(g, picture(g, name), width, height, seed, c.DETAIL))
    return g


def detail_movie(name: str, width: int, height: int, fps: float, seed: int, big_card: bool) -> Flow:
    g = Flow()
    parts = g("GetVideoComponents", video=g("LoadVideo", file=name))
    g.movie("out", _detail(g, parts, width, height, seed, c.DETAIL if big_card else c.DETAIL_SMALL), fps)
    return g


# ---------- MiniMax H3 ----------
def h3_frames(sec: float) -> int:
    """H3 makes 5, 22, 39 … frames: the next count that covers the shot."""
    n = max(5, round(sec * 24))
    return n + (5 - n % 17) % 17


def h3_share(longs: list[float]) -> list[int]:
    """How many frames of each part of a long shot are kept. H3 makes more than a part asked for: kept, they would make
    every later moment and word come late. A later part counts one more, since it opens with the last frame before it."""
    ends = [round(sum(longs[: i + 1]) * 24) for i in range(len(longs))]
    return [e - (ends[i - 1] - 1 if i else 0) for i, e in enumerate(ends)]


def h3(
    prompt: str, width: int, height: int, sec: float, seed: int, first: str | None, last: str | None,
    refs: list[str], voices: list[str], loras: list[tuple[str, float]], sound: bool, fast: bool = False,
    end: int = 0,
) -> Flow:  # fmt: skip
    """Video with sound. With reference pictures it uses the reference model and pins the approved still to frame 0.
    With `end` frame number `end` comes out too, as "end": the last one kept, where the next part starts."""
    g = Flow()
    by_refs = bool(refs or voices)
    model = unet(g, c.H3_REFS if by_refs else c.H3_FIRST)
    clip, v, ear = text(g, c.H3_TEXT, "minimax"), vae(g, c.H3_VAE), vae(g, c.H3_SOUND)
    for name, weight in loras:
        model = lora(g, model, name, weight)
    if fast:
        model = lora(g, model, (c.H3_REFS_FAST if by_refs else c.H3_FIRST_FAST).name)
    size = {"width": width, "height": height, "length": h3_frames(sec)}
    if by_refs:
        more = {f"ref_images.ref_image_{i}": picture(g, r) for i, r in enumerate(refs[:9])}
        more |= {f"ref_audios.ref_audio_{i}": g("LoadAudio", audio=a) for i, a in enumerate(voices[:3])}
        start = g(
            "MiniMaxH3ReferenceToVideo", more, clip=clip, vae=v, audio_vae=ear, prompt=prompt,
            # The pictures come at the size they should have: "match" would shrink a whole sheet to one video frame.
            ref_image_size="max", **size,
        )  # fmt: skip
        hints, latent = start, start[1]
        for name, frame in ((first, 0), (last, -1)):
            if name:
                fitted = g(
                    "ImageScale", image=picture(g, name), upscale_method="lanczos", width=width, height=height,
                    crop="center",
                )  # fmt: skip
                hints = g("MiniMaxH3AddGuide", positive=hints, latent=latent, frame_idx=frame, vae=v, image=fitted)
    else:
        start = g(
            "MiniMaxH3ImageToVideo", clip=clip, vae=v, prompt=prompt,
            first_frame=picture(g, first) if first else None, last_frame=picture(g, last) if last else None, **size,
        )  # fmt: skip
        hints, latent = start, start[1]
    made = g(
        "SamplerCustomAdvanced",
        noise=g("RandomNoise", noise_seed=seed),
        guider=g("BasicGuider", model=model, conditioning=hints),
        sampler=g("KSamplerSelect", sampler_name="res_multistep"),
        sigmas=g("BasicScheduler", model=model, scheduler="simple", steps=8 if fast else 20, denoise=1.0),
        latent_image=latent,
    )
    heard = g("VAEDecodeAudio", samples=made, vae=ear) if sound else None
    seen = g("VAEDecode", samples=made, vae=v)
    g.movie("out", seen, 24, heard)
    if first:
        # What became of the frame it started from: Xora compares the two, so the colours do not drift.
        g.pictures("start", g("ImageFromBatch", image=seen, batch_index=0, length=1))
    if end:
        g.pictures("end", g("ImageFromBatch", image=seen, batch_index=min(end, size["length"]) - 1, length=1))
    return g


# ---------- Wan 2.2 ----------
def wan(
    prompt: str, width: int, height: int, sec: float, seed: int, first: str, last: str | None,
    loras: list[tuple[str, str, float]], big: bool, fast: bool = False,
) -> Flow:  # fmt: skip
    """Silent video at 16 fps from one model for the big moves and one for the detail, smoothed to 48 fps."""
    g = Flow()
    clip, v = text(g, c.WAN_TEXT, "wan"), vae(g, c.WAN_VAE)
    frames = round(sec * 16 / 4) * 4 + 1
    shift, cfg = (8.0, 4.0) if last else (5.0, 3.5)
    models = []
    for part, file in enumerate(c.WAN_FULL if big else c.WAN):
        m = unet(g, file)
        if fast:
            m = lora(g, m, c.WAN_FAST[part].name)
        for *files, weight in loras:
            m = lora(g, m, files[part], weight)
        models.append(g("ModelSamplingSD3", model=m, shift=5.0 if fast else shift))
    words = {
        "positive": g("CLIPTextEncode", clip=clip, text=prompt),
        "negative": g("CLIPTextEncode", clip=clip, text=WAN_AVOID),
    }
    size = {"vae": v, "width": width, "height": height, "length": frames, "batch_size": 1}
    if last:
        start = g("WanFirstLastFrameToVideo", start_image=picture(g, first), end_image=picture(g, last), **words, **size)
    else:
        start = g("WanImageToVideo", start_image=picture(g, first), **words, **size)
    steps, half, cfg = (4, 2, 1.0) if fast else (20, 10, cfg)
    both = {"steps": steps, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple",
            "positive": start, "negative": start[1]}  # fmt: skip
    rough = g(
        "KSamplerAdvanced", model=models[0], add_noise="enable", noise_seed=seed, latent_image=start[2],
        start_at_step=0, end_at_step=half, return_with_leftover_noise="enable", **both,
    )  # fmt: skip
    fine = g(
        "KSamplerAdvanced", model=models[1], add_noise="disable", noise_seed=0, latent_image=rough,
        start_at_step=half, end_at_step=10000, return_with_leftover_noise="disable", **both,
    )  # fmt: skip
    made = g("VAEDecode", samples=fine, vae=v)
    between = g("FrameInterpolationModelLoader", model_name=c.SMOOTH.name)
    smooth = g("FrameInterpolate", images=made, multiplier=3, interp_model=between)
    g.movie("out", smooth, 48)
    # The last real frame, for the next pass of a longer shot.
    g.pictures("end", g("ImageFromBatch", image=made, batch_index=frames - 1, length=1))
    return g


# ---------- InfiniteTalk ----------
TALK_CHUNK, TALK_KEEP = 81, 9


def talk(
    prompt: str, take: str, width: int, height: int, frames: int, voices: list[str], masks: list[str], seed: int
) -> Flow:
    """New lips for a take, at 25 fps. Every part starts from the frame of the take at that moment."""
    g = Flow()
    clip, v = text(g, c.WAN_TEXT, "wan"), vae(g, c.WAN_VAE)
    model = lora(g, unet(g, c.TALK), c.TALK_FAST.name)
    two = len(voices) == 2
    patch = g("ModelPatchLoader", name=(c.TALK_TWO if two else c.TALK_ONE).name)
    ear = g("AudioEncoderLoader", audio_encoder_name=c.TALK_EAR.name)
    heard = [g("AudioEncoderEncode", audio_encoder=ear, audio=g("LoadAudio", audio=a)) for a in voices]
    source = g("GetVideoComponents", video=g("LoadVideo", file=take))
    yes = g("CLIPTextEncode", clip=clip, text=prompt)
    no = g("ConditioningZeroOut", conditioning=yes)
    mode: dict = {"mode": "single_speaker"}
    if two:
        seen = [g("ImageToMask", image=picture(g, m), channel="red") for m in masks]
        mode = {
            "mode": "two_speakers", "mode.audio_encoder_output_2": heard[1],
            "mode.mask_1": seen[0], "mode.mask_2": seen[1],
        }  # fmt: skip
    all_frames: Out | None = None
    have = 0
    while have < frames:
        start = max(0, have - TALK_KEEP)
        step = g(
            "WanInfiniteTalkToVideo", mode, model=model, model_patch=patch, positive=yes, negative=no, vae=v,
            width=width, height=height, length=TALK_CHUNK, audio_encoder_output_1=heard[0],
            motion_frame_count=TALK_KEEP, audio_scale=1.0,
            start_image=g("ImageFromBatch", image=source, batch_index=start, length=1),
            previous_frames=all_frames,
        )  # fmt: skip
        made = g(
            "SamplerCustomAdvanced",
            noise=g("RandomNoise", noise_seed=seed + have),
            guider=g("CFGGuider", model=step, positive=step[1], negative=step[2], cfg=1.0),
            sampler=g("KSamplerSelect", sampler_name="euler"),
            sigmas=g("BasicScheduler", model=step, scheduler="normal", steps=6, denoise=1.0),
            latent_image=step[3],
        )
        new = g("VAEDecode", samples=made, vae=v)
        if all_frames is None:
            all_frames, have = new, TALK_CHUNK
        else:
            fresh = g("ImageFromBatch", image=new, batch_index=TALK_KEEP, length=TALK_CHUNK - TALK_KEEP)
            all_frames = g("BatchImagesNode", {"images.image0": all_frames, "images.image1": fresh})
            have += TALK_CHUNK - TALK_KEEP
    assert all_frames
    g.movie("out", g("ImageFromBatch", image=all_frames, batch_index=0, length=frames), 25)
    return g


# ---------- Cutting out, 3D ----------
def cutout(name: str) -> Flow:
    """Takes the background away."""
    g = Flow()
    image = picture(g, name)
    mask = g(
        "RemoveBackground", image=image, resolution=1024,
        bg_removal_model=g("LoadBackgroundRemovalModel", bg_removal_name=c.CUTOUT.name),
    )  # fmt: skip
    g.pictures("out", g("MaskToImage", mask=mask))
    return g


def figure(name: str, seed: int, faces: int = 120_000, sides: dict[str, str] | None = None) -> Flow:
    """A 3D figure with its own surface from one full-body picture. Y is up, the front faces +Z.
    With `sides` (left, back, right) it is built from all of them by a model made for that. Those pictures and the front
    then come from `pics.rig`: on black, square, everything in the same size."""
    g = Flow()
    image = picture(g, name)
    form, paint = vae(g, c.SHAPE_VAE), vae(g, c.SHAPE_PAINT)
    if sides:
        model = unet(g, c.VIEWS4)
        seen = g(
            "Pixal3DMultiViewConditioning", {"front": image, **{k: picture(g, v) for k, v in sides.items()}}, fov=20.0,
            clip_vision_model=g("CLIPVisionLoader", clip_name=c.VIEWS4_EYE.name),
        )  # fmt: skip
    else:
        mask = g(
            "RemoveBackground", image=image, resolution=1024,
            bg_removal_model=g("LoadBackgroundRemovalModel", bg_removal_name=c.CUTOUT.name),
        )  # fmt: skip
        ready = g(
            "ImageCropToMask", images=image, masks=mask, width=1024, height=1024, pad_factor=1.1, grow_mask=0,
            background="#000000",
        )  # fmt: skip
        model = unet(g, c.SHAPE)
        seen = g("Trellis2Conditioning", image=ready, clip_vision_model=g("CLIPVisionLoader", clip_name=c.SHAPE_EYE.name))

    def sample(m: Out, yes: Out, no: Out, latent: Out, s: int, steps: int, cfg: float, scheduler: str) -> Out:
        return g(
            "KSampler", model=m, seed=s, steps=steps, cfg=cfg, sampler_name="euler", scheduler=scheduler,
            positive=yes, negative=no, latent_image=latent, denoise=1.0,
        )  # fmt: skip

    def guided(until: float, keep: float) -> Out:
        return g(
            "RescaleCFG", model=g("CFGOverride", model=model, cfg=1.0, start_percent=until, end_percent=1.0),
            multiplier=keep,
        )  # fmt: skip

    first = sample(
        g("ModelSamplingSD3", model=guided(0.667, 0.7), shift=5.0), seen, seen[1],
        g("EmptyTrellis2LatentStructure", batch_size=1), seed, 12, 7.5, "normal",
    )  # fmt: skip
    blocks = g("VaeDecodeStructureTrellis2", samples=first, vae=form, resolution="32")
    shape = g("Trellis2ShapeStage", positive=seen, negative=seen[1], voxel=blocks)
    fine = guided(0.769, 0.5)
    rough = sample(fine, shape, shape[1], shape[2], seed + 1, 20, 7.5, "normal")
    up = g(
        "Trellis2UpsampleStage", positive=shape, negative=shape[1], shape_latent=rough, vae=form,
        target_resolution=1536,
    )  # fmt: skip
    form_latent = sample(fine, up, up[1], up[2], seed + 1, 12, 7.5, "simple")
    body = g("VaeDecodeShapeTrellis", samples=form_latent, vae=form)
    skin = g("Trellis2TextureStage", positive=up, negative=up[1], shape_latent=form_latent)
    colours = g(
        "VaeDecodeTextureTrellis", samples=sample(model, skin, skin[1], skin[2], seed + 2, 12, 1.0, "normal"),
        vae=paint, shape_subdivides=body[1],
    )  # fmt: skip
    closed = g(
        "RemeshMesh",
        {"sign_mode": "solid", "sign_mode.fill": 20.0, "sign_mode.qef": False},
        mesh=body, resolution=768, band=1.0, project_back=0.0, fix_poles=False, smooth_iters=20,
        drop_small_components=0.01, precluster_max_verts=20000000,
    )  # fmt: skip
    # Light enough for a browser: few faces, with the fine shape kept in a normal map.
    light = g("DecimateMesh", mesh=closed, target_face_count=faces, placement_mode="midpoint")
    mapped = g(
        "UnwrapMesh", mesh=g("MeshSmoothNormals", mesh=light, crease_angle=180.0), segmenter="pec", resolution=2048,
        padding=2, weld_distance=0.0,
    )  # fmt: skip
    baked = g("BakeTextureFromVoxel", mesh=mapped, voxel_colors=colours, reference_mesh=body, texture_size=2048)
    done = g(
        "ApplyTextureToMesh", mesh=mapped, base_color=baked, metallic=baked[1], roughness=baked[2],
        normal_map=g(
            "BakeNormalMapFromMesh", low_poly=mapped, high_poly=closed, resolution=2048, cage_distance=0.05,
            ignore_backfaces=True,
        ),
    )  # fmt: skip
    g.model_3d("out", done)
    return g


# ---------- Reading ----------
def read(prompt: str, pictures: list[str], longest: int, seed: int) -> Flow:
    """Asks the text model a question, with or without pictures."""
    g = Flow()
    answer = g(
        "TextGenerateV2",
        {
            "sampling_mode": "on", "sampling_mode.temperature": 0.3, "sampling_mode.top_k": 40,
            "sampling_mode.top_p": 0.9, "sampling_mode.min_p": 0.0, "sampling_mode.repetition_penalty": 1.05,
            "sampling_mode.presence_penalty": 0.0, "sampling_mode.seed": seed,
            **{f"images.image{i + 1}": near(g, picture(g, p), 0.6, 32) for i, p in enumerate(pictures)},
        },
        clip=text(g, c.WRITER, "qwen_image"), prompt=prompt, max_length=longest, thinking=False,
        use_default_template=True, mtp="auto",
    )  # fmt: skip
    g.words("out", answer)
    return g
