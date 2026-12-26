"""Create and edit images, and make short videos, with a model you can switch.

From Python:

    from qwen_image import text2image, text_image2image, text2video, text_image2video

    text2image("A red fox in the snow")[0].save("fox.png")
    text_image2image("Make it night time", "fox.png", model="flux2-klein-4b")[0].save("night.png")
    text2video("A red fox runs through the snow").save("fox.mp4")
    text_image2video("The fox turns its head", "fox.png", seconds=3).save("fox_moves.mp4")

From the command line:

    python qwen_image.py models
    python qwen_image.py text2image "A red fox in the snow" -o fox.png
    python qwen_image.py text_image2image "Make it night time" -i fox.png -o night.png --model flux2-klein-4b
    python qwen_image.py text2video "A red fox runs through the snow" -o fox.mp4
    python qwen_image.py text_image2video "The fox turns its head" -i fox.png -o fox_moves.mp4
"""
import argparse
import gc
import inspect
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps

# The Wan video models are meant to be used with a negative prompt.
WAN_NEGATIVE = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, overall gray, "
    "worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, "
    "poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, "
    "three legs, many people in the background, walking backwards"
)

# Add your own models here. All sizes are in GB.
#   total, largest: the weights once loaded, all parts together and the largest single part
#   download:       if it differs from total
#   working:        estimated GPU memory on top of the weights, if it differs from WORKING_GB
#   options, load:  extra arguments for the pipeline call and for from_pretrained
MODELS = {
    "sdxl": {
        "repo": "stabilityai/stable-diffusion-xl-base-1.0",
        "total": 6.9, "largest": 5.1, "steps": 30, "options": {"guidance_scale": 6.0},
        "load": {"variant": "fp16"},
        "note": "small and older, repaints one image instead of following edit instructions",
    },
    "flux2-klein-4b": {
        "repo": "black-forest-labs/FLUX.2-klein-4B",
        "total": 16.0, "largest": 8.0, "steps": 4, "options": {"guidance_scale": 1.0},
        "note": "small and fast, commercial use allowed",
    },
    "qwen-2.1-turbo": {
        "repo": "Qwen/Qwen-Image-2.1-Turbo",
        "total": 32.4, "largest": 17.5, "steps": 8,
        "note": "fast version of qwen-2.1, non-commercial",
    },
    "qwen-2.1": {
        "repo": "Qwen/Qwen-Image-2.1",
        "total": 33.1, "largest": 17.5, "steps": 40,
        "note": "the default, non-commercial",
    },
    "flux2-klein-9b": {
        "repo": "black-forest-labs/FLUX.2-klein-9B",
        "total": 34.8, "largest": 18.2, "steps": 4, "options": {"guidance_scale": 1.0},
        "note": "fast, non-commercial, needs a Hugging Face login",
    },
    "flux2-dev": {
        "repo": "black-forest-labs/FLUX.2-dev",
        "total": 112.7, "largest": 64.4, "steps": 50, "options": {"guidance_scale": 4.0},
        "note": "very large, non-commercial, needs a Hugging Face login",
    },
    "wan2.1-1.3b": {
        "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "video": True,
        "total": 14.8, "largest": 11.4, "download": 28.9, "working": 5, "steps": 50,
        "size": (832, 480), "fps": 16, "options": {"guidance_scale": 6.0, "negative_prompt": WAN_NEGATIVE},
        "note": "small, 480p, text2video only, commercial use allowed",
    },
    "wan2.2-5b": {
        "repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "video": True,
        "total": 24.2, "largest": 11.4, "download": 34.2, "working": 8, "steps": 50,
        "size": (1280, 704), "fps": 24, "options": {"guidance_scale": 5.0, "negative_prompt": WAN_NEGATIVE},
        "note": "the default for video, 720p, commercial use allowed",
    },
}
DEFAULT_MODEL = "qwen-2.1"
DEFAULT_VIDEO_MODEL = "wan2.2-5b"
MODEL_TURBO = "qwen-2.1-turbo"
MEMORY_MODES = ("auto", "full", "offload", "4bit")
WORKING_GB = 3  # estimated GPU memory needed on top of the weights at 1024x1024

_loaded = {"key": None, "pipe": None}


def _gpu_gb():
    """GPU memory in GB, or None without a CUDA GPU."""
    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(0).total_memory / 1e9


def _best_mode(gpu, total, largest, working=WORKING_GB):
    """The best memory mode that should fit, or None if even 4-bit looks too large."""
    if gpu >= total + working:
        return "full"
    if gpu >= largest + working:
        return "offload"
    if gpu >= largest * 0.3 + working:
        return "4bit"
    return None


def _preset(model):
    """Look up a name from MODELS. Anything else is a Hugging Face id or a local folder."""
    if model in MODELS:
        return MODELS[model]
    if "/" not in model and not Path(model).exists():
        raise ValueError(f"Unknown model {model!r}. Use one of {', '.join(MODELS)}, or a Hugging Face id.")
    return {"repo": model}


def _parameters(pipeline_class):
    return inspect.signature(pipeline_class.__call__).parameters


def _pipeline_class(repo, config, with_image, video):
    """Find the diffusers class that does this task for this model."""
    import diffusers

    name = config["_class_name"]
    cls = getattr(diffusers, name, None)
    if cls is None:
        raise ValueError(f"{repo} needs {name}, which the installed diffusers {diffusers.__version__} doesn't have.")
    makes_video = "num_frames" in _parameters(cls)
    if makes_video != video:
        kind, use = ("a video", "text2video or text_image2video") if makes_video else ("an image", "text2image or text_image2image")
        raise ValueError(f"{repo} is {kind} model. Use it with {use}.")

    image = _parameters(cls).get("image")
    if with_image and image is None:
        # Some models use a separate class for image input, on the same weights.
        if video:
            image_class = getattr(diffusers, name.replace("Pipeline", "ImageToVideoPipeline"), None)
            # The Wan class also loads for text-only weights, so check that the weights accept an image.
            if name == "WanPipeline" and not config.get("expand_timesteps"):
                image_class = None
        else:
            from diffusers.pipelines.auto_pipeline import AUTO_IMAGE2IMAGE_PIPELINES_MAPPING, _get_task_class

            image_class = _get_task_class(AUTO_IMAGE2IMAGE_PIPELINES_MAPPING, name, throw_error_if_not_exist=False)
        if image_class is None:
            raise ValueError(f"{repo} doesn't take an input image. Run 'python qwen_image.py models' for others.")
        return image_class
    if not with_image and image is not None and image.default is inspect.Parameter.empty:
        raise ValueError(f"{repo} needs an input image.")
    return cls


def _quantization(config):
    """4-bit settings for the image model and the text encoders."""
    from diffusers import BitsAndBytesConfig as DiffusersBnb
    from diffusers.quantizers import PipelineQuantizationConfig
    from transformers import BitsAndBytesConfig as TransformersBnb

    bnb = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.bfloat16}
    mapping = {}
    for name, value in config.items():
        if not isinstance(value, (list, tuple)) or value[0] is None:
            continue
        if name.startswith(("transformer", "unet")):
            mapping[name] = DiffusersBnb(**bnb)
        elif name.startswith("text_encoder"):
            mapping[name] = TransformersBnb(**bnb)
    return PipelineQuantizationConfig(quant_mapping=mapping)


def unload():
    """Free the memory of the loaded model."""
    _loaded.update(key=None, pipe=None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_pipeline(model=DEFAULT_MODEL, memory="auto", with_image=False, video=False):
    """Load a model and keep it for later calls. Loading another one replaces it.

    model:  a name from MODELS, a Hugging Face id, or a local folder in diffusers format
    memory: "full"    everything on the GPU
            "offload" one part on the GPU at a time
            "4bit"    offload plus 4-bit weights (slight quality loss)
            "auto"    choose from the GPU memory and the model size
    """
    from diffusers import DiffusionPipeline

    if memory not in MEMORY_MODES:
        raise ValueError(f"memory must be one of {MEMORY_MODES}, got {memory!r}")
    preset = _preset(model)
    repo = preset["repo"]
    gpu = _gpu_gb()
    if gpu is None:
        raise RuntimeError(
            "No CUDA GPU found. Check that you have an NVIDIA GPU and a CUDA build of "
            "PyTorch: python -c \"import torch; print(torch.__version__, torch.cuda.is_available())\""
        )

    try:
        config = DiffusionPipeline.load_config(repo)
    except OSError as error:
        raise RuntimeError(
            f"Could not read {repo} as a diffusers model. If it needs a login, accept its terms on "
            f"https://huggingface.co/{repo} and run: hf auth login\n{error}"
        ) from error
    cls = _pipeline_class(repo, config, with_image, video)
    key = (cls, repo, memory)
    if _loaded["key"] == key:
        return _loaded["pipe"]
    unload()

    dtype = torch.bfloat16
    if "AutoencoderKLWan" in config.get("vae", ()):  # this one needs full precision
        dtype = {"default": torch.bfloat16, "vae": torch.float32}

    def load(**kwargs):
        return cls.from_pretrained(repo, dtype=dtype, **preset.get("load", {}), **kwargs)

    mode, pipe = memory, None
    if mode == "auto":
        if "total" in preset:
            total, largest = preset["total"], preset["largest"]
        else:  # unknown size: load into normal memory and measure
            pipe = load()
            parts = [
                sum(p.numel() * p.element_size() for p in part.parameters()) / 1e9
                for part in pipe.components.values()
                if isinstance(part, torch.nn.Module)
            ]
            total, largest = sum(parts), max(parts)
        mode = _best_mode(gpu, total, largest, preset.get("working", WORKING_GB))
        if mode is None:
            print(f"Warning: {model} is probably too large for this GPU. Run 'python qwen_image.py models' for others.")
            mode = "4bit"
        print(f"{model}: {total:.0f} GB of weights, {gpu:.0f} GB GPU, memory mode: {mode}")

    if mode == "4bit":
        pipe = None  # drop the copy that was only measured
        gc.collect()
        pipe = load(quantization_config=_quantization(config))
    elif pipe is None:
        pipe = load()

    if mode == "full":
        pipe.to("cuda")
    else:
        pipe.enable_model_cpu_offload()
        if hasattr(getattr(pipe, "vae", None), "enable_tiling"):
            pipe.vae.enable_tiling()  # decode in tiles to limit the memory peak
    _loaded.update(key=key, pipe=pipe)
    return pipe


def _open_image(image, keep_alpha):
    """Accept a path or a PIL image, and apply the camera's rotation tag."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = ImageOps.exif_transpose(image)
    if keep_alpha:
        return image
    image = image.convert("RGBA")  # put transparent images on white
    return Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")


def _size_like(image, area):
    """Width and height with the shape of the image and about this many pixels."""
    scale = (area / (image.width * image.height)) ** 0.5
    return tuple(max(32, round(side * scale / 32) * 32) for side in image.size)


def _run(pipe, model, prompt, steps, seed, options):
    preset = _preset(model)
    accepted = _parameters(type(pipe))
    unknown = set(options) - set(accepted)
    if unknown:
        raise ValueError(f"{type(pipe).__name__} has no option {', '.join(sorted(unknown))}")
    kwargs = {**preset.get("options", {}), **options}
    steps = steps or preset.get("steps")
    if steps:  # otherwise the pipeline's own default
        kwargs["num_inference_steps"] = steps
    if seed is not None:
        kwargs["generator"] = torch.Generator("cpu").manual_seed(seed)
    return pipe(prompt=prompt, **kwargs)


def text2image(
    prompt, width=1024, height=1024, steps=None, seed=None, n=1, model=DEFAULT_MODEL, memory="auto", **options
):
    """Create images from a text prompt. Returns a list of PIL images.

    steps: None uses the model's recommended number.
    options: extra arguments for the diffusers pipeline, such as guidance_scale=3.5.
    """
    pipe = load_pipeline(model, memory)
    width, height = width // 32 * 32, height // 32 * 32
    options = {"width": width, "height": height, "num_images_per_prompt": n, **options}
    return _run(pipe, model, prompt, steps, seed, options).images


def text_image2image(
    prompt, images, resolution=1024, steps=None, seed=None, n=1, model=DEFAULT_MODEL, memory="auto", **options
):
    """Edit or combine images with a text prompt. Returns a list of PIL images.

    images: one path or PIL image, or a list if the model supports several.
    resolution: the output has about resolution x resolution pixels. Its shape follows
        the last image in the list.
    options: extra arguments for the diffusers pipeline. Models that repaint an image,
        such as sdxl, take strength=0.0 (keep it) to 1.0 (ignore it).
    """
    if isinstance(images, (str, Path, Image.Image)):
        images = [images]
    if not images:
        raise ValueError("Give at least one image")
    pipe = load_pipeline(model, memory, with_image=True)
    accepted = _parameters(type(pipe))
    is_qwen21 = "output_resolution" in accepted
    images = [_open_image(image, keep_alpha=is_qwen21) for image in images]

    if is_qwen21:  # works out the size itself
        options = {"image": images, "output_resolution": resolution, **options}
    else:
        width, height = _size_like(images[-1], resolution * resolution)
        if "strength" in accepted:  # starts from the image itself, so it must have the output size
            if len(images) > 1:
                raise ValueError(f"{model} takes one input image, got {len(images)}")
            images = images[0].resize((width, height), Image.Resampling.LANCZOS)
        size = {k: v for k, v in (("width", width), ("height", height)) if k in accepted}
        options = {"image": images, **size, **options}
    return _run(pipe, model, prompt, steps, seed, {"num_images_per_prompt": n, **options}).images


@dataclass
class Video:
    """The frames of a video as PIL images, and the speed to play them at."""

    frames: list
    fps: int

    def save(self, path):
        from diffusers.utils import export_to_video

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        export_to_video(self.frames, str(path), fps=self.fps)


def _video(pipe, model, prompt, width, height, seconds, steps, seed, options):
    fps = _preset(model).get("fps", 24)
    frames = max(1, round(seconds * fps / 8)) * 8 + 1  # video models need a multiple of 4 or 8, plus 1
    options = {"width": width, "height": height, "num_frames": frames, "output_type": "pil", **options}
    return Video(_run(pipe, model, prompt, steps, seed, options).frames[0], fps)


def text2video(
    prompt, width=None, height=None, seconds=5, steps=None, seed=None, model=DEFAULT_VIDEO_MODEL, memory="auto", **options
):
    """Create a short video from a text prompt. Returns a Video, use .save("name.mp4").

    width, height: None uses the model's own size. A smaller size is faster and needs less memory.
    seconds: these models are made for clips of about 5 seconds.
    """
    pipe = load_pipeline(model, memory, video=True)
    default = _preset(model).get("size", (832, 480))
    width, height = (width or default[0]) // 32 * 32, (height or default[1]) // 32 * 32
    return _video(pipe, model, prompt, width, height, seconds, steps, seed, options)


def text_image2video(
    prompt, image, resolution=None, seconds=5, steps=None, seed=None, model=DEFAULT_VIDEO_MODEL, memory="auto", **options
):
    """Bring an image to life with a text prompt. Returns a Video, use .save("name.mp4").

    image: a path or PIL image, used as the first frame. The video keeps its shape.
    resolution: the frames have about resolution x resolution pixels. None uses the model's own size.
    """
    pipe = load_pipeline(model, memory, with_image=True, video=True)
    image = _open_image(image, keep_alpha=False)
    default = _preset(model).get("size", (832, 480))
    width, height = _size_like(image, resolution * resolution if resolution else default[0] * default[1])
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    return _video(pipe, model, prompt, width, height, seconds, steps, seed, {"image": image, **options})


def print_models():
    """List the models and how each one fits on this GPU."""
    gpu = _gpu_gb()
    print(f"GPU: {torch.cuda.get_device_name(0)}, {gpu:.0f} GB\n" if gpu else "GPU: none found\n")
    for title, video in (("Image models", False), ("Video models", True)):
        print(f"{title:<16}{'download':<10}{'this GPU':<11}notes")
        for name, m in MODELS.items():
            if m.get("video", False) == video:
                mode = _best_mode(gpu, m["total"], m["largest"], m.get("working", WORKING_GB)) if gpu else "-"
                size = f"{m.get('download', m['total']):.0f} GB"
                print(f"{name:<16}{size:<10}{mode or 'too large':<11}{m['note']}")
        print()
    print("You can also pass the Hugging Face id of another diffusers model to --model.")


def _save(images, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for i, image in enumerate(images):
        path = output if len(images) == 1 else output.with_stem(f"{output.stem}_{i + 1}")
        if path.suffix.lower() in (".jpg", ".jpeg"):
            image = image.convert("RGB")  # JPEG has no transparency
        image.save(path)
        print(f"Saved {path} ({image.width}x{image.height})")


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("prompt")
    common.add_argument("-m", "--model", help="a name from 'models', or a Hugging Face id")
    common.add_argument("--memory", choices=MEMORY_MODES, default="auto")
    common.add_argument("--steps", type=int, help="default: the model's recommended number")
    common.add_argument("--guidance", type=float, help="how strictly to follow the prompt, if the model supports it")
    common.add_argument("--seed", type=int)
    for_images = argparse.ArgumentParser(add_help=False)
    for_images.add_argument("-o", "--output", default="output.png")
    for_images.add_argument("-n", type=int, default=1, help="number of images")
    for_images.add_argument("--turbo", action="store_true", help=f"same as --model {MODEL_TURBO}")
    for_videos = argparse.ArgumentParser(add_help=False)
    for_videos.add_argument("-o", "--output", default="output.mp4")
    for_videos.add_argument("--seconds", type=float, default=5)

    parser = argparse.ArgumentParser(description="Create and edit images, and make short videos")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="list the models and what fits on this GPU")
    t2i = commands.add_parser("text2image", parents=[common, for_images], help="text to image")
    t2i.add_argument("--width", type=int, default=1024)
    t2i.add_argument("--height", type=int, default=1024)
    ti2i = commands.add_parser("text_image2image", parents=[common, for_images], help="text and image(s) to image")
    ti2i.add_argument("-i", "--image", nargs="+", required=True, help="one or more input images")
    ti2i.add_argument("--resolution", type=int, default=1024)
    ti2i.add_argument("--strength", type=float, help="0 to 1, only for models that repaint, such as sdxl")
    t2v = commands.add_parser("text2video", parents=[common, for_videos], help="text to video")
    t2v.add_argument("--width", type=int)
    t2v.add_argument("--height", type=int)
    ti2v = commands.add_parser("text_image2video", parents=[common, for_videos], help="text and first frame to video")
    ti2v.add_argument("-i", "--image", required=True, help="the first frame")
    ti2v.add_argument("--resolution", type=int)
    args = parser.parse_args()

    if args.command == "models":
        print_models()
        return
    options = {"steps": args.steps, "seed": args.seed, "memory": args.memory}
    if args.guidance is not None:
        options["guidance_scale"] = args.guidance

    if "video" in args.command:
        options.update(model=args.model or DEFAULT_VIDEO_MODEL, seconds=args.seconds)
        if args.command == "text2video":
            video = text2video(args.prompt, args.width, args.height, **options)
        else:
            video = text_image2video(args.prompt, args.image, args.resolution, **options)
        video.save(args.output)
        width, height = video.frames[0].size
        print(f"Saved {args.output} ({width}x{height}, {len(video.frames) / video.fps:.1f} seconds)")
        return

    options.update(model=args.model or (MODEL_TURBO if args.turbo else DEFAULT_MODEL), n=args.n)
    if args.command == "text2image":
        images = text2image(args.prompt, args.width, args.height, **options)
    else:
        if args.strength is not None:
            options["strength"] = args.strength
        images = text_image2image(args.prompt, args.image, args.resolution, **options)
    _save(images, args.output)


if __name__ == "__main__":
    main()
