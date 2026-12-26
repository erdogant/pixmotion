"""Utils.

Name        : utils.py
Author      : Erdogan Taskesen
Contact     : erdogant@gmail.com
github      : https://github.com/erdogant/pixmotion
Licence     : See licences

The settings and helper functions behind the class in pixmotion.py. Heavy libraries, such as torch and
diffusers, are imported where they are used, so that importing pixmotion stays fast.

"""
import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

import logging
logger = logging.getLogger(__name__)


# %% Models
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
#   dtype:          precision of the weights, if it differs from bfloat16
MODELS = {
    "sdxl": {
        "repo": "stabilityai/stable-diffusion-xl-base-1.0",
        "total": 6.9, "largest": 5.1, "steps": 30, "options": {"guidance_scale": 6.0},
        "load": {"variant": "fp16"},
        "note": "small and older, repaints one image instead of following edit instructions",
    },
    "sdxl-cartoon": {
        "repo": "stabilityai/stable-diffusion-xl-base-1.0",
        "total": 6.9, "largest": 5.1, "steps": 30, "options": {"guidance_scale": 7.0},
        "load": {"variant": "fp16"}, "dtype": "float16", "scheduler": "dpm++ karras",
        "note": "sdxl with the settings of cartoonize, shares its download",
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


# %% Cartoon styles
# A fixed list rather than free text. Together with the content filter, this keeps cartoonize safe behind a
# service: users will upload pictures of other people, including children.
CARTOON_MODEL = "sdxl-cartoon"
FILTER_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
MIN_STRENGTH, MAX_STRENGTH = 0.35, 0.65
KEEP = "same composition, same pose, fully clothed, family friendly"
STYLES = {
    "cartoon": "flat 2D cartoon illustration, bold clean outlines, bright solid colors",
    "anime": "anime illustration, clean line art, cel shading, soft colors",
    "comic": "comic book illustration, inked outlines, halftone shading, vivid colors",
    "3d": "3D animated family film render, stylized character, soft studio lighting",
    "storybook": "children's storybook illustration, watercolor and pencil, warm colors",
}
NEGATIVE = (
    "photo, photorealistic, realistic skin, nude, nsfw, revealing clothes, "
    "lowres, blurry, bad anatomy, extra fingers, deformed face, watermark, text"
)


# %% Find models on disk
def _weights_complete(folder, variant=None):
    """True if the folder holds a complete set of weights for this variant."""
    middle = f".{variant}" if variant else ""
    for stem in ("diffusion_pytorch_model", "model", "pytorch_model"):
        for ext in ("safetensors", "bin"):
            index = folder / f"{stem}.{ext}.index{middle}.json"
            if index.is_file():  # the weights are split over several files
                try:
                    files = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                except (ValueError, KeyError):
                    return False
                return all(_weight_file_complete(folder / file) for file in files)
            if (folder / f"{stem}{middle}.{ext}").is_file():
                return _weight_file_complete(folder / f"{stem}{middle}.{ext}")
    return False


def _weight_file_complete(path):
    """True if the file exists and, for safetensors, has the size that its header promises."""
    if not path.is_file():
        return False
    if path.suffix != ".safetensors":
        return path.stat().st_size > 0
    try:
        with open(path, "rb") as file:
            length = int.from_bytes(file.read(8), "little")
            if length > path.stat().st_size:
                return False
            header = json.loads(file.read(length))
        end = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    return path.stat().st_size == 8 + length + end


def _components(folder):
    """The parts that model_index.json lists, as {name: class name}, or None if it can't be read."""
    try:
        config = json.loads((folder / "model_index.json").read_text(encoding="utf-8"))
        return {k: v[1] for k, v in config.items() if isinstance(v, list) and len(v) == 2 and v[0] and v[1]}
    except (OSError, ValueError, AttributeError):
        return None


def _is_complete(folder, components, variant=None):
    """True if every part is there. Schedulers, tokenizers and processors have no weights to check."""
    for name, class_name in components.items():
        part = folder / name
        if any(kind in class_name for kind in ("Scheduler", "Tokenizer", "Processor", "FeatureExtractor")):
            if not part.is_dir() or not any(part.iterdir()):
                return False
        elif not (part / "config.json").is_file() or not _weights_complete(part, variant):
            return False
    return True


def list_folders(model_dir):
    """All folders in model_dir, searched recursively, without looking inside the models themselves."""
    folders = []
    for root, dirs, files in os.walk(model_dir):
        root = Path(root)
        folders.append(root)
        if "model_index.json" in files or root.name.startswith("models--"):
            dirs.clear()
        dirs[:] = [name for name in dirs if name != ".locks"]  # the cache repeats the model names in there
    return folders


def find_model(repo, folders, variant=None, components=None):
    """Find a complete copy of a Hugging Face model on disk.

    Parameters
    ----------
    repo : str
        Hugging Face id, such as 'Qwen/Qwen-Image-2.1'.
    folders : list
        Folders from list_folders. Two layouts are recognized:
            * the Hugging Face cache: models--Qwen--Qwen-Image-2.1/snapshots/...
            * a plain folder in diffusers format, named Qwen-Image-2.1, Qwen--Qwen-Image-2.1 or Qwen_Qwen-Image-2.1
    variant : str
        Preferred weights, such as 'fp16'. The standard weights are used if only those are there.
    components : dict
        The parts to look for, as {name: class name}. None reads them from model_index.json.

    Returns
    -------
    tuple
        (folder, variant), or (None, variant) if there is no complete copy.

    """
    cache_name = "models--" + repo.replace("/", "--")
    names = {name.lower() for name in (repo.split("/")[-1], repo.replace("/", "--"), repo.replace("/", "_"))}
    for folder in folders:
        if folder.name.lower() == cache_name.lower():
            if _is_unfinished(folder):
                logger.info(f"{folder} holds an unfinished download of {repo}.")
                continue
            candidates = _snapshots(folder)
        elif folder.name.lower() in names:
            candidates = [folder]
        else:
            continue
        for candidate in candidates:
            parts = components or _components(candidate)
            if not parts:
                continue
            for option in dict.fromkeys((variant, None)):
                if _is_complete(candidate, parts, option):
                    return candidate, option
            logger.info(f"{candidate} is not a complete copy of {repo}.")
    return None, variant


def _is_unfinished(folder):
    """True if a download was cut off. A leftover of a file that was completed later doesn't count."""
    return any(not (path.parent / path.name.split(".")[0]).exists() for path in folder.glob("blobs/*.incomplete"))


def _snapshots(folder):
    """The versions of a model in the Hugging Face cache: the current one first, then the newest."""
    snapshots = [path for path in folder.glob("snapshots/*") if path.is_dir()]
    ref = folder / "refs" / "main"
    current = ref.read_text().strip() if ref.is_file() else None
    return sorted(snapshots, key=lambda path: (path.name == current, path.stat().st_mtime), reverse=True)


def download_dir(repo, model_dir, folders):
    """Where to download a model: next to an unfinished copy, to reuse its files, or else in model_dir."""
    cache_name = "models--" + repo.replace("/", "--")
    for folder in folders:
        if folder.name.lower() == cache_name.lower():
            return folder.parent
    return Path(model_dir)


# %% GPU memory and model lookup
def gpu_gb():
    """GPU memory in GB, or None without a CUDA GPU."""
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(0).total_memory / 1e9


def best_mode(gpu, total, largest, working=WORKING_GB):
    """The best memory mode that should fit, or None if even 4-bit looks too large."""
    if gpu >= total + working:
        return "full"
    if gpu >= largest + working:
        return "offload"
    if gpu >= largest * 0.3 + working:
        return "4bit"
    return None


def preset(model):
    """Look up a name from MODELS. Anything else is a Hugging Face id or a local folder."""
    if model in MODELS:
        return MODELS[model]
    if "/" not in model and not Path(model).exists():
        raise ValueError(f"Unknown model {model!r}. Use one of {', '.join(MODELS)}, or a Hugging Face id.")
    return {"repo": model}


def parameters(pipeline_class):
    return inspect.signature(pipeline_class.__call__).parameters


def pipeline_class(repo, config, with_image, video):
    """Find the diffusers class that does this task for this model."""
    import diffusers

    name = config["_class_name"]
    cls = getattr(diffusers, name, None)
    if cls is None:
        raise ValueError(f"{repo} needs {name}, which the installed diffusers {diffusers.__version__} doesn't have.")
    makes_video = "num_frames" in parameters(cls)
    if makes_video != video:
        kind, use = ("a video", "text2video or text_image2video") if makes_video else ("an image", "text2image or text_image2image")
        raise ValueError(f"{repo} is {kind} model. Use it with {use}.")

    image = parameters(cls).get("image")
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
            raise ValueError(f"{repo} doesn't take an input image. Run 'pixmotion models' for others.")
        return image_class
    if not with_image and image is not None and image.default is inspect.Parameter.empty:
        raise ValueError(f"{repo} needs an input image.")
    return cls


def quantization(config, dtype):
    """4-bit settings for the image model and the text encoders."""
    from diffusers import BitsAndBytesConfig as DiffusersBnb
    from diffusers.quantizers import PipelineQuantizationConfig
    from transformers import BitsAndBytesConfig as TransformersBnb

    bnb = {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": dtype}
    mapping = {}
    for name, value in config.items():
        if not isinstance(value, (list, tuple)) or value[0] is None:
            continue
        if name.startswith(("transformer", "unet")):
            mapping[name] = DiffusersBnb(**bnb)
        elif name.startswith("text_encoder"):
            mapping[name] = TransformersBnb(**bnb)
    return PipelineQuantizationConfig(quant_mapping=mapping)


# %% Images and video
def open_image(image, keep_alpha):
    """Accept a path or a PIL image, and apply the camera's rotation tag."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    image = ImageOps.exif_transpose(image)
    if keep_alpha:
        return image
    image = image.convert("RGBA")  # put transparent images on white
    return Image.alpha_composite(Image.new("RGBA", image.size, "white"), image).convert("RGB")


def size_like(image, area):
    """Width and height with the shape of the image and about this many pixels."""
    scale = (area / (image.width * image.height)) ** 0.5
    return tuple(max(32, round(side * scale / 32) * 32) for side in image.size)


def save_images(images, output):
    """Save one image to this path, or several with a number added to the name."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for i, image in enumerate(images):
        path = output if len(images) == 1 else output.with_stem(f"{output.stem}_{i + 1}")
        if path.suffix.lower() in (".jpg", ".jpeg"):
            image = image.convert("RGB")  # JPEG has no transparency
        image.save(path)
        logger.info(f"Saved {path} ({image.width}x{image.height})")


@dataclass
class Video:
    """The frames of a video as PIL images, and the speed to play them at."""

    frames: list
    fps: int

    def save(self, path):
        from diffusers.utils import export_to_video

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        export_to_video(self.frames, str(path), fps=self.fps)


# %% Content filter
class BlockedImage(Exception):
    """Raised when the content filter flags an image."""


def load_filter(model_dir=None):
    """Load the content filter, from model_dir if it is there."""
    from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
    from transformers import CLIPImageProcessor

    source, options = FILTER_ID, {}
    if model_dir is not None:
        folders = list_folders(model_dir)
        parts = {"feature_extractor": "CLIPImageProcessor", "safety_checker": "StableDiffusionSafetyChecker"}
        found, _ = find_model(FILTER_ID, folders, components=parts)
        if found:
            source = str(found)
        else:
            options["cache_dir"] = str(download_dir(FILTER_ID, model_dir, folders))
    processor = CLIPImageProcessor.from_pretrained(source, subfolder="feature_extractor", **options)
    checker = StableDiffusionSafetyChecker.from_pretrained(source, subfolder="safety_checker", **options)
    return processor, checker.eval()


def check_image(image, content_filter, label):
    """Raise BlockedImage if the filter flags the image."""
    import numpy as np
    import torch

    processor, checker = content_filter
    pixels = processor(images=image, return_tensors="pt").pixel_values
    array = np.asarray(image, dtype=np.float32)[None] / 255.0
    with torch.inference_mode():
        _, flagged = checker(images=array.copy(), clip_input=pixels)
    if any(flagged):
        raise BlockedImage(f"The {label} was blocked by the content filter.")
