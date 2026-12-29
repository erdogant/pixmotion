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
import io
import json
import math
import os
import re
import struct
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
#   transformer:    the part that a GGUF file replaces. Leave it out if GGUF files don't work for this model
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
        "total": 16.0, "largest": 8.0, "transformer": 7.8, "steps": 4, "options": {"guidance_scale": 1.0},
        "note": "small and fast, commercial use allowed",
    },
    "qwen-2.1-turbo": {
        "repo": "Qwen/Qwen-Image-2.1-Turbo",
        "total": 32.4, "largest": 17.5, "transformer": 14.2, "steps": 8,
        "note": "fast version of qwen-2.1, non-commercial",
    },
    "qwen-2.1": {
        "repo": "Qwen/Qwen-Image-2.1",
        "total": 33.1, "largest": 17.5, "transformer": 14.2, "steps": 40,
        "note": "the default, non-commercial",
    },
    "flux2-klein-9b": {
        "repo": "black-forest-labs/FLUX.2-klein-9B",
        "total": 34.8, "largest": 18.2, "transformer": 18.2, "steps": 4, "options": {"guidance_scale": 1.0},
        "note": "fast, non-commercial, needs a Hugging Face login",
    },
    "flux2-dev": {
        "repo": "black-forest-labs/FLUX.2-dev",
        "total": 112.7, "largest": 64.4, "transformer": 64.4, "steps": 50, "options": {"guidance_scale": 4.0},
        "note": "very large, non-commercial, needs a Hugging Face login",
    },
    "wan2.1-1.3b": {
        "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "video": True,
        "total": 14.8, "largest": 11.4, "transformer": 2.8, "download": 28.9, "working": 5, "steps": 50,
        "size": (832, 480), "fps": 16, "options": {"guidance_scale": 6.0, "negative_prompt": WAN_NEGATIVE},
        "note": "small, 480p, text2video only, commercial use allowed",
    },
    "wan2.2-5b": {
        "repo": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "video": True,
        "total": 24.2, "largest": 11.4, "transformer": 10.0, "download": 34.2, "working": 8, "steps": 50,
        "size": (1280, 704), "fps": 24, "options": {"guidance_scale": 5.0, "negative_prompt": WAN_NEGATIVE},
        "note": "the default for video, 720p, commercial use allowed",
    },
}
DEFAULT_MODEL = "qwen-2.1"
DEFAULT_VIDEO_MODEL = "wan2.2-5b"
MODEL_TURBO = "qwen-2.1-turbo"
GGUF_REPOS = {  # where to find GGUF files of these models
    "flux2-klein-4b": "unsloth/FLUX.2-klein-4B-GGUF",
    "flux2-klein-9b": "unsloth/FLUX.2-klein-9B-GGUF",
    "flux2-dev": "unsloth/FLUX.2-dev-GGUF",
    "qwen-2.1": "unsloth/Qwen-Image-2.1-GGUF",
    "qwen-2.1-turbo": "unsloth/Qwen-Image-2.1-Turbo-GGUF",
    "wan2.1-1.3b": "samuelchristlie/Wan2.1-T2V-1.3B-GGUF",
    "wan2.2-5b": "unsloth/Wan2.2-TI2V-5B-GGUF",
}
MEMORY_MODES = ("auto", "full", "offload", "4bit")
WORKING_GB = 3  # estimated GPU memory needed on top of the weights at 1024x1024


# %% Cartoon styles
# A fixed list rather than free text. Together with the content filter, this keeps cartoonize safe behind a
# service: users will upload pictures of other people, including children.
CARTOON_MODEL = "sdxl-cartoon"
FILTER_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
FILTER_PARTS = {"feature_extractor": "CLIPImageProcessor", "safety_checker": "StableDiffusionSafetyChecker"}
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


# %% Folders of other apps
def known_model_dirs():
    """The folders where well-known apps keep their models, as {folder: app}. Only folders that exist are listed.

    Apps that let you choose the folder store that choice in a settings file, which is read where possible.
    """
    from huggingface_hub import constants

    home = Path.home()
    local = Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
    settings = [Path(os.environ["APPDATA"])] if os.environ.get("APPDATA") else []
    settings += [home / "Library" / "Application Support", home / ".config"]

    lmstudio = Path(_read_text(home / ".lmstudio-home-pointer") or home / ".lmstudio")
    lmstudio_dirs = [_read_json(lmstudio / "settings.json").get("downloadsFolder"), lmstudio / "models",
                     home / ".cache" / "lm-studio" / "models"]

    comfy = [home, local / "Comfy-Desktop"]
    if os.name == "nt":  # installed on another drive, Comfy Desktop keeps its models on that drive
        comfy += [Path(f"{letter}:/Comfy-Desktop") for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ"]
    comfy_dirs = [base / "ComfyUI-Shared" / "models" for base in comfy]
    for base in comfy:
        installs = base / "ComfyUI-Installs"
        if _is_dir(installs):
            comfy_dirs += [*installs.glob("*/models"), *installs.glob("*/ComfyUI/models")]
    chosen = [_read_json(folder / "ComfyUI" / "config.json").get("basePath") for folder in settings]
    comfy_dirs += [Path(base) / "models" for base in (*chosen, home / "ComfyUI", home / "Documents" / "ComfyUI") if base]

    stability = [_read_json(folder / "StabilityMatrix" / "library.json").get("LibraryPath") for folder in settings]
    stability += [folder / "StabilityMatrix" for folder in settings]
    invoke = Path(os.environ.get("INVOKEAI_ROOT") or home / "invokeai")

    apps = {
        "Hugging Face": [constants.HF_HUB_CACHE],
        "ComfyUI": comfy_dirs,
        "LM Studio": lmstudio_dirs,
        "Stability Matrix": [Path(base) / "Models" for base in stability if base],
        "InvokeAI": [os.environ.get("INVOKEAI_MODELS_DIR"), invoke / "models"],
    }
    found = {}
    for app, folders in apps.items():
        for folder in folders:
            if folder and _is_dir(Path(folder).expanduser()):
                found.setdefault(Path(folder).expanduser().resolve(), app)
    return found


def _is_dir(path):
    try:
        return path.is_dir()
    except OSError:  # such as a drive without a disk
        return False


def _read_text(path):
    try:
        return path.read_text(encoding="utf-8-sig").strip()
    except (OSError, ValueError):
        return ""


def _read_json(path):
    """The settings in a JSON file, or an empty dict if it can't be read."""
    try:
        content = json.loads(_read_text(path))
    except ValueError:
        return {}
    return content if isinstance(content, dict) else {}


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
    return read_safetensors(path) is not None


def read_safetensors(path):
    """Read the start of a .safetensors file, without the weights.

    Returns
    -------
    dict
        The dtype and shape of each tensor, or None if the file can't be read or is cut off.

    """
    try:
        size = Path(path).stat().st_size
        with open(path, "rb") as file:
            length = int.from_bytes(file.read(8), "little")
            if length > size:
                return None
            header = json.loads(file.read(length))
        header.pop("__metadata__", None)
        end = max((tensor["data_offsets"][1] for tensor in header.values()), default=0)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return header if size == 8 + length + end else None


def _components(folder):
    """The parts that model_index.json lists, as {name: class name}, or None if it can't be read."""
    try:
        config = json.loads((folder / "model_index.json").read_text(encoding="utf-8"))
        return {k: v[1] for k, v in config.items() if isinstance(v, list) and len(v) == 2 and v[0] and v[1]}
    except (OSError, ValueError, AttributeError):
        return None


def _is_complete(folder, components, variant=None):
    """True if every part is there. Schedulers, tokenizers and processors have no weights to check."""
    return all(_part_complete(folder / name, class_name, (variant,)) for name, class_name in components.items())


def _has_weights(class_name):
    return not any(kind in class_name for kind in ("Scheduler", "Tokenizer", "Processor", "FeatureExtractor"))


def _part_complete(part, class_name, variants):
    """True if this part has a complete set of files for one of the variants."""
    if not _has_weights(class_name):
        return part.is_dir() and any(part.iterdir())
    return (part / "config.json").is_file() and any(_weights_complete(part, variant) for variant in variants)


def _missing_parts(folder, components):
    """The parts that are incomplete in every variant, such as fp16, that is on disk."""
    missing = []
    for name, class_name in components.items():
        files = [path.name for path in (folder / name).glob("*")]
        variants = [re.fullmatch(r"(?:diffusion_pytorch_model|model|pytorch_model)"
                                 r"(?:\.(?:safetensors|bin)\.index\.([^.]+)\.json|\.([^.]+)\.(?:safetensors|bin))", file) for file in files]
        variants = {match[1] or match[2] for match in variants if match}
        if not _part_complete(folder / name, class_name, (None, *variants)):
            missing.append(name)
    return missing


def search_folders(model_dir=None):
    """All folders in model_dir, or in the known folders of other apps if it is None."""
    roots = known_model_dirs() if model_dir is None else [model_dir]
    return list(dict.fromkeys(folder for root in roots for folder in list_folders(root)))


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


def find_model(repo, folders, variant=None, components=None, without=()):
    """Find a complete copy of a Hugging Face model on disk.

    Parameters
    ----------
    repo : str
        Hugging Face id, such as 'Qwen/Qwen-Image-2.1'.
    folders : list
        Folders from search_folders. Two layouts are recognized:
            * the Hugging Face cache: models--Qwen--Qwen-Image-2.1/snapshots/...
            * a plain folder in diffusers format, named Qwen-Image-2.1, Qwen--Qwen-Image-2.1 or Qwen_Qwen-Image-2.1
    variant : str
        Preferred weights, such as 'fp16'. The standard weights are used if only those are there.
    components : dict
        The parts to look for, as {name: class name}. None reads them from model_index.json.
    without : tuple
        Names of parts that may be missing, such as the transformer when a GGUF file replaces it.

    Returns
    -------
    tuple
        (folder, variant), or (None, variant) if there is no complete copy.

    """
    for folder in _folders_of(repo, folders):
        in_cache = folder.name.startswith("models--")
        for candidate in _snapshots(folder) if in_cache else [folder]:
            parts = components or _components(candidate)
            if not parts:
                continue
            parts = {name: class_name for name, class_name in parts.items() if name not in without}
            for option in dict.fromkeys((variant, None)):
                if _is_complete(candidate, parts, option):
                    return candidate, option
            logger.info(f"{candidate} is not a complete copy of {repo}.")
    return None, variant


def _folders_of(repo, folders):
    """The folders with the name of this model. See find_model for the names."""
    names = {name.lower() for name in ("models--" + repo.replace("/", "--"), repo.split("/")[-1],
                                       repo.replace("/", "--"), repo.replace("/", "_"))}
    return [folder for folder in folders if folder.name.lower() in names]


def leftover_files(folder):
    """The partial files of downloads that were cut off, for a model folder. Hugging Face never uses them again."""
    pattern = "blobs/*.incomplete" if folder.name.startswith("models--") else ".cache/huggingface/download/**/*.incomplete"
    return [path for path in folder.glob(pattern) if path.is_file()]


def model_root(path):
    """The whole folder of a model that find_model found: for the Hugging Face cache, the one with all versions."""
    return next((folder for folder in path.parents if folder.name.startswith("models--")), path)


def _snapshots(folder):
    """The versions of a model in the Hugging Face cache: the current one first, then the newest."""
    snapshots = [path for path in folder.glob("snapshots/*") if path.is_dir()]
    ref = folder / "refs" / "main"
    current = ref.read_text().strip() if ref.is_file() else None
    return sorted(snapshots, key=lambda path: (path.name == current, path.stat().st_mtime), reverse=True)


def incomplete_copy(repo, folders):
    """The folder with an incomplete copy of a model, or None. Use it if find_model finds no complete copy.

    One in the Hugging Face cache comes first, because only that one can be resumed.
    """
    copies = [folder for folder in _folders_of(repo, folders)
              if folder.name.startswith("models--") or (folder / "model_index.json").is_file()]
    return min(copies, key=lambda folder: not folder.name.startswith("models--"), default=None)


def download_dir(repo, model_dir, folders):
    """Where to download a model: next to an unfinished copy, to reuse its files, or else in model_dir.

    None is the default folder of Hugging Face.
    """
    copy = incomplete_copy(repo, folders)
    if copy is not None and copy.name.startswith("models--"):
        return copy.parent
    return None if model_dir is None else Path(model_dir)


def choose_files(names, parts, variant=None, without=()):
    """Choose the files of a model in diffusers format to download, because a repo often has its weights in several formats.

    Parameters
    ----------
    names : list
        All files in the repo.
    parts : dict
        The parts of the model, as {name: class name}.
    variant : str
        Preferred weights, such as 'fp16'. The standard weights are used if a part doesn't have it.
    without : tuple
        Parts of which only the settings are needed.

    Returns
    -------
    tuple
        (settings files, weights files, variant), or None if a part has no weights that are recognized.

    """
    others = (".safetensors", ".bin", ".pt", ".ckpt", ".msgpack", ".h5", ".onnx", ".onnx_data", ".pb", ".xml", ".index.json")
    settings = [f"{part}/config.json" for part in without if f"{part}/config.json" in names]
    needed = {part: [name for name in names if name.startswith(f"{part}/")] for part in parts if part not in without}
    for files in needed.values():
        settings += [name for name in files if not name.endswith(others) and not re.search(r"\.index\.[^/]+\.json$", name)]
    for option in dict.fromkeys((variant, None)):
        weights = {part: _weights_of(part, files, option) for part, files in needed.items()}
        if all(weights[part] or not _has_weights(parts[part]) for part in needed):
            return settings, [name for files in weights.values() for name in files], option
    return None


def _weights_of(part, names, variant):
    """The files with the weights of one part, in the same order of preference as _weights_complete."""
    middle = f".{variant}" if variant else ""
    for stem in ("diffusion_pytorch_model", "model", "pytorch_model"):
        for ext in ("safetensors", "bin"):
            index = f"{part}/{stem}.{ext}.index{middle}.json"
            if index in names:  # the weights are split over several files
                pattern = re.compile(re.escape(f"{part}/{stem}{middle}") + r"-\d+-of-\d+\." + ext)
                files = [name for name in names if pattern.fullmatch(name)]
                if files:
                    return [index, *files]
            if f"{part}/{stem}{middle}.{ext}" in names:
                return [f"{part}/{stem}{middle}.{ext}"]
    return []


def download_model(repo, model_dir, folders, variant=None, without=(), parts=None):
    """Download a model as normal files, into a folder with its name in model_dir.

    An unfinished folder with that name is completed, also if it was moved. Files that are in the Hugging Face cache are
    copied from there.

    Parameters
    ----------
    repo, folders, variant, without :
        See find_model.
    model_dir : str
        Directory for the folder of the model.
    parts : dict
        Download only these parts, as {name: class name}. None reads all parts from model_index.json.

    Returns
    -------
    tuple
        (folder, variant), or None if the files of this model are not recognized.

    """
    from huggingface_hub import HfApi, hf_hub_download

    copies = [path for path in _folders_of(repo, folders) if (path / "model_index.json").is_file()]
    folder = copies[0] if copies else Path(model_dir) / repo.split("/")[-1]
    cache = {"cache_dir": download_dir(repo, model_dir, folders)}
    names = [file.rfilename for file in HfApi().model_info(repo).siblings]
    if parts is None:
        if "model_index.json" not in names:
            return None
        hf_hub_download(repo, "model_index.json", local_dir=folder, **cache)
        parts = _components(folder) or {}
    chosen = choose_files(names, parts, variant, without)
    if chosen is None:
        logger.warning(f"The files of {repo} are not recognized, so it is downloaded in the layout of the Hugging Face cache.")
        return None
    settings, weights, variant = chosen
    logger.info(f"{'Resuming the download of' if copies else 'Downloading'} {'the other parts of ' if without else ''}{repo} to {folder}")
    for name in settings + weights:  # the weights last, because the folder counts as incomplete without them
        hf_hub_download(repo, name, local_dir=folder, **cache)
    return folder, variant


def find_incomplete(folders):
    """Find incomplete models, and leftovers of downloads that were cut off. Nothing is deleted.

    Only what is known to be incomplete is listed. A cached model in another format than diffusers can't be checked,
    so of those only the leftover files are listed.

    Parameters
    ----------
    folders : list
        Folders from search_folders.

    Returns
    -------
    list of dict
        name, path (what can be deleted), gb (the space that frees) and reason.

    """
    found = []

    def add(name, path, reason):
        found.append({"name": name, "path": path, "gb": size_gb(path), "reason": reason})

    for folder in folders:
        in_cache = folder.name.startswith("models--")
        name, reason = folder.name, None
        if in_cache:
            name = folder.name.removeprefix("models--").replace("--", "/", 1)
            leftovers = leftover_files(folder)
            versions = _snapshots(folder)
            if not any(path.is_file() for version in versions for path in version.rglob("*")):
                reason = "no finished files" if any(folder.glob("blobs/*")) else None
        elif (folder / "model_index.json").is_file():
            leftovers = leftover_files(folder)
            versions = [folder]
        else:
            versions = []
            leftovers = [path for path in folder.glob("*") if path.suffix in (".incomplete", ".part") and path.is_file()]
        checked = [_missing_parts(version, parts) for version in versions if (parts := _components(version))]
        if name.lower() == FILTER_ID and any(not _missing_parts(version, FILTER_PARTS) for version in versions):
            checked = []  # cartoonize only downloads these parts
        if not leftovers and any(_only_settings(version, parts, name) for version, parts in zip(versions, checked)):
            checked = []
        if checked and all(checked):
            reason = "missing: " + ", ".join(checked[0])
        if reason:
            add(name, folder, reason)
        else:
            for path in leftovers:
                add(name, path, "leftover of a download that was cut off")
    return found


def _only_settings(folder, missing, repo):
    """True if just the weights of the missing parts are missing, because a GGUF or .safetensors file is used instead."""
    shared = [parts for name, parts in SAME_WEIGHTS.items() if repo.lower() in (name.lower(), name.split("/")[-1].lower())]
    replaceable = {"transformer"}.union(*shared)
    return bool(missing) and replaceable.issuperset(missing) and all(
        [path.name for path in (folder / part).glob("*")] == ["config.json"] for part in missing)


def size_gb(path):
    """Size of a file or folder in GB. Links are not counted, because deleting them frees nothing."""
    files = [path] if path.is_file() else [Path(root) / file for root, _, names in os.walk(path) for file in names]
    total = 0
    for file in files:
        try:
            total += 0 if file.is_symlink() else file.stat().st_size
        except OSError:  # removed in the meantime
            continue
    return total / 1e9


# %% Single files
def _import_gguf():
    try:
        import gguf
    except ImportError as error:
        raise ImportError("GGUF files need the package gguf. Install it with this command, and restart Python: "
                          "python -m pip install gguf") from error
    return gguf


def is_gguf(model):
    return str(model).lower().endswith(".gguf")


def is_safetensors(model):
    return str(model).lower().endswith(".safetensors")


def list_files(folders, extension):
    """All single files with this extension in the folders from search_folders, including the Hugging Face cache.

    The parts of a model in diffusers format are left out. Normal files come before those in the Hugging Face cache.
    """
    found = {}
    for folder in folders:
        try:
            in_cache = folder.name.startswith("models--")
            for root in folder.glob("snapshots/*") if in_cache else [folder]:
                if extension == ".safetensors" and (root / "model_index.json").is_file():
                    continue
                for path in root.glob("**/*" if in_cache else "*"):
                    if path.name.lower().endswith(extension) and not re.search(r"-\d+-of-\d+\.", path.name) and path.is_file():
                        found.setdefault(path.resolve(), path)
        except OSError:  # such as a folder without permission
            continue
    return sorted(found.values(), key=lambda path: (in_hf_cache(path), path))


def in_hf_cache(path):
    return any(folder.name.startswith("models--") for folder in Path(path).parents)


def find_file(model, folders):
    """Find a GGUF or .safetensors file: a path, a file name in one of the folders, or org/repo/name.gguf.

    Returns None if it isn't there.
    """
    path = Path(model).expanduser()
    if path.is_file():
        return path
    name = re.split(r"[/\\]", str(model))[-1].lower()
    extension, read = (".gguf", read_gguf) if is_gguf(model) else (".safetensors", read_safetensors)
    for path in list_files(folders, extension):
        if path.name.lower() == name:
            if read(path) is not None:
                return path
            logger.warning(f"{path} is cut off or damaged, so it is not used.")
    return None


def split_name(model):
    """Split org/repo/name.gguf, or the link to a file on the Hugging Face website, into (org/repo, name.gguf), or None."""
    match = re.fullmatch(r"(?:https://huggingface\.co/)?(\w[\w.-]*/[\w.-]+)/(?:(?:blob|resolve)/main/)?([^:\\?]+)", str(model))
    return match and match.groups()


def download_file(model, model_dir, plain_files=False):
    """Download org/repo/name.gguf or .safetensors from Hugging Face. The link to the file on the website works too.

    With plain_files it is saved in model_dir under its own name, and otherwise in the layout of the Hugging Face cache.
    """
    from huggingface_hub import hf_hub_download

    split = split_name(model)
    if split is None:
        raise ValueError(f"{model} was not found. Give the path of the file, or download it with its Hugging Face id and "
                         "file name, such as 'unsloth/FLUX.2-klein-4B-GGUF/flux-2-klein-4b-Q4_K_M.gguf'.")
    repo, name = split
    logger.info(f"{name} was not found. Downloading it to {model_dir or 'the Hugging Face cache'}")
    if not plain_files:
        return Path(hf_hub_download(repo, name, cache_dir=model_dir))
    path = Path(hf_hub_download(repo, name, local_dir=model_dir))
    target = Path(model_dir) / path.name
    if "/" in name:  # leave out the folders of the repo
        os.replace(path, target)
        for folder in list(Path(name).parents)[:-1]:
            try:
                (Path(model_dir) / folder).rmdir()
            except OSError:  # not empty
                break
    return target


# %% Hugging Face login

def login(token=None, force=False):
    """Log in to Hugging Face and return the name of the account. See pixmotion.login."""
    import huggingface_hub
    from huggingface_hub.errors import HfHubHTTPError

    if token is None and not force and huggingface_hub.get_token():
        try:
            name = huggingface_hub.whoami()["name"]
        except HfHubHTTPError as error:
            if error.response.status_code != 401:
                raise
            logger.warning("The saved Hugging Face login is not valid anymore, so log in again.")
        else:
            logger.info(f"Already logged in to Hugging Face as {name}. Use force=True (--force) for another account.")
            return name
    if token is None:
        huggingface_hub.login(skip_if_logged_in=False)
    else:
        huggingface_hub.login(token=token)
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        logger.warning("The environment variable HF_TOKEN or HUGGING_FACE_HUB_TOKEN is set, and is used instead of this login. Remove it to use this login.")
    name = huggingface_hub.whoami()["name"]
    logger.info(f"Logged in to Hugging Face as {name}.")
    return name


def access_help(repo, error):
    """What to do if a model needs a login or accepted terms, or None if the error has another reason."""
    from huggingface_hub.errors import GatedRepoError

    while error is not None and not isinstance(error, GatedRepoError):
        error = error.__cause__ or error.__context__  # diffusers raises its own error
    if error is None:
        return None
    page = f"https://huggingface.co/{repo}"
    if error.response.status_code == 401:
        return (f"{repo} needs a Hugging Face login.\n"
                f"1. Accept its terms on {page}\n"
                "2. Log in with the same account: model.login(), or 'pixmotion login' on the command line\n"
                "Then try again.")
    return (f"You are logged in to Hugging Face, but this account has no access to {repo}.\n"
            f"Accept its terms on {page} with the same account, and try again. If you did that already, your access token may not "
            "allow it: turn on access to public gated repos in https://huggingface.co/settings/tokens\n"
            "To use another account: model.login(force=True), or 'pixmotion login --force' on the command line.")


# %% GGUF files
# A GGUF file holds a compressed transformer, the part that draws the image. The other parts, such as the text encoder,
# come from the model it was made from: the base model.
GGUF_NUMBERS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
GGUF_STRING, GGUF_ARRAY = 8, 9


def read_gguf(path):
    """Read the start of a GGUF file, without the weights.

    Returns
    -------
    dict
        The shape of each tensor as {name: shape}, or None if the file can't be read or is cut off.

    """
    try:
        with open(path, "rb") as file:
            return _read_gguf(file, Path(path).stat().st_size)
    except OSError:
        return None


def _read_gguf(file, file_size):
    """See read_gguf. The size is given separately, because file may hold only the first part."""
    gguf = _import_gguf()

    def read(kind):
        return struct.unpack(f"<{kind}", file.read(struct.calcsize(f"<{kind}")))[0]

    def read_string():
        return file.read(read("Q")).decode("utf-8", "replace")

    def read_value(kind):
        if kind == GGUF_STRING:
            return read_string()
        if kind != GGUF_ARRAY:
            return read(GGUF_NUMBERS[kind])
        kind, length = read("I"), read("Q")
        if kind in GGUF_NUMBERS:
            file.seek(length * struct.calcsize(f"<{GGUF_NUMBERS[kind]}"), os.SEEK_CUR)
        else:
            for _ in range(length):
                read_value(kind)

    try:
        if file.read(4) != b"GGUF" or read("I") not in (2, 3):
            return None
        tensors, settings = read("Q"), read("Q")
        alignment = 32
        for _ in range(settings):
            name, value = read_string(), read_value(read("I"))
            if name == "general.alignment":
                alignment = value
        shapes, end = {}, 0
        for _ in range(tensors):
            name = read_string()
            shape = tuple(read("Q") for _ in range(read("I")))[::-1]
            block, size = gguf.GGML_QUANT_SIZES[read("I")]
            shapes[name] = shape
            end = max(end, read("Q") + math.prod(shape) // block * size)
        start = -(-file.tell() // alignment) * alignment
        return shapes if file_size >= start + end else None
    except (OSError, ValueError, KeyError, struct.error, MemoryError, OverflowError):
        return None


def gguf_base(path, shapes=None):
    """Recognize the base model of a GGUF file from its tensors and its name. None reads the tensors from the file.

    Returns
    -------
    str
        A name from MODELS or a Hugging Face id, or None if it isn't a complete file of a known image or video model.

    """
    shapes = {name.removeprefix("model.diffusion_model."): shape for name, shape in (shapes or read_gguf(path) or {}).items()}
    name = Path(path).name.lower()
    size = shapes.get("img_in.weight")
    if "double_stream_modulation_img.lin.weight" in shapes and size:
        base = {3072: "flux2-klein-4b", 4096: "flux2-klein-9b", 6144: "flux2-dev"}.get(size[0])
        if base in ("flux2-klein-4b", "flux2-klein-9b") and "base" in name:  # the version that needs more steps
            return f"black-forest-labs/FLUX.2-klein-base-{base[-2:].upper()}"
        return base
    if "modulation.1.weight" in shapes and size == (4096, 64):
        return MODEL_TURBO if "turbo" in name else "qwen-2.1"
    if not any(tensor.startswith(("vace_blocks.", "img_emb.")) for tensor in shapes):  # other models of the Wan family
        return {(1536, 16): "wan2.1-1.3b", (3072, 48): "wan2.2-5b"}.get(shapes.get("patch_embedding.weight", ())[:2])
    return None


def is_gguf_repo(model):
    """True for the Hugging Face id of a repo with GGUF files, such as unsloth/FLUX.2-klein-4B-GGUF."""
    return re.fullmatch(r"\w[\w.-]*/[\w.-]+[-_.]gguf", str(model), re.IGNORECASE) is not None and not is_gguf(model)


def gguf_version(name):
    """The version in the name of a GGUF file, such as Q4_K_M, or None."""
    match = re.search(r"[-_.]((?:UD-)?I?Q\d(?:_[0-9A-Z]+)*|BF16|F16|F32)\.gguf$", name, re.IGNORECASE)
    return match and match[1].upper()


def same_gguf_model(name, other):
    """True if two GGUF files are versions of the same model: their names only differ in the version."""
    def model(name):
        name = re.split(r"[/\\]", str(name))[-1].lower()
        version = gguf_version(name)
        return name[:-len(f"-{version}.gguf")] if version else name

    return model(name) == model(other)


def gguf_versions_on_disk(path, folders):
    """List a GGUF file and the other versions of the same model on disk, like gguf_versions."""
    versions = {}
    for other in [Path(path), *list_files(folders, ".gguf")]:
        version = gguf_version(other.name) or "unknown"
        if version not in versions and same_gguf_model(path, other) and read_gguf(other) is not None:
            versions[version] = {"version": version, "name": other.name, "gb": size_gb(other.resolve()), "path": other}
    return sorted(versions.values(), key=lambda item: item["gb"]), gguf_base(path)


def gguf_versions(repo, folders, base=None, name=None):
    """List the versions in a repo with GGUF files, and which ones are on disk. Nothing is downloaded, except for a short
    piece of one file to recognize the base model. Without a connection, only the versions on disk are listed. With the name of a file, only the versions of that model are listed.

    Returns
    -------
    tuple
        (list of dict with version, name, gb and path, from small to large; name of the base model)

    """
    on_disk = list_files(folders, ".gguf")
    try:
        from huggingface_hub import HfApi

        files = {file.rfilename: file.size for file in HfApi().model_info(repo, files_metadata=True).siblings}
    except Exception:  # no connection, for which each version of huggingface_hub has other errors
        cached = "models--" + repo.replace("/", "--").lower()
        on_disk = [path for path in on_disk if cached in (parent.name.lower() for parent in path.parents)]
        if not on_disk:
            raise
        logger.warning(f"Could not reach {repo}, so only the versions on disk are used.")
        files = {path.name: path.stat().st_size for path in on_disk}

    paths = {}
    for path in on_disk:
        paths.setdefault(path.name.lower(), path)
    versions = {}
    for file, size in sorted(files.items(), key=lambda item: item[1] or 0):
        version = gguf_version(file)
        if version is None or file.split("/")[-1].lower().startswith("mmproj"):  # that is a part of a language model
            continue
        if name and not same_gguf_model(name, file):
            continue
        if version in versions:
            raise ValueError(f"{repo} has more than one {version} file: {versions[version]['name']} and {file}. "
                             f"Choose one yourself, such as model='{repo}/{file}'")
        path = paths.get(file.split("/")[-1].lower())
        if path and read_gguf(path) is None:  # cut off
            path = None
        versions[version] = {"version": version, "name": file, "gb": size / 1e9, "path": path}
    if not versions and name:
        raise ValueError(f"{repo} has no file {name}. Its GGUF files: {', '.join(file for file in files if is_gguf(file)) or 'none'}.")
    if not versions:
        raise ValueError(f"{repo} has no GGUF files with a version such as Q4_K_M in their name. Give the name of the file.")
    versions = list(versions.values())
    if base is None:
        found = next((item for item in versions if item["path"]), None)
        base = gguf_base(found["path"]) if found else _remote_gguf_base(repo, versions[0])
    return versions, base


def _remote_gguf_base(repo, version, length=4_000_000):
    """Recognize the base model from the start of a file on Hugging Face."""
    from huggingface_hub import HfFileSystem

    start = HfFileSystem().cat_file(f"{repo}/{version['name']}", start=0, end=min(length, round(version["gb"] * 1e9)))
    shapes = _read_gguf(io.BytesIO(start), version["gb"] * 1e9)
    return gguf_base(version["name"], shapes) if shapes else None


def choose_gguf(versions, base, gpu, memory="auto"):
    """Choose the version with the best quality that fits on the GPU.

    Adds the memory mode of each version as mode, which is None if it is too large. F16 and BF16 are only chosen if there
    is nothing else: they are twice as large as Q8, for almost the same quality.

    Returns
    -------
    dict
        One of the versions: the best one that fits, or else the smallest one.

    """
    # The base version of FLUX.2 klein isn't in MODELS, but has the same size.
    info = MODELS.get({name["repo"]: key for key, name in MODELS.items()}.get(base.replace("-base-", "-"), base), {})
    for item in versions:
        if "transformer" in info:
            sizes = model_sizes({**info, "gguf": item["gb"]})
        else:  # the size of the other parts is unknown
            sizes = {"total": item["gb"], "largest": 0, "gguf": item["gb"]}
        mode = best_mode(gpu, working=info.get("working", WORKING_GB), **sizes)
        if mode and memory != "auto":  # a mode that was asked for has to fit
            mode = memory if MEMORY_MODES.index(mode) <= MEMORY_MODES.index(memory) else None
        item["mode"] = mode
    compressed = [item for item in versions if "F" not in item["version"]] or versions
    return next((item for item in reversed(compressed) if item["mode"]), compressed[0])


def load_gguf(path, class_name, config_dir, dtype):
    """Load the transformer from a GGUF file. The weights stay compressed, and config_dir has its config.json."""
    gguf = _import_gguf()
    import diffusers
    import torch
    from diffusers.models.model_loading_utils import load_gguf_checkpoint
    from diffusers.quantizers.gguf.utils import dequantize_gguf_tensor

    weights = load_gguf_checkpoint(str(path))
    for name, tensor in weights.items():
        # Diffusers only unpacks compressed weights in linear layers. This format isn't compressed, but it is also used
        # for other layers.
        if getattr(tensor, "quant_type", None) == gguf.GGMLQuantizationType.BF16:
            weights[name] = dequantize_gguf_tensor(tensor).to(torch.bfloat16)
    settings = diffusers.GGUFQuantizationConfig(compute_dtype=dtype)
    return getattr(diffusers, class_name).from_single_file(weights, config=str(config_dir), quantization_config=settings, dtype=dtype)


# %% Safetensors files
# ComfyUI and other apps use single files. A checkpoint of Stable Diffusion XL holds all parts of the model. For the newer
# models there is a file with the transformer and one with the text encoder. What a file doesn't have, comes from the base model.
CHECKPOINT_PARTS = {
    "unet": "model.diffusion_model.",
    "vae": "first_stage_model.",
    "text_encoder": ("conditioner.embedders.0.", "cond_stage_model."),
    "text_encoder_2": "conditioner.embedders.1.",
}
# Compressed weights that can be unpacked. Others, such as nvfp4 and w4a8, only work in ComfyUI.
UNPACKABLE = {"float8_e4m3fn", "int8_tensorwise"}
HELPER_TENSORS = ("comfy_quant", "weight_scale", "scale_weight", "input_scale", "scale_input", "scaled_fp8", "spiece_model")

# The files with the same weights as a Hugging Face repo, by the name that they have for ComfyUI, best one first. They are
# used instead of downloading the same weights again. Other files, such as fine-tuned versions, are only used by name.
_KLEIN_4B = ("qwen_3_4b.safetensors",)
_KLEIN_9B = ("qwen_3_8b.safetensors", "qwen_3_8b_fp8mixed.safetensors")
_QWEN = ("qwen3vl_8b_bf16.safetensors", "qwen3vl_8b_int8_convrot.safetensors")
_WAN = ("umt5_xxl_fp16.safetensors", "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "umt5_xxl_int8_convrot.safetensors")
SAME_WEIGHTS = {
    "stabilityai/stable-diffusion-xl-base-1.0": {part: ("sd_xl_base_1.0.safetensors",) for part in CHECKPOINT_PARTS},
    "black-forest-labs/FLUX.2-klein-4B": {"transformer": ("flux-2-klein-4b.safetensors",), "text_encoder": _KLEIN_4B},
    "black-forest-labs/FLUX.2-klein-base-4B": {"transformer": ("flux-2-klein-base-4b.safetensors",), "text_encoder": _KLEIN_4B},
    "black-forest-labs/FLUX.2-klein-9B": {"transformer": ("flux-2-klein-9b.safetensors",), "text_encoder": _KLEIN_9B},
    "black-forest-labs/FLUX.2-klein-base-9B": {"transformer": ("flux-2-klein-base-9b.safetensors",), "text_encoder": _KLEIN_9B},
    "Qwen/Qwen-Image-2.1": {"transformer": ("qwen_image_2.1_bf16.safetensors",), "text_encoder": _QWEN},
    "Qwen/Qwen-Image-2.1-Turbo": {"transformer": ("qwen_image_2.1_turbo_bf16.safetensors",), "text_encoder": _QWEN},
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": {
        "transformer": ("wan2.1_t2v_1.3B_bf16.safetensors", "wan2.1_t2v_1.3B_fp16.safetensors"), "text_encoder": _WAN},
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers": {"transformer": ("wan2.2_ti2v_5B_fp16.safetensors",), "text_encoder": _WAN},
}


def safetensors_base(path):
    """Recognize the base model of a .safetensors file from its tensors and its name.

    Returns
    -------
    str
        A name from MODELS or a Hugging Face id, or None if it isn't a complete file of a known image or video model.

    """
    shapes = {name: tuple(tensor["shape"]) for name, tensor in (read_safetensors(path) or {}).items()}
    if not shapes:
        return None
    unet = "model.diffusion_model."
    if shapes.get(f"{unet}input_blocks.0.0.weight") == (320, 4, 3, 3) and shapes.get(f"{unet}label_emb.0.0.weight") == (1280, 2816):
        return None if "v_pred" in shapes else "sdxl"  # those need another scheduler
    return gguf_base(path, shapes)


def safetensors_parts(path):
    """The parts of the model that are in this file: all parts of a checkpoint, or only the transformer."""
    names = list(read_safetensors(path))
    if not any(name.startswith("model.diffusion_model.input_blocks.") for name in names):
        return ["transformer"]
    return [part for part, start in CHECKPOINT_PARTS.items() if any(name.startswith(start) for name in names)]


def _compressed_layers(file):
    """The compressed layers of an open .safetensors file, as {name: settings}. ComfyUI stores these in one of two ways."""
    layers = json.loads((file.metadata() or {}).get("_quantization_metadata", "{}")).get("layers", {})
    for name in file.keys():
        if name.endswith(".comfy_quant"):
            layers[name.removesuffix(".comfy_quant")] = json.loads(bytes(file.get_tensor(name).tolist()))
    return layers


def compression(path):
    """How the weights in a .safetensors file are compressed, as a set of names. Empty if they are not."""
    from safetensors import safe_open

    with safe_open(path, framework="pt") as file:
        layers = _compressed_layers(file)
    kinds = {layer.get("format", "unknown") for layer in layers.values()}
    for name, tensor in read_safetensors(path).items():
        layer, _, kind = name.rpartition(".")
        if kind == "weight" and layer not in layers and not re.fullmatch(r"BF16|F16|F32|F64", tensor["dtype"]):
            kinds.add("float8_e4m3fn" if tensor["dtype"].startswith("F8_E") else tensor["dtype"].lower())
    return kinds


def read_weights(path, dtype):
    """Read all weights of a .safetensors file. Compressed ones are unpacked to dtype."""
    from safetensors import safe_open

    weights = {}
    with safe_open(path, framework="pt") as file:
        layers, names = _compressed_layers(file), set(file.keys())
        for name in file.keys():
            layer, _, kind = name.rpartition(".")
            if kind in HELPER_TENSORS:
                continue
            tensor = file.get_tensor(name)
            if kind == "weight":
                settings = layers.get(layer, {})
                scale = next((f"{layer}.{key}" for key in ("weight_scale", "scale_weight") if f"{layer}.{key}" in names), None)
                if scale:
                    tensor = tensor.float() * file.get_tensor(scale)
                if settings.get("convrot"):
                    tensor = _unrotate(tensor, settings.get("convrot_groupsize", 256))
                if scale or tensor.element_size() == 1:
                    tensor = tensor.to(dtype)
            weights[name] = tensor
    return weights


def _unrotate(weight, size):
    """Undo ConvRot: ComfyUI multiplies each group of columns by a Hadamard matrix, to lose less quality in int8."""
    import torch

    step = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
    matrix = step
    while len(matrix) < size:
        matrix = torch.kron(matrix, step)
    return (weight.reshape(len(weight), -1, size) @ matrix.T / size ** 0.5).reshape(weight.shape)


def same_weights(repo, folders, files, variant=None, without=()):
    """Find the files of other apps that have the same weights as the parts of a model that are not on disk yet.

    Parameters
    ----------
    repo : str
        Hugging Face id.
    folders : list
        Folders from search_folders.
    files : list
        The .safetensors files in there, from list_files.
    variant, without :
        See find_model.

    Returns
    -------
    dict
        The file for each part. The transformer is only taken from a file that isn't compressed.

    """
    copies = [copy for folder in _folders_of(repo, folders)
              for copy in (_snapshots(folder) if folder.name.startswith("models--") else [folder])]
    by_name = {}
    for path in files:
        by_name.setdefault(path.name.lower(), []).append(path)
    found = {}
    for part, names in SAME_WEIGHTS.get(repo, {}).items():
        if part in without or any(_part_complete(copy / part, "", (variant, None)) for copy in copies):
            continue
        for path in (path for name in names for path in by_name.get(name.lower(), ())):
            if read_safetensors(path) is None:
                logger.warning(f"{path} is cut off or damaged, so it is not used.")
            elif compression(path) <= (set() if part == "transformer" else UNPACKABLE):
                found[part] = path
                break
    return found


def load_part(weights, class_name, config_dir, dtype, quantization=None):
    """Load one part of a model from the weights of read_weights. config_dir has its config.json."""
    import diffusers
    import transformers

    if hasattr(diffusers, class_name):
        model = getattr(diffusers, class_name).from_single_file(dict(weights), config=str(config_dir), dtype=dtype)
        return model if quantization is None else _quantize(model, quantization, dtype)
    cls = getattr(transformers, class_name)
    if class_name.startswith("CLIPText"):  # small, so these are never compressed
        from diffusers.loaders.single_file_utils import create_diffusers_clip_model_from_ldm

        return create_diffusers_clip_model_from_ldm(cls, dict(weights), config=str(config_dir), torch_dtype=dtype)
    if class_name == "Qwen3VLForConditionalGeneration":  # ComfyUI uses the older names
        weights = {re.sub(r"^model\.(?!visual\.|language_model\.)", "model.language_model.", name): tensor for name, tensor in weights.items()}
    config = cls.config_class.from_pretrained(config_dir)
    model, info = cls.from_pretrained(None, config=config, state_dict=weights, dtype=dtype, quantization_config=quantization,
                                      output_loading_info=True)
    if info["missing_keys"]:
        raise ValueError(f"The file doesn't have all weights of {class_name}, such as {sorted(info['missing_keys'])[0]}.")
    return model


def _quantize(model, settings, dtype):
    """Compress a diffusers model to 4 bits. from_single_file can't do this, because it expects weights that already are."""
    import torch
    from diffusers.models.model_loading_utils import load_model_dict_into_meta
    from diffusers.quantizers import DiffusersAutoQuantizer

    weights = model.state_dict()
    device_map = {"": torch.device("cuda" if torch.cuda.is_available() else "cpu")}
    quantizer = DiffusersAutoQuantizer.from_config(settings, pre_quantized=False)
    quantizer.preprocess_model(model=model, device_map=device_map, keep_in_fp32_modules=[])
    load_model_dict_into_meta(model, weights, dtype=dtype, device_map=device_map, hf_quantizer=quantizer)
    quantizer.postprocess_model(model)
    model.hf_quantizer = quantizer
    return model.eval()


# %% GPU memory and model lookup
def gpu_gb():
    """GPU memory in GB, or None without a CUDA GPU."""
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.get_device_properties(0).total_memory / 1e9


def best_mode(gpu, total, largest, working=WORKING_GB, gguf=0):
    """The best memory mode that should fit, or None if even 4-bit looks too large.

    With a GGUF file of this size, largest is the largest of the other parts, because 4bit doesn't compress the file further.
    """
    if gpu >= total + working:
        return "full"
    if gpu >= max(largest, gguf) + working:
        return "offload"
    if gpu >= max(largest * 0.3, gguf) + working:
        return "4bit"
    return None


def model_sizes(preset):
    """The sizes for best_mode, or None if they are unknown."""
    if "total" not in preset:
        return None
    sizes = {"total": preset["total"], "largest": preset["largest"]}
    if "gguf" in preset:
        others = preset["total"] - preset["transformer"]
        gguf = preset["gguf"]  # the size, or the file, which is a link in the Hugging Face cache
        if isinstance(gguf, Path):
            gguf = size_gb(gguf.resolve())
        sizes = {"total": others + gguf, "largest": min(preset["largest"], others), "gguf": gguf}
    return sizes


def is_short_name(model):
    """True for a name that is not in MODELS, not a Hugging Face id, and not a file or folder."""
    model = str(model)
    return not (model in MODELS or "/" in model or is_gguf(model) or is_safetensors(model) or Path(model).exists())


def resolve_name(model, folders):
    """Complete the name of a file without its extension, or of a downloaded GGUF repo without its organization.

    Other names are returned as they are, such as 'gguf'. Raises a ValueError if a name is unknown.
    """
    if not is_short_name(model):
        # The link to a repo on the Hugging Face website means the same as its id.
        model = str(model).removesuffix("?download=true")
        link = re.fullmatch(r"https://huggingface\.co/(\w[\w.-]*/[\w.-]+?)(?:/tree/main)?/?", model)
        return link[1] if link else model
    name = model.lower()
    if name == "gguf":
        return name
    files = list_files(folders, ".gguf") + list_files(folders, ".safetensors")
    for path in files:
        if path.stem.lower() == name:
            return str(path)
    for folder in folders:
        repo = folder.name.removeprefix("models--").replace("--", "/", 1)
        if folder.name.startswith("models--") and repo.lower().endswith(f"/{name}") and is_gguf_repo(repo):
            return repo
    found = [path.name for path in files if is_gguf(path) and gguf_base(path)]
    raise ValueError(f"Unknown model {model!r}. Use one of:\n"
                     f"- a name: {', '.join(MODELS)}\n"
                     "- 'gguf', for the best GGUF file on disk\n"
                     f"- a GGUF or .safetensors file{', such as ' + ', '.join(found[:5]) if found else ''}\n"
                     "- a Hugging Face id, such as 'unsloth/FLUX.2-klein-4B-GGUF'")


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
    """4-bit settings for the image model and the text encoders, as {part: settings}."""
    from diffusers import BitsAndBytesConfig as DiffusersBnb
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
    return mapping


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
    """Save one image to this path, or several with their style or a number added to the name. Returns the paths."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    names = [image.info.get("style") for image in images]
    if None in names or len(set(names)) < len(names):
        names = range(1, len(images) + 1)
    paths = []
    for name, image in zip(names, images):
        path = output if len(images) == 1 else output.with_stem(f"{output.stem}_{name}")
        if path.suffix.lower() in (".jpg", ".jpeg"):
            image = image.convert("RGB")  # JPEG has no transparency
        image.save(path)
        logger.info(f"Saved {path} ({image.width}x{image.height})")
        paths.append(path)
    return paths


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


def load_filter(model_dir=None, plain_files=False):
    """Load the content filter, from model_dir or the known folders if it is there."""
    from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
    from transformers import CLIPImageProcessor

    source, options = FILTER_ID, {}
    folders = search_folders(model_dir)
    found, _ = find_model(FILTER_ID, folders, components=FILTER_PARTS)
    if found:
        source = str(found)
    elif plain_files and (plain := download_model(FILTER_ID, model_dir, folders, parts=FILTER_PARTS)):
        source = str(plain[0])
    elif cache_dir := download_dir(FILTER_ID, model_dir, folders):
        options["cache_dir"] = str(cache_dir)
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
