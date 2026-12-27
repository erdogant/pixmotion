"""pixmotion.

Name        : pixmotion.py
Author      : Erdogan Taskesen
Contact     : erdogant@gmail.com
github      : https://github.com/erdogant/pixmotion
Licence     : See licences

"""
import argparse
import gc
import os
import secrets
from datetime import datetime
from pathlib import Path

import datazets as dz
import requests
from PIL import Image

from pixmotion import utils

import logging
logger = logging.getLogger(__name__)

# %%
class pixmotion():
    """Create and edit images, and make short videos, with a model you can switch."""

    def __init__(self, model=utils.DEFAULT_MODEL, video_model=utils.DEFAULT_VIDEO_MODEL, memory='auto', model_dir=None):
        """Initialize pixmotion with user-defined parameters.

        The weights are loaded on the first call and stay loaded for later calls. Using another model replaces it.

        Parameters
        ----------
        model : str, default='qwen-2.1'
            Model for images: a name from pixmotion().models(), a Hugging Face id, or a local folder in diffusers format.
        video_model : str, default='wan2.2-5b'
            Model for videos.
        memory : str, default='auto'
            How to use the GPU memory:
            - 'full': everything on the GPU
            - 'offload': one part on the GPU at a time
            - '4bit': offload plus 4-bit weights (slight quality loss)
            - 'auto': choose from the GPU memory and the model size
        model_dir : str, default=None
            Directory for the models. It is searched recursively, and a complete model that is already there is used
            without downloading. Other models are downloaded into it. None searches the folders of the Hugging Face
            cache, ComfyUI, LM Studio, Stability Matrix and InvokeAI, and downloads into the Hugging Face cache.

        Returns
        -------
        object.

        Examples
        --------
        >>> from pixmotion import pixmotion
        >>> model = pixmotion(model='flux2-klein-4b', model_dir='D:/models/pixmotion')
        >>> fox = model.text2image('A red fox in the snow', seed=42)[0]
        >>> night = model.text_image2image('Make it night time', fox)[0]
        >>> model.show()
        >>> model.save('fox_night.png')
        >>> model.text_image2video('The fox turns its head', fox, seconds=3).save('fox.mp4')

        References
        ----------
            * https://erdogant.github.io/pixmotion

        """
        if memory not in utils.MEMORY_MODES:
            raise ValueError(f"memory must be one of {utils.MEMORY_MODES}, got {memory!r}")
        self.model = model
        self.video_model = video_model
        self.memory = memory
        self.model_dir = None if model_dir is None else Path(model_dir).expanduser()
        self.results = None
        self.pipe = None
        self._key = None
        self._filter = None

    def text2image(self, prompt, width=1024, height=1024, steps=None, seed=None, n=1, model=None, memory=None, **options):
        """Create images from a text prompt.

        Parameters
        ----------
        prompt : str
            Description of the image.
        width, height : int
            Size in pixels, rounded down to a multiple of 32.
        steps : int
            None uses the model's recommended number.
        seed : int
            Use the same number again to repeat a result.
        n : int
            Number of images.
        model, memory : str
            Use another model or memory mode for this call.
        options :
            Extra arguments for the diffusers pipeline, such as guidance_scale=3.5.

        Returns
        -------
        list of PIL images.

        """
        model = model or self.model
        pipe = self.load(model, memory)
        width, height = width // 32 * 32, height // 32 * 32
        options = {"width": width, "height": height, "num_images_per_prompt": n, **options}
        self.results = self._run(pipe, model, prompt, steps, seed, options).images
        return self.results

    def text_image2image(self, prompt, images, resolution=1024, steps=None, seed=None, n=1, model=None, memory=None, **options):
        """Edit or combine images with a text prompt.

        Parameters
        ----------
        prompt : str
            The change to make.
        images : str, PIL image or list
            One path or image, or a list if the model supports several.
        resolution : int
            The output has about resolution x resolution pixels. Its shape follows the last image in the list.
        steps, seed, n, model, memory :
            See text2image.
        options :
            Extra arguments for the diffusers pipeline. Models that repaint an image, such as sdxl, take
            strength=0.0 (keep it) to 1.0 (ignore it).

        Returns
        -------
        list of PIL images.

        """
        if isinstance(images, (str, Path, Image.Image)):
            images = [images]
        if not images:
            raise ValueError("Give at least one image")
        model = model or self.model
        pipe = self.load(model, memory, with_image=True)
        accepted = utils.parameters(type(pipe))
        is_qwen21 = "output_resolution" in accepted
        images = [utils.open_image(image, keep_alpha=is_qwen21) for image in images]

        if is_qwen21:  # works out the size itself
            options = {"image": images, "output_resolution": resolution, **options}
        else:
            width, height = utils.size_like(images[-1], resolution * resolution)
            if "strength" in accepted:  # starts from the image itself, so it must have the output size
                if len(images) > 1:
                    raise ValueError(f"{model} takes one input image, got {len(images)}")
                images = images[0].resize((width, height), Image.Resampling.LANCZOS)
            size = {k: v for k, v in (("width", width), ("height", height)) if k in accepted}
            options = {"image": images, **size, **options}
        self.results = self._run(pipe, model, prompt, steps, seed, {"num_images_per_prompt": n, **options}).images
        return self.results

    def text2video(self, prompt, width=None, height=None, seconds=5, steps=None, seed=None, model=None, memory=None, **options):
        """Create a short video from a text prompt.

        Parameters
        ----------
        prompt : str
            Description of the video.
        width, height : int
            None uses the model's own size. A smaller size is faster and needs less memory.
        seconds : float
            These models are made for clips of about 5 seconds.
        steps, seed, model, memory, options :
            See text2image.

        Returns
        -------
        Video. Use .save('name.mp4').

        """
        model = model or self.video_model
        pipe = self.load(model, memory, video=True)
        default = utils.preset(model).get("size", (832, 480))
        width, height = (width or default[0]) // 32 * 32, (height or default[1]) // 32 * 32
        return self._video(pipe, model, prompt, width, height, seconds, steps, seed, options)

    def text_image2video(self, prompt, image, resolution=None, seconds=5, steps=None, seed=None, model=None, memory=None, **options):
        """Bring an image to life with a text prompt.

        Parameters
        ----------
        prompt : str
            What should happen in the video.
        image : str or PIL image
            The first frame. The video keeps its shape.
        resolution : int
            The frames have about resolution x resolution pixels. None uses the model's own size.
        seconds, steps, seed, model, memory, options :
            See text2video.

        Returns
        -------
        Video. Use .save('name.mp4').

        """
        model = model or self.video_model
        pipe = self.load(model, memory, with_image=True, video=True)
        image = utils.open_image(image, keep_alpha=False)
        default = utils.preset(model).get("size", (832, 480))
        width, height = utils.size_like(image, resolution * resolution if resolution else default[0] * default[1])
        image = image.resize((width, height), Image.Resampling.LANCZOS)
        return self._video(pipe, model, prompt, width, height, seconds, steps, seed, {"image": image, **options})

    def cartoonize(self, image, style='cartoon', strength=0.5, guidance=7.0, steps=None, seed=None, keep_size=False, memory=None):
        """Redraw a picture as a cartoon.

        The input and every result go through a content filter.

        Parameters
        ----------
        image : str or PIL image
            The picture.
        style : str
            'cartoon', 'anime', 'comic', '3d', 'storybook', or 'all' for one of each.
        strength : float
            0.35 to 0.65. Lower stays closer to the picture, higher is more cartoon-like.
        guidance : float
            How strictly to follow the style.
        steps, seed, memory :
            See text2image.
        keep_size : bool
            Resize the results back to the size of the picture.

        Returns
        -------
        list of PIL images. The style and seed of each are in image.info. Blocked results are left out, and
        BlockedImage is raised if the picture itself or every result is blocked.

        """
        if style != 'all' and style not in utils.STYLES:
            raise ValueError(f"style must be one of {', '.join(utils.STYLES)} or all, got {style!r}")
        if not utils.MIN_STRENGTH <= strength <= utils.MAX_STRENGTH:
            raise ValueError(f"strength must be between {utils.MIN_STRENGTH} and {utils.MAX_STRENGTH}, got {strength}")
        original = utils.open_image(image, keep_alpha=False)
        image = original.resize(utils.size_like(original, 1024 * 1024), Image.Resampling.LANCZOS)
        if self._filter is None:
            self._filter = utils.load_filter(self.model_dir)
        utils.check_image(image, self._filter, "input picture")

        pipe = self.load(utils.CARTOON_MODEL, memory, with_image=True)
        if seed is None:
            seed = secrets.randbits(32)
        options = {"image": image, "strength": strength, "guidance_scale": guidance, "negative_prompt": utils.NEGATIVE}
        results = []
        for name in (utils.STYLES if style == 'all' else [style]):
            logger.info(f"Drawing style '{name}' (seed {seed}, strength {strength})")
            prompt = f"{utils.STYLES[name]}, {utils.KEEP}"
            result = self._run(pipe, utils.CARTOON_MODEL, prompt, steps, seed, options).images[0]
            try:
                utils.check_image(result, self._filter, f"'{name}' result")
            except utils.BlockedImage as error:
                logger.warning(error)
                continue
            if keep_size:
                result = result.resize(original.size, Image.Resampling.LANCZOS)
            result.info.update(style=name, seed=seed)
            results.append(result)
        if not results:
            raise utils.BlockedImage("Every result was blocked by the content filter.")
        self.results = results
        return self.results

    def load(self, model=None, memory=None, with_image=False, video=False):
        """Load a model and keep it for later calls. Loading another one replaces it.

        Parameters
        ----------
        model, memory : str
            None uses the choice made at initialization.
        with_image : bool
            Load it for image input.
        video : bool
            Load a video model.

        Returns
        -------
        The diffusers pipeline.

        """
        model = model or (self.video_model if video else self.model)
        memory = memory or self.memory
        if memory not in utils.MEMORY_MODES:
            raise ValueError(f"memory must be one of {utils.MEMORY_MODES}, got {memory!r}")
        key = (model, memory, with_image, video)
        if self._key == key:
            return self.pipe
        preset = utils.preset(model)
        repo = preset["repo"]
        gpu = utils.gpu_gb()
        if gpu is None:
            raise RuntimeError(
                "No CUDA GPU found. Check that you have an NVIDIA GPU and a CUDA build of "
                "PyTorch: python -c \"import torch; print(torch.__version__, torch.cuda.is_available())\""
            )

        import torch
        from diffusers import DiffusionPipeline

        source, load_options = self._locate(repo, preset.get("load", {}))
        cache = {k: v for k, v in load_options.items() if k == "cache_dir"}
        try:
            config = DiffusionPipeline.load_config(source, **cache)
        except OSError as error:
            raise RuntimeError(
                f"Could not read {source} as a diffusers model. If it needs a login, accept its terms on "
                f"https://huggingface.co/{repo} and run: hf auth login\n{error}"
            ) from error
        cls = utils.pipeline_class(repo, config, with_image, video)
        if self.pipe is not None and type(self.pipe) is cls and self._key[:2] == (model, memory):
            self._key = key  # one class does both tasks, so the loaded model fits
            return self.pipe
        self.unload()

        weights_dtype = getattr(torch, preset.get("dtype", "bfloat16"))
        dtype = weights_dtype
        if "AutoencoderKLWan" in config.get("vae", ()):  # this one needs full precision
            dtype = {"default": weights_dtype, "vae": torch.float32}

        def load(**kwargs):
            return cls.from_pretrained(source, dtype=dtype, **load_options, **kwargs)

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
            mode = utils.best_mode(gpu, total, largest, preset.get("working", utils.WORKING_GB))
            if mode is None:
                logger.warning(f"{model} is probably too large for this GPU. Run 'pixmotion models' for others.")
                mode = "4bit"
            logger.info(f"{model}: {total:.0f} GB of weights, {gpu:.0f} GB GPU, memory mode: {mode}")

        if mode == "4bit":
            pipe = None  # drop the copy that was only measured
            gc.collect()
            pipe = load(quantization_config=utils.quantization(config, weights_dtype))
        elif pipe is None:
            pipe = load()

        if preset.get("scheduler") == "dpm++ karras":
            from diffusers import DPMSolverMultistepScheduler

            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
        pipe.set_progress_bar_config(disable=disable_tqdm())
        if mode == "full":
            pipe.to("cuda")
        else:
            pipe.enable_model_cpu_offload()
            if hasattr(getattr(pipe, "vae", None), "enable_tiling"):
                pipe.vae.enable_tiling()  # decode in tiles to limit the memory peak
        self.pipe, self._key = pipe, key
        self._report_leftovers(model)
        return pipe

    def unload(self):
        """Free the memory of the loaded model."""
        self.pipe, self._key = None, None
        gc.collect()
        if utils.gpu_gb() is not None:
            import torch

            torch.cuda.empty_cache()

    def find_model(self, model=None, model_dir=None):
        """Check whether a model is already on disk. Nothing is downloaded.

        Parameters
        ----------
        model : str
            A name from pixmotion().models(), a Hugging Face id, or a local folder. None uses the choice made at
            initialization.
        model_dir : str
            Directory to search recursively. None uses the choice made at initialization, and if that is None too,
            the known folders of the Hugging Face cache, ComfyUI, LM Studio, Stability Matrix and InvokeAI.

        Returns
        -------
        Path of the folder with a complete copy, or None. An incomplete copy is reported in a message.

        Examples
        --------
        >>> model = pixmotion(model_dir='D:/models')
        >>> model.find_model('flux2-klein-4b')

        """
        preset = utils.preset(model or self.model)
        repo = preset["repo"]
        if Path(repo).is_dir():
            parts = utils._components(Path(repo))
            return Path(repo) if parts and not utils._missing_parts(Path(repo), parts) else None
        folders = self._folders(model_dir)
        found, _ = utils.find_model(repo, folders, preset.get("load", {}).get("variant"))
        if found:
            logger.info(f"{repo} is in {found}")
            return found
        copy = utils.incomplete_copy(repo, folders)
        logger.info(f"{repo} is incomplete in {copy}" if copy else f"{repo} was not found.")
        return None

    def remove_leftovers(self, model=None, model_dir=None):
        """Remove the leftover files of downloads that were cut off, for a model that is complete.

        The model itself is not touched, and nothing is removed if it is incomplete. Don't use this while a
        download is running.

        Parameters
        ----------
        model, model_dir : str
            See find_model.

        Returns
        -------
        list of the paths that were removed.

        Examples
        --------
        >>> model = pixmotion(model='flux2-klein-4b', model_dir='D:/models')
        >>> model.load()
        >>> model.remove_leftovers()

        """
        name = model or self.model
        found = self.find_model(model, model_dir)
        if found is None:
            logger.warning(f"{name} has no complete copy on disk, so nothing was removed.")
            return []
        removed, gb = [], 0
        for path in utils.leftover_files(utils.model_root(found)):
            size = utils.size_gb(path)
            try:
                path.unlink()
            except OSError as error:  # such as a file that is in use
                logger.warning(f"Could not remove {path}: {error}")
                continue
            removed.append(path)
            gb += size
        logger.info(f"Removed {len(removed)} leftover file(s) of {name} ({gb:.2f} GB)." if removed else f"No leftover files of {name} were removed.")
        return removed

    def incomplete_models(self, model_dir=None):
        """Show incomplete models and leftover download files that you can delete to free space.

        Nothing is deleted. Don't delete anything while a download is running.

        Parameters
        ----------
        model_dir : str
            Directory to search recursively. See find_model.

        Returns
        -------
        list of dict with the name, path, gb and reason of each one.

        """
        found = utils.find_incomplete(self._folders(model_dir))
        if model_dir is None and self.model_dir is None:
            from huggingface_hub import constants

            xet = Path(constants.HF_XET_CACHE)
            if xet.is_dir() and (size := utils.size_gb(xet)):
                found.append({"name": "Hugging Face download cache", "path": xet, "gb": size, "reason": "temporary files"})
        if not found:
            print("No incomplete models or leftover files found.")
            return found
        found.sort(key=lambda item: item["gb"], reverse=True)
        for item in found:
            print(f"{item['gb']:>7.2f} GB  {item['name']} ({item['reason']})\n{'':12}{item['path']}")
        print(f"\nYou can delete these by hand to free {sum(item['gb'] for item in found):.2f} GB. Nothing was deleted.")
        print("Close programs that are downloading first. To finish a model instead, use it again.")
        if any("leftover" in item["reason"] for item in found):
            print("For a complete model, remove_leftovers('name of the model') removes its leftover files for you.")
        if any(item["path"].name.startswith("models--") for item in found):
            print("For a models--... folder, 'hf cache rm' also frees weights that are stored in the shared blobs folder next "
                  "to it. Never delete that blobs folder itself, because other models use it.")
        return found

    def models(self):
        """List the models, how each one fits on this GPU, and which ones are on disk."""
        gpu = utils.gpu_gb()
        folders = self._folders()
        if gpu:
            import torch

            print(f"GPU: {torch.cuda.get_device_name(0)}, {gpu:.0f} GB\n")
        else:
            print("GPU: none found\n")
        for title, video in (("Image models", False), ("Video models", True)):
            print(f"{title:<16}{'download':<10}{'on disk':<9}{'this GPU':<11}notes")
            for name, m in utils.MODELS.items():
                if m.get("video", False) != video:
                    continue
                mode = utils.best_mode(gpu, m["total"], m["largest"], m.get("working", utils.WORKING_GB)) if gpu else "-"
                size = f"{m.get('download', m['total']):.0f} GB"
                path, _ = utils.find_model(m["repo"], folders, m.get("load", {}).get("variant"))
                found = "yes" if path else "partial" if utils.incomplete_copy(m["repo"], folders) else "no"
                print(f"{name:<16}{size:<10}{found:<9}{mode or 'too large':<11}{m['note']}")
            print()
        print("You can also use the Hugging Face id of another diffusers model.")

    def show(self, figsize=None):
        """Show the last images, or up to 8 frames of the last video.

        Returns
        -------
        fig, axes, or None if there are no results yet.

        """
        if not self.results:
            logger.warning("Nothing to show yet. Create an image or video first.")
            return None
        import matplotlib.pyplot as plt

        images = self.results
        if isinstance(images, utils.Video):
            images = images.frames[::-(-len(images.frames) // 8)]
        columns = min(4, len(images))
        rows = -(-len(images) // columns)
        fig, axes = plt.subplots(rows, columns, figsize=figsize or (4 * columns, 4 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, image in zip(axes.flat, images):
            ax.imshow(image)
            if "style" in image.info:
                ax.set_title(image.info["style"])
        fig.tight_layout()
        plt.show()
        return fig, axes

    def save(self, path):
        """Save the last images or the last video.

        Parameters
        ----------
        path : str
            File to write, such as 'fox.png' or 'fox.mp4'. Missing folders are created, and an existing file is replaced.
            Without an extension, images become .png and a video becomes .mp4.
            Several images each get their own file: with the style in the name after cartoonize(style='all'), such as
            fox_anime.png, and otherwise with a number, such as fox_1.png.

        Returns
        -------
        list of the paths that were written, which is empty if there are no results yet.

        Examples
        --------
        >>> model.cartoonize('photo.png', style='all')
        >>> model.save('d:/temp/fox_cartoon.png')

        """
        if not self.results:
            logger.warning("Nothing to save yet. Create an image or video first.")
            return []
        path = Path(path).expanduser()
        if path.is_dir():
            raise ValueError(f"{path} is a folder. Add a file name, such as {path / 'result.png'}")
        is_video = isinstance(self.results, utils.Video)
        extension = path.suffix.lower()
        if not extension:
            path = path.with_suffix(".mp4" if is_video else ".png")
        elif is_video == (Image.registered_extensions().get(extension) in Image.SAVE):
            kind, example = ("a video", ".mp4") if is_video else ("images", ".png")
            raise ValueError(f"The last results are {kind}, which can't be saved as {extension}. Use {example} for example.")
        if is_video:
            self.results.save(path)
            logger.info(f"Saved {path}")
            return [path]
        return utils.save_images(self.results, path)

    def import_example(self, data='flowers', url=None, sep=','):
        """Import example dataset from github source.

        Import one of the few datasets from github source or specify your own download url link.

        Parameters
        ----------
        data : str
            Name of datasets: 'flowers' and 'scenes' return the paths of image files.
        url : str
            url link to to dataset.

        Returns
        -------
        list of image paths, or a pd.DataFrame() for datasets with mixed features.

        References
        ----------
            * https://github.com/erdogant/datazets

        """
        return dz.get(data=data, url=url, sep=sep)

    def _folders(self, model_dir=None):
        """All folders in model_dir, or in the known folders of other apps without one."""
        model_dir = self.model_dir if model_dir is None else Path(model_dir).expanduser()
        if model_dir is not None and not model_dir.is_dir():
            logger.warning(f"{model_dir} does not exist.")
        return utils.search_folders(model_dir)

    def _locate(self, repo, load_options):
        """Use a complete copy on disk, or else finish or start the download. Returns the source and the load options."""
        load_options = dict(load_options)
        if Path(repo).exists():
            return repo, load_options
        folders = self._folders()
        found, variant = utils.find_model(repo, folders, load_options.get("variant"))
        if found:
            logger.info(f"Using {repo} from {found}")
            load_options.pop("variant", None)
            if variant:
                load_options["variant"] = variant
            return str(found), load_options
        cache_dir = utils.download_dir(repo, self.model_dir, folders)
        if cache_dir:
            load_options["cache_dir"] = str(cache_dir)
        copy = utils.incomplete_copy(repo, folders)
        target = cache_dir or "the Hugging Face cache"
        if copy is None:
            logger.info(f"{repo} was not found. Downloading it to {target}")
        elif copy.name.startswith("models--"):
            logger.warning(f"Incomplete model found: {copy}. Resuming the download. Files that are finished are kept.")
        else:
            logger.warning(f"Incomplete model found: {copy}. It can't be resumed, so a new copy is downloaded to {target}. "
                           "Run incomplete_models() to see what you can delete.")
        return repo, load_options

    def _report_leftovers(self, model):
        """Tell the user about leftover download files of a model that was just loaded."""
        preset = utils.preset(model)
        repo = preset["repo"]
        found = Path(repo) if Path(repo).is_dir() else None
        if found is None:
            found, _ = utils.find_model(repo, self._folders(), preset.get("load", {}).get("variant"))
        files = utils.leftover_files(utils.model_root(found)) if found else []
        if files:
            gb = sum(utils.size_gb(path) for path in files)
            logger.info(f"{model} is complete, but {len(files)} leftover file(s) of an earlier download take up {gb:.2f} GB. "
                        f"Remove them with remove_leftovers({model!r})")

    def _run(self, pipe, model, prompt, steps, seed, options):
        import torch

        preset = utils.preset(model)
        accepted = utils.parameters(type(pipe))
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

    def _video(self, pipe, model, prompt, width, height, seconds, steps, seed, options):
        fps = utils.preset(model).get("fps", 24)
        frames = max(1, round(seconds * fps / 8)) * 8 + 1  # video models need a multiple of 4 or 8, plus 1
        options = {"width": width, "height": height, "num_frames": frames, "output_type": "pil", **options}
        self.results = utils.Video(self._run(pipe, model, prompt, steps, seed, options).frames[0], fps)
        return self.results

# %% Verbosity
def get_logger():
    return logger.getEffectiveLevel()

def disable_tqdm():
    """Set the logger for verbosity messages."""
    return (True if (logger.getEffectiveLevel()>=30) else False)


# %% Retrieve files files.
class wget:
    """Retrieve file from url."""

    def filename_from_url(url, ext=True):
        """Return filename."""
        urlname = os.path.basename(url)
        if not ext: _, ext = os.path.splitext(urlname)
        return urlname

    def download(url, writepath):
        """Download.

        Parameters
        ----------
        url : str.
            Internet source.
        writepath : str.
            Directory to write the file.

        Returns
        -------
        None.

        """
        writepath = str(writepath)
        logger.info(f'Downloading {wget.filename_from_url(url)}')
        r = requests.get(url, stream=True)
        filepath = os.path.join(writepath, wget.filename_from_url(url))
        with open(filepath, "wb") as fd:
            for chunk in r.iter_content(chunk_size=1024):
                fd.write(chunk)

# %% Main
def main(argv=None):
    """Command-line interface for pixmotion."""
    folder = argparse.ArgumentParser(add_help=False)
    folder.add_argument("--model-dir", help="search this directory for models, and download into it (default: search the folders of "
                        "known apps, and download into the Hugging Face cache)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("prompt")
    common.add_argument("-m", "--model", help="a name from 'models', or a Hugging Face id")
    common.add_argument("--memory", choices=utils.MEMORY_MODES, default="auto")
    common.add_argument("--steps", type=int, help="default: the model's recommended number")
    common.add_argument("--guidance", type=float, help="how strictly to follow the prompt, if the model supports it")
    common.add_argument("--seed", type=int)
    for_images = argparse.ArgumentParser(add_help=False)
    for_images.add_argument("-o", "--output", default="output.png")
    for_images.add_argument("-n", type=int, default=1, help="number of images")
    for_images.add_argument("--turbo", action="store_true", help=f"same as --model {utils.MODEL_TURBO}")
    for_videos = argparse.ArgumentParser(add_help=False)
    for_videos.add_argument("-o", "--output", default="output.mp4")
    for_videos.add_argument("--seconds", type=float, default=5)

    parser = argparse.ArgumentParser(prog="pixmotion", description="Create and edit images, and make short videos")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", parents=[folder], help="list the models and what fits on this GPU")
    find = commands.add_parser("find", parents=[folder], help="check whether a model is already on disk")
    find.add_argument("model", help="a name from 'models', or a Hugging Face id")
    commands.add_parser("incomplete", parents=[folder], help="show incomplete models and leftovers that you can delete")
    clean = commands.add_parser("clean", parents=[folder], help="remove the leftover download files of a complete model")
    clean.add_argument("model", help="a name from 'models', or a Hugging Face id")
    t2i = commands.add_parser("text2image", parents=[folder, common, for_images], help="text to image")
    t2i.add_argument("--width", type=int, default=1024)
    t2i.add_argument("--height", type=int, default=1024)
    ti2i = commands.add_parser("text_image2image", parents=[folder, common, for_images], help="text and image(s) to image")
    ti2i.add_argument("-i", "--image", nargs="+", required=True, help="one or more input images")
    ti2i.add_argument("--resolution", type=int, default=1024)
    ti2i.add_argument("--strength", type=float, help="0 to 1, only for models that repaint, such as sdxl")
    t2v = commands.add_parser("text2video", parents=[folder, common, for_videos], help="text to video")
    t2v.add_argument("--width", type=int)
    t2v.add_argument("--height", type=int)
    ti2v = commands.add_parser("text_image2video", parents=[folder, common, for_videos], help="text and first frame to video")
    ti2v.add_argument("-i", "--image", required=True, help="the first frame")
    ti2v.add_argument("--resolution", type=int)
    toon = commands.add_parser("cartoonize", parents=[folder], help="redraw a picture as a cartoon")
    toon.add_argument("-i", "--image", required=True)
    toon.add_argument("--style", choices=[*utils.STYLES, "all"], default="cartoon")
    toon.add_argument("--strength", type=float, default=0.5, help=f"{utils.MIN_STRENGTH} (closer to the picture) to {utils.MAX_STRENGTH}")
    toon.add_argument("--guidance", type=float, default=7.0)
    toon.add_argument("--memory", choices=utils.MEMORY_MODES, default="auto")
    toon.add_argument("--steps", type=int)
    toon.add_argument("--seed", type=int)
    toon.add_argument("--keep-size", action="store_true", help="resize the result back to the size of the picture")
    toon.add_argument("--output-folder", default="output")
    args = parser.parse_args(argv)

    model = pixmotion(model_dir=args.model_dir)
    if args.command == "models":
        model.models()
        return
    if args.command == "find":
        path = model.find_model(args.model)
        if path is None:
            raise SystemExit(f"{args.model} has no complete copy on disk.")
        print(path)
        return
    if args.command == "clean":
        model.remove_leftovers(args.model)
        return
    if args.command == "incomplete":
        model.incomplete_models()
        return
    if args.command == "cartoonize":
        try:
            images = model.cartoonize(args.image, args.style, args.strength, args.guidance, args.steps, args.seed,
                                      args.keep_size, args.memory)
        except (utils.BlockedImage, ValueError) as error:
            raise SystemExit(str(error))
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for image in images:
            utils.save_images([image], Path(args.output_folder) / f"cartoon_{image.info['style']}_{stamp}_s{image.info['seed']}.png")
        return

    options = {"steps": args.steps, "seed": args.seed, "memory": args.memory, "model": args.model}
    if args.guidance is not None:
        options["guidance_scale"] = args.guidance
    if "video" in args.command:
        options["seconds"] = args.seconds
        if args.command == "text2video":
            video = model.text2video(args.prompt, args.width, args.height, **options)
        else:
            video = model.text_image2video(args.prompt, args.image, args.resolution, **options)
        video.save(args.output)
        width, height = video.frames[0].size
        logger.info(f"Saved {args.output} ({width}x{height}, {len(video.frames) / video.fps:.1f} seconds)")
        return

    options["n"] = args.n
    if args.turbo and not args.model:
        options["model"] = utils.MODEL_TURBO
    if args.command == "text2image":
        images = model.text2image(args.prompt, args.width, args.height, **options)
    else:
        if args.strength is not None:
            options["strength"] = args.strength
        images = model.text_image2image(args.prompt, args.image, args.resolution, **options)
    utils.save_images(images, args.output)


if __name__ == "__main__":
    main()
