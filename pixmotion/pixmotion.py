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

from pixmotion import cleanup, utils

import logging
logger = logging.getLogger(__name__)

# %%
class pixmotion():
    """Create and edit images, and make short videos, with a model you can switch."""

    def __init__(self, model=utils.DEFAULT_MODEL, video_model=utils.DEFAULT_VIDEO_MODEL, memory='auto', model_dir=None, base_model=None, quant='auto', plain_files=None):
        """Initialize pixmotion with user-defined parameters.

        The weights are loaded on the first call and stay loaded for later calls. Using another model replaces it.

        Parameters
        ----------
        model : str, default='qwen-2.1'
            Model for images: a name from pixmotion().models(), a Hugging Face id, or a local folder in diffusers format.
            Or a GGUF file with a compressed FLUX.2, Qwen-Image-2.1 or Wan model: its path, only its file name to search
            for it, or 'org/repo/name.gguf' to download it if it isn't there. With only 'org/repo-GGUF', quant chooses the file.
            With only 'gguf', the best GGUF file on disk for this GPU is used.
            A .safetensors file, such as those of ComfyUI, works the same way: a Stable Diffusion XL checkpoint, or a
            FLUX.2, Qwen-Image-2.1 or Wan model. Parts that are not in the file, such as the text encoder, come from the
            base model, and are downloaded if needed.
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
        base_model : str, default=None
            Only for GGUF and .safetensors files: the model it was made from, as a name from pixmotion().models(), a
            Hugging Face id, or a local folder. None recognizes it from the file.
        quant : str, default='auto'
            Only for model='gguf' and a repo with GGUF files, such as model='unsloth/FLUX.2-klein-4B-GGUF': the version to use, such as
            'Q4_K_M'. A higher number has a better quality and needs more memory. 'auto' uses the best one on disk that
            fits on the GPU, or else downloads the best one that fits. See gguf_versions().
        plain_files : bool, default=None
            How to save new downloads. None uses normal files if model_dir is set.
            - True: as normal files, which needs a model_dir. A GGUF or .safetensors file is saved in model_dir under its own
              name. Other models, and the parts that a GGUF file needs, such as the text encoder, go into a folder with the
              name of their model, such as 'Qwen-Image-2.1-Turbo'. You can move the file and the folder to other places in
              model_dir, but keep their names.
            - False: in the layout of the Hugging Face cache, with the data in 'blobs' folders. Models can share files.

        Returns
        -------
        object.

        Examples
        --------
        >>> from pixmotion import pixmotion
        >>> model = pixmotion(model='flux2-klein-4b', model_dir='D:/models/pixmotion')
        >>> fox = model.text2image('A red fox in the snow', seed=42)
        >>> night = model.text_image2image('Make it night time', fox)
        >>> model.show()
        >>> model.save('fox_night.png')
        >>> model.text_image2video('The fox turns its head', fox, seconds=3).save('fox.mp4')
        >>> # A GGUF file
        >>> model = pixmotion(model='flux-2-klein-4b-Q4_K_M.gguf', model_dir='D:/models')
        >>> # A Stable Diffusion XL checkpoint of ComfyUI
        >>> model = pixmotion(model='D:/ComfyUI/models/checkpoints/my_sdxl.safetensors')
        >>> # Choose the best GGUF file for this GPU
        >>> model = pixmotion(model='unsloth/FLUX.2-klein-4B-GGUF', model_dir='D:/models')
        >>> # The best GGUF file that is already on disk
        >>> model = pixmotion(model='gguf', model_dir='D:/models')

        References
        ----------
            * https://erdogant.github.io/pixmotion

        """
        if memory not in utils.MEMORY_MODES:
            raise ValueError(f"memory must be one of {utils.MEMORY_MODES}, got {memory!r}")
        if plain_files and model_dir is None:
            raise ValueError("plain_files=True needs a model_dir to save the files in")
        self.model = model
        self.video_model = video_model
        self.memory = memory
        self.model_dir = None if model_dir is None else Path(model_dir).expanduser()
        self.plain_files = model_dir is not None if plain_files is None else plain_files
        self.base_model = base_model
        self.quant = quant
        self.results = None
        self.pipe = None
        self._key = None
        self._filter = None
        self._single = {}
        self._names = {}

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
        PIL image, or a list of PIL images if n is more than 1.

        """
        model = self._resolve(model or self.model, memory)
        pipe = self.load(model, memory)
        width, height = width // 32 * 32, height // 32 * 32
        options = {"width": width, "height": height, "num_images_per_prompt": n, **options}
        self.results = self._run(pipe, model, prompt, steps, seed, options).images
        return self.results[0] if len(self.results) == 1 else self.results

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
        PIL image, or a list of PIL images if n is more than 1.

        """
        if isinstance(images, (str, Path, Image.Image)):
            images = [images]
        if not images:
            raise ValueError("Give at least one image")
        model = self._resolve(model or self.model, memory)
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
        return self.results[0] if len(self.results) == 1 else self.results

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
        model = self._resolve(model or self.video_model, memory, video=True)
        pipe = self.load(model, memory, video=True)
        default = self._preset(model).get("size", (832, 480))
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
        model = self._resolve(model or self.video_model, memory, video=True)
        pipe = self.load(model, memory, with_image=True, video=True)
        image = utils.open_image(image, keep_alpha=False)
        default = self._preset(model).get("size", (832, 480))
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
            self._filter = utils.load_filter(self.model_dir, self.plain_files)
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
        model = self._resolve(model, memory, video)
        key = (model, memory, with_image, video)
        if self._key == key:
            return self.pipe
        gpu = utils.gpu_gb()
        if gpu is None:
            raise RuntimeError(
                "No CUDA GPU found. Check that you have an NVIDIA GPU and a CUDA build of "
                "PyTorch: python -c \"import torch; print(torch.__version__, torch.cuda.is_available())\""
            )

        import torch
        from diffusers import DiffusionPipeline

        preset = self._preset(model, memory)
        repo, gguf = preset["repo"], preset.get("gguf")
        files = dict(preset.get("files", {}))  # the .safetensors file for each part
        chosen = (*files, "transformer") if gguf else tuple(files)
        files.update(self._same_weights(preset, chosen))
        replaced = tuple(dict.fromkeys((*chosen, *files)))
        try:
            source, load_options = self._locate(repo, preset.get("load", {}), without=replaced)
            cache = {k: v for k, v in load_options.items() if k == "cache_dir"}
            config = DiffusionPipeline.load_config(source, **cache)
        except OSError as error:
            raise RuntimeError(utils.access_help(repo, error) or (
                f"Could not read {repo} as a diffusers model. If it is private, log in first with login().\n{error}"
            )) from error
        if gguf and ("transformer" not in config or config.get("transformer_2", (None,))[0]):
            raise ValueError(f"GGUF files don't work with {repo}, because it doesn't have exactly one transformer.")
        absent = [part for part in files if not config.get(part, (None,))[0]]
        if absent or (files and config.get("transformer_2", (None,))[0]):
            raise ValueError(f"{model} doesn't fit {repo}, because that model has other parts. Set base_model to another one.")
        cls = utils.pipeline_class(repo, config, with_image, video)
        if self.pipe is not None and type(self.pipe) is cls and self._key[:2] == (model, memory):
            self._key = key  # one class does both tasks, so the loaded model fits
            return self.pipe
        self.unload()

        weights_dtype = getattr(torch, preset.get("dtype", "bfloat16"))
        dtype = weights_dtype
        if "AutoencoderKLWan" in config.get("vae", ()):  # this one needs full precision
            dtype = {"default": weights_dtype, "vae": torch.float32}

        if gguf:
            logger.info(f"Loading {gguf}, with the other parts of {repo}")
            settings = self._part_settings("transformer", repo, source, cache)
            load_options["transformer"] = utils.load_gguf(gguf, config["transformer"][1], settings, weights_dtype)
        for path in dict.fromkeys(files.values()):
            logger.info(f"Loading {', '.join(part for part in files if files[part] == path)} from {path}")
        if set(utils.CHECKPOINT_PARTS) <= set(replaced):  # the file has all weights, so only settings are needed
            load_options.pop("variant", None)
            if not Path(source).is_dir():
                from huggingface_hub import snapshot_download

                source = snapshot_download(repo, allow_patterns=["model_index.json", "*/config.json", "scheduler/*", "tokenizer*/*"], **cache)

        def load(quantization=None):
            quantization, parts, weights, last = quantization or {}, {}, None, None
            for part, path in sorted(files.items(), key=lambda item: str(item[1])):
                if path != last:
                    weights = None  # free the previous file first
                    weights, last = utils.read_weights(path, weights_dtype), path
                part_dtype = dtype.get(part, weights_dtype) if isinstance(dtype, dict) else dtype
                parts[part] = utils.load_part(weights, config[part][1], self._part_settings(part, repo, source, cache),
                                              part_dtype, quantization.get(part))
            others = {part: value for part, value in quantization.items() if part not in replaced}
            if others:
                from diffusers.quantizers import PipelineQuantizationConfig

                parts["quantization_config"] = PipelineQuantizationConfig(quant_mapping=others)
            return cls.from_pretrained(source, dtype=dtype, **load_options, **parts)

        mode, pipe = memory, None
        if mode == "auto":
            sizes = utils.model_sizes(preset)
            if sizes is None:  # unknown size: load into normal memory and measure
                pipe = load()
                parts = {
                    name: sum(p.numel() * p.element_size() for p in part.parameters()) / 1e9
                    for name, part in pipe.components.items()
                    if isinstance(part, torch.nn.Module)
                }
                sizes = {"total": sum(parts.values())}
                if gguf:
                    sizes["gguf"] = parts.pop("transformer")
                sizes["largest"] = max(parts.values())
            mode = utils.best_mode(gpu, working=preset.get("working", utils.WORKING_GB), **sizes)
            if mode is None:
                logger.warning(f"{model} is probably too large for this GPU. Run 'pixmotion models' for others.")
                mode = "4bit"
            logger.info(f"{model}: {sizes['total']:.0f} GB of weights, {gpu:.0f} GB GPU, memory mode: {mode}")

        if mode == "4bit":
            pipe = None  # drop the copy that was only measured
            gc.collect()
            pipe = load(utils.quantization(config, weights_dtype))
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
        self._report_leftovers(preset.get("base", model))
        return pipe

    def login(self, token=None, force=False):
        """Log in to Hugging Face, for models that need it, such as 'flux2-klein-9b' and 'flux2-dev'.

        You do this once: the login is saved on this computer, and other programs that use Hugging Face share it.
        Such a model also has terms, which you accept on its Hugging Face page with the same account.

        Parameters
        ----------
        token : str
            An access token from https://huggingface.co/settings/tokens. None shows a link and a code to log in with your
            browser. Don't save a token in a script or notebook that you share.
        force : bool
            True logs in again if you are logged in already, such as with another account.

        Returns
        -------
        Name of the Hugging Face account.

        Examples
        --------
        >>> model = pixmotion(model='flux2-klein-9b')
        >>> model.login()
        >>> model.text2image('A red fox in the snow')

        """
        return utils.login(token, force)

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
            A name from pixmotion().models(), a Hugging Face id, a local folder, or a GGUF or .safetensors
            file (see pixmotion). None uses the choice made at initialization.
        model_dir : str
            Directory to search recursively. None uses the choice made at initialization, and if that is None too,
            the known folders of the Hugging Face cache, ComfyUI, LM Studio, Stability Matrix and InvokeAI.

        Returns
        -------
        Path of the folder with a complete copy, or of the single file, or None. An incomplete copy is reported in a message.

        Examples
        --------
        >>> model = pixmotion(model_dir='D:/models')
        >>> model.find_model('flux2-klein-4b')

        """
        folders = self._folders(model_dir)
        try:
            model = utils.resolve_name(model or self.model, folders)
        except ValueError as error:
            logger.info(error)
            return None
        if model.lower() == 'gguf':
            found = self._best_gguf(folders) or self._best_gguf(folders, video=True)
            logger.info(f"The GGUF file that is used: {found}" if found else "No GGUF file with an image or video model was found.")
            return found
        if utils.is_gguf_repo(model):
            _, chosen, _ = self._choose_gguf(model, model_dir=model_dir)
            logger.info(f"{model} is in {chosen['path'].parent}" if chosen["path"] else f"{chosen['name']} of {model} was not found.")
            return chosen["path"]
        if utils.is_gguf(model) or utils.is_safetensors(model):
            found = utils.find_file(model, folders)
            logger.info(f"{model} is in {found.parent}" if found else f"{model} was not found.")
            return found
        preset = utils.preset(model)
        repo = preset["repo"]
        if Path(repo).is_dir():
            parts = utils._components(Path(repo))
            return Path(repo) if parts and not utils._missing_parts(Path(repo), parts) else None
        found, _ = utils.find_model(repo, folders, preset.get("load", {}).get("variant"))
        if found:
            logger.info(f"{repo} is in {found}")
            return found
        copy = utils.incomplete_copy(repo, folders)
        logger.info(f"{repo} is incomplete in {copy}" if copy else f"{repo} was not found.")
        shared = utils.same_weights(repo, folders, utils.list_files(folders, ".safetensors"))
        for path in dict.fromkeys(shared.values()):
            parts = ", ".join(part for part in shared if shared[part] == path)
            logger.info(f"{path} has the same weights, and is used for: {parts}")
        return None

    def gguf_versions(self, model=None, model_dir=None):
        """Show the versions of a GGUF model, how each one fits on this GPU, and which one is used.

        The number after Q is about how many bits are stored per weight. Higher is closer to the original model, and
        larger. The letters after K are the size within that number: S, M or L. Nothing is downloaded.

        Parameters
        ----------
        model : str
            Any GGUF model: the Hugging Face id of a repo, such as 'unsloth/FLUX.2-klein-4B-GGUF', one file in it, such as
            'unsloth/FLUX.2-klein-4B-GGUF/flux-2-klein-4b-Q4_K_M.gguf', a link to either, a file on disk, or 'gguf'. For a
            file on disk of which the repo is unknown, only the versions on disk are shown.
            None uses the choice made at initialization.
        model_dir : str
            Directory to search for versions that are on disk. See find_model.

        Returns
        -------
        list of dict with the version, name, gb, path (None if it is not on disk), mode (None if it is too large) and
        chosen of each one.

        Examples
        --------
        >>> model = pixmotion(model_dir='D:/models')
        >>> model.gguf_versions('unsloth/FLUX.2-klein-4B-GGUF')

        """
        folders = self._folders(model_dir)
        model = utils.resolve_name(model or self.model, folders)
        if model.lower() == 'gguf':
            path = self._best_gguf(folders) or self._best_gguf(folders, video=True)
            if path is None:
                raise ValueError("No GGUF file with an image or video model was found on disk. To see the versions of one that you can "
                                 "download, use for example gguf_versions('unsloth/FLUX.2-klein-4B-GGUF').")
            model = str(path)
        gpu = utils.gpu_gb()
        repo = None
        if utils.is_gguf_repo(model):
            repo = model
            versions, chosen, base = self._choose_gguf(repo, model_dir=model_dir)
        elif utils.is_gguf(model):
            path, split = Path(model).expanduser(), utils.split_name(model)
            if path.is_file():
                cached = next((folder.name for folder in path.parents if folder.name.startswith("models--")), None)
                split = cached and (cached.removeprefix("models--").replace("--", "/", 1), path.name)
            elif split is None:
                path = utils.find_file(model, folders)
                if path is None:
                    raise ValueError(f"{model} was not found. Give its path, or its Hugging Face id and file name, such as "
                                     "'unsloth/FLUX.2-klein-4B-GGUF/flux-2-klein-4b-Q4_K_M.gguf'.")
            repo = split and split[0]
            versions, chosen, base = self._choose_gguf(repo or path.name, model_dir=model_dir, name=split[1] if split else path)
        else:
            name = {preset["repo"]: name for name, preset in utils.MODELS.items()}.get(model, model)
            example = utils.GGUF_REPOS.get(name)
            hint = f"To see its GGUF versions, use gguf_versions('{example}')." if example else (
                "Use this with a GGUF model, such as gguf_versions('unsloth/FLUX.2-klein-4B-GGUF').")
            raise ValueError(f"{model} is not a GGUF model, so it has no versions such as Q4_K_M. {hint}")
        best = utils.choose_gguf(versions, base, gpu, self.memory) if gpu else chosen
        print(f"{repo or chosen['path']} (base model: {base})\nGPU: {f'{gpu:.0f} GB' if gpu else 'none found'}\n")
        print(f"{'version':<12}{'size':<10}{'on disk':<9}{'this GPU':<11}")
        for item in versions:
            item["chosen"] = item is chosen
            mode = (item["mode"] or "too large") if gpu else "-"
            size = f"{item['gb']:.1f} GB"
            line = f"{item['version']:<12}{size:<10}{'yes' if item['path'] else 'no':<9}{mode:<11}"
            note = "<- used" if item is chosen else "<- best for this GPU" if item is best and item["mode"] else ""
            print(f"{line}{note}".rstrip())
        print("\nA higher number after Q has a better quality and needs more memory.")
        if repo:
            print(f"To choose one yourself, use for example\npixmotion(model='{repo}/{best['name']}')")
        else:
            print("These are the versions on disk. To see all versions, use the Hugging Face id of the repo that the file came from.")
        return versions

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

    def organize(self, apply=False):
        """Turn the models in model_dir that are in the layout of the Hugging Face cache into normal files.

        Nothing is downloaded again. Afterwards every model is stored once, under its own name, and the models--... and
        blobs folders that it needed are removed. A model that can't be converted stays as it is, with all its data.

        Parameters
        ----------
        apply : bool
            False only shows what would be done, and changes nothing. True does it. Close other programs that use the
            models first, and don't use this while a download is running.

        Returns
        -------
        list of dict with the name, folder, action, target and reason of each model.

        Examples
        --------
        >>> model = pixmotion(model_dir='D:/models')
        >>> model.organize()
        >>> model.organize(apply=True)

        """
        from huggingface_hub import constants

        if self.model_dir is None:
            raise ValueError("organize() needs a model_dir, such as pixmotion(model_dir='D:/models').organize()")
        plan = cleanup.make_plan(self.model_dir)
        if Path(constants.HF_HUB_CACHE).resolve() in [cache.resolve() for cache in plan["caches"]]:
            raise ValueError(f"{constants.HF_HUB_CACHE} is the default Hugging Face cache, which other programs use too, so it is not changed.")
        found = [{key: item[key] for key in ("name", "folder", "action", "target", "reason")} for item in plan["models"]]
        if not plan["caches"]:
            print(f"All models in {self.model_dir} are normal files already.")
            return found
        cleanup.show_plan(plan, self.model_dir)
        if not apply:
            print(f"This frees {plan['gb']:.2f} GB. Nothing is changed yet. To do it, use organize(apply=True)")
            return found
        self.unload()  # Windows can't remove files that are in use
        self._single, self._names, self._filter = {}, {}, None
        done = cleanup.apply_plan(plan)
        failed = sum(item["action"] != "keep" for item in plan["models"]) - len(done)
        print(f"Done, except for {failed} model(s). See the messages above." if failed else f"Done. This freed {plan['gb']:.2f} GB.")
        return found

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
            print("To turn the models--... folders in model_dir into normal files, use organize().")
            print("For a models--... folder, 'hf cache rm' also frees weights that are stored in the shared blobs folder next "
                  "to it. Never delete that blobs folder itself, because other models use it.")
        return found

    def models(self):
        """List the models, how each one fits on this GPU, and which ones are on disk."""
        gpu = utils.gpu_gb()
        folders = self._folders()
        files = utils.list_files(folders, ".safetensors")
        shared = False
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
                variant = m.get("load", {}).get("variant")
                path, _ = utils.find_model(m["repo"], folders, variant)
                found = "yes" if path else "partial" if utils.incomplete_copy(m["repo"], folders) else "no"
                if not path and utils.same_weights(m["repo"], folders, files, variant):
                    found, shared = "shared", True
                print(f"{name:<16}{size:<10}{found:<9}{mode or 'too large':<11}{m['note']}")
            print()
        if shared:
            print("shared: files of another app, such as ComfyUI, have some or all of the weights. Only the rest is downloaded.\n")
        self._show_files(files, gpu, "Safetensors files")
        self._show_files(utils.list_files(folders, ".gguf"), gpu, "GGUF files")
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

    def _choose_gguf(self, repo, memory=None, model_dir=None, name=None):
        """Choose a file from a repo with GGUF files. Returns all versions, the chosen one, and the base model.

        With name, that file is chosen: its name in the repo, or its Path on disk if the repo is unknown.
        """
        folders = self._folders(model_dir)
        if isinstance(name, Path):
            versions, base = utils.gguf_versions_on_disk(name, folders)
            base = self.base_model or base
        else:
            versions, base = utils.gguf_versions(repo, folders, self.base_model, name)
        if base is None:
            raise ValueError(f"{repo} is not a FLUX.2, Qwen-Image-2.1 or Wan model that pixmotion recognizes. It may hold a language "
                             "model or only a text encoder, which can't make images. If it is an image or video model, set base_model to the Hugging Face id of the model it was made from.")
        gpu = utils.gpu_gb()
        best = utils.choose_gguf(versions, base, gpu or 0, memory or self.memory)
        if name:
            file = Path(name).name.lower()
            chosen = next((item for item in versions if Path(item["name"]).name.lower() == file), None)
            if chosen is None:
                raise ValueError(f"{repo} has no file {name}. Use one of {', '.join(item['name'] for item in versions)}.")
            return versions, chosen, base
        if self.quant.lower() != 'auto':
            chosen = next((item for item in versions if item["version"] == self.quant.upper()), None)
            if chosen is None:
                raise ValueError(f"{repo} has no version {self.quant}. Use one of {', '.join(item['version'] for item in versions)}.")
            return versions, chosen, base
        on_disk = [item for item in versions if item["path"] and (item["mode"] or not gpu)]
        chosen = utils.choose_gguf(on_disk, base, gpu or 0, memory or self.memory) if on_disk else best
        if gpu and chosen["mode"]:
            reason = f"the best one that fits on the {gpu:.0f} GB GPU"
        else:
            reason = "the smallest one, because " + (f"none fits on the {gpu:.0f} GB GPU" if gpu else "no GPU was found")
        if on_disk:
            reason = "already on disk"
            if gpu and best["mode"] and best["gb"] > chosen["gb"]:
                reason += f". {best['version']} has a better quality and fits too: set quant='{best['version']}' to download it"
        logger.info(f"Version {chosen['version']} of {repo} ({chosen['gb']:.1f} GB): {reason}.")
        return versions, chosen, base

    def _best_gguf(self, folders, memory=None, video=False):
        """The best GGUF file on disk for this GPU, or None. This is the largest one that fits, up to Q8.

        Models of which the other parts are on disk too come first, because the others need a large download.
        """
        groups = {}
        for path in utils.list_files(folders, ".gguf"):
            found = utils.gguf_base(path)
            base = self.base_model or found
            version = utils.gguf_version(path.name) or ""
            if found is None or utils.preset(found).get("video", False) != video:
                continue
            if self.base_model and self.base_model not in (found, utils.preset(found)["repo"]):
                continue
            if self.quant.lower() in ('auto', version.lower()):
                item = {"version": version, "gb": utils.size_gb(path.resolve()), "path": path}
                groups.setdefault(base, []).append(item)
        gpu = utils.gpu_gb() or 0
        best = [utils.choose_gguf(sorted(items, key=lambda item: item["gb"]), base, gpu, memory or self.memory)
                for base, items in groups.items()]
        for base, item in zip(groups, best):
            item["ready"] = utils.find_model(utils.preset(base)["repo"], folders, without=("transformer",))[0] is not None
        fits = [item for item in best if item["mode"]]
        chosen = max(fits, key=lambda item: (item["ready"], item["gb"])) if fits else min(best, key=lambda item: item["gb"], default=None)
        return chosen and chosen["path"]

    def _resolve(self, model, memory=None, video=False):
        """Complete a short name: 'gguf', or the name of a file without its extension. Others are returned as they are."""
        key = (str(model), video, self.base_model, self.quant)
        if key not in self._names:
            folders = self._folders() if utils.is_short_name(model) else []
            name = utils.resolve_name(model, folders)
            if name.lower() == 'gguf':
                path = self._best_gguf(folders, memory, video)
                if path is None:
                    kind, repo = ("video", "unsloth/Wan2.2-TI2V-5B-GGUF") if video else ("image", "unsloth/FLUX.2-klein-4B-GGUF")
                    raise ValueError(f"No GGUF file with a FLUX.2, Qwen-Image-2.1 or Wan {kind} model was found in "
                                     f"{self.model_dir or 'the folders of known apps'}. To download one, use for example '{repo}' as the model.")
                logger.info(f"Using {path.name}, the best GGUF file on disk for this GPU. models() shows the others.")
                name = str(path)
            self._names[key] = name
        return self._names[key]

    def _preset(self, model, memory=None):
        """The settings of a model. For a single file, those of its base model plus the path of the file."""
        is_repo = utils.is_gguf_repo(model)
        if not is_repo and not utils.is_gguf(model) and not utils.is_safetensors(model):
            return utils.preset(model)
        key = (str(model), self.base_model, self.quant)
        if key not in self._single:
            if is_repo:
                _, chosen, _ = self._choose_gguf(model, memory)
                model = chosen["path"] or f"{model}/{chosen['name']}"
            path = utils.find_file(model, self._folders()) or utils.download_file(model, self.model_dir, self.plain_files)
            gguf = utils.is_gguf(path)
            if (utils.read_gguf if gguf else utils.read_safetensors)(path) is None:
                raise ValueError(f"{path} is cut off or damaged. Download it again.")
            unknown = set() if gguf else utils.compression(path) - utils.UNPACKABLE
            if unknown:
                raise ValueError(f"{path.name} is compressed as {', '.join(sorted(unknown))}, which only works in ComfyUI. "
                                 "Use the bf16, fp16, fp8 or int8 version, or a GGUF file.")
            base = self.base_model or (utils.gguf_base if gguf else utils.safetensors_base)(path)
            if base is None:
                raise ValueError(f"{path.name} is not a {'' if gguf else 'Stable Diffusion XL, '}FLUX.2, Qwen-Image-2.1 or Wan model "
                                 "that pixmotion recognizes. If it is an image or video model, set base_model to the Hugging Face id of the model it was made from.")
            preset = utils.preset(base)
            if gguf and base in utils.MODELS and "transformer" not in preset:
                raise ValueError(f"GGUF files don't work with {base}.")
            files = {"gguf": path} if gguf else {"files": {part: path for part in utils.safetensors_parts(path)}}
            self._single[key] = {**preset, **files, "base": base}
        return self._single[key]

    def _same_weights(self, preset, without):
        """The files of other apps to use instead of downloading the same weights, as {part: path}."""
        repo = preset["repo"]
        if repo not in utils.SAME_WEIGHTS:
            return {}
        folders = self._folders()
        files = utils.list_files(folders, ".safetensors")
        return utils.same_weights(repo, folders, files, preset.get("load", {}).get("variant"), without)

    def _part_settings(self, part, repo, source, cache):
        """The folder with the config.json of one part of the base model."""
        settings = Path(source) / part / "config.json"
        if not settings.is_file():
            from huggingface_hub import hf_hub_download

            settings = Path(hf_hub_download(repo, f"{part}/config.json", **cache))
        return settings.parent

    def _show_files(self, files, gpu, title):
        """Print the single files on disk that can be used, for models()."""
        gguf = title.startswith("GGUF")
        bases = {path: (utils.gguf_base if gguf else utils.safetensors_base)(path) for path in files}
        known = [path for path in files if bases[path]]
        width = max([len(title), *(len(path.name) for path in known)]) + 2
        if known:
            print(f"{title:<{width}}{'size':<10}{'this GPU':<11}base model")
        for path in known:
            preset = {**utils.preset(bases[path]), **({"gguf": path} if gguf else {})}
            sizes = utils.model_sizes(preset)
            mode = utils.best_mode(gpu, working=preset.get("working", utils.WORKING_GB), **sizes) or "too large" if gpu and sizes else "-"
            note = ""
            if not gguf and (unknown := utils.compression(path) - utils.UNPACKABLE):
                mode, note = "no", f" (compressed as {', '.join(sorted(unknown))}, only for ComfyUI)"
            print(f"{path.name:<{width}}{f'{utils.size_gb(path.resolve()):.1f} GB':<10}{mode:<11}{bases[path]}{note}")
        if gguf and len(known) < len(files):
            print(f"{len(files) - len(known)} other .gguf file(s) can't be used, such as language models or files that are cut off.")
        if known or (gguf and files):
            print()

    def _locate(self, repo, load_options, without=()):
        """Use a complete copy on disk, or else finish or start the download. Returns the source and the load options.

        The parts in without may be missing.
        """
        load_options = dict(load_options)
        if Path(repo).exists():
            return repo, load_options
        folders = self._folders()
        found, variant = utils.find_model(repo, folders, load_options.get("variant"), without=without)
        if found:
            logger.info(f"Using {repo} from {found}")
            if self.plain_files and utils.in_hf_cache(found):
                logger.info("To turn older downloads like this one into normal files, use organize()")
            load_options.pop("variant", None)
            if variant:
                load_options["variant"] = variant
            return str(found), load_options
        if self.plain_files:
            plain = utils.download_model(repo, self.model_dir, folders, load_options.get("variant"), without)
            if plain:
                source, variant = plain
                load_options.pop("variant", None)
                return str(source), {**load_options, **({"variant": variant} if variant else {})}
        cache_dir = utils.download_dir(repo, self.model_dir, folders)
        if cache_dir:
            load_options["cache_dir"] = str(cache_dir)
        copy = utils.incomplete_copy(repo, folders)
        target = cache_dir or "the Hugging Face cache"
        if copy is None:
            logger.info(f"{'The other parts of ' if without else ''}{repo} {'were' if without else 'was'} not found. "
                        f"Downloading {'them' if without else 'it'} to {target}")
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

        preset = self._preset(model)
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
        fps = self._preset(model).get("fps", 24)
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
    folder.add_argument("--plain-files", action=argparse.BooleanOptionalAction, help="save downloads as normal files, instead of in the layout of the "
                        "Hugging Face cache (default: normal files with --model-dir)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("prompt")
    common.add_argument("-m", "--model", help="a name from 'models', a Hugging Face id, a GGUF or .safetensors file, or gguf for the best GGUF file on disk")
    common.add_argument("--base-model", help="for a GGUF or .safetensors file that isn't recognized: the model it was made from")
    common.add_argument("--quant", default="auto", help="for a repo with GGUF files: the version, such as Q4_K_M (default: the best one that fits)")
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
    login = commands.add_parser("login", help="log in to Hugging Face, for models that need it")
    login.add_argument("--force", action="store_true", help="log in again, such as with another account")
    commands.add_parser("models", parents=[folder], help="list the models and what fits on this GPU")
    find = commands.add_parser("find", parents=[folder], help="check whether a model is already on disk")
    find.add_argument("model", help="a name from 'models', a Hugging Face id, or a GGUF or .safetensors file")
    versions = commands.add_parser("versions", parents=[folder], help="show the versions of a repo with GGUF files, and which one fits best")
    versions.add_argument("model", help="a Hugging Face id, such as unsloth/FLUX.2-klein-4B-GGUF")
    commands.add_parser("incomplete", parents=[folder], help="show incomplete models and leftovers that you can delete")
    organize = commands.add_parser("organize", parents=[folder], help="turn older downloads in --model-dir into normal files, without downloading them again")
    organize.add_argument("--apply", action="store_true", help="do it, instead of only showing what would be done")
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

    if args.command == "login":
        utils.login(force=args.force)
        return
    if args.plain_files and not args.model_dir:
        parser.error("--plain-files needs --model-dir")
    model = pixmotion(model_dir=args.model_dir, base_model=getattr(args, "base_model", None), quant=getattr(args, "quant", "auto"),
                      plain_files=args.plain_files)
    if args.command == "versions":
        model.gguf_versions(args.model)
        return
    if args.command == "models":
        model.models()
        return
    if args.command == "find":
        path = model.find_model(args.model)
        if path is None:
            raise SystemExit(f"{args.model} has no complete copy on disk.")
        print(path)
        return
    if args.command == "organize":
        if not args.model_dir:
            parser.error("organize needs --model-dir")
        model.organize(args.apply)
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
        model.text2image(args.prompt, args.width, args.height, **options)
    else:
        if args.strength is not None:
            options["strength"] = args.strength
        model.text_image2image(args.prompt, args.image, args.resolution, **options)
    utils.save_images(model.results, args.output)


if __name__ == "__main__":
    main()
