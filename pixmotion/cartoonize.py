"""
Redraw a picture as a cartoon (SDXL img2img).

Examples:
  python cartoonize.py --image data/photo.png --style comic
  python cartoonize.py --image data/photo.png --style all --seed 42

Styles are a fixed list rather than free text, and every input and output image
goes through a content filter. Keep both when you put this behind a service:
users will upload pictures of other people, including children.
"""

import argparse
import math
import os
import secrets
from datetime import datetime

os.environ.setdefault("XFORMERS_FORCE_DISABLE_TRITON", "1")

import numpy as np
import torch
from PIL import Image, ImageOps

# Complete repo: UNet, VAE and both text encoders are all included.
MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
FILTER_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

TARGET_PIXELS = 1024 * 1024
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


class BlockedImage(Exception):
    """Raised when the content filter flags an image."""


def strength_value(text):
    value = float(text)
    if not MIN_STRENGTH <= value <= MAX_STRENGTH:
        raise argparse.ArgumentTypeError(
            f"must be between {MIN_STRENGTH} and {MAX_STRENGTH}"
        )
    return value


def parse_args():
    p = argparse.ArgumentParser(description="Redraw a picture as a cartoon.")
    p.add_argument("--image", required=True)
    p.add_argument("--style", choices=[*STYLES, "all"], default="cartoon")
    p.add_argument("--strength", type=strength_value, default=0.5,
                   help="Lower stays closer to the picture, higher is more cartoon-like.")
    p.add_argument("--guidance", type=float, default=7.0)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--keep-size", action="store_true",
                   help="Resize the result back to the original resolution.")
    p.add_argument("--output-folder", default="output")
    return p.parse_args()


def fit_size(width, height, target=TARGET_PIXELS, multiple=8):
    scale = math.sqrt(target / (width * height))
    return tuple(
        max(multiple, round(side * scale / multiple) * multiple)
        for side in (width, height)
    )


def load_filter():
    from diffusers.pipelines.stable_diffusion.safety_checker import (
        StableDiffusionSafetyChecker,
    )
    from transformers import CLIPImageProcessor

    processor = CLIPImageProcessor.from_pretrained(FILTER_ID, subfolder="feature_extractor")
    checker = StableDiffusionSafetyChecker.from_pretrained(FILTER_ID, subfolder="safety_checker")
    return processor, checker.eval()


def check_image(image, content_filter, label):
    """Stop if the filter flags the image."""
    processor, checker = content_filter
    pixels = processor(images=image, return_tensors="pt").pixel_values
    array = np.asarray(image, dtype=np.float32)[None] / 255.0
    with torch.inference_mode():
        _, flagged = checker(images=array.copy(), clip_input=pixels)
    if any(flagged):
        raise BlockedImage(f"The {label} was blocked by the content filter.")


def load_pipeline():
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLImg2ImgPipeline

    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, use_karras_sigmas=True
    )
    pipe.enable_model_cpu_offload()  # fits on smaller GPUs
    return pipe


def main():
    args = parse_args()
    if not os.path.isfile(args.image):
        raise FileNotFoundError(f"Input image not found: {args.image}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    os.makedirs(args.output_folder, exist_ok=True)

    # exif_transpose keeps phone photos the right way up
    original = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    image = original.resize(fit_size(*original.size), Image.Resampling.LANCZOS)

    content_filter = load_filter()
    check_image(image, content_filter, "input picture")

    pipe = load_pipeline()
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for style in (STYLES if args.style == "all" else [args.style]):
        print(f"Drawing style '{style}' (seed {seed}, strength {args.strength})...")
        result = pipe(
            prompt=f"{STYLES[style]}, {KEEP}",
            negative_prompt=NEGATIVE,
            image=image,
            strength=args.strength,
            guidance_scale=args.guidance,
            num_inference_steps=args.steps,
            generator=torch.Generator("cpu").manual_seed(seed),
        ).images[0]

        try:
            check_image(result, content_filter, f"'{style}' result")
        except BlockedImage as error:
            print(f"Not saved: {error}")
            continue

        if args.keep_size:
            result = result.resize(original.size, Image.Resampling.LANCZOS)
        path = os.path.join(args.output_folder, f"cartoon_{style}_{stamp}_s{seed}.png")
        result.save(path)
        print("Saved:", path)


if __name__ == "__main__":
    try:
        main()
    except BlockedImage as error:
        raise SystemExit(str(error))
