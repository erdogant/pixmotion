<div align="center">

<a href="https://github.com/erdogant/pixmotion">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/erdogant/pixmotion/main/docs/figs/logo_dark.png">
    <img src="https://raw.githubusercontent.com/erdogant/pixmotion/main/docs/figs/logo.png" alt="pixmotion" width="280">
  </picture>
</a>

**Create images, edit them, and bring them to life as short videos, on your own GPU.**

[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://github.com/erdogant/pixmotion/blob/main/pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/erdogant/pixmotion/blob/main/LICENSE)
[![Tests](https://github.com/erdogant/pixmotion/actions/workflows/pytest.yml/badge.svg)](https://github.com/erdogant/pixmotion/actions/workflows/pytest.yml)
[![Stars](https://img.shields.io/github/stars/erdogant/pixmotion)](https://github.com/erdogant/pixmotion/stargazers)
[![Forks](https://img.shields.io/github/forks/erdogant/pixmotion.svg)](https://github.com/erdogant/pixmotion/network)
[![Issues](https://img.shields.io/github/issues/erdogant/pixmotion.svg)](https://github.com/erdogant/pixmotion/issues)
[![Project Status](https://www.repostatus.org/badges/latest/active.svg)](https://www.repostatus.org/#active)
[![Donate](https://img.shields.io/badge/Support%20this%20project-grey.svg?logo=github%20sponsors)](https://github.com/sponsors/erdogant)

pixmotion is a Python package to create and edit images, and to make short videos, from a text prompt.
The functions stay the same when you change the model, so you can switch between Stable Diffusion XL, FLUX.2, Qwen-Image and Wan
when one is too large or too small for your GPU. It also picks a memory mode that should fit.

⭐️ Star it if you like it ⭐️

</div>

```python
from pixmotion import pixmotion

model = pixmotion(model='flux2-klein-4b')
fox = model.text2image('A red fox in the snow', seed=42)
fox.save('fox.png')

model.text_image2video('The fox turns its head', fox, seconds=3).save('fox.mp4')
```

**Contents:** [Features](#key-features) · [Installation](#installation) · [Examples](#examples) · [Command line](#command-line) · [Models](#choose-a-model) · [Model storage](#where-models-are-stored) · [Safetensors files](#safetensors-files) · [GPU memory](#gpu-memory)

---

### Key Features

| Method | Description |
|--------|-------------|
| `text2image` | Create images from a text prompt. |
| `text_image2image` | Edit or combine images with a text prompt. |
| `text2video` | Create a short video from a text prompt. |
| `text_image2video` | Bring an image to life with a text prompt. |
| `cartoonize` | Redraw a picture as a cartoon, in a fixed set of styles and with a content filter. |
| `models` | List the models, and which ones fit on your GPU. |
| `gguf_versions` | Show the versions of a GGUF model, and which one fits best on your GPU. |
| `find_model` | Check whether a model is already on disk. |
| `incomplete_models` | Show incomplete models and leftover files that you can delete. |
| `remove_leftovers` | Remove the leftover download files of a complete model. |
| `organize` | Turn older downloads into normal files, so that every model is stored once. |
| `show` | Show the last images, or frames of the last video. |
| `login` | Log in to Hugging Face, for models that need it. |
| `unload` | Free the GPU memory. |

---

### Installation

You need an NVIDIA GPU and Python 3.11 or newer. The first file installs PyTorch with GPU support.

```bash
conda create -n env_pixmotion python=3.12 -y
conda activate env_pixmotion

git clone https://github.com/erdogant/pixmotion
cd pixmotion
python -m pip install -r requirements-gpu.txt
python -m pip install .
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line should print `2.16.0+cu132 True`. If it prints `False`, update your NVIDIA driver.

---

### Examples

```python
from pixmotion import pixmotion

# See which models fit on your GPU, and which ones are already on disk
model = pixmotion(model='flux2-klein-4b', model_dir='D:/models')
model.models()
```

##### Download a new model

A model is downloaded the first time you use it. To do that beforehand, for example with Qwen-Image-2.1 (33 GB):

```python
model = pixmotion(model='qwen-2.1', model_dir='D:/models')
model.find_model()   # the folder if it is already there, or None
model.load()         # download what is missing, and load the model
```

If the download is interrupted, run it again to resume. For a model that is not in the [list](#choose-a-model), use its
Hugging Face id, such as `model='Tongyi-MAI/Z-Image-Turbo'` (33 GB).

To only download it, without loading it on the GPU:

```bash
hf download Qwen/Qwen-Image-2.1 --local-dir D:/models/Qwen-Image-2.1
```

##### Use a GGUF file

A `.gguf` file holds a compressed version of a FLUX.2, Qwen-Image-2.1 or Wan model, so it needs less memory and a smaller download.
Pass it as the model, and use all methods as usual:

```python
# A file on disk: its path, or only its name to search for it in model_dir
model = pixmotion(model='flux-2-klein-4b-Q4_K_M.gguf', model_dir='D:/models')

# From Hugging Face: org/repo/file. It is downloaded if it isn't in model_dir yet
model = pixmotion(model='unsloth/FLUX.2-klein-4B-GGUF/flux-2-klein-4b-Q4_K_M.gguf', model_dir='D:/models')

model.text2image('A red fox in the snow', seed=42).save('fox.png')
```

`model.models()` lists the GGUF files that it finds and can use.

Most repos have several versions of the same model, such as Q4_K_M and Q8_0. Give only the name of the repo to use the best one
that fits on your GPU, and see all versions with `gguf_versions`:

```python
model = pixmotion(model='unsloth/FLUX.2-klein-4B-GGUF', model_dir='D:/models')   # quant='auto' is the default
model.gguf_versions()   # size, memory mode, what is on disk, and which one is used. Works for a single file too

# Or choose one yourself
model = pixmotion(model='unsloth/FLUX.2-klein-4B-GGUF', quant='Q4_K_M', model_dir='D:/models')
```

To use the best GGUF file that is already on disk, without giving a name:

```python
model = pixmotion(model='gguf', model_dir='D:/models')
model.find_model()   # shows which file is used
```

This is the largest file that fits on your GPU, up to Q8. Models of which the other parts are on disk too come first.
For videos, use `video_model='gguf'`.

It is saved as a normal file that you can [organize yourself](#normal-files).

See [GGUF files](#gguf-files) for what else is downloaded.

##### Use a .safetensors file, such as those of ComfyUI

A Stable Diffusion XL checkpoint, or a FLUX.2, Qwen-Image-2.1 or Wan model, works the same way as a GGUF file:

```python
model = pixmotion(model='D:/ComfyUI/models/checkpoints/my_sdxl.safetensors')

# Or only its name, to search for it in model_dir or in the folders of ComfyUI and other apps
model = pixmotion(model='my_sdxl.safetensors')
```

You don't need to download a model twice. If ComfyUI already has the files of `sdxl`, `qwen-2.1` or another model in the
[list](#choose-a-model), pixmotion uses them and only downloads the rest. See [Safetensors files](#safetensors-files).

##### Create and edit images

```python
fox = model.text2image('A red fox in the snow', seed=42)
night = model.text_image2image('Make it night time', fox)
model.show()
model.save('night.png')
```

With `n=4` you get four images, as a list.

`model.save()` saves the last result of any method, images or video. Several images each get their own file.

##### Make a video

```python
# From text
model.text2video('A red fox runs through the snow', seconds=3).save('fox.mp4')

# From an image, which becomes the first frame
model.text_image2video('The fox turns its head', fox, seconds=3).save('fox_moves.mp4')
```

Videos have no sound, and the models are made for clips of about 5 seconds.

##### Turn a picture into a cartoon

```python
model.cartoonize('photo.png', style='all')
model.show()
model.save('cartoon.png')   # cartoon_anime.png, cartoon_comic.png, ...
```

The styles are `cartoon`, `anime`, `comic`, `3d` and `storybook`. `all` makes one of each.

##### Switch models

```python
model.text2image('A red fox in the snow', model='sdxl')
```

The model stays loaded between calls, and using another one replaces it.
Use one `pixmotion` object, because each object holds its own model in memory. `model.unload()` frees the memory.

---

### Command line

```bash
pixmotion login
pixmotion models --model-dir D:/models
pixmotion find flux2-klein-4b --model-dir D:/models
pixmotion versions unsloth/FLUX.2-klein-4B-GGUF --model-dir D:/models
pixmotion incomplete
pixmotion clean flux2-klein-4b --model-dir D:/models
pixmotion organize --model-dir D:/models
pixmotion text2image "A red fox in the snow" -o fox.png --model flux2-klein-4b --model-dir D:/models
pixmotion text2image "A red fox in the snow" -o fox.png --model flux-2-klein-4b-Q4_K_M.gguf --model-dir D:/models
pixmotion text_image2image "Make it night time" -i fox.png -o night.png
pixmotion text2video "A red fox runs through the snow" -o fox.mp4
pixmotion text_image2video "The fox turns its head" -i fox.png -o fox_moves.mp4 --seconds 3
pixmotion cartoonize -i photo.png --style all
```

Add `--help` after a command to see its options.

---

### Choose a model

| Model | Download | Makes | License |
|---|---|---|---|
| `sdxl` | 7 GB | images, repaints one input image and doesn't follow edit instructions | OpenRAIL++ |
| `flux2-klein-4b` | 16 GB | images and edits, 4 steps | Apache 2.0, commercial use allowed |
| `qwen-2.1-turbo` | 32 GB | images and edits, 8 steps | non-commercial |
| `qwen-2.1` (default) | 33 GB | images and edits, 40 steps | non-commercial |
| `flux2-klein-9b` | 35 GB | images and edits, 4 steps, needs a login | non-commercial |
| `flux2-dev` | 113 GB | images and edits, 50 steps, needs a login | non-commercial |
| `wan2.1-1.3b` | 29 GB | video from text, 480p | Apache 2.0, commercial use allowed |
| `wan2.2-5b` (default) | 34 GB | video from text or an image, 720p | Apache 2.0, commercial use allowed |

You can also pass the Hugging Face id of another model, if it is in diffusers format and its type is supported.
To add a name of your own, add an entry to `MODELS` at the top of `pixmotion/utils.py`.

##### Models that need a login

Accept the terms of the model on its Hugging Face page, such as [FLUX.2-klein-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B),
and log in once with the same account:

```python
model = pixmotion(model='flux2-klein-9b')
model.login()   # shows a link and a code to log in with your browser
```

On the command line, use `pixmotion login`. With an [access token](https://huggingface.co/settings/tokens), use `model.login(token='hf_...')`
or set the environment variable `HF_TOKEN`. GGUF files of these models need the login too, for their other parts.

---

### Where models are stored

Set `model_dir` to the directory with your models. It is searched recursively before anything is downloaded:

* A complete copy of the chosen model is used as it is. `pixmotion models --model-dir ...` shows which ones are found.
* If the model is missing, it is downloaded into `model_dir`.
* If its download was cut off, you get a message and the download is resumed. Finished files are kept, and a file that was
  cut off halfway starts again.

Without `model_dir`, these folders are searched, and downloads go into the Hugging Face cache:

| App | Folder |
|---|---|
| Hugging Face | the cache, also if you moved it with `HF_HOME` or `HF_HUB_CACHE` |
| ComfyUI | the shared models folder of Comfy Desktop (on Windows on any drive), its installs, and `ComfyUI/models` in your home or Documents folder |
| LM Studio | the folder chosen in its settings, or `.lmstudio/models` |
| Stability Matrix | `Models` in its data folder |
| InvokeAI | `invokeai/models`, or the folder in `INVOKEAI_ROOT` |

Check whether a model is there, or find what you can delete to free space:

```python
model.find_model('flux2-klein-4b')   # the folder, or None
model.incomplete_models()            # shows folders and sizes, deletes nothing
model.remove_leftovers('flux2-klein-4b')   # removes partial files of old downloads, if the model is complete
```

Two layouts are recognized: the Hugging Face cache (`models--Qwen--Qwen-Image-2.1`), and a folder in diffusers format that has
the name of the model (`Qwen-Image-2.1`, `Qwen--Qwen-Image-2.1` or `Qwen_Qwen-Image-2.1`).
For a folder with another name, pass its path as `model`. Single files are found too, see below.

##### Normal files

Downloads into `model_dir` are normal files:

```
D:/models/
  flux-2-klein-4b-Q8_0.gguf    a GGUF file, which draws the image
  FLUX.2-klein-4B/             the other parts that it needs: text encoder, VAE and settings
```

- You can move the file and the folder to other places in `model_dir`. They are found again, as long as you keep their names.
- Parts that several models have in common are stored once for each model.
- Without an internet connection, give the name of the GGUF file as `model`, not the name of its repo.
- A small hidden `.cache` folder holds download details. You can delete it when no download is running.

Without `model_dir`, or with `plain_files=False`, downloads use the layout of the Hugging Face cache: the data is in `blobs`
folders, and the `models--...` folders mostly hold links to it.

##### Clean up older downloads

Earlier versions of pixmotion used that layout in `model_dir` too. Those models still work, and you can turn them into normal
files without downloading them again:

```python
model = pixmotion(model_dir='D:/models')
model.organize()             # shows what it would do, and changes nothing
model.organize(apply=True)   # does it
```

Every file first gets its normal name. Then the `models--...` folders are removed, and the data in `blobs` that no other model
uses. Models that pixmotion can't use, such as language models, stay as they are. Don't use this during a download.

---

### Safetensors files

ComfyUI stores a model as one or more `.safetensors` files, in `checkpoints`, `diffusion_models`, `text_encoders` and `vae`.
pixmotion reads them where they are, without copying them:

| Model | Used from single files | Always downloaded |
|---|---|---|
| Stable Diffusion XL | the whole checkpoint | small settings files |
| FLUX.2 klein, Qwen-Image-2.1, Wan 2.1 1.3B and Wan 2.2 5B | the transformer and the text encoder | the VAE and settings files, 0.2 to 3 GB |

- With a name such as `model='qwen-2.1'`, the original files of ComfyUI are recognized by their file name, such as
  `qwen_image_2.1_bf16.safetensors` and `qwen3vl_8b_bf16.safetensors`. `model.models()` shows `shared` for these models.
- Fine-tuned versions are only used if you pass the file as `model`. For a fast version of Stable Diffusion XL, such as Turbo or
  Lightning, also set `steps` and `guidance_scale` as its page recommends.
- Compressed files with `fp8` or `int8` in their name work, but are unpacked first. So they save disk space, not memory. Such a
  transformer is only used if you pass it as `model`. To save memory, use `memory='4bit'` or a GGUF file.
- Files with `fp4`, `nvfp4` or `w4a8` in their name only work in ComfyUI, as do LoRA files, Stable Diffusion 1.5 and v-prediction models.

---

### GGUF files

A GGUF file only replaces the transformer, the part that draws the image. The text encoder and the other smaller parts come from
the base model, which pixmotion recognizes from the file. If they are not on disk yet, they are downloaded without the original transformer:

| Base model | GGUF file with Q4_K_M | Other parts |
|---|---|---|
| `flux2-klein-4b` | 2.6 GB | 8 GB |
| `flux2-klein-9b` | 5.7 GB | 17 GB, needs a login |
| `flux2-dev` | 20 GB | 48 GB, needs a login |
| `qwen-2.1`, `qwen-2.1-turbo` | 4.2 GB | 18 GB |
| `wan2.1-1.3b` | 1.0 GB | 23 GB |
| `wan2.2-5b` | 3.4 GB | 14 GB |

- The number after Q is about how many bits are stored per weight. Q2 and Q3 are the smallest but lose the most quality, Q4_K_M is
  a good middle, and Q8 is close to the original. S, M and L are the size within that number.
- `quant='auto'` uses the best version on disk that fits. If there is none, it downloads the largest one that fits, up to Q8. It
  tells you which one it chose. F16 is twice as large as Q8 for almost the same quality, so it is not chosen by itself.
- The memory mode `4bit` compresses the text encoder too.
- The name of a Turbo or base version should contain `turbo` or `base`, so keep the original file name.
- If a file isn't recognized, such as one of another model, set the model it was made from: `pixmotion(model='my.gguf', base_model='org/name')`.
- Language models (most files of LM Studio), text encoders and Stable Diffusion XL as `.gguf` can't be used.

---

### GPU memory

`memory="auto"` picks the best mode that should fit. The limits are estimates.

- `full`: everything on the GPU, fastest
- `offload`: one part on the GPU at a time, the rest in normal memory
- `4bit`: offload plus compressed weights, slight quality loss

If you run out of memory, try a smaller model or a smaller size, such as `width=768, height=768`.
For video, `width=832, height=480, seconds=2` helps most, and is also much faster.

### Transparent images

Only the Qwen models can do this. Use this prompt form and save as PNG:
"This is an RGBA image with transparency. A cute dragon sticker. The image has alpha channel and the background is transparent."

---

### Contributors
Setting up and maintaining pixmotion has been possible thanks to users and contributors. Thanks to:

<p align="left">
  <a href="https://github.com/erdogant/pixmotion/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=erdogant/pixmotion" />
  </a>
</p>

### Maintainer
* Erdogan Taskesen, github: [erdogant](https://github.com/erdogant)
* Contributions are welcome.
* Yes! This library is entirely **free** but it runs on coffee! :) Feel free to support with a <a href="https://erdogant.github.io/donate/?currency=USD&amount=5">Coffee</a>.

[![Buy me a coffee](https://img.buymeacoffee.com/button-api/?text=Buy+me+a+coffee&emoji=&slug=erdogant&button_colour=FFDD00&font_colour=000000&font_family=Cookie&outline_colour=000000&coffee_colour=ffffff)](https://www.buymeacoffee.com/erdogant)
