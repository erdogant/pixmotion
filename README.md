[![Python](https://img.shields.io/pypi/pyversions/pixmotion)](https://img.shields.io/pypi/pyversions/pixmotion)
[![Pypi](https://img.shields.io/pypi/v/pixmotion)](https://pypi.org/project/pixmotion/)
[![Docs](https://img.shields.io/badge/Sphinx-Docs-Green)](https://erdogant.github.io/pixmotion/)
[![LOC](https://sloc.xyz/github/erdogant/pixmotion/?category=code)](https://github.com/erdogant/pixmotion/)
[![Downloads](https://static.pepy.tech/personalized-badge/pixmotion?period=month&units=international_system&left_color=grey&right_color=brightgreen&left_text=PyPI%20downloads/month)](https://pepy.tech/project/pixmotion)
[![Downloads](https://static.pepy.tech/personalized-badge/pixmotion?period=total&units=international_system&left_color=grey&right_color=brightgreen&left_text=Downloads)](https://pepy.tech/project/pixmotion)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/erdogant/pixmotion/blob/master/LICENSE)
[![Forks](https://img.shields.io/github/forks/erdogant/pixmotion.svg)](https://github.com/erdogant/pixmotion/network)
[![Issues](https://img.shields.io/github/issues/erdogant/pixmotion.svg)](https://github.com/erdogant/pixmotion/issues)
[![Project Status](http://www.repostatus.org/badges/latest/active.svg)](http://www.repostatus.org/#active)
[![DOI](https://zenodo.org/badge/231843440.svg)](https://zenodo.org/badge/latestdoi/231843440)
[![Medium](https://img.shields.io/badge/Medium-Blog-black)](https://erdogant.github.io/pixmotion/pages/html/Documentation.html#medium-blog)
[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://erdogant.github.io/pixmotion/pages/html/Documentation.html#colab-notebook)
[![Donate](https://img.shields.io/badge/Support%20this%20project-grey.svg?logo=github%20sponsors)](https://erdogant.github.io/pixmotion/pages/html/Documentation.html#)

<div>
<a href="https://erdogant.github.io/pixmotion/">
  <img src="https://raw.githubusercontent.com/erdogant/pixmotion/master/docs/figs/logo.png"
       width="250"
       align="left" />
</a>
pixmotion is a Python package to create and edit images, and to make short videos, with a model you can switch.
It works with Stable Diffusion XL, FLUX.2, Qwen-Image and Wan, and picks a memory mode that fits your GPU. ⭐️Star it if you like it⭐️
</div>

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
| `plot` | Show the last images, or frames of the last video. |

---

### Resources and Links
- **Example Notebooks:** [Examples](https://erdogant.github.io/pixmotion/pages/html/Documentation.html)
- **Blog Posts:** [Medium](https://erdogant.github.io/pixmotion/pages/html/Documentation.html#medium-blog)
- **Documentation:** [Website](https://erdogant.github.io/pixmotion)
- **Bug Reports and Feature Requests:** [GitHub Issues](https://github.com/erdogant/pixmotion/issues)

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

##### Import Library
```python
import pixmotion
print(pixmotion.__version__)

# Import library
from pixmotion import pixmotion
```

##### Skills Installation

Developing with Agentic Skills with this library is possible.
The skills are bundled inside the `pixmotion` package. It is automatically available when you install pixmotion.
First install the library as depicted above. Then you can install the skill locally or globally for the harness you want:

```bash
pixmotion install skill --auto           # detect + install locally
pixmotion install skill --auto --global  # detect + install globally (~/)
pixmotion install skill --global         # install claude globally (default harness)
pixmotion install skill --harness opencode --global   # install opencode globally
pixmotion install skill --harness claude              # unchanged original behaviour
```

<hr>

### Examples

```python
from pixmotion import pixmotion

model = pixmotion(model='flux2-klein-4b', model_dir='D:/models')

fox = model.text2image('A red fox in the snow', seed=42)[0]
night = model.text_image2image('Make it night time', fox)[0]
night.save('night.png')
model.plot()

model.cartoonize('photo.png', style='comic')[0].save('comic.png')
model.text_image2video('The fox turns its head', fox, seconds=3).save('fox.mp4')
```

The model stays loaded between calls. Using another one, such as `model.text2image('A red fox', model='sdxl')`, replaces it.
Use one `pixmotion` object, because each object holds its own model in memory.

##### Command line

```bash
pixmotion models --model-dir D:/models
pixmotion text2image "A red fox in the snow" -o fox.png --model flux2-klein-4b --model-dir D:/models
pixmotion text_image2image "Make it night time" -i fox.png -o night.png
pixmotion text2video "A red fox runs through the snow" -o fox.mp4
pixmotion text_image2video "The fox turns its head" -i fox.png -o fox_moves.mp4 --seconds 3
pixmotion cartoonize -i photo.png --style all
```

Add `--help` after a command to see its options.

---

### Where models are stored

Set `model_dir` to the directory with your models. It is searched recursively before anything is downloaded:

* A complete copy of the chosen model is used as it is. `pixmotion models --model-dir ...` shows which ones are found.
* If the model is missing or its download was cut off, only the missing files are downloaded, into `model_dir`.

Two layouts are recognized: the Hugging Face cache (`models--Qwen--Qwen-Image-2.1`), and a folder in diffusers format that has
the name of the model (`Qwen-Image-2.1`, `Qwen--Qwen-Image-2.1` or `Qwen_Qwen-Image-2.1`). Single-file checkpoints are not used.
For a folder with another name, pass its path as `model`. Without `model_dir`, the Hugging Face cache is used.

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

For a model that needs a login, accept its terms on its Hugging Face page and run `hf auth login`.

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

<hr>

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
