# Images and short videos with a model you can switch

`qwen_image.py` has four functions: `text2image`, `text_image2image`, `text2video` and `text_image2video`.

## Install (Windows, NVIDIA GPU, Python 3.11 or newer)

Run these in the folder that holds `requirements.txt`:

```
conda create -n qwen python=3.12 -y
conda activate qwen
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line should print `2.16.0+cu132 True`. If it prints `False`, update your NVIDIA driver.

A model downloads the first time you use it, to `C:\Users\<you>\.cache\huggingface`.
Set the `HF_HOME` environment variable first to store the files on another drive.

## Choose a model

`python qwen_image.py models` lists the models and shows which ones fit on your GPU. Then pass the name with `--model`.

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
To add a name of your own, add an entry to `MODELS` at the top of the script.

For a model that needs a login, accept its terms on its Hugging Face page and run `hf auth login`.

## Command line

```
python qwen_image.py text2image "A red fox in the snow" -o fox.png --model flux2-klein-4b
python qwen_image.py text_image2image "Make it night time" -i fox.png -o night.png --model flux2-klein-4b
python qwen_image.py text_image2image "Put the person from image 1 in the room from image 2" -i person.jpg room.jpg -o both.png
python qwen_image.py text2video "A red fox runs through the snow" -o fox.mp4
python qwen_image.py text_image2video "The fox turns its head" -i fox.png -o fox_moves.mp4 --seconds 3
```

Add `--help` after a command to see its options.

## Python

```python
from qwen_image import text2image, text_image2image, text2video, text_image2video

fox = text2image("A red fox in the snow", seed=42, model="flux2-klein-4b")[0]
night = text_image2image("Make it night time", fox, model="flux2-klein-4b")[0]
night.save("fox_night.png")

text_image2video("The fox turns its head", fox, seconds=3).save("fox_moves.mp4")
```

The model stays loaded between calls. Using another model replaces it.

## GPU memory

`--memory auto` picks the best mode that should fit. The limits are estimates.

- `full`: everything on the GPU, fastest
- `offload`: one part on the GPU at a time, the rest in normal memory
- `4bit`: offload plus compressed weights, slight quality loss

If you run out of memory, try a smaller model or a smaller size, such as `--width 768 --height 768`.
For video, `--width 832 --height 480 --seconds 2` helps most, and is also much faster.

## Transparent images

Only the Qwen models can do this. Use this prompt form and save as PNG:
"This is an RGBA image with transparency. A cute dragon sticker. The image has alpha channel and the background is transparent."
