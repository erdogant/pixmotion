model_dir = r'D:/pixmotion'
# model_dir = r'D:/Comfy-Desktop\ComfyUI-Shared\models'

from pixmotion import pixmotion

model = pixmotion(model_dir='D:/pixmotion')
model.organize()
model.organize(apply=True)

# %%
from pixmotion import pixmotion

model = pixmotion(model='gguf', model_dir=model_dir)
model.find_model()   # shows which file it uses
genImage = model.text2image('A woman in the snow', seed=42)
model.show()

night = model.text_image2image('Make it night time with bright eyes', genImage)
model.show()
# night.save('d:/temp/fox_night.png')


# %% Show every version, its size, and which one is used, then download and use
from pixmotion import pixmotion
model = pixmotion(model='AtomicChat/Qwen-Image-2.1-Turbo-GGUF', quant='Q8_0', model_dir='D:/pixmotion')
model.gguf_versions()

# Load or download the model
model.load()

model.text2image('A red fox in the snow', seed=42)
model.show()
model.save('fox.png')

# %%
from pixmotion import pixmotion

model = pixmotion(model_dir=model_dir)
model.find_model('flux2-klein-4b')

# model_dir is searched recursively. A model that is already there is not downloaded again.
model = pixmotion(model='flux2-klein-4b', video_model='wan2.2-5b', model_dir=None)
model.models()

# %% Download a new model, such as Qwen-Image-2.1 (33 GB)
from pixmotion import pixmotion

model = pixmotion(model='flux2-klein-4b', model_dir=model_dir)
model.find_model()
model.remove_leftovers()

# Download what is missing into model_dir, and load the model. After an interruption, run it again to resume.
model = pixmotion(model='Qwen/Qwen-Image-2.1-Turbo', model_dir=model_dir)
model.find_model()
model.load()
model.remove_leftovers()

# %%
from pixmotion import pixmotion

model = pixmotion(model='unsloth/FLUX.2-klein-4B-GGUF', model_dir='D:/pixmotion')
model.models()   # now also lists the GGUF files it can use
model.text2image('A red fox in the snow', seed=42)
model.save('fox.png')

# %% Download any other model in diffusers format with its Hugging Face id (this one is 33 GB)
# model.load('Tongyi-MAI/Z-Image-Turbo')

# %% Use a GGUF file: a compressed model that needs less memory. All methods work as usual.
# This one is 2.6 GB, plus 8 GB for the text encoder and the other parts if they are not on disk yet.
from pixmotion import pixmotion

model_dir = r'D:/pixmotion'
model = pixmotion(model='unsloth/FLUX.2-klein-9B-GGUF', quant='Q8_0', model_dir=model_dir)
model.gguf_versions()
model.text2image('A red fox in the snow', seed=42)
model.show()

# Only the repo: choose the best version for your GPU, and show all versions
model = pixmotion(model='unsloth/FLUX.2-klein-4B-GGUF', model_dir=model_dir)
model.gguf_versions()

# A file that you already have: its path, or only its name to search for it in model_dir
model = pixmotion(model='flux-2-klein-4b-Q4_K_M.gguf', model_dir=model_dir)
model.find_model()
# Shows the GGUF files that can be used
model.models()

# %% Use a .safetensors file, such as a Stable Diffusion XL checkpoint of ComfyUI
# Its path, or only its name to search for it in model_dir. None searches the folders of ComfyUI and other apps.
model = pixmotion(model='sd_xl_base_1.0.safetensors', model_dir=None)
model.text2image('A red fox in the snow', seed=42)
model.show()

# %% A model that needs a login. First accept its terms on https://huggingface.co/black-forest-labs/FLUX.2-klein-9B
model = pixmotion(model='unsloth/FLUX.2-klein-9B-GGUF', quant='Q8_0', model_dir=model_dir)
model.login()   # only needed once
model.text2image('A red fox in the snow', seed=42)
model.show()

# %% Older downloads in model_dir: turn the models--... and blobs folders into normal files, without downloading them again
model = pixmotion(model_dir=model_dir)
model.organize()             # shows what it would do, and changes nothing
model.organize(apply=True)   # does it

# %% Text to image
from pixmotion import pixmotion
model = pixmotion(model='flux2-klein-4b', video_model='wan2.2-5b', model_dir=model_dir)
fox = model.text2image('A fox in the snow', seed=42)
model.show()
fox.save('d:/temp/fox_snow.png')

# %% Text and image to image
night = model.text_image2image('Make it night time with bright eyes', fox)
model.show()
night.save('d:/temp/fox_night.png')

# %%
model.cartoonize(fox, style='all', strength=0.65)
model.show()
model.save('d:/temp/fox_cartoon.png')

# %% Text to video
model.text2video('The fox runs through the snow', seconds=3).save('d:/temp/fox.mp4')

# %% Text and image to video
model.text_image2video('The fox makes a jump to catch a rabbit in the snow', fox, seconds=10).save('d:/temp/fox_moves.mp4')
model.show()

# %% Cartoon
flowers = model.import_example('flowers')
model.cartoonize(flowers[0], style='all')
model.show()

# %% Free the GPU memory
model.unload()
