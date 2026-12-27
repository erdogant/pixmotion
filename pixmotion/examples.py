model_dir = r'D:/Comfy-Desktop\ComfyUI-Shared\models'

# %%
from pixmotion import pixmotion

# model_dir is searched recursively. A model that is already there is not downloaded again.
model = pixmotion(model='flux2-klein-4b', video_model='wan2.2-5b', model_dir=None)
model.models()

# %% Text to image
from pixmotion import pixmotion
model = pixmotion(model='flux2-klein-4b', video_model='wan2.2-5b', model_dir=model_dir)
fox = model.text2image('A red fox in the snow', seed=42)[0]
fox.save('d:/temp/fox.png')
model.plot()

# %% Text and image to image
night = model.text_image2image('Make it night time', fox)[0]
night.save('d:/temp/fox_night.png')

# %%
model.cartoonize(fox, style='all')
model.plot()

# %% Text to video
model.text2video('A red fox runs through the snow', seconds=3).save('d:/temp/fox.mp4')

# %% Text and image to video
model.text_image2video('The fox turns its head', fox, seconds=3).save('d:/temp/fox_moves.mp4')
model.plot()

# %% Cartoon
flowers = model.import_example('flowers')
model.cartoonize(flowers[0], style='all')
model.plot()

# %% Free the GPU memory
model.unload()
