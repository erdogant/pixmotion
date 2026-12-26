# %%
from pixmotion import pixmotion

# model_dir is searched recursively. A model that is already there is not downloaded again.
model = pixmotion(model='flux2-klein-4b', video_model='wan2.2-5b', model_dir=None)
model.models()

# %% Text to image
fox = model.text2image('A red fox in the snow', seed=42)[0]
fox.save('fox.png')
model.plot()

# %% Text and image to image
night = model.text_image2image('Make it night time', fox)[0]
night.save('night.png')

# %% Cartoon
flowers = model.import_example('flowers')
model.cartoonize(flowers[0], style='all')
model.plot()

# %% Text to video
model.text2video('A red fox runs through the snow', seconds=3).save('fox.mp4')

# %% Text and image to video
model.text_image2video('The fox turns its head', fox, seconds=3).save('fox_moves.mp4')
model.plot()

# %% Free the GPU memory
model.unload()
