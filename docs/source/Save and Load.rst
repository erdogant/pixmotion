
Save and Load
''''''''''''''

Saving
----------------

``save`` writes the last result to disk. It works after every method that creates images or a video:

.. code:: python

    from pixmotion import pixmotion
    model = pixmotion()

    # One image
    fox = model.text2image('A red fox in the snow')[0]
    model.save('d:/temp/fox.png')

    # Several images: fox_cartoon_anime.png, fox_cartoon_comic.png, ...
    model.cartoonize(fox, style='all')
    model.save('d:/temp/fox_cartoon.png')

    # Video
    model.text2video('A red fox runs through the snow', seconds=3)
    model.save('d:/temp/fox.mp4')

Several images without a style get a number, such as ``fox_1.png``. Missing folders are created, and an existing file is
replaced. ``save`` returns the paths that were written.


Loading
----------------------

``load`` loads a model, and downloads what is missing. The other methods do this by themselves on the first call:

.. code:: python

    model = pixmotion(model='flux2-klein-4b', model_dir='D:/models')
    model.load()

