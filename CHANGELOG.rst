Changelog
=========

All notable changes to this project will be documented in this file.
This project adheres to `Semantic Versioning <http://semver.org/>`_.

[Unreleased]
------------

Added
"""""

* Empty Python project directory structure
* Class ``pixmotion`` with ``text2image``, ``text_image2image``, ``text2video``, ``text_image2video`` and ``cartoonize``
* ``text2image`` and ``text_image2image`` return one image, or a list if ``n`` is more than 1
* ``model_dir``: search a directory recursively for models before downloading
* ``find_model``: check whether a model is already on disk
* ``incomplete_models``: show incomplete models and leftover files that can be deleted
* ``remove_leftovers``: remove the leftover download files of a complete model
* Without ``model_dir``, the folders of ComfyUI, LM Studio, Stability Matrix and InvokeAI are searched too
* Unfinished downloads are resumed where they are, with a message
* GGUF files of FLUX.2, Qwen-Image-2.1 and Wan can be used as ``model``
* ``model='gguf'``: use the best GGUF file on disk. A file name also works without its extension
* ``quant='auto'`` and ``gguf_versions``: choose the best version in a repo with GGUF files for the GPU
* Downloads into ``model_dir`` are saved as normal files. ``plain_files=False`` uses the layout of the Hugging Face cache
* ``organize``: turn older downloads in ``model_dir`` into normal files, without downloading them again
* ``.safetensors`` files of Stable Diffusion XL, FLUX.2, Qwen-Image-2.1 and Wan can be used as ``model``
* Files that ComfyUI already has are used instead of downloading the same weights again
* ``save``: save the last images or the last video
* ``login``: log in to Hugging Face, for models that need it, with a clear message if a login or accepted terms are missing
* Command line: ``pixmotion text2image ...`` and the other methods
