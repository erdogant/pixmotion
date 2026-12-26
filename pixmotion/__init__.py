import logging
import os

# Transformers loads extra kernels by default, and those need triton, which crashes on Windows.
# Set these before transformers or diffusers is imported. A value that you set yourself is kept.
os.environ.setdefault('USE_HUB_KERNELS', 'NO')
os.environ.setdefault('XFORMERS_FORCE_DISABLE_TRITON', '1')

from pixmotion.pixmotion import pixmotion

__author__ = 'Erdogan Taskesen'
__email__ = 'erdogant@gmail.com'
__version__ = '0.1.0'

# Setup package-level logger
_logger = logging.getLogger('pixmotion')
_log_handler = logging.StreamHandler()
_formatter = logging.Formatter(fmt='[{asctime}] [{name:<12.12}] [{levelname:<8}] {message}', style='{', datefmt='%d-%m-%Y %H:%M:%S')
_log_handler.setFormatter(_formatter)
_log_handler.setLevel(logging.DEBUG)
if not _logger.hasHandlers():  # avoid duplicate handlers if re-imported
    _logger.addHandler(_log_handler)
_logger.setLevel(logging.DEBUG)
_logger.propagate = True  # allow submodules to inherit this handler



# module level doc-string
__doc__ = """
pixmotion
=====================================================================

pixmotion creates and edits images, and makes short videos, with a model you can switch.

Example
-------
>>> from pixmotion import pixmotion
>>> model = pixmotion()
>>> model.text2image("A red fox in the snow")[0].save("fox.png")
>>> model.plot()

References
----------
https://github.com/erdogant/pixmotion

"""
