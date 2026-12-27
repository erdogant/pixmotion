"""Tests that need no GPU and no download: the models are replaced by stand-ins."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for tests
from PIL import Image

import pixmotion as package
from pixmotion import pixmotion, utils
from pixmotion.pixmotion import main

REPO = 'some-org/Tiny-Model'
PARTS = {'unet': ['diffusers', 'UNet'], 'scheduler': ['diffusers', 'EulerScheduler'], 'safety': [None, None]}


def write_weights(path, size=8):
    header = json.dumps({'w': {'dtype': 'U8', 'shape': [size], 'data_offsets': [0, size]}}).encode()
    path.write_bytes(len(header).to_bytes(8, 'little') + header + b'\0' * size)


def make_model(folder, weights=('diffusion_pytorch_model.safetensors',)):
    """Write a small model in diffusers format."""
    for part in ('unet', 'scheduler'):
        (folder / part).mkdir(parents=True)
    (folder / 'model_index.json').write_text(json.dumps({'_class_name': 'X', 'flag': True, **PARTS}))
    (folder / 'unet' / 'config.json').write_text('{}')
    (folder / 'scheduler' / 'scheduler_config.json').write_text('{}')
    for name in weights:
        write_weights(folder / 'unet' / name)
    return folder


class FakePipe:
    """Takes the arguments of an image model and returns plain images."""

    def __call__(self, prompt, image=None, width=None, height=None, num_images_per_prompt=1, strength=None,
                 guidance_scale=None, negative_prompt=None, num_inference_steps=None, generator=None):
        self.call = dict(prompt=prompt, image=image, width=width, height=height, strength=strength, steps=num_inference_steps)
        size = image.size if image is not None else (width, height)
        return SimpleNamespace(images=[Image.new('RGB', size) for _ in range(num_images_per_prompt)])


class FakeVideoPipe:
    def __call__(self, prompt, image=None, width=None, height=None, num_frames=None, output_type=None, guidance_scale=None,
                 negative_prompt=None, num_inference_steps=None, generator=None):
        return SimpleNamespace(frames=[[Image.new('RGB', (width, height)) for _ in range(num_frames)]])


class TestFindModel(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def find(self, variant=None):
        path, found_variant = utils.find_model(REPO, utils.list_folders(self.root), variant)
        return path, found_variant

    def cached(self, revision='abc', **kwargs):
        return make_model(self.root / 'x' / 'hub' / 'models--some-org--Tiny-Model' / 'snapshots' / revision, **kwargs)

    def test_plain_folder_deep_down(self):
        for name in ('Tiny-Model', 'some-org--Tiny-Model', 'some-org_Tiny-Model'):
            folder = make_model(self.root / name[:5] / 'deeper' / name)
            self.assertEqual(self.find()[0], folder)
            folder.rename(self.root / f'other {name}')
        self.assertIsNone(self.find()[0])

    def test_hugging_face_cache_prefers_current_version(self):
        old, new = self.cached('old'), self.cached('new')
        refs = old.parent.parent / 'refs'
        refs.mkdir()
        for current, folder in (('old', old), ('new', new)):
            (refs / 'main').write_text(current)
            self.assertEqual(self.find()[0], folder)

    def test_same_name_from_another_organization_in_cache(self):
        make_model(self.root / 'models--other--Tiny-Model' / 'snapshots' / 'abc')
        self.assertIsNone(self.find()[0])

    def test_unfinished_download(self):
        folder = self.cached()
        weights = folder / 'unet' / 'diffusion_pytorch_model.safetensors'
        weights.rename(self.root / 'later')
        self.assertIsNone(self.find()[0])
        # Its files are reused: the download goes to the same place, not in the folder where the cache keeps its locks.
        (self.root / '.locks' / 'models--some-org--Tiny-Model').mkdir(parents=True)
        folders = utils.list_folders(self.root)
        self.assertEqual(utils.download_dir(REPO, self.root, folders), self.root / 'x' / 'hub')
        (self.root / 'later').rename(weights)
        self.assertEqual(self.find()[0], folder)

    def test_leftovers(self):
        folder = self.cached()
        blobs = folder.parents[1] / 'blobs'
        blobs.mkdir()
        # The leftover has no finished file next to it: Windows moves that one into the snapshot, or it isn't needed.
        leftover, finished = blobs / '123.4f.incomplete', blobs / '456'
        leftover.write_bytes(b'0' * 10)
        finished.touch()
        model = pixmotion(model=REPO, model_dir=self.root)
        self.assertEqual(model.find_model(), folder)
        self.assertEqual(model._locate(REPO, {}), (str(folder), {}))
        with self.assertLogs('pixmotion', 'INFO') as logs:
            model._report_leftovers(REPO)
        self.assertIn('remove_leftovers', logs.output[-1])
        # Nothing is removed while the model is incomplete.
        weights = folder / 'unet' / 'diffusion_pytorch_model.safetensors'
        weights.rename(self.root / 'later')
        self.assertEqual(model.remove_leftovers(), [])
        self.assertTrue(leftover.exists())
        (self.root / 'later').rename(weights)
        self.assertEqual(model.remove_leftovers(), [leftover])
        self.assertFalse(leftover.exists())
        self.assertTrue(finished.exists())
        self.assertEqual(model.find_model(), folder)
        self.assertEqual(model.remove_leftovers(), [])

    def test_leftovers_in_plain_folder(self):
        folder = make_model(self.root / 'Tiny-Model')
        leftover = folder / '.cache' / 'huggingface' / 'download' / 'unet' / 'abc.incomplete'
        leftover.parent.mkdir(parents=True)
        leftover.touch()
        self.assertEqual(pixmotion(model_dir=self.root).remove_leftovers(REPO), [leftover])
        self.assertTrue(folder.is_dir())

    def test_missing_or_cut_off_weights(self):
        weights = self.cached() / 'unet' / 'diffusion_pytorch_model.safetensors'
        self.assertIsNotNone(self.find()[0])
        weights.write_bytes(weights.read_bytes()[:-1])
        self.assertIsNone(self.find()[0])
        weights.unlink()
        self.assertIsNone(self.find()[0])

    def test_split_weights(self):
        folder = self.cached(weights=('a.safetensors', 'b.safetensors'))
        index = folder / 'unet' / 'diffusion_pytorch_model.safetensors.index.json'
        index.write_text(json.dumps({'weight_map': {'x': 'a.safetensors', 'y': 'b.safetensors'}}))
        self.assertEqual(self.find()[0], folder)
        (folder / 'unet' / 'b.safetensors').unlink()
        self.assertIsNone(self.find()[0])

    def test_variant(self):
        folder = self.cached()
        self.assertEqual(self.find('fp16'), (folder, None))
        write_weights(folder / 'unet' / 'diffusion_pytorch_model.fp16.safetensors')
        self.assertEqual(self.find('fp16'), (folder, 'fp16'))

    def test_locate(self):
        model = pixmotion(model_dir=self.root)
        self.assertEqual(model._locate(REPO, {'variant': 'fp16'}), (REPO, {'variant': 'fp16', 'cache_dir': str(self.root)}))
        folder = self.cached()
        self.assertEqual(model._locate(REPO, {'variant': 'fp16'}), (str(folder), {}))

    def test_known_folders_without_model_dir(self):
        with mock.patch.object(utils, 'known_model_dirs', return_value={self.root: 'ComfyUI'}):
            model = pixmotion(model=REPO)
            self.assertIsNone(model.find_model())
            self.assertEqual(model._locate(REPO, {}), (REPO, {}))  # downloads into the Hugging Face cache
            folder = self.cached()
            self.assertEqual(model.find_model(), folder)
            self.assertEqual(model._locate(REPO, {}), (str(folder), {}))
            # An unfinished copy is resumed where it is.
            (folder / 'unet' / 'diffusion_pytorch_model.safetensors').unlink()
            with self.assertLogs('pixmotion', 'WARNING') as logs:
                self.assertEqual(model._locate(REPO, {}), (REPO, {'cache_dir': str(self.root / 'x' / 'hub')}))
            self.assertIn('Resuming', logs.output[0])

    def test_find_model(self):
        folder = make_model(self.root / 'deep' / 'down' / 'Tiny-Model')
        model = pixmotion(model_dir=self.root / 'deep')
        self.assertEqual(model.find_model(REPO), folder)
        self.assertEqual(model.find_model(str(folder)), folder)
        self.assertIsNone(model.find_model('sdxl'))
        self.assertIsNone(model.find_model(REPO, model_dir=self.root / 'other'))
        (folder / 'unet' / 'config.json').unlink()
        with self.assertLogs('pixmotion', 'INFO') as logs:
            self.assertIsNone(model.find_model(REPO))
        self.assertIn('is incomplete in', logs.output[-1])
        # A plain folder can't be resumed.
        with self.assertLogs('pixmotion', 'WARNING') as logs:
            self.assertEqual(model._locate(REPO, {})[1], {'cache_dir': str(self.root / 'deep')})
        self.assertIn("can't be resumed", logs.output[0])

    def test_incomplete_models(self):
        def found():
            return {item['path']: item['reason'] for item in pixmotion(model_dir=self.root).incomplete_models()}

        folder = self.cached(weights=['diffusion_pytorch_model.fp16.safetensors'])
        plain = make_model(self.root / 'Other')
        cache = folder.parents[1]
        self.assertEqual(found(), {})
        # A leftover next to a complete model: only the leftover can go.
        (cache / 'blobs').mkdir()
        leftover = cache / 'blobs' / '123.4f.incomplete'
        leftover.write_bytes(b'0' * 10)
        self.assertEqual(list(found()), [leftover])
        # Models with missing parts.
        (folder / 'unet' / 'diffusion_pytorch_model.fp16.safetensors').unlink()
        (plain / 'scheduler' / 'scheduler_config.json').unlink()
        self.assertEqual(found(), {cache: 'missing: unet', plain: 'missing: scheduler'})
        # Another format can't be checked, so the folder itself is never listed.
        other = self.root / 'models--org--llm'
        (other / 'snapshots' / 'abc').mkdir(parents=True)
        (other / 'snapshots' / 'abc' / 'model.gguf').touch()
        part = self.root / 'org' / 'llm' / 'model.gguf.part'
        part.parent.mkdir(parents=True)
        part.touch()
        self.assertEqual(set(found()), {cache, plain, part})
        self.assertTrue(cache.is_dir() and plain.is_dir() and part.is_file())  # nothing is deleted

    def test_incomplete_models_keeps_content_filter(self):
        folder = self.root / 'models--stable-diffusion-v1-5--stable-diffusion-v1-5' / 'snapshots' / 'abc'
        for part in utils.FILTER_PARTS:
            (folder / part).mkdir(parents=True)
            (folder / part / 'config.json').write_text('{}')
        write_weights(folder / 'safety_checker' / 'model.safetensors')
        (folder / 'model_index.json').write_text(json.dumps(PARTS))
        self.assertEqual(utils.find_incomplete(utils.list_folders(self.root)), [])


class TestKnownFolders(unittest.TestCase):

    def test_known_model_dirs(self):
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder).resolve()
            expected = {
                home / 'ComfyUI-Shared' / 'models': 'ComfyUI',
                home / 'ComfyUI-Installs' / 'main' / 'ComfyUI' / 'models': 'ComfyUI',
                home / 'chosen' / 'models': 'ComfyUI',
                home / 'lm': 'LM Studio',
                home / 'matrix' / 'Models': 'Stability Matrix',
                home / 'invokeai' / 'models': 'InvokeAI',
            }
            for path in expected:
                path.mkdir(parents=True)
            settings = {
                home / '.lmstudio' / 'settings.json': {'downloadsFolder': str(home / 'lm')},
                home / 'roaming' / 'ComfyUI' / 'config.json': {'basePath': str(home / 'chosen')},
                home / 'roaming' / 'StabilityMatrix' / 'library.json': {'LibraryPath': str(home / 'matrix')},
            }
            for path, content in settings.items():
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(content))
            env = {'APPDATA': str(home / 'roaming'), 'LOCALAPPDATA': str(home / 'local')}
            with mock.patch.object(Path, 'home', return_value=home), mock.patch.dict(os.environ, env):
                found = utils.known_model_dirs()
                self.assertEqual({path: app for path, app in found.items() if home in path.parents}, expected)
                (home / '.lmstudio' / 'settings.json').write_text('not json')
                self.assertNotIn(home / 'lm', utils.known_model_dirs())


class TestUtils(unittest.TestCase):

    def test_best_mode(self):
        self.assertEqual([utils.best_mode(gpu, 33, 17.5) for gpu in (48, 24, 12, 6)], ['full', 'offload', '4bit', None])

    def test_preset(self):
        self.assertEqual(utils.preset('sdxl')['repo'], 'stabilityai/stable-diffusion-xl-base-1.0')
        self.assertEqual(utils.preset('org/name'), {'repo': 'org/name'})
        with self.assertRaises(ValueError):
            utils.preset('unknown')

    def test_images(self):
        self.assertEqual(utils.size_like(Image.new('RGB', (3000, 2000)), 1024 * 1024), (1248, 832))
        clear = Image.new('RGBA', (4, 4), (0, 0, 0, 0))
        self.assertEqual(utils.open_image(clear, keep_alpha=False).getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(utils.open_image(clear, keep_alpha=True).mode, 'RGBA')

    def test_save_images(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Image.new('RGBA', (4, 4))
            utils.save_images([image], f'{folder}/new/one.jpg')
            utils.save_images([image, image], f'{folder}/two.png')
            self.assertEqual(sorted(path.name for path in Path(folder).rglob('*.*')), ['one.jpg', 'two_1.png', 'two_2.png'])


class TestMethods(unittest.TestCase):

    def setUp(self):
        self.model = pixmotion(model='sdxl')
        self.pipe = FakePipe()
        self.model.load = mock.Mock(side_effect=lambda *a, video=False, **k: FakeVideoPipe() if video else self.pipe)

    def test_text2image(self):
        images = self.model.text2image('fox', width=100, height=70, n=2, seed=1)
        self.assertEqual([image.size for image in images], [(96, 64)] * 2)
        self.assertEqual(self.pipe.call['steps'], 30)
        with self.assertRaises(ValueError):
            self.model.text2image('fox', not_an_option=1)

    def test_text_image2image(self):
        images = self.model.text_image2image('night', Image.new('RGB', (300, 200)), resolution=512, strength=0.4)
        self.assertEqual(images[0].size, (640, 416))
        self.assertEqual(self.pipe.call['strength'], 0.4)
        with self.assertRaises(ValueError):
            self.model.text_image2image('night', [])

    def test_videos(self):
        video = self.model.text2video('fox', seconds=1)
        self.assertEqual((len(video.frames), video.fps, video.frames[0].size), (25, 24, (1280, 704)))
        video = self.model.text_image2video('fox', Image.new('RGB', (200, 100)), resolution=256, seconds=1)
        self.assertEqual(video.frames[0].size, (352, 192))
        fig, axes = self.model.show()
        self.assertEqual(axes.size, 8)

    def test_cartoonize(self):
        photo = Image.new('RGB', (300, 200))
        with mock.patch.object(utils, 'load_filter'), mock.patch.object(utils, 'check_image') as check:
            images = self.model.cartoonize(photo, style='all', seed=5, keep_size=True)
            self.assertEqual([image.info['style'] for image in images], list(utils.STYLES))
            self.assertEqual(images[0].size, photo.size)
            self.assertEqual(check.call_count, 1 + len(utils.STYLES))
            # A blocked result is left out.
            check.side_effect = [None, utils.BlockedImage('no'), None, None, None, None]
            self.assertEqual(len(self.model.cartoonize(photo, style='all')), len(utils.STYLES) - 1)
            # A blocked picture stops before drawing.
            self.model.load.reset_mock()
            check.side_effect = utils.BlockedImage('no')
            with self.assertRaises(utils.BlockedImage):
                self.model.cartoonize(photo)
            self.model.load.assert_not_called()
        for wrong in ({'strength': 0.9}, {'style': 'unknown'}):
            with self.assertRaises(ValueError):
                self.model.cartoonize(photo, **wrong)

    def test_show_without_results(self):
        self.assertIsNone(pixmotion().show())

    def test_save(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            self.assertEqual(self.model.save(folder / 'nothing.png'), [])
            self.model.text2image('fox')
            self.assertEqual(self.model.save(f'{folder}/new/fox'), [folder / 'new' / 'fox.png'])
            self.model.text2image('fox', n=2)
            self.assertEqual(self.model.save(folder / 'fox.jpg'), [folder / 'fox_1.jpg', folder / 'fox_2.jpg'])
            with mock.patch.object(utils, 'load_filter'), mock.patch.object(utils, 'check_image'):
                self.model.cartoonize(Image.new('RGB', (300, 200)), style='all')
            paths = self.model.save(folder / 'toon.png')
            self.assertEqual(paths, [folder / f'toon_{style}.png' for style in utils.STYLES])
            for path in paths:
                with Image.open(path) as image:
                    image.verify()
            for wrong in (folder, folder / 'fox.mp4'):
                with self.assertRaises(ValueError):
                    self.model.save(wrong)

    def test_save_video(self):
        with tempfile.TemporaryDirectory() as folder:
            self.model.text2video('fox', width=64, height=64, seconds=1)
            path = Path(folder) / 'new' / 'fox.mp4'
            self.assertEqual(self.model.save(path.with_suffix('')), [path])
            self.assertGreater(path.stat().st_size, 0)
            with self.assertRaises(ValueError):
                self.model.save(path.with_suffix('.png'))


class TestPackage(unittest.TestCase):

    def test_import_is_light_and_disables_kernels(self):
        code = "import pixmotion, os, sys; print(os.environ['USE_HUB_KERNELS'], 'torch' in sys.modules)"
        env = {k: v for k, v in os.environ.items() if k != 'USE_HUB_KERNELS'}
        root = str(Path(package.__file__).parents[1])
        result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, cwd=root)
        self.assertEqual(result.stdout.split(), ['NO', 'False'], result.stderr)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as folder:
            image = Image.new('RGB', (32, 32))
            with mock.patch.object(pixmotion, 'text2image', return_value=[image]) as text2image:
                main(['text2image', 'fox', '--turbo', '--seed', '3', '-o', f'{folder}/fox.png'])
            self.assertEqual(text2image.call_args.kwargs['model'], utils.MODEL_TURBO)
            self.assertTrue(Path(folder, 'fox.png').exists())
            image.info.update(style='comic', seed=3)
            with mock.patch.object(pixmotion, 'cartoonize', return_value=[image]):
                main(['cartoonize', '-i', 'photo.png', '--output-folder', f'{folder}/out'])
            self.assertEqual(len(list(Path(folder, 'out').glob('cartoon_comic_*_s3.png'))), 1)

    def test_command_line_find(self):
        with tempfile.TemporaryDirectory() as folder:
            make_model(Path(folder) / 'Tiny-Model')
            main(['find', REPO, '--model-dir', folder])
            main(['incomplete', '--model-dir', folder])
            with self.assertRaises(SystemExit):
                main(['find', 'sdxl', '--model-dir', folder])


if __name__ == '__main__':
    unittest.main()
