"""Tests that need no GPU and no download: the models are replaced by stand-ins."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import gguf
import matplotlib
import numpy as np
matplotlib.use('Agg')  # Use non-interactive backend for tests
from PIL import Image

import pixmotion as package
from pixmotion import cleanup, pixmotion, utils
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


FLUX2 = {'double_stream_modulation_img.lin.weight': (1, 1), 'img_in.weight': (3072, 1)}
QWEN = {'model.diffusion_model.modulation.1.weight': (1, 1), 'model.diffusion_model.img_in.weight': (4096, 64)}
WAN = {'patch_embedding.weight': (3072, 48, 1, 1)}


def write_gguf(path, tensors):
    """Write a GGUF file with tensors of these shapes, or with these (compressed array, type) pairs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(path, 'test')
    writer.add_array('names', ['a', 'b'])
    writer.add_array('numbers', [1, 2, 3])
    for name, value in tensors.items():
        if isinstance(value[0], np.ndarray):  # (compressed array, type)
            writer.add_tensor(name, value[0], raw_dtype=value[1])
        else:
            writer.add_tensor(name, np.zeros(value, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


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
        model = pixmotion(model_dir=self.root, plain_files=False)
        self.assertEqual(model._locate(REPO, {'variant': 'fp16'}), (REPO, {'variant': 'fp16', 'cache_dir': str(self.root)}))
        folder = self.cached()
        self.assertEqual(model._locate(REPO, {'variant': 'fp16'}), (str(folder), {}))

    def test_plain_model(self):
        online = make_model(self.root / 'online', weights=['diffusion_pytorch_model.safetensors', 'diffusion_pytorch_model.fp16.safetensors',
                                                           'diffusion_pytorch_model.bin', 'openvino_model.bin'])
        (online / 'README.md').touch()
        names = [path.relative_to(online).as_posix() for path in online.rglob('*') if path.is_file()]
        folder = self.root / 'models' / 'Tiny-Model'
        folder.parent.mkdir()

        def fetch(repo, name, local_dir, cache_dir):
            (Path(local_dir) / name).parent.mkdir(parents=True, exist_ok=True)
            (Path(local_dir) / name).write_bytes((online / name).read_bytes())

        def files(path):
            return {file.relative_to(path).as_posix() for file in path.rglob('*') if file.is_file()}

        def locate(variant='fp16', **kwargs):
            return pixmotion(model_dir=folder.parent)._locate(REPO, {'variant': variant}, **kwargs)

        settings = {'model_index.json', 'scheduler/scheduler_config.json', 'unet/config.json'}
        info = SimpleNamespace(siblings=[SimpleNamespace(rfilename=name) for name in names])
        with mock.patch('huggingface_hub.HfApi.model_info', return_value=info) as online_info, \
                mock.patch('huggingface_hub.hf_hub_download', side_effect=fetch):
            # Without a part that comes from a GGUF file, only its settings are downloaded.
            self.assertEqual(locate(without=('unet',)), (str(folder), {'variant': 'fp16'}))
            self.assertEqual(files(folder), settings)
            # The rest is added later, also after moving the folder, and only in one format.
            (folder.parent / 'mine').mkdir()
            moved = folder.rename(folder.parent / 'mine' / 'Tiny-Model')
            self.assertEqual(locate(), (str(moved), {'variant': 'fp16'}))
            self.assertEqual(files(moved), settings | {'unet/diffusion_pytorch_model.fp16.safetensors'})
            self.assertEqual(online_info.call_count, 2)
            self.assertEqual(locate(), (str(moved), {'variant': 'fp16'}))  # complete, so nothing is downloaded
            self.assertEqual(online_info.call_count, 2)
            # Weights in an unknown format are left to diffusers.
            info.siblings = [item for item in info.siblings if 'diffusion' not in item.rfilename]
            (moved / 'unet' / 'diffusion_pytorch_model.fp16.safetensors').unlink()
            self.assertEqual(locate()[1]['cache_dir'], str(folder.parent))

    def test_choose_files(self):
        parts = {'vae': 'VAE', 'text': 'Encoder', 'tokenizer': 'Tokenizer', 'transformer': 'Transformer'}
        shards = [f'text/model-0000{number}-of-00002.safetensors' for number in (1, 2)]
        weights = ['vae/diffusion_pytorch_model.safetensors', 'text/model.safetensors.index.json', *shards]
        settings = ['transformer/config.json', 'vae/config.json', 'text/config.json', 'tokenizer/tokenizer.json']
        extra = ['transformer/diffusion_pytorch_model.safetensors', 'vae/diffusion_pytorch_model.fp16.safetensors',
                 'text/pytorch_model.bin', 'text/pytorch_model.bin.index.fp16.json', 'vae_1_0/config.json', 'all.safetensors']
        # Not every part has fp16 weights, so the standard ones are used.
        found = utils.choose_files(settings + weights + extra, parts, 'fp16', without=('transformer',))
        self.assertEqual((sorted(found[0]), sorted(found[1]), found[2]), (sorted(settings), sorted(weights), None))
        self.assertIsNone(utils.choose_files(settings + weights, parts))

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
        model = pixmotion(model_dir=self.root / 'deep', plain_files=False)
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


class TestOrganize(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.model = pixmotion(model_dir=self.root)
        self.count = 0

    def cache(self, repo, source, revision='abc', shared=False):
        """Move the files of a folder into the layout of the Hugging Face cache, with or without the shared blobs."""
        folder = self.root / ('models--' + repo.replace('/', '--'))
        (self.root / '.locks' / folder.name).mkdir(parents=True, exist_ok=True)
        (self.root / 'CACHEDIR.TAG').touch()
        (folder / 'blobs').mkdir(parents=True, exist_ok=True)
        for path in [path for path in source.rglob('*') if path.is_file()]:
            self.count += 1
            blob = folder / 'blobs' / f'etag{self.count}'
            link = folder / 'snapshots' / revision / path.relative_to(source)
            link.parent.mkdir(parents=True, exist_ok=True)
            path.rename(blob)
            try:
                if shared:
                    self.share(blob)
                link.symlink_to(os.path.relpath(blob, link.parent))
            except OSError:  # Windows without developer mode: the cache then has no links
                blob.rename(link)
        return folder

    def share(self, blob, name=None):
        name = name or f'{self.count:064x}'
        data = self.root / 'blobs' / name[:2] / name
        data.parent.mkdir(parents=True, exist_ok=True)
        (self.root / 'blobs' / cleanup.SHARED_MARKER).write_text('1')
        if not data.exists():
            (self.root / 'probe').symlink_to(blob)  # fails before anything is moved
            (self.root / 'probe').unlink()
            blob.rename(data)
            data.with_name(f'{name}.refs').touch()
        blob.unlink(missing_ok=True)
        blob.symlink_to(os.path.relpath(data, blob.parent))
        return data

    def make(self, name='source'):
        return make_model(self.root / 'temp' / name)

    def names(self):
        return {path.name for path in self.root.iterdir()} - {'temp'}

    def test_organize(self):
        for shared in (False, True):
            with self.subTest(shared=shared):
                self.cache(REPO, self.make(f'model{shared}'), shared=shared)
                source = self.root / 'temp' / f'gguf{shared}'
                content = write_gguf(source / 'sub' / 'wan.gguf', WAN).read_bytes()
                (source / 'README.md').write_text('x')
                cached = self.cache('org/Wan-GGUF', source, shared=shared)
                # The file has a normal name already, as a hard link, like after an earlier version.
                os.link((cached / 'snapshots' / 'abc' / 'sub' / 'wan.gguf').resolve(), self.root / 'wan.gguf')
                before = {str(path) for path in self.root.rglob('*')}
                plan = self.model.organize()
                self.assertEqual({item['action'] for item in plan}, {'convert'})
                self.assertEqual({str(path) for path in self.root.rglob('*')}, before)  # nothing is changed
                self.model.organize(apply=True)
                self.assertEqual(self.names(), {'Tiny-Model', 'wan.gguf'})
                self.assertEqual((self.root / 'wan.gguf').read_bytes(), content)
                self.assertEqual(self.model.find_model(REPO), self.root / 'Tiny-Model')
                self.assertEqual(self.model.find_model('wan.gguf'), self.root / 'wan.gguf')
                self.assertFalse(any(path.is_symlink() for path in self.root.rglob('*')))
                self.assertEqual(self.model.organize(), [])
                (self.root / 'Tiny-Model').rename(self.root / 'temp' / f'old{shared}')
                (self.root / 'wan.gguf').unlink()

    def test_other_models_keep_their_data(self):
        self.cache(REPO, self.make(), shared=True)
        llm = self.root / 'temp' / 'llm'
        write_gguf(llm / 'llm.gguf', {'x': (1, 1)})
        write_weights(llm / 'model.safetensors')
        kept = self.cache('org/llm', llm, shared=True)
        try:
            unused = self.root / 'temp' / 'unused'
            unused.write_bytes(b'0' * 10)
            link, unused = unused, self.share(unused, 'f' * 64)
            link.unlink()
            # A file that both models share.
            other = next(path for path in (self.root / 'models--some-org--Tiny-Model' / 'blobs').iterdir()
                         if path.resolve().read_bytes() == (kept / 'snapshots' / 'abc' / 'model.safetensors').read_bytes())
            shared = other.resolve()
            (kept / 'blobs' / 'extra').symlink_to(shared)
        except OSError:
            self.skipTest('no links on this computer')
        content = {path: path.read_bytes() for path in kept.rglob('*') if path.is_file()}
        plan = {item['name']: item['action'] for item in self.model.organize(apply=True)}
        self.assertEqual(plan, {REPO: 'convert', 'org/llm': 'keep'})
        self.assertEqual({path: path.read_bytes() for path in kept.rglob('*') if path.is_file()}, content)
        self.assertTrue(shared.is_file())
        self.assertFalse(unused.exists())
        self.assertEqual(self.names(), {'Tiny-Model', 'models--org--llm', 'blobs', '.locks', 'CACHEDIR.TAG'})
        self.assertEqual(self.model.find_model(REPO), self.root / 'Tiny-Model')

    def test_conflicts_and_failures(self):
        cached = self.cache(REPO, self.make())
        # Without space for a copy, nothing is removed.
        with mock.patch('os.link', side_effect=OSError), mock.patch('shutil.copyfile', side_effect=OSError('No space')):
            self.model.organize(apply=True)
        self.assertEqual(self.model.find_model(REPO), cached / 'snapshots' / 'abc')
        self.assertFalse((self.root / 'Tiny-Model').exists())
        # A drive without hard links gets a copy. An unfinished folder is completed, also if it was moved.
        moved = make_model(self.root / 'mine' / 'Tiny-Model', weights=())
        with mock.patch('os.link', side_effect=OSError):
            self.model.organize(apply=True)
        self.assertFalse(cached.exists())
        self.assertEqual(self.model.find_model(REPO), moved)
        # A copy with other weights under the same name is not replaced, also if it has the same size.
        for size, action in ((9, 'keep'), (8, 'convert')):
            source = self.make(f'size{size}')
            write_weights(source / 'unet' / 'diffusion_pytorch_model.safetensors', size)
            if size == 8:
                weights = source / 'unet' / 'diffusion_pytorch_model.safetensors'
                weights.write_bytes(weights.read_bytes()[:-1] + b'x')
            cached = self.cache(REPO, source, revision=f'size{size}')
            self.assertEqual([item['action'] for item in self.model.organize(apply=True)], [action])
            self.assertTrue(cached.is_dir())
            shutil.rmtree(cached)
        # Two models with the same name, and a download without finished files.
        self.cache('a/Same', self.make('a'))
        self.cache('b/Same', self.make('b'))
        (self.root / 'models--c--none' / 'blobs').mkdir(parents=True)
        (self.root / 'models--c--none' / 'blobs' / '1.incomplete').touch()
        plan = {item['name']: item['action'] for item in self.model.organize(apply=True)}
        self.assertEqual(sorted(plan.values()), ['convert', 'keep', 'remove'])
        self.assertFalse((self.root / 'models--c--none').exists())

    def test_refuses(self):
        with self.assertRaisesRegex(ValueError, 'model_dir'):
            pixmotion().organize()
        self.cache(REPO, self.make())
        with mock.patch('huggingface_hub.constants.HF_HUB_CACHE', str(self.root)), self.assertRaisesRegex(ValueError, 'other programs'):
            self.model.organize(apply=True)

    def test_older_version(self):
        self.cache(REPO, self.make('old'), revision='old')
        new = self.make('new')
        (new / 'scheduler' / 'scheduler_config.json').unlink()  # the newest one is not complete
        folder = self.cache(REPO, new, revision='new')
        (folder / 'refs').mkdir()
        (folder / 'refs' / 'main').write_text('new')
        self.model.organize(apply=True)
        self.assertEqual(self.model.find_model(REPO), self.root / 'Tiny-Model')

    def test_command_line(self):
        self.cache(REPO, self.make())
        main(['organize', '--model-dir', str(self.root)])
        self.assertNotIn('Tiny-Model', self.names())
        main(['organize', '--model-dir', str(self.root), '--apply'])
        self.assertEqual(self.names(), {'Tiny-Model'})
        with self.assertRaises(SystemExit):
            main(['organize'])


class TestGguf(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def test_recognize_base(self):
        files = {
            'flux-2-klein-4b-Q4_K_M.gguf': (FLUX2, 'flux2-klein-4b'),
            'flux-2-klein-base-4b-Q4_K_M.gguf': (FLUX2, 'black-forest-labs/FLUX.2-klein-base-4B'),
            'qwen-image-2.1-Q8_0.gguf': (QWEN, 'qwen-2.1'),
            'qwen-image-2.1-turbo-Q8_0.gguf': (QWEN, 'qwen-2.1-turbo'),
            'wan.gguf': (WAN, 'wan2.2-5b'),
            'wan-vace.gguf': ({**WAN, 'vace_blocks.0.weight': (1, 1)}, None),
            'language-model.gguf': ({'token_embd.weight': (4, 4)}, None),
        }
        for name, (tensors, base) in files.items():
            path = write_gguf(self.root / name, tensors)
            self.assertEqual(utils.gguf_base(path), base, name)
        path.write_bytes(b'not a model')
        self.assertIsNone(utils.read_gguf(path))
        path.write_bytes(b'GGUF')
        self.assertIsNone(utils.read_gguf(path))

    def test_find(self):
        model = pixmotion(model='wan.gguf', model_dir=self.root)
        self.assertIsNone(model.find_model())
        cached = write_gguf(self.root / 'models--org--Wan-GGUF' / 'snapshots' / 'abc' / 'deep' / 'wan.gguf', WAN)
        self.assertEqual(model.find_model(), cached)
        self.assertEqual(model.find_model('org/Wan-GGUF/deep/WAN.gguf'), cached)
        self.assertEqual(model.find_model(str(cached)), cached)
        self.assertEqual(model.remove_leftovers(), [])
        # A file that is cut off is not used.
        cached.write_bytes(cached.read_bytes()[:-1])
        self.assertIsNone(model.find_model())
        plain = write_gguf(self.root / 'unet' / 'wan.gguf', WAN)
        self.assertEqual(model.find_model(), plain)

    def test_download(self):
        with mock.patch('huggingface_hub.hf_hub_download', return_value='x') as download:
            for name in ('org/repo-GGUF/sub/a.gguf', 'https://huggingface.co/org/repo-GGUF/blob/main/sub/a.gguf'):
                utils.download_file(name, self.root)
                self.assertEqual(download.call_args.args, ('org/repo-GGUF', 'sub/a.gguf'))
            download.reset_mock()
            for name in ('a.gguf', 'D:/models/a.gguf', 'D:\\models\\sub\\a.gguf', './models/sub/a.gguf', '/models/sub/a.gguf'):
                with self.assertRaises(ValueError):
                    utils.download_file(name, self.root)
            download.assert_not_called()

    def test_plain_file(self):
        def fake_download(repo, name, local_dir):
            return str(write_gguf(Path(local_dir) / name, WAN))

        def use(name):
            return pixmotion(model_dir=self.root)._preset(name)['gguf']

        with mock.patch('huggingface_hub.hf_hub_download', side_effect=fake_download) as download:
            # The file gets its own name, without the folders of the repo.
            self.assertEqual(use('org/Wan-GGUF/split/unet/wan.gguf'), self.root / 'wan.gguf')
            self.assertEqual([path.name for path in self.root.iterdir()], ['wan.gguf'])
            # It is found again after moving it.
            (self.root / 'my own').mkdir()
            moved = (self.root / 'wan.gguf').rename(self.root / 'my own' / 'wan.gguf')
            self.assertEqual(use('org/Wan-GGUF/split/unet/wan.gguf'), moved)
            download.assert_called_once()
        with self.assertRaisesRegex(ValueError, 'model_dir'):
            pixmotion(plain_files=True)

    def test_preset(self):
        write_gguf(self.root / 'wan.gguf', WAN)
        other = write_gguf(self.root / 'other.gguf', {'x': (1, 1)})
        preset = pixmotion(model_dir=self.root)._preset('wan.gguf')
        self.assertEqual((preset['base'], preset['fps'], preset['gguf']), ('wan2.2-5b', 24, self.root / 'wan.gguf'))
        with self.assertRaises(ValueError):
            pixmotion()._preset(other)
        with self.assertRaises(ValueError):
            pixmotion(base_model='sdxl')._preset(other)
        self.assertEqual(pixmotion(base_model='org/name')._preset(other)['repo'], 'org/name')
        pixmotion(model_dir=self.root).models()

    def test_memory_mode(self):
        def mode(gpu, base, gb):
            with mock.patch.object(utils, 'size_gb', return_value=gb):
                return utils.best_mode(gpu, **utils.model_sizes({**utils.preset(base), 'gguf': Path('x')}))

        self.assertEqual(mode(17, 'flux2-klein-4b', 2.6), 'full')
        self.assertEqual(mode(12, 'flux2-klein-4b', 2.6), 'offload')
        self.assertEqual(mode(17, 'qwen-2.1', 4.2), '4bit')
        self.assertIsNone(mode(17, 'qwen-2.1', 15))

    def test_choose_version(self):
        gb = {'BF16': 7.75, 'Q2_K': 1.8, 'Q4_K_M': 2.6, 'Q6_K': 3.4, 'Q8_0': 4.3}
        names = {f'flux-2-klein-4b-{version}.gguf': round(size * 1e9) for version, size in gb.items()}
        info = SimpleNamespace(siblings=[SimpleNamespace(rfilename=name, size=size) for name, size in {**names, 'mmproj-BF16.gguf': 1, 'README.md': 1}.items()])
        repo = 'org/FLUX.2-klein-4B-GGUF'
        online = mock.patch('huggingface_hub.HfApi.model_info', return_value=info)
        remote = mock.patch.object(utils, '_remote_gguf_base', return_value='flux2-klein-4b')
        gpu = mock.patch.object(utils, 'gpu_gb', return_value=17)

        def chosen(gpu_gb=17, **kwargs):
            gpu_mock.return_value = gpu_gb
            found = [item for item in pixmotion(model=repo, model_dir=self.root, **kwargs).gguf_versions() if item['chosen']]
            return found[0]['version'], found[0]['mode']

        with online as api, remote, gpu as gpu_mock:
            self.assertEqual(chosen(24), ('Q8_0', 'full'))  # not BF16
            self.assertEqual(chosen(12), ('Q8_0', 'offload'))
            self.assertEqual(chosen(6.5), ('Q6_K', '4bit'))
            self.assertEqual(chosen(4), ('Q2_K', None))
            self.assertEqual(chosen(15, memory='full'), ('Q6_K', 'full'))
            self.assertEqual(chosen(quant='q4_k_m'), ('Q4_K_M', 'full'))
            with self.assertRaises(ValueError):
                chosen(quant='Q5_K_M')
            with mock.patch('huggingface_hub.hf_hub_download', return_value=write_gguf(self.root / 'x' / 'new.gguf', FLUX2)) as download:
                pixmotion(model=repo, model_dir=self.root, plain_files=False)._preset(repo)
            self.assertEqual(download.call_args.args, (repo, 'flux-2-klein-4b-Q8_0.gguf'))
            # A version on disk that fits is used, also without a connection.
            path = write_gguf(self.root / 'models--org--FLUX.2-klein-4B-GGUF' / 'snapshots' / 'abc' / 'flux-2-klein-4b-Q4_K_M.gguf', FLUX2)
            with self.assertLogs('pixmotion', 'INFO') as logs:
                self.assertEqual(pixmotion(model_dir=self.root).find_model(repo), path)
            self.assertIn("quant='Q8_0'", logs.output[-2])
            api.side_effect = OSError
            self.assertEqual(pixmotion(model_dir=self.root)._preset(repo)['gguf'], path)
            with self.assertRaises(OSError):
                pixmotion(model_dir=self.root / 'x').find_model(repo)
            # Different models in one repo.
            api.side_effect = None
            info.siblings.append(SimpleNamespace(rfilename='other-Q8_0.gguf', size=1))
            with self.assertRaises(ValueError):
                chosen()

    def test_versions_of_any_name(self):
        names = [f'flux-2-klein-4b-{version}.gguf' for version in ('Q2_K', 'Q4_K_M', 'Q8_0')]
        sizes = [1.8, 2.6, 4.3]
        files = [*zip(names, sizes), ('other-Q4_K_M.gguf', 3)]
        info = SimpleNamespace(siblings=[SimpleNamespace(rfilename=name, size=gb * 1e9) for name, gb in files])
        repo = 'org/FLUX.2-klein-4B-GGUF'
        plain = write_gguf(self.root / 'unet' / names[1], FLUX2)
        write_gguf(self.root / 'unet' / names[0], FLUX2)
        write_gguf(self.root / 'unet' / 'llm-Q4_K_M.gguf', {'x': (1, 1)})
        cached = write_gguf(self.root / 'models--org--FLUX.2-klein-4B-GGUF' / 'snapshots' / 'abc' / names[2], FLUX2)

        def versions(model):
            found = pixmotion(model=model, model_dir=self.root).gguf_versions()
            self.assertEqual(sum(item['chosen'] for item in found), 1)
            return sorted(item['name'] for item in found), next(item['name'] for item in found if item['chosen'])

        with mock.patch('huggingface_hub.HfApi.model_info', return_value=info), mock.patch.object(utils, 'gpu_gb', return_value=17):
            # One file of a repo, or its link: all versions of that model, and not of others in the repo.
            for model in (f'{repo}/{names[1]}', f'https://huggingface.co/{repo}/blob/main/{names[1]}',
                          f'https://huggingface.co/{repo}/resolve/main/{names[1]}?download=true'):
                self.assertEqual(versions(model), (names, names[1]))
            # A file in the Hugging Face cache, of which the repo is known.
            self.assertEqual(versions(str(cached)), (names, names[2]))
            # Other files on disk: only what is on disk.
            for model in (str(plain), names[1], names[1][:-5]):
                self.assertEqual(versions(model), (names, names[1]))
            self.assertIn(versions('gguf')[1], names)
            info.siblings.pop()
            self.assertEqual(versions(f'https://huggingface.co/{repo}/tree/main')[0], names)
            for model, message in {f'{repo}/none-Q4_K_M.gguf': 'has no file', f'{repo}/flux-2-klein-4b-Q5_0.gguf': 'has no file',
                                   'none.gguf': 'was not found', 'flux2-klein-4b': 'unsloth/FLUX.2-klein-4B-GGUF',
                                   'Qwen/Qwen-Image-2.1': 'unsloth/Qwen-Image-2.1-GGUF', 'sdxl': 'not a GGUF model',
                                   'llm-Q4_K_M.gguf': 'language model'}.items():
                with self.assertRaisesRegex(ValueError, message):
                    versions(model)
        with self.assertRaisesRegex(ValueError, 'No GGUF file'):
            pixmotion(model='gguf', model_dir=self.root / 'none').gguf_versions()

    def test_missing_package(self):
        path = write_gguf(self.root / 'wan.gguf', WAN)
        with mock.patch.dict(sys.modules, {'gguf': None}), self.assertRaisesRegex(ImportError, 'pip install gguf'):
            utils.read_gguf(path)

    def test_short_names(self):
        def use(name, gpu_gb=17, video=False, **kwargs):
            with mock.patch.object(utils, 'gpu_gb', return_value=gpu_gb), mock.patch.object(utils, 'size_gb', side_effect=lambda path: gb[path.name]):
                return Path(pixmotion(model_dir=self.root, **kwargs)._resolve(name, video=video)).name

        with self.assertRaisesRegex(ValueError, 'No GGUF file'):
            use('gguf')
        self.assertIsNone(pixmotion(model='gguf', model_dir=self.root).find_model())
        gb = {'flux-Q4_K_M.gguf': 2.6, 'flux-Q8_0.gguf': 4.3, 'flux-BF16.gguf': 7.8, 'qwen-Q6_K.gguf': 6.3, 'wan-Q4_K_M.gguf': 3.4, 'llm-Q4_K_M.gguf': 5}
        for name in gb:
            write_gguf(self.root / 'unet' / name, {'fl': FLUX2, 'qw': QWEN, 'wa': WAN}.get(name[:2], {'x': (1, 1)}))
        self.assertEqual(use('gguf'), 'qwen-Q6_K.gguf')
        self.assertEqual(use('GGUF', 9), 'flux-Q8_0.gguf')
        self.assertEqual(use('gguf', 6), 'flux-Q4_K_M.gguf')
        self.assertEqual(use('gguf', base_model='flux2-klein-4b'), 'flux-Q8_0.gguf')
        self.assertEqual(use('gguf', base_model='flux2-klein-4b', quant='Q4_K_M'), 'flux-Q4_K_M.gguf')
        self.assertEqual(use('gguf', video=True), 'wan-Q4_K_M.gguf')
        # A model of which the other parts are on disk comes first.
        with mock.patch.object(utils, 'find_model', side_effect=lambda repo, *args, **kwargs: (repo if 'FLUX' in repo else None, None)):
            self.assertEqual(use('gguf'), 'flux-Q8_0.gguf')
        # A name without its extension, and a downloaded repo without its organization.
        self.assertEqual(use('flux-q4_k_m'), 'flux-Q4_K_M.gguf')
        (self.root / 'models--unsloth--Flux-GGUF').mkdir()
        self.assertEqual(pixmotion(model_dir=self.root)._resolve('flux-gguf'), 'unsloth/Flux-GGUF')
        with self.assertRaisesRegex(ValueError, "(?s)'gguf'.*flux-Q4_K_M.gguf"):
            use('unknown')
        model = pixmotion(model='gguf', model_dir=self.root)
        with mock.patch.object(utils, 'gpu_gb', return_value=17):
            self.assertIn(model.find_model().name, gb)
        # The methods use the file that was chosen.
        model.load = mock.Mock(return_value=FakePipe())
        with mock.patch.object(utils, 'gpu_gb', return_value=17):
            model.text2image('fox', width=64, height=64)
        self.assertTrue(model.load.call_args.args[0].endswith('.gguf'))

    def test_version_names(self):
        names = {'flux-2-klein-4b-Q4_K_M.gguf': 'Q4_K_M', 'x-q8_0.gguf': 'Q8_0', 'x-UD-Q4_K_XL.gguf': 'UD-Q4_K_XL', 'x-BF16.gguf': 'BF16',
                 'Qwen-Image-2.1.gguf': None, 'README.md': None}
        self.assertEqual({name: utils.gguf_version(name) for name in names}, names)
        self.assertTrue(utils.is_gguf_repo('city96/FLUX.2-dev-gguf'))
        for name in ('org/repo-GGUF/a.gguf', 'a.gguf', 'org/a.gguf', 'Qwen/Qwen-Image-2.1', 'D:/models/x-GGUF'):
            self.assertFalse(utils.is_gguf_repo(name), name)

    def test_base_without_transformer(self):
        folder = self.root / 'models--some-org--Tiny-Model' / 'snapshots' / 'abc'
        make_model(folder)
        parts = {**PARTS, 'transformer': ['diffusers', 'Transformer']}
        (folder / 'model_index.json').write_text(json.dumps(parts))
        (folder / 'transformer').mkdir()
        (folder / 'transformer' / 'config.json').write_text('{}')
        model = pixmotion(model_dir=self.root)
        self.assertIsNone(model.find_model(REPO))
        self.assertEqual(model._locate(REPO, {}, without=('transformer',)), (str(folder), {}))
        self.assertEqual(model.incomplete_models(), [])  # in use for a GGUF file, so not something to delete
        (folder / 'unet' / 'diffusion_pytorch_model.safetensors').unlink()
        self.assertEqual(len(model.incomplete_models()), 1)

    def test_load_weights(self):
        import torch
        from diffusers import Flux2Transformer2DModel

        torch.manual_seed(0)
        config = dict(in_channels=4, num_layers=1, num_single_layers=1, attention_head_dim=32, num_attention_heads=1,
                      joint_attention_dim=32, timestep_guidance_channels=32, axes_dims_rope=(8, 8, 8, 8), guidance_embeds=False)
        original = Flux2Transformer2DModel(**config).eval()
        original.save_config(self.root)
        tensors, kinds = {}, gguf.GGMLQuantizationType
        for name, value in original.state_dict().items():
            value = value.numpy()
            # Real files also store layers that aren't linear, such as norms, as BF16.
            kind = kinds.BF16 if 'norm' in name else kinds.Q8_0 if value.shape[-1] % 32 == 0 else kinds.F32
            tensors[name] = (gguf.quants.quantize(value, kind), kind)
        path = write_gguf(self.root / 'tiny.gguf', tensors)
        self.assertEqual(utils.read_gguf(path), {name: tuple(value.shape) for name, value in original.state_dict().items()})
        loaded = utils.load_gguf(path, 'Flux2Transformer2DModel', self.root, torch.float32)
        self.assertTrue(any(type(module).__name__ == 'GGUFLinear' for module in loaded.modules()))
        inputs = dict(hidden_states=torch.randn(1, 4, 4), encoder_hidden_states=torch.randn(1, 3, 32), timestep=torch.tensor([0.5]),
                      img_ids=torch.zeros(1, 4, 4), txt_ids=torch.zeros(1, 3, 4), return_dict=False)
        with torch.inference_mode():
            expected, result = original(**inputs)[0], loaded(**inputs)[0]
        self.assertLess((result - expected).abs().max(), 0.05 * expected.abs().max())


def rotate(weight, size):
    """ConvRot, as ComfyUI does it."""
    import torch

    matrix = step = torch.tensor([[1., 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]])
    while len(matrix) < size:
        matrix = torch.kron(matrix, step)
    return (weight.reshape(-1, size) @ matrix.T / size ** 0.5).reshape(weight.shape)


def compress(weights, kind):
    """Compress the matrices with at least 16 columns like the files of ComfyUI. Returns the tensors and the metadata."""
    import torch

    tensors, layers = {}, {}
    for name, value in weights.items():
        layer = name.removesuffix('.weight')
        if value.ndim != 2 or value.shape[1] % 16 or 'norm' in name:
            tensors[name] = value.contiguous()
            continue
        if kind == 'int8':
            value, settings = rotate(value, 16), {'format': 'int8_tensorwise', 'convrot': True, 'convrot_groupsize': 16}
            scale = value.abs().amax(1, keepdim=True) / 127
            tensors[name] = (value / scale).round().to(torch.int8)
            tensors[f'{layer}.comfy_quant'] = torch.tensor(list(json.dumps(settings).encode()), dtype=torch.uint8)
        else:
            scale = value.abs().max() / 400
            tensors[name] = (value / scale).to(torch.float8_e4m3fn)
            layers[layer] = {'format': 'float8_e4m3fn'}
        tensors[f'{layer}.{"scale_weight" if kind == "old fp8" else "weight_scale"}'] = scale
    return tensors, {'_quantization_metadata': json.dumps({'layers': layers})} if kind == 'fp8' else None


class TestSafetensors(unittest.TestCase):

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def write(self, name, tensors, metadata=None):
        """Write a file with these tensors, or with empty tensors of these shapes."""
        import torch
        from safetensors.torch import save_file

        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors = {key: torch.zeros(value, dtype=torch.bfloat16) if isinstance(value, tuple) else value for key, value in tensors.items()}
        save_file(tensors, path, metadata)
        return path

    SDXL = {'model.diffusion_model.input_blocks.0.0.weight': (320, 4, 3, 3), 'model.diffusion_model.label_emb.0.0.weight': (1280, 2816)}
    OTHERS = {'first_stage_model.x': (1,), 'conditioner.embedders.0.x': (1,), 'conditioner.embedders.1.x': (1,)}

    def test_recognize_base(self):
        files = {
            'flux-2-klein-4b.safetensors': (FLUX2, 'flux2-klein-4b'),
            'qwen_image_2.1_turbo_bf16.safetensors': (QWEN, 'qwen-2.1-turbo'),
            'wan.safetensors': (WAN, 'wan2.2-5b'),
            'my_sdxl.safetensors': ({**self.SDXL, **self.OTHERS}, 'sdxl'),
            'v_pred.safetensors': ({**self.SDXL, **self.OTHERS, 'v_pred': (1,)}, None),
            'lora.safetensors': ({'lora_unet_x.lora_down.weight': (4, 4)}, None),
        }
        for name, (tensors, base) in files.items():
            path = self.write(name, tensors)
            self.assertEqual(utils.safetensors_base(path), base, name)
        model = pixmotion(model_dir=self.root)
        self.assertEqual(model.find_model('my_sdxl.safetensors'), self.root / 'my_sdxl.safetensors')
        preset = model._preset('my_sdxl.safetensors')
        self.assertEqual((preset['base'], set(preset['files'])), ('sdxl', set(utils.CHECKPOINT_PARTS)))
        self.assertEqual(set(model._preset('wan.safetensors')['files']), {'transformer'})
        self.assertEqual(set(pixmotion()._preset(self.write('unet.safetensors', self.SDXL))['files']), {'unet'})
        model.models()
        with self.assertRaises(ValueError):
            model._preset('lora.safetensors')
        path.write_bytes(path.read_bytes()[:-1])
        self.assertIsNone(utils.safetensors_base(path))
        self.assertIsNone(model.find_model('lora.safetensors'))

    def test_same_weights(self):
        import torch

        def found():
            files = utils.list_files(utils.list_folders(self.root), '.safetensors')
            return utils.same_weights('Qwen/Qwen-Image-2.1', utils.list_folders(self.root), files)

        compressed = compress({'x.weight': torch.ones(4, 16)}, 'int8')[0]
        self.write('diffusion_models/qwen_image_2.1_int8_convrot.safetensors', compressed)
        self.write('diffusion_models/my_qwen_image_2.1.safetensors', QWEN)
        self.assertEqual(found(), {})  # compressed or changed, so only used when asked for
        small = self.write('text_encoders/qwen3vl_8b_int8_convrot.safetensors', compressed)
        self.assertEqual(found(), {'text_encoder': small})
        full = self.write('text_encoders/qwen3vl_8b_bf16.safetensors', {'x.weight': (4, 16)})
        transformer = self.write('diffusion_models/qwen_image_2.1_bf16.safetensors', QWEN)
        self.assertEqual(found(), {'text_encoder': full, 'transformer': transformer})
        self.assertEqual(pixmotion(model_dir=self.root)._same_weights(utils.preset('qwen-2.1'), ('transformer',)), {'text_encoder': full})
        # What is already there in diffusers format comes first.
        copy = self.root / 'models--Qwen--Qwen-Image-2.1' / 'snapshots' / 'abc'
        (copy / 'text_encoder').mkdir(parents=True)
        (copy / 'model_index.json').write_text('{}')
        (copy / 'text_encoder' / 'config.json').write_text('{}')
        self.assertEqual(set(found()), {'text_encoder', 'transformer'})
        write_weights(copy / 'text_encoder' / 'model.safetensors')
        self.assertEqual(set(found()), {'transformer'})

    def test_compression(self):
        import torch

        weights = {'a.weight': torch.randn(8, 32), 'a.bias': torch.randn(8), 'norm.weight': torch.randn(8)}
        for kind in ('fp8', 'old fp8', 'int8'):
            path = self.write('x.safetensors', *compress(weights, kind))
            self.assertLessEqual(utils.compression(path), utils.UNPACKABLE)
            result = utils.read_weights(path, torch.float32)
            self.assertEqual(set(result), set(weights))
            for name, value in weights.items():
                self.assertLess((result[name] - value).norm(), 0.05 * value.norm(), (kind, name))
        note = torch.tensor(list(b'{"format": "nvfp4"}'), dtype=torch.uint8)
        path = self.write('nvfp4.safetensors', {**WAN, 'a.weight': torch.zeros(4, 4, dtype=torch.uint8), 'a.comfy_quant': note})
        self.assertEqual(utils.compression(path), {'nvfp4'})
        with self.assertRaisesRegex(ValueError, 'nvfp4'):
            pixmotion()._preset(path)

    def test_load_text_encoders(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3VLConfig, Qwen3VLForConditionalGeneration, UMT5Config, UMT5EncoderModel

        text = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                    num_key_value_heads=2, head_dim=16)
        vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32, deepstack_visual_indexes=[0])
        rope = {'rope_type': 'default', 'mrope_section': [4, 2, 2], 'rope_theta': 10000.}
        models = [
            Qwen3ForCausalLM(Qwen3Config(**text)),
            Qwen3VLForConditionalGeneration(Qwen3VLConfig(text_config={**text, 'rope_scaling': rope}, vision_config=vision)),
            UMT5EncoderModel(UMT5Config(vocab_size=64, d_model=32, d_kv=16, d_ff=64, num_layers=1, num_heads=2)),
        ]
        ids = torch.arange(1, 9)[None]
        for original in models:
            name = type(original).__name__
            original.eval().config.save_pretrained(self.root / name)
            weights = {key.replace('language_model.', ''): value.clone() for key, value in original.state_dict().items()}
            for kind in ('full', 'int8'):
                tensors, metadata = (weights, None) if kind == 'full' else compress(weights, kind)
                path = self.write('x.safetensors', tensors, metadata)
                loaded = utils.load_part(utils.read_weights(path, torch.float32), name, self.root / name, torch.float32)
                with torch.inference_mode():
                    expected, result = original(ids)[0], loaded(ids)[0]
                self.assertLess((result - expected).norm(), (0.1 if kind == 'int8' else 1e-5) * expected.norm(), (name, kind))
            del tensors[next(key for key in tensors if key.endswith('.weight') and 'norm' in key)]
            path = self.write('x.safetensors', tensors, metadata)
            with self.assertRaises(ValueError):
                utils.load_part(utils.read_weights(path, torch.float32), name, self.root / name, torch.float32)


class TestLogin(unittest.TestCase):

    def setUp(self):
        env = {k: v for k, v in os.environ.items() if k not in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN')}
        self.enterContext(mock.patch.dict(os.environ, env, clear=True))
        self.get_token = self.enterContext(mock.patch('huggingface_hub.get_token', return_value=None))
        self.whoami = self.enterContext(mock.patch('huggingface_hub.whoami', return_value={'name': 'fox'}))
        # autospec, so that an argument that huggingface_hub doesn't have fails
        self.hub_login = self.enterContext(mock.patch('huggingface_hub.login', autospec=True))

    @staticmethod
    def error(cls, status):
        return cls('no access', response=mock.Mock(status_code=status, headers={}))

    def test_login(self):
        self.assertEqual(pixmotion().login(), 'fox')
        self.hub_login.assert_called_once_with(skip_if_logged_in=False)
        self.assertEqual(pixmotion().login('hf_x'), 'fox')
        self.hub_login.assert_called_with(token='hf_x')

    def test_already_logged_in(self):
        from huggingface_hub.errors import HfHubHTTPError

        self.get_token.return_value = 'hf_x'
        self.assertEqual(pixmotion().login(), 'fox')
        self.hub_login.assert_not_called()
        main(['login', '--force'])
        self.hub_login.assert_called_once()
        self.whoami.side_effect = [self.error(HfHubHTTPError, 401), {'name': 'fox'}]  # expired
        main(['login'])
        self.assertEqual(self.hub_login.call_count, 2)
        self.whoami.side_effect = self.error(HfHubHTTPError, 500)
        with self.assertRaises(HfHubHTTPError):
            pixmotion().login()
        self.assertEqual(self.hub_login.call_count, 2)

    def test_message_if_no_access(self):
        from huggingface_hub.errors import GatedRepoError

        for status, text in ((401, r'needs a Hugging Face login(.|\n)*model\.login\(\)'), (403, 'account has no access')):
            wrapped = OSError('from diffusers')
            wrapped.__cause__ = self.error(GatedRepoError, status)
            for error in (self.error(GatedRepoError, status), wrapped):
                with mock.patch.object(utils, 'gpu_gb', return_value=24), mock.patch.object(pixmotion, '_locate', side_effect=error), \
                        self.assertRaisesRegex(RuntimeError, text):
                    pixmotion(model=REPO).load()
        self.assertIsNone(utils.access_help(REPO, OSError('something else')))


class TestLoadCheckpoint(unittest.TestCase):

    def test_load(self):
        """A whole checkpoint comes from the file, and only the settings from the base model."""
        import torch
        from diffusers import StableDiffusionXLPipeline
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder).resolve()
            shapes = {**TestSafetensors.SDXL, **TestSafetensors.OTHERS}
            save_file({name: torch.zeros(shape) for name, shape in shapes.items()}, folder / 'sd_xl_base_1.0.safetensors')
            base = folder / 'models--stabilityai--stable-diffusion-xl-base-1.0' / 'snapshots' / 'abc'
            parts = {'unet': 'UNet2DConditionModel', 'vae': 'AutoencoderKL', 'text_encoder': 'CLIPTextModel',
                     'text_encoder_2': 'CLIPTextModelWithProjection', 'scheduler': 'EulerDiscreteScheduler'}
            for part in parts:
                (base / part).mkdir(parents=True)
                (base / part / 'config.json').write_text('{}')
            index = {'_class_name': 'StableDiffusionXLPipeline', **{part: ['x', name] for part, name in parts.items()}}
            (base / 'model_index.json').write_text(json.dumps(index))
            for name in ('sdxl', 'sd_xl_base_1.0.safetensors'):
                model = pixmotion(model=name, model_dir=folder, memory='full')
                with mock.patch.object(utils, 'gpu_gb', return_value=24), mock.patch.object(torch.cuda, 'empty_cache'), \
                        mock.patch.object(utils, 'load_part', side_effect=lambda weights, name, *args: name) as load_part, \
                        mock.patch.object(StableDiffusionXLPipeline, 'from_pretrained') as from_pretrained:
                    model.load()
                self.assertEqual(load_part.call_count, 4)
                self.assertEqual(from_pretrained.call_args.args, (str(base),))
                loaded = from_pretrained.call_args.kwargs
                self.assertEqual({part: loaded[part] for part in utils.CHECKPOINT_PARTS}, {part: parts[part] for part in utils.CHECKPOINT_PARTS})
                self.assertNotIn('variant', loaded)
            self.assertEqual(model.incomplete_models(), [])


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
        # One image is returned as it is, not in a list.
        image = self.model.text2image('fox', width=100, height=70)
        self.assertEqual(image.size, (96, 64))
        self.assertEqual(self.model.results, [image])
        with self.assertRaises(ValueError):
            self.model.text2image('fox', not_an_option=1)

    def test_text_image2image(self):
        photo = Image.new('RGB', (300, 200))
        image = self.model.text_image2image('night', photo, resolution=512, strength=0.4)
        self.assertEqual(image.size, (640, 416))
        self.assertEqual(self.pipe.call['strength'], 0.4)
        self.assertEqual(len(self.model.text_image2image('night', photo, n=2)), 2)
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
            with mock.patch.object(pixmotion, 'load', return_value=FakePipe()) as load:
                main(['text2image', 'fox', '--turbo', '--seed', '3', '-o', f'{folder}/fox.png'])
                self.assertEqual(load.call_args.args[0], utils.MODEL_TURBO)
                main(['text2image', 'fox', '--model', 'sdxl', '-n', '2', '-o', f'{folder}/two.png'])
                main(['text_image2image', 'night', '--model', 'sdxl', '-i', f'{folder}/fox.png', '-o', f'{folder}/night.png'])
            self.assertEqual({path.name for path in Path(folder).iterdir()}, {'fox.png', 'two_1.png', 'two_2.png', 'night.png'})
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
