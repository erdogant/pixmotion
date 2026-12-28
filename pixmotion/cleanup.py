"""Turn models in the layout of the Hugging Face cache into normal files.

Name        : cleanup.py
Author      : Erdogan Taskesen
Contact     : erdogant@gmail.com
github      : https://github.com/erdogant/pixmotion
Licence     : See licences

In that layout, a models--org--name folder has a snapshots folder with links to the data. The data itself is in a blobs
folder: in the one of the model, or in one next to it that all models share.

First every file gets its normal name, and only then the old folders are removed. The data that is not used by any other
model is removed last. So if something goes wrong halfway, a file is never lost.

"""
import filecmp
import os
import re
import shutil
from pathlib import Path

from pixmotion import utils

import logging
logger = logging.getLogger(__name__)

SHARED_MARKER = ".huggingface-shared-blobs"  # only a blobs folder with this file is shared by all models
WEIGHTS = (".gguf", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".msgpack", ".h5", ".onnx", ".onnx_data", ".pb")


def make_plan(model_dir):
    """Decide what to do with each model in the layout of the Hugging Face cache. Nothing is changed.

    Returns
    -------
    dict
        models : list of dict with the name, folder, action, target, files, dropped and reason of each model. The action is
        'convert', 'remove' (nothing useful is in it) or 'keep'. files has the (source, target) of each file.
        caches : the folders that hold the models--... folders and the shared blobs.
        gb : the space that is freed.

    """
    folders = utils.list_folders(model_dir)
    cached = [folder for folder in folders if folder.name.startswith("models--")]
    normal = {}
    for extension in (".gguf", ".safetensors"):
        for path in utils.list_files(folders, extension):
            if not utils.in_hf_cache(path):
                normal.setdefault(path.name.lower(), path)
    models, taken = [], set()
    for folder in cached:
        item = _plan_model(folder, Path(model_dir), folders, normal)
        targets = {str(target).lower() for _, target in item["files"]}
        if item["target"] and item["target"] != Path(model_dir):
            targets.add(str(item["target"]).lower())
        if targets & taken:
            item.update(action="keep", files=[], reason="another model has the same name")
        else:
            taken |= targets
        models.append(item)
    stores = {folder.parent for folder in folders if folder.name == "blobs" and (folder / SHARED_MARKER).is_file()}
    plan = {"models": models, "caches": sorted(stores | {folder.parent for folder in cached})}
    return {**plan, "gb": _freed_gb(plan, folders)}


def _plan_model(folder, model_dir, folders, normal):
    repo = folder.name.removeprefix("models--").replace("--", "/", 1)
    item = {"name": repo, "folder": folder, "action": "keep", "target": None, "files": [], "dropped": [], "reason": ""}
    versions = [(version, sorted(path for path in version.rglob("*") if path.is_file())) for version in utils._snapshots(folder)]
    versions = [(version, files) for version, files in versions if files]
    if not versions:
        blobs = [path for path in folder.glob("blobs/*") if path.suffix != ".incomplete" and path.exists()]
        if blobs:
            return {**item, "reason": "its files have no names"}
        return {**item, "action": "remove", "reason": "it has no finished files"}

    # A model in diffusers format becomes a folder. The most complete version is used, and otherwise the current one.
    parts = {version: utils._components(version) for version, _ in versions}
    if repo.lower() == utils.FILTER_ID:
        parts = {version: found or utils.FILTER_PARTS for version, found in parts.items()}
    if any(parts.values()):
        version, files = min((item for item in versions if parts[item[0]]),
                             key=lambda item: len(utils._missing_parts(item[0], parts[item[0]])))
        copies = [path for path in utils._folders_of(repo, folders) if not path.name.startswith("models--") and _files(path)]
        target = copies[0] if copies else model_dir / repo.split("/")[-1]
        pairs = []
        for path in files:
            new = target / path.relative_to(version)
            if new.is_file() and new.suffix.lower() in WEIGHTS and new.stat().st_size != path.stat().st_size:
                return {**item, "reason": f"{target} holds another version of it"}
            if not new.is_file() or new.suffix.lower() in WEIGHTS:  # otherwise, keep the settings that are there
                pairs.append((path, new))
        data = {_file_id(path) for path in files}
        dropped = [path for other, older in versions if other != version for path in older
                   if path.suffix.lower() in WEIGHTS and _file_id(path) not in data]
        return {**item, "action": "convert", "target": target, "files": pairs, "dropped": dropped}

    # Single files, such as a repo with GGUF files, go straight into model_dir.
    single = {}
    dropped = []
    for _, files in versions:
        for path in files:
            if path.suffix.lower() not in (".gguf", ".safetensors"):
                dropped.append(path)
            elif path.name.lower() not in single:
                single[path.name.lower()] = path
            elif not path.samefile(single[path.name.lower()]):
                return {**item, "reason": f"it has more than one {path.name}"}
    known = [path for path in single.values() if (utils.gguf_base if utils.is_gguf(path) else utils.safetensors_base)(path)]
    if not known:
        return {**item, "reason": "pixmotion can't use it as an image or video model"}
    if any(path.suffix.lower() in WEIGHTS for path in dropped):
        return {**item, "reason": "it has files that pixmotion doesn't know"}
    pairs = []
    for name, path in single.items():
        new = normal.get(name, model_dir / path.name)
        if new.is_file() and new.stat().st_size != path.stat().st_size:
            return {**item, "reason": f"{new} is another file with the same name"}
        pairs.append((path, new))
    return {**item, "action": "convert", "target": model_dir, "files": pairs, "dropped": dropped}


def _file_id(path):
    """Two names with the same id share the same data."""
    info = os.stat(path)
    return info.st_dev, info.st_ino


def _files(folder):
    """All files in a folder that are not links."""
    return [path for path in Path(folder).rglob("*") if path.is_file() and not path.is_symlink()]


def _unused_data(cache, removed=()):
    """The files in the shared blobs folder that no model uses, apart from the removed folders."""
    store = cache / "blobs"
    if not (store / SHARED_MARKER).is_file():
        return []
    used = set()
    for folder in cache.iterdir():
        if folder == store or folder in removed or not folder.is_dir():
            continue
        for path in folder.rglob("*"):
            if path.is_symlink():
                try:
                    used.add(_file_id(path))
                except FileNotFoundError:  # a broken link
                    continue
    return [path for path in store.glob("*/*") if re.fullmatch(r"[0-9a-f]{64}", path.name)
            and not path.is_symlink() and _file_id(path) not in used]


def _freed_gb(plan, folders):
    """The size of the data that is removed and has no normal name, before or after converting."""
    removed = [item["folder"] for item in plan["models"] if item["action"] != "keep"]
    gone = [path for folder in removed for path in _files(folder)]
    gone += [path for cache in plan["caches"] for path in _unused_data(cache, removed)]
    sizes = {_file_id(path): path.stat().st_size for path in gone}
    for item in plan["models"]:
        for source, target in item["files"]:
            if not target.is_file():
                sizes.pop(_file_id(source), None)
    for folder in folders:  # data that already has a normal name too
        if not utils.in_hf_cache(folder / "x") and "blobs" not in folder.relative_to(folders[0]).parts:
            for path in folder.rglob("*") if (folder / "model_index.json").is_file() else folder.glob("*"):
                if path.is_file():
                    sizes.pop(_file_id(path), None)
    return sum(sizes.values()) / 1e9


def show_plan(plan, model_dir):
    """Print what apply_plan does."""
    converted = [item for item in plan["models"] if item["action"] == "convert"]
    removed = [item for item in plan["models"] if item["action"] == "remove"]
    kept = [item for item in plan["models"] if item["action"] == "keep"]
    if converted:
        print("These models become normal files:")
        for item in converted:
            print(f"  {item['name']}")
            if item["target"] == Path(model_dir):
                for source, target in item["files"]:
                    print(f"{'':6}{utils.size_gb(source.resolve()):>6.2f} GB  {target}{' (already there)' if target.is_file() else ''}")
            else:
                gb = sum(utils.size_gb(source.resolve()) for source, _ in item["files"])
                print(f"{'':6}{gb:>6.2f} GB  {item['target']}{os.sep}")
            if item["dropped"]:
                what = "from an older version" if item["target"] != Path(model_dir) else "which pixmotion doesn't use"
                print(f"{'':6}Not kept, {what}: {', '.join(sorted({path.name for path in item['dropped']}))}")
        print()
    folders = [item["folder"] for item in converted + removed]
    unused = [path for cache in plan["caches"] for path in _unused_data(cache, folders)]
    if folders or unused:
        print("Then these are removed:")
        for folder in folders:
            print(f"  {folder}")
        for cache in plan["caches"]:
            if (cache / "blobs" / SHARED_MARKER).is_file():
                needed = any(item["folder"].parent == cache for item in kept)
                print(f"  {cache / 'blobs'}{' (only what no other model uses)' if needed else ''}")
        print()
    if kept:
        print("These stay as they are:")
        for item in kept:
            print(f"  {item['folder']}: {item['reason']}")
        print()


def apply_plan(plan):
    """Do what make_plan decided. Returns the models that were converted or removed."""
    done = []
    for item in plan["models"]:
        if item["action"] == "keep":
            continue
        try:
            _convert(item)
        except OSError as error:
            logger.warning(f"{item['name']} stays as it is: {error}")
            continue
        try:
            shutil.rmtree(item["folder"])
        except OSError as error:  # such as a file that is in use
            logger.warning(f"Could not remove {item['folder']} completely. Close other programs that use it, and try again: {error}")
            continue
        shutil.rmtree(item["folder"].parent / ".locks" / item["folder"].name, ignore_errors=True)
        done.append(item)
    for cache in plan["caches"]:
        try:
            _clean_cache(cache)
        except OSError as error:
            logger.warning(f"Could not clean {cache} completely: {error}")
    return done


def _convert(item):
    """Give every file of a model its normal name. If that fails, the new names are removed again."""
    created = []
    new_folders = {folder for _, target in item["files"] for folder in target.parents if not folder.exists()}
    try:
        for source, target in item["files"]:
            if not target.is_file():
                _link_or_copy(source.resolve(), target)
                created.append(target)
            elif not target.samefile(source):
                logger.info(f"Comparing {target} with its copy")
                if not filecmp.cmp(source, target, shallow=False):
                    raise OSError(f"{target} is another file with the same name")
    except OSError:
        for path in created:
            path.unlink(missing_ok=True)
        for folder in sorted(new_folders, reverse=True):  # the deepest ones first
            if folder.is_dir():
                folder.rmdir()
        raise


def _link_or_copy(source, target):
    """Give a file a second name (a hard link), which takes no extra space, or copy it if the drive doesn't support that."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
        return
    except OSError:
        logger.info(f"Copying {target.name}")
    part = target.with_name(target.name + ".part")
    try:
        shutil.copyfile(source, part)
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def _clean_cache(cache):
    """Remove the shared data that no model uses, and the last remains of the cache if it is empty."""
    store = cache / "blobs"
    for path in _unused_data(cache):
        path.unlink()
        for extra in (".refs", ".lock"):
            path.with_name(path.name + extra).unlink(missing_ok=True)
    if any("--" in folder.name for folder in cache.iterdir() if folder.is_dir()):
        return
    if (store / SHARED_MARKER).is_file() and all(path.name == SHARED_MARKER or path.suffix in (".refs", ".lock") for path in _files(store)):
        shutil.rmtree(store)
    locks = cache / ".locks"
    if locks.is_dir() and all(path.suffix == ".lock" for path in _files(locks)):
        shutil.rmtree(locks)
    tag = cache / "CACHEDIR.TAG"  # tells backup programs to skip this folder, which now holds normal files
    if tag.is_file():
        tag.unlink()
