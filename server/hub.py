"""The Hugging Face cache on this machine: what is complete, who may use it, what is in use, what can go.

Downloads happen in fetch.py, in a process of their own.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from mergese_data import HubDataset
from mergese_models import has_vocabulary
from server import config, facts, jobs, storage

log = logging.getLogger("mergese")

# In the folder of every model that this server downloaded. Its date is the last use. Only marked folders
# are ever deleted: the cache may be the operator's own, with models we know nothing about.
_MARK = ".mergese"

# What jobs got from the Hub: {name: {"model": version, "tokenizer": version, "public": bool}}. The folders do not tell:
# one looks the same when a small file could not be downloaded, and nothing says that a model is not for everybody.
_KNOWN = config.ARTIFACTS_ROOT / "_hub.json"
_writing = threading.Lock()


def _folder(hub_id: str) -> Path:
    return config.HUB_CACHE / ("models--" + hub_id.replace("/", "--"))


def snapshot(hub_id: str, version: str) -> Path:
    """Where the Hub's library keeps this version (a commit) of a model."""
    return _folder(hub_id) / "snapshots" / version


def _known() -> Dict[str, dict]:
    """What `remember` wrote. If the disk does not answer, that is raised, because `evict` deletes what is not known."""
    try:
        return json.loads(_KNOWN.read_bytes())
    except (*storage.GONE, ValueError):
        return {}


def remember(hub_id: str, what: str, version: str, public: bool) -> None:
    """This version of a model, or of its "tokenizer", is complete now."""
    with _writing:
        known = {name: facts_ for name, facts_ in _known().items() if storage._safe_iterdir(_folder(name))}
        known[hub_id] = {**known.get(hub_id, {}), what: version, "public": public}
        storage.write_json(_KNOWN, known)


def cached(hub_id: str, what: str = "model") -> Optional[Path]:
    """A complete copy of a Hub model on this machine that everybody here may use, or None. If `what` is "tokenizer", it
    may lack the weights.

    Jobs get this folder rather than the name: some versions of transformers cannot find a model by
    name while offline, even when it is in the cache.
    """
    # Not `_known`: without an answer from the disk, a job only has to ask the Hub again.
    folder, known = _folder(hub_id), (storage.read_json(_KNOWN) or {}).get(hub_id, {})
    # The operator opened the whole cache to everybody: with their login, or by filling it for a server that does not
    # download anything.
    for_all = config.HUB_USE_TOKEN or not config.HUB_DOWNLOADS
    if not (for_all or known.get("public")) or not os.access(folder / "snapshots", os.R_OK | os.X_OK):
        return None         # not there or closed to us, as it happens in a cache that several people share
    if for_all and not (folder / _MARK).exists():
        current = _current(folder)
        found: Iterable[Path] = sorted(storage._safe_sorted_by_mtime(folder / "snapshots"),
                                       key=lambda p: p.name != current)
    else:
        found = [snapshot(hub_id, known[key]) for key in (what, "model") if known.get(key)]
    is_complete = has_vocabulary if what == "tokenizer" else facts.is_model
    return next((path for path in found if is_complete(path)), None)


def _current(folder: Path) -> Optional[str]:
    """The version that somebody downloaded last by the name of the model alone, if the Hub's library noted one."""
    try:
        return (folder / "refs" / "main").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None


# ---- rows of datasets --------------------------------------------------------

def rows_place(wanted: HubDataset) -> Path:
    """The rows of a dataset are kept in <this>-<version>.csv, and what to know about them in a .json file beside it."""
    return config.HUB_DATASETS_ROOT / hashlib.sha256(repr(wanted).encode()).hexdigest()[:32]


def kept_rows(wanted: HubDataset) -> Optional[dict]:
    """What fetch.py wrote about the rows that a job used last, if everybody here may read them."""
    begin = rows_place(wanted).name + "-"
    for path in storage._safe_sorted_by_mtime(config.HUB_DATASETS_ROOT):
        if path.name.startswith(begin) and path.suffix == ".csv":
            about = storage.read_json(path.with_suffix(".json"))
            if isinstance(about, dict) and (about["public"] or config.HUB_USE_TOKEN):
                return {**about, "path": str(path)}
    return None


# ---- making room -------------------------------------------------------------

def claim(hub_id: str) -> None:
    """Call before a download. Marks the folder as ours, unless the operator already had one: then even a
    download that is cancelled halfway can be cleaned up later."""
    folder = _folder(hub_id)
    if not folder.exists():
        folder.mkdir(parents=True)
        (folder / _MARK).touch()


def mark_used(hub_id: str) -> None:
    storage.touch(_folder(hub_id) / _MARK)


def require_space(where: Path, needed: int) -> None:
    """Refuse work that would fill the disk, but not because of models that can be downloaded again."""
    if not storage.has_space(where, needed):
        evict(needed)
    storage.require_space(where, needed)


def evict(needed: int = 0) -> None:
    """Delete old versions of the models we downloaded. Then whole models, longest unused first, until the cache is
    within its limit and its disk has room for `needed` more bytes."""
    models = [p for p in storage._safe_iterdir(config.HUB_CACHE) if p.name.startswith("models--")]
    used = {p: storage.last_used(p / _MARK) for p in models}
    ours = sorted((p for p in models if used[p]), key=used.__getitem__)     # the others have no mark that we can see
    if not ours:
        return
    versions = {_folder(hub_id).name: {v for v in known.values() if isinstance(v, str)}
                for hub_id, known in _known().items()}
    for folder in ours:
        # We know nothing about a download that was stopped. It stays for a day, because another try goes on with it.
        # Nor do we know the models of another MergeSE that uses the same cache, so then what is complete stays.
        if folder.name in versions or used[folder] < time.time() - 86400:
            _delete_unless_in_use(folder, versions.get(folder.name))

    limit = config.HUB_CACHE_MAX_BYTES or math.inf
    # With links, because the Hub's library can also keep weights in one folder for all models.
    sizes = {p: storage.size_of(p / "blobs", links=True) for p in models}
    total = sum(sizes.values())
    for folder in ours:
        if total <= limit and storage.has_space(config.HUB_CACHE, needed):
            return
        if _delete_unless_in_use(folder, set()):
            total -= sizes[folder]
            log.info("Removed %s from the model cache to make room.", folder.name)


def _delete_unless_in_use(folder: Path, but_for: Optional[set]) -> bool:
    """Delete all versions of a model but these, or the whole folder if none remains. Without a set of names, those with
    weights stay. False if nothing was deleted, because a job needs the model or because it cannot be read."""
    with jobs.JOBS_LOCK:        # so that no job can start to need it between the check and the removal
        if folder in {_folder(hub_id) for hub_id in jobs.hub_models_in_use()}:
            return False
        try:
            kept = [path for path in _versions(folder)
                    if (_has_weights(path) if but_for is None else path.name in but_for)]
            gone = _superfluous(folder, kept) if kept else [folder]
        except OSError as e:
            log.warning("%s stays in the model cache as it is, because not all of it can be read: %s", folder.name, e)
            return False
        gone = [storage.retire(path) for path in gone]
    for path in gone:
        storage.purge(path)
    if not kept:
        shutil.rmtree(config.HUB_CACHE / ".locks" / folder.name, ignore_errors=True)
    return True


def _versions(folder: Path) -> List[Path]:
    """Not `_safe_iterdir`: if they are closed to us, that does not mean that there are none."""
    try:
        return list((folder / "snapshots").iterdir())
    except FileNotFoundError:
        return []


def _has_weights(version: Path) -> bool:
    """The Hub's library only puts complete files into a version. Fails if the disk does not answer, unlike `facts`."""
    return any(path.suffix in (".safetensors", ".bin") for path in storage._walk(version))


def _superfluous(folder: Path, kept: List[Path]) -> List[Path]:
    """What does not belong to these versions. A version is a folder of links to files in "blobs", which it may share
    with others. A link that cannot be followed is an error, because its file would seem to belong to nobody."""
    needed = {os.path.realpath(path, strict=True) for version in kept for path in storage._walk(version)}
    names = {path.name for path in kept}
    return [path for path in _versions(folder) if path.name not in names] + \
        [path for path in storage._safe_iterdir(folder / "trees") if path.stem not in names] + \
        [path for path in storage._safe_iterdir(folder / "blobs") if os.path.realpath(path, strict=True) not in needed
         and time.time() - path.stat().st_mtime > 600]      # younger ones may belong to another program's download
