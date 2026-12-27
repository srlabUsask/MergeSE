"""Gets the current version of models and datasets from the Hugging Face Hub, in a process of its own.

    python -m server.fetch '[{"model": "org/name", "kept": false}, {"tokenizer": "org/name", "kept": true},
                             {"dataset": {"id": ...}, "place": "/folder/name", "kept": false}]' answers.json

A process can be stopped at any moment, gives its memory back, and cannot take the server down with it. Progress is told
in `[progress]` lines, as by the command line tool. The answers come in the order of the questions:

    {"path", "version", "public", "notes"}  where it is, which version, may everybody read it, what to know about it
    {"problem", "use_kept", "for_operator"} why it cannot be had now, whether the server's copy ("kept") will do, and
                                            whether the problem is one of this server
    null                                    not tried, because something else cannot be had
"""
from __future__ import annotations

import errno
import json
import os
import sys
import tempfile
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List

from mergese_data import HubDataset, HubRefusal, not_open_to_all, why_hub_failed
from mergese_models import TOKENIZER_FILES
from mergese_tasks import UserError, lacking
from server import config, facts, hub, storage

# None: use the operator's login if there is one. False: do not.
_TOKEN = None if config.HUB_USE_TOKEN else False
_PATIENCE = 15              # seconds to wait for an answer to a question
_INSTEAD = "Download it yourself and upload it here."
_CANNOT_WRITE = (errno.EACCES, errno.EPERM, errno.EROFS)


def _say(text: str) -> None:
    """Print in one piece. print() writes the end of a line on its own, and another thread can get in between."""
    sys.stdout.write(f"{text}\n")
    sys.stdout.flush()


def _progress(done: int, total: int, label: str) -> None:
    _say("[progress] " + json.dumps({"done": done, "total": total, "label": label}))


@contextmanager
def _meter(label: str, total: int, count: Callable[[], int]) -> Iterator[None]:
    """Report `count()` once a second while the block runs."""
    _progress(0, total, label)
    finished = threading.Event()

    def watch() -> None:
        while not finished.wait(1):
            _progress(min(count(), total), total, label)

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    try:
        yield
    finally:
        finished.set()
        thread.join()
    _progress(total, total, label)


def _look_up(item: Dict[str, Any]) -> Callable[[], dict]:
    """Ask the Hub about one thing, and return the step that gets what is missing of it here."""
    from huggingface_hub import HfApi

    name = _name(item)
    _say(f"Looking up {name} on Hugging Face")
    if "dataset" in item:
        about: Any = HfApi().dataset_info(name, token=_TOKEN, timeout=_PATIENCE)
    else:
        about = HfApi().model_info(name, files_metadata=True, token=_TOKEN, timeout=_PATIENCE)
    if about.gated and _TOKEN is False:
        raise not_open_to_all(name, _INSTEAD)       # not even if it is here already: that was for the operator
    found = {"version": about.sha, "public": not (about.gated or about.private)}
    if "dataset" in item:
        return partial(_rows, _dataset(item), item["place"], found)
    sizes = {f.rfilename: f.size or 0 for f in about.siblings or [] if "/" not in f.rfilename}
    if "tokenizer" in item:
        # Only what turns code into numbers: a few files, for a model that was saved without them.
        files = {n: size for n, size in sizes.items() if n == "config.json" or n in TOKENIZER_FILES}
        return partial(_files, name, f"the tokenizer of {name}", files, found)
    return partial(_files, name, name, _files_of_a_model(name, sizes), found)


def _name(item: dict) -> str:
    return item["dataset"]["id"] if "dataset" in item else item.get("model") or item["tokenizer"]


def _dataset(item: dict) -> HubDataset:
    return HubDataset(**{**item["dataset"], "columns": tuple(item["dataset"]["columns"])})


# ---- models ------------------------------------------------------------------

def _files_of_a_model(hub_id: str, sizes: Dict[str, int]) -> Dict[str, int]:
    weights, others = facts.model_files(sizes, pickles=True)
    if "config.json" not in sizes or not weights:
        what = ("It is a LoRA adapter, which only works together with its base model."
                if "adapter_config.json" in sizes else
                "It has no config.json." if "config.json" not in sizes else "It has no weights for PyTorch.")
        raise UserError(f"{hub_id} is not a model that can be used here. {what}", "Pick another model.")
    return {name: sizes[name] for name in weights + others}


def _files(hub_id: str, what: str, files: Dict[str, int], found: dict) -> dict:
    """Download those of `files` that are not here yet."""
    from huggingface_hub import snapshot_download

    folder = hub.snapshot(hub_id, found["version"])
    missing = {name: size for name, size in files.items() if not os.path.isfile(folder / name)}
    if missing:
        total = sum(files.values())
        if config.HUB_MODEL_MAX_BYTES and total > config.HUB_MODEL_MAX_BYTES:
            raise UserError(f"{hub_id} is too large: refusing to download {total / storage.GB:.1f} GB. The limit of "
                            f"this server is {config.HUB_MODEL_MAX_BYTES / storage.GB:.3g} GB.",
                            "Pick a smaller model.")
        hub.claim(hub_id)
        size = sum(missing.values())
        storage.require_space(config.HUB_CACHE, size)
        _say(f"Downloading {what} ({len(missing)} file{'s' * (len(missing) != 1)}, {size / 1e6:,.0f} MB)")
        blobs = hub._folder(hub_id) / "blobs"
        before = storage.size_of(blobs)
        with _meter(f"Downloading {what} (MB)", max(1, round(size / 1e6)),
                    lambda: (storage.size_of(blobs) - before) // 10 ** 6):
            snapshot_download(hub_id, revision=found["version"], allow_patterns=list(missing), token=_TOKEN)
        if not all(os.path.isfile(folder / name) for name in missing):
            raise UserError(f"{hub_id} could not be downloaded completely.", "Try again in a few minutes.")
    return {**found, "path": str(folder), "notes": []}


# ---- datasets ----------------------------------------------------------------

def _rows(wanted: HubDataset, place: str, found: dict) -> dict:
    """Read the rows, unless an earlier job did."""
    target = Path(f"{place}-{found['version'][:12]}.csv")
    about = target.with_suffix(".json")
    kept = storage.read_json(about)
    if target.is_file() and isinstance(kept, dict):
        storage.touch(target)
        storage.touch(about)
        return {**kept, **found, "path": str(target)}
    # Under another name until it is complete, because other jobs may look for the same file.
    part = target.with_name(f"{target.name}.{os.getpid()}.part")
    try:
        notes, more, _ = replace(wanted, revision=found["version"]).download(
            part, _TOKEN, lambda done, total: _progress(done, total, f"Reading {wanted.id} (rows)"))
        answer = {**found, "path": str(target), "notes": notes, "first_rows_only": more}
        storage.write_json(about, answer)
        os.replace(part, target)
        return answer
    finally:
        part.unlink(missing_ok=True)


# ---- answers -----------------------------------------------------------------

def _careful(item: dict, step: Callable, *given: Any) -> Any:
    """The result of a step, or an answer that says why there is none."""
    try:
        return step(*given)
    except Exception as e:
        return _why_not(item, e)


def _why_not(item: dict, e: Exception) -> dict:
    """The answer that says why this cannot be had now."""
    name = _name(item)
    problem = e if isinstance(e, UserError) else why_hub_failed(e, name, _INSTEAD)
    # What this server lacks also goes into its log. So it does not repeat the name, which a visitor typed.
    if problem is None and (too_little := lacking(e)):
        problem = UserError(too_little, status=507)         # worker.py puts it into words for visitors
    if problem is None and isinstance(e, OSError) and e.errno in _CANNOT_WRITE:
        problem = UserError("The download failed because this server cannot write to its folder for files from Hugging "
                            "Face.", "Upload the files instead, or tell the operator.", status=507)
    if problem is None:
        _say(traceback.format_exc().rstrip())
        problem = UserError(f"{name} could not be downloaded, for a reason that MergeSE does not know.",
                            "The log shows more. Upload the files instead.")
    # The Hub may say that visitors are not to have it (any more). Then an earlier copy will not do either.
    refused = isinstance(problem, HubRefusal) and _TOKEN is False
    return {"problem": problem.format_message(), "use_kept": item["kept"] and not refused,
            "for_operator": problem.status >= 500}


def main(wanted: List[dict], answers: Path) -> int:
    # `datasets` takes a name for a folder when there is one, so start where there are none.
    os.chdir(tempfile.mkdtemp())
    # All questions first, and at the same time: nobody should wait for a large download to learn of a typo in the
    # next name.
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            found = list(pool.map(lambda item: _careful(item, _look_up, item), wanted))
    except Exception as e:          # the system does not allow this process one more thread
        found = [_why_not(item, e) for item in wanted]
    hopeless = any(isinstance(f, dict) and not f["use_kept"] and "tokenizer" not in item
                   for item, f in zip(wanted, found))
    storage.write_json(answers, [f if isinstance(f, dict) else None if hopeless else _careful(item, f)
                                 for item, f in zip(wanted, found)])
    return 0


if __name__ == "__main__":
    code = main(json.loads(sys.argv[1]), Path(sys.argv[2]))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)      # threads of the download libraries sometimes keep a normal exit waiting
