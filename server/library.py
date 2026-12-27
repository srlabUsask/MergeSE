"""What this server offers: models, datasets, tasks, examples, and what it is able to do."""
from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import time
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from mergese_data import can_read_hub_datasets
from mergese_tasks import UserError
from server import config, facts, hub, jobs, refs, storage
from server.uploads import FACTS

log = logging.getLogger("mergese")

# Good starting points on the Hugging Face Hub. People can type any other name.
_SUGGESTED_MODELS = ["microsoft/codebert-base", "microsoft/graphcodebert-base", "microsoft/unixcoder-base",
                     "Salesforce/codet5-base"]
_SUGGESTED_DATASETS = [
    {"ref": "hf-dataset://google/code_x_glue_cc_clone_detection_big_clone_bench#split=test",
     "label": "BigCloneBench (test split)",
     "description": "Pairs of Java methods, labelled as clones or not. Part of CodeXGLUE."},
    {"ref": "hf-dataset://google/code_x_glue_cc_defect_detection#split=test",
     "label": "Devign, defect detection (test split)",
     "description": "C functions, labelled as vulnerable or not. Part of CodeXGLUE."},
]



def suggested_label(ref: str) -> Optional[str]:
    """What the page calls this dataset, if it is one of those that it suggests."""
    return next((d["label"] for d in _SUGGESTED_DATASETS if d["ref"] == ref), None)


# ---- the command line tool ---------------------------------------------------

_answers: Dict[Tuple[str, ...], str] = {}
_asking = threading.Lock()
_failed_at = 0.0


def _ask(*words: str) -> str:
    """What the command line tool prints for `words`. Every call starts a Python process, so ask only once."""
    global _failed_at
    with _asking:
        if words not in _answers:
            problem: object = "it failed a moment ago"
            if time.monotonic() - _failed_at > 15 or not _failed_at:
                try:
                    # In another folder, like a job: a command that only works from here would fail there. And with a
                    # copy of the environment, or this fails now and then while a test sets a variable of the original.
                    done = subprocess.run([*config.MERGESE_BIN, *words], capture_output=True, text=True, timeout=60,
                                          stdin=subprocess.DEVNULL, cwd=config.ARTIFACTS_ROOT, env=dict(os.environ))
                    if done.returncode == 0:
                        _answers[words] = done.stdout
                        return done.stdout
                    problem = (done.stderr.strip() or done.stdout.strip() or f"exit code {done.returncode}")[-2000:]
                except (OSError, subprocess.TimeoutExpired) as e:
                    problem = e
                _failed_at = time.monotonic()
                log.error("The MergeSE command line tool does not work, so no job will run. Command: %s. Problem: %s",
                          " ".join([*config.MERGESE_BIN, *words]), problem)
            raise UserError("This server is not ready: its merging tool does not answer.",
                            "Try again in a minute. If it keeps happening, tell the operator.",
                            status=503, retry_after=30)
        return _answers[words]


def version() -> str:
    try:
        return _ask("--version").split()[-1]
    except (UserError, IndexError):
        return "unknown"


def tasks() -> List[dict]:
    return json.loads(_ask("tasks", "--json"))


def warm_up() -> None:
    """Ask now what the first visitors would otherwise wait for."""
    def ask() -> None:
        version()
        features()
        _server_models()
        _server_datasets()
        try:
            tasks()
        except UserError:
            pass        # already in the log
    threading.Thread(target=ask, daemon=True, name="mergese-warm-up").start()


def _installed(package: str) -> Optional[Tuple[int, ...]]:
    """(major, minor) version of a package in this Python, or None."""
    try:
        numbers = metadata.version(package).split(".")
    except metadata.PackageNotFoundError:
        return None
    return tuple(int(n) for n in numbers[:2] if n.isdigit())


@lru_cache(maxsize=1)
def features() -> Dict[str, bool]:
    """What works here, so that the page does not offer what does not."""
    torch = _installed("torch")
    return {
        "hub_models": config.HUB_DOWNLOADS,
        "hub_datasets": config.HUB_DOWNLOADS and can_read_hub_datasets(),
        "torchscript": torch is not None and torch < (2, 16),       # removed in 2.16
        "onnx": _installed("onnx") is not None and _installed("onnxscript") is not None,
    }


# ---- models and datasets -----------------------------------------------------

def library(owner: Optional[str], authenticated: bool) -> dict:
    """Everything the caller can pick from. Who has not signed in sees what everybody may see."""
    found: dict = {
        "authenticated": authenticated,
        "uploads": [], "server": [], "jobs": [],
        "suggestions": [{"ref": hub_id, "label": hub_id, "model": known} for hub_id in _SUGGESTED_MODELS
                        if (known := _hub_facts(hub_id)) or config.HUB_DOWNLOADS],
        "datasets": {"bundled": [{k: v for k, v in d.items() if k != "path"} for d in refs.bundled_datasets()],
                     "uploads": [], "server": [],
                     "suggestions": _SUGGESTED_DATASETS if features()["hub_datasets"] else []},
        "max_upload_bytes": config.MAX_UPLOAD_BYTES,
    }
    if authenticated:
        found["uploads"] = [_uploaded_model(folder) for folder in _mine(config.UPLOADS_ROOT, owner)
                            if os.path.isfile(folder / "config.json")]
        found["server"] = _server_models()
        found["jobs"] = _job_models(owner)
        found["datasets"]["uploads"] = [
            _uploaded_dataset(folder) for folder in _mine(config.DATASET_UPLOADS_ROOT, owner)
            if os.path.isfile(folder / "data.csv")]
        found["datasets"]["server"] = _server_datasets()
    return found


def _mine(root: Path, owner: Optional[str]) -> List[Path]:
    """The folders of finished uploads that the caller may see, newest first."""
    return [f for f in storage._safe_sorted_by_mtime(root)
            if not f.name.startswith("_") and os.path.isdir(f) and storage._owns(f, owner)]


def _times(folder: Path) -> dict:
    used = storage.last_used(folder)
    return {"mtime": used, "expires_at": storage.expires_at(used, config.UPLOAD_TTL_HOURS)}


def _uploaded_model(folder: Path) -> dict:
    return {"ref": f"upload://{folder.name}", "label": storage.read_label(folder), "size": storage.size_of(folder),
            **_times(folder), "model": facts.model_facts(folder)}


def _uploaded_dataset(folder: Path) -> dict:
    about = storage.read_json(folder / FACTS)
    if not isinstance(about, dict):
        about = {}          # uploaded to an older version of this server
    try:
        size = (folder / "data.csv").stat().st_size
    except OSError:
        size = 0            # deleted just now
    return {"ref": f"dataset://{folder.name}", "label": storage.read_label(folder), "size": size,
            "rows": about.get("rows"), "kind": about.get("kind"), "label_counts": about.get("label_counts"),
            "label_names": about.get("label_names"), **_times(folder)}


def _job_models(owner: Optional[str]) -> List[dict]:
    """Models made by finished jobs."""
    found = []
    for job in jobs.visible_to(owner):
        folder = job.folder / job.output["ref"].rpartition("/")[2] if job.output else None
        if job.status == "done" and folder and facts.is_model(folder):
            found.append({"ref": job.output["ref"], "label": job.title, "size": job.output["size"], "kind": job.kind,
                          "job_id": job.id, "finished_at": job.finished_at, "expires_at": jobs.expires_at(job),
                          "model": facts.model_facts(folder)})
    return found


_told: Set[str] = set()
_telling = threading.Lock()


def _operators_folder(setting: str, place: str) -> Optional[Path]:
    """The folder that a setting names, or None. If it cannot be read, the log says so, and visitors still get
    everything else."""
    if not place:
        return None
    try:
        os.listdir(place)
        return Path(place)
    except OSError as e:
        problem = (f"{setting} is set to {place}, but that folder cannot be read ({e.strerror}). Visitors see nothing "
                   "of it.")
        with _telling:
            if problem not in _told:        # and not again each time somebody opens the page
                _told.add(problem)
                log.warning(problem)
        return None


def _server_models() -> List[dict]:
    """Models the operator put under MERGESE_CHECKPOINTS."""
    root = _operators_folder("MERGESE_CHECKPOINTS", config.CHECKPOINTS_ROOT)
    return [{"ref": f"server://{name}", "label": name, "size": _size_of_fixed(folder),
             "model": facts.model_facts(folder)}
            for folder in sorted(root.iterdir() if root else ()) if os.path.isfile(folder / "config.json")
            for name in [storage.in_utf8(folder.name)]]


@lru_cache(maxsize=256)
def _size_of_fixed(folder: Path) -> int:
    """The operator's models do not change while the server runs, and may sit on a slow network drive."""
    return storage.size_of(folder, links=True)


def _server_datasets() -> List[dict]:
    """CSV files the operator put under MERGESE_DATASETS."""
    root = _operators_folder("MERGESE_DATASETS", config.DATASETS_ROOT)
    files = sorted(path for path in root.rglob("*.csv") if os.path.isfile(path))[:200] if root else []
    return [{"ref": f"server-dataset://{name}", "label": name, "size": path.stat().st_size}
            for path in files for name in [storage.in_utf8(path.relative_to(root).as_posix())]]


def _hub_facts(hub_id: str) -> Optional[dict]:
    folder = hub.cached(hub_id)
    return facts.model_facts(folder) if folder else None


# ---- examples ----------------------------------------------------------------

def presets() -> List[dict]:
    """The examples in presets.json that work on this server."""
    content = storage.read_json(config.HERE / "presets.json")
    return [p for p in content["presets"] if _can_run(p["body"])] if isinstance(content, dict) else []


def _can_run(body: dict) -> bool:
    """Does everything exist that this request names?"""
    models = [*body.get("models", []), body.get("model"), body.get("base"), body.get("head_from"),
              *body.get("source_bases", [])]
    datasets = [body.get("dataset_ref"), body.get("eval_data")]
    try:
        for ref in filter(None, models):
            refs.model_source(ref, None)
        found = [refs.dataset_source(ref, None) for ref in filter(None, datasets)]
    except UserError:
        return False
    return features()["hub_datasets"] or not any(source.hub_dataset for source in found)
