"""References: how the outside world names models and datasets, and what they stand for here.

    microsoft/codebert-base        a model on the Hugging Face Hub (also hf://microsoft/codebert-base)
    upload://<token>               a model somebody uploaded
    server://<name>                a model the operator put under MERGESE_CHECKPOINTS
    job://<id>/merged|exported     what a finished job produced
    bundled://<name>               a sample dataset that comes with MergeSE, or one that the operator chose instead
    dataset://<token>              an uploaded dataset
    server-dataset://<name>        a CSV the operator put under MERGESE_DATASETS
    hf-dataset://<id>[#split=test][#columns=code1,code2,label][#config=name]
    /absolute/path                 only with MERGESE_ALLOW_LOCAL_PATHS=1

A reference to something that belongs to another visitor gets the same answer as a reference to
nothing, so nobody can find out what others have.
"""
from __future__ import annotations

import json
import logging
import os
import re
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from mergese_data import HubDataset, Reader, is_hub_id
from mergese_tasks import UserError
from server import config, facts, hub, jobs, storage
from server.storage import _owns
from server.uploads import FACTS

log = logging.getLogger("mergese")

# Uploads. Folders of the server itself lie next to them; their names start with "_".
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{5,63}")


@dataclass(frozen=True)
class Source:
    """A model or dataset that a job reads."""
    ref: str                                # how requests and results name it
    label: str                              # how people know it
    name: str                               # a short file name, for the link in the job's folder
    path: Optional[Path] = None             # None if it is on the Hub: jobs.Job.places says where a job found it
    folder: Optional[Path] = None           # what must not be deleted while a job needs it
    hub_model: Optional[str] = None
    hub_dataset: Optional[HubDataset] = None
    rows: Optional[int] = None              # of a dataset, where that is known

    @property
    def everywhere(self) -> bool:
        """Does the command line tool find the same under this address on any computer? An operator may give a sample of
        their own the name of one of ours."""
        return self.hub_model is not None or self.ref.startswith("hf-dataset://") or (
            self.ref.startswith("bundled://") and not config.OWN_SAMPLES)


def file_names(sources: Iterable[Source]) -> Dict[Source, str]:
    """A name for the file or folder of each source, all different: model, model-2, test.csv, test-2.csv."""
    names: Dict[Source, str] = {}
    for source in dict.fromkeys(sources):
        stem, ending = (source.name[:-4], ".csv") if source.name.endswith(".csv") else (source.name, "")
        name, number = source.name, 1
        while name in names.values():
            number += 1
            name = f"{stem}-{number}{ending}"
        names[source] = name
    return names


def _contained_in(path: Path, root: Path) -> bool:
    """True iff `path` is `root` or below it, compared part by part: /data/ckpt_private is not in /data/ckpt."""
    return path.is_relative_to(root)


def _named(root: Path, name: str) -> Path:
    """What `name` stands for in a folder of the operator. Any ".." is worked out here, so that the caller can see
    whether it leads out of the folder. Links may do that: only the operator can put some there."""
    with suppress(UnicodeEncodeError):          # it may hold half a character, and then there is no such file
        name = storage.from_utf8(name)
    return Path(os.path.normpath(root / name))


def _kept_for(hours: float) -> Optional[str]:
    if not config.JANITOR_ENABLED:
        return None
    return f"Files are deleted {hours:g} hour{'s' * (hours != 1)} after they were last used, so it may have expired."


def _token(text: str, what: str) -> str:
    if not TOKEN.fullmatch(text):
        raise UserError(f"{text[:80]!r} is not a valid {what}.")
    return text


# ---- models ------------------------------------------------------------------

def model_source(ref: str, owner: Optional[str]) -> Source:
    """The model behind a reference, or a UserError that says why it cannot be used.

    `owner` is the id of the caller, None when sign-in is off.
    """
    ref = ref.strip()
    if not ref:
        raise UserError("A model reference is empty.", "Pick a model, or write a name such as microsoft/codebert-base.")

    if ref.startswith("upload://"):
        token = _token(ref[len("upload://"):], "upload")
        folder = config.UPLOADS_ROOT.resolve() / token
        if not folder.is_dir() or not _owns(folder, owner):
            raise UserError(f"Uploaded model not found: {token}.", _kept_for(config.UPLOAD_TTL_HOURS))
        label = storage.read_label(folder)
        return Source(ref, label, storage.slug(label, "model"), folder, folder)

    if ref.startswith("server://"):
        name = ref[len("server://"):].strip()
        if not config.CHECKPOINTS_ROOT:
            raise UserError("This server offers no models of its own.",
                            "Upload the model or use its Hugging Face name.")
        root = Path(config.CHECKPOINTS_ROOT).resolve()
        folder = _named(root, name)
        if not _contained_in(folder, root):
            raise UserError("This server:// name escapes checkpoints root.", "Use a name from the library.")
        if folder == root or not os.path.isfile(folder / "config.json"):
            raise UserError(f"There is no model called {name[:80]!r} on this server.", "Use a name from the library.")
        return Source(ref, name, storage.slug(Path(name).name, "model"), folder)

    if ref.startswith("job://"):
        jid, _, part = ref[len("job://"):].strip("/").partition("/")
        if not re.fullmatch(r"[A-Za-z0-9]{6,32}", jid) or part not in ("", "merged", "exported"):
            raise UserError(f"{ref[:80]!r} is not a valid job result.",
                            "Write job://<id>/merged or job://<id>/exported.")
        root = config.ARTIFACTS_ROOT.resolve() / jid
        if not root.is_dir() or not _owns(root, owner):
            raise UserError(f"Job result not found: {jid}.", _kept_for(config.ARTIFACT_TTL_HOURS))
        job = jobs.JOBS.get(jid)
        if job is not None and job.status != "done":
            raise UserError(f"Job {jid} has not produced a model.", "Use a job that has finished without an error.")
        part = part or ("merged" if (root / "merged").is_dir() else "exported")
        if not facts.is_model(root / part):
            raise UserError(f"Job {jid} did not produce a model that can be used here.",
                            "Use a merge, or an export in the Hugging Face format.")
        title = job.title if job else f"Job {jid}"
        return Source(f"job://{jid}/{part}", title, storage.slug(title, f"job-{jid}"), root / part, root)

    if ref.startswith("hf://"):
        hub_id = ref[len("hf://"):]
        if not is_hub_id(hub_id) or "/" not in hub_id:
            raise UserError(f"{hub_id[:120]!r} is not a HuggingFace Hub id.", "Write it as owner/name.")
        return _hub_model(hub_id)

    if ref.startswith(("/", "\\")) or ":" in ref[:3]:
        if not config.ALLOW_LOCAL_PATHS:
            raise UserError("This server does not open paths on its own disk.",
                            "Upload the model, or use its Hugging Face name.")
        path = Path(ref)
        if not os.path.isfile(path / "config.json"):
            raise UserError(f"There is no model folder at {ref}.", "The folder must hold a config.json.")
        return Source(ref, path.name, storage.slug(path.name, "model"), path.resolve())

    if not is_hub_id(ref):
        raise UserError(f"{ref[:120]!r} is not a model name.",
                        "Use a Hugging Face name such as microsoft/codebert-base, or pick a model from the library.")
    return _hub_model(ref)


def _hub_model(hub_id: str) -> Source:
    if not config.HUB_DOWNLOADS and hub.cached(hub_id) is None:
        raise UserError(f"{hub_id} is not stored on this server, and downloads from Hugging Face are switched off.",
                        "Upload the model instead, or ask the operator to add it.")
    return Source(hub_id, hub_id, storage.slug(hub_id.split("/")[-1], "model"), hub_model=hub_id)


# ---- datasets ----------------------------------------------------------------

@lru_cache(maxsize=1)
def bundled_datasets() -> List[dict]:
    """The sample datasets, with what the page wants to know about each. They never change."""
    found: List[dict] = []
    for entry in config.samples():
        try:
            sample = _sample(entry)
            if sample["name"] in [other["name"] for other in found]:
                raise ValueError("Another entry has this name.")
            found.append(sample)
        except Exception as e:      # an operator may have written this entry by hand, and the others are still good
            log.warning("Visitors do not see this entry of %s: %s. The reason: %s",
                        config.BENCHMARKS_ROOT / "index.json", json.dumps(entry)[:200], e)
    return found


def _sample(entry: dict) -> dict:
    if not entry.get("name") or not entry.get("file"):
        raise ValueError("It needs a name and a file.")
    name, path = str(entry["name"]), config.BENCHMARKS_ROOT / entry["file"]
    with path.open("rb") as f:
        kind, _ = Reader(f).columns()
    title, _, about = (entry.get("description") or "").partition(" - ")
    return {
        "ref": f"bundled://{name}", "name": name,
        "label": f"{title} (sample)" if about else name,
        "size": path.stat().st_size, "rows": entry.get("rows") and int(entry["rows"]),
        "kind": kind, "task": entry.get("task"),
        "language": " and ".join(part.capitalize() for part in (entry.get("language") or "").split("<->")),
        "description": (about or title)[:1].upper() + (about or title)[1:],
        "only_here": config.OWN_SAMPLES, "path": path,
    }


def _file_name(label: str) -> str:
    """The name of the file with this data in a job and in a command. The label may be the name of a file itself."""
    return f"{storage.slug(re.sub(r'[.]csv$', '', label, flags=re.I), 'dataset')}.csv"


def dataset_source(ref: str, owner: Optional[str]) -> Source:
    """The same for a dataset."""
    ref = ref.strip()
    if not ref:
        raise UserError("The dataset reference is empty.", "Pick a dataset from the library, or upload a CSV file.")

    if ref.startswith("bundled://"):
        name = ref[len("bundled://"):]
        entry = next((d for d in bundled_datasets() if d["name"] == name), None)
        if entry is None:
            raise UserError(f"Sample dataset not found: {name[:80]!r}.",
                            f"Available: {', '.join(d['name'] for d in bundled_datasets()) or 'none'}.")
        return Source(ref, entry["label"], _file_name(name), entry["path"].resolve(), rows=entry["rows"])

    if ref.startswith("dataset://"):
        token = _token(ref[len("dataset://"):], "dataset")
        folder = config.DATASET_UPLOADS_ROOT.resolve() / token
        if not (folder / "data.csv").is_file() or not _owns(folder, owner):
            raise UserError(f"Uploaded dataset not found: {token}.", _kept_for(config.UPLOAD_TTL_HOURS))
        label = storage.read_label(folder)
        about = storage.read_json(folder / FACTS)
        return Source(ref, label, _file_name(label), folder / "data.csv", folder,
                      rows=about.get("rows") if isinstance(about, dict) else None)

    if ref.startswith("server-dataset://"):
        name = ref[len("server-dataset://"):].strip()
        if not config.DATASETS_ROOT:
            raise UserError("This server offers no datasets of its own.", "Upload a CSV file instead.")
        root = Path(config.DATASETS_ROOT).resolve()
        path = _named(root, name)
        if not os.path.isfile(path) and not Path(name).suffix:
            path = _named(root, f"{name}.csv")
        if not _contained_in(path, root):
            raise UserError("This server-dataset:// name escapes datasets root.", "Use a name from the library.")
        if not os.path.isfile(path) or path.suffix.lower() != ".csv":
            raise UserError(f"There is no dataset called {name[:80]!r} on this server.", "Use a name from the library.")
        return Source(ref, name, f"{storage.slug(Path(name).stem, 'dataset')}.csv", path)

    if ref.startswith("hf-dataset://"):
        wanted = replace(HubDataset.parse(ref), rows=config.HUB_DATASET_MAX_ROWS)
        if not config.HUB_DOWNLOADS:
            raise UserError("Downloads from Hugging Face are switched off on this server.",
                            "Upload a CSV file instead.")
        part = f"{wanted.subset}, {wanted.split}" if wanted.subset else wanted.split
        return Source(ref, f"{wanted.id} ({part})", f"{storage.slug(wanted.id.split('/')[-1], 'dataset')}.csv",
                      hub_dataset=wanted, rows=wanted.rows)

    if ref.startswith(("/", "\\")):
        if not config.ALLOW_LOCAL_PATHS:
            raise UserError("This server does not open paths on its own disk.", "Upload the CSV file instead.")
        if not os.path.isfile(ref):
            raise UserError(f"There is no file at {ref}.")
        return Source(ref, Path(ref).name, f"{storage.slug(Path(ref).stem, 'dataset')}.csv", Path(ref).resolve())

    raise UserError(f"{ref[:120]!r} is not a dataset this server knows.",
                    "Pick a dataset from the library, upload a CSV file, or write hf-dataset://owner/name#split=test.")
