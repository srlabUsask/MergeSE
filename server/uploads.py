"""Receiving models and test data: what is kept of an upload, what is refused, and why.

Everything is received and checked in a folder under _incoming. Only when all is well does that folder
move to its place, so nobody ever sees half an upload, and one that fails leaves nothing behind.
"""
from __future__ import annotations

import os
import re
import stat
import threading
import uuid
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import IO, Callable, Dict, Iterable, Iterator, List, Optional, Tuple
from urllib.parse import unquote

from werkzeug.datastructures import FileStorage
from werkzeug.http import parse_options_header

from mergese_data import refuse_office_file
from mergese_tasks import UserError
from server import config, csvdata, facts, hub, storage
from server.quota import Upload

# Extensions that carry pickles or code. Neither ever gets into an upload, unless the operator allows pickles.
_PICKLE_EXTS = {".bin", ".pkl", ".pickle", ".pt", ".pth", ".ckpt", ".npy", ".npz",
                ".joblib", ".dill", ".model", ".h5", ".msgpack"}
_CODE_EXTS = {".py", ".pyc", ".pyo", ".so", ".sh", ".pyd", ".dll", ".dylib"}

FACTS = ".facts.json"       # in the folder of a dataset: rows, kind and labels, counted at the upload

_SAVE = ("Upload the folder that model.save_pretrained(...) writes: config.json, model.safetensors "
         "and the tokenizer files.")
_CONVERT = """Convert it once on your own computer, with MergeSE (mergese export <folder> --output <new folder>) or, \
if the file holds nothing but the weights, with these lines in the folder of the model:
import glob, torch; from safetensors.torch import save_file
save_file({k: v.contiguous().clone() for f in glob.glob("pytorch_model*.bin") for k, v in \
torch.load(f, map_location="cpu", weights_only=True).items()}, "model.safetensors", {"format": "pt"})"""


_naming = threading.Lock()


@contextmanager
def _incoming(root: Path, upload: Upload, label: str) -> Iterator[Path]:
    """A folder to receive files in. Moves to `root` when all went well, and vanishes otherwise.

    Training runs often write to folders of the same name, so a name that the visitor has already is numbered."""
    folder = config.INCOMING_ROOT / uuid.uuid4().hex[:16]
    folder.mkdir()
    try:
        yield folder
        storage._write_owner(folder, upload.owner)
        with _naming:
            theirs = {storage.read_label(f) for f in storage._safe_iterdir(root)
                      if os.path.exists(f / ".label") and storage._owns(f, upload.owner)}
            (folder / ".label").write_text(storage.numbered(label, theirs, storage.MAX_LABEL), encoding="utf-8")
            upload.arrive(folder, root / folder.name)
    except BaseException:
        storage.purge(folder)
        raise


# ---- zip files ---------------------------------------------------------------

def _safe_zip_extract(zf: zipfile.ZipFile, dest: Path,
                      choose: Optional[Callable[[List[str]], Dict[str, str]]] = None,
                      upload: Optional[Upload] = None) -> Tuple[Optional[str], List[str]]:
    """Extract a zip to `dest`, refusing entries that lie about their size or try to get out of it.

    `choose` gets the names of all files and returns {name: new name} for those to keep; without it,
    everything is extracted. Returns (error or None, names of the extracted files).
    """
    dest = dest.resolve()
    extracted: List[str] = []
    entries = [(m.filename.replace("\\", "/"), m) for m in zf.infolist()]
    entries = [(name, m) for name, m in entries if name and not name.endswith("/")]
    members = dict(entries)
    if len(entries) > config.MAX_ARCHIVE_ENTRIES:
        return (f"The zip file has too many entries ({len(entries):,}; the limit is "
                f"{config.MAX_ARCHIVE_ENTRIES:,})."), extracted
    for name in members:
        if ".." in name.split("/"):
            return f"The zip file has an entry that tries to escape its folder: {storage.clean_label(name)}", extracted
    keep = choose([name for name, _ in entries]) if choose else {name: name.lstrip("/") for name in members}
    # From the table of contents only, so a zip bomb is refused before a single byte is written.
    limit = f"{config.MAX_UNCOMPRESSED_BYTES / storage.GB:.2g} GB"
    if sum(members[name].file_size for name in keep) > config.MAX_UNCOMPRESSED_BYTES:
        return f"The contents of the zip file are too large. The limit is {limit} once unpacked.", extracted
    for name in keep:
        size, packed = members[name].file_size, members[name].compress_size
        if packed > 0 and size / packed > config.MAX_COMPRESSION_RATIO:
            return (f"{storage.clean_label(name)} in the zip file has a suspicious compression ratio "
                    f"({size // packed:,}:1), like a zip bomb."), extracted
    size = sum(members[name].file_size for name in keep)
    upload.needs(size) if upload else hub.require_space(dest, size)
    written = 0
    for name, new_name in keep.items():
        shown, target = storage.clean_label(name), (dest / new_name).resolve()
        if not target.is_relative_to(dest):
            return f"The zip file has an entry that tries to escape its folder: {shown}", extracted
        if stat.S_ISLNK(members[name].external_attr >> 16):
            return (f"{shown} in the zip file is a link, not the file itself. Zip the folder again so that "
                    "links are followed (on Linux and Mac: zip -r model.zip folder, without -y)."), extracted
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as out:
            for chunk in _contents(zf, members[name], shown):
                written += len(chunk)       # counted again here, because the table of contents can lie
                if written > config.MAX_UNCOMPRESSED_BYTES:
                    return f"The contents of the zip file exceed the limit of {limit}.", extracted
                out.write(chunk)
        extracted.append(new_name)
    return None, extracted


class _Careful:
    """The file that zipfile reads from. zipfile takes in the whole table of contents at once, and then needs several
    times its size in memory. So a table that is much too long has to be refused before."""

    def __init__(self, file: IO[bytes]):
        self._file = file
        self.seek, self.tell, self.seekable = file.seek, file.tell, file.seekable

    def read(self, size: int = -1) -> bytes:
        limit = max(4 * 1024 ** 2, 400 * config.MAX_ARCHIVE_ENTRIES)       # everything else is read in smaller pieces
        data = self._file.read(size if 0 <= size <= limit else limit + 1)
        if len(data) > limit:
            raise UserError(f"The zip file has too many entries. The limit is {config.MAX_ARCHIVE_ENTRIES:,}.",
                            "Put only the files into it that are needed here.")
        return data


def _contents(zf: zipfile.ZipFile, member: zipfile.ZipInfo, shown: str) -> Iterator[bytes]:
    """One file of a zip file, in pieces."""
    try:
        with zf.open(member) as src:
            while chunk := src.read(1024 * 1024):
                yield chunk
    except NotImplementedError:
        raise UserError(f"{shown} is compressed in a way that this server cannot read.",
                        "Create the zip file with the normal compression (Deflate).") from None
    except RuntimeError:        # how zipfile says "encrypted"
        raise UserError("The zip file is protected with a password.", "Create one without a password.") from None
    except Exception:           # each way to be damaged has an exception of its own, and more come with every Python
        raise UserError(f"This is a malformed zip file: {shown} is damaged.",
                        "Zip the folder and upload it again.") from None


def _unzip(file: FileStorage, dest: Path, choose: Callable[[List[str]], Dict[str, str]], upload: Upload) -> None:
    try:
        zf = zipfile.ZipFile(_Careful(file.stream))
    except UserError:
        raise
    except Exception:           # as in `_contents`
        raise UserError("This is a malformed zip file: it is damaged, or was not copied completely.",
                        "Zip the folder again and upload the new file.") from None
    with zf:
        problem, _ = _safe_zip_extract(zf, dest, choose, upload)
    if problem:
        raise UserError(problem)


# ---- models ------------------------------------------------------------------

def _scan_unsafe_files(p: Path) -> Optional[str]:
    """Say no to files that can run code when they are loaded. Returns the reason, or None if all is well.

    The files were chosen by name before, so nothing should be found here. It is the last line of
    defence in front of a loader that would open a pickle.
    """
    if config.ALLOW_PICKLE_UPLOADS:
        return None
    for f in p.rglob("*"):
        if f.is_file() and f.suffix.lower() in _PICKLE_EXTS and not facts.SENTENCEPIECE.fullmatch(f.name):
            return f"This server does not accept {f.name}: a pickle file can run code when it is opened."
        if f.is_file() and f.suffix.lower() in _CODE_EXTS:
            return f"This server does not accept {f.name}: a model must not contain program code."
    return None


def _validate_hf_dir(p: Path) -> Optional[str]:
    """What keeps the model in this folder from being used, or None."""
    if not (p / "config.json").is_file():
        return "config.json is missing."
    if not isinstance(storage.read_json(p / "config.json"), dict):
        return "config.json is damaged: it does not hold a JSON object."
    unsafe = _scan_unsafe_files(p)
    if unsafe:
        return unsafe
    weights, _ = facts.model_files([f.name for f in p.iterdir()], pickles=config.ALLOW_PICKLE_UPLOADS)
    if not weights:
        return "The weights are missing: there is no model.safetensors."
    try:
        for name in (n for n in weights if n.endswith(".index.json")):
            missing = facts.missing_shards(p, name)
            if missing:
                names = ", ".join(map(storage.clean_label, missing[:5]))
                return f"The weights are incomplete: {name} also names {names}."
        tensors = 0
        for f in p.glob("*.safetensors"):
            tensors += len(facts.read_safetensors_header(f))
            if tensors > facts.MAX_TENSORS:
                return (f"The weights consist of more than {facts.MAX_TENSORS:,} tensors. No model that can be used "
                        "here has so many.")
    except facts.BadFile as e:
        return str(e)
    return None


def _choose_model_files(names: List[str]) -> Dict[str, str]:
    """Which files of an upload make up the model: {name in the upload: name to store}.

    The model may sit several folders deep, next to checkpoints and other leftovers of its training.
    """
    paths = {PurePosixPath(n): n for n in names}        # a path has forgotten a "./" at the start of a name
    found = {p.name for p in paths}
    folders = sorted({p.parent for p in paths if p.name == "config.json"}, key=lambda f: (len(f.parts), f))
    folders = [f for f in folders if len(f.parts) == len(folders[0].parts)]
    if not found:
        raise UserError("This upload is empty: it holds no files.", _SAVE)
    if not folders:
        if "adapter_config.json" in found:
            raise _adapter()
        inner = next((n for n in sorted(found) if n.lower().endswith(".zip")), None)
        if inner:
            raise UserError("There is no config.json in this upload, only another zip file "
                            f"({storage.clean_label(inner)}).", "Unpack it and upload the inner zip file.")
        raise UserError("There is no config.json in this upload.", _SAVE)
    if len(folders) > 1:
        raise UserError(f"This upload holds {len(folders)} models (config.json is in "
                        f"{', '.join(storage.clean_label(str(f)) for f in folders[:5])}).",
                        "Upload one model at a time.")
    here = {p.name: name for p, name in paths.items() if p.parent == folders[0]}
    weights, others = facts.model_files(here, pickles=config.ALLOW_PICKLE_UPLOADS)
    if not weights:
        raise _no_weights(here)
    if "classifier_head.bin" in here and not any(h in others for h in facts.HEADS):
        raise UserError("This server does not accept classifier_head.bin: a pickle file can run code when it is "
                        "opened.",
                        "Convert it once on your own computer, then upload the new folder:\n"
                        "mergese export <folder> --format huggingface --output <new folder>")
    chosen = {here[name]: name for name in weights + others}
    times = Counter(map(PurePosixPath, names))
    double = next((path for path in map(PurePosixPath, chosen) if times[path] > 1), None)
    if double:
        raise UserError(f"This upload holds {storage.clean_label(str(double))} twice, so it is not clear which one "
                        "counts.",
                        "Upload a zip file of the folder. A program that sends the files one by one can also give each "
                        "its path as its name, such as my_model/checkpoint-500/config.json.")
    return chosen


def _adapter() -> UserError:
    return UserError("This is a LoRA adapter, not a complete model.",
                     "Put it into its base model first: model.merge_and_unload().save_pretrained(\"folder\"). "
                     "Then upload that folder.")


def _no_weights(names: Iterable[str]) -> UserError:
    names = set(names)
    if "adapter_config.json" in names:
        return _adapter()
    if any(n.startswith("pytorch_model") and n.endswith(".bin") for n in names):
        return UserError("This server does not accept pytorch_model.bin: a pickle file can run code when it is "
                         "opened. It takes weights as safetensors.", _CONVERT)
    if any(n.startswith("model-") and n.endswith(".safetensors") for n in names):
        return UserError("The weights are split into several files, but model.safetensors.index.json, which lists "
                         "them, is missing.", _SAVE)
    if any(n.endswith((".h5", ".msgpack")) for n in names):
        return UserError("The weights are only here in TensorFlow or Flax format. This server needs "
                         "model.safetensors.", _SAVE)
    return UserError("The weights are missing: there is no model.safetensors next to config.json.", _SAVE)


def _length(file: FileStorage) -> int:
    end = file.stream.seek(0, 2)
    file.stream.seek(0)
    return end


def _path(file: FileStorage) -> str:
    """The path that was sent as the name of a file, with `/` between the folders. Programs on Windows often send one
    backslash where the rules want two. werkzeug would leave it out, so such a backslash is doubled first. aiohttp
    writes every sign but letters and digits as %XX, also the slash."""
    header = re.sub(r'(\\[\\"])|\\', lambda sign: sign[1] or r"\\", file.headers.get("Content-Disposition", ""))
    name = parse_options_header(header)[1].get("filename", file.filename or "")
    if re.fullmatch(r"([\w.~-]|%[0-9A-Fa-f]{2})*", name, re.ASCII):
        name = unquote(name)
    return name.replace("\\", "/")


def add_model(files: List[FileStorage], label: str, upload: Upload) -> dict:
    """Store an uploaded model: one zip file, or the files of one folder."""
    names = [_path(f) for f in files]
    zipped = len(files) == 1 and names[0].lower().endswith(".zip")
    if not zipped and len(files) == 1:
        raise UserError("One file alone is not a model. Upload a zip file of the folder, or all of its files.", _SAVE,
                        field="file")
    folder = next((n.split("/")[-2] for n in names if n.count("/")), "")
    label = storage.clean_label(label) or storage.clean_label(PurePosixPath(names[0]).stem if zipped else folder) \
        or "Uploaded model"
    kept: Dict[str, str] = {}
    everything: List[str] = []

    def choose(available: List[str]) -> Dict[str, str]:
        everything.extend(available)
        kept.update(_choose_model_files(available))
        return kept

    with _incoming(config.UPLOADS_ROOT, upload, label) as place:
        if zipped:
            _unzip(files[0], place, choose, upload)
        else:
            by_name = dict(zip(names, files))
            chosen = {by_name[name]: new_name for name, new_name in choose(names).items()}
            upload.needs(sum(map(_length, chosen)))
            for file, new_name in chosen.items():
                file.save(place / new_name)
        problem = _validate_hf_dir(place)
        if problem:
            raise UserError(problem, _SAVE)
        if not isinstance(storage.read_json(place / "config.json").get("model_type"), str):
            raise UserError("config.json does not say what kind of model this is: model_type is missing.",
                            'Add it, for example "model_type": "roberta", and upload the model again.')
    stored = config.UPLOADS_ROOT / place.name
    return {"token": stored.name, "ref": f"upload://{stored.name}", "label": storage.read_label(stored),
            "size": storage.size_of(stored),
            "files": sorted(kept.values()), "ignored": sorted(set(everything) - set(kept)),
            "model": facts.model_facts(stored)}


# ---- test data ---------------------------------------------------------------

def _choose_csv(names: List[str]) -> Dict[str, str]:
    refuse_office_file("This", names)
    tables = [n for n in names if n.lower().endswith(".csv") and not PurePosixPath(n).name.startswith(".")
              and "__MACOSX" not in n]
    if len(tables) != 1:
        listed = ", ".join(storage.clean_label(n) for n in sorted(tables)[:5])
        raise UserError(f"The zip file holds {len(tables)} CSV files: {listed}." if tables else
                        "There is no CSV file in this zip file.", "Upload the one CSV file you want to use.")
    return {tables[0]: "upload.csv"}


def add_dataset(file: FileStorage, label: str, upload: Upload) -> dict:
    """Store an uploaded CSV file, alone or in a zip file, after checking every row."""
    stem = PurePosixPath(_path(file)).stem
    label = storage.clean_label(label) or storage.clean_label(stem) or "Uploaded test data"
    with _incoming(config.DATASET_UPLOADS_ROOT, upload, label) as place:
        start = file.stream.read(4)
        file.stream.seek(0)
        if start == b"PK\x03\x04":
            _unzip(file, place, _choose_csv, upload)
            hub.require_space(place, (place / "upload.csv").stat().st_size)         # for the clean copy
            with open(place / "upload.csv", "rb") as raw:
                about, preview = csvdata.clean_copy(raw, place / "data.csv")
            (place / "upload.csv").unlink()
        else:
            upload.needs(_length(file))
            about, preview = csvdata.clean_copy(file.stream, place / "data.csv")
        storage.write_json(place / FACTS, {k: v for k, v in about.items() if k != "ignored_columns"})
    stored = config.DATASET_UPLOADS_ROOT / place.name
    return {"token": stored.name, "ref": f"dataset://{stored.name}", "label": storage.read_label(stored),
            "size": (stored / "data.csv").stat().st_size, **about, "rows_preview": preview}
