"""What is inside a model folder, learned from small files and headers. Never loads weights."""
from __future__ import annotations

import io
import json
import os
import pickletools
import re
import struct
import zipfile
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Any, Collection, Dict, Iterator, List, Optional, Tuple

from mergese_data import real_names
from mergese_models import may_be_classifier, names_of_classes, pretrained_id, recorded_base
from server import storage

# Names under which Transformers stores a classifier. Its last layer has one row per class.
_HEAD = re.compile(r"(?:^|\.)(?:classifier|classification_head|score|logits_proj|sequence_summary|qa_outputs)\.")
_LAST_LAYER = re.compile(r"(?:^|\.)(?:(?:classifier|classification_head|score)(?:\.out_proj)?|logits_proj|"
                         r"sequence_summary\.summary)\.weight$")
# The format allows more, but a model has a few hundred tensors, and each takes some 100 bytes to describe.
_MAX_HEADER = 4 * 1024 ** 2
MAX_TENSORS = 50_000
# The same for .bin files. One of a thousand tensors takes 200 KB.
_MAX_PICKLE = 1024 ** 2
# How much the library says about the names of classes. Somebody else may have chosen them.
MOST_NAMES, LONGEST_NAME = 100, 80


class BadFile(ValueError):
    """The file is damaged. The text says how, for the person who uploaded it."""


def read_safetensors_header(path: Path) -> Dict[str, Any]:
    """Names, types and shapes of the tensors in a file, after checking that all their data is there."""
    size = path.stat().st_size
    with path.open("rb") as f:
        start = f.read(8)
        if start == b"version ":
            raise BadFile(f"{path.name} is only a Git LFS pointer, not the real file. "
                          "Run `git lfs pull` in the model's folder first.")
        length = struct.unpack("<Q", start)[0] if len(start) == 8 else 0
        if not 2 <= length <= size - 8:
            raise BadFile(f"{path.name} is not a complete safetensors file.")
        if length > _MAX_HEADER:
            raise BadFile(f"{path.name} lists far more tensors than any model that can be used here.")
        try:
            header = json.loads(f.read(length))
            tensors = {k: v for k, v in header.items() if k != "__metadata__"}
            for v in tensors.values():
                begin, stop = v["data_offsets"]
                if not (all(type(n) is int and n >= 0 for n in (begin, stop, *v["shape"])) and begin <= stop
                        and isinstance(v["dtype"], str)):
                    raise ValueError
            end = max((v["data_offsets"][1] for v in tensors.values()), default=0)
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            raise BadFile(f"{path.name} is damaged: its table of contents cannot be read.") from None
    if not tensors:
        raise BadFile(f"{path.name} holds no weights.")
    needed = 8 + length + end
    if size < needed:
        raise BadFile(f"{path.name} is incomplete: {size:,} bytes, but its contents need {needed:,}. "
                      "The copy was probably cut off.")
    if size > needed:
        raise BadFile(f"{path.name} is damaged: {size:,} bytes, but its contents need only {needed:,}.")
    return header


def missing_shards(folder: Path, index_name: str) -> List[str]:
    """Files that an index of split weights names but that are not in the folder."""
    index = storage.read_json(folder / index_name)
    parts = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(parts, dict) or not parts:
        raise BadFile(f"{index_name} is damaged.")
    names = {str(name) for name in parts.values()}
    return sorted(n for n in names if "/" in n or "\\" in n or not os.path.isfile(folder / n))


def has_complete_weights(folder: Path) -> bool:
    """All files of one weights format, in the order the command line tool looks for them."""
    for single in WEIGHTS:
        if os.path.isfile(folder / single):
            return True
        try:
            if os.path.isfile(folder / f"{single}.index.json") and not missing_shards(folder, f"{single}.index.json"):
                return True
        except BadFile:
            pass
    return False


def is_model(folder: Path) -> bool:
    """Can the command line tool open what is in this folder? An export to ONNX has no weights that it can read."""
    return os.path.isfile(folder / "config.json") and has_complete_weights(folder)


# ---- which files make up a model ---------------------------------------------

_SMALL_FILES = re.compile(r"config\.json|tokenizer[^/]*\.json|vocab\.(json|txt)|merges\.txt|special_tokens_map\.json|"
                          r"added_tokens\.json|chat_template\.(json|jinja)|\w+_config\.json|best_metrics\.json|"
                          r"merge_report\.json|bpe\.codes")
# Vocabularies of SentencePiece. They end like the pickle files of other programs, but hold plain data.
SENTENCEPIECE = re.compile(r"(sentencepiece\.bpe|spiece|spm|tokenizer)\.model")
WEIGHTS = ("model.safetensors", "pytorch_model.bin")
HEADS = ("classifier_head.safetensors", "classifier_head.bin")
# No part of a model has a name with other characters, and no disk takes a longer one.
_FILE_NAME = re.compile(r"[\w.-]+")
_LONGEST_NAME = 255


def model_files(names: Collection[str], pickles: bool) -> Tuple[List[str], List[str]]:
    """What a job needs of the files in one folder: (weights, everything else).

    One format of weights, safetensors first: training runs and the Hub often hold the same weights
    three times. Pickle files run code when they are opened, so the caller says whether they may be used.
    """
    names = {n for n in names if _FILE_NAME.fullmatch(n) and len(n.encode()) <= _LONGEST_NAME}
    allowed = 2 if pickles else 1
    weights: List[str] = []
    for single in WEIGHTS[:allowed]:
        stem, ending = single.rsplit(".", 1)
        if single in names:
            weights = [single]
        elif f"{single}.index.json" in names:
            weights = [f"{single}.index.json",
                       *sorted(n for n in names if n.startswith(f"{stem}-") and n.endswith(f".{ending}"))]
        if weights:
            break
    head = next(([h] for h in HEADS[:allowed] if h in names), [])
    return weights, head + sorted(n for n in names if _SMALL_FILES.fullmatch(n) or SENTENCEPIECE.fullmatch(n))


def size_of_model(folder: Path) -> int:
    """Bytes of the files that make up the model in this folder, which may hold others as well."""
    try:
        with os.scandir(folder) as files:
            sizes = {f.name: f.stat().st_size for f in files if f.is_file()}
    except OSError:         # somebody deletes it just now
        return 0
    weights, others = model_files(sizes, pickles=True)
    return sum(sizes[name] for name in weights + others)


# ---- facts for the library ---------------------------------------------------

def model_facts(folder: Path) -> Optional[dict]:
    """The `model` object of the API, or None when the folder is not a readable model."""
    try:
        with os.scandir(folder) as files:
            stats = {f.name: f.stat(follow_symlinks=False) for f in files}
    except OSError:
        return None
    # Looked up again when a file is new, changed or gone. Its time is not enough: the clock for that moves in steps.
    return _model_facts(folder, frozenset((name, about.st_mtime_ns, about.st_size) for name, about in stats.items()))


@lru_cache(maxsize=512)
def _model_facts(folder: Path, stamp: frozenset) -> Optional[dict]:
    cfg = storage.read_json(folder / "config.json")
    if not isinstance(cfg, dict):
        return None

    def number(*names: str) -> Optional[int]:
        return next((cfg[n] for n in names if type(cfg.get(n)) is int and 0 < cfg[n] < 10 ** 9), None)

    head_kind, num_labels = _head(folder)
    return {
        "model_type": cfg.get("model_type") if isinstance(cfg.get("model_type"), str) else None,
        "hidden_size": number("hidden_size", "d_model", "n_embd", "dim"),
        "num_hidden_layers": number("num_hidden_layers", "num_layers", "n_layer", "n_layers"),
        "vocab_size": number("vocab_size"),
        "num_labels": num_labels,
        "label_names": _label_names(cfg, num_labels),
        "has_head": head_kind and head_kind != "none",
        "head_kind": None if head_kind == "none" else head_kind,
        "recorded_base": pretrained_id(recorded_base(folder)),       # only if it is on the Hub
    }


def _label_names(cfg: dict, num_labels: Optional[int]) -> Optional[Dict[str, str]]:
    """What config.json calls the classes, if that says more than their numbers."""
    try:
        names = real_names(names_of_classes(cfg, num_labels or 0))
    except ValueError:      # not the number of a class
        return None
    return {str(i): name[:LONGEST_NAME] for i, name in [*names.items()][:MOST_NAMES]} or None


def _head(folder: Path) -> Tuple[Optional[str], Optional[int]]:
    """(where the classifier is: "inside" the model, in a "separate" file, or "none", number of classes). None where
    the files do not tell."""
    try:
        if (folder / HEADS[0]).is_file():
            return "separate", read_safetensors_header(folder / HEADS[0])["weight"]["shape"][0]
        if (folder / HEADS[1]).is_file():
            return "separate", _classes_in_pickle(folder / HEADS[1])
        shapes = _shapes(folder)
    except Exception:       # a best-effort look at somebody else's files: any surprise means "unknown"
        return None, None
    if not shapes:
        return None, None
    names = [name for name in shapes if may_be_classifier(name)]
    if not names:
        return "none", None
    # Under another name, only the command line tool can tell whether it is one that it can use.
    kind = "inside" if any(map(_HEAD.search, names)) else None
    # XLNet has a layer in front of its last one that could be the last one of XLM. It is far wider.
    return kind, min((shapes[n][0] for n in names if _LAST_LAYER.search(n) and len(shapes[n]) == 2), default=None)


def _shapes(folder: Path) -> Dict[str, List[int]]:
    """The names and shapes of the model's tensors, read from the format of weights that is used."""
    found: Dict[str, List[int]] = {}
    for part in folder.glob("model*.safetensors"):
        found.update({k: v["shape"] for k, v in read_safetensors_header(part).items() if k != "__metadata__"})
    if not found:
        for part in folder.glob("pytorch_model*.bin"):
            found.update(_shapes_in_pickle(part))
    return found


# ---- .bin files: read, but never run ------------------------------------------

def _instructions(path: Path) -> Iterator[Tuple[str, Any]]:
    """(name, argument) of each step that opening a file of torch.save() would take. None of them is taken."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            about = next(entry for entry in z.infolist() if entry.filename.endswith("/data.pkl"))
            if about.file_size > _MAX_PICKLE:
                raise ValueError("far more tensors than any model has")
            steps = pickletools.genops(z.read(about))
    else:                   # from before PyTorch 1.6: three pickles about the file, then that of its content
        with path.open("rb") as f:
            data = io.BytesIO(f.read(_MAX_PICKLE))
        for _ in range(3):
            deque(pickletools.genops(data), maxlen=0)
        steps = pickletools.genops(data)
    return ((step.name, arg) for step, arg, _ in steps)


def _shapes_in_pickle(path: Path) -> Dict[str, List[int]]:
    """Each tensor is made by a call: its name, then a MARK and where its data is (BINPERSID), the offset there, and the
    shape. A name that the file has held before, for example in a list of names, is only pointed at."""
    shapes: Dict[str, List[int]] = {}
    name = ""
    texts = [""]                                        # so far, without those that name a function
    memo: Dict[int, Optional[str]] = {}                 # what the file can point at, None if it is no text
    text: Optional[str] = None                          # what the last step gave, if that is a text
    numbers: Optional[List[int]] = None                 # while an offset and a shape are read
    for step, arg in _instructions(path):
        if step == "MEMOIZE" or "PUT" in step:
            memo[len(memo) if step == "MEMOIZE" else arg] = text
            continue
        text = memo.get(arg) if "GET" in step else arg if "UNICODE" in step else None
        if text is not None:
            texts.append(text)
        elif step == "STACK_GLOBAL":
            del texts[-2:]
        elif step == "BINPERSID":
            numbers = []
        elif numbers is None:
            name = texts[-1] if step == "MARK" else name
        elif type(arg) is int:
            numbers.append(arg)
        elif step != "MARK":                            # which a shape of four and more numbers begins with
            shapes[name] = numbers[1:]
            numbers = None
    return shapes


def _classes_in_pickle(path: Path) -> Optional[int]:
    """The number of classes of a classifier_head.bin."""
    try:
        return _shapes_in_pickle(path)["weight"][0]
    except Exception:       # as above
        return None
