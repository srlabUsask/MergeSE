"""
mergese_models
==============

Model folders: the one place where MergeSE opens, runs and writes them.

    load_model(ref)          open a checkpoint: tensors, trained classifier, tokenizer
    check_classifier(model)  refuse a model whose scores would mean nothing (evaluate, architecture)
    Runner(model)            a model that is ready to run (evaluate, architecture, export)
    save_model(...)          write a model folder

Checkpoints of one architecture come in many shapes: wrapped in `roberta.` or
`module.`, with LayerNorm's tensors called gamma and beta, split over several
files, next to the state of an optimizer, with the classifier inside the model
or in a file next to it. All of them are translated here to the names
transformers itself uses, so the rest of MergeSE never has to guess. Whatever
cannot be translated is listed by name.
"""

from __future__ import annotations

import contextlib
import copy
import fnmatch
import functools
import hashlib
import inspect
import json
import logging
import math
import os
import re
import shutil
import tempfile
import threading
import zipfile
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Callable, Dict, FrozenSet, Iterable, Iterator, List, NamedTuple, Optional,
                    Sequence, Tuple)

if TYPE_CHECKING:  # pragma: no cover
    import torch  # noqa: F401

from mergese_data import (
    ON_A_SERVER,
    WITHOUT_OWNER,
    class_numbers,
    hub_is_busy,
    hub_is_off,
    is_hub_id,
    why_hub_failed,
)
from mergese_tasks import UserError, lacking, odd_name, system_problem

logger = logging.getLogger("mergese")

Shape = Tuple[int, ...]

# A classifier that came as a separate file: one linear layer on the first token's last hidden state.
HEAD_FILE = "classifier_head.safetensors"
OLD_HEAD_FILE = "classifier_head.bin"

REPORT_FILE = "merge_report.json"
# While a merge replaces an earlier one, the files of that one wait in this folder inside of the model's folder.
EARLIER_MERGE = ".mergese-earlier-merge"

_VOCABULARY_FILES = ("tokenizer.json", "vocab.json", "vocab.txt", "merges.txt", "bpe.codes", "spiece.model",
                     "sentencepiece.bpe.model", "spm.model", "tokenizer.model")
_RULES = ("merges.txt", "bpe.codes")        # these hold no words, but how to put them together
TOKENIZER_FILES = (*_VOCABULARY_FILES, "tokenizer_config.json", "special_tokens_map.json",
                    "added_tokens.json")
# What MergeSE reads besides config.json and the weights, if it is there.
_MORE_FILES = (*TOKENIZER_FILES, HEAD_FILE, OLD_HEAD_FILE, REPORT_FILE, "best_metrics.json",
               "clone_detection_config.json")

# Config entries that go with the embedding tables and the tokenizer. A merge takes both from the base.
_VOCABULARY_KEYS = ("vocab_size", "max_position_embeddings", "type_vocab_size", "pad_token_id",
                    "bos_token_id", "eos_token_id", "sep_token_id", "cls_token_id", "mask_token_id")


# ---------------------------------------------------------------------------
# Lazy heavy imports, so that `--help` is fast
# ---------------------------------------------------------------------------

def _lazy_torch():
    import torch
    return torch


def _lazy_transformers():
    import transformers
    return transformers


# ---------------------------------------------------------------------------
# What models are called
# ---------------------------------------------------------------------------

def label(ref: object) -> str:
    """How messages name a model: as it was typed, or by its Hub id if it sits in the download cache."""
    hub = re.search(r"models--([^/]+)/snapshots/[^/]+/*$", str(ref))
    return hub.group(1).replace("--", "/", 1) if hub else str(ref)


def hub_versions(models: Iterable[Optional["LoadedModel"]]) -> Dict[str, str]:
    """Which version of each model was used, by its commit, for those that came from the Hugging Face Hub."""
    found = (re.search(r"models--([^/]+)/snapshots/([0-9a-f]{40})$", m.folder.as_posix()) for m in models if m)
    return dict(sorted((name.replace("--", "/", 1), commit) for name, commit in (f.groups() for f in found if f)))


def hub_id(ref: object) -> Optional[str]:
    """The Hugging Face Hub id that a reference stands for, or None if it is a local folder."""
    name = label(ref)
    return name if is_hub_id(name) and not Path(name).exists() else None


# A relative path in a training script looks just like a Hub id. These are folders, not owners.
_FOLDER_NAMES = frozenset("""
    checkpoint checkpoints ckpt ckpts data exp experiments home in logs model models out output outputs result
    results run runs save saved saved_model saved_models tmp trained weights""".split())


def pretrained_id(ref: object) -> Optional[str]:
    """The Hub id of the model that `ref` most likely stands for, or None if there is none, or if it looks like a
    folder of somebody's training."""
    name = hub_id(ref or "")
    if name is None or re.search(r"(^|/)checkpoint-\d+$", name):
        return None
    owner = name.rpartition("/")[0].lower()
    return name if (owner not in _FOLDER_NAMES if owner else name in WITHOUT_OWNER) else None


def same_model(a: str, b: str) -> bool:
    """Do two names most likely mean the same model? `./codebert-base` and `microsoft/codebert-base` do."""
    a, b = (label(ref).rstrip("/").rsplit("/", 1)[-1].lower() for ref in (a, b))
    return a == b


def short_names(refs: Sequence[str]) -> List[str]:
    """What to call models where their paths mean nothing, as in a model card: Hub ids stay as they are, and of
    a folder remains the end of its path, as much of it as tells it from the others."""
    parts = [(label(r),) if hub_id(r) else Path(os.path.abspath(Path(label(r)).expanduser())).parts for r in refs]
    names = []
    for own in parts:
        size = 1
        while size < len(own) - 1 and any(p != own and p[-size:] == own[-size:] for p in parts):
            size += 1
        names.append("/".join(own[-size:]))
    return names


# ---------------------------------------------------------------------------
# Finding a model's files
# ---------------------------------------------------------------------------

# After so many seconds, say what this waits for. If a network never answers, the library tries it for minutes.
_PATIENCE = 10.0


@contextlib.contextmanager
def _said_if_slow(text: str) -> Iterator[None]:
    timer = threading.Timer(_PATIENCE, logger.info, [text])
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


def _still_needed(ref: str, folder: Path, wanted: bool) -> List[str]:
    """The files without which a model from Hugging Face cannot be opened, if an earlier download lacks some of its
    files. If it has these, people are told what else would have been read. If its weights are not `wanted`, its
    tokenizer is, and that can do without some files."""
    from huggingface_hub import get_cached_repo_tree
    known = sorted(f.path for f in get_cached_repo_tree(ref) if "/" not in f.path)
    missing = [name for name in known if not (folder / name).is_file()]
    weights: List[str] = []
    for kind in ("*.safetensors", "pytorch_model*.bin") if wanted else ():          # one of the two will do
        here, rest = ([name for name in fnmatch.filter(names, kind) if name != HEAD_FILE]
                      for names in (os.listdir(folder), missing))
        if here or not weights:
            weights = rest
        if here:
            break
    if needed := ["config.json"] * (wanted and "config.json" in missing) + weights:
        return needed
    if useful := [name for name in missing if name in (_MORE_FILES if wanted else ("config.json", *TOKENIZER_FILES))]:
        them, off = "it" if len(useful) == 1 else "them", hub_is_off()
        logger.warning(f"The earlier download of {ref} lacks {', '.join(useful)}. " + (
            f"MergeSE goes on without {them}, because {off} is set." if off else
            f"MergeSE could not download {them} now, so it goes on without {them}."))
    return []


def openable(path: Path) -> Path:
    """The same path, if the libraries that read and write models can open it."""
    odd = odd_name(path)
    if odd:
        raise UserError(f"MergeSE cannot use {path}, because the libraries that read and write models only know names "
                        f"in UTF-8, and {odd} is not written in it. Give it another name.")
    return path


def known_to_torch(path: Path) -> bool:
    """Whether PyTorch can open this file without Python. It then writes names in UTF-8, whatever Python does."""
    return os.fsencode(path) == str(path).encode("utf-8", "replace")


def find_folder(ref: str, weights: bool = True, local: bool = False) -> Path:
    """The local folder of a model, downloaded from the Hugging Face Hub if there is none. With `local`, only an
    earlier download counts, and nobody has to wait."""
    path = Path(ref).expanduser()
    if not ref.strip():
        raise UserError("One of the models has an empty name.")
    if path.is_dir():
        real = path.resolve()
        return openable(path.absolute()) if odd_name(real) else real            # a link can have a name that works
    if path.is_file():
        raise UserError(f"{ref} is a file. Pass the model folder that holds it.")
    if ref.startswith(ON_A_SERVER):
        raise UserError(f"{ref} is a name on a MergeSE server, and only works there. Download the model, and pass "
                        "its folder.")
    if "://" in ref:
        raise UserError(f"{ref} is not a model that MergeSE can open. Give its folder, or its name on Hugging Face, "
                        "such as microsoft/codebert-base.")
    if ref.startswith((".", "/", "~")) or ref.count("/") > 1:
        raise UserError(f"There is no folder {ref}.")

    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE

    def download(*patterns: str) -> Path:
        with _said_if_slow(f"Getting {ref} from Hugging Face. This can take some minutes."):
            return Path(snapshot_download(ref, allow_patterns=list(patterns), ignore_patterns=["*/*"],
                                          local_files_only=local))
    try:
        if not weights:
            return download("config.json", *TOKENIZER_FILES)
        folder = download("*.json", "*.txt", "*.model", "*.codes", "classifier_head.*", "*.safetensors")
        if not any(folder.glob("model*.safetensors")):          # there may be one for the classifier
            folder = download("pytorch_model*.bin")
    except Exception as e:
        logger.debug(f"download of {ref} failed: {e!r}")
        here, it, them = f"There is no folder {ref} here", "it", "it"
        place = (weights or not local) and getattr(e, "snapshot_path", None)
        if place:           # from version 1.23 on, an earlier download that lacks files is an error
            needed = _still_needed(ref, Path(place), weights)
            if not needed:
                return openable(Path(place))
            here = f"The earlier download of {ref} lacks {', '.join(needed)}"
            if len(needed) > 1:
                it, them = "they", "them"
            if isinstance(e.__cause__, Exception):
                e = e.__cause__             # why the rest cannot be downloaded
        kinds = {c.__name__ for c in type(e).__mro__}
        if "HFValidationError" in kinds:
            raise UserError(f"{ref} is neither a folder nor a Hugging Face model id "
                            "(they look like microsoft/codebert-base).")
        if "GatedRepoError" in kinds:
            raise UserError(f"{ref} is a gated model. Ask for access on its Hugging Face page, "
                            "then run `hf auth login`.")
        if "RepositoryNotFoundError" in kinds:
            raise UserError(f"There is no folder {ref} here, and no model with that name on the Hugging Face "
                            "Hub. Check the spelling. A private model needs `hf auth login` first.")
        known, computer = why_hub_failed(e, ref, ""), system_problem(e)
        if computer and not known:
            raise UserError(f"{ref} could not be downloaded. {computer.rstrip('.')}.",
                            f"Downloads are kept in {HF_HUB_CACHE}. To keep them somewhere else, set the environment "
                            "variable HF_HOME to another folder.")
        busy = hub_is_busy(e)
        if busy:
            raise UserError(f"{here}, and {it} could not be downloaded. {busy.message}", busy.hint)
        off = hub_is_off()
        if off:
            nothing = "" if place else f", and no earlier download of a model with that name in {HF_HUB_CACHE}"
            raise UserError(f"{here}{nothing}. MergeSE cannot download {them} while {off} is set.")
        details = "" if known else f" The library that downloads it says: {str(e)[:300] or type(e).__name__}"
        raise UserError(f"{here}, and {it} could not be downloaded from the Hugging Face Hub. Check "
                        f"{'the spelling and ' * (not place)}your internet connection.{details}")
    return openable(folder)


# Far more than any settings need. The files may be somebody else's, and 1 MB of them can become 20 MB of memory.
_MAX_JSON = 4 * 1024 ** 2


def _settings(path: Path, limit: int = _MAX_JSON) -> dict:
    """The JSON object in a small file, or a UserError that says why there is none."""
    if path.stat().st_size > limit:
        raise UserError(f"{path.name} is larger than {limit // 1024 ** 2} MB, so it cannot be the right file. "
                        "Copy or download it again.")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError):
        value = None
    if not isinstance(value, dict):
        raise UserError(f"{path.name} is damaged: it does not hold a JSON object. Copy or download it again.")
    return value


def _read_json(path: Path, limit: int = _MAX_JSON) -> dict:
    """A JSON object from a small file; empty if the file is missing or holds something else."""
    try:
        return _settings(path, limit)
    except (OSError, UserError):
        return {}


def _is_torchscript(path: Path) -> bool:
    """Is it a program for PyTorch, with the weights in it? Weights alone are a zip file, too, but have no constants."""
    with contextlib.suppress(OSError, zipfile.BadZipFile), zipfile.ZipFile(path) as file:
        return any(name.endswith("/constants.pkl") for name in file.namelist())
    return False


_ADAPTER = ("this is a LoRA adapter, not a full model. Merge it into its base model first "
            "(in peft: merge_and_unload()), save the result, and use that folder.")


def _weight_files(folder: Path) -> List[Path]:
    """The files that hold a model's weights: safetensors if there are any, else PyTorch's own format."""
    is_adapter = (folder / "adapter_config.json").is_file()
    if not (folder / "config.json").is_file():
        raise UserError(_ADAPTER if is_adapter else "this is not a model folder: it has no config.json.")
    for single, parts in (("model.safetensors", "model-*-of-*.safetensors"),
                          ("pytorch_model.bin", "pytorch_model-*-of-*.bin")):
        if (folder / single).is_file():
            return [folder / single]
        names = {p.name for p in folder.glob(parts)}
        index = _read_json(folder / f"{single}.index.json").get("weight_map")
        wanted = {str(name) for name in index.values()} if isinstance(index, dict) else set()
        for name in names:              # model-00001-of-00003.safetensors says that there are three
            numbered = re.fullmatch(r"(.+-)(\d+)(-of-(\d+)\..+)", name)
            if numbered:
                stem, digits, rest, count = numbered.groups()
                wanted |= {f"{stem}{i:0{len(digits)}d}{rest}" for i in range(1, int(count) + 1)}
        # The index of an uploaded model is not to be trusted with paths to other folders.
        if any(Path(name).name != name for name in wanted):
            raise UserError(f"{single}.index.json names a file outside the model folder.")
        missing = sorted(wanted - names)
        if missing:
            raise UserError(f"the weights are incomplete. Missing: {', '.join(missing[:3])}"
                            f"{' and others' * (len(missing) > 3)}. Copy or download the model again.")
        if wanted:
            return [folder / name for name in sorted(wanted)]
    other = [p for p in folder.glob("*.safetensors")
             if p.name not in (HEAD_FILE, "adapter_model.safetensors")]
    if len(other) == 1:
        return other
    if is_adapter:
        raise UserError(_ADAPTER)
    foreign = [name for name in ("tf_model.h5", "flax_model.msgpack") if (folder / name).is_file()]
    if foreign:
        raise UserError(f"the weights are only there in a format MergeSE does not read ({foreign[0]}). "
                        "Open the model with transformers and save it again as PyTorch weights.")
    programs = filter(_is_torchscript, folder.iterdir())
    for kind, exported in ("an ONNX", folder.glob("*.onnx")), ("a TorchScript", programs):
        if file := min(exported, default=None):
            raise UserError(f"the weights are only there in {kind} file ({file.name}), which can neither be merged nor "
                            "scored. Use the model that it was made from.")
    offline = " Without internet, it can also mean that only the settings of this model were downloaded before."
    raise UserError("there are no weights in this folder. MergeSE looks for model.safetensors or pytorch_model.bin."
                    + offline * (folder.parent.name == "snapshots"))


def _unreadable(path: Path, error: Exception) -> UserError:
    """Explain in plain words why a file with weights or a vocabulary cannot be read."""
    logger.debug(f"reading {path} failed: {error!r}")
    if lacking(error):
        raise error
    with open(path, "rb") as f:
        start = f.read(64)
    if start.startswith(b"version https://git-lfs"):
        return UserError(f"{path.name} is a Git LFS placeholder, not the file itself. Run `git lfs pull` in the "
                         "model folder, or download the file again.")
    if bytes.fromhex("8a0a6cfc9c46f9206aa85019") in start:      # how torch.save began files before 1.6
        return UserError(f"{path.name} is in PyTorch's old file format, which PyTorch "
                         f"{_lazy_torch().__version__.split('+')[0]} can no longer open. Either install an "
                         "older PyTorch (pip install \"torch<2.16\"), or use a copy of this model that is "
                         "saved as safetensors. With the older PyTorch, `mergese export <this model> "
                         "--output <new folder>` makes such a copy.")
    if zipfile.is_zipfile(path):
        # A checkpoint of a training script that also saved its arguments or a score of NumPy.
        alone = (" If you trust this file, you can also rename it to all.bin and save its weights alone, in Python. In "
                 "place of model_state_dict, use the name that the training script gave them: import torch; "
                 'torch.save(torch.load("all.bin", weights_only=False, map_location="cpu")["model_state_dict"], '
                 f'"{path.name}")')
        return UserError(f"{path.name} holds Python objects besides tensors. MergeSE does not open such "
                         "files, because they can run code. Save it again without them, as transformers' "
                         f"save_pretrained() does.{alone * path.name.startswith('pytorch_model')}")
    return UserError(f"{path.name} is damaged or incomplete. Copy or download it again.")


def _read_torch_file(path: Path) -> Dict[str, Any]:
    torch = _lazy_torch()
    try:
        # weights_only keeps the file from running code. mmap leaves the values on disk until they are used.
        data = torch.load(str(path), map_location="cpu", weights_only=True,
                          mmap=zipfile.is_zipfile(path) and known_to_torch(path))
    except Exception as e:
        raise _unreadable(path, e)
    if not isinstance(data, dict):
        raise UserError(f"{path.name} does not hold named tensors.")
    return data


def _named_tensors(saved: Any) -> Dict[str, "torch.Tensor"]:
    """The tensors in a dictionary that somebody saved, without everything else in it."""
    entries = saved.items() if isinstance(saved, dict) else ()
    return {n: t for n, t in entries if isinstance(n, str) and isinstance(t, _lazy_torch().Tensor)}


def _model_in(saved: Dict[str, Any], file: str, name: str) -> Dict[str, "torch.Tensor"]:
    """The tensors of the model in a .bin file. `name` is what messages call this model.

    Many training scripts save it as one entry of several: {"epoch": 3, "model_state_dict": {...}, "optimizer": {...}}.
    A model has many matrices. The other entries have none or few: the last loss, scores, the state of the optimizer."""
    def matrices(tensors: Dict[str, "torch.Tensor"]) -> int:
        return sum(t.dim() > 1 for t in tensors.values())

    plain = _named_tensors(saved)
    inside = {str(key): tensors for key, entry in saved.items() if matrices(tensors := _named_tensors(entry))}
    if plain and matrices(plain) >= sum(map(matrices, inside.values())):
        return plain
    if not inside:
        there = f", only: {_first_few([*map(str, saved)])}" if saved else ""
        raise UserError(f"MergeSE finds no weights in {file}{there}.")
    entry = next(iter(inside))
    if len(inside) > 1:
        several = _first_few([f"`{key}`" for key in inside])
        raise UserError(f"{file} holds weights in several entries: {several}. MergeSE cannot tell which one counts. "
                        "Rename this file to all.bin, and save the right entry alone, in Python: import torch; "
                        'torch.save(torch.load("all.bin", weights_only=True, map_location="cpu")'
                        f'["{entry}"], "{file}")')
    logger.info(f"{name}: the weights are in the entry `{entry}` of {file}. MergeSE uses nothing else from this file.")
    return inside[entry]


class _LoadedTensors:
    """Named tensors of a .bin file, in memory or memory-mapped."""

    def __init__(self, tensors: Dict[str, "torch.Tensor"]):
        self._tensors = tensors
        self.shapes: Dict[str, Shape] = {n: tuple(t.shape) for n, t in self._tensors.items()}
        self.full = {n: t.is_floating_point() and t.element_size() > 1 for n, t in self._tensors.items()}

    def read(self, name: str) -> "torch.Tensor":
        return self._tensors[name]


class _SafetensorsFile:
    """Named tensors of a .safetensors file: shapes come from its header, values are read when needed."""

    def __init__(self, path: Path):
        from safetensors import safe_open
        self.path = path
        try:
            with safe_open(str(path), framework="pt", device="cpu"):
                pass                    # this checks the header, and that the file is as long as it says
        except Exception as e:
            raise _unreadable(path, e)
        with open(path, "rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        self.metadata: Dict[str, str] = header.pop("__metadata__", None) or {}
        self.shapes: Dict[str, Shape] = {n: tuple(entry["shape"]) for n, entry in header.items()}
        self.full = {n: re.fullmatch("B?F(16|32|64)", entry["dtype"]) is not None for n, entry in header.items()}

    def read(self, name: str) -> "torch.Tensor":
        from safetensors import safe_open
        # Opened anew for each tensor: that gives the memory of the previous one back. What comes from the file is only
        # a view of it, and each view takes addresses for the whole file. For one model of 500 MB in memory, these are
        # 100 GB, and shared computers often allow less (ulimit -v). A copy takes none.
        with safe_open(str(self.path), framework="pt", device="cpu") as f:
            return f.get_tensor(name).clone()


def _open_weights(path: Path, name: str):
    if path.suffix == ".safetensors":
        return _SafetensorsFile(path)
    return _LoadedTensors(_model_in(_read_torch_file(path), path.name, name))


class LazyTensors(Mapping):
    """Named tensors that are read or computed at each lookup.

    A merge needs one tensor of every model at a time. Holding whole models takes half a gigabyte each.
    """

    def __init__(self, names: Iterable[str], read: Callable[[str], "torch.Tensor"],
                 shape: Callable[[str], Shape]):
        self._names = dict.fromkeys(names)
        self._read = read
        self.shape = shape              # name -> shape, without reading the tensor

    def __getitem__(self, name: str) -> "torch.Tensor":
        if name not in self._names:
            raise KeyError(name)
        return self._read(name)

    def __contains__(self, name: object) -> bool:
        return name in self._names

    def __iter__(self):
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)


Places = Dict[str, Tuple[Any, str]]     # name -> the opened file that holds this tensor, and its name there


def _read_from(places: Places) -> LazyTensors:
    return LazyTensors(places, read=lambda n: places[n][0].read(places[n][1]),
                       shape=lambda n: places[n][0].shapes[places[n][1]])


def shape_of(tensors: Mapping, name: str) -> Shape:
    """The shape of one of a plain dict's or LazyTensors' tensors."""
    return tensors.shape(name) if isinstance(tensors, LazyTensors) else tuple(tensors[name].shape)


# ---------------------------------------------------------------------------
# One set of names for every checkpoint
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Layout:
    """What an architecture calls its tensors, and their shapes, as transformers itself builds it."""
    encoder: Dict[str, Shape]           # the bare encoder
    classifier: Dict[str, Shape]        # the classifier inside a full checkpoint, if there is such a class
    prefix: str                         # what a full checkpoint puts before encoder names, e.g. "roberta."
    in_full: FrozenSet[str]             # encoder tensors a full checkpoint keeps (RoBERTa's has no pooler)
    aliases: Dict[str, str]             # second names of tensors that are used twice
    linear: Dict[str, bool]             # weights of linear layers -> stored as [inputs, outputs], like GPT-2's?
    unused: "re.Pattern[str]"           # names that transformers leaves out, too, such as DeBERTa's positions
    in_memory: FrozenSet[str]           # names that tensors of the encoder only have in memory, not in files
    as_stored: Callable[[Dict[str, Any]], Dict[str, Any]]       # such tensors -> the ones that files hold
    max_tokens: Optional[int]           # the longest input, or None if there is no table of positions
    encoder_class: type
    reader_class: type                  # what reads code: the encoder, or only the encoder half of T5Model
    full_class: Optional[type]

    @property
    def looks_for_padding(self) -> bool:
        """Does the classifier read the last token before the padding, as that of GPT-2 and its like? Then the config
        has to name the token that the tokenizer pads with. The others never look at padding."""
        return "score.weight" in self.classifier

    @property
    def has_decoder(self) -> bool:
        """Both halves of an encoder-decoder? Then it can be a model that writes text, and not only a detector."""
        return {"encoder", "decoder"} <= {name.partition(".")[0] for name in self.encoder}


def _as_stored(module, tensors: Dict[str, Any]) -> Dict[str, Any]:
    """Tensors of a transformers model as it writes them into a file. Since version 5, some architectures have others in
    memory: all experts of a layer of Mixtral are one tensor there, say."""
    try:
        from transformers.core_model_loading import revert_weight_conversion
        return _normalize_layernorm_keys(revert_weight_conversion(module, tensors))
    except Exception as e:              # an older version has no such function, and no difference
        if lacking(e):
            raise
        logger.debug(f"the names in files of a {module.config.model_type} model are not known: {e!r}")
        return tensors


def _parameters(module) -> Tuple[Dict[str, Shape], Dict[str, str], FrozenSet[str]]:
    """What files call the weights of a model, and their shapes there. Then the second names of those that are used
    twice, and the names that are only used in memory."""
    module.tie_weights()        # transformers 5.0.0 leaves this out if a model is only built for its shapes
    first: Dict[int, str] = {}
    own, aliases = {}, {}
    for name, p in module.named_parameters(remove_duplicate=False):
        if first.setdefault(id(p), name) == name:
            own[name] = p
        else:
            aliases[name] = first[id(p)]
    # A few architectures also store numbers that nobody trains.
    own.update((n, t) for n, t in module.state_dict().items()
               if n not in own and n not in aliases and t.is_floating_point())
    shapes = {n: tuple(p.shape) for n, p in _as_stored(module, own).items()}
    return shapes, aliases, frozenset(own) - frozenset(shapes)


def _linear_weights(module) -> Dict[str, bool]:
    """The weights of all linear layers, and whether each is stored the other way round from the usual one."""
    from transformers.pytorch_utils import Conv1D       # a linear layer in spite of its name
    turned = {f"{name}.weight": isinstance(m, Conv1D) for name, m in module.named_modules()
              if isinstance(m, (_lazy_torch().nn.Linear, Conv1D))}
    # The experts of a layer are many linear layers in a file, and can be one tensor of three dimensions in memory.
    layers = {n: p for n, p in module.named_parameters(remove_duplicate=False) if n in turned or p.dim() == 3}
    return {n: turned.get(n, False) for n, p in _as_stored(module, layers).items() if p.dim() == 2}


def _layout(config) -> Layout:
    torch, transformers = _lazy_torch(), _lazy_transformers()
    # A checkpoint of the encoder half alone (T5EncoderModel) says so; AutoModel would add a decoder.
    named = (config.architectures or [""])[0]
    half = getattr(transformers, named, None) if named.endswith("EncoderModel") else None
    with torch.device("meta"):          # shapes only: nothing is allocated or initialised
        try:
            encoder = (half(config) if half
                       else transformers.AutoModel.from_config(config, trust_remote_code=False))
        except Exception as e:
            logger.debug(f"building a {config.model_type} model failed: {e!r}")
            if lacking(e):
                raise
            if "Unrecognized configuration class" in str(e):
                raise UserError(f'transformers has no encoder for the architecture "{config.model_type}".')
            raise UserError(f"config.json describes a model that cannot be built ({e}).")
        try:
            full = transformers.AutoModelForSequenceClassification.from_config(
                config, trust_remote_code=False)
        except ValueError:
            full = None                 # an architecture without a classifier: the encoder still merges
    shapes, aliases, in_memory = _parameters(encoder)
    in_full = _parameters(full)[0] if full is not None else {}
    linear = _linear_weights(full) if full is not None else {}
    prefixes = Counter(n[:-len(ending)] for n in in_full for ending in _endings(n) if ending in shapes)
    prefix = prefixes.most_common(1)[0][0] if prefixes else ""
    modules = {n.split(".")[0] for n in shapes}

    def is_classifier(name: str) -> bool:
        return not name.startswith(prefix) or (not prefix and name.split(".")[0] not in modules)

    # That of Nomic BERT has no pooler by itself, only below a classifier.
    shapes.update((n[len(prefix):], s) for n, s in in_full.items() if n.startswith(f"{prefix}pooler."))
    # T5Model does not run without a text for its decoder to start with. BART's makes one up.
    reader = getattr(transformers, type(encoder).__name__.replace("Model", "EncoderModel"), None)
    return Layout(
        encoder=shapes,
        classifier={n: s for n, s in in_full.items() if is_classifier(n)},
        prefix=prefix,
        in_full=frozenset(n[len(prefix):] for n in in_full if not is_classifier(n)),
        aliases=aliases,
        linear={"classifier.weight": False,         # that of a separate file
                **{n if is_classifier(n) else n[len(prefix):]: turned for n, turned in linear.items()},
                **_linear_weights(encoder)},
        unused=re.compile("|".join(getattr(encoder, "_keys_to_ignore_on_load_unexpected", None) or ["(?!)"])),
        in_memory=in_memory,
        as_stored=functools.partial(_as_stored, encoder),
        max_tokens=_max_tokens(encoder),
        encoder_class=type(encoder),
        reader_class=reader or type(encoder),
        full_class=type(full) if full is not None else None,
    )


def _normalize_layernorm_keys(sd):
    """Translate TF-era ``LayerNorm.gamma``/``LayerNorm.beta`` keys to the
    modern PyTorch names ``LayerNorm.weight``/``LayerNorm.bias``.

    Many fine-tunes carry the old names, whatever transformers version trained
    them, because the base they started from had them. Returns the same dict
    object when nothing matches, so the common case stays zero-copy.
    """
    if not any(k.endswith(".gamma") or k.endswith(".beta") for k in sd):
        return sd
    return {
        (k[: -len(".gamma")] + ".weight" if k.endswith(".gamma") else
         k[: -len(".beta")]  + ".bias"   if k.endswith(".beta")  else k): v
        for k, v in sd.items()
    }


# What training scripts call a classifier, however it is built.
_CLASSIFIER = re.compile(r"\w*(classifier|classification|score|logits|qa_outputs)\w*|sequence_summary|cls|clf|"
                         r"((cls|clf)_)?head")

_LANGUAGE_MODEL = "part of a language-model head, which a classifier does not use"

# Why nothing is lost without some tensors that checkpoints hold, and what these are called.
_NO_USE = {
    _LANGUAGE_MODEL: re.compile(
        r"(^|\.)(lm_head|lm_loss|cls\.(predictions|seq_relationship)|generator_\w+|vocab_\w+|\w*predictions|"
        r"sop_classifier|final_logits_bias)(\.|$)"),
    "a fixed table, not a trained weight": re.compile(r"\.(attn|attention)\.(masked_)?bias$|\.inv_freq$"),
}

# How much a loss counts each class. If it holds a matrix, that can be all that a script has for a classifier.
_OF_A_LOSS = re.compile(r"(^|\.)((\w+_)?loss\w*|criterion|cross_entropy|class_weights?|pos_weight)(\.|$)")

def may_be_classifier(tensor: str) -> bool:
    """Could a classifier hold the tensor with this name? For those who do not know the architecture."""
    return any(map(_CLASSIFIER.fullmatch, tensor.split(".")[:-1])) and not _NO_USE[_LANGUAGE_MODEL].search(tensor)


Names = Dict[str, str]                  # canonical name -> what the checkpoint calls this tensor


def _endings(name: str) -> List[str]:
    """A name without the prefixes that it can have: "encoder.roberta.x", "roberta.x" and "x"."""
    return [name, *(name[dot.end():] for dot in re.finditer(r"\.", name))]


class _Parts(NamedTuple):
    """The names in a checkpoint, sorted by what they belong to."""
    encoders: List[Names]               # the most complete one first, with layers that config.json does not know, too
    classifiers: List[Names]            # also those that are built in another way than transformers builds them
    unknown: List[str]
    no_use: Dict[str, str]              # name -> why nothing is lost without it


def _parts(stored: Iterable[str], layout: Layout) -> _Parts:
    """Find the encoders and classifiers in a checkpoint. A training script that wraps a whole model of transformers in
    one of its own often saves two of each: those that it trained, and those that came with the wrapped one.

    Whatever wraps an encoder (`roberta.`, `module.`, `encoder.roberta.`) puts the same prefix before each of its
    tensors. So a prefix belongs to an encoder if many of the names that we know come with it.
    """
    modern = _normalize_layernorm_keys({n: n for n in stored})
    known = {**layout.aliases, **{n: n for n in layout.encoder}}
    votes: Counter = Counter()
    for name in modern:
        starts = [0, *(m.end() for m in re.finditer(r"\.", name))]
        votes.update(name[:s] for s in starts if name[s:] in known)
    encoders: Dict[str, Names] = {p: {} for p, n in votes.most_common() if 2 * n >= max(votes.values())}

    modules = {n.split(".")[0] for n in layout.encoder}
    own = [n.split(".")[0] for n in layout.classifier]
    wrappers = [p.split(".")[:-1] for p in encoders]
    reasons = {**_NO_USE, "transformers does not use it either": layout.unused}
    classifiers: Dict[str, Names] = {}
    unknown, no_use = [], {}
    for name, stored_name in modern.items():
        inner = {p: name[len(p):] for p in encoders if name.startswith(p)}
        prefix = next((p for p, n in inner.items() if n in known), None)
        around = next((p for p, n in inner.items() if n.split(".")[0] in modules), None)
        why = next((why for why, names in reasons.items() if names.search(name)), None)
        steps = name.split(".")
        # A step that an encoder is in, too, is not the classifier, whatever it is called: `classifier.roberta.`, say.
        start = max((len(os.path.commonprefix([steps, w])) for w in wrappers), default=0)
        at = next((i for i, step in enumerate(steps[start:-1], start) if step in own or _CLASSIFIER.fullmatch(step)),
                  None)
        if prefix is not None:          # a .bin file lists a tensor that is used twice under each of its names
            encoders[prefix].setdefault(known[inner[prefix]], stored_name)
        elif why:
            no_use[stored_name] = why
        elif around is not None:        # one more layer, say
            encoders[around][inner[around]] = stored_name
        elif at is None:
            unknown.append(stored_name)
        else:
            wrapper = steps[:at] if steps[at] in own else steps[:at + 1]
            classifiers.setdefault(".".join(wrapper), {})[".".join(steps[at:])] = stored_name
    if "head" in own and own[-1] != "head":     # ModernBERT's language-model head starts like its classifier
        for wrapper in [w for w, names in classifiers.items() if all(n.startswith("head.") for n in names)]:
            rest = [n for n in unknown if n.split(".")[-2:-1] == ["decoder"]]
            no_use.update(dict.fromkeys([*classifiers.pop(wrapper).values(), *rest], _LANGUAGE_MODEL))
            unknown = [n for n in unknown if n not in rest]
    return _Parts(list(encoders.values()), list(classifiers.values()), unknown, no_use)


def _canonical_names(stored: Iterable[str], layout: Layout) -> Tuple[Names, List[str]]:
    """What a checkpoint with one encoder calls its tensors, by canonical name, and the names that are left over."""
    parts = _parts(stored, layout)
    found = {n: s for names in (*parts.encoders[:1], *parts.classifiers[:1]) for n, s in names.items()}
    others = [s for names in (*parts.encoders[1:], *parts.classifiers[1:]) for s in names.values()]
    return found, [*others, *parts.unknown, *parts.no_use]


def _never_trained(names: Names, tensors: LazyTensors) -> bool:
    """Does an encoder or classifier still have the values that transformers gives a new one: 0 for every bias, and 1
    for every weight of a layer norm? The first step of a training changes them. Without a bias there is no telling.

    A merge can also leave the few biases of a classifier at 0. But then many of its other weights are 0, too."""
    shapes = {n: tensors.shape(s) for n, s in names.items()}
    small = [n for n, shape in shapes.items() if len(shape) == 1]
    if not any(n.endswith("bias") for n in small) or any(
            (tensors[names[n]] != (0 if n.endswith("bias") else 1)).any() for n in small):
        return False
    tables = [n for n, shape in shapes.items() if len(shape) == 2]
    return not tables or bool(tensors[names[min(tables, key=lambda n: math.prod(shapes[n]))]].all())


def _is_in(names: Names, other: Names, tensors: LazyTensors) -> bool:
    """Is each tensor of one part of a checkpoint in another part, too, whatever it is called there? A script that keeps
    one classifier in two attributes saves it under both names."""
    def found(n: str, s: str) -> bool:
        return any(tensors.shape(o) == tensors.shape(s) and tensors[o].equal(tensors[s])
                   for o in ([other[n]] if n in other else other.values()))
    return all(found(n, s) for n, s in names.items())


def _which_count(found: Sequence[Names], tensors: LazyTensors) -> Tuple[List[Names], List[Names]]:
    """Of the encoders or classifiers in a checkpoint: those that may count, without copies, and those that were never
    trained.

    That is only certain next to a trained one. A single encoder can be new because an experiment starts from it, and a
    training with LoRA leaves every bias of a classifier at 0."""
    trained: List[Names] = []
    new: List[Names] = []
    for names in found:
        (new if _never_trained(names, tensors) else trained).append(names)
    different: List[Names] = []
    for names in trained or new:
        if not any(_is_in(names, other, tensors) for other in different):
            different.append(names)
    return different, new if trained else []


def _shared_steps(a: Names, b: Names) -> int:
    """How close two parts of a checkpoint are: 1 for `student.roberta.*` and `student.classifier.*`."""
    return len(os.path.commonprefix([s.split(".") for names in (a, b) for s in names.values()]))


def _module(names: Iterable[str]) -> str:
    """The innermost part of a model that holds all these tensors."""
    return ".".join(os.path.commonprefix([n.split(".")[:-1] for n in names]))


def _quoted(modules: Iterable[str]) -> str:
    quoted = [f"`{m}.*`" for m in modules]
    return " and ".join(filter(None, [", ".join(quoted[:-1]), quoted[-1]]))


def _called(encoders: Sequence[Names], classifiers: Sequence[Names] = ()) -> str:
    """What messages call these parts of a checkpoint, such as "`roberta.*` and `encoder.classifier.*`"."""
    modules: List[str] = []
    for names in encoders:              # by what is around it, if there is anything
        wrapper = _module(names.values())
        modules += [wrapper] if wrapper else dict.fromkeys(s.split(".")[0] for s in names.values())
    for names in classifiers:
        modules += dict.fromkeys(".".join(s.split(".")[:1 - len(n.split("."))]) for n, s in names.items())
    return _quoted(modules)


# ---------------------------------------------------------------------------
# Trained classifiers
# ---------------------------------------------------------------------------

@dataclass
class Head:
    """The trained classifier of a checkpoint. Its tensors are in the model's state dict."""
    kind: str                           # "model": inside the checkpoint; "file": classifier_head.* next to it
    shapes: Dict[str, Shape]            # canonical tensor name -> shape
    num_labels: int
    dropout: float = 0.1                # "file" only
    class_names: Dict[int, str] = field(default_factory=dict)      # empty if the classes have no names
    doubts: List[str] = field(default_factory=list)     # why its scores can be wrong, although it can be used
    looks_new: bool = False             # at least a part of it, as if it had never been trained

    @property
    def classes(self) -> str:
        return f"{self.num_labels} class{'es' * (self.num_labels != 1)}"

    @property
    def order(self) -> Optional[List[int]]:
        """The number of the class behind each output, if that is not simply the place of the output."""
        numbers = class_numbers(self.class_names)
        order = [numbers.get(i, i) for i in range(self.num_labels)]
        return order if order != sorted(order) else None


def names_of_classes(raw_config: dict, num_labels: int) -> Dict[int, str]:
    """The names a config gives its classes; empty if they are LABEL_0, LABEL_1, ..., which transformers writes for want
    of names, and if they do not fit: they can belong to another classifier, or be counted from 1."""
    names = raw_config.get("id2label")
    names = {int(i): str(n).strip() for i, n in names.items()} if isinstance(names, dict) else {}
    fits = sorted(names) == list(range(num_labels))
    return names if fits and any(n != f"LABEL_{i}" for i, n in names.items()) else {}


def _separate_head(path: Path, config, raw_config: dict) -> Tuple[Optional[Head], Places, str]:
    """Read classifier_head.*: (head, its tensors, "") or (None, {}, why it cannot be used)."""
    file: _SafetensorsFile | _LoadedTensors
    if path.suffix == ".safetensors":
        file = _SafetensorsFile(path)
        info: Dict[str, Any] = file.metadata
    else:
        info = _read_torch_file(path)
        file = _LoadedTensors(_named_tensors(info.get("classifier", info)))
    weight, bias = file.shapes.get("weight", ()), file.shapes.get("bias", ())
    if set(file.shapes) != {"weight", "bias"} or len(weight) != 2 or bias != weight[:1]:
        return None, {}, (f"its {path.name} is not the kind MergeSE reads (one linear layer, "
                          "stored as `weight` and `bias`)")
    if weight[1] != config.hidden_size:
        return None, {}, (f"its {path.name} expects {weight[1]} numbers per example, but this encoder "
                          f"gives {config.hidden_size}")
    try:
        dropout = float(info.get("dropout") or 0.0)
    except (TypeError, ValueError):     # the text "None", say. Only further training would use it.
        dropout = 0.0
    head = Head("file", {"classifier.weight": weight, "classifier.bias": bias}, weight[0], dropout,
                names_of_classes(raw_config, weight[0]))
    return head, {f"classifier.{n}": (file, n) for n in ("weight", "bias")}, ""


def _size(shape: Shape) -> str:
    return " x ".join(map(str, shape)) or "1"


def _first_few(items: Sequence[str]) -> str:
    return ", ".join(items[:3]) + (f" and {len(items) - 3} more" if len(items) > 3 else "")


def _with_sizes(names: Sequence[str], tensors: LazyTensors) -> str:
    """The first few of some tensors, for a message."""
    return _first_few([f"{n} {_size(tensors.shape(n))}" for n in names])


def _in_another_form(names: Iterable[str], tensors: LazyTensors, layout: Layout, config, pooler: bool = False) -> str:
    """If MergeSE can run these tensors as a classifier once they are stored in another way: what they are, and what to
    do. Empty for all others. `pooler`: does the checkpoint hold one that they can have read?"""
    module, own = _module(names), _module(layout.classifier)
    shapes = {n[len(module):]: tensors.shape(n) for n in names}
    only_renamed = own and shapes == {n[len(own):]: shape for n, shape in layout.classifier.items()}
    size, bias = config.hidden_size, shapes.get(".bias", ())
    # A layer that gives as many numbers as it takes is only the first of several.
    if shapes == {".weight": (*bias, size), ".bias": bias} and bias != (size,):
        other_way = f"; if it applies it to the output of the pooler, rename it to `{own}.*` instead"
        return (f"one linear layer of {_size((*bias, size))}, `{module}.*`, which MergeSE can use if you save it as "
                f"{HEAD_FILE}, and only if your training script applies it to the first token"
                + other_way * bool(only_renamed and pooler))
    if only_renamed:
        return (f"a classifier like that of {layout.full_class.__name__}, but called `{module}.*`, which MergeSE can "
                f"use if you rename it to `{own}.*`, and only if your training script runs it in the same way")
    return ""


def _new_layers(names: Names, tensors: LazyTensors) -> List[str]:
    """The layers of a classifier that look as if they were never trained."""
    layers: Dict[str, Names] = {}
    for n, s in names.items():
        layers.setdefault(s.rpartition(".")[0], {})[n] = s
    return [layer for layer, own in layers.items() if _never_trained(own, tensors)]


# Why there is none in pre-trained models and in many merged ones, first without and then with a decoder.
WITHOUT_HEAD = ("it is an encoder without a classifier", "it has an encoder and a decoder, but no classifier")


def _inner_head(encoder: Names, classifiers: Sequence[Names], has_new: bool, unknown: Sequence[str],
                tensors: LazyTensors, layout: Layout, config, raw_config: dict) -> Tuple[Optional[Head], str]:
    """The classifier inside a full checkpoint: (head, "") or (None, why there is none that MergeSE can use). `has_new`:
    does the checkpoint also hold parts that were never trained?"""
    others = f"MergeSE does not know: {_with_sizes(unknown, tensors)}"
    if not classifiers:
        return None, f"it is an encoder with tensors that {others}" if unknown else WITHOUT_HEAD[layout.has_decoder]
    if re.search("For(TokenClassification|QuestionAnswering|MultipleChoice)", str(config.architectures)):
        return None, "it was trained for another kind of task than classifying code"
    if len(classifiers) > 1:
        return None, (f"it holds {len(classifiers)} classifiers, {_called([], classifiers)}, and nothing shows which "
                      "of them your training script uses: keep only the tensors of that one, unless it uses them "
                      "together, which MergeSE cannot do")
    names, wanted = classifiers[0], layout.classifier
    shapes = {n: tensors.shape(s) for n, s in names.items()}
    # One linear layer, as BERT has it, reads the pooler. That is a part of the encoder, and some have none.
    pooler = [n for n in layout.encoder if n.startswith("pooler.") and n in layout.in_full] if len(wanted) == 2 else []
    complete = all(n in encoder for n in pooler)
    if shapes == wanted and complete:
        new = _new_layers({**{n: encoder[n] for n in pooler}, **names}, tensors)
        if new and has_new:
            rest = [s for s in names.values() if s.rpartition(".")[0] not in new]
            form = _in_another_form(rest, tensors, layout, config)
            return None, (f"a part of its classifier, {_quoted(new)}, was never trained (all biases are still 0), so "
                          "your training script does not seem to use it" + f", and the rest is {form}" * bool(form))
        if unknown and _never_trained(names, tensors):
            return None, (f"all biases of {_called([], [names])} are 0, as in a new model, and your training script "
                          f"seems to use other tensors, which {others}")
        doubts = []
        if new:
            doubts.append(f"all biases of {_quoted(new)} are 0, as in a new model. That is normal if the training left "
                          "them as they were, as LoRA does. Otherwise this part was never trained, and the scores "
                          "mean nothing.")
        if pooler and (has_new or "ForSequenceClassification" not in str(config.architectures)):
            doubts.append("its classifier is one linear layer, and MergeSE applies it to the output of the pooler, as "
                          f"{layout.full_class.__name__} does. If your training script applies it to the first token, "
                          f"the scores are wrong. Then save it as {HEAD_FILE}.")
        called = names_of_classes(raw_config, config.num_labels)
        return Head("model", shapes, config.num_labels, class_names=called, doubts=doubts, looks_new=bool(new)), ""

    missing = [n for n in wanted if n not in shapes]
    odd = {n: shape for n, shape in shapes.items() if shape != wanted.get(n)}
    outputs = {shape[:1] for shape in odd.values()}
    if not missing and len(outputs) == 1 and all(wanted.get(n) == (config.num_labels, *s[1:])
                                                 for n, s in odd.items()):
        (count,), = outputs
        return None, (f"its classifier has {count} output{'s' * (count != 1)}, but its config.json stands for "
                      f"{config.num_labels} class{'es' * (config.num_labels != 1)}: "
                      + ("correct id2label there" if count > 1 else
                         "with one entry in id2label there, MergeSE can merge it, but not score it"))
    form = _in_another_form(names.values(), tensors, layout, config, bool(pooler) and complete)
    if form:
        return None, f"it has {form}"
    if not odd:
        return None, f"its classifier is incomplete: {missing[0]} is missing"
    listed = [f"{names[n]} is {_size(shape)}" + (f" instead of {_size(wanted[n])}" if n in wanted else "")
              for n, shape in odd.items()]
    twice = any(shape[1:] == (2 * config.hidden_size,) for shape in odd.values())
    return None, (f"its classifier is of a kind that MergeSE cannot run: {_first_few(listed)}"
                  + ", as if it read two pieces of code side by side" * twice)


# ---------------------------------------------------------------------------
# Opening a checkpoint
# ---------------------------------------------------------------------------

@dataclass
class LoadedModel:
    """An opened checkpoint: its tensors under canonical names, and what is known about it."""
    path: str
    state_dict: Mapping                 # canonical name -> tensor, a usable classifier included
    config: dict
    tokenizer_vocab: Optional[Dict[str, int]]       # without the word for unknown ones
    tokenizer_vocab_size: Optional[int]
    tokenizer_signature: Optional[str]
    architectures: List[str]
    hidden_size: Optional[int]
    num_hidden_layers: Optional[int]
    # Filled in by load_model.
    folder: Optional[Path] = None
    raw_config: dict = field(default_factory=dict)       # config.json as it is on disk
    hf_config: Any = None
    layout: Optional[Layout] = None
    head: Optional[Head] = None
    no_head: str = ""                                    # why `head` is None: "it is ..."
    left_out: List[Tuple[str, str]] = field(default_factory=list)      # (tensor, why it is not used)
    missing: List[str] = field(default_factory=list)     # encoder tensors the architecture needs
    recorded_base: Optional[str] = None                  # the model it says it was fine-tuned from
    tokenizer_folder: Optional[Path] = None              # where its tokenizer is, if not in its own folder
    no_tokenizer: str = ""                               # why the one in its own folder cannot be read

    @property
    def fine_tuned(self) -> Optional[bool]:
        """Is it no pre-trained model any more? Then it has a trained classifier, usable or not, or it is a merge. None
        if nobody can tell: the classifier looks new, or there are tensors that MergeSE does not know."""
        if _read_json(self.folder / REPORT_FILE):
            return True
        if self.no_head in WITHOUT_HEAD:
            return False
        if self.no_head.startswith("it is an encoder"):
            return None
        return None if self.head and self.head.looks_new else True

    @property
    def origin(self) -> Optional[str]:
        """Which pre-trained model everything that is made from this one goes back to, as far as anybody knows. If
        nobody can tell whether it is fine-tuned, that is itself: the advice then says "if it is a pre-trained
        model"."""
        if self.fine_tuned is False:
            return label(self.path)
        return self.recorded_base or (None if self.fine_tuned else label(self.path))


def recorded_base(folder: Path) -> Optional[str]:
    """The model that a checkpoint was fine-tuned from, if any file next to it says so."""
    report = _read_json(folder / REPORT_FILE)
    if "recorded_base" in report or report.get("method") == "architecture":
        # The base of a merge can be a fine-tuned model itself, and that of a layer swap always is one.
        return label(origin) if isinstance(origin := report.get("recorded_base"), str) else None
    for name, key in ((REPORT_FILE, "base"), ("best_metrics.json", "model_name"),
                      ("clone_detection_config.json", "model_name")):
        value = _read_json(folder / name).get(key)
        if isinstance(value, str) and value.strip():
            return label(value.strip())
    # transformers 4 puts here what the model was last loaded from. That can also be a checkpoint of its own
    # training, or the model itself.
    origin = pretrained_id(_read_json(folder / "config.json").get("_name_or_path"))
    return origin if origin != label(folder) else None


def load_model(path: str, with_tokenizer: bool = True) -> LoadedModel:
    """Open a checkpoint folder or Hub id. Weights stay on disk until they are used."""
    path = str(path)            # scripts also give a Path
    folder = find_folder(path)
    try:
        return _open(path, folder, with_tokenizer)
    except UserError as e:
        aside = folder / EARLIER_MERGE
        found = f" The earlier merge that this folder held is in {aside}." * (aside / REPORT_FILE).is_file()
        raise UserError(f"{label(path)}: {e.message}{found}")


def downloaded(name: str) -> Optional[LoadedModel]:
    """The Hub model with this name, if an earlier download of it is here and can be opened. The name may come from the
    files of another model, so it is not taken for a folder: see find_tokenizer. Nobody asked for this model, so nothing
    is said about it."""
    ref, before = pretrained_id(name), logger.disabled
    logger.disabled = True
    try:
        return load_model(str(find_folder(ref, local=True)), with_tokenizer=False) if ref else None
    except Exception:           # broken links, closed files, odd settings: whatever it is, the merge does not need it
        return None
    finally:
        logger.disabled = before


# Settings of a tokenizer that hold words, never file names, whatever a file nearby may be called.
_WORDS = re.compile(r"\w+_tokens?|added_tokens_decoder|tokenizer_class|\w+_side|errors")


def _names_a_file(value: Any, folder: Path) -> bool:
    """Would a program that takes `value` for a file name find a file, or get out of the model's folder?"""
    if isinstance(value, (dict, list)):
        return any(_names_a_file(v, folder) for v in (value.values() if isinstance(value, dict) else value))
    if not isinstance(value, str):
        return False
    if ".." in re.split(r"[\\/]", value):
        return True
    try:
        places = [start / Path(value).expanduser() for start in (Path(), folder)]
        return any(p.exists() and not p.is_dir() for p in places)
    except (OSError, ValueError, RuntimeError):         # too long, for example: not a file name
        return False


# Entries of a config.json that say how a model was run or stored, not what it computes. MergeSE runs all models in the
# same way. For some of these entries, transformers refuses a model on this computer or downloads compiled code.
_HOW_IT_WAS_RUN = re.compile(r"_?(attn|experts)_implementation\w*|quantization_config|fusion_config|return_dict|"
                             r"output_attentions|output_hidden_states|torchscript|chunk_size_feed_forward|"
                             r"configuration_files")


def _what_it_computes(config: dict) -> dict:
    """A config.json without the entries that only say how the model was run or stored. A model can have parts with
    settings of their own."""
    return {key: _what_it_computes(value) if isinstance(value, dict) and "model_type" in value else value
            for key, value in config.items() if not _HOW_IT_WAS_RUN.fullmatch(key)}


@contextlib.contextmanager
def _clean_copy(folder: Path, *names: str) -> Iterator[Path]:
    """A copy of some files of a model, for transformers to open in place of the model's folder.

    Some settings name files, and transformers opens these wherever they are. A model can come from a
    stranger, and on a web server the file could belong to somebody else. Such settings are left out here.
    Models work without them: all files that count have fixed names. A file whose settings cannot be read
    is not passed on, but a UserError.
    """
    with tempfile.TemporaryDirectory(prefix="mergese-") as place:
        clean = Path(place)
        for name in names:
            if name in _VOCABULARY_FILES and (folder / name).is_file():
                shutil.copyfile(folder / name, clean / name)
            elif (folder / name).is_file():
                settings = left = _settings(folder / name)
                if name == "config.json":
                    left = _what_it_computes(settings)
                elif name != "added_tokens.json":           # that one is a list of words
                    left = {k: v for k, v in settings.items() if not k.endswith(("_file", "_files"))
                            and (_WORDS.fullmatch(k) or not _names_a_file(v, folder))}
                if len(left) < len(settings):
                    logger.debug(f"{folder / name}: ignoring {sorted(settings.keys() - left.keys())}")
                (clean / name).write_text(json.dumps(left), encoding="utf-8")
        yield clean


def _read_config(folder: Path) -> Tuple[dict, Any]:
    """config.json as it is on disk, and as an object of transformers."""
    transformers = _lazy_transformers()
    raw = _settings(folder / "config.json")
    kind = raw.get("model_type")
    if not kind:                # transformers would look for a hint in the name of the folder
        raise UserError("config.json does not say what kind of model this is: it has no model_type. The "
                        "config.json of the model it was fine-tuned from has one, such as roberta.")
    if kind not in transformers.CONFIG_MAPPING:
        raise UserError("config.json does not describe an architecture that transformers "
                        f"{transformers.__version__} knows (model_type: {kind}).")
    try:
        with _clean_copy(folder, "config.json") as clean:
            config = transformers.AutoConfig.from_pretrained(str(clean), trust_remote_code=False)
    except Exception as e:
        logger.debug(f"config of {folder} failed: {e!r}")
        if lacking(e):
            raise
        reason = " ".join(str(e).split())
        raise UserError("config.json has an entry that transformers cannot use: "
                        f"{reason[:200]}{'...' * (len(reason) > 200)}")
    config._name_or_path = str(folder)
    return raw, config


def _quantized(others: Iterable[str], full: Iterable[str], layout: Layout) -> bool:
    """Are weights of the encoder only there in a short form? Then the file holds whole numbers or numbers of 8 bits for
    them, and a scale. `full` are the names of all tensors in a usual format, `others` the rest.

    Each program that writes such files has names of its own for them, so none are listed here. But all begin with the
    name of the layer or of the weight."""
    wanted = {n.removesuffix(".weight") for n in layout.encoder}
    there = set(_normalize_layernorm_keys(dict.fromkeys(full)))
    for name in others:
        for end in re.finditer(r"[._]|$", name):
            start = name[:end.start()]
            if not there & {start, f"{start}.weight"} and any(ending in wanted for ending in _endings(start)):
                return True
    return False


def _choose_parts(name: str, stored: Places, layout: Layout, config, raw_config: dict, head_file: Optional[Path]
                  ) -> Tuple[Places, Optional[Head], str, List[Tuple[str, str]]]:
    """Decide which tensors of a checkpoint count, and say what is left out if that can change the scores.

    `stored` says where the tensors of the checkpoint are. Returns the same by canonical name, for those that count, and
    `head`, `no_head` and `left_out` of a LoadedModel."""
    # A separate classifier wins: it is what the fine-tune was trained and scored with.
    head, separate, no_head = _separate_head(head_file, config, raw_config) if head_file else (None, {}, "")
    beside = {n: f"{head_file}: {n}" for n in separate}
    tensors = _read_from({**stored, **{beside[n]: place for n, place in separate.items()}})
    full = [n for n, (file, _) in stored.items() if file.full[n]]
    if _quantized(stored.keys() - set(full), full, layout):
        raise UserError("the weights are quantized (8 bits or less for each number), and MergeSE needs the full ones. "
                        "Use the model as it was before that. After a training with QLoRA, load the base model without "
                        "load_in_4bit or load_in_8bit, merge the adapter into it and save the result.")
    of_a_loss = [n for n in full if _OF_A_LOSS.search(n) and len(tensors.shape(n)) < 2]
    parts = _parts([n for n in full if n not in of_a_loss], layout)
    if not parts.encoders:
        raise UserError("the weights do not belong to its config.json: none of the tensors has a name that a "
                        f"{config.model_type} model uses (the first one is {next(iter(stored), '-')}).")
    encoders, new = _which_count(parts.encoders, tensors)
    # Next to one that is just as config.json says, all others are something else: the teacher of a smaller model, say.
    fitting = [e for e in encoders if all(tensors.shape(s) == layout.encoder.get(n) for n, s in e.items())]
    misfits = [e for e in encoders if fitting and e not in fitting]
    several = fitting or encoders
    if len(several) > 1:
        raise UserError(f"the weights hold {len(several)} encoders, {_called(several)}, and nothing shows which of "
                        "them your training script uses. Keep only the tensors of that one.")
    encoder = several[0]
    surplus = [s for n, s in encoder.items() if n not in layout.encoder]
    encoder = {n: s for n, s in encoder.items() if n in layout.encoder}
    for n, s in encoder.items():
        if tensors.shape(s) != layout.encoder[n]:
            raise UserError(f"the weights do not fit its config.json: {n} has the shape {list(tensors.shape(s))}, "
                            f"but config.json asks for {list(layout.encoder[n])}.")

    # The classifier next to an encoder that is left out belongs to that one.
    theirs = [c for c in parts.classifiers if any(_shared_steps(c, e) > _shared_steps(c, encoder) for e in misfits)]
    ours = [c for c in parts.classifiers if c not in theirs]
    # A script can call its classifier by any name. If there is no trained one with a known name, its form shows it.
    if _in_another_form(parts.unknown, tensors, layout, config) and all(_never_trained(c, tensors) for c in ours):
        around = _module(parts.unknown).rpartition(".")[0]
        ours.append({n[len(around):].lstrip("."): n for n in parts.unknown})
        parts.unknown.clear()
    ours = [c for c in ours if not (head and _is_in(c, beside, tensors))]
    # Of two copies, keep the one with the names of this architecture, or else the one that has more.
    ours.sort(key=lambda c: ({n: tensors.shape(s) for n, s in c.items()} != layout.classifier, -len(c)))
    classifiers, new_too = _which_count(ours, tensors)
    sources = {n: stored[s] for n, s in encoder.items()}
    used = _called([encoder])
    if head_file:
        sources.update(separate)
        used += f" and {head_file.name}" * bool(head)
    else:
        head, no_head = _inner_head(encoder, classifiers, bool(new or new_too), parts.unknown, tensors, layout, config,
                                    raw_config)
        if head:
            used = _called([encoder], classifiers)
            sources.update({n: stored[s] for n, s in classifiers.pop().items()})

    left_out = [(s, "never trained") for names in (*new, *new_too) for s in names.values()]
    left_out += [(s, "part of a model that does not fit config.json") for names in (*misfits, *theirs)
                 for s in names.values()]
    left_out += [(s, f"the separate {head_file.name} is used instead" if head else no_head)
                 for names in classifiers for s in names.values()]
    left_out += [(s, f"not a tensor that MergeSE knows in a {config.model_type} model")
                 for s in (*surplus, *parts.unknown)]
    left_out += [*parts.no_use.items(), *((n, "only used in training") for n in of_a_loss)]
    left_out += [(s, "a fixed counter, not a trained weight") for s, (file, _) in stored.items() if not file.full[s]]

    # Nothing is said here about classifiers and unknown tensors if there is no head: people get to read `no_head`.
    if new or new_too:
        logger.warning(f"{name} also holds the tensors {_called(new, new_too)}, which were never trained (all their "
                       f"biases are still 0). MergeSE leaves them out and uses {used}.")
    if misfits:
        logger.warning(f"{name} also holds the tensors {_called(misfits, theirs)}, which do not fit its config.json. "
                       f"MergeSE leaves them out and uses {used}.")
    if head and classifiers:
        logger.warning(f"{name} also holds the classifier {_called([], classifiers)}. MergeSE leaves it out and uses "
                       f"{used}.")
    foreign = [*surplus, *(parts.unknown if head else [])]
    if foreign:
        logger.warning(f"{name} also holds tensors that its config.json has no place for: "
                       f"{_with_sizes(foreign, tensors)}. MergeSE leaves them out, so the results can differ from "
                       "those of the training script.")
    return sources, head, no_head, left_out


def _is_from_memory(name: str, layout: Layout) -> bool:
    """Is this what transformers calls a tensor in memory, and not in a file?"""
    known = (ending for ending in _endings(name) if ending in layout.encoder or ending in layout.in_memory)
    return next(known, None) in layout.in_memory


def _open(path: str, folder: Path, with_tokenizer: bool) -> LoadedModel:
    files = [_open_weights(p, label(path)) for p in _weight_files(folder)]
    if (folder / "adapter_config.json").is_file():      # with peft, transformers adds its changes to the weights
        logger.warning(f"{label(path)} also holds a LoRA adapter, which MergeSE does not use. If the weights do not "
                       "have its changes in them yet, merge it into the model first (in peft: merge_and_unload()).")
    raw_config, config = _read_config(folder)
    layout = _layout(config)
    places = {n: (file, n) for file in files for n in file.shapes}
    if any(_is_from_memory(n, layout) for n in places):         # saved with torch.save(model.state_dict()), say
        stored = _LoadedTensors(layout.as_stored({n: file.read(n) for n, (file, _) in places.items()}))
        places = {n: (stored, n) for n in stored.shapes}
    head_file = next((folder / n for n in (HEAD_FILE, OLD_HEAD_FILE) if (folder / n).is_file()), None)
    sources, head, no_head, left_out = _choose_parts(label(path), places, layout, config, raw_config, head_file)
    tok, no_tokenizer, _ = _own_tokenizer(folder) if with_tokenizer else _Tokenizer()
    vocab, size, signature = _tokenizer_info(tok)
    return LoadedModel(
        path=path,
        state_dict=_read_from(sources),
        config=config.to_dict(),
        tokenizer_vocab=vocab,
        tokenizer_vocab_size=size,
        tokenizer_signature=signature,
        architectures=config.architectures or [],
        hidden_size=getattr(config, "hidden_size", None),
        num_hidden_layers=getattr(config, "num_hidden_layers", None),
        folder=folder,
        raw_config=raw_config,
        hf_config=config,
        layout=layout,
        head=head,
        no_head=no_head,
        left_out=left_out,
        # The pooler is optional: only some classifiers use it, and those check for it themselves.
        missing=[n for n in layout.encoder if n not in sources and not n.startswith("pooler.")],
        recorded_base=recorded_base(folder),
        no_tokenizer=no_tokenizer,
    )


# ---------------------------------------------------------------------------
# Tokenizers
# ---------------------------------------------------------------------------

def has_vocabulary(folder: Path) -> bool:
    """Is there a tokenizer in this folder?"""
    return any((folder / name).is_file() for name in _VOCABULARY_FILES)


def _words(path: Path) -> List[str]:
    """The words in a vocabulary file. None for SentencePiece without its package: a model that also has a
    tokenizer.json works without it."""
    if path.suffix == ".model":
        if not _has_sentencepiece():
            return []
        from sentencepiece import SentencePieceProcessor
        pieces = SentencePieceProcessor(model_file=str(path))
        return [pieces.id_to_piece(i) for i in range(pieces.get_piece_size())]
    text = path.read_text(encoding="utf-8")
    if path.suffix != ".json":
        return text.splitlines()
    words = json.loads(text)
    if path.name == "tokenizer.json":
        words = words["model"]["vocab"]
    return [w if isinstance(w, str) else w[0] for w in words]       # some kinds list each word with a score


# What transformers can change in a tokenizer.json, and the setting next to it that says so.
_CHANGES = {"lowercase": "do_lower_case", "strip_accents": "strip_accents",
            "handle_chinese_chars": "tokenize_chinese_chars", "add_prefix_space": "add_prefix_space"}

# Tokenizers that treat capital letters, accents, blanks, numbers or other scripts differently read this differently.
_LINE = 'int addTwo(int a_1)  {\n\tprintf("Größe %d 大\\n", x != 1024);  // TODO\n}'


def _reads_as_saved(tok, path: Path) -> bool:
    """Does a tokenizer read code as its tokenizer.json says? transformers 5 takes the words from there, but in most
    cases it prepares and splits code as other models of the same architecture do."""
    from tokenizers import Tokenizer
    used, settings = tok.backend_tokenizer, _read_json(path.with_name("tokenizer_config.json"))
    before, kind = re.match(rb'(?s)(.*?)"model"\s*:\s*{\s*(?:"type"\s*:\s*"(\w+)")?', path.read_bytes()).groups()
    if kind and kind.decode() != type(used.model).__name__:
        return False
    without_words = Tokenizer.from_str(
        before.decode() + '"model": {"type": "WordLevel", "vocab": {}, "unk_token": ""}}')

    def state(part) -> dict:
        return json.loads(part.__getstate__()) if part else {}

    def same(name: str) -> bool:
        wanted = {k: settings.get(_CHANGES.get(k), v) for k, v in state(getattr(without_words, name)).items()}
        return wanted == state(getattr(used, name))

    # Most tokenizers show here that they are the same, without the time it takes to read all words. In a file that has
    # its entries in another order, there is nothing to compare here.
    if same("normalizer") and same("pre_tokenizer"):
        return True
    whole = Tokenizer.from_file(str(path))
    whole.no_padding()
    whole.no_truncation()
    return whole.encode(_LINE, add_special_tokens=False).ids == tok(_LINE, add_special_tokens=False)["input_ids"]


def _not_from(folder: Path, tok) -> str:
    """How a tokenizer shows that it was not read from the files in this folder, as a sentence. "" if it was.

    transformers 5 opens the files that most models of an architecture have. If a folder has others, it makes up a
    tokenizer from a few special tokens, and then reads any code as nothing."""
    if all(name in _RULES for name in _VOCABULARY_FILES if (folder / name).is_file()):
        return "None of its files lists its words."
    if (folder / "tokenizer.json").is_file() and getattr(tok, "backend_tokenizer", None):
        if not _reads_as_saved(tok, folder / "tokenizer.json"):
            return "transformers does not read code in the way that its tokenizer.json says."
    if len(tok) - len(tok.added_tokens_decoder) > 1000:     # never made up, and to compare them all takes time
        return ""
    known = tok.get_vocab()
    for name in _VOCABULARY_FILES:
        words = _words(folder / name) if name not in _RULES and (folder / name).is_file() else []
        if 2 * sum(w in known for w in words) < len(words):
            return f"{name} holds {len(words)} words, and hardly any of them were read."
    return ""


def _write_settings(path: Path, settings: dict) -> None:
    path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def _plain_tokens(folder: Path) -> None:
    """Write special tokens in lists as plain text. Older versions of transformers saved each with its settings, such as
    whether it takes the blanks before it. Version 5 does not open that, and CodeT5's own files are of this kind."""
    for name in ("special_tokens_map.json", "tokenizer_config.json"):
        settings = _read_json(folder / name)
        plain = {k: [t["content"] if isinstance(t, dict) and "content" in t else t for t in v] if isinstance(v, list)
                 else v for k, v in settings.items()}
        if plain != settings:
            _write_settings(folder / name, plain)


def _without_places(folder: Path) -> None:
    """Take out where a tokenizer was on the computer that saved it. Versions of transformers before 4.27 wrote that
    down, and with it who trained the model. Later ones leave it out, too."""
    path = folder / "tokenizer_config.json"
    settings = _read_json(path)
    kept = {k: v for k, v in settings.items() if k not in ("name_or_path", "special_tokens_map_file", "tokenizer_file")}
    if kept != settings:
        _write_settings(path, kept)


def _as_saved(folder: Path) -> None:
    """Have tokenizer.json used just as it is, whatever kind the models of this architecture have in most cases."""
    if (folder / "tokenizer.json").is_file():
        inputs = ["input_ids", "attention_mask"]
        if _read_json(folder / "config.json").get("type_vocab_size", 0) > 1:
            inputs.append("token_type_ids")
        settings = {"model_input_names": inputs, **_read_json(folder / "tokenizer_config.json"),
                    "tokenizer_class": "PreTrainedTokenizerFast"}
        _write_settings(folder / "tokenizer_config.json", settings)


class _Tokenizer(NamedTuple):
    """What came of opening a tokenizer."""
    tok: Any = None
    problem: str = ""                                   # why it cannot be read; empty if there is none
    changes: Tuple[Callable[[Path], None], ...] = ()    # to its files, without which transformers does not open them


def _opened(clean: Path, name: str, changes: Sequence[Callable[[Path], None]]) -> Tuple[Any, str]:
    """(the tokenizer in a clean copy of the files of `name`, how it shows that it is not the right one)."""
    for change in changes:
        change(clean)
    transformers = _lazy_transformers()
    try:
        tok = transformers.AutoTokenizer.from_pretrained(str(clean), trust_remote_code=False)
        return tok, _not_from(clean, tok)
    except Exception as e:
        logger.debug(f"tokenizer of {name} failed: {e!r}")
        if lacking(e):
            raise
        reason = " ".join(str(e).replace(str(clean), name).split()).rstrip(".")
        return None, (f"transformers {transformers.__version__} says: "
                      f"{reason[:200]}{'...' if len(reason) > 200 else '.'}")


def _own_tokenizer(folder: Path) -> _Tokenizer:
    """The tokenizer stored in a model folder."""
    if not has_vocabulary(folder):
        return _Tokenizer()
    problem = ""
    for changes in ((), (_plain_tokens,), (_plain_tokens, _as_saved)):
        try:
            with _clean_copy(folder, "config.json", *TOKENIZER_FILES) as clean:
                tok, found = _opened(clean, short_names([str(folder)])[0], changes)
        except UserError as e:              # about a file of settings
            return _Tokenizer(None, e.message.rstrip("."))
        if not found:
            return _Tokenizer(tok, "", changes)
        problem = problem or found
    return _Tokenizer(None, _why_unreadable(folder, problem) or
                      f"{problem} The files may be incomplete, or belong to another model")


def _why_unreadable(folder: Path, problem: str) -> str:
    """What is wrong with the files of a tokenizer that cannot be read, and what to do; empty if that is not known."""
    there = [n for n in _VOCABULARY_FILES if (folder / n).is_file()]
    parts = [] if "tokenizer.json" in there else there          # tokenizer.json is complete by itself
    copy_it = "copy it from the model it was fine-tuned from"
    install = "pip install --upgrade sentencepiece protobuf" * any(n.endswith(".model") for n in parts)
    if install and not _has_sentencepiece():
        return f"it needs two more Python packages: {install}"
    half = {"vocab.json", "merges.txt"} - set(parts)
    if len(half) == 1:
        return f"{half.pop()} is missing: {copy_it}"
    for name in there:
        try:
            _words(folder / name)
        except Exception as e:
            return _unreadable(folder / name, e).message.rstrip(".")
    if install and "tiktoken" in problem:       # transformers 5 then asks for this package, which would not help
        return f"the installed versions of sentencepiece and protobuf do not fit together: {install}"
    if parts and not (folder / "tokenizer_config.json").is_file():
        return f"tokenizer_config.json is missing, which says how to read {' and '.join(parts)}: {copy_it}"
    saved = str(_read_json(folder / "config.json").get("transformers_version"))
    installed = _lazy_transformers().__version__
    if [int(n) for n in re.findall(r"\d+", saved)[:2]] > [int(n) for n in re.findall(r"\d+", installed)[:2]]:
        return (f"the model was saved with transformers {saved}, and only {installed} is installed: "
                "pip install --upgrade transformers tokenizers")
    return ""


def _has_sentencepiece() -> bool:
    """Are the two packages there with which transformers reads the vocabulary files of SentencePiece?"""
    try:
        import google.protobuf  # noqa: F401
        import sentencepiece  # noqa: F401
    except ImportError:
        return False
    return True


def _without_unknown(vocab: Mapping, tok) -> Dict[str, int]:
    """The words of a tokenizer and their numbers, without the word for unknown ones. The files of CodeGPT name one that
    their vocabulary does not hold. transformers then gives it the next free number, which the model does not know."""
    unknown = tok.unk_token             # transformers works it out anew each time, which takes long for 50,000 words
    return {word: number for word, number in vocab.items() if word != unknown}


def _tokenizer_info(tok) -> Tuple[Optional[Dict[str, int]], Optional[int], Optional[str]]:
    """(vocabulary, its size, signature). Two tokenizers with one signature read code the same way."""
    if tok is None:
        return None, None, None
    vocab = tok.get_vocab()
    # Next to the vocabulary, a piece of code shows differences in splitting, casing and special tokens.
    sample = tok("int addTwo(int a) {\n\treturn a + 2; // Größe\n}", "x_y = foo(1)")["input_ids"]
    text = json.dumps([sorted(vocab.items(), key=lambda kv: kv[1]), sample])
    return _without_unknown(vocab, tok), len(vocab), hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def tokenizer_problem(model: LoadedModel) -> str:
    """Why no tokenizer can be read from a model's folder, as the start of a sentence."""
    if model.no_tokenizer:
        return f"The tokenizer of {label(model.path)} cannot be read ({model.no_tokenizer})"
    return f"{label(model.path)} has no tokenizer"


def find_tokenizer(model: LoadedModel, local: bool = False) -> Tuple[Any, str]:
    """(a model's tokenizer or None, what to know about it). Only its own or that of its recorded base will do:
    any other tokenizer runs without an error and quietly ruins every score. With `local`, nothing is downloaded.

    The base has to be a Hub id. A folder named inside a model could be anything, see _clean_copy."""
    tok, model.no_tokenizer, _ = _own_tokenizer(model.tokenizer_folder or model.folder)
    if tok is not None:
        return tok, ""
    problem, base = tokenizer_problem(model), pretrained_id(model.recorded_base)
    if base is None:
        return None, f"{problem}."
    why = ""
    try:
        folder = find_folder(base, weights=False, local=local)
        tok, why, _ = _own_tokenizer(folder)
    except UserError as e:
        logger.debug(f"no tokenizer from the recorded base: {e.message}")
    except OSError as e:            # closed files, in a download cache that several people use
        why = str(system_problem(e)).rstrip(".")
    if tok is None:
        return None, (f"{problem}, and that of {base}, the model it was made from, cannot be read either"
                      f"{f' ({why})' * bool(why)}.")
    model.tokenizer_folder = folder
    return tok, f"{problem}, so the one of {base} is used, the model it was made from."


def same_tokenizer(model: LoadedModel, other: LoadedModel) -> Optional[bool]:
    """Does a model split code into the same tokens as another one? None if nobody can tell.

    A model without tokenizer files learned with those of the model it was made from, if it says which one that is.
    Comparing folders on this computer is not worth a download, so that one has to be here as well."""
    signature, origin = model.tokenizer_signature, model.recorded_base
    if signature is None and origin and not has_vocabulary(model.folder):
        if same_model(origin, other.path):
            return True
        if other.tokenizer_signature:
            signature = _tokenizer_info(find_tokenizer(model, local=True)[0])[2]
        if signature is None and other.recorded_base and same_model(origin, other.recorded_base):
            return True
    return signature == other.tokenizer_signature if signature and other.tokenizer_signature else None


def load_tokenizer(model: LoadedModel):
    """The tokenizer to read code with, or a UserError if a model has none that fits."""
    tok, note = find_tokenizer(model)
    if tok is None:
        if not note.endswith(")."):         # a reason in brackets already says what to do
            note += (" Copy the tokenizer files of the model it was fine-tuned from into its folder: all that it has "
                     "of tokenizer_config.json, special_tokens_map.json, added_tokens.json, tokenizer.json, "
                     "vocab.json, merges.txt, vocab.txt, bpe.codes and *.model.")
        raise UserError(note)
    if note:
        logger.warning(note)
    name = label(model.path)
    vocab_size = model.config.get("vocab_size")
    last_id = max(_without_unknown(tok.get_vocab(), tok).values())
    if vocab_size and last_id >= vocab_size:
        raise UserError(f"The tokenizer of {name} does not belong to it: it numbers its words up to "
                        f"{last_id}, but the model only knows {vocab_size} words. Use the tokenizer files it "
                        "was trained with.")
    padding = padding_to_name(model, tok)
    if padding is not None:
        tok.pad_token = padding
    if tok.pad_token_id is None:
        number = getattr(model.hf_config, "pad_token_id", None)
        if number is not None:
            raise UserError(f"{name} was trained with a padding token (number {number}) that its tokenizer does not "
                            "know. Copy the tokenizer files that were saved after the training into its folder. If "
                            "there are none, add this token to the tokenizer as your training script does, and save "
                            "the tokenizer there.")
        raise UserError(f"The tokenizer of {name} has no padding token, so examples of different lengths "
                        "cannot be read together. Set pad_token_id in its config.json to the number of "
                        "the one it was trained with.")
    return tok


def _word(vocab: Mapping, number: Optional[int]) -> Optional[str]:
    return next((word for word, n in vocab.items() if n == number), None)


def padding_to_name(model: LoadedModel, tok) -> Optional[str]:
    """The padding token that a model was trained with, if its tokenizer has to be told to use it: that of GPT-2 names
    none, and some name another one than the config. None if there is nothing to do."""
    number = getattr(model.hf_config, "pad_token_id", None)
    if tok.pad_token_id is not None and (tok.pad_token_id == number or not model.layout.looks_for_padding):
        return None
    return _word(tok.get_vocab(), number)


def settle_padding(base: LoadedModel, models: Sequence[LoadedModel]) -> str:
    """Settle what a merged model pads with, if its base does not say so, as GPT-2 does not: the token that the
    fine-tuned models were trained with. If they do not agree, or the base has no such special token, it is one of the
    base's own. Returns what to say about it."""
    if getattr(base.hf_config, "pad_token_id", None) is not None:
        return ""
    trained = [(m, n) for m in models if (n := getattr(m.hf_config, "pad_token_id", None)) is not None]
    numbers = list(dict.fromkeys(n for _, n in trained))
    inside = range(base.config.get("vocab_size") or 0)
    tok = _own_tokenizer(base.tokenizer_folder or base.folder).tok
    words, special, added, own = {}, inside, [], []
    if tok is not None:
        words, special, added = tok.get_vocab(), tok.added_tokens_decoder, tok("")["input_ids"]
        # Not one that the tokenizer adds to every row: a classifier can have learned to read just that.
        own = [n for n in (tok.pad_token_id, tok.eos_token_id, *tok.all_special_ids) if n not in added]
    wanted = [n for n in [*(numbers if len(numbers) == 1 else []), *own] if n in special]
    chosen = next((n for n in [*wanted, *numbers] if n in inside), None)
    if chosen is None:
        return ""
    base.raw_config["pad_token_id"] = base.hf_config.pad_token_id = chosen
    # The classifier reads the last token before the padding: another one, if the tokenizer ends each row with a token
    # that only some of the models take for padding.
    if len(numbers) < 2 or not set(numbers) & set(added):
        return ""
    users: Dict[str, List[str]] = {}
    for m, n in trained:
        word = _word(m.tokenizer_vocab or {}, n) or _word(words, n) or f"number {n}"
        users.setdefault(word, []).append(label(m.path))
    each = " and ".join(f"{word} ({_first_few(who)})" for word, who in users.items())
    return (f"The fine-tuned models were trained with different padding tokens: {each}. So their classifiers learned "
            f"to read different tokens. The merged model uses {_word(words, chosen) or f'number {chosen}'}. Check its "
            "scores.")


# ---------------------------------------------------------------------------
# Running a classifier
# ---------------------------------------------------------------------------

def _from_state(cls: Any, config, state: Dict[str, "torch.Tensor"], name: str, missing: Sequence[str] = ()):
    """Build a transformers model from tensors, and insist that every tensor it needs was there. `missing` are those
    that are known to be missing."""
    if not missing:
        model, info = cls.from_pretrained(None, config=config, state_dict=state, output_loading_info=True)
        counters = {n for n, t in model.state_dict().items() if not t.is_floating_point()}      # which it makes itself
        missing = sorted(n for n in info["missing_keys"] if not n.startswith("pooler.") and n not in counters)
    if missing:
        raise UserError(f"{name} is incomplete. It lacks {_first_few(missing)}, so its results would be random.")
    return model.float()


def _takes(model, name: str) -> bool:
    """Is this an input of a transformers model? Newer versions take any other, too, and ignore it."""
    return name in inspect.signature(model.forward).parameters


def inputs_of(model: LoadedModel, head: Optional[Head], tokenizer) -> List[str]:
    """What a model with this classifier is given to read, which is what they were trained with.

    Many tokenizers make token types for any model. Some models do not take them, and to those that know only one type
    they say nothing.
    """
    inputs = ["input_ids", "attention_mask"]        # separate classifiers are trained with no others
    if (head is not None and head.kind == "model" and "token_type_ids" in tokenizer.model_input_names
            and _takes(model.layout.full_class, "token_type_ids")
            and getattr(model.hf_config, "type_vocab_size", 2) > 1):
        inputs.append("token_type_ids")
    return inputs


def _runnable(inner, classifier=None, end: Optional[int] = None):
    """Wrap a transformers model so that it takes token ids and returns one plain tensor: class scores,
    or hidden states for a model without a classifier.

    `end` is the token that ends a text, for the classifiers of T5 and BART, which read the last one. Their own
    forward() refuses rows that do not have equally many, and an exported one mixes them up. Code can have more
    of them than others: "</s>" is also an HTML tag.
    """
    torch = _lazy_torch()
    takes_mask = _takes(inner, "attention_mask")        # FNet does not

    class Runnable(torch.nn.Module):        # type: ignore[name-defined]
        def __init__(self):
            super().__init__()
            self.model = inner
            self.classifier = classifier

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            inputs = {"input_ids": input_ids, "return_dict": False}
            if takes_mask:
                inputs["attention_mask"] = attention_mask
            if token_type_ids is not None:
                inputs["token_type_ids"] = token_type_ids
            if end is None:
                out = self.model(**inputs)[0]
                return out if self.classifier is None else self.classifier(out[:, 0])
            if hasattr(self.model, "_shift_right"):     # T5. BART gives its decoder the text by itself.
                inputs["decoder_input_ids"] = self.model._shift_right(input_ids)
            out = self.model.base_model(**inputs)[0]
            places = torch.arange(input_ids.shape[1], device=input_ids.device)
            last = ((input_ids == end) * places).argmax(dim=1)
            return self.model.classification_head(
                out.gather(1, last[:, None, None].expand(-1, 1, out.shape[-1]))[:, 0])

    return Runnable().eval()


def _max_tokens(module) -> Optional[int]:
    """The longest input a model can read, or None if it has no table of positions."""
    torch = _lazy_torch()
    for name, table in module.named_modules():
        if isinstance(table, torch.nn.Embedding) and re.search(r"position|wpe", name):
            # RoBERTa starts counting after the padding id: its 514 positions hold 512 tokens.
            unused = table.padding_idx + 1 if table.padding_idx is not None else getattr(table, "offset", 0)
            return table.num_embeddings - unused
    return None


def padding_side(model: LoadedModel, head: Optional[Head]) -> str:
    """Classifiers read the first token or look for the last real one, and positions count from the start. Padding there
    would change the score of a row with the length of its neighbours. XLNet's reads whatever comes last."""
    reads_last = model.hf_config.model_type == "xlnet" and head is not None and head.kind == "model"
    return "left" if reads_last else "right"


class Runner:
    """A model that is ready to run: code in, one score per class out.

    Without a trained classifier it returns the encoder's hidden states instead, which only an export
    has a use for. Everything that needs scores calls `check_classifier` first.
    """

    def __init__(self, model: LoadedModel, head_from: Optional[LoadedModel] = None):
        source = head_from or model
        self.model, self.lender = model, head_from
        self.head = source.head
        self.tokenizer = load_tokenizer(model)
        self.inputs = inputs_of(model, self.head, self.tokenizer)
        self.tokenizer.padding_side = padding_side(model, self.head)
        self._end = None        # the token that the classifier reads, if it looks for one
        self._prefix = "model."
        self._changed: Dict[str, "torch.Tensor"] = {}
        self.module = self._load()
        self.max_tokens = _max_tokens(self.module)
        self.device = "cpu"

    def _load(self):
        """The model with its weights, or with those that swap() has put in their place."""
        model, source = self.model, self.lender or self.model
        torch, layout, name = _lazy_torch(), model.layout, label(model.path)
        encoder = {n: self._changed[n] if n in self._changed else model.state_dict[n]
                   for n in layout.encoder if n in model.state_dict}
        trained = {n: source.state_dict[n] for n in self.head.shapes} if self.head else {}
        # transformers gives up on tensors that it cannot put together, before it says what is missing.
        missing = model.missing if layout.in_memory else ()
        if self.head is None or self.head.kind == "file":
            if layout.reader_class is not layout.encoder_class:
                encoder = {n: t for n, t in encoder.items() if not n.startswith("decoder.")}
            inner = _from_state(layout.reader_class, model.hf_config, encoder, name, missing)
            linear = None
            if self.head:
                linear = torch.nn.Linear(source.hf_config.hidden_size, self.head.num_labels, dtype=torch.float32)
                linear.load_state_dict({n: trained[f"classifier.{n}"].float() for n in ("weight", "bias")})
            return _runnable(inner, linear)

        config = copy.deepcopy(source.hf_config)
        for key in _VOCABULARY_KEYS:
            with contextlib.suppress(AttributeError, NotImplementedError):      # the latter: XLNet has no limit
                setattr(config, key, getattr(model.hf_config, key))
        if getattr(config, "pad_token_id", None) is None or layout.looks_for_padding:
            config.pad_token_id = self.tokenizer.pad_token_id
        for n in layout.in_full:
            # BERT's classifier reads the pooler. If the encoder has none, both are borrowed.
            if n.startswith("pooler.") and n not in encoder and n in source.state_dict:
                encoder[n] = source.state_dict[n]
        state = {layout.prefix + n: t for n, t in encoder.items() if n in layout.in_full}
        inner = _from_state(layout.full_class, config, {**state, **trained}, name, missing)
        if config.is_encoder_decoder and hasattr(inner, "classification_head"):
            self._end = config.eos_token_id
        self._prefix = f"model.{inner.base_model_prefix}."
        return _runnable(inner, end=self._end)

    def to(self, device: str) -> "Runner":
        self.device = device
        self.module.to(device)
        return self

    def encode(self, texts: Sequence[Tuple[str, ...]], max_length: int) -> Dict[str, "torch.Tensor"]:
        """Tokenise a batch of (code,) or (code1, code2) rows."""
        enc = self.tokenizer(*map(list, zip(*texts)), truncation=True, max_length=max_length, padding=True,
                             return_attention_mask=True, return_tensors="pt")
        return {n: enc[n] for n in self.inputs}

    def lengths(self, texts: Sequence[Tuple[str, ...]]) -> List[int]:
        """How many tokens each row has before anything is cut off."""
        # Without verbose=False, it says that long ones lead to errors. We cut them.
        return [len(ids) for ids in self.tokenizer(*map(list, zip(*texts)), verbose=False)["input_ids"]]

    def run(self, batch: Dict[str, "torch.Tensor"]) -> "torch.Tensor":
        if self._end is not None and not (batch["input_ids"] == self._end).any(dim=1).all():
            raise UserError(f"The classifier of {label(self.model.path)} reads the token that ends a text, and its "
                            "tokenizer does not add one. Use the tokenizer files it was trained with.")
        with _lazy_torch().no_grad():
            return self.module(**{n: t.to(self.device) for n, t in batch.items()})

    def predict(self, batch: Dict[str, "torch.Tensor"]) -> List[int]:
        """The number of the class with the highest score, for each row."""
        logits = self.run(batch)
        self.check(logits)
        best, order = logits.argmax(dim=-1).tolist(), self.head.order
        return [order[i] for i in best] if order else best

    def check(self, results: "torch.Tensor") -> None:
        """Refuse a model that computes no numbers."""
        if not results.isfinite().all():
            raise UserError(f"{label(self.model.path)} gives {'scores' if self.head else 'values'} that are not "
                            "numbers (NaN), so its weights are broken. Train or merge it again.")

    def swap(self, tensors: Mapping) -> None:
        """Put other encoder weights in place (canonical names)."""
        new = {self._prefix + n: t for n, t in tensors.items()}
        if self.model.layout.in_memory:         # a tensor of a file can be a part of one in the model
            self._changed.update(tensors)
            new = {n: p.data for n, p in self._load().named_parameters()}
        # Replaced, not overwritten: the model shares its memory with the tensors it was built from.
        for name, p in self.module.named_parameters():
            if name in new:
                p.data = new[name].to(self.device).float()


def check_classifier(model: LoadedModel, head_from: Optional[LoadedModel] = None) -> Head:
    """The trained classifier that gives a model's scores: its own, or that of `head_from`. Refuses a model
    without one: transformers would add a random one, and its scores mean nothing."""
    name = label(model.path)
    if head_from is not None:
        other = label(head_from.path)
        if head_from.head is None:
            raise UserError(f"{other} has no trained classifier that MergeSE can use: {head_from.no_head}.")
        problem = why_not_mergeable(model, head_from)
        if problem:
            raise UserError(f"The classifier of {other} does not fit {name}: {problem}.")
    elif model.head is None:
        why = f"{name} has no trained classifier that MergeSE can use: {model.no_head}."
        raise UserError(why if model.no_head not in WITHOUT_HEAD else
                        f"{why} If it was merged from models that have a classifier, score it with that of one of them "
                        "(on the command line: --head-from <that model>).")
    source = head_from or model
    if not chooses_one_class(source):
        outputs = source.head.num_labels
        why = (f"it has {outputs} output{'s' * (outputs != 1)}" if outputs < 2 else
               f'its config.json says "problem_type": "{source.config["problem_type"]}"')
        raise UserError(f"{label(source.path)} does not choose one class per example ({why}), and MergeSE only scores "
                        "models that do.")
    return source.head


def warn_of_doubts(*models: LoadedModel) -> None:
    """Say why the scores of these models' classifiers can be wrong, if there are signs of it. This is for those that
    are about to be used: nobody has to know it of the base of a merge."""
    for m in models:
        for doubt in m.head.doubts if m.head else ():
            logger.warning(f"{label(m.path)}: {doubt}")


def chooses_one_class(model: LoadedModel) -> bool:
    """Is the class with the highest output the answer of a model with a classifier? One with a single output
    gives a number or, after a sigmoid, a probability."""
    return model.head.num_labels > 1 \
        and model.config.get("problem_type") not in ("regression", "multi_label_classification")


def scoring_problem(model: LoadedModel) -> Optional[str]:
    """Why a model cannot be scored, even with a borrowed classifier if it has none itself. None if it can."""
    try:
        load_tokenizer(model)
        if model.head is not None:
            check_classifier(model)
    except UserError as e:
        return e.message[0].upper() + e.message[1:]
    return None


# ---------------------------------------------------------------------------
# Do two models fit together?
# ---------------------------------------------------------------------------

def why_not_mergeable(a: LoadedModel, b: LoadedModel) -> Optional[str]:
    """Why the tensors of two models do not line up, or None if they do."""
    for key, what in (("model_type", "architecture"), ("num_hidden_layers", "number of layers"),
                      ("hidden_size", "hidden size"), ("num_attention_heads", "number of attention heads"),
                      ("intermediate_size", "feed-forward size")):
        # Asked of the config object, which also knows the names that other architectures use for these.
        x, y = (getattr(m.hf_config, key, None) for m in (a, b))
        if x != y:
            return f"they have a different {what} ({label(a.path)}: {x}, {label(b.path)}: {y})"
    return None


# ---------------------------------------------------------------------------
# Writing a model folder
# ---------------------------------------------------------------------------

def _write_safetensors(path: Path, tensors: Mapping[str, "torch.Tensor"], **notes: str) -> None:
    """Write a file with these tensors and notes. The same content always gives the same file, so checksums can be
    compared. save_file alone puts the notes into another order each time."""
    from safetensors.torch import save_file
    notes = {"format": "pt", **notes}           # transformers looks for "format" before it opens a file
    path.touch()
    rights = path.stat().st_mode                # what any new file gets here
    save_file(_separate(tensors), str(path), metadata=notes)
    with path.open("r+b") as f:
        size = int.from_bytes(f.read(8), "little")
        header = {**json.loads(f.read(size)), "__metadata__": notes}
        f.seek(8)
        f.write(json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode().ljust(size))
    with contextlib.suppress(OSError):          # not every file system lets people change them
        path.chmod(rights)                      # since version 0.8, save_file lets nobody else read the file


def save_model(folder: Path, tensors: Mapping, like: LoadedModel, base: LoadedModel,
               made_from: Optional[str] = None, dropout: Optional[float] = None) -> None:
    """Write `tensors` (canonical names) as a model folder laid out like `like`: the base, or a fine-tune whose
    classifier is among the tensors. Only safetensors are written."""
    folder.mkdir(parents=True, exist_ok=True)
    layout, head = like.layout, like.head
    full = head is not None and head.kind == "model"
    if full:
        weights = {layout.prefix + n: t for n, t in tensors.items() if n in layout.in_full}
        weights.update({n: tensors[n] for n in head.shapes})
        needed = {layout.prefix + n for n in layout.in_full} | set(head.shapes)
    else:
        weights = {n: t for n, t in tensors.items() if n in layout.encoder}
        needed = {n for n in layout.encoder if not n.startswith("pooler.")}
    absent = sorted(needed - set(weights))
    if absent:
        raise UserError(f"The merged model would be incomplete: neither {label(base.path)} nor the "
                        f"fine-tuned models have {', '.join(absent[:3])}{', ...' * (len(absent) > 3)}. Check "
                        "that the base is complete.")

    save_settings(folder, like, base, made_from)
    _write_safetensors(folder / "model.safetensors", weights)
    if head is not None and head.kind == "file":
        _write_safetensors(folder / HEAD_FILE, {n: tensors[f"classifier.{n}"] for n in ("weight", "bias")},
                           num_labels=str(head.num_labels), dropout=str(head.dropout if dropout is None else dropout))


def save_settings(folder: Path, like: LoadedModel, base: LoadedModel, made_from: Optional[str] = None) -> None:
    """Write what goes with the weights of a model that is laid out like `like`: its config.json, and the tokenizer that
    the base uses, with its settings."""
    layout, full = like.layout, like.head is not None and like.head.kind == "model"
    config = _what_it_computes(like.raw_config)
    for key in (*_VOCABULARY_KEYS, "dtype", "torch_dtype"):
        config.pop(key, None)
        if key in base.raw_config:
            config[key] = base.raw_config[key]
    config["architectures"] = [(layout.full_class if full else layout.encoder_class).__name__]
    config.pop("_name_or_path", None)
    if origin := pretrained_id(made_from):      # a path would mean nothing to others, and tell them too much
        config["_name_or_path"] = origin
    (folder / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # The files themselves are copied: saved again, a tokenizer may no longer open in older versions.
    source = base.tokenizer_folder or base.folder
    for name in TOKENIZER_FILES:
        if (source / name).is_file():
            shutil.copyfile(source / name, folder / name)
    _without_places(folder)
    tok, _, changes = _own_tokenizer(source)
    for change in changes:
        change(folder)
    if tok is None:
        return
    settings, side = folder / "tokenizer_config.json", padding_side(like, like.head)
    if tok.padding_side != side:
        _write_settings(settings, {**_read_json(settings), "padding_side": side})
    padding = padding_to_name(base, tok)
    # An ordinary word is not named there: from then on, "!" would be cut out of "!=".
    if padding and tok.convert_tokens_to_ids(padding) in tok.added_tokens_decoder:
        for path in (settings, folder / "special_tokens_map.json"):
            if path.is_file() or path == settings:
                _write_settings(path, {**_read_json(path), "pad_token": padding})


def _separate(tensors: Mapping[str, "torch.Tensor"]) -> Dict[str, "torch.Tensor"]:
    """safetensors refuses tensors that share memory, as tied weights from a .bin file do."""
    seen = set()
    out = {}
    for name, t in tensors.items():
        t = t.contiguous()
        start = t.untyped_storage().data_ptr()
        out[name] = t.clone() if start in seen else t
        seen.add(start)
    return out
