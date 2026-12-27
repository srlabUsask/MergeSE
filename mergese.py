"""
MergeSE - Model Merging for Software Engineering
=================================================

A general-purpose CLI for merging fine-tuned HuggingFace encoder
checkpoints across the full spectrum of SE classification tasks:

    * Code clone detection             (BigCloneBench, CLCDSA, GPTCloneBench, POJ-104)
    * Vulnerability detection          (Devign, ReVeal, Big-Vul, D2A, Draper)
    * Defect / bug prediction          (Defects4J, PROMISE, CodeXGLUE-Defect)
    * Code-smell detection             (MLCQ, Qualitas)
    * Commit classification            (CommitSuite, Levin and Yehudai)
    * Code-review acceptability        (CodeReview)
    * Comment-code consistency         (JITDATA, CCIBench)
    * Exception-type prediction        (CuBERT)
    * Type inference (closed-set)      (Typilus, Type4Py, ManyTypes4Py)
    * Any custom binary / multi-class CSV

The merging itself is fully task-agnostic - it only sees tensors, so models
trained on *different* SE tasks can be merged provided they share an
architecture. When all models have the same kind of trained classifier, the
classifiers are merged with the same method; otherwise only the encoder is
merged, and the report says so and why.

Implements:
    * TIES-Merging (Yadav et al., NeurIPS 2023)
    * DARE-TIES   (Yu et al., ICML 2024 + TIES)
    * WUDI-Merging (Cheng et al., ICML 2025)
    * PCB-Merging (Du et al., NeurIPS 2024)
    * Simple task-vector averaging
    * Layer swaps, kept if they score better on labelled examples

Commands
--------
    mergese tasks     List supported SE tasks and benchmarks
    mergese inspect   Analyse checkpoint compatibility
    mergese merge     Merge checkpoints with one of these methods
    mergese evaluate  Score a model on labelled examples
    mergese export    Export a model (HF / ONNX / TorchScript)

Code
----
    mergese.py         the merging algorithms and the commands
    mergese_models.py  opening, running and writing model folders
    mergese_data.py    reading test data: CSV files, samples, datasets on Hugging Face
    mergese_tasks.py   the list of tasks and how each one is scored

Tool artifact for the ASE 2026 Tool-Track submission:
    "MergeSE: Post-hoc Model Merging for Software Engineering Tasks
     Without Retraining"

Built on the model-merging methodology of our research-track submission:
    "A Unified Model for Cross-Domain Clone Detection via Model Merging"

Palash R. Roy, Banani Roy, Chanchal K. Roy, Kevin A. Schneider
University of Saskatchewan
"""

from __future__ import annotations

import atexit
import codecs
import errno
import hashlib
import io
import itertools
import json
import logging
import math
import os
import re
import shlex
import shutil
import signal
import struct
import sys
import tempfile
import threading
import time
import traceback
import warnings
import zipfile
from contextlib import contextmanager, suppress
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence,
                    TextIO, Tuple, Union)

# Type-checker-only import so string annotations like `"torch.Tensor"` resolve
# for ruff / pyright / mypy without triggering the torch import at startup
# (actual torch use is still gated through `_lazy_torch()` inside each merge
# function). Without this, F821 flagged every annotated signature as an
# undefined-name false positive and we had to disable F821 globally - which
# in turn let a real bug slip through (`_REGISTRY` undefined in cmd_merge).
if TYPE_CHECKING:  # pragma: no cover
    import torch  # noqa: F401

import click

from mergese_data import ClassNames, Examples, from_address, real_names
from mergese_models import (
    EARLIER_MERGE,
    HEAD_FILE,
    REPORT_FILE,
    WITHOUT_HEAD,
    Head,
    Layout,
    LazyTensors,
    LoadedModel,
    Runner,
    _canonical_names,
    _first_few,
    _lazy_torch,
    _lazy_transformers,
    _own_tokenizer,
    _read_json,
    _takes,
    _tokenizer_info,
    check_classifier,
    chooses_one_class,
    downloaded,
    find_tokenizer,
    hub_id,
    hub_versions,
    inputs_of,
    known_to_torch,
    label,
    load_model,
    openable,
    padding_side,
    padding_to_name,
    pretrained_id,
    same_model,
    same_tokenizer,
    save_model,
    save_settings,
    scoring_problem,
    settle_padding,
    shape_of,
    short_names,
    tokenizer_problem,
    warn_of_doubts,
    why_not_mergeable,
)
from mergese_tasks import (
    UserError,
    all_tasks,
    get as get_task,
    lacking,
    names as task_names,
    pick_metric,
    system_problem,
)

__version__ = "2.1.0"

# ---------------------------------------------------------------------------
# Talking to the person who runs this
# ---------------------------------------------------------------------------

class _PlainLines(logging.Handler):
    """Log records as plain lines; warnings start with `Warning: `."""

    def emit(self, record: logging.LogRecord) -> None:
        prefix = "Warning: " if record.levelno >= logging.WARNING else ""
        print(prefix + record.getMessage(), file=sys.stderr, flush=True)


logger = logging.getLogger("mergese")
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(_PlainLines())


@contextmanager
def _noted_warnings():
    """Yield a list that collects every warning given in the meantime, for the report. A script may merge in several
    threads. Then the warnings of the others are not for this report."""
    texts: List[str] = []
    here = threading.get_ident()
    handler = logging.Handler(level=logging.WARNING)
    handler.addFilter(lambda record: record.thread == here)
    handler.emit = lambda record: texts.append(record.getMessage())     # type: ignore[method-assign]
    logger.addHandler(handler)
    try:
        yield texts
    finally:
        logger.removeHandler(handler)


@contextmanager
def _progress(what: str):
    """Yield `update(done, total)`: a bar in a terminal, whole `[progress] {...}` lines anywhere else."""
    if sys.stdout.isatty():
        from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
        with Progress(SpinnerColumn(), TextColumn("{task.description}"), BarColumn(),
                      TextColumn("{task.percentage:>3.0f}%"), TimeElapsedColumn(), transient=True) as bar:
            task = bar.add_task(what, total=None)
            yield lambda done, total: bar.update(task, completed=done, total=total)
        return
    shown = -1.0

    def update(done: int, total: int) -> None:
        nonlocal shown
        now = time.monotonic()
        if done >= total or now - shown >= 1.0:
            shown = now
            click.echo("[progress] " + json.dumps({"done": done, "total": total, "label": what}))
    yield update


def _print_table(title: str, columns: Sequence[str], rows: Iterable[Sequence[object]],
                 right: Sequence[int] = (), whole: Sequence[int] = ()) -> None:
    """Print a table that fits in 110 columns. Without `columns` it is a list of names and values.

    `right` and `whole` are the numbers of columns that are aligned to the right, or never broken."""
    from rich import box
    from rich.console import Console
    from rich.table import Table
    console = Console(highlight=False, markup=False, emoji=False)
    console.width = min(console.width, 110) if sys.stdout.isatty() else 110
    table = Table(box=box.SIMPLE_HEAD if columns else box.SIMPLE, show_header=bool(columns), pad_edge=False)
    for i, name in enumerate(columns or ("", "")):
        table.add_column(name, justify="right" if i in right else "left", overflow="fold", no_wrap=i in whole)
    for row in rows:
        table.add_row(*(str(cell) for cell in row))
    click.echo(title)
    console.print(table)


def _report(kind: str, started: float, notes: List[str], **content: Any) -> Dict[str, Any]:
    return {"schema": 1, "kind": kind, "mergese_version": __version__,
            "elapsed_sec": round(time.time() - started, 3), "warnings": notes, **content}


def _as_json(report: Dict[str, Any]) -> str:
    """The text of a report. A row of whole numbers stays on one line: the confusion matrix of 1,000 classes takes 3 MB
    like that, and would take 11 MB with one number on each line."""
    return re.sub(r"\[\n[-\d\s,]+\]", lambda row: f"[{' '.join(row[0][1:-1].split())}]", json.dumps(report, indent=2))


# The system has no room for what is to be written: a full disk, a used-up quota, or a limit for the size of files.
_NO_ROOM = (errno.ENOSPC, errno.EDQUOT, errno.EFBIG)


def _write_json(path: Path, report: Dict[str, Any]) -> None:
    """Write a report. If there is no room for all of it, an earlier one stays as it was.

    A finished file is not put in its place, because links, rights and programs that have it open stay with the old one.
    """
    text = _as_json(report) + "\n"
    if path.is_file() or not path.exists():             # not a pipe or a device
        try:
            with tempfile.TemporaryFile("w", dir=path.resolve().parent) as trial:
                trial.write(text)
        except OSError as e:                            # some folders take no other file, but this one can be written
            if e.errno in _NO_ROOM:
                raise
    path.write_text(text, encoding="utf-8")


def _own_files(folder: Path) -> List[Path]:
    """The files of a model folder that MergeSE wrote. Hidden ones, such as a .git folder, are not its own."""
    return [p for p in sorted(folder.iterdir()) if p.is_file() and not p.name.startswith(".")]


def _list_files(files: Sequence[Path]) -> Dict[str, Any]:
    """The part of a report that lists the files it is about."""
    listed = [{"name": p.name, "size": p.stat().st_size, "sha256": _checksum(p)} for p in files]
    return {"files": listed, "size": sum(f["size"] for f in listed)}


def _checksum(file: Path) -> str:
    """As `sha256sum` prints it."""
    digest = hashlib.sha256()
    with file.open("rb") as f:
        while part := f.read(1 << 20):
            digest.update(part)
    return digest.hexdigest()


def _megabytes(size: int) -> str:
    return f"{size / 1e6:.1f} MB"


# ---------------------------------------------------------------------------
# Task vectors and how they compare
# ---------------------------------------------------------------------------

def _compute_task_vector(
    model_sd: Mapping,
    base_sd: Mapping,
    shared_keys: Iterable[str],
) -> LazyTensors:
    """Δ = θ_model - θ_base over the shared keys with matching shape, computed when asked for."""
    names = [k for k in shared_keys if shape_of(model_sd, k) == shape_of(base_sd, k)]
    return LazyTensors(names, read=lambda k: model_sd[k].float() - base_sd[k].float(),
                       shape=lambda k: shape_of(base_sd, k))


def _compare(pairs: Iterable[Tuple["torch.Tensor", "torch.Tensor"]]) -> Dict[str, Any]:
    """How alike two task vectors are, given one pair of tensors at a time."""
    dot = squares_a = squares_b = 0.0
    same = both = count = 0
    for a, b in pairs:
        a, b = a.flatten().double(), b.flatten().double()
        product = a * b
        dot += float(product.sum())
        squares_a += float(a @ a)
        squares_b += float(b @ b)
        same += int((product > 0).sum())
        both += int((product != 0).sum())
        count += a.numel()
    length = math.sqrt(squares_a) * math.sqrt(squares_b)
    return {
        "cosine": max(-1.0, min(1.0, dot / length)) if length else 0.0,
        "sign_agreement": same / both if both else 0.0,
        "norm_a": math.sqrt(squares_a),
        "norm_b": math.sqrt(squares_b),
        "shared_params": count,
    }


# ---------------------------------------------------------------------------
# Merging core
# ---------------------------------------------------------------------------
#
# Every method works on one tensor at a time: it asks each task vector for that
# tensor, merges, and moves on. Memory then holds the result and the tensors in
# hand, not every model, which is what lets a small server merge large ones.

def _shares(weights: Sequence[float]) -> List[float]:
    """Weights as shares that sum to 1. They say how much each model counts, so only ratios matter."""
    bad = [w for w in weights if not math.isfinite(w)]
    if bad:
        raise UserError(f"--weights must all be finite numbers; got {bad[0]}.")
    if any(w < 0 for w in weights):
        raise UserError(f"--weights cannot be negative; got {min(weights):g}. To leave a model out, do not "
                        "list it.")
    top = max(weights)
    if top <= 0:
        raise UserError("--weights are all 0, so no model would count. Give at least one a weight above 0.")
    relative = [w / top for w in weights]       # the sum of very large weights would be infinite
    return [r / sum(relative) for r in relative]


def _all_delta_keys(deltas: Sequence[Mapping]) -> List[str]:
    """Union of parameter names across every delta, preserving the order each
    name first appears. The per-model deltas are filtered to shape-matching
    keys by `_compute_task_vector`, so when the inputs disagree on embedding
    size or vocab (e.g. CodeBERT 50265 vs UniXcoder 51416) their keysets will
    differ. The merge drivers must walk the union, not whichever model happens
    to be at index 0, otherwise a key missing from `deltas[0]` is silently
    dropped from the merge."""
    return list(dict.fromkeys(k for d in deltas for k in d))


def _merge_each(
    base_sd: Mapping,
    task_vectors: Sequence[Mapping],
    merge_one: Callable[[str, List[Optional["torch.Tensor"]]], "torch.Tensor"],
    progress_cb=None,
) -> Dict[str, "torch.Tensor"]:
    """base + merged delta for every tensor, in the base's dtype.

    `merge_one` gets a tensor's name and its delta from each model, None where a model has none.
    Tensors that no model changed stay as they are in the base.
    """
    names = _all_delta_keys(task_vectors)
    merged = {}
    for i, name in enumerate(names):
        delta = merge_one(name, [tv.get(name) for tv in task_vectors])
        base = base_sd[name]
        merged[name] = (base + delta).to(base.dtype)
        if progress_cb is not None:
            progress_cb(i + 1, len(names))
    return {k: merged[k] if k in merged else base_sd[k] for k in base_sd}


def _weighted_sum(deltas: Sequence[Optional["torch.Tensor"]], shares: Sequence[float]) -> "torch.Tensor":
    """Σ w_k Δ_k; a model without this tensor counts as one that did not change it."""
    torch = _lazy_torch()
    total = torch.zeros_like(next(d for d in deltas if d is not None))
    for w, d in zip(shares, deltas, strict=True):
        if d is not None:
            total += w * d
    return total


def _trim_by_percentile(delta: Mapping, percentile: float) -> Tuple[Dict[str, "torch.Tensor"], float]:
    """Zero-out values whose |x| is below the per-tensor p-th percentile."""
    import numpy as np
    trimmed: Dict[str, "torch.Tensor"] = {}
    total = 0
    zeroed = 0
    q = max(0.0, min(1.0, percentile / 100.0))
    for name, t in delta.items():
        n = t.numel()
        total += n
        if n == 0 or q == 0:
            trimmed[name] = t
            continue
        # The k-th smallest magnitude; everything up to it goes, so roughly q·n elements are removed.
        # numpy finds it several times faster than torch.kthvalue, and without a table of indices.
        k = max(1, int(round(q * n)))
        magnitude = t.abs()
        mask = magnitude > float(np.partition(magnitude.flatten().numpy(), k - 1)[k - 1])
        trimmed[name] = t * mask
        zeroed += int((magnitude > 0).sum()) - int(mask.sum())      # DARE has set some to zero before
    return trimmed, (zeroed / total) if total else 0.0


def _dare_drop(delta: Mapping, drop_rate: float, generator: "torch.Generator") -> LazyTensors:
    """Bernoulli(1-p) mask + rescale by 1/(1-p).

    All masks are drawn here, model by model, so that a seed always means the
    same merge. The deltas themselves are still only computed when asked for.
    """
    torch = _lazy_torch()
    keep = 1.0 - drop_rate
    if keep <= 0:
        raise UserError("--drop-rate must be at least 0 and below 1.")
    masks = {name: torch.bernoulli(torch.full(shape_of(delta, name), keep, dtype=torch.float32),
                                   generator=generator).bool() for name in delta}
    return LazyTensors(delta, read=lambda name: (delta[name] * masks[name]) / keep,
                       shape=lambda name: tuple(masks[name].shape))


def _elect_sign(deltas: Sequence[Mapping], weights: Sequence[float]) -> Dict[str, "torch.Tensor"]:
    """Per-parameter majority sign, weighted by magnitude * lambda_k.

    Models whose delta is missing a given param (because the corresponding
    tensor had a different shape than the base, and so was filtered out of
    that model's task vector) do not contribute to the sign election for
    that param; they're treated as a zero vote, which is identical to not
    including that model for that tensor at all.
    """
    return {name: _weighted_sum([d.get(name) for d in deltas], weights).sign()
            for name in _all_delta_keys(deltas)}


def _merge_with_signs(
    deltas: Sequence[Mapping],
    weights: Sequence[float],
    elected: Mapping,
) -> Tuple[Dict[str, "torch.Tensor"], int, int]:
    """Average the entries whose sign was elected: Σ w·Δ / Σ w over the models that agree.

    As with `_elect_sign`, a model missing a given param contributes nothing
    to that param's merged value - its weight is just excluded from the
    denominator for that tensor. Also returns how many non-zero entries lost
    the election, and how many there were.
    """
    torch = _lazy_torch()
    merged: Dict[str, Any] = {}
    conflicts = 0
    total = 0
    for name, sign in elected.items():
        value = torch.zeros_like(sign)
        weight = torch.zeros_like(sign)
        for w, d in zip(weights, deltas, strict=True):
            t = d.get(name)
            if t is None:
                continue
            agree = (t.sign() == sign) & (sign != 0)
            value += w * t * agree
            weight += w * agree
            conflicts += int(((t != 0) & (sign != 0) & ~agree).sum())
            total += int((t != 0).sum())
        merged[name] = torch.where(weight > 0, value / weight, torch.zeros_like(value))
    return merged, conflicts, total


def ties_merge(
    base_sd: Mapping,
    task_vectors: Sequence[Mapping],
    weights: Sequence[float],
    trim_percentile: float,
    progress_cb=None,
) -> Tuple[Dict[str, "torch.Tensor"], dict]:
    """TIES: trim -> elect sign -> sign-consistent merge -> add to base."""
    # Relative to the largest one, so that equal weights are exactly 1 and add no rounding.
    top = max(_shares(weights))
    relative = [w / top for w in _shares(weights)]
    zeroed = [0.0] * len(task_vectors)
    entries = [0] * len(task_vectors)
    conflicts = total = 0

    def merge_one(name, deltas):
        nonlocal conflicts, total
        trimmed = []
        for k, d in enumerate(deltas):
            kept, frac = _trim_by_percentile({} if d is None else {name: d}, trim_percentile)
            trimmed.append(kept)
            if d is not None:
                zeroed[k] += frac * d.numel()
                entries[k] += d.numel()
        merged, lost, counted = _merge_with_signs(trimmed, relative, _elect_sign(trimmed, relative))
        conflicts += lost
        total += counted
        return merged[name]

    merged_sd = _merge_each(base_sd, task_vectors, merge_one, progress_cb)
    fractions = [z / n if n else 0.0 for z, n in zip(zeroed, entries)]
    return merged_sd, {
        "method": "ties",
        "trim_percentile": trim_percentile,
        "trimmed_fraction": sum(fractions) / max(len(fractions), 1),
        "sign_conflict_fraction": conflicts / total if total else 0.0,
    }


def dare_ties_merge(
    base_sd: Mapping,
    task_vectors: Sequence[Mapping],
    weights: Sequence[float],
    trim_percentile: float,
    drop_rate: float,
    seed: int,
    progress_cb=None,
) -> Tuple[Dict[str, "torch.Tensor"], dict]:
    """DARE-TIES: random drop + rescale, then TIES."""
    gen = _lazy_torch().Generator(device="cpu")
    gen.manual_seed(seed)
    dared = [_dare_drop(tv, drop_rate, gen) for tv in task_vectors]
    merged_sd, stats = ties_merge(base_sd, dared, weights, trim_percentile, progress_cb)
    stats["method"] = "dare-ties"
    stats["drop_rate"] = drop_rate
    stats["seed"] = seed
    return merged_sd, stats


def average_merge(
    base_sd: Mapping,
    task_vectors: Sequence[Mapping],
    weights: Sequence[float],
    progress_cb=None,
) -> Tuple[Dict[str, "torch.Tensor"], dict]:
    """Plain task-vector averaging.

    Walks the union of keys across all task vectors; a model missing a given
    tensor (because its shape differs from the base) contributes nothing to
    that tensor's merged delta.
    """
    shares = _shares(weights)
    merged_sd = _merge_each(base_sd, task_vectors, lambda name, deltas: _weighted_sum(deltas, shares),
                            progress_cb)
    return merged_sd, {"method": "average", "weights": shares}


# ---------------------------------------------------------------------------
# WUDI merging (Cheng et al., ICML 2025)
# ---------------------------------------------------------------------------

WUDI_DEFAULT_STEPS = 300
WUDI_DEFAULT_LR = 1e-5

# WUDI's interference-minimisation objective is defined over linear layers. A model says which ones they are
# (`Layout.linear`). For plain dictionaries of tensors there are only the names to go by, and these hints
# mark the matrices that are something else.
_WUDI_NON_LINEAR_HINTS = (
    "embedding",
    "embeddings",
    "LayerNorm",
    "layer_norm",
    "ln_",
    "norm.",
    "position_ids",
)


def _is_linear_weight(name: str, tensor: "torch.Tensor") -> bool:
    """Does a tensor look like the weight matrix of a linear layer, going by its name and shape?"""
    if not name.endswith(".weight"):
        return False
    if tensor.ndim != 2:
        return False
    return not any(hint in name for hint in _WUDI_NON_LINEAR_HINTS)


def _wudi_optimize_layer(
    task_deltas: Sequence["torch.Tensor"],
    weights: Sequence[float],
    num_steps: int,
    lr: float,
    device: "torch.device",
) -> "torch.Tensor":
    """Minimise cross-task interference for one linear layer.

    For task deltas τ₁...τ_K, the merged delta τ̂ is optimised so that the
    projection of each residual (τ̂ - τ_k) onto τ_k's row space is small,
    normalised by ‖τ_k‖²_F to balance tasks of different magnitudes::

        loss = Σ_k w_k ‖(τ̂ - τ_k) τ_kᵀ‖² / ‖τ_k‖²

    τ̂ is initialised at the weighted task-vector sum and refined with Adam. No
    task data is required.
    """
    torch = _lazy_torch()
    taus = [t.to(device=device, dtype=torch.float32) for t in task_deltas]
    # The gradient, 2 Σ_k w_k/‖τ_k‖² (τ̂ - τ_k) τ_kᵀτ_k, is τ̂·gram - target with two matrices that stay
    # the same in every step. Working them out once is up to twenty times faster than autograd.
    gram: Any = 0.0
    target: Any = 0.0
    for w, tau in zip(weights, taus, strict=True):
        own = tau.T @ tau * (2 * float(w) / tau.pow(2).sum().clamp(min=1e-12))
        gram = gram + own
        target = target + tau @ own

    merged = _weighted_sum(taus, weights).requires_grad_(True)
    optimizer = torch.optim.Adam([merged], lr=lr)
    for _ in range(num_steps):
        with torch.no_grad():
            merged.grad = torch.addmm(target, merged, gram, beta=-1)
        optimizer.step()
    return merged.detach().to(device="cpu", dtype=task_deltas[0].dtype)


def wudi_merge(
    base_sd: Mapping,
    task_vectors: Sequence[Mapping],
    weights: Sequence[float],
    num_steps: int = WUDI_DEFAULT_STEPS,
    lr: float = WUDI_DEFAULT_LR,
    device: Optional[str] = None,
    progress_cb=None,
    linear: Optional[Mapping[str, bool]] = None,
) -> Tuple[Dict[str, "torch.Tensor"], dict]:
    """WUDI-Merging: interference-free merging of linear layers.

    Each linear-layer task delta is refined to minimise cross-task
    interference; non-linear tensors (embeddings, LayerNorm, biases) are merged
    by weighted averaging. The result is added to the base state dict. Requires
    no training data or held-out validation set.

    `linear` holds the names of the linear layers' weights, and for each whether
    it is stored as [inputs, outputs] and not, as usual, the other way round.
    Without it, the names and shapes of the tensors have to do.
    """
    torch = _lazy_torch()
    dev = torch.device(_pick_device(device))
    shares = _shares(weights)
    n_linear = 0
    n_averaged = 0

    def merge_one(name, deltas):
        nonlocal n_linear, n_averaged
        reference = next(d for d in deltas if d is not None)
        if _is_linear_weight(name, reference) if linear is None else name in linear:
            n_linear += 1
            full = [torch.zeros_like(reference) if d is None else d for d in deltas]
            if linear and linear[name]:         # interference is about what a layer reads, so about its inputs
                return _wudi_optimize_layer([d.T for d in full], shares, num_steps, lr, dev).T
            return _wudi_optimize_layer(full, shares, num_steps, lr, dev)
        n_averaged += 1
        return _weighted_sum(deltas, shares)

    merged_sd = _merge_each(base_sd, task_vectors, merge_one, progress_cb)
    return merged_sd, {
        "method": "wudi",
        "num_steps": int(num_steps),
        "lr": float(lr),
        "device": str(dev),
        "wudi_linear_layers": n_linear,
        "averaged_layers": n_averaged,
        "weights": shares,
    }


# ---------------------------------------------------------------------------
# PCB merging (Du et al., NeurIPS 2024)
# ---------------------------------------------------------------------------

PCB_DEFAULT_RATIO = 0.1
PCB_DEFAULT_LAMBDA = 1.0
PCB_SCOPES = ("global", "tensor")
_PCB_SLICE = 4_000_000      # positions scored at a time; an embedding table has ten times as many


def _pcb_ranges(deltas: Sequence["torch.Tensor"]) -> Tuple["torch.Tensor", ...]:
    """What scoring needs to know about each task's whole update: the smallest and largest squared
    value, and the root mean square. One row per task."""
    torch = _lazy_torch()
    rows = []
    for d in deltas:
        flat = d.float().reshape(1, -1)
        squares = flat.pow(2)
        rows.append((squares.amin(dim=1, keepdim=True), squares.amax(dim=1, keepdim=True),
                     flat.norm(dim=1, keepdim=True).clamp(min=1e-12) / math.sqrt(max(flat.shape[1], 1))))
    return tuple(torch.cat(column) for column in zip(*rows))


def _pcb_scores(deltas: Sequence["torch.Tensor"], ranges=None) -> "torch.Tensor":
    """Parameter-competition scores for one parameter tensor.

    Returns a ``[K, *shape]`` tensor holding, for every task k and every
    parameter position i, the balancing score PCB_{k,i} = intra_{k,i} · inter_{k,i}:

    * **intra-balancing** (self-awareness) - how significant position i is
      *within* task k's own update. Squared magnitudes are min-max normalised
      per task and pushed through ``exp(K · ·)`` so a task's dominant
      parameters separate sharply from its background noise.
    * **inter-balancing** (cross-task awareness) - ``tanh(τ̃_k ⊙ Σ_j τ̃_j)``
      over RMS-normalised task vectors. This is positive where task k pulls in
      the same direction as the consensus of all tasks and negative where it
      fights it, so competing parameters are penalised rather than averaged
      away. RMS normalisation makes the term invariant to per-task update
      scale, which matters when checkpoints are fine-tuned for different
      numbers of steps.

    `ranges` are the `_pcb_ranges` of the whole tensor when `deltas` hold only a slice of it.
    """
    torch = _lazy_torch()
    stack = torch.stack([d.float() for d in deltas])       # [K, *shape]
    k = stack.shape[0]
    flat = stack.reshape(k, -1)                            # [K, D]
    lowest, highest, rms = ranges or _pcb_ranges(deltas)

    # --- intra-balancing (self-awareness) ---
    intra = torch.exp(k * ((flat.pow(2) - lowest) / (highest - lowest).clamp(min=1e-12)))

    # --- inter-balancing (cross-task awareness) ---
    unit = flat / rms
    inter = torch.tanh(unit * unit.sum(dim=0, keepdim=True))

    return (intra * inter).reshape(stack.shape)


def _pcb_threshold(scores, ratio: float) -> Optional[float]:
    """Score cutoff that keeps the top `ratio` fraction of entries, or None to keep every entry.

    `scores` is a tensor, or a function that yields the scores part by part. Three base-size models
    have 375 million of them, so they are counted rather than sorted. Two passes find the cutoff
    exactly: float32 values sort like integers once the sign is folded in, so the first pass counts
    them by their upper 16 bits, and the second by the lower 16 bits of those near the cutoff.
    """
    if ratio >= 1.0:
        return None
    torch = _lazy_torch()
    parts = scores if callable(scores) else lambda: [scores]
    upper = 0
    rank = 0                    # the cutoff is the rank-th smallest score
    for first in (True, False):
        counts = torch.zeros(1 << 16, dtype=torch.int64)
        for part in parts():
            bits = part.flatten().view(torch.int32)
            order = bits ^ ((bits >> 31) & 0x7FFFFFFF)
            digits = (order >> 16) + 0x8000
            if not first:
                digits = order[digits == upper] & 0xFFFF
            counts += torch.bincount(digits, minlength=1 << 16)
        below = counts.cumsum(0)
        if first:
            n = int(below[-1])
            rank = n - max(1, int(math.ceil(ratio * n)))
            if rank < 1:
                return None
        digit = int(torch.searchsorted(below, rank))
        if first:
            upper = digit
            rank -= int(below[digit] - counts[digit])
    order = ((upper - 0x8000) << 16) | digit
    return struct.unpack("f", struct.pack("i", order if order >= 0 else order ^ 0x7FFFFFFF))[0]


def pcb_merge(
    base_sd: Mapping,
    task_vectors: Sequence[Mapping],
    weights: Sequence[float],
    ratio: float = PCB_DEFAULT_RATIO,
    lam: float = PCB_DEFAULT_LAMBDA,
    scope: str = "global",
    progress_cb=None,
) -> Tuple[Dict[str, "torch.Tensor"], dict]:
    """PCB-Merging: parameter competition balancing.

    Scores every (task, parameter) pair by combining intra-task significance
    with cross-task competition (see :func:`_pcb_scores`), drops all but the
    top `ratio` fraction of scores, and combines the survivors as a
    score-weighted average::

        τ̂_i = Σ_k w_k · s_{k,i} · τ_{k,i} / Σ_k w_k · s_{k,i}
        θ    = θ_base + λ · τ̂

    `scope` controls where the drop threshold is computed. ``"global"``
    ranks scores across the entire task vector at once, matching the paper's
    formulation, which flattens the model into a single vector. ``"tensor"``
    applies the ratio per parameter tensor; it stops one large tensor
    (typically the embedding table) from consuming the whole budget, at the
    cost of departing from the paper. Like the other methods here, PCB needs
    no task data and no gradient steps.
    """
    torch = _lazy_torch()
    if not 0.0 < ratio <= 1.0:
        raise UserError("--pcb-ratio must be above 0 and at most 1.")
    if scope not in PCB_SCOPES:
        raise UserError(f"--pcb-scope must be one of {', '.join(PCB_SCOPES)}.")
    shares = _shares(weights)
    # The scores compare the models with each other. One with the weight 0 must have no say in that.
    task_vectors = [tv for tv, share in zip(task_vectors, shares, strict=True) if share]
    names = _all_delta_keys(task_vectors)
    steps = len(names) * (1 if ratio >= 1.0 else 3)        # two passes find the threshold, one merges
    done = 0
    kept = 0
    scored = 0

    def slices(deltas):
        """Yield the deltas and the scores of one tensor, [K, positions] each, a slice at a time."""
        nonlocal done
        reference = next(d for d in deltas if d is not None)
        flats = [(torch.zeros_like(reference) if d is None else d).flatten() for d in deltas]
        ranges = _pcb_ranges(flats)
        for start in range(0, max(reference.numel(), 1), _PCB_SLICE):
            part = [f[start:start + _PCB_SLICE] for f in flats]
            yield torch.stack(part), _pcb_scores(part, ranges)
        done += 1
        if progress_cb is not None:
            progress_cb(done, steps)

    def threshold(tensors: Callable[[], Iterable]) -> Optional[float]:
        return _pcb_threshold(lambda: (score for deltas in tensors() for _, score in slices(deltas)), ratio)

    everywhere = None
    if scope == "global":
        everywhere = threshold(lambda: ([tv.get(name) for tv in task_vectors] for name in names))

    def merge_one(name, deltas):
        nonlocal kept, scored
        thr = everywhere if scope == "global" else threshold(lambda: [deltas])
        reference = next(d for d in deltas if d is not None)
        wcol = torch.tensor([share for share in shares if share], dtype=torch.float32).reshape(-1, 1)
        merged = []
        for stack, score in slices(deltas):
            # Negative scores mark parameters that fight the cross-task consensus;
            # they never survive the drop, and clamping keeps the weighted average
            # below from being pulled around by a negative coefficient.
            keep_mask = torch.ones_like(score, dtype=torch.bool) if thr is None else score > thr
            coeff = score.clamp(min=0.0) * keep_mask * wcol
            kept += int(keep_mask.sum())
            scored += score.numel()
            den = coeff.sum(dim=0)
            # Positions where every task was dropped fall back to no update, which
            # is what leaving the base weight untouched means.
            merged.append(torch.where(den > 0, (coeff * stack).sum(dim=0) / den.clamp(min=1e-12),
                                      torch.zeros_like(den)))
        return lam * torch.cat(merged).reshape(reference.shape).to(reference.dtype)

    merged_sd = _merge_each(base_sd, task_vectors, merge_one)
    if progress_cb is not None and done < steps:        # one pass was enough for some threshold
        progress_cb(steps, steps)
    return merged_sd, {
        "method": "pcb",
        "pcb_ratio": float(ratio),
        "pcb_lambda": float(lam),
        "pcb_scope": scope,
        "kept_fraction": kept / scored if scored else 0.0,
        "weights": shares,
    }


# ---------------------------------------------------------------------------
# Architecture merging - greedy layer stitching (data-driven)
# ---------------------------------------------------------------------------
#
# Unlike the closed-form methods above (TIES / DARE / WUDI / PCB / average), the
# architecture merger needs a tiny held-out slice of validation data to score
# candidate layer swaps. Hill-climb from the base: for each encoder layer in
# turn, try replacing that layer's weights with every specialist's version,
# measure the metric on the eval slice, and keep whichever swap (if any)
# improves it. The MergeSE paper (Roy et al., 2026) calls this greedy layer
# stitching.
#
# This is INTENTIONALLY the greedy baseline. The RL / Pareto layers from the
# authors' separate research track belong in their own PR when that paper is
# in the open.


def _encoder_layer_prefixes(sd_keys: Iterable[str]) -> Tuple[str, int]:
    """Introspect a state dict and return (prefix, num_layers) for the encoder.

    Handles the two common HF layouts: a bare encoder (keys like
    `encoder.layer.0.*`) and a classification-head wrapper (keys like
    `bert.encoder.layer.0.*` / `roberta.encoder.layer.0.*`). Raises if neither
    layout is detectable - the caller should fall back to refusing the merge.
    """
    layer_idx_re = re.compile(r"^(.*encoder\.layer\.)(\d+)\.")
    seen: Dict[str, int] = {}
    for k in sd_keys:
        m = layer_idx_re.match(k)
        if m:
            pfx, idx = m.group(1), int(m.group(2))
            seen[pfx] = max(seen.get(pfx, -1), idx)
    if not seen:
        raise ValueError(
            "could not locate encoder.layer.N.* keys in the state dict - "
            "the architecture merger only supports BERT/RoBERTa-style encoders."
        )
    # Pick the prefix with the most layers (handles sidecar heads with their
    # own tiny "classifier.layer.*" false positives, if any ever appear).
    pfx, max_idx = max(seen.items(), key=lambda kv: kv[1])
    return pfx, max_idx + 1


def architecture_greedy_merge(
    base_sd: Mapping,
    specialist_sds: Sequence[Mapping],
    eval_fn,
    num_layers: Optional[int] = None,
    layer_prefix: Optional[str] = None,
    progress_cb=None,
) -> Tuple[Dict[str, "torch.Tensor"], dict]:
    """Greedy hill-climbing architecture merge.

    `eval_fn(state_dict) -> float`: higher is better. Caller supplies this
    closure so the merge driver stays math-only and the heavy "build a model,
    run inference, compute metric" machinery lives next to the evaluate CLI.

    Starts from the base's state dict, scores it once, then walks encoder
    layers in order: for each layer index L, tries every specialist in turn
    and keeps each swap that strictly improves the score so far. If no swap
    helps, the base's layer wins. Returns the merged state dict + stats showing
    which specialist won each layer and the final score.
    """
    if not specialist_sds:
        raise UserError("An architecture merge needs at least one model besides the base.")
    if layer_prefix is None or num_layers is None:
        layer_prefix, detected = _encoder_layer_prefixes(base_sd.keys())
        num_layers = num_layers or detected
    torch = _lazy_torch()

    merged_sd = {k: base_sd[k] for k in base_sd}
    base_score = float(eval_fn(merged_sd))
    best_score = base_score
    winners: List[int] = []  # -1 for "base kept"
    swap_scores: List[float] = []
    tried = 0

    for layer_idx in range(num_layers):
        pfx = f"{layer_prefix}{layer_idx}."
        layer_keys = [k for k in merged_sd if k.startswith(pfx)]
        chosen = -1
        for spec_idx, spec_sd in enumerate(specialist_sds):
            # This specialist's version of the layer, where shapes match. Without a real difference
            # (the base is often listed as a specialist too) the score is known already.
            swap = {k: spec_sd[k] for k in layer_keys
                    if k in spec_sd and shape_of(spec_sd, k) == tuple(merged_sd[k].shape)}
            if any(not torch.equal(v, merged_sd[k]) for k, v in swap.items()):
                trial = {**merged_sd, **swap}
                trial_score = float(eval_fn(trial))
                tried += 1
                if trial_score > best_score:
                    best_score = trial_score
                    merged_sd = trial
                    chosen = spec_idx
            if progress_cb is not None:
                progress_cb(layer_idx * len(specialist_sds) + spec_idx + 1, num_layers * len(specialist_sds))
        winners.append(chosen)
        swap_scores.append(best_score)

    stats = {
        "method": "architecture",
        "base_score": base_score,
        "final_score": best_score,
        "improvement": best_score - base_score,
        "num_layers": num_layers,
        "layer_prefix": layer_prefix,
        "layer_winners": winners,                     # -1 = base kept
        "layer_scores_after_each_step": swap_scores,  # cumulative best
        "num_specialists": len(specialist_sds),
        "swaps_tried": tried,                         # identical layers are not tried
    }
    return merged_sd, stats


def _build_architecture_eval_fn(
    base_path,
    resolved_eval_csv: str,
    limit: int,
    batch_size: int,
    max_length: int,
    device: Optional[str],
    task: str,
):
    """Return `eval_fn(state_dict) -> F1` for architecture_greedy_merge.

    The callable puts a candidate's encoder under the base's trained classifier
    and scores it on `limit` rows of the test data. The model and the tokenised
    rows are prepared once and reused for every candidate.
    """
    runner, examples = _open_test(base_path, resolved_eval_csv, limit)
    runner.to(_pick_device(device))
    head = runner.head
    metric_mode = _metric_mode(task, "auto", runner, examples)
    max_length = _fit_length(runner, max_length)
    batches = [runner.encode(texts, max_length) for texts in examples.batches(batch_size)]
    wanted = [n for n in runner.model.state_dict if n not in head.shapes]
    current: Dict[str, "torch.Tensor"] = {}

    def eval_fn(state_dict) -> float:
        alone = not current         # the base is scored first, before any swap
        stored, _ = _canonical_names(state_dict, runner.model.layout)
        missing = [n for n in wanted if n not in stored]
        if missing:
            raise UserError(f"A candidate cannot be scored: it has no tensor {missing[0]}.")
        # Most of a candidate is the previous one: only what differs is put in place.
        changed = {n: state_dict[stored[n]] for n in wanted if state_dict[stored[n]] is not current.get(n)}
        runner.swap(changed)
        current.update(changed)
        y_pred = [p for batch in batches for p in runner.predict(batch)]
        scores = _compute_metrics(examples.labels, y_pred, metric_mode, examples.positive)
        turned = alone and _turned_labels(head, examples, scores, f"The base {label(runner.model.path)}")
        if turned:
            logger.warning(f"The swaps that make the model worse may be getting the better scores. {turned}")
        return float(scores["f1"])

    # Expose provenance so the merge can record it in the output stats.
    eval_fn.meta = {                           # type: ignore[attr-defined]
        "head_source": ("sidecar classifier_head file" if head.kind == "file"
                        else "AutoModelForSequenceClassification head") + " of the base",
        "uses_random_head": False,
        "num_labels": head.num_labels,
        "scored_examples": len(examples),
        "eval_data_sha256": examples.sha256,
        "hub_versions": examples.hub_versions,
        "metric_mode": metric_mode,
        **_positive_class(metric_mode, examples),
        "pair_mode": examples.kind == "pair",
    }
    return eval_fn


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _pick_device(device: Optional[str]) -> str:
    torch = _lazy_torch()
    if not device:
        return "cuda" if torch.cuda.is_available() else "cpu"
    try:
        torch.empty(0, device=device)
    except (RuntimeError, AssertionError):
        raise UserError(f"The device {device} is not available on this machine. Use --device cpu.")
    return str(device)


def _open_test(model, source: str, limit: int, head_from=None) -> Tuple[Runner, Examples]:
    """Open a trained classifier and the rows to score it on. Bad rows are reported before weights are loaded."""
    model = load_model(model, with_tokenizer=False) if isinstance(model, str) else model
    head_from = load_model(head_from, with_tokenizer=False) if head_from else None
    head = check_classifier(model, head_from)
    warn_of_doubts(head_from or model)
    with _progress("Reading test data") as update:
        examples = Examples(source, limit, num_labels=head.num_labels, class_names=head.class_names, progress=update,
                            model=label((head_from or model).path))
    name = examples.path.name
    if head.order and examples.by_number:
        listed = _listed([head.class_names[i] for i in range(head.num_labels)], 12)
        logger.warning(f"{examples.model} lists its classes in this order: {listed} (id2label in its "
                       f"config.json). The labels in {name} are taken for these names, and not for places in this list."
                       + " True counts as 1 and False as 0." * examples.named_by_model)
    for note in examples.notes:
        logger.warning(note)
    if examples.blank_rows:
        rows = _listed([*map(str, examples.blank_rows)], 5)
        logger.warning(f"{name} has a row without code (row {rows}). It is scored as empty code."
                       if len(examples.blank_rows) == 1 else
                       f"{name} has {len(examples.blank_rows)} rows without code (rows {rows}). They are scored as "
                       "empty code.")
    if len(set(examples.labels)) == 1:
        only = _called(examples, examples.labels[0])
        logger.warning(f"Every row used from {name} belongs to class {only}. The F1 score means nothing for such data. "
                       "Use a file with examples of every class.")
    return Runner(model, head_from), examples


def _positive_class(mode: str, examples: Examples) -> Dict[str, Any]:
    """The entry of a report that says it. The mean over all classes has none."""
    number = examples.positive
    about = {"label": number, "name": examples.class_names.get(number), "in_data": examples.positive_in_data}
    return {"positive_class": about} if mode == "binary" else {}


def _called(examples: Examples, number: int) -> str:
    """A class in a message. Its number can be another one in the file, so its name says more, if it has one."""
    name = examples.class_names.get(number)
    return f"{number} ({name[:100]})" if name else str(number)


def _layers_chosen_on(model: LoadedModel) -> List[str]:
    """The test data that chose layers of this model, or of one that it was made from, by their score: the `sha256` of
    its Examples."""
    found = _read_json(model.folder / REPORT_FILE).get("layers_chosen_on")
    return [digest for digest in found if isinstance(digest, str)] if isinstance(found, list) else []


def _metric_mode(task: Optional[str], metric: str, runner: Runner, examples: Examples) -> str:
    """'binary' (F1 of class 1) or 'macro' (the mean over all classes)."""
    num_labels = runner.head.num_labels
    mode = pick_metric(get_task(task) if task else None, range(num_labels)) if metric == "auto" else metric
    if mode == "binary" and num_labels != 2:
        if metric == "binary":
            raise UserError(f"--metric binary is for models with two classes, and this one has {num_labels}. "
                            "Use --metric macro.")
        logger.warning(f"The task {task} is normally scored by the F1 of class 1, but this model has "
                       f"{num_labels} classes, so the macro F1 is reported, which is the mean over the classes.")
        return "macro"
    # With words as labels, nothing in the data says which class matters.
    if mode == "binary" and len(set(examples.labels)) > 1 and examples.positive_in_data != "1":
        logger.warning(f"No label in {examples.path.name} is 1, so F1, precision and recall are about class "
                       f"{_called(examples, 1)} of {examples.model}. Another model can have another class 1, and then "
                       "their scores cannot be compared. To have one class for all models, use the labels 0 and 1, and "
                       "say in a column label_name what they mean.")
    return mode


def _fit_length(runner: Runner, wanted: Optional[int]) -> int:
    """How many tokens to read per example: as asked, or as many as the model can."""
    longest = runner.max_tokens
    if longest and (wanted or 0) > longest:
        logger.warning(f"{label(runner.model.path)} reads at most {longest} tokens, so longer examples are "
                       f"cut there and not at {wanted}.")
    return min(wanted or 512, longest or sys.maxsize)


def _compute_metrics(y_true: Sequence[int], y_pred: Sequence[int],
                     mode: str = "auto", positive: int = 1) -> dict:
    """Compute classification metrics.

    mode = 'binary'  -> precision/recall/F1 on the class `positive` (binary tasks)
    mode = 'macro'   -> macro-averaged precision/recall/F1 over all classes that occur
    mode = 'auto'    -> 'binary' if labels ⊆ {0,1} else 'macro'
    """
    if not y_true:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "mode": mode}
    if mode == "auto":
        mode = "binary" if set(y_true) | set(y_pred) <= {0, 1} else "macro"
    if mode == "binary" and not set(y_true) | set(y_pred) <= {0, 1}:
        # A class outside {0, 1} would drop out of the counts and inflate the headline numbers.
        raise ValueError("binary metric requires labels and predictions in {0, 1}; use 'macro' for more "
                         "classes.")

    classes = [0, 1] if mode == "binary" else sorted(set(y_true) | set(y_pred))
    at = {c: i for i, c in enumerate(classes)}
    matrix = [[0] * len(classes) for _ in classes]      # row = true label, column = predicted
    for t, p in zip(y_true, y_pred, strict=True):
        matrix[at[t]][at[p]] += 1

    per_class = {}
    for c, i in at.items():
        hits, actual, predicted = matrix[i][i], sum(matrix[i]), sum(row[i] for row in matrix)
        prec = hits / predicted if predicted else 0.0
        rec = hits / actual if actual else 0.0
        per_class[str(c)] = {"precision": prec, "recall": rec, "support": actual,
                             "f1": 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0}
    counted = [per_class[str(positive)]] if mode == "binary" else list(per_class.values())
    return {
        "accuracy": sum(matrix[i][i] for i in at.values()) / len(y_true),
        **{key: sum(c[key] for c in counted) / len(counted) for key in ("precision", "recall", "f1")},
        "mode": mode,
        "num_classes": len(classes),
        "per_class": per_class,
        "confusion": {"labels": classes, "matrix": matrix},
    }


def _doubt(head: Head, examples: Examples, predicted: Sequence[int],
           scores: Mapping) -> Tuple[Optional[str], Optional[str]]:
    """Why the scores do not show how good a model is: in one word for programs, and as a sentence."""
    if len(set(examples.labels)) == 1:
        return "one_class", None        # _open_test has said so
    if len(set(predicted)) == 1:
        only = _called(examples, predicted[0])
        return "one_label", (f"The model gives all {len(predicted)} rows the label {only}, so it does not tell the "
                             "classes apart." + " Its F1 score can look good all the same." * (scores["f1"] >= 0.5))
    for doubt, why in (("swapped_labels", _turned_labels(head, examples, scores)),
                       ("guessing", _close_to_guessing(examples, scores["per_class"]))):
        if why:
            return doubt, why
    return None, None


def _answers(examples: Examples, per_class: Mapping) -> Optional[Tuple[float, float, str]]:
    """To which share of the rows that have the main label a model gives it, and to which share of the others, in
    numbers and in words. None unless there are two classes and ten rows of each: fewer prove nothing."""
    positive = examples.positive
    this, other = per_class.get(str(positive)), per_class.get(str(1 - positive))
    if len(per_class) != 2 or not this or not other or min(this["support"], other["support"]) < 10:
        return None
    right, wrong, known = this["recall"], 1 - other["recall"], _called(examples, positive)
    return right, wrong, (f"it gives the label {known} to {right:.0%} of the rows that have it, and to {wrong:.0%} of "
                          "the others.")


def _clearly_more(more: float, less: float, rows: Sequence[int]) -> bool:
    """Is the first share larger than the second one, and not by chance? `rows` says of how many rows each of them is.
    Fewer than 2 of 1,000 models that guess get three times as far apart as two shares usually are by chance."""
    return more - less >= max(0.1, 3 * math.sqrt(sum(0.25 / n for n in rows)))


def _turned_labels(head: Head, examples: Examples, scores: Mapping, model: str = "The model") -> Optional[str]:
    """What to say if the labels in the test data seem to mean other classes than those that the model learned.

    Whoever guesses gives a label to the rows that have it about as often as to the others, however often that is. A
    model that gives it to far more of the others does tell the rows apart, but each class has the number or the name of
    another one. Or these are other rows than it learned from."""
    if head.num_labels > 2:
        return _other_order(examples, scores["confusion"], model)
    answers = _answers(examples, scores["per_class"])
    if not answers:
        return None
    right, wrong, in_words = answers
    if not _clearly_more(wrong, right, [c["support"] for c in scores["per_class"].values()]):
        return None
    file, names = examples.path.name, examples.class_names
    turned = f"{model} is worse than guessing: {in_words}"
    if not examples.by_number:
        other = json.dumps({"0": head.class_names[1], "1": head.class_names[0]}, ensure_ascii=False)
        return (f"{turned} The names of the classes may be the wrong way round in the config.json of {examples.model} "
                f"or in {file}, or these rows are very different from the training data. If it is the config.json, put "
                f'this there: "id2label": {other}')
    turned += (f" The labels in {file} may mean the opposite of what the model learned, or its rows are very different "
               "from the training data.")
    if names.keys() != {0, 1}:
        return (f"{turned} If it is the labels, say what the classes are called, both in a column label_name of the "
                f"file and as id2label in the config.json of {examples.model}.")
    called = f"calls class 0 {names[0]} and class 1 {names[1]}"
    if examples.named_by_model:
        return f"{turned} The model {called}. If the file means it the other way round, give it a column label_name " \
               "with these names."
    # config.json has a name for each output, and these can stand in another order.
    other = json.dumps({str(i): names[1 - n] for i, n in enumerate(head.order or [0, 1])}, ensure_ascii=False)
    return f"{turned} {file} {called}. If the model learned it the other way round, put this into the config.json of " \
           f'{examples.model}: "id2label": {other}'


def _other_order(examples: Examples, confusion: Mapping, model: str) -> Optional[str]:
    """The same for more than two classes: what to say if at least two labels seem to belong to other classes. A single
    one proves nothing: models often take one class for another."""
    labels, matrix = confusion["labels"], confusion["matrix"]
    rows, given = [sum(row) for row in matrix], [sum(column) for column in zip(*matrix, strict=True)]
    found = []
    for i, row in enumerate(matrix):
        others = sum(rows) - rows[i]
        if rows[i] < 10 or not others:
            continue
        here, elsewhere = [n / rows[i] for n in row], [(n - m) / others for m, n in zip(row, given, strict=True)]
        # The label that stands for this class: the one that its rows get so much more often than all the others do.
        j = max(range(len(row)), key=[a - b for a, b in zip(here, elsewhere, strict=True)].__getitem__)
        # Do they get it more often than the rows that have it, too? If there are hardly any, all others have to do.
        whose, of, share = (("those that have it", rows[j], matrix[j][j] / rows[j]) if rows[j] >= 10 else
                            ("the others", others, elsewhere[j]))
        if _clearly_more(here[j], share, (rows[i], of)):
            found.append((here[j] - share, f"{here[j]:.0%} of the rows with the label {_called(examples, labels[i])}, "
                          f"and to {share:.0%} of {whose}", _called(examples, labels[j])))
    if len(found) < 2:
        return None
    _, to_whom, answer = max(found)
    file, names = examples.path.name, examples.class_names
    if not examples.by_number:
        return (f"{model} gives the label {answer} to {to_whom}. The names of the classes may be in another order than "
                f"the model learned them, in the config.json of {examples.model} or in {file}, or these rows are very "
                "different from the training data. If it is the config.json, correct the order in id2label there.")
    classes = _listed([f"{i} {name[:100]}" for i, name in sorted(names.items())], 5)
    if not names:
        advice = ("say what the classes are called, both in a column label_name of the file and as id2label in the "
                  f"config.json of {examples.model}.")
    elif examples.named_by_model:
        advice = f"give the file a column label_name with the names that the model has for its classes: {classes}."
    else:
        advice = (f"put the names of the classes into the config.json of {examples.model} as id2label, in the order in "
                  f"which it learned them. The file has these: {classes}.")
    return (f"{model} gives the label {answer} to {to_whom}. The labels in {file} may number the classes in another "
            "order than the model, or its rows are very different from the training data. If it is the labels, "
            f"{advice}")


def _close_to_guessing(examples: Examples, per_class: Mapping) -> Optional[str]:
    """What to say if the rows of both classes get nearly the same answers, or the wrong rows more of the right ones.

    On balanced data, the F1 of such a model can be .64. That looks fair, but the same answer for every row has .67."""
    answers = _answers(examples, per_class)
    if not answers:
        return None
    right, wrong, in_words = answers
    this = per_class[str(examples.positive)]
    always = 2 * this["support"] / (this["support"] + sum(c["support"] for c in per_class.values()))
    if right - wrong >= 0.1 or this["f1"] > 1.05 * always:      # with few rows of a class, a careful model finds few
        return None
    how = "hardly tells the two classes apart" if wrong - right < 0.1 else "is no better than guessing"
    return (f"The model {how}: {in_words} With this label for every row, the F1 of class {examples.positive} would be "
            f"{always:.3f}.")


# ---------------------------------------------------------------------------
# What to know before merging: shared by `inspect` and `merge`
# ---------------------------------------------------------------------------

def _listed(items: Sequence[str], most: int = 3) -> str:
    """The first few of a list, for a message."""
    return ", ".join(items[:most]) + ", ..." * (len(items) > most)


def _concerns(loaded: Sequence[LoadedModel], base_m: Optional[LoadedModel], sources: Sequence[LoadedModel],
              own_bases: Sequence[Optional[str]], whole_layers: bool = False, encoder_only: Optional[bool] = None,
              left_out: Sequence[Tuple[int, Optional[str]]] = ()) -> List[str]:
    """What to know before these models are merged. `mergese inspect` calls them RISKY for these reasons, and
    `mergese merge` gives the same ones as warnings.

    `sources` are the opened bases of the models, and `own_bases` those that were given for single ones. `left_out` has
    the place on the command line and the own base of each model that does not take part. This also settles which
    tokenizer the merged model gets, and what it pads with: see _plan_tokenizer and settle_padding."""
    found = _repeated(loaded)
    found += [f"{label(m.path)} lacks {len(m.missing)} of the encoder's tensors ({_listed(m.missing)}). What is "
              "missing counts as not changed by its training." for m in loaded if m.missing]

    if base_m:
        found += filter(None, [_plan_tokenizer(base_m, loaded), settle_padding(base_m, loaded)])
    if base_m is None or base_m.tokenizer_signature:
        like = base_m or next((m for m in loaded if m.tokenizer_signature), loaded[0])
        who = f"the base {label(like.path)}" if base_m else label(like.path)
        same = [(m, same_tokenizer(m, like)) for m in loaded if m.folder != like.folder]
        foreign = [label(m.path) for m, answer in same if answer is False]
        if foreign:
            found.append(f"{_listed(foreign, 5)}: not the same tokenizer as {who}. The merged model reads code with "
                         "the base's tokenizer, so what was learned with another one may be lost.")
        fine = "it was fine-tuned from that base" if base_m else "both were fine-tuned from the same model"
        found += [f"{tokenizer_problem(m)}, so it is not certain that it reads code like {who}. If {fine}, that is no "
                  "problem." for m, answer in same if answer is None]

    problem = _head_problem(loaded)
    if base_m is None:
        origins = {label(m.path): origin[0] for m in loaded if (origin := _other_origin(m))}
        if any(not same_model(a, b) for a, b in itertools.combinations(origins.values(), 2)):
            found.append("Going by their files, the models were fine-tuned from different bases: "
                         + ", ".join(f"{name} from {origin}" for name, origin in origins.items())
                         + ". Tell `mergese merge` with --source-base which pre-trained model each one comes from.")
        elif apart := _too_far((m, loaded[0]) for m in loaded[1:] if not (m.recorded_base and loaded[0].recorded_base)):
            found.append(f"{_listed(apart)}. Either they come from different bases, or they were trained for long. To "
                         "find out, name the base with --base. Then each model is compared with it.")
    elif not whole_layers:
        found += _concerns_about_bases(loaded, base_m, sources, own_bases, left_out)
        found += _concerns_about_changes(loaded, base_m, sources, with_heads=not problem and not encoder_only)

    if whole_layers or encoder_only:
        return found
    if problem and any(m.head or m.no_head not in WITHOUT_HEAD for m in loaded):
        kept = base_m.head if base_m and base_m.head and not base_m.head.doubts else None       # see _plan_head
        found.append(f"The classifiers cannot be merged, because {problem}. "
                     + (f"The result keeps the classifier of its base ({kept.classes})." if kept else
                        "The result has no classifier: to test it, borrow the classifier of one of the models "
                        "with `mergese evaluate --head-from`."
                        if any(m.head and chooses_one_class(m) for m in loaded) else
                        "The result has no classifier, so it cannot be scored by itself."))
    if not problem and (conflict := _class_name_conflict(loaded)):
        found.append(f"The models do not agree on what their classes mean: {conflict}. Classifiers are merged by class "
                     "number, so check that every model uses the same order.")
    return found


def _concerns_about_bases(loaded: Sequence[LoadedModel], base_m: LoadedModel, sources: Sequence[LoadedModel],
                          own_bases: Sequence[Optional[str]],
                          left_out: Sequence[Tuple[int, Optional[str]]]) -> List[str]:
    """Is each model compared with the pre-trained model that it was fine-tuned from, and does the merge start there?"""
    found = []
    origins = [_other_origin(m, source) for m, source in zip(loaded, sources)]
    names = [origin[0] for origin in origins if origin]
    if names and len(names) == len(loaded) and not any(own_bases) and all(same_model(names[0], n) for n in names):
        name = next(filter(pretrained_id, names), names[0])
        found.append(f"Going by their files, all models were fine-tuned from {name}. If {label(base_m.path)} is not "
                     f"that model, use {_to_give(name)} as --base. Otherwise the difference between the two gets "
                     "merged, too.")
    elif names:
        each = ", ".join(f"{label(m.path)} from {origin[0]}" for m, origin in zip(loaded, origins) if origin)
        advised = [_to_give(origin[0]) if origin else own or "-" for origin, own in zip(origins, own_bases)]
        for place, own in left_out:             # `merge` wants the option for each model that it is given
            advised.insert(place, own or "-")
        flags = " ".join(f"--source-base {ref}" for ref in advised)
        unsure = list(dict.fromkeys(name for name, certain in filter(None, origins) if not certain))
        are = "are pre-trained models" if len(unsure) > 1 else "is a pre-trained model"
        merge = f"If {' and '.join(unsure)} {are}, merge" if unsure else "Merge"
        found.append(f"Another base than the one used here is on record for: {each}. The difference between the bases "
                     f"then gets merged, too. {merge} with `{flags}`, so that only what fine-tuning changed is merged.")
    if apart := _too_far((m, source) for m, source in zip(loaded, sources) if not m.recorded_base):
        found.append(f"{_listed(apart)}. Fine-tuning rarely changes a model so much, so "
                     f"{'they probably come' if apart[1:] else 'it probably comes'} from another base. The difference "
                     "between the two then gets merged, too. Name the right base with --source-base, or with --base if "
                     "all models come from it. A few models differ as much because they were trained for very long: "
                     "ignore this only if you know that the base is right.")
    others = [source for own, source in zip(own_bases, sources)
              if own and not _stands_for(base_m, own) and not _same_weights(base_m, source)]
    for tuned in {id(source): source for source in others if source.fine_tuned}.values():
        users = " and ".join(label(m.path) for m, source in zip(loaded, sources) if source is tuned)
        sign = "came out of a merge" if tuned.no_head in WITHOUT_HEAD else "has a classifier"
        found.append(f"{label(tuned.path)}, the --source-base of {users}, {sign}, so it is a fine-tuned model itself. "
                     f"What it had learned is left out of the merge. If it was made from {label(base_m.path)}, give - "
                     "in its place. Otherwise, give the pre-trained model that it was made from.")
    if len(others) == len(loaded) and not any(source.fine_tuned for source in others):
        known = [label(ref) for ref in dict.fromkeys(own_bases)]
        found.append(f"The merge starts from {label(base_m.path)}, but none of the models was fine-tuned from it. They "
                     f"come from {' and '.join(known)}. What a model learned fits the base that it learned it with, so "
                     f"the scores can drop. To avoid that, use {' or '.join(known)} as --base.")
    return found


def _too_far(pairs: Iterable[Tuple[LoadedModel, LoadedModel]]) -> List[str]:
    """The models that fine-tuning has hardly made from what they are compared with. Since version 4.50, transformers
    does not write into config.json what a model was made from. But its weights show if a base can be the right one."""
    return [f"{label(m.path)} differs by {drift:.0%} from {label(start.path)}" for m, start in pairs
            if (drift := _drift(m, start))]


def _drift(model: LoadedModel, start: LoadedModel) -> Optional[float]:
    """How far the encoder of `model` is from that of `start`, if that is too far for fine-tuning: 0.6 for 60%.

    We measured 575 public models that were made from CodeBERT, CodeBERTa, GraphCodeBERT, UniXcoder, CodeT5 or PLBART.
    Of the 289 encoders, none was further from its base than this, and of the 286 others, which write text and change
    more, 10. Two bases of the same shape are mostly further apart. The vectors of the words do not count: a model that
    writes text also uses them for that, so training changes them more than the rest.

    A very high learning rate can lead as far. But with AdamW, the vectors of words that are not in the training data
    then still point where they did."""
    both = [n for n in sorted(model.layout.encoder) if n in model.state_dict and n in start.state_dict]
    known = [m.config.get("vocab_size") for m in (model, start)]        # words that somebody added come last
    words = [n for n in both if [shape_of(m.state_dict, n)[:1] for m in (model, start)] == [(size,) for size in known]]
    changes = _compute_task_vector(model.state_dict, start.state_dict, [n for n in both if n not in words])
    size = math.hypot(*(float(start.state_dict[n].float().norm()) for n in changes))
    drift = math.hypot(*(float(changes[n].norm()) for n in changes)) / size if size else 0.0
    if not drift > (0.55 if model.layout.has_decoder else 0.375):
        return None
    for n in words:
        now, before = (m.state_dict[n][:min(known)].float() for m in (model, start))
        if (_lazy_torch().nn.functional.cosine_similarity(now, before) > 0.99999).float().mean() > 0.01:
            return None
    return drift


def _concerns_about_changes(loaded: Sequence[LoadedModel], base_m: LoadedModel, sources: Sequence[LoadedModel],
                            with_heads: bool) -> List[str]:
    """What to know about the differences between the models and their bases, which are what gets merged."""
    found = []
    for m, source in zip(loaded, sources):
        shared = [n for n in sorted(m.layout.encoder) if n in m.state_dict and n in base_m.state_dict]
        misfits = {n: _misfit(n, m, source, base_m) for n in shared}
        lost: Dict[str, List[str]] = {}
        for n in shared:
            if misfits[n] and (n in m.layout.in_full or not n.startswith("pooler.")):       # RoBERTa ignores its pooler
                lost.setdefault(misfits[n], []).append(n)
        if lost:
            each = _listed([f"{_listed(names)} ({why})" for why, names in lost.items()])
            found.append(f"{label(m.path)} does not take part in the merge of {each}.")
        changes = _compute_task_vector(m.state_dict, source.state_dict, [n for n in shared if not misfits[n]])
        if not any(changes[n].any() for n in changes):
            found.append(f"{'The encoder of ' * with_heads}{label(m.path)} is identical to its base, so it can only "
                         f"weaken what the other models learned.{' Its classifier is merged.' * with_heads}")
    return found


def _other_origin(model: LoadedModel, base: Optional[LoadedModel] = None) -> Optional[Tuple[str, bool]]:
    """The pre-trained model that this one goes back to, and whether it certainly is one. None if the files do not say
    it, and if the model was made from `base`, in one step or in several: it may name one that is fine-tuned itself."""
    name, seen = model.recorded_base, [_read_json(model.folder / REPORT_FILE).get("base")]      # where a merge started
    while name and name not in seen[1:]:
        seen.append(name)
        if base and any(_stands_for(base, step) for step in seen if step):
            return None
        origin = downloaded(name)
        if origin is None or not origin.fine_tuned:
            return name, origin is not None and origin.fine_tuned is False
        name = pretrained_id(origin.recorded_base)          # a folder was on somebody else's computer
    return None


def _stands_for(base: LoadedModel, origin: str) -> bool:
    """Is this base most likely the model with the name `origin`? A copy of a base may say where it comes from. With a
    classifier, it is another fine-tuned model."""
    return same_model(origin, base.path) or bool(
        not base.fine_tuned and base.recorded_base and same_model(origin, base.recorded_base))


def _to_give(name: str) -> str:
    """How to write a model on record in a command. The report of a merge has only the last part of a path."""
    return name if "/" in name or pretrained_id(name) else f"<folder of {name}>"


def _head_problem(models: Sequence[LoadedModel]) -> Optional[str]:
    """Why the models' trained classifiers cannot be merged, or None if they can."""
    first = models[0]
    for m in models:
        if m.head is None:
            return f"{label(m.path)} has no trained classifier that MergeSE can use ({m.no_head})"
    for m in models[1:]:
        if m.head.num_labels != first.head.num_labels:
            return f"{label(first.path)} has {first.head.classes} and {label(m.path)} has {m.head.classes}"
        if m.head.kind != first.head.kind:
            inside, outside = (m, first) if m.head.kind == "model" else (first, m)
            return (f"{label(inside.path)} has its classifier inside the model and {label(outside.path)} has "
                    "it in a separate file, and these two kinds read the encoder differently")
        if m.head.shapes != first.head.shapes:
            return f"the classifiers of {label(first.path)} and {label(m.path)} are built differently"
        if chooses_one_class(m) != chooses_one_class(first):
            one, other = (m, first) if chooses_one_class(m) else (first, m)
            return (f"{label(one.path)} chooses one class for each example, but {label(other.path)} does not: its "
                    f'config.json says "problem_type": "{other.config["problem_type"]}"')
    return None


def _class_name_conflict(models: Sequence[LoadedModel]) -> Optional[str]:
    """Models that number their classes differently: what one calls 'safe' is 'vulnerable' to the other."""
    heads = {label(m.path): m.head for m in models if m.head}
    # Classes without names are called 0, 1, ...
    named = {name: head.class_names or {i: str(i) for i in range(head.num_labels)} for name, head in heads.items()}
    known = {name: ClassNames(names) for name, names in named.items()}
    without = {name for name, names in named.items() if all(n == str(i) for i, n in names.items())}
    for first, second in itertools.combinations(heads, 2):
        # A model without names contradicts nothing, unless the other one lists its classes as 1 and 0.
        if without & {first, second} and not (heads[first].order or heads[second].order):
            continue
        for i, name in named[first].items():
            other = named[second].get(i, "")
            if name != other and (known[first].find(other) != i or known[second].find(name) != i):
                return f'{first} calls class {i} "{name}", {second} calls it "{other}"'
    return None


def _is_half_of(model: LoadedModel, whole: LoadedModel) -> bool:
    """Is a model only the encoder half of such a model as `whole`, which also has a decoder? Detectors made from
    CodeT5 often are."""
    return set(model.layout.encoder) < set(whole.layout.encoder)


def _same_weights(a: LoadedModel, b: LoadedModel) -> bool:
    x, y = a.state_dict, b.state_dict       # two different models already differ in the first tensor
    return set(x) == set(y) and all(x[n].dtype == y[n].dtype and x[n].equal(y[n]) for n in x)


def _repeated(models: Sequence[LoadedModel]) -> List[str]:
    """Which of the models are really the same one, as sentences."""
    found = []
    for a, b in itertools.combinations(models, 2):
        if a.folder == b.folder:
            found.append(f"{label(a.path)} is listed twice" if label(a.path) == label(b.path) else
                         f"{label(a.path)} and {label(b.path)} are the same folder")
        elif _same_weights(a, b):
            found.append(f"{label(a.path)} and {label(b.path)} are copies of the same model")
    return [f"{text}. Did you mean to use another one?" for text in dict.fromkeys(found)]


def _plan_tokenizer(base_m: LoadedModel, loaded: Sequence[LoadedModel]) -> Optional[str]:
    """Settle which tokenizer the merged model gets: that of the base. If the base has none, it is given the one
    that all fine-tuned models share, or that of the model it was made from. Returns what to say about it."""
    if base_m.tokenizer_signature:
        return None
    first = loaded[0]
    if first.tokenizer_vocab and len({m.tokenizer_signature for m in loaded}) == 1 \
            and max(first.tokenizer_vocab.values()) < base_m.config.get("vocab_size", 0):
        base_m.tokenizer_folder, base_m.tokenizer_signature = first.folder, first.tokenizer_signature
        return (f"{tokenizer_problem(base_m)}. The merged model gets the one that all fine-tuned models have, from "
                f"{label(first.path)}.")
    tokenizer, note = find_tokenizer(base_m)
    if tokenizer is None:
        return f"{note} The fine-tuned models do not share one either, so the merged model has no tokenizer that works."
    base_m.tokenizer_signature = _tokenizer_info(tokenizer)[2]
    return note


# ---------------------------------------------------------------------------
# Merging checkpoints
# ---------------------------------------------------------------------------

class _Method(NamedTuple):
    merge: Optional[Callable]       # called with the base, the task vectors, the weights, the settings and progress_cb
    settings: Tuple[str, ...]       # in the order in which the function takes them. A report lists these and no others


_METHODS = {
    "ties": _Method(ties_merge, ("trim_percentile",)),
    "dare-ties": _Method(dare_ties_merge, ("trim_percentile", "drop_rate", "seed")),
    "wudi": _Method(wudi_merge, ("wudi_steps", "wudi_lr", "device")),
    "pcb": _Method(pcb_merge, ("pcb_ratio", "pcb_lambda", "pcb_scope")),
    "average": _Method(average_merge, ()),
    # This one swaps whole layers and mixes nothing: see `_stitch_layers`.
    "architecture": _Method(None, ("eval_data", "eval_limit", "eval_batch_size", "eval_max_length", "task", "device")),
}

# What a setting is when nobody gives it. Those that are not listed have no usual value.
_DEFAULTS = {
    "trim_percentile": 20.0, "drop_rate": 0.3, "seed": 42,
    "wudi_steps": WUDI_DEFAULT_STEPS, "wudi_lr": WUDI_DEFAULT_LR,
    "pcb_ratio": PCB_DEFAULT_RATIO, "pcb_lambda": PCB_DEFAULT_LAMBDA, "pcb_scope": "global",
    "eval_limit": 200, "eval_batch_size": 16, "eval_max_length": 256,
}


class _Number(click.FloatRange):
    """A range that keeps out `nan`, which click lets pass and which would spread to every weight."""

    def convert(self, value, param, ctx):
        number = super().convert(value, param, ctx)
        if not math.isfinite(number):
            self.fail(f"{value} is not a finite number.", param, ctx)
        return number

    def _describe_range(self) -> str:       # for --help, where click shows a missing range as "x<=None"
        return "" if self.min is None and self.max is None else super()._describe_range()


# What each setting may be, whether it comes from the command line or from a Python program.
_LIMITS: Dict[str, click.ParamType] = {
    "trim_percentile": _Number(0, 100, max_open=True),
    "drop_rate": _Number(0, 1, max_open=True),
    "seed": click.IntRange(min=0),
    "wudi_steps": click.IntRange(min=1),
    "wudi_lr": _Number(0, min_open=True),
    "pcb_ratio": _Number(0, 1, min_open=True),
    "pcb_lambda": _Number(),
    "pcb_scope": click.Choice(PCB_SCOPES),
    "eval_data": click.STRING,
    "eval_limit": click.IntRange(min=0),
    "eval_batch_size": click.IntRange(min=1),
    "eval_max_length": click.IntRange(min=16),
    "task": click.Choice(task_names()),
    "metric": click.Choice(["auto", "binary", "macro"]),
    "limit": click.IntRange(min=0),
    "batch_size": click.IntRange(min=1),
    "max_length": click.IntRange(min=16),
    "device": click.STRING,
}


def _checked(**settings: Any) -> Dict[str, Any]:
    """The same settings, or a UserError about the first one that `_LIMITS` does not allow. None is no setting."""
    for name, value in settings.items():
        allowed = _LIMITS[name]
        try:
            settings[name] = value if value is None else allowed.convert(value, None, None)
        except click.BadParameter as e:
            raise UserError(f"Invalid value for --{name.replace('_', '-')}: {e.message}")
    return settings


def merge_checkpoints(
    models: Sequence[str],
    base: str,
    output: str,
    method: str = "ties",
    weights: Union[Sequence[float], str, None] = None,
    source_bases: Optional[Sequence[Optional[str]]] = None,
    encoder_only: Optional[bool] = None,
    trim_percentile: Optional[float] = None,
    drop_rate: Optional[float] = None,
    wudi_steps: Optional[int] = None,
    wudi_lr: Optional[float] = None,
    pcb_ratio: Optional[float] = None,
    pcb_lambda: Optional[float] = None,
    pcb_scope: Optional[str] = None,
    seed: Optional[int] = None,
    device: Optional[str] = None,
    task: Optional[str] = None,
    eval_data: Optional[str] = None,
    eval_limit: Optional[int] = None,
    eval_batch_size: Optional[int] = None,
    eval_max_length: Optional[int] = None,
) -> Dict[str, Any]:
    """Merge fine-tuned checkpoints into the folder `output` and return the merge report.

    `models`, `base` and `source_bases` are folders or Hub ids. `source_bases` holds, for each
    model, the pre-trained model it was fine-tuned from; None stands for `base`. `encoder_only` leaves
    the classifiers out (True), insists on merging them (False), or merges them if they match (None).
    `weights` are numbers, one for each model, or a text such as "1,1,0.5". The settings that follow
    belong to single methods, as `mergese merge --help` says. None stands for the usual value.
    """
    started = time.time()
    eval_data = eval_data and from_address(eval_data)
    # Every parameter that is a setting. In a list of them, a new one could be forgotten, and it would change nothing.
    given = {name: value for name, value in dict(locals()).items() if name in _LIMITS and value is not None}
    models, base, output = [from_address(m) for m in models], from_address(base), str(output)
    if method not in _METHODS:
        raise UserError(f"There is no method called {method}. Choose one of: {', '.join(_METHODS)}.")
    if len(models) < 2 and not (method == "architecture" and models and models[0] != base):    # a swap counts its base
        raise UserError("A merge needs at least 2 models.")
    _refuse_unused(method, given, weights, source_bases, encoder_only)
    weights = [1.0] * len(models) if weights is None else weights
    try:                                        # the command line passes the text of its option
        weights = [float(w) for w in (weights.split(",") if isinstance(weights, str) else weights)]
    except (TypeError, ValueError):
        raise UserError(f'--weights must be numbers separated by commas, such as "1,1,0.5"; got "{weights}".')
    if len(weights) != len(models):
        raise UserError(f"There are {len(models)} models, but --weights lists {len(weights)}. Give one "
                        "weight for each.")
    _shares(weights)
    own_bases = _own_bases(models, source_bases)
    if method == "architecture" and not eval_data:
        raise UserError("--method architecture needs --eval-data, a CSV file with labelled examples: it "
                        "tries layer swaps and keeps those that score better.")
    settings = _checked(**{name: given.get(name, _DEFAULTS.get(name)) for name in _METHODS[method].settings})
    if "device" in settings:
        settings["device"] = _pick_device(device)
    out = _output_folder(output, [*models, base, *own_bases], replace_merge=True)
    # A model with the weight 0 has no part in the merge, so it is not even opened. The report still lists it.
    asked_for = list(zip(models, own_bases, weights))
    left_out = [(place, own) for place, (_, own, w) in enumerate(asked_for) if not w]
    models, own_bases, weights = map(list, zip(*((name, own, w) for name, own, w in asked_for if w)))
    if ignored := [label(name) for name, _, w in asked_for if not w]:
        logger.info(f"Left out, because {'their' if len(ignored) > 1 else 'its'} weight is 0: {', '.join(ignored)}.")

    with _folder_for_result(out), _noted_warnings() as notes:
        whole_layers = method == "architecture"
        if "seed" in given and "seed" not in settings:
            logger.warning(f"--seed changes nothing here. Only {_users('seed')} uses it.")
        base_m, loaded, sources = _open_inputs(models, base, own_bases)
        if problem := _obstacle(loaded, base_m, sources):
            raise UserError(problem)
        head_status, head_reason = _plan_head(base_m, loaded, method, encoder_only)
        for concern in _concerns(loaded, base_m, sources, own_bases, whole_layers, encoder_only, left_out):
            logger.warning(concern)
        like, dropout = base_m, None
        if head_status == "merged":
            warn_of_doubts(*loaded)
            # Its config.json names the classes, better as safe and vulnerable than as 0 and 1.
            like = max(loaded, key=lambda m: (bool(real_names(m.head.class_names)), bool(m.head.class_names)))
            dropout = sum(m.head.dropout for m in loaded) / len(loaded)     # as in the paper: a plain mean
        elif head_status == "none":
            like = replace(loaded[0] if all(_is_half_of(m, base_m) for m in loaded) else base_m, head=None)
        if whole_layers:
            tensors, changed, skipped, stats = _stitch_layers(base_m, loaded, settings)
            versions, data = stats.pop("hub_versions"), stats.pop("eval_data_sha256")
            used = [m for i, m in enumerate(loaded) if i in stats["layer_winners"]]
        else:
            tensors, changed, skipped, stats = _merge_tensors(
                base_m, loaded, sources, weights, method, settings, like)
            versions, data, used = {}, None, loaded
        chosen_on = {d for m in (base_m, *used) for d in _layers_chosen_on(m)} | ({data} if data and used else set())
        # A layer swap always starts from a fine-tuned model, also if the classifier of that one looks new.
        origin = base_m.recorded_base if whole_layers else base_m.origin

        with _new_contents(out):
            save_model(out, tensors, like, base_m, made_from=origin, dropout=dropout)
            merged = load_model(str(out))           # what everybody else will find there
            merged.path = "the merged model"
            problem = scoring_problem(merged)
            has_head = {m.path: m.head is not None and chooses_one_class(m) for m in loaded}    # one to borrow
            report = _report(
                "merge", started, notes,
                method=method,
                base=base,
                recorded_base=origin,
                models=[{"model": name, "source_base": None if whole_layers else own or base,
                         "weight": None if whole_layers else w, "has_head": has_head.get(name)}
                        for name, own, w in asked_for],
                parameters={k: v for k, v in settings.items() if v is not None},
                head={"status": head_status, "num_labels": like.head.num_labels if like.head else None,
                      "reason": head_reason},
                can_evaluate=merged.head is not None and problem is None,
                evaluate_problem=problem,
                how_to_load=_how_to_load(merged),
                hub_versions={**hub_versions([base_m, *loaded, *sources]), **versions},
                tensors={"merged": len(changed), "kept_from_base": len(tensors) - len(changed),
                         "skipped": [{"name": n, "reason": why} for n, why in skipped[:50]],
                         "skipped_total": len(skipped)},
                num_parameters=sum(math.prod(t.shape) for t in tensors.values()),
                stats=stats,
                layers_chosen_on=sorted(chosen_on),
            )
            named = _names_for_others(report, [m.recorded_base for m in (base_m, *loaded) if m.recorded_base])
            _write_text(out / "README.md", _merge_card(output, report, merged, named))
            report.update(_list_files(_own_files(out)))
            _write_report(out, report, {ref: _to_repeat(ref, name) for ref, name in named.items()})
    return report


def _users(setting: str) -> str:
    """The methods that use a setting."""
    return " and ".join(f"--method {name}" for name, method in _METHODS.items() if setting in method.settings)


def _refuse_unused(method: str, given: Iterable[str], weights: object, source_bases: Optional[Sequence],
                   encoder_only: Optional[bool]) -> None:
    """Stop if somebody set what this method does not use: they would take the result for something that it is not.
    A device or a seed too many does no harm, and people give them to every method in a loop."""
    kind = f"{'an' if method[0] in 'aeiou' else 'a'} {method} merge"
    for name in given:
        if name not in (*_METHODS[method].settings, "seed", "device"):
            option, users = f"--{name.replace('_', '-')}", _users(name)
            choose = "Choose one of these" if " and " in users else f"Add {users}"
            raise UserError(f"{option} belongs to {users}, and this is {kind}. {choose}, or leave {option} out.")
    if method == "architecture":
        for option, is_given in (("--weights", weights is not None), ("--source-base", bool(source_bases)),
                                 ("--encoder-only", encoder_only is True), ("--include-heads", encoder_only is False)):
            if is_given:
                raise UserError(f"{option} has no effect in {kind}, which takes whole layers from the models and the "
                                "classifier from its base. Choose another method, or leave it out.")


def _write_text(path: Path, text: str) -> None:
    """Write a model card. The name of a file with test data may hold something that UTF-8 does not know."""
    path.write_text(text, encoding="utf-8", errors="backslashreplace")


def _output_folder(output: str, inputs: Sequence[Optional[str]], replace_merge: bool = False,
                   or_else: str = "") -> Path:
    """Check the output folder before any work is done. It has to be empty: anything else in there would get
    mixed up with the new model. An earlier merge may be in it if that is to be replaced, but not one that somebody
    has worked on. `or_else` is what people can do instead of choosing another folder."""
    out = openable(Path(output).expanduser())
    if not str(output).strip():             # or else it is the current folder
        raise UserError("The output folder has no name.")
    if out.exists() and not out.is_dir():
        raise UserError(f"{output} is a file. Give the name of a folder.")
    if out.exists() and any(ref and Path(ref).expanduser().exists() and out.samefile(Path(ref).expanduser())
                            for ref in inputs):
        raise UserError(f"The output folder {output} is one of the input models. Choose another folder.")
    if out.exists():
        _after_a_kill(out)
        makes_way = _earlier_merge(out) if replace_merge else {}
        extra = sorted(p.name for p in out.iterdir() if p.name not in makes_way and p.name[0] != ".")
        if extra:
            raise UserError(f"The output folder {output} already has other files in it ({_listed(extra)}). "
                            f"Choose a new or empty folder{or_else}.")
        changed = [name for name, before in makes_way.items()
                   if before and (out / name).is_file() and _checksum(out / name) != before]
        if changed:
            raise UserError(f"The merge in {output} was changed after it was made ({_listed(changed)}), for example by "
                            "training it further. MergeSE does not replace it, so that no work gets lost. Choose a new "
                            "or empty folder.")
    return out


def _make_folder(folder: Path) -> Callable[[], None]:
    """Make a folder. Returns how to undo that, which does nothing if there is something in the folder by then."""
    new = [f for f in (folder, *folder.parents) if not f.exists()]
    folder.mkdir(parents=True, exist_ok=True)

    def undo() -> None:
        with suppress(OSError):
            for f in new:
                f.rmdir()
    return undo


@contextmanager
def _folder_for_result(folder: Path):
    """Make the folder before the work starts, so that nobody waits for a result that cannot be written. If there is no
    result in the end, it goes away again."""
    try:
        undo = _make_folder(folder)
    except OSError as e:
        raise UserError(f"Cannot create the folder {folder}: {e.strerror}.")
    try:
        if not os.access(folder, os.W_OK):
            raise UserError(f"Cannot write to the folder {folder}: permission denied.")
        yield
    finally:
        undo()


def _earlier_merge(out: Path) -> Dict[str, str]:
    """The files that an earlier merge wrote into a folder and their checksums, going by its report. It cannot tell its
    own."""
    files = _read_json(out / REPORT_FILE).get("files")
    listed = [(f.get("name"), f.get("sha256")) for f in files if isinstance(f, dict)] if isinstance(files, list) else []
    known = {name: checksum for name, checksum in listed
             if isinstance(name, str) and isinstance(checksum, str) and Path(name).name == name}
    return {**known, REPORT_FILE: ""}


# The sign that a run is writing into a folder. It cannot be the folder EARLIER_MERGE itself: that stays on a network
# file system as long as another program, such as a notebook, has a file open that was in it.
_IN_USE = ".in-use"


@contextmanager
def _new_contents(out: Path):
    """Fill a folder that `_output_folder` has checked. An earlier merge in it is moved aside, and deleted once the new
    one is complete. If writing fails, it comes back, and nothing half-done stays behind to be mistaken for a model.
    Only one run at a time can do this, or else the files of two would get mixed up."""
    aside = out / EARLIER_MERGE
    try:
        aside.mkdir(parents=True, exist_ok=True)
        (aside / _IN_USE).touch(exist_ok=False)
    except (FileExistsError, FileNotFoundError):        # the other one has just deleted `aside`
        raise UserError(f"This result was not saved, because another run is writing into {out}, or was stopped while "
                        "it did. Give each run a folder of its own.")
    earlier = [out / name for name in _earlier_merge(out) if (out / name).is_file()]
    try:
        for path in _report_last(earlier):
            path.replace(aside / path.name)
        yield
    except BaseException:
        if not earlier or (aside / REPORT_FILE).is_file():      # or else the earlier files are still in `out`
            for path in reversed(_report_last(_own_files(out))):
                path.unlink()
        _put_back(out)
        if earlier:
            logger.info(f"The earlier merge is still in {out}.")
        raise
    _delete_earlier_merge(out)


def _report_last(files: Iterable[Path]) -> List[Path]:
    """The files of a merge, its report last. As long as the report is in the folder aside, none of the others is in its
    old place: `_after_a_kill` goes by that."""
    return sorted(files, key=lambda path: path.name == REPORT_FILE)


def _put_back(out: Path) -> None:
    aside = out / EARLIER_MERGE
    if aside.is_dir():
        for path in reversed(_report_last(_own_files(aside))):
            path.replace(out / path.name)
        (aside / _IN_USE).unlink(missing_ok=True)
        with suppress(OSError):
            aside.rmdir()


def _delete_earlier_merge(out: Path) -> None:
    aside = out / EARLIER_MERGE
    with suppress(OSError):         # the new one is complete, whatever happens here
        for path in _report_last(_own_files(aside)):
            path.unlink(missing_ok=True)
        (aside / _IN_USE).unlink(missing_ok=True)
        aside.rmdir()


def _after_a_kill(out: Path) -> None:
    """No program can clean up after `kill -9` or a power cut. If that happened to a run that was writing into this
    folder, finish what it did, or undo it."""
    aside = out / EARLIER_MERGE
    if not aside.is_dir():
        return
    waiting, complete = _own_files(aside), _read_json(out / REPORT_FILE)    # its report is what a merge writes last
    new = [p.name for p in (*out.glob(".tmp??????"), *_own_files(out))]     # safetensors starts with a hidden file
    if complete and (aside / REPORT_FILE).is_file():
        _delete_earlier_merge(out)
    elif new and not complete:
        raise UserError(f"Another run is writing into {out}, or was stopped while it did. "
                        f"{f'The earlier merge is in {aside}. ' * bool(waiting)}The new files ({_listed(new, 10)}) may "
                        "not be complete. If nothing is running there any more, delete them and start again.")
    else:
        _put_back(out)
        if waiting:
            logger.info(f"The earlier merge is back in {out}. A run was stopped while it replaced it.")


def _own_bases(models: Sequence[str], given: Optional[Sequence[Optional[str]]]) -> List[Optional[str]]:
    """What each model was fine-tuned from, None if it is the common base."""
    own = [None if ref in (None, "-") else from_address(ref) for ref in given or [None] * len(models)]
    if len(own) != len(models):
        raise UserError(f"There are {len(models)} models, but --source-base was given for {len(own)}. "
                        'Give it once per model, in the same order, with "-" for a model that was fine-tuned '
                        'from --base.')
    return own


def _open_inputs(
    models: Sequence[str], base: Optional[str], own_bases: Sequence[Optional[str]],
) -> Tuple[Optional[LoadedModel], List[LoadedModel], List[Optional[LoadedModel]]]:
    """Open the base, the models and the base of each model, which is the common one if no other was given."""
    base_m = load_model(base) if base is not None else None
    opened = {None: base_m, base: base_m}
    for ref in own_bases:
        if ref not in opened:
            opened[ref] = load_model(ref, with_tokenizer=False)
    return base_m, [load_model(m) for m in models], [opened[ref] for ref in own_bases]


def _obstacle(loaded: Sequence[LoadedModel], base_m: Optional[LoadedModel],
              sources: Sequence[Optional[LoadedModel]]) -> Optional[str]:
    """Why these models cannot be merged, None if they can. `mergese inspect` then calls them INCOMPATIBLE, and
    `mergese merge` refuses them."""
    for m in filter(None, [base_m, *sources]):
        if m.missing:
            return (f"The base {label(m.path)} is incomplete. It lacks {_first_few(m.missing)}. Copy or download it "
                    "again.")
    for m, source in zip(loaded, sources):
        others = [base_m, source] if base_m and source else loaded[:1]
        problem = next(filter(None, (why_not_mergeable(other, m) for other in others)), None)
        if problem:
            return (f"{label(m.path)} cannot be merged here: {problem}. All models and their bases must have the same "
                    "architecture.")
        if base_m and _is_half_of(base_m, m):
            return (f"{label(m.path)} also has a decoder, but the base {label(base_m.path)} is only the encoder half "
                    "of such a model. Use the whole one as the base.")
        if source is not base_m and _same_weights(m, source):
            return (f"{label(m.path)} is identical to its own base {label(source.path)}, so nothing that it learned "
                    "would be left in the merge. As its --source-base, give the pre-trained model that it was "
                    "fine-tuned from, or - if that is the one after --base.")
    return None


def _plan_head(base_m: LoadedModel, loaded: List[LoadedModel], method: str,
               encoder_only: Optional[bool]) -> Tuple[str, str]:
    """Decide what becomes of the trained classifiers: (status, one sentence that says why)."""
    if method == "architecture":
        if base_m.head is None:
            raise UserError("--method architecture scores each layer swap, so its base needs a trained "
                            f"classifier. {label(base_m.path)} has none that can be used: {base_m.no_head}. Use one "
                            "of your fine-tuned models as --base.")
        return "from_base", f"An architecture merge keeps the classifier of its base ({base_m.head.classes})."
    problem = "--encoder-only was given" if encoder_only else _head_problem(loaded)
    if problem is None:
        return "merged", ("The classifiers were merged, too: all models have the same kind "
                          f"({loaded[0].head.classes}).")
    if encoder_only is False:
        raise UserError("--include-heads asks for a merged classifier, but these cannot be merged: "
                        f"{problem}. Without --include-heads, only the encoders are merged.")
    if base_m.head is not None and not base_m.head.doubts:      # a classifier in doubt stays out
        return "from_base", (f"The classifiers were not merged, because {problem}. The merged model keeps "
                             f"the classifier of its base ({base_m.head.classes}).")
    both = any(m.layout.has_decoder for m in loaded)            # detectors often lack the decoder of their base
    parts = "Encoder and decoder were merged, but no classifier" if both else "Only the encoder was merged"
    return "none", f"{parts}, because {problem}."


def _run_method(method: str, base_sd: Mapping, vectors: Sequence[Mapping], weights: Sequence[float],
                settings: Dict[str, Any], layout: Layout, progress_cb=None) -> Tuple[Dict[str, "torch.Tensor"], dict]:
    merge, names = _METHODS[method]
    more = {"linear": layout.linear} if method == "wudi" else {}        # only the model knows its linear layers
    return merge(base_sd, vectors, weights, *(settings[name] for name in names), progress_cb=progress_cb, **more)


def _only_numbers(tensors: Mapping, *origins: LoadedModel) -> LazyTensors:
    """The same tensors, but reading one that holds NaN or infinity is an error that names the model it has
    them from: one of `origins`."""
    def read(name):
        tensor = tensors[name]
        if not tensor.isfinite().all():
            broken = next((m for m in origins if name in m.state_dict and not m.state_dict[name].isfinite().all()),
                          origins[0])
            raise UserError(f"{name} holds values that are not numbers (NaN or infinity) in {label(broken.path)}, "
                            "as happens when training diverges. Merging would spread them to every score.")
        return tensor
    return LazyTensors(tensors, read, lambda name: shape_of(tensors, name))


def _misfit(name: str, model: LoadedModel, source: LoadedModel, base: LoadedModel) -> Optional[str]:
    """Why a tensor of `model` cannot be merged, or None if it can. `source` is what the model came from."""
    size = shape_of(model.state_dict, name) if name in model.state_dict else None
    if size is None:
        return "it has no such tensor"
    for other, who in ((base, "the base"), (source, "its base")):
        if name not in other.state_dict:
            return f"{who} {label(other.path)} has no such tensor"
        if shape_of(other.state_dict, name) != size:
            return f"its shape is {list(size)}, {who} has {list(shape_of(other.state_dict, name))}"
    return None


def _merge_tensors(
    base_m: LoadedModel, loaded: List[LoadedModel], sources: List[LoadedModel], weights: Sequence[float],
    method: str, settings: Dict[str, Any], like: LoadedModel,
) -> Tuple[Dict[str, "torch.Tensor"], set, List[Tuple[str, str]], dict]:
    """Merge the encoders, and the classifiers too if the result is to be like one of the fine-tunes.

    Returns the tensors of the merged model, the names of those that were merged, what was left out
    and why, and the method's own numbers.
    """
    layout, head = like.layout, like.head
    everyone = [base_m, *loaded]
    skipped = [(n, f"{label(m.path)}: {why}") for m in everyone for n, why in m.left_out]
    encoder = [n for n in sorted(layout.encoder) if any(n in m.state_dict for m in everyone)]
    with_head: List[str] = []           # what is merged together with the classifiers
    if like is base_m or head is None:
        skipped += [(n, f"{label(m.path)}: classifiers were not merged") for m in (loaded if head else everyone)
                    if m.head for n in m.head.shapes]
    else:
        with_head += head.shapes
    if head is not None and head.kind == "model":
        # RoBERTa's classifier reads the last hidden state itself, so full checkpoints have no pooler. BERT's
        # reads the pooler. If the base lacks one, there is nothing to compare it with, as for the classifier.
        skipped += [(n, "the classifier does not use it") for n in encoder if n not in layout.in_full]
        encoder = [n for n in encoder if n in layout.in_full]
        if with_head:
            with_head += [n for n in encoder if n not in base_m.state_dict
                          and all(n in m.state_dict for m in loaded)]
            encoder = [n for n in encoder if n not in with_head]

    vectors = []
    for m, source in zip(loaded, sources):
        problems = {n: _misfit(n, m, source, base_m) for n in encoder}
        skipped += [(n, f"{label(m.path)}: {why}") for n, why in problems.items() if why]
        vectors.append(_only_numbers(_compute_task_vector(
            m.state_dict, source.state_dict, [n for n, why in problems.items() if why is None]), m, source))
    start = _only_numbers(LazyTensors([n for n in encoder if n in base_m.state_dict], base_m.state_dict.__getitem__,
                                      lambda n: shape_of(base_m.state_dict, n)), base_m)
    with _progress("Merging tensors") as update:
        merged, stats = _run_method(method, start, vectors, weights, settings, layout, update)
    if with_head:
        merged.update(_merge_heads(base_m, loaded, sources, weights, method, settings, with_head))
    elif head is not None:
        kept = _only_numbers(base_m.state_dict, base_m)
        merged.update({n: kept[n] for n in head.shapes})
    skipped += [(n, f"{label(base_m.path)}: the fine-tuned models do not have this part") for n in base_m.state_dict
                if n in base_m.layout.encoder and n not in layout.encoder]
    changed = {n for v in vectors for n in v} | set(with_head)
    numbers = {k: v for k, v in stats.items() if k not in (*settings, "method", "weights", "num_steps", "lr")}
    return merged, changed, skipped, numbers


def _merge_heads(
    base_m: LoadedModel, loaded: List[LoadedModel], sources: List[LoadedModel], weights: Sequence[float],
    method: str, settings: Dict[str, Any], names: Sequence[str],
) -> Dict[str, "torch.Tensor"]:
    """Merge the trained classifiers, as in the paper's code: a classifier has no pre-trained counterpart,
    so its own values are the task vector. Only if every base is itself a classifier of the same kind and
    size is there a real difference to take."""
    torch = _lazy_torch()
    first = loaded[0].state_dict
    zeros = {n: torch.zeros(shape_of(first, n), dtype=first[n].dtype) for n in names}
    has_same = [b.head is not None and b.head.kind == loaded[0].head.kind
                and all(n in b.state_dict and shape_of(b.state_dict, n) == shape_of(first, n) for n in names)
                for b in [base_m, *sources]]
    start, *origins = [_only_numbers(b.state_dict, b) if all(has_same) else zeros for b in [base_m, *sources]]
    if "seed" in settings:
        settings = {**settings, "seed": settings["seed"] + 1337}        # other masks than the encoder's
    merged, _ = _run_method(method, {n: start[n] for n in names},
                            [_only_numbers(_compute_task_vector(m.state_dict, origin, names), m, source)
                             for m, origin, source in zip(loaded, origins, sources)],
                            weights, settings, loaded[0].layout)
    return merged


def _stitch_layers(
    base_m: LoadedModel, loaded: List[LoadedModel], settings: Dict[str, Any],
) -> Tuple[Dict[str, "torch.Tensor"], set, List[Tuple[str, str]], dict]:
    """Run the architecture merge. Returns the same four things as `_merge_tensors`."""
    try:
        _encoder_layer_prefixes(base_m.state_dict)
    except ValueError:
        raise UserError("--method architecture swaps the layers of BERT and RoBERTa style encoders, and "
                        f"{label(base_m.path)} is built differently. Use one of the other methods.")
    eval_fn = _build_architecture_eval_fn(
        base_m, settings["eval_data"], limit=settings["eval_limit"], batch_size=settings["eval_batch_size"],
        max_length=settings["eval_max_length"], device=settings["device"], task=settings["task"])
    with _progress("Trying layer swaps") as update:
        merged, stats = architecture_greedy_merge(
            base_m.state_dict, [_only_numbers(m.state_dict, m) for m in loaded], eval_fn, progress_cb=update)
    swapped = [f"{stats['layer_prefix']}{i}." for i, winner in enumerate(stats["layer_winners"])
               if winner >= 0]
    if not swapped:
        logger.warning(f"No layer swap scored better than {label(base_m.path)} alone, so the merged model is "
                       "the same as its base.")
    changed = {n for n in merged if any(n.startswith(p) for p in swapped)}
    skipped = [(n, f"{label(base_m.path)}: {why}") for n, why in base_m.left_out]
    numbers = {k: v for k, v in {**stats, **eval_fn.meta}.items() if k != "method"}
    return merged, changed, skipped, numbers


# ---------------------------------------------------------------------------
# Model cards
# ---------------------------------------------------------------------------

_PRINT_SCORES = "print(logits.softmax(dim=-1))       # one row per example, one column per class"

# How to use each kind of folder that MergeSE writes, without MergeSE: (what to know, code). `_how_to_load` fills in
# ENCODER_CLASS.
_LOAD_FULL = "", f'''import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

folder = "."        # the folder with this model
tokenizer = AutoTokenizer.from_pretrained(folder)
model = AutoModelForSequenceClassification.from_pretrained(folder).float().eval()

# Two lists for a model that compares pairs of code, one list for a model that reads single pieces.
batch = tokenizer(["int f(int a) {{ return a; }}"], ["int g(int b) {{ return b; }}"],
                  padding=True, truncation=True, max_length=512, return_tensors="pt")
with torch.no_grad():
    logits = model(**batch).logits
{_PRINT_SCORES}'''

_LOAD_WITH_HEAD_FILE = (
    f"The classifier is in its own file, {HEAD_FILE}. AutoModelForSequenceClassification does not read that file and "
    "would add an untrained classifier. Load the model like this instead."), f'''import torch
from safetensors.torch import load_file
from transformers import ENCODER_CLASS, AutoTokenizer

folder = "."        # the folder with this model
tokenizer = AutoTokenizer.from_pretrained(folder)
encoder = ENCODER_CLASS.from_pretrained(folder).float().eval()
head = load_file(f"{{folder}}/{HEAD_FILE}")

# Two lists for a model that compares pairs of code, one list for a model that reads single pieces.
batch = tokenizer(["int f(int a) {{ return a; }}"], ["int g(int b) {{ return b; }}"],
                  padding=True, truncation=True, max_length=512, return_tensors="pt")
with torch.no_grad():
    out = encoder(**batch)
    logits = out.last_hidden_state[:, 0] @ head["weight"].float().T + head["bias"].float()
{_PRINT_SCORES}'''

_LOAD_ENCODER = "This model is an encoder. It has no classifier, so it gives no scores by itself.", '''import torch
from transformers import ENCODER_CLASS, AutoTokenizer

folder = "."        # the folder with this model
tokenizer = AutoTokenizer.from_pretrained(folder)
encoder = ENCODER_CLASS.from_pretrained(folder).float().eval()
batch = tokenizer(["int f(int a) { return a; }"], padding=True, truncation=True, max_length=512,
                  return_tensors="pt")
with torch.no_grad():
    vectors = encoder(**batch).last_hidden_state[:, 0]
print(vectors.shape)                # one row per example'''


# The same for a file that a model was exported to. `_how_to_run` fills in the words in capitals.
_RUN_FILE = {"onnx": '''import onnxruntime
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(FOLDER)
session = onnxruntime.InferenceSession(FILE)

# Two lists for a model that compares pairs of code, one list for a model that reads single pieces.
batch = tokenizer(["int f(int a) { return a; }"], ["int g(int b) { return b; }"],
                  padding=True, truncation=True, max_length=512, return_tensors="np")
output = session.run(None, {name: batch[name] for name in [INPUTS]})[0]
PRINT''', "torchscript": '''import torch
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(FOLDER)
model = torch.jit.load(FILE)

# Two lists for a model that compares pairs of code, one list for a model that reads single pieces.
batch = tokenizer(["int f(int a) { return a; }"], ["int g(int b) { return b; }"],
                  padding=True, truncation=True, max_length=512, return_tensors="pt")
with torch.no_grad():
    output = model(*[batch[name] for name in [INPUTS]])
PRINT'''}


def _typed(value: Any) -> str:
    """A setting as a person would type it, without losing digits: 20 and not 20.0, but all of 0.123456789."""
    return f"{value:g}" if isinstance(value, float) and float(f"{value:g}") == value else str(value)


def _how_to_load(model: LoadedModel) -> Dict[str, str]:
    """What to know (`text`, may be empty) and the Python `code` for people who use the model without MergeSE."""
    kind = model.head.kind if model.head else "none"
    text, code = {"none": _LOAD_ENCODER, "model": _LOAD_FULL, "file": _LOAD_WITH_HEAD_FILE}[kind]
    # AutoModel opens every encoder but the half of an encoder-decoder: it would want a decoder, too.
    name = model.layout.reader_class.__name__
    name = name if name.endswith("EncoderModel") else "AutoModel"
    code = code.replace("ENCODER_CLASS", name)
    if kind == "none" and model.layout.has_decoder:
        # Some have a layer of their own that turns the output into text, and MergeSE does not merge it. Transformers 5
        # says so under the second name.
        apart = any(model.raw_config.get(key) is False for key in ("tie_word_embeddings", "scale_decoder_outputs"))
        text = ("This model has an encoder and a decoder, but no classifier, so it gives no scores by itself. The code "
                "makes a vector of each example. " + (
                    "The layer that turns its output into text is not in it." if apart else
                    "If the models were trained to write text, open this one with AutoModelForSeq2SeqLM instead of "
                    f"{name}."))
    if model.head is not None and not chooses_one_class(model):     # softmax over a single output is always 1
        code = code.replace(_PRINT_SCORES, "print(logits)       # one row per example")
    tokenizer, _ = find_tokenizer(model)
    runs = model.layout.full_class if kind == "model" else model.layout.reader_class
    inputs = [n for n in inputs_of(model, model.head, tokenizer) if _takes(runs, n)] if tokenizer is not None else []
    return _for_this_model(model, text, code, tokenizer, inputs)


def _how_to_run(runner: Runner, fmt: str, file: Path, alone: bool) -> Dict[str, str]:
    """The same for a file that the model was exported to, `alone` or into a folder with the tokenizer."""
    model, code, text = runner.model, _RUN_FILE[fmt], ""
    if alone:
        lender = pretrained_id(model.recorded_base) if model.tokenizer_folder else None         # see find_tokenizer
        source = lender or hub_id(model.path) or str(Path(model.path).expanduser())
        tokenizer, _, changes = _own_tokenizer(model.tokenizer_folder or model.folder)
        text = "The tokenizer is not part of this file. " + (
            f"The code takes it from {label(source)}{', the model it was made from' * bool(lender)}. To get both "
            "together, export to a folder." if not changes else
            f"transformers misreads that of {label(source)}, so export the model to a folder, which gets one that it "
            "reads, and put the name of that folder into the code.")
        folder, path = json.dumps("path/to/that/folder" if changes else source), json.dumps(str(file))
    else:
        code = code.replace("tokenizer = ", 'folder = "."        # the folder with this model\ntokenizer = ')
        folder, path, tokenizer = "folder", f'f"{{folder}}/{file.name}"', _own_tokenizer(file.parent).tok
    words = {
        "FOLDER": folder, "FILE": path, "INPUTS": ", ".join(f'"{name}"' for name in runner.inputs),
        "PRINT": "print(output[:, 0])                 # one vector per example" if runner.head is None else
                 "print(output.argmax(-1))            # the class of each example" if chooses_one_class(model) else
                 "print(output)                       # one row per example"}
    code = re.sub("|".join(words), lambda word: words[word[0]], code)
    return _for_this_model(model, text, code, tokenizer, runner.inputs)


def _for_this_model(model: LoadedModel, text: str, code: str, tokenizer: Any, inputs: Sequence[str]) -> Dict[str, str]:
    """The help for loading, with what only some models need. `tokenizer` is what the code opens, and `inputs` what the
    model gets from it."""
    if tokenizer is not None:
        opened = line = re.search(r"^tokenizer = .*\n", code, re.M)[0]
        if set(inputs) != set(tokenizer.model_input_names):     # it makes more than that, or no attention mask
            line = line.replace(")\n", f", model_input_names={json.dumps(list(inputs))})\n")
        if padding := padding_to_name(model, tokenizer):
            line += f"tokenizer.pad_token = {padding!r}       # the one it was trained with\n"
        if tokenizer.padding_side != (side := padding_side(model, model.head)):
            line += f'tokenizer.padding_side = "{side}"      # on the other side, it changes the scores\n'
        code = code.replace(opened, line)
    if (model.layout.max_tokens or 512) < 512:
        code = code.replace("max_length=512", f"max_length={model.layout.max_tokens}")
    if order := model.head and model.head.order:
        code = code.replace("output.argmax(-1))     ", f"[{order}[i] for i in output.argmax(-1)])")
        code = code.replace("one column per class", f"one column per class: {', '.join(map(str, order))}")
    if model.head is not None and not chooses_one_class(model):
        text += ("\n\n" if text else "") + (
            "This model does not choose one class per example, so the code prints its raw output. If it was trained "
            "with a sigmoid, the sigmoid of these numbers gives the probabilities.")
    return {"text": text, "code": code}


# Said of a merged model without a classifier, in the terminal and in its card.
_NO_LENDER = ("None of the models has a trained classifier that MergeSE can use, so the result cannot be tested yet. "
              "Train one on top of it, or use --head-from with a fine-tuned model of the same architecture")


def _loading_section(how: Mapping[str, str], to_test: str = "") -> List[str]:
    """`to_test` says whose classifier can be borrowed, if the model has none and this is all that a test takes."""
    lines = ["## How to load it", ""] + ([how["text"], ""] if how["text"] else [])
    if to_test:
        lines += [f"{to_test}:", "",
                  "    mergese evaluate <this folder> --head-from <fine-tuned model> --test-file <your data.csv>", ""]
    return [*lines, "```python", how["code"], "```", ""]


def _for_others(value: Any, names: Mapping[str, str]) -> Any:
    """A message, or a whole report, with short names in the place of paths, which mean nothing on another computer."""
    if isinstance(value, dict):
        return {key: _for_others(v, names) for key, v in value.items()}
    if isinstance(value, list):
        return [_for_others(v, names) for v in value]
    if not isinstance(value, str) or value in names:
        return names.get(value, value)
    for ref in sorted(names, key=len, reverse=True):
        if label(ref) != names[ref]:
            value = re.sub(rf"(?<![\w./~-]){re.escape(label(ref))}(?![\w-])", names[ref].replace("\\", r"\\"), value)
    return value


def _to_repeat(path: str, name: str) -> str:
    """How the command in a model card and the report next to it call a file or folder. Relative paths stay as they
    were typed, so that the command works again in the same place. Other paths are nobody else's business."""
    return name if path.startswith(("/", "~")) or ".." in Path(path).parts else path


def _went_into(base: str, rows: Iterable[Mapping[str, Any]]) -> List[str]:
    """The base of a merge, and the models in these rows of its report with their own bases."""
    return list(dict.fromkeys([base, *(r[key] for key in ("source_base", "model") for r in rows if r[key])]))


def _names_for_others(report: Dict[str, Any], on_record: Sequence[str]) -> Dict[str, str]:
    """{path or Hub id: short name} for all models and files that the report of a merge names. `on_record` are the
    models that the fine-tuned ones say they were made from."""
    refs, data = _went_into(report["base"], report["models"]), report["parameters"].get("eval_data")
    return {**{ref: short_names([ref])[0] for ref in on_record}, **dict(zip(refs, short_names(refs))),
            **({data: _to_repeat(data, Path(data).name)} if data else {})}


def _write_report(out: Path, report: Dict[str, Any], names: Mapping[str, str]) -> None:
    """Write the report into the folder of a merged model. People publish this folder, so paths get the `names`. The
    report for --json-out has the full paths. MergeSE itself goes by `recorded_base`, and could take pretrained/codebert
    for a model on the Hub: of a folder, only the last part is left."""
    origin = report["recorded_base"]
    _write_json(out / REPORT_FILE,
                {**_for_others(report, names), "recorded_base": origin and short_names([origin])[0]})


def _merge_card(output: str, report: Dict[str, Any], merged: LoadedModel, named: Mapping[str, str]) -> str:
    """The README.md of a merged model: what it is, how to load it, how to make it again. `named` holds the names that
    _names_for_others gives."""
    rows = report["models"]
    parts = [r for r in rows if r["weight"] != 0]
    whole_layers = report["method"] == "architecture"
    names, base = [named[r["model"]] for r in parts], named[report["base"]]
    if whole_layers and base not in names:          # a layer swap starts from a fine-tuned model
        names.insert(0, base)
    typed = {ref: _to_repeat(ref, name) for ref, name in named.items()}

    command = ["mergese", "merge", *(typed[r["model"]] for r in rows), "--base", typed[report["base"]], "--method",
               report["method"]]
    if len({r["weight"] for r in rows}) > 1:
        command += ["--weights", ",".join(_typed(r["weight"]) for r in rows)]
    if not whole_layers and any(r["source_base"] != report["base"] for r in rows):
        for r in rows:
            command += ["--source-base", "-" if r["source_base"] == report["base"] else typed[r["source_base"]]]
    for name, value in report["parameters"].items():
        command += ["--" + name.replace("_", "-"), typed[value] if name == "eval_data" else _typed(value)]
    if report["head"]["status"] != "merged" and not whole_layers:
        command.append("--encoder-only")
    command += ["--output", _to_repeat(output, Path(output).name)]

    settings = "".join(f", {k} {_typed(v)}" for k, v in report["parameters"].items() if k != "eval_data")
    # The Hub links the card to these models.
    hub_ids = list(dict.fromkeys(filter(None, map(hub_id, _went_into(report["base"], parts)))))
    lines = ["---", "library_name: transformers"]
    if hub_ids:
        lines += ["base_model:", *(f"- {ref}" for ref in hub_ids)]
    lines += ["tags:", "- merge", "- mergese", "---", "",
              "# " + " + ".join(names), "",
              f"Made from {len(names)} fine-tuned model{'s' * (len(names) != 1)} with "
              f"[MergeSE](https://github.com/srlabUsask/MergeSE) {report['mergese_version']}, without any "
              "further training.", ""]
    if whole_layers:
        lines += [f"- {name}" for name in names]
    else:
        lines += ["| Model | Compared with | Weight |", "|---|---|---|",
                  *(f"| {named[r['model']]} | {named[r['source_base']]} | {_typed(r['weight'])} |" for r in parts)]
    lines += ["",
              f"- Base: {base}",
              f"- Method: {report['method']}{settings}",
              f"- Classifier: {_for_others(report['head']['reason'], named)}",
              f"- Tensors: {report['tensors']['merged']} merged, {report['tensors']['kept_from_base']} kept "
              f"from the base, {report['tensors']['skipped_total']} left out (see `{REPORT_FILE}`)"]
    if report["hub_versions"]:
        lines.append("- Versions on Hugging Face: " + ", ".join(map(" ".join, report["hub_versions"].items())))
    lines.append("")
    if report["warnings"]:
        lines += ["MergeSE gave these warnings:", "", *(f"- {_for_others(w, named)}" for w in report["warnings"]), ""]
    lines += ["The scores of the models above do not hold for this one. Measure it on your own data"
              + (", but not with the data that chose its layers" if whole_layers else "")
              + (":" if report["can_evaluate"] else "."), ""]
    if report["can_evaluate"]:
        lines += ["    mergese evaluate <this folder> --test-file <your data.csv>", ""]
    if report["evaluate_problem"]:
        lines += [report["evaluate_problem"], ""]
    lenders = [named[r["model"]] for r in parts if r["has_head"]]
    if merged.head or report["evaluate_problem"]:
        to_test = ""
    elif lenders:
        to_test = "To test it, borrow the classifier of " + (
            "one of the fine-tuned models" if len(lenders) == len(parts) else " or ".join(lenders))
    else:
        to_test = _NO_LENDER
    lines += [*_loading_section(report["how_to_load"], to_test),
              "## How to make it again", "", "    " + shlex.join(command), ""]
    if not all(map(hub_id, _went_into(report["base"], rows))):
        lines += ["Names that are not on the Hugging Face Hub stand for folders. Put the paths of yours in their "
                  "place.", ""]
    return "\n".join(lines)


def save_merged_checkpoint(base_path: str, state_dict: Mapping, output_dir: str,
                           prefer_safetensors: bool = True) -> str:
    """Write tensors that somebody's own code merged as a model folder like `base_path`: with its config, its tokenizer
    and its trained classifier, if it has one. Tensors that `state_dict` lacks are taken from the base. An earlier merge
    in the folder is replaced.

    `prefer_safetensors` is there for scripts written for 2.0.0. No other format is written any more."""
    started, out = time.time(), _output_folder(output_dir, [base_path], replace_merge=True)
    with _folder_for_result(out), _noted_warnings() as notes:
        base = load_model(base_path, with_tokenizer=False)
        own = {n: n for n in base.state_dict if n in state_dict}
        places, left = _canonical_names([n for n in state_dict if n not in own], base.layout)
        places = {**places, **own}
        left += [stored for n, stored in places.items() if n not in base.state_dict]
        if left:
            logger.warning(f"{label(base_path)} has no such tensors, so they were not saved: {_listed(sorted(left))}.")
        # They are read before an earlier merge makes way, because they may come from it.
        tensors = {n: state_dict[places[n]] if n in places else base.state_dict[n] for n in base.state_dict}
        for n, t in tensors.items():
            if not isinstance(t, _lazy_torch().Tensor):
                raise UserError(f"{places[n]} is of the type {type(t).__name__}, and not a tensor of PyTorch.",
                                "Turn it into one with torch.as_tensor(...).")
            if tuple(t.shape) != shape_of(base.state_dict, n):
                raise UserError(f"{places[n]} has the shape {list(t.shape)}, and not "
                                f"{list(shape_of(base.state_dict, n))} as in the base.")
        with _new_contents(out):
            save_model(out, tensors, base, base, made_from=base.origin)
            # The report is what tells a merge from a trained model when the next one is to be saved here.
            report = _report("merge", started, notes, base=str(base_path), recorded_base=base.origin,
                             hub_versions=hub_versions([base]), layers_chosen_on=_layers_chosen_on(base),
                             **_list_files(_own_files(out)))
            name = _to_repeat(str(base_path), short_names([base_path])[0])
            _write_report(out, report, {str(base_path): name})
    return str(output_dir)


# ---------------------------------------------------------------------------
# Inspecting checkpoints before a merge
# ---------------------------------------------------------------------------

VERDICTS = {
    "COMPATIBLE": "These models can be merged.",
    "RISKY": "These models can be merged, but read the reasons first.",
    "INCOMPATIBLE": "These models cannot be merged.",
}


def inspect_models(models: Sequence[str], base: Optional[str] = None,
                   source_bases: Optional[Sequence[Optional[str]]] = None) -> Dict[str, Any]:
    """Check whether checkpoints can be merged and return the inspection report.

    With `base`, it also compares what fine-tuning changed in each model. `source_bases` holds, for each model, the
    pre-trained model it was fine-tuned from; None stands for `base`."""
    started = time.time()
    models, base = [from_address(m) for m in models], base and from_address(base)
    if len(models) < 2:
        raise UserError("inspect compares models, so it needs at least 2 of them.")
    own_bases = _own_bases(models, source_bases)
    if any(own_bases) and not base:
        raise UserError("--source-base is for models that were fine-tuned from something else than the common base, so "
                        "it needs --base, too.")
    with _noted_warnings() as notes:
        base_m, loaded, sources = _open_inputs(models, base, own_bases)
        bases = {id(m): m for m in [base_m, *sources] if m}.values()
        problem = _obstacle(loaded, base_m, sources) or _broken_weights([*loaded, *bases])
        deltas = []
        if base_m and not problem:
            encoder = [n for n in base_m.state_dict if n in base_m.layout.encoder]
            deltas = [_compute_task_vector(m.state_dict, source.state_dict,
                                           [n for n in encoder if not _misfit(n, m, source, base_m)])
                      for m, source in zip(loaded, sources)]
        pairs = []
        together = list(itertools.combinations(zip(models, deltas), 2))
        with _progress("Comparing models") as update:
            for (name_a, a), (name_b, b) in together:
                pairs.append({"a": name_a, "b": name_b, **_compare((a[n], b[n]) for n in a if n in b)})
                update(len(pairs), len(together))
        verdict, reasons = _verdict(loaded, base_m, sources, own_bases, problem)

        warn_of_doubts(*loaded)
        about = []
        for i, m in enumerate(loaded):
            about.append({
                "path": m.path,
                "model_type": m.config.get("model_type"),
                "hidden_size": m.hidden_size,
                "num_hidden_layers": m.num_hidden_layers,
                "vocab_size": m.tokenizer_vocab_size or m.config.get("vocab_size"),
                "tokenizer_signature": m.tokenizer_signature,
                "architectures": m.architectures,
                "num_labels": m.head.num_labels if m.head else None,
                "has_head": m.head is not None,
                "recorded_base": m.recorded_base,
                "source_base": own_bases[i] or base,
            })
            if deltas:
                encoder_size = sum(n in m.layout.encoder for n in m.state_dict)
                about[-1]["shared_tensors"] = len(deltas[i])
                about[-1]["skipped_tensors"] = len(m.left_out) + encoder_size - len(deltas[i])
        return _report("inspect", started, notes, verdict=verdict, reasons=reasons, models=about, pairs=pairs,
                       base=base, hub_versions=hub_versions([*loaded, *bases]))


def _broken_weights(models: Sequence[LoadedModel]) -> Optional[str]:
    """What `mergese merge` says about the first model with weights that are not numbers, None if all are fine."""
    with _progress("Reading weights") as update:
        for i, m in enumerate(models, start=1):
            # A classifier inside a model may not use the encoder's pooler, and then nothing reads it.
            inside = m.head is not None and m.head.kind == "model"
            used = [n for n in m.state_dict if not inside or n in m.layout.in_full or n in m.head.shapes]
            numbers = _only_numbers(m.state_dict, m)
            try:
                for name in used:
                    numbers[name]
            except UserError as e:
                return e.message
            update(i, len(models))
    return None


def _verdict(loaded: Sequence[LoadedModel], base_m: Optional[LoadedModel], sources: Sequence[LoadedModel],
             own_bases: Sequence[Optional[str]], problem: Optional[str]) -> Tuple[str, List[str]]:
    """The verdict on a merge of these models, and the sentences that explain it.

    INCOMPATIBLE is what `mergese merge` refuses; RISKY is what it does with a warning.
    """
    if problem:
        return "INCOMPATIBLE", [problem]
    concerns = _concerns(loaded, base_m, sources, own_bases)
    if concerns:
        return "RISKY", concerns
    first = loaded[0]
    fine = [f"Same architecture: {first.config.get('model_type')} with {first.num_hidden_layers} "
            f"layer{'s' * (first.num_hidden_layers != 1)} of size {first.hidden_size}.",
            "Same tokenizer, so they read code the same way." if all(m.tokenizer_signature for m in loaded) else
            "Same tokenizer, going by the model that they were fine-tuned from.",
            f"All have the same kind of trained classifier ({first.head.classes}), so the classifiers can be "
            "merged too." if first.head else
            "None of them has a trained classifier, so the merged model will not have one, either."]
    if any(own_bases):
        fine.append("Each model was compared with its own base, as in a merge with the same --source-base options.")
    elif all(m.recorded_base and same_model(m.recorded_base, first.recorded_base) for m in loaded):
        fine.append(f"All were fine-tuned from {first.recorded_base}.")
    return "COMPATIBLE", fine


# ---------------------------------------------------------------------------
# Evaluating a model
# ---------------------------------------------------------------------------

def evaluate_model(
    model: str,
    test_file: str,
    task: str = "clone_detection",
    head_from: Optional[str] = None,
    batch_size: int = 32,
    max_length: Optional[int] = None,
    device: Optional[str] = None,
    limit: int = 0,
    metric: str = "auto",
) -> Dict[str, Any]:
    """Score a trained classifier on a CSV file (code1,code2,label or code,label) and return the report.

    `head_from` names a fine-tuned model whose classifier is put on top of `model`'s encoder.
    `max_length` is in tokens; None means 512, or less if the model cannot read that much.
    """
    started = time.time()
    model, test_file, head_from = from_address(model), from_address(test_file), head_from and from_address(head_from)
    task, metric, limit, batch_size, max_length = _checked(
        task=task, metric=metric, limit=limit, batch_size=batch_size, max_length=max_length).values()
    with _noted_warnings() as notes:
        spec = get_task(task)
        device = _pick_device(device)
        runner, examples = _open_test(model, test_file, limit, head_from)
        runner.to(device)
        chosen = examples.sha256 in _layers_chosen_on(runner.model)
        if chosen:
            logger.warning(f"{label(model)} has layers that were chosen because they scored well on rows of "
                           f"{examples.path.name}, so its score on this data is too good. Test it on data that was not "
                           "used to choose them.")
        if spec and spec.input_kind not in ("auto", examples.kind):
            kinds = {"pair": "pairs of code", "single": "single pieces of code"}
            logger.warning(f"{examples.path.name} holds {kinds[examples.kind]}, but the task {task} is about "
                           f"{kinds[spec.input_kind]}. The file is scored as it is. If the model was trained "
                           "for another task, name that with --task.")
        mode = _metric_mode(task, metric, runner, examples)
        max_length = _fit_length(runner, max_length)
        predicted: List[int] = []
        truncated = 0
        with _progress("Scoring examples") as update:
            for texts in examples.batches(batch_size):
                truncated += sum(n > max_length for n in runner.lengths(texts))
                predicted += runner.predict(runner.encode(texts, max_length))
                update(len(predicted), len(examples))
        names = examples.class_names
        scores = _compute_metrics(examples.labels, predicted, mode, examples.positive)
        doubt, why = _doubt(runner.head, examples, predicted, scores)
        if why:
            logger.warning(why)
        return _report(
            "evaluate", started, notes,
            model=model,
            **scores,
            **_positive_class(mode, examples),
            n_examples=len(examples),
            n_available=examples.available,
            first_rows_only=examples.first_rows_only,
            truncated_examples=truncated,
            max_length=max_length,
            head=f"from:{label(head_from)}" if head_from else "own",
            doubt=doubt,
            layers_chosen_on_this_data=chosen,
            task=task,
            dataset=test_file,
            pair_mode=examples.kind == "pair",
            device=device,
            hub_versions={**hub_versions([runner.model, runner.lender]), **examples.hub_versions},
            **({"label_names": {str(i): name for i, name in sorted(names.items())}} if names else {}),
        )


# ---------------------------------------------------------------------------
# Exporting a model
# ---------------------------------------------------------------------------

# How far an exported model's outputs may be from the original's. Rounding alone stays below 1e-4.
_EXPORT_TOLERANCE = 1e-3

# Bytes of weights that fit in one ONNX file: the format ends at 2^31. Torch would write many files then.
_ONNX_LIMIT = 2_100_000_000

# Inputs of different lengths, so that a model that only fits the example it was traced with is caught.
_EXPORT_PROBES = ("int add(int a, int b) { return a + b; }", "x = 1",
                  "for (int i = 0; i < n; i++) { total += values[i] * weights[i]; }\n" * 8)


# The formats that the name of a file already tells.
_ENDINGS = {".onnx": "onnx", ".pt": "torchscript", ".pts": "torchscript", ".ts": "torchscript"}


def export_model(model: str, output: str, fmt: Optional[str] = None,
                 max_length: Optional[int] = None) -> Dict[str, Any]:
    """Write a model for use elsewhere, check that it still gives the same results, and return the report.

    `output` is a new or empty folder for the format "huggingface". For "onnx" and "torchscript" it is a new file, or a
    folder that also gets the tokenizer and the code to run the file: an empty one, or a new one if there is a slash at
    the end. Without `fmt`, the ending of `output` decides. `max_length` is the number of tokens in the longest example
    that the export is checked with.
    """
    started = time.time()
    model, output = from_address(model), str(output)
    meant = _ENDINGS.get(Path(output).suffix.lower())
    fmt = fmt or meant or "huggingface"
    if fmt not in ("huggingface", *_WRITERS):
        raise UserError(f"There is no export format {fmt}. Choose one of: huggingface, {', '.join(_WRITERS)}.")
    if meant not in (None, fmt):
        raise UserError(f"--format {fmt} does not fit the name {output}: this ending stands for {meant}. Choose "
                        "another name, or leave --format out.")
    max_length = _checked(max_length=max_length)["max_length"]
    _check_export_tools(fmt)
    out = file = openable(Path(output).expanduser())
    if fmt in _WRITERS and not known_to_torch(out):
        raise UserError(f"PyTorch only knows names in UTF-8, but Python uses {sys.getfilesystemencoding()} for "
                        f"{output}. Set the environment variable PYTHONUTF8=1.")
    alone = fmt in _WRITERS and not out.is_dir() and not output.endswith(("/", os.sep))
    if fmt in _WRITERS and not alone:
        file = out / _WRITERS[fmt][0]
        _output_folder(output, [model], or_else="" if file.exists() else
                       f", or give the name of the file to write, such as {file}")
    elif not alone:
        _output_folder(output, [model])
    elif out.exists():
        raise UserError(f"There is already a file {output}. Choose another name.")

    with _folder_for_result(out.parent if alone else out), _noted_warnings() as notes:
        runner = Runner(load_model(model, with_tokenizer=False))
        if runner.head is None:
            logger.warning(f"{label(model)} has no trained classifier that MergeSE can use ({runner.model.no_head}), "
                           "so the export gives the encoder's hidden states and no scores.")
        warn_of_doubts(runner.model)
        texts = [(t, t[::-1]) for t in _EXPORT_PROBES]
        length = _fit_length(runner, max_length)
        probes = [runner.encode(rows, length) for rows in ([texts[0]], texts[:2], texts)]
        if fmt == "huggingface":
            difference: Optional[float] = _export_folder(runner, out, probes)
        elif alone:
            difference = _WRITERS[fmt][1](runner, file, probes)
        else:
            difference = _export_with_tokenizer(runner, fmt, file, probes)
        return _report(
            "export", started, notes,
            model=model,
            format=fmt,
            output_kind="logits" if runner.head else "embeddings",
            includes_head=runner.head is not None,
            can_evaluate=fmt == "huggingface" and runner.head is not None and chooses_one_class(runner.model),
            num_labels=runner.head.num_labels if runner.head else None,
            inputs=runner.inputs,
            how_to_load=_how_to_run(runner, fmt, file, alone) if fmt in _WRITERS else
            _how_to_load(load_model(str(out), with_tokenizer=False)),
            hub_versions=hub_versions([runner.model]),
            check={"compared_with_pytorch": difference is not None, "max_difference": difference},
            **_list_files([out] if alone else _own_files(out)),
        )


def _check_export_tools(fmt: str) -> None:
    """Refuse at once what cannot work, before a model is loaded for nothing."""
    if fmt == "onnx":
        missing = [name for name in ("onnx", "onnxscript", "onnxruntime") if not find_spec(name)]
        needed = [name for name in missing if name != "onnxruntime"]        # torch's exporter imports onnxscript, too
        if needed:
            raise UserError(f"ONNX export needs the Python package{'s' * (len(needed) > 1)} {' and '.join(needed)}"
                            f"{', and onnxruntime to check the result' * (needed != missing)}. Install with: "
                            f"pip install {' '.join(missing)}")
    if fmt == "torchscript" and not hasattr(_lazy_torch().jit, "trace"):
        version = _lazy_torch().__version__.split("+")[0]
        raise UserError(f"PyTorch {version} can no longer write TorchScript files. Export to ONNX instead, "
                        'or install an older PyTorch (pip install "torch<2.16").')


def _furthest(runner: Runner, run: Callable, probes: Sequence[Dict[str, "torch.Tensor"]]) -> float:
    """The largest difference between the outputs of the original model and those of an export."""
    torch = _lazy_torch()
    worst = 0.0
    problem = None
    for batch in probes:
        ours = runner.run(batch)
        # Hidden states: what is computed for padding has no meaning.
        real = batch["attention_mask"].bool() if runner.head is None else ...
        runner.check(ours[real])
        try:
            theirs = torch.as_tensor(run(batch))
        except Exception as e:          # traced with one example, some models only fit inputs of its size
            logger.debug(f"running the exported model failed: {e!r}")
            if lacking(e):
                raise
            theirs = None
        if theirs is None or theirs.shape != ours.shape:
            size = " x ".join(map(str, batch["input_ids"].shape))
            problem = f"cannot read inputs of every size (it fails for {size} tokens)"
            break
        gap = float((ours[real] - theirs[real]).abs().max())
        worst = max(worst, gap if gap == gap else math.inf)
    if worst > _EXPORT_TOLERANCE:
        problem = f"does not give the same results as the original (they differ by up to {worst:.3g})"
    if problem:
        raise _no_export(f"The exported model {problem}, so it was not kept.")
    return worst


def _no_export(problem: str) -> click.ClickException:
    return click.ClickException(
        f"{problem} Please try another --format. If you need this one, report it at "
        f"https://github.com/srlabUsask/MergeSE/issues (torch {_lazy_torch().__version__}, "
        f"transformers {_lazy_transformers().__version__}).")


def _masks_do_not_fit(error: Exception) -> bool:
    """PyTorch cannot follow how transformers 5.4 to 5.8 mask the padding, and how 4.54 to 4.57 do it for GPT-2."""
    version = [int(n) for n in re.findall(r"\d+", _lazy_transformers().__version__)[:2]]
    return ([4, 54] <= version < [5, 0] or [5, 4] <= version < [5, 9]) and any(
        Path(f.filename).name == "masking_utils.py" for f in traceback.extract_tb(error.__traceback__))


@contextmanager
def _refusals_explained(kind: str):
    """PyTorch cannot write all models in all formats, and has many kinds of errors for that."""
    try:
        yield
    except Exception as e:
        if isinstance(e, click.ClickException) or system_problem(e):
            raise
        logger.debug(f"writing {kind} failed: {e!r}")
        if _masks_do_not_fit(e):
            raise click.ClickException(
                f"PyTorch cannot write this model as {kind}, because it cannot follow how transformers "
                f"{_lazy_transformers().__version__}, which is installed, masks the padding. Newer versions do it in "
                'another way: pip install "transformers>=5.9"') from e
        said = (str(e).strip() or type(e).__name__).splitlines()[0].split(". ")[0][:300].rstrip(".")
        raise _no_export(f"PyTorch cannot write this model as {kind} ({said}).") from e


@contextmanager
def _no_onnx_log():
    """PyTorch prints the whole graph of a model that it cannot write, thousands of lines, from C++. In a file, they
    cut our message in two. It means to do that on request only, but switches the log on whenever it exports."""
    api, name = _lazy_torch()._C, "_jit_set_onnx_log_enabled"
    switch = getattr(api, name, None)
    if switch:
        setattr(api, name, lambda enabled: None)
    try:
        yield
    finally:
        if switch:
            setattr(api, name, switch)


@contextmanager
def _finished_file(out: Path):
    """Yield a temporary name to write to. It becomes `out` only if everything went well."""
    part = out.with_name(out.name + ".partial")
    try:
        yield part
        part.replace(out)
    finally:
        part.unlink(missing_ok=True)


def _export_onnx(runner: Runner, out: Path, probes: Sequence[Dict[str, "torch.Tensor"]]) -> Optional[float]:
    torch = _lazy_torch()
    size = sum(p.numel() * p.element_size() for p in runner.module.parameters())
    if size > _ONNX_LIMIT:
        raise UserError(f"An ONNX file can hold 2 GB of weights, and {label(runner.model.path)} has "
                        f"{size / 1e9:.1f} GB. Use --format huggingface or torchscript.")
    name = "logits" if runner.head else "last_hidden_state"
    sizes = {0: "batch", 1: "sequence"}
    with _finished_file(out) as part:
        # Without no_grad(), everything is kept that a training would need: 1 GB more for CodeBERT.
        with torch.no_grad(), _refusals_explained("an ONNX file"), _no_onnx_log():
            torch.onnx.export(
                runner.module, tuple(probes[-1].values()), str(part),
                input_names=runner.inputs, output_names=[name],
                dynamic_axes={**{n: sizes for n in runner.inputs}, name: {0: "batch"} if runner.head else sizes},
                opset_version=17,
                dynamo=False,       # the newer exporter puts the weights in a second file
            )
        os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")     # or newer versions tell Microsoft about their use
        try:
            import onnxruntime
        except ImportError:
            logger.warning("The ONNX file was not checked against the original model, because onnxruntime is "
                           "not installed (pip install onnxruntime).")
            return None
        # By default, it starts a thread for each processor. That takes longer where fewer may be used. And where the
        # system refuses one more thread, it waits for ever.
        alone = onnxruntime.SessionOptions()
        alone.intra_op_num_threads = 1
        session = onnxruntime.InferenceSession(str(part), alone, providers=["CPUExecutionProvider"])
        return _furthest(runner, lambda batch: session.run(None, {n: t.numpy() for n, t in batch.items()})[0],
                         probes)


def _export_torchscript(runner: Runner, out: Path, probes: Sequence[Dict[str, "torch.Tensor"]]) -> float:
    torch = _lazy_torch()
    with _finished_file(out) as part:
        with torch.no_grad(), _refusals_explained("a TorchScript file"):
            traced = torch.jit.trace(runner.module, tuple(probes[-1].values()), strict=False)
            _reserve(part, 10 ** 6 + sum(p.numel() * p.element_size() for p in runner.module.parameters()))
            traced.save(str(part))
        _leave_out_debug_files(part)
        loaded = torch.jit.load(str(part))
        with torch.no_grad():
            return _furthest(runner, lambda batch: loaded(*batch.values()), probes)


def _reserve(path: Path, size: int) -> None:
    """Find out whether the system takes a file of this size. PyTorch's writer aborts the whole program if not."""
    if hasattr(os, "posix_fallocate"):          # not on Windows and macOS
        with path.open("wb") as f:
            try:
                os.posix_fallocate(f.fileno(), 0, size)
            except OSError as e:
                if e.errno in _NO_ROOM:
                    raise


def _leave_out_debug_files(path: Path) -> None:
    """A TorchScript file is a zip file. Next to the program it names the Python files that the program was made
    from, with their folders on this computer. No program needs that, and people publish these files."""
    with _finished_file(path) as part, zipfile.ZipFile(path) as old, zipfile.ZipFile(part, "w") as new:
        for entry in old.infolist():
            if not entry.filename.endswith(".debug_pkl"):
                with old.open(entry) as source, new.open(entry.filename, "w", force_zip64=True) as target:
                    shutil.copyfileobj(source, target, 1024 ** 2)


# The formats of a single file: what it is called in a folder with its tokenizer, and what writes it.
_WRITERS: Dict[str, Tuple[str, Callable[..., Optional[float]]]] = {
    "onnx": ("model.onnx", _export_onnx), "torchscript": ("model.pt", _export_torchscript)}


def _export_with_tokenizer(runner: Runner, fmt: str, file: Path,
                           probes: Sequence[Dict[str, "torch.Tensor"]]) -> Optional[float]:
    """Fill a folder with such a file and with what it takes to run it."""
    model, out = runner.model, file.parent
    with _new_contents(out):
        difference = _WRITERS[fmt][1](runner, file, probes)
        save_settings(out, model, model, made_from=_made_from(model))
        how = _how_to_run(runner, fmt, file, alone=False)
        merged = [f"This is a merged model. {REPORT_FILE} says how it was made.", ""] * _copy_merge_report(model, out)
        _write_card(out, model, [*merged, "## How to run it", "", *([how["text"], ""] if how["text"] else []),
                                 "```python", how["code"], "```", ""])
    return difference


def _export_folder(runner: Runner, out: Path, probes: Sequence[Dict[str, "torch.Tensor"]]) -> float:
    model = runner.model
    with _new_contents(out):
        save_model(out, model.state_dict, model, model, made_from=_made_from(model))
        written, card = load_model(str(out), with_tokenizer=False), model.folder / "README.md"
        if _copy_merge_report(model, out) and card.is_file():       # it says how the model was made, and how to load it
            shutil.copyfile(card, out / "README.md")
        else:
            lender = "a fine-tuned model of the same architecture"
            to_test = "" if model.head else f"To test it, borrow the classifier of {lender}"
            _write_card(out, model, _loading_section(_how_to_load(written), to_test),
                        before=("---", "library_name: transformers", "---", ""))
        return _furthest(runner, Runner(written).run, probes)


def _made_from(model: LoadedModel) -> Optional[str]:
    """The copy of a base remembers which one it is. A fine-tuned model is not what it was made from."""
    return pretrained_id(model.recorded_base) or model.origin


def _copy_merge_report(model: LoadedModel, out: Path) -> bool:
    """Is this a merged model? Then the report that says how it was made goes with it."""
    report = model.folder / REPORT_FILE
    if report.is_file():
        shutil.copyfile(report, out / REPORT_FILE)
    return report.is_file()


def _write_card(out: Path, model: LoadedModel, about: Sequence[str], before: Sequence[str] = ()) -> None:
    lines = [*before, f"# {short_names([str(model.path)])[0]}", "",
             f"Exported with [MergeSE](https://github.com/srlabUsask/MergeSE) {__version__}.", ""]
    if model.recorded_base:
        lines += [f"Made from {short_names([model.recorded_base])[0]}.", ""]
    _write_text(out / "README.md", "\n".join([*lines, *about]))


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

# An empty value of these does no harm: it stands for the default, or MergeSE says that it needs one.
_MAY_BE_EMPTY = ("task", "device", "dataset", "eval_data")


def _check_not_empty(param: click.Parameter, value: Any) -> None:
    """In a script, an empty value comes from a variable whose name is misspelt. If it counted as none, nobody would
    notice."""
    values = value if isinstance(value, tuple) else (value,)
    if param.name not in _MAY_BE_EMPTY and any(isinstance(v, str) and not v.strip() for v in values):
        what = max(param.opts, key=len) if isinstance(param, click.Option) else "The name of a model"
        raise UserError(f"{what} is empty.",
                        "If it comes from a variable in a script, check that this variable is set.")


class _Command(click.Command):
    def parse_args(self, ctx: click.Context, args: List[str]) -> List[str]:
        rest = super().parse_args(ctx, args)
        for param in self.params:
            _check_not_empty(param, ctx.params.get(param.name or ""))
        return rest


class _Commands(click.Group):
    """Makes every failure end with a message that starts with `Error: `, and with the right exit code:
    2 for what the user can fix, 1 for everything else."""
    command_class = _Command

    def invoke(self, ctx: click.Context) -> Any:
        try:
            return super().invoke(ctx)
        except (click.ClickException, click.exceptions.Exit, click.Abort, BrokenPipeError, KeyboardInterrupt,
                SystemExit):
            raise
        except BaseException as e:      # what a library written in Rust raises when it gives up is no Exception
            problem = system_problem(e)
            if problem:
                raise UserError(problem)
            traceback.print_exc()
            raise click.ClickException(
                "MergeSE ran into a problem that it did not expect. Please report it, with the lines above "
                "this one, at https://github.com/srlabUsask/MergeSE/issues.")


def _writable_file(ctx: click.Context, param: click.Parameter, value: Optional[str]) -> Optional[Path]:
    """Find out before the work starts, not after it, that a report cannot be written."""
    _check_not_empty(param, value)
    if value is None:
        return None
    path = Path(value).expanduser()
    if _own_stream(path):
        return path
    try:
        ctx.call_on_close(_make_folder(path.parent))
    except OSError as e:
        raise UserError(f"Cannot write the report to {value}: {e.strerror}.")
    if path.is_dir() or not os.access(path if path.exists() else path.parent, os.W_OK):
        raise UserError(f"Cannot write the report to {value}: it is a folder, or you may not write there.")
    _check_no_loss(path)
    return path


# The entries that tell a report from any other JSON file. The last two are from `inspect` and `evaluate` of 2.0.0.
_REPORT_ENTRIES = ({"schema", "kind", "mergese_version"}, {"verdict", "models", "pairs"},
                   {"f1", "n_examples", "pair_mode"})


def _check_no_loss(path: Path) -> None:
    """Stop if a report would replace anything but an earlier report, such as the test data."""
    if path.is_file() and path.stat().st_size:
        found = set(_read_json(path, limit=100 * 1024 ** 2))        # with many classes, reports get large
        if not any(entries <= found for entries in _REPORT_ENTRIES):
            raise UserError(f"There is already a file {path}, and it is not a report of MergeSE. Choose another name "
                            "for --json-out.")


def _own_stream(path: Path) -> Optional[TextIO]:
    """The stream of this command that a path stands for, as /dev/stdout does."""
    for name in ("stdout", "stderr"):
        try:
            if path.samefile(f"/dev/{name}"):
                return getattr(sys, name)
        except OSError:         # not on Windows
            pass
    return None


_json_out = click.option("--json-out", metavar="PATH", callback=_writable_file,
                         help="Also write the report as JSON. An existing file is only replaced if it is an earlier "
                              "report.")
_source_bases = click.option("--source-base", "source_bases", multiple=True, metavar="CHECKPOINT",
                             help="For models that were fine-tuned from different checkpoints: the pre-trained model "
                                  'that each one comes from. Give it once per model, in the same order; "-" stands for '
                                  "the --base.")


def _setting(name: str, text: str, **options: Any) -> Callable:
    """The option for a setting that belongs to some of the merge methods."""
    users = ", ".join(method for method in _METHODS if name in _METHODS[method].settings)
    return click.option(f"--{name.replace('_', '-')}", help=f"{users}: {text}",
                        **{"type": _LIMITS[name], "default": _DEFAULTS.get(name), "show_default": True, **options})


def _finish(report: Dict[str, Any], json_out: Optional[Path]) -> None:
    stream = json_out and _own_stream(json_out)
    if stream:                                  # opened by its name, a log file would lose what it already holds
        click.echo(_as_json(report), file=stream)
    elif json_out:
        _check_no_loss(json_out)                # the command itself may have made a file of this name
        _write_json(json_out, report)
        click.echo(f"Report: {json_out}")


def _how_many(used: int, available: int, first_rows_only: bool) -> str:
    if used < available:
        return f"{used:,} (a random sample of {'the first ' * first_rows_only}{available:,})"
    return f"{used:,}" + " (the first ones of the dataset)" * first_rows_only


def _cell(value: Any) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


@click.group(cls=_Commands)
@click.version_option(__version__, "-V", "--version", prog_name="mergese")
@click.option("--verbose", is_flag=True, help="Show details that help to find out what went wrong.")
@click.pass_context
def cli(ctx: click.Context, verbose: bool) -> None:
    """Merge fine-tuned code models into one, without any further training.

    \b
    A typical session:
        mergese inspect  MODEL_A MODEL_B --base BASE
        mergese merge    MODEL_A MODEL_B --base BASE --output merged
        mergese evaluate merged --test-file data.csv

    Models are folders or Hugging Face ids, such as microsoft/codebert-base.
    """
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    if not verbose:
        # What the libraries say to developers would bury what MergeSE says to its users. They read these settings
        # when they are imported, which is later.
        for library in ("TRANSFORMERS", "HF_HUB", "DATASETS"):
            os.environ.setdefault(f"{library}_VERBOSITY", "error")
        ctx.with_resource(warnings.catch_warnings())
        warnings.simplefilter("ignore")
    if not sys.stdout.isatty():
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


@cli.command("tasks")
@click.option("--json", "as_json", is_flag=True, help="Print JSON instead of a table.")
def cmd_tasks(as_json: bool) -> None:
    """List the classification tasks MergeSE knows."""
    if as_json:
        click.echo(json.dumps([{
            "name": t.name,
            "display": t.display,
            "input_kind": t.input_kind,
            "num_labels": t.num_labels,
            "metric": t.metric,
            "benchmarks": list(t.benchmarks),
            "csv_columns": list(t.csv_columns),
            "description": t.description,
        } for t in all_tasks()], indent=2))
        return
    _print_table("Tasks that MergeSE knows", ("Name", "Input", "Metric", "Benchmarks"),
                 [(t.name, t.input_kind, t.metric, ", ".join(t.benchmarks) or "-") for t in all_tasks()],
                 whole=(0, 1, 2))
    click.echo("Merging itself does not depend on the task: any models with the same architecture can be "
               "merged.\nThe task decides which columns a test file has and which score counts.\n"
               "For a description of each task: mergese tasks --json")


@cli.command("inspect")
@click.argument("models", nargs=-1, required=True)
@click.option("--base",
              help="The checkpoint the models were fine-tuned from. With it, MergeSE also compares what "
                   "fine-tuning changed in each model.")
@_source_bases
@_json_out
def cmd_inspect(models: Tuple[str, ...], base: Optional[str], source_bases: Tuple[str, ...],
                json_out: Optional[Path]) -> None:
    """Check whether two or more models can be merged."""
    report = inspect_models(models, base, source_bases)
    names = [m["path"] for m in report["models"]]
    named = dict(zip(names, short_names(names)))
    _print_table("Models", ("Model", "Type", "Layers", "Tokenizer", "Classes", "Made from"),
                 [(named[m["path"]], m["model_type"], f"{m['num_hidden_layers']} x {m['hidden_size']}",
                   f"{m['vocab_size']} ({m['tokenizer_signature'][:6]})" if m["tokenizer_signature"] else "-",
                   m["num_labels"] or "-", m["recorded_base"] or "not recorded")
                  for m in report["models"]], right=(4,), whole=(1, 2, 3, 4))
    if report["pairs"]:
        _print_table("What fine-tuning changed, " + ("each model compared to its own base" if any(
                         m["source_base"] != report["base"] for m in report["models"]) else
                         f"compared to {label(report['base'])}"),
                     ("Models", "Cosine", "Same sign", "Change A", "Change B", "Shared weights"),
                     [(f"A: {named[p['a']]}\nB: {named[p['b']]}", f"{p['cosine']:+.4f}",
                       f"{p['sign_agreement']:.1%}", f"{p['norm_a']:.2f}", f"{p['norm_b']:.2f}",
                       f"{p['shared_params']:,}") for p in report["pairs"]], right=(1, 2, 3, 4, 5))
    click.echo(f"Verdict: {report['verdict']}. {VERDICTS[report['verdict']]}")
    for reason in report["reasons"]:
        click.echo(f"  - {reason}")
    _finish(report, json_out)


@cli.command("merge")
@click.argument("models", nargs=-1, required=True)
@click.option("--base", required=True,
              help="The pre-trained checkpoint that the merged changes are added to. Usually what the models "
                   "were fine-tuned from.")
@_source_bases
@click.option("--method", type=click.Choice(list(_METHODS)), default="ties", show_default=True)
@click.option("--weights", metavar="W1,W2,...",
              help='How much each model counts, such as "1,1,0.5". Only the ratios matter. Default: all '
                   'the same.')
@click.option("--output", "-o", required=True, type=click.Path(),
              help="A new or empty folder for the merged model. An earlier merge in it is replaced.")
@click.option("--encoder-only/--include-heads", default=None,
              help="Leave the trained classifiers out, or insist on merging them. Default: they are merged "
                   "if all models have the same kind.")
@_setting("trim_percentile", "percentage of the smallest changes in each tensor that is ignored. For dare-ties, those "
                             "that --drop-rate dropped count as the smallest.")
@_setting("drop_rate", "share of the changes that is dropped at random.")
@_setting("seed", "the same seed always drops the same changes.")
@_setting("wudi_steps", "optimisation steps for each linear layer.")
@_setting("wudi_lr", "learning rate.")
@_setting("pcb_ratio", "share of the changes that is kept, those with the highest scores.")
@_setting("pcb_lambda", "factor on the merged change before it is added to the base.")
@_setting("pcb_scope", "rank the scores over the whole model, as in the paper, or within each tensor.")
@_setting("eval_data", "labelled examples (code1,code2,label or code,label) that score each layer swap.",
          metavar="DATA")
@_setting("eval_limit", "how many rows of --eval-data to use. They are picked at random, but always the same ones "
                        "(0 = all).")
@_setting("eval_batch_size", "examples that are scored at a time.")
@_setting("eval_max_length", "longest example, in tokens. What goes beyond is cut off.")
@_setting("task", "decides the score to improve (see `mergese tasks`). Default: the F1 of class 1 for two classes, the "
                  "macro F1 for more.", type=click.Choice([*task_names(), ""]), metavar="TASK")
@_setting("device", '"cpu" or "cuda". Default: cuda if there is one.')
@_json_out
@click.pass_context
def cmd_merge(ctx: click.Context, models: Tuple[str, ...], base: str, output: str, json_out: Optional[Path],
              **options: Any) -> None:
    """Merge two or more fine-tuned models into one."""
    strays, weights = [m for m in models if re.fullmatch(r"[\d.,]+", m) and not Path(m).exists()], options["weights"]
    if weights and strays and len(weights.split(",")) != len(models):       # --weights 0.7 0.3
        raise UserError(f"The weights have spaces between them, so these were taken for models: {', '.join(strays)}.",
                        f"Use commas: --weights {','.join(w.strip(',') for w in (weights, *strays))}")
    # Only what was typed: a setting that the method does not use is refused.
    typed = {name: value for name, value in options.items() if value != ""
             and ctx.get_parameter_source(name) is not click.core.ParameterSource.DEFAULT}
    report = merge_checkpoints(models, base, output, **typed)

    tensors = report["tensors"]
    _print_table("Merge complete", (), [
        ("Merged model", output),
        ("Method", report["method"]),
        *((name.replace("_", " ").capitalize(), value) for name, value in report["parameters"].items()),
        ("Tensors merged", tensors["merged"]),
        ("Kept from the base", tensors["kept_from_base"]),
        ("Left out", tensors["skipped_total"]),
        *((name.replace("_", " ").capitalize(), _cell(value)) for name, value in report["stats"].items()
          if type(value) in (int, float)),
        ("Parameters", f"{report['num_parameters']:,}"),
        ("Size", _megabytes(report["size"])),
        ("Seconds", f"{report['elapsed_sec']:.1f}"),
    ])
    left_out: Dict[str, List[str]] = {}
    for entry in tensors["skipped"]:
        left_out.setdefault(entry["reason"], []).append(entry["name"])
    if left_out:
        click.echo("Left out of the merge:")
        for reason, names in left_out.items():
            click.echo(f"  - {_listed(names)} ({reason})")
    if "layer_winners" in report["stats"]:
        swaps = [f"layer {i} from {label(report['models'][k]['model'])}"
                 for i, k in enumerate(report["stats"]["layer_winners"]) if k >= 0]
        click.echo(f"Swapped in: {', '.join(swaps) or 'nothing'}.")
    click.echo(report["head"]["reason"])
    lender = next((label(m["model"]) for m in report["models"] if m["has_head"]), None)
    if report["can_evaluate"]:
        on_other = " on data that did not choose its layers" if report["parameters"].get("eval_data") else ""
        click.echo(f"To test it{on_other}: mergese evaluate {shlex.quote(output)} --test-file <your data.csv>")
    elif report["evaluate_problem"]:
        click.echo(report["evaluate_problem"])
    elif lender:
        click.echo("To test it, borrow the classifier of one of the models: mergese evaluate "
                   f"{shlex.quote(output)} --head-from {shlex.quote(lender)} --test-file <your data.csv>")
    else:
        click.echo(f"{_NO_LENDER}.")
    _finish(report, json_out)


def _test_data(dataset: Optional[str], test_file: Optional[str]) -> str:
    """What to evaluate on. `dataset` may also name a benchmark, which the user has to supply."""
    def spelled(name: Optional[str]) -> str:
        return re.sub(r"[\W_]", "", name or "").lower()             # Big-Vul is bigvul

    is_benchmark = spelled(dataset) in [spelled(name) for t in all_tasks() for name in t.benchmarks]
    if test_file and dataset and dataset != test_file and not is_benchmark:
        if "://" in dataset or Path(dataset).expanduser().exists():
            raise UserError("--dataset means the same as --test-file. Give only one of them.")
        # Any other name was only a note for whoever read the command, up to version 2.0.0.
        logger.warning(f"--dataset {dataset} is not used, because --test-file says what the model is scored on.")
    looks_like_a_file = dataset and ("/" in dataset or Path(dataset).expanduser().exists())
    if test_file or looks_like_a_file:
        return str(test_file or dataset)
    columns = "The columns are code1,code2,label for pairs of code, or code,label for single pieces."
    if is_benchmark:
        raise UserError(f"MergeSE knows the benchmark {dataset}, but does not download it. Pass your copy as "
                        f"a CSV file with --test-file. {columns}")
    if dataset:
        raise UserError(f"There is no file {dataset}, and no benchmark with that name in `mergese tasks`.")
    raise UserError(f"There is nothing to test the model on. Pass a CSV file with --test-file. {columns} For a "
                    "first try with a clone detector, use the sample bundled://bigclonebench.")


@cli.command("evaluate")
@click.argument("model_path", metavar="MODEL")
@click.option("--test-file", metavar="DATA",
              help="Labelled examples: a CSV file with the columns code1,code2,label or code,label, a sample "
                   "such as bundled://bigclonebench, or a dataset on Hugging Face such as "
                   '"hf-dataset://google/code_x_glue_cc_defect_detection".')
@click.option("--head-from", metavar="MODEL",
              help="Put the trained classifier of this fine-tuned model on top of MODEL's encoder. For "
                   "merged models without a classifier of their own.")
@click.option("--task", type=_LIMITS["task"], default="clone_detection", show_default=True,
              metavar="TASK", help="What the model was trained for (see `mergese tasks`).")
@click.option("--metric", type=_LIMITS["metric"], default="auto", show_default=True,
              help="binary: the F1 of class 1. macro: the mean over all classes. auto: whichever suits the "
                   "task.")
@click.option("--dataset", help="Same as --test-file.")
@click.option("--limit", type=_LIMITS["limit"], default=0, show_default=True,
              help="Only use N rows. They are picked at random, but always the same ones (0 = all).")
@click.option("--batch-size", type=_LIMITS["batch_size"], default=32, show_default=True)
@click.option("--max-length", type=_LIMITS["max_length"],
              help="Longest example, in tokens. What goes beyond is cut off. Default: 512, or less if the "
                   "model cannot read that much.")
@click.option("--device", help='"cpu" or "cuda". Default: cuda if there is one.')
@_json_out
def cmd_evaluate(model_path: str, test_file: Optional[str], dataset: Optional[str], task: str,
                 json_out: Optional[Path], **options: Any) -> None:
    """Score a model on labelled examples."""
    report = evaluate_model(model_path, _test_data(dataset, test_file), task=task, **options)

    names = report.get("label_names", {})
    about = report.get("positive_class")
    kind = f"F1 of class {about['label']}" + f", {about['name']}" * bool(about["name"]) if about else "macro F1"
    _print_table(f"Evaluation of {label(report['model'])}", (), [
        ("F1", f"{report['f1']:.4f}  ({kind})"),
        ("Precision", _cell(report["precision"])),
        ("Recall", _cell(report["recall"])),
        ("Accuracy", _cell(report["accuracy"])),
        ("Examples", _how_many(*(report[key] for key in ("n_examples", "n_available", "first_rows_only")))),
        ("Cut short", f"{report['truncated_examples']} (longer than {report['max_length']} tokens)"),
        ("Classifier", "its own" if report["head"] == "own" else report["head"].replace(":", " ", 1)),
        ("Seconds", f"{report['elapsed_sec']:.1f}"),
    ])
    classes, matrix = report["confusion"]["labels"], report["confusion"]["matrix"]
    if len(classes) <= 10:
        called = [f"{c} {names[str(c)]}" if str(c) in names else str(c) for c in classes]
        columns = ("True class", *(f"Predicted {c}" for c in called), "Precision", "Recall", "F1")
        scores = [report["per_class"][str(c)] for c in classes]
        _print_table("Classes", columns,
                     [(name, *row, _cell(s["precision"]), _cell(s["recall"]), _cell(s["f1"]))
                      for name, row, s in zip(called, matrix, scores)], right=range(1, len(columns)))
    _finish(report, json_out)


@cli.command("export")
@click.argument("model_path", metavar="MODEL")
@click.option("--format", "fmt", type=click.Choice(["huggingface", "onnx", "torchscript"]),
              help="Default: onnx if the output ends in .onnx, torchscript if it ends in .pt, .pts or .ts, and "
                   "huggingface for all other names.")
@click.option("--output", "-o", required=True, type=click.Path(),
              help="A new or empty folder. For onnx and torchscript, it gets the model as one file, its tokenizer and "
                   "the code to run it; end the name of a new folder with /. With the name of a file, you only get "
                   "that file.")
@click.option("--max-length", type=_LIMITS["max_length"],
              help="onnx, torchscript: length of the longest example that the file is checked with. Files "
                   "accept any length the model can read. Default: 512, or less if the model cannot read "
                   "that much.")
@_json_out
def cmd_export(model_path: str, output: str, fmt: Optional[str], max_length: Optional[int],
               json_out: Optional[Path]) -> None:
    """Export a model for use elsewhere."""
    report = export_model(model_path, output, fmt, max_length)
    check = report["check"]
    _print_table("Export complete", (), [
        ("Output", output),
        ("Format", report["format"]),
        ("Gives", f"logits, one per class ({report['num_labels']})" if report["includes_head"]
                  else "hidden states of the encoder (embeddings)"),
        *([("Takes", ", ".join(report["inputs"]))] if report["format"] != "huggingface" else []),
        ("Checked", f"same results as the original (largest difference {check['max_difference']:.1e})"
                    if check["compared_with_pytorch"] else "no"),
        ("Size", _megabytes(report["size"])),
    ])
    if any(f["name"] == "README.md" for f in report["files"]):
        click.echo(f"The code to use it is in {Path(output) / 'README.md'}.")
    else:
        click.echo("This file needs the tokenizer of the model. To get both, with the code to run them, give a folder: "
                   f"--format {report['format']} --output {shlex.quote(f'{_free_folder(output)}/')}")
    _finish(report, json_out)


def _free_folder(file: str) -> str:
    """A name for a folder, like that of `file`, that nobody uses yet. The model itself is often in the one without the
    ending: merged.onnx comes from merged/."""
    stem = str(Path(file).with_suffix("")) if Path(file).suffix.lower() in (*_ENDINGS, ".bin") else file
    names = itertools.chain([stem, f"{stem}_export"], (f"{stem}_export{n}" for n in itertools.count(2)))
    return next(name for name in names if not Path(name).expanduser().exists())


def _clean_up_and_stop(number: int, frame: Any) -> None:
    """A batch system ends a program with SIGTERM when its time is over, and kills it half a minute later. SIGHUP comes
    when the terminal is closed, or the connection to it is lost."""
    signal.signal(number, signal.SIG_IGN)       # some are sent twice, and the clean-up has to end
    with suppress(OSError):                     # there may be no terminal any more
        os.write(2, f"\nMergeSE was stopped ({signal.Signals(number).name}).\n".encode())
    raise SystemExit(128 + number)              # as shells count


def _escaped(problem: Any) -> Tuple[Any, int]:
    """In place of what stdout cannot write: the bytes of a file's name that is no text, and \\xfc for a letter."""
    try:
        return codecs.lookup_error("surrogateescape")(problem)
    except UnicodeError:
        return codecs.lookup_error("backslashreplace")(problem)


def main() -> None:
    for number in (signal.SIGTERM, getattr(signal, "SIGHUP", signal.SIGTERM)):      # Windows has no SIGHUP
        if signal.getsignal(number) == signal.SIG_DFL:                              # `nohup` lets us ignore it
            signal.signal(number, _clean_up_and_stop)
    # Names of files and classes can have letters that the terminal does not know, or a file that takes its place. That
    # is no reason to end with an error after all the work is done.
    codecs.register_error("mergese", _escaped)
    if isinstance(sys.stdout, io.TextIOWrapper) and sys.stdout.errors in ("strict", "surrogateescape"):
        sys.stdout.reconfigure(errors="backslashreplace" if sys.stdout.errors == "strict" else "mergese")
    try:
        cli()
    except SystemExit as end:
        if "pyarrow" not in sys.modules:
            raise
        # `datasets` reads ahead in threads of Arrow. If they are still busy with a file that nobody needs any more,
        # Python crashes while it shuts down (https://github.com/apache/arrow/issues/45214), and a script takes that
        # for a failure. So clean up as usual, and leave without the rest.
        atexit._run_exitfuncs()
        with suppress(OSError):         # nobody listens any more, as in `mergese evaluate ... | head`
            sys.stdout.flush()
            sys.stderr.flush()
        os._exit(int(end.code or 0))


if __name__ == "__main__":
    main()
