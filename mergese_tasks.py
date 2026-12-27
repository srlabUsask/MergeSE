"""
mergese_tasks
=============

The tasks MergeSE knows. How test files are read is in mergese_data.

A "task" here is a software-engineering classification problem that a
fine-tuned encoder can be evaluated on. The registry holds three things
per task:

    1. Which CSV columns the test set uses (single-input vs. pair).
    2. Which named benchmarks belong to that task.
    3. How to score predictions (binary F1 vs. macro F1).

Merging never looks at any of this: the algorithms only see tensors. The
registry exists so that `evaluate` can pick a metric and `mergese tasks`
can show what is supported.

Adding a new task is a one-liner - see the end of the registry below.
"""

from __future__ import annotations

import os
import re
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import click


class UserError(click.UsageError, ValueError):
    """Something a person can fix. `message` says what happened, `hint` what to do next.

    The command line prints both and ends with exit code 2. The web server shows them to visitors, so
    neither may hold a path of the server; `field` names the request field at fault, and `status` and
    `retry_after` are for the HTTP answer."""

    def __init__(self, message: str, hint: Optional[str] = None, *, field: Optional[str] = None,
                 status: int = 400, retry_after: Optional[int] = None):
        super().__init__(message)
        self.hint = hint
        self.field = field
        self.status = status
        self.retry_after = retry_after

    def format_message(self) -> str:
        return f"{self.message} {self.hint}" if self.hint else self.message

    __str__ = format_message            # what a Python script shows

    def show(self, file=None) -> None:
        click.echo(f"Error: {self.format_message()}", file=file, err=file is None)


# What libraries in Python, C++ and Rust call it. The last one is how Python ends if it could not say more.
_NO_MEMORY = re.compile("allocate memory|ould not allocate|bad_alloc|memory allocation of|out of memory|"
                        r"failed to map segment|^[\w.]*MemoryError\b", re.M)


def lacking(error: BaseException) -> Optional[str]:
    """What to say if something failed because the computer has too little of what it takes. Then it says nothing about
    the file or the model that was being read, for example that it is damaged."""
    text = str(error)
    if isinstance(error, MemoryError) or _NO_MEMORY.search(text):
        return "There is not enough memory for this. Free some, or use a machine that has more."
    if re.search("Resource temporarily unavailable|can't start new thread", text):
        return ("The system does not allow more threads, or not the memory that they need. Close other programs, or "
                "ask the administrator for higher limits (`ulimit -u` and `ulimit -v` show them).")
    # Only the words, because libraries such as safetensors do not pass on the number of the error.
    if "No space left on device" in text:
        return "The disk is full. Free some space, then run this again."
    if "Disk quota exceeded" in text:
        return "Your disk quota is used up. Delete what you no longer need, then run this again."
    if "File too large" in text:
        return ("The system does not allow a file of this size. Either the administrator has set a limit "
                "(`ulimit -f` shows it), or the file system cannot hold files this large. Ask for a higher limit, "
                "or choose a folder on another disk.")
    return None


def system_problem(error: BaseException) -> Optional[str]:
    """What to say about a failure that comes from the computer and not from a defect in MergeSE."""
    if isinstance(error, OSError) and error.strerror and not lacking(error):
        return f"{error.strerror}: {error.filename}" if error.filename else f"{error.strerror}."
    return lacking(error)


def odd_name(path: Union[str, Path]) -> Optional[str]:
    """The first part of a path that is not written in UTF-8, or None. Folders from older systems and archives have such
    names. The libraries for models cannot open what is in there, and say that the files are damaged."""
    with suppress(OSError):             # the current folder may be gone
        path = Path(path).absolute()
    for part in Path(path).parts:
        shown = os.fsencode(part).decode("utf-8", "backslashreplace")
        if shown.encode() != os.fsencode(part):
            return shown
    return None


@dataclass(frozen=True)
class TaskSpec:
    """Describes one software-engineering classification task."""
    name: str                       # canonical id (e.g. "clone_detection")
    display: str                    # human-readable label
    input_kind: str                 # "single" | "pair"
    num_labels: int                 # number of output classes
    metric: str                     # "binary_f1" | "macro_f1" | "auto"
    description: str
    benchmarks: Tuple[str, ...] = ()  # known benchmark short names
    csv_columns: Tuple[str, ...] = ()  # required CSV columns


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------

_REGISTRY: Dict[str, TaskSpec] = {}


def register(spec: TaskSpec) -> None:
    _REGISTRY[spec.name] = spec


def get(name: str) -> Optional[TaskSpec]:
    return _REGISTRY.get(name)


def all_tasks() -> List[TaskSpec]:
    return list(_REGISTRY.values())


def names() -> List[str]:
    return list(_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Built-in SE classification tasks
# ---------------------------------------------------------------------------

register(TaskSpec(
    name="clone_detection",
    display="Code clone detection",
    input_kind="pair",
    num_labels=2,
    metric="binary_f1",
    description=(
        "Decide whether two code snippets are functionally equivalent clones. "
        "Type-1 through Type-4 clones; binary classification on the pair."
    ),
    benchmarks=("bigclonebench", "clcdsa", "gptclonebench", "poj-104"),
    csv_columns=("code1", "code2", "label"),
))

register(TaskSpec(
    name="vulnerability_detection",
    display="Vulnerability detection",
    input_kind="single",
    num_labels=2,
    metric="binary_f1",
    description=(
        "Decide whether a function/snippet is vulnerable. Binary classification "
        "over single inputs, typically C/C++ functions."
    ),
    benchmarks=("devign", "reveal", "big-vul", "d2a", "draper"),
    csv_columns=("code", "label"),
))

register(TaskSpec(
    name="defect_prediction",
    display="Defect / bug prediction",
    input_kind="single",
    num_labels=2,
    metric="binary_f1",
    description=(
        "Predict whether a method / file is defective. Often called bug "
        "prediction; binary classification."
    ),
    benchmarks=("defects4j", "promise", "bugs.jar", "codexglue-defect"),
    csv_columns=("code", "label"),
))

register(TaskSpec(
    name="code_smell_detection",
    display="Code-smell detection",
    input_kind="single",
    num_labels=2,
    metric="binary_f1",
    description=(
        "Detect anti-patterns (god class, long method, feature envy, ...). "
        "Binary by default; multi-label setups should be split per-smell."
    ),
    benchmarks=("mlcq", "qualitas",),
    csv_columns=("code", "label"),
))

register(TaskSpec(
    name="commit_classification",
    display="Commit classification",
    input_kind="single",
    num_labels=3,
    metric="macro_f1",
    description=(
        "Classify commit messages or diffs (perfective / corrective / adaptive, "
        "or fix / feat / refactor). Multi-class."
    ),
    benchmarks=("commitsuite", "levin-yehudai"),
    csv_columns=("code", "label"),
))

register(TaskSpec(
    name="code_review",
    display="Code-review acceptability",
    input_kind="pair",
    num_labels=2,
    metric="binary_f1",
    description=(
        "Given a code change + reviewer comment, predict acceptance. Pair "
        "input where code1=diff, code2=comment."
    ),
    benchmarks=("codereview", "codereview-new",),
    csv_columns=("code1", "code2", "label"),
))

register(TaskSpec(
    name="comment_classification",
    display="Code-comment classification",
    input_kind="pair",
    num_labels=2,
    metric="binary_f1",
    description=(
        "Decide whether a comment is consistent with the code it documents. "
        "Pair input: code1=comment, code2=code."
    ),
    benchmarks=("jitdata", "ccibench"),
    csv_columns=("code1", "code2", "label"),
))

register(TaskSpec(
    name="type_inference",
    display="Type inference (classification)",
    input_kind="single",
    num_labels=100,   # placeholder; usually closed-set top-K type vocab
    metric="macro_f1",
    description=(
        "Predict a variable's type from surrounding code context. Classification "
        "over a closed type vocabulary (override num_labels per-dataset)."
    ),
    benchmarks=("typilus", "type4py", "manytypes4py"),
    csv_columns=("code", "label"),
))

register(TaskSpec(
    name="exception_type",
    display="Exception-type prediction",
    input_kind="single",
    num_labels=20,
    metric="macro_f1",
    description=(
        "Predict the exception class a try/except block catches or a method "
        "raises. Multi-class over the project's exception vocabulary."
    ),
    benchmarks=("cubert-exception",),
    csv_columns=("code", "label"),
))

register(TaskSpec(
    name="custom",
    display="Custom CSV",
    input_kind="auto",  # decided by header
    num_labels=0,
    metric="auto",
    description=(
        "Any user-supplied CSV. Columns: `code,label` (single input) or "
        "`code1,code2,label` (pair). Metric: binary F1 if the model has two "
        "classes, else macro F1."
    ),
    benchmarks=(),
    csv_columns=(),
))


# ---------------------------------------------------------------------------
# Helpers used by the CLI
# ---------------------------------------------------------------------------

def pick_metric(task: Optional[TaskSpec], y_true) -> str:
    """Choose a metric mode: 'binary' or 'macro'."""
    if task is None or task.metric == "auto":
        return "binary" if set(y_true) <= {0, 1} else "macro"
    return "macro" if task.metric == "macro_f1" else "binary"
