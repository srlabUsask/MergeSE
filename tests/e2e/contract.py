"""The agreed shape of every JSON report and API answer, and a checker that lists all departures at once.

A shape is a type, a literal value, a dict of required fields (more fields are allowed), a one-element
list for "list of", or one of the helpers below.
"""
from __future__ import annotations

import json
from dataclasses import dataclass


class Fields(dict):
    """A JSON object. Asking it for a field that it does not have fails with a message for people."""

    def __missing__(self, field):
        raise AssertionError(f"{field!r} is missing. There is only {', '.join(self) or 'an empty object'}.")


def decode(text):
    return json.loads(text, object_hook=Fields)


@dataclass(frozen=True)
class Maybe:
    """The shape, or null."""
    shape: object


@dataclass(frozen=True)
class IfThere:
    """The shape of a field that is not always there."""
    shape: object


@dataclass(frozen=True)
class OneOf:
    values: tuple


@dataclass(frozen=True)
class Each:
    """An object with any field names, whose values all have this shape."""
    shape: object


def departures(value, shape, where: str = "") -> list:
    """Every place where `value` is not what `shape` says, in words."""
    here = where or "the answer"
    if isinstance(shape, IfThere):
        shape = shape.shape
    if isinstance(shape, Maybe):
        return [] if value is None else departures(value, shape.shape, where)
    if isinstance(shape, OneOf):
        return [] if value in shape.values else [f"{here} is {value!r}, not one of {list(shape.values)}"]
    if isinstance(shape, Each):
        shape = dict.fromkeys(value, shape.shape) if isinstance(value, dict) else {}
    if isinstance(shape, dict):
        if not isinstance(value, dict):
            return [f"{here} is {value!r:.80}, not an object"]
        dot = where + "." if where else ""
        return [f"{dot}{k} is missing" for k, inner in shape.items() if k not in value and not isinstance(inner, IfThere)] + [
            found for k, inner in shape.items() if k in value for found in departures(value[k], inner, dot + k)]
    if isinstance(shape, list):
        if not isinstance(value, list):
            return [f"{here} is {value!r:.80}, not a list"]
        return [found for i, v in enumerate(value) for found in departures(v, shape[0], f"{where}[{i}]")][:10]
    if not isinstance(shape, type):
        return [] if value == shape else [f"{here} is {value!r}, not {shape!r}"]
    fits = isinstance(value, (int, float) if shape is float else shape)
    if fits and not (shape in (int, float) and isinstance(value, bool)):
        return []
    return [f"{here} is {value!r:.80}, not {shape.__name__}"]


# ---- command line reports ------------------------------------------------------------------------

FILES = [{"name": str, "size": int}]
HOW_TO_LOAD = {"text": str, "code": str}


def _report(kind: str, **fields) -> dict:
    return {"schema": 1, "kind": kind, "mergese_version": str, "elapsed_sec": float, "warnings": [str],
            "hub_versions": Each(str), **fields}


MERGE_REPORT = _report(
    "merge", method=str, base=str, recorded_base=Maybe(str),
    models=[{"model": str, "source_base": Maybe(str), "weight": Maybe(float), "has_head": Maybe(bool)}],
    parameters=dict, can_evaluate=bool, evaluate_problem=Maybe(str), num_parameters=int, stats=dict, files=FILES, size=int,
    how_to_load=HOW_TO_LOAD,
    head={"status": OneOf(("merged", "from_base", "none")), "num_labels": Maybe(int), "reason": str},
    tensors={"merged": int, "kept_from_base": int, "skipped": [{"name": str, "reason": str}]})
INSPECT_REPORT = _report(
    "inspect", verdict=OneOf(("COMPATIBLE", "RISKY", "INCOMPATIBLE")), reasons=[str], base=Maybe(object),
    models=[{"num_labels": Maybe(int), "has_head": bool, "recorded_base": Maybe(str), "source_base": Maybe(str)}],
    pairs=[{"a": str, "b": str, "cosine": float, "sign_agreement": float, "norm_a": float, "norm_b": float,
            "shared_params": int}])
EVALUATE_REPORT = _report(
    "evaluate", accuracy=float, precision=float, recall=float, f1=float, mode=OneOf(("binary", "macro")),
    num_classes=int, n_examples=int, task=str, dataset=str, device=str, pair_mode=bool, truncated_examples=int, head=str,
    confusion={"labels": list, "matrix": [[int]]}, layers_chosen_on_this_data=bool, label_names=IfThere(Each(str)),
    n_available=int, first_rows_only=bool, doubt=OneOf((None, "one_class", "one_label", "swapped_labels", "guessing")),
    positive_class=IfThere({"label": int, "name": Maybe(str), "in_data": Maybe(str)}))
EXPORT_REPORT = _report(
    "export", format=str, files=FILES, size=int, output_kind=OneOf(("logits", "embeddings")),
    includes_head=bool, can_evaluate=bool, how_to_load=HOW_TO_LOAD, check={"compared_with_pytorch": bool, "max_difference": Maybe(float)})

# ---- HTTP API ------------------------------------------------------------------------------------

MODEL = Maybe({"model_type": Maybe(str), "hidden_size": Maybe(int), "num_hidden_layers": Maybe(int),
               "vocab_size": Maybe(int), "num_labels": Maybe(int), "label_names": Maybe(Each(str)), "has_head": Maybe(bool),
               "head_kind": OneOf(("inside", "separate", None)), "recorded_base": Maybe(str)})
DATASET_KIND = OneOf(("single", "pair"))
CONFIG = {
    "version": str, "require_auth": bool, "anon_enabled": bool, "turnstile_required": bool,
    "turnstile_site_key": Maybe(str),
    "limits": {"max_upload_bytes": int, "anon_daily_jobs": int, "anon_max_active": int, "job_timeout_sec": float,
               "retention_hours": Maybe(float), "hub_dataset_max_rows": int},
    "features": {"hub_models": bool, "hub_datasets": bool, "torchscript": bool, "onnx": bool}}
TOKEN = {"token": str, "expires_at": float, "renewed": bool}
LIBRARY = {
    "authenticated": bool, "max_upload_bytes": int,
    "uploads": [{"ref": str, "label": str, "size": int, "mtime": float, "expires_at": Maybe(float), "model": MODEL}],
    "server": [{"ref": str, "label": str, "size": int, "model": MODEL}],
    "jobs": [{"ref": str, "label": str, "size": int, "kind": str, "job_id": str, "finished_at": float,
              "expires_at": Maybe(float), "model": MODEL}],
    "suggestions": [{"ref": str, "label": str, "model": MODEL}],
    "datasets": {
        "bundled": [{"ref": str, "name": str, "label": str, "size": int, "rows": int, "kind": DATASET_KIND,
                     "task": str, "language": str, "description": str, "only_here": bool}],
        "uploads": [{"ref": str, "label": str, "size": int, "rows": int, "kind": DATASET_KIND,
                     "label_counts": Each(int), "label_names": Maybe(Each(str)), "expires_at": Maybe(float)}],
        "server": [{"ref": str, "label": str, "size": int}],
        "suggestions": [{"ref": str, "label": str, "description": str}]}}
PRESET = {"id": str, "kind": OneOf(("inspect", "merge", "evaluate", "export")), "title": str, "summary": str,
          "body": dict}
JOB = {
    "id": str, "kind": OneOf(("inspect", "merge", "evaluate", "export")), "name": Maybe(str),
    "status": OneOf(("pending", "running", "done", "error", "cancelled")), "created_at": float,
    "started_at": Maybe(float), "finished_at": Maybe(float), "expires_at": Maybe(float),
    "queue_position": Maybe(int), "params": dict, "progress": Maybe({"done": float, "total": float, "label": str}),
    "stage": OneOf(("queued", "downloading", "running", None)), "error": Maybe(str), "exit_code": Maybe(int),
    "cli": str, "output": Maybe({"ref": str, "size": int, "can_evaluate": bool}), "has_result": bool,
    "summary": Maybe(dict)}
SUMMARY = {
    "evaluate": {"accuracy": float, "precision": float, "recall": float, "f1": float, "mode": str, "n_examples": int,
                 "positive_class": Maybe(dict), "num_classes": int, "max_length": int, "head": str, "n_available": int,
                 "first_rows_only": bool, "doubt": Maybe(str), "layers_chosen_on_this_data": bool, "warnings": int,
                 "notes": [str]},
    "inspect": {"verdict": str}, "merge": {"can_evaluate": bool, "warnings": int, "head": object},
    "export": {"format": str, "output_kind": str}}
STARTED = {"job_id": str, "status": str, "job": JOB}
JOB_WITH_LOG = {**JOB, "log": {"text": str, "offset": int}}
RESULT = {"status": str, "result": dict}
TICKET = {"url": str, "expires_at": float}
UPLOAD = {"token": str, "ref": str, "label": str, "size": int, "files": list, "ignored": [str], "model": MODEL}
DATASET = {"token": str, "ref": str, "label": str, "size": int, "columns": [str], "rows": int,
           "kind": DATASET_KIND, "label_counts": Each(int), "label_names": Maybe(Each(str)), "rows_preview": list}
ERROR = {"error": str}
