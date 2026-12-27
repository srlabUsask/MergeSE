"""From the body of a request to a job in the queue.

Every field is checked before any reference is looked up. The command line tool fills in what the request leaves out.
"""
from __future__ import annotations

import math
import shlex
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple

from mergese_data import SAMPLED_FROM, from_address
from mergese_tasks import UserError
from server import config, facts, hub, jobs, library, quota
from server.refs import Source, dataset_source, file_names, model_source
from server.worker import OUTPUT, _duration

if TYPE_CHECKING:
    from server.auth import AuthStore, Client

METHODS = {     # name for people, and the settings the method uses
    "ties": ("TIES", ["trim_percentile"]),
    "dare-ties": ("DARE-TIES", ["trim_percentile", "drop_rate", "seed"]),
    "average": ("Average", []),
    "pcb": ("PCB", ["pcb_ratio", "pcb_lambda", "pcb_scope"]),
    "wudi": ("WUDI", ["wudi_steps", "wudi_lr"]),
    "architecture": ("Layer swap", ["eval_data", "eval_limit", "eval_batch_size", "eval_max_length", "task"]),
}
_DEFAULTS = {    # what the tool uses if nothing else is asked for
    "trim_percentile": 20, "drop_rate": 0.3, "seed": 42, "pcb_ratio": 0.1, "pcb_lambda": 1, "pcb_scope": "global",
    "wudi_steps": 300, "wudi_lr": 1e-5, "eval_limit": 200, "eval_batch_size": 16, "eval_max_length": 256,
}
_IN_TITLE = {    # what the name of a merge says about settings that are not the default
    "trim_percentile": "trim {}%", "drop_rate": "drop rate {}", "seed": "seed {}", "pcb_ratio": "ratio {}",
    "pcb_lambda": "lambda {}", "pcb_scope": "per {}", "wudi_steps": "{} steps", "wudi_lr": "learning rate {}",
    "eval_limit": "{}", "eval_max_length": "{:,} tokens",
}
FORMATS = {"huggingface": "Hugging Face folder", "onnx": "ONNX", "torchscript": "TorchScript"}
_NUMBERS = {    # smallest, largest, and whether it must be a whole number
    "trim_percentile": (0, 99, False), "drop_rate": (0, 0.99, False), "seed": (0, 2 ** 31 - 1, True),
    "wudi_steps": (1, 100_000, True), "wudi_lr": (1e-9, 1, False),
    "pcb_ratio": (0.01, 1, False), "pcb_lambda": (0, 1000, False),
    "eval_limit": (0, 100_000, True), "eval_batch_size": (1, 4096, True), "eval_max_length": (16, 16384, True),
    "batch_size": (1, 4096, True), "max_length": (16, 16384, True), "limit": (0, 10 ** 9, True),
}
_FIELDS = {     # what each kind of job knows; anything else in a request is ignored
    "inspect": ["models", "base", "source_bases", "name"],
    "merge": ["models", "base", "method", "name", "source_bases", "weights", "encoder_only", "task", "trim_percentile",
              "drop_rate", "seed", "wudi_steps", "wudi_lr", "pcb_ratio", "pcb_lambda", "pcb_scope", "eval_data",
              "eval_limit", "eval_batch_size", "eval_max_length"],
    "evaluate": ["model", "dataset_ref", "dataset", "test_file", "task", "head_from", "batch_size", "max_length",
                 "limit", "metric", "name"],
    "export": ["model", "format", "max_length", "name"],
}
_REFERENCES = {"models", "base", "source_bases", "eval_data", "model", "head_from", "dataset_ref", "dataset",
               "test_file"}
_NEWER = {"dataset": "dataset_ref", "test_file": "dataset_ref"}      # older names of a field. A job has the new one.
_MAX_NAME = 200


class _Body:
    """The fields of a request. Each problem is reported with the name of its field."""

    def __init__(self, fields: Dict[str, Any], owner: Optional[str]):
        self._fields, self.owner = fields, owner
        self.unused: Set[str] = set()       # given, but without effect on this job

    def __contains__(self, key: str) -> bool:
        return self._fields.get(key) not in (None, "")

    # ---- plain values

    def text(self, key: str, required: bool = False) -> Optional[str]:
        value = self._fields.get(key)
        if value is not None and not isinstance(value, str):
            raise UserError(f"{key} must be a string.", field=key)
        if not (value or "").strip():
            if required or value:
                raise UserError(f"{key} is missing." if not value else f"{key} is blank.", field=key)
            return None
        return value

    def texts(self, key: str, nulls: bool = False) -> List[Optional[str]]:
        value = self._fields.get(key)
        if not isinstance(value, list):
            raise UserError(f"{key} is missing." if value is None else f"{key} must be a list.", field=key)
        for i, item in enumerate(value):
            if not isinstance(item, str) and not (nulls and item is None):
                raise UserError(f"{key}[{i}] must be a string{' or null' if nulls else ''}.", field=key)
        return value

    def choice(self, key: str, allowed: Sequence[str]) -> Optional[str]:
        value = self.text(key)
        if value is not None and value not in allowed:
            raise UserError(f"{value[:80]!r} is not a possible {key}.", f"Use one of: {', '.join(allowed)}.", field=key)
        return value

    def flag(self, key: str) -> Optional[bool]:
        value = self._fields.get(key)
        if value is not None and not isinstance(value, bool):
            raise UserError(f"{key} must be true or false.", field=key)
        return value

    def number(self, key: str) -> Optional[str]:
        """The number as text for the command line, or None when it is not given."""
        low, high, whole = _NUMBERS[key]
        value = self._fields.get(key)
        if value is None:
            return None
        if type(value) not in (int, float):
            raise UserError(f"{key} must be a number.", field=key)
        if type(value) is float and not math.isfinite(value):
            raise UserError(f"{key} must be a finite number.", field=key)
        if whole and value != int(value):
            raise UserError(f"{key} must be a whole number (an integer).", field=key)
        if not low <= value <= high:
            raise UserError(f"{key} must be from {low:,} to {high:,}.", field=key)
        return str(int(value) if whole else value)

    # ---- references

    def model(self, key: str, required: bool = False) -> Optional[Source]:
        ref = self.text(key, required)
        return None if ref is None else self._look_up(key, model_source, ref)

    def models(self, key: str, nulls: bool = False) -> List[Optional[Source]]:
        return [None if ref is None else self._look_up(key, model_source, ref, i)
                for i, ref in enumerate(self.texts(key, nulls))]

    def dataset(self, key: str) -> Source:
        source = self._look_up(key, dataset_source, self.text(key, required=True))
        if source.hub_dataset and not library.features()["hub_datasets"]:
            raise UserError("This server cannot read datasets from Hugging Face.", "Upload the rows as a CSV file.",
                            field=key)
        return replace(source, label=library.suggested_label(source.ref) or source.label)

    def _look_up(self, key: str, find, ref: str, index: Optional[int] = None) -> Source:
        try:
            return find(from_address(ref), self.owner)
        except UserError as e:
            e.field, e.index = key, index       # type: ignore[attr-defined]
            raise


def submit(kind: str, body: Dict[str, Any], client: Optional["Client"], store: Optional["AuthStore"]) -> jobs.Job:
    """Check the request and queue the job. Raises UserError, or auth.AuthError when a limit is reached."""
    fields = _Body(body, client.client_id if client else None)
    name = _name(fields)
    args, title = _READERS[kind](fields)
    sources = [value for _, value in args if isinstance(value, Source)]
    size = _size_of_result(kind, sources)
    params = {_NEWER.get(key, key): _short(body[key]) if key in _REFERENCES else body[key]
              for key in _FIELDS[kind] if key in body and key not in fields.unused}
    with quota.for_a_job(fields.owner, size):
        job = jobs._admit_job(client, store, kind, sources, name=name, title=name or title, args=args, promised=size,
                              cli=_as_command(kind, args), cli_for_first_rows=_for_first_rows(kind, args),
                              params=params)
    try:
        jobs.launch(job)
    except BaseException:
        if client is not None:
            store.release_reservation(client)       # it never ran, so it does not count
        raise
    return job


def _short(refs: Any) -> Any:
    """One reference or a list of them. A model on Hugging Face has several, and they all become owner/name here."""
    if isinstance(refs, list):
        return [_short(ref) for ref in refs]
    return refs and from_address(refs).strip().removeprefix("hf://")


def _size_of_result(kind: str, sources: List[Source]) -> int:
    """About how many bytes the job will keep: a model is as large as the largest of those that it is made from."""
    if kind not in OUTPUT:
        return 0
    folders = [_folder(source) for source in sources]
    return max([1, *(facts.size_of_model(folder) for folder in folders if folder and folder.is_dir())])


def _folder(model: Source) -> Optional[Path]:
    """Where it is, if it is on this server already."""
    return hub.cached(model.hub_model) if model.hub_model else model.path


def _name(fields: _Body) -> Optional[str]:
    name = fields._fields.get("name") or ""
    if not isinstance(name, str):
        raise UserError("name must be a string.", field="name")
    if len(name) > _MAX_NAME:
        raise UserError(f"This name is too long. Use at most {_MAX_NAME} characters.", field="name")
    # One line, whatever it says: names end up in lists, file names and logs.
    return "".join(c if c.isprintable() else " " for c in name).strip() or None


Args = List[Tuple[Optional[str], Any]]      # (option or None, text or Source or None), as in jobs.Job.args


def _given(**options: Any) -> Args:
    """Options with a value, as arguments: trim_percentile="20" becomes ("--trim-percentile", "20")."""
    return [("--" + name.replace("_", "-"), value) for name, value in options.items() if value is not None]


def _models_to_compare(fields: _Body) -> List[Source]:
    count = len(fields.texts("models"))
    if not 2 <= count <= config.MAX_MODELS_PER_JOB:
        raise UserError(f"models must name at least two models, and at most {config.MAX_MODELS_PER_JOB}.",
                        field="models")
    return fields.models("models")


def _sum(models: Sequence[Source]) -> str:
    return " + ".join(m.label for m in models) if len(models) == 2 else f"{models[0].label} + {len(models) - 1} more"


# ---- the four kinds of jobs --------------------------------------------------

def _source_bases(fields: _Body, count: int) -> List[Optional[Source]]:
    """What each model was fine-tuned from, None for the common base. An empty list if all come from that one."""
    if "source_bases" not in fields:
        return []
    if len(fields.texts("source_bases", nulls=True)) != count:
        raise UserError(f"source_bases must have one entry per model ({count}). Use null for a model that was "
                        "fine-tuned from the base.", field="source_bases")
    found = fields.models("source_bases", nulls=True)
    return found if any(found) else []


def _inspect(fields: _Body) -> Tuple[Args, str]:
    models, base = _models_to_compare(fields), fields.model("base")
    source_bases = _source_bases(fields, len(models))
    if source_bases and base is None:
        raise UserError("source_bases is for models that were fine-tuned from something else than the common base, so "
                        "it needs base, too.", field="base")
    return [(None, m) for m in models] + _given(base=base) + \
        [("--source-base", source or "-") for source in source_bases], \
        _sum(models) + " (several bases)" * bool(source_bases)


def _merge(fields: _Body) -> Tuple[Args, str]:
    method = fields.choice("method", list(METHODS)) or "ties"
    values: Dict[str, Any] = {key: fields.number(key) for key in _NUMBERS if key in _FIELDS["merge"]}
    values["pcb_scope"] = fields.choice("pcb_scope", ("global", "tensor"))
    values["task"] = _task(fields)
    encoder_only = fields.flag("encoder_only")
    fields.text("base", required=True)
    count = len(fields.texts("models"))
    weights, source_bases = _weights(fields, count), _source_bases(fields, count)
    _refuse_unused(fields, method, {**values, "eval_data": fields.text("eval_data")}, weights, encoder_only,
                   source_bases)
    if method == "architecture" and "eval_data" not in fields:
        raise UserError("The method architecture needs eval_data: labelled rows that show whether a layer swap helps.",
                        "Pick a dataset for eval_data.", field="eval_data")

    models, base = _models_to_compare(fields), fields.model("base", required=True)
    limit = values["eval_limit"] or str(_DEFAULTS["eval_limit"])
    if "eval_data" in fields:
        values["eval_data"] = _enough_rows(fields.dataset("eval_data"), limit)
    if method == "architecture":
        # Each layer of each model is tried on all rows.
        _check_time(base, values["eval_data"], "eval_limit", limit,
                    values["eval_max_length"] or "256", swaps_from=sum(m.ref != base.ref for m in models))
    title, settings = METHODS[method]
    used = {key: values.get(key) for key in settings}
    special = _in_words(used)
    args = [(None, m) for m in models] + _given(base=base, method=method)
    if method != "architecture":
        shares = set(weights.split(",")) if weights else set()
        special = ([f"weights {weights.replace(',', ':')}"] if len(shares) > 1 else []) + \
            (["encoder only"] if encoder_only else []) + (["several bases"] if source_bases else []) + special
        args += [("--source-base", source or "-") for source in source_bases] + _given(weights=weights)
        if encoder_only is not None:
            args.append(("--encoder-only" if encoder_only else "--include-heads", None))
    args += _given(**used, output=OUTPUT["merge"])
    return args, f"{_sum(models)} ({', '.join([title, *special])})"


def _refuse_unused(fields: _Body, method: str, settings: Dict[str, Optional[str]], weights: Optional[str],
                   encoder_only: Optional[bool], source_bases: List[Optional[Source]]) -> None:
    """Refuse a setting that the method does not use: people would take the result for something that it is not.
    Older clients send a task and a seed with every merge, and usual values of other methods. These do no harm."""
    title, own = METHODS[method]
    fields.unused.update(settings.keys() - own)
    for key in settings.keys() - {*own, "task", "seed"}:
        if _value(key, settings[key]) not in (None, _DEFAULTS.get(key)):
            users = [name for name, (_, theirs) in METHODS.items() if key in theirs]
            raise UserError(f"{key} belongs to the method{'s' * (len(users) > 1)} {' and '.join(users)}, and this is "
                            f"a{'n' * (method[0] in 'aeiou')} {method} merge.",
                            f"Choose {'one of these' if len(users) > 1 else 'that method'}, or leave {key} out.",
                            field=key)
    if method == "architecture":
        fields.unused.update(("weights", "source_bases", "encoder_only"))
        for key, has_effect in (("weights", weights and len(set(weights.split(","))) > 1),
                                ("encoder_only", encoder_only), ("source_bases", source_bases)):
            if has_effect:
                raise UserError(f"{key} has no effect in an architecture merge ({title} on the page): it takes whole "
                                "layers from the models, and the classifier from the base.",
                                f"Choose another method, or leave {key} out.", field=key)


def _value(key: str, text: Optional[str]) -> Any:
    """A setting as it was before it became text for the command line."""
    if text is None or type(_DEFAULTS.get(key, "")) is str:
        return text
    number = float(text)
    return int(number) if number.is_integer() else number


def _in_words(settings: Dict[str, Any]) -> List[str]:
    """The settings that are not the defaults. Merges that differ must not look the same in a table of scores."""
    data = settings.get("eval_data")
    words = [f"chosen on {data.label}"] if data else []
    given = {key: _value(key, settings.get(key)) for key in _IN_TITLE}
    if data and given["eval_limit"] is not None:
        rows = _rows_used(data, given["eval_limit"])
        given["eval_limit"] = None if rows == _rows_used(data, _DEFAULTS["eval_limit"]) else rows
    return words + [_IN_TITLE[key].format(value) for key, value in given.items() if value not in (None, _DEFAULTS[key])]


def _rows_used(data: Source, limit: Any) -> str:
    """How many rows count with this limit (0 for none), as far as that is known before the job runs."""
    most = min(limit or math.inf, data.rows or math.inf)
    if most == math.inf or most == data.rows and not data.hub_dataset:
        return "all rows"
    # A dataset on Hugging Face can have fewer than this server reads of it. The rows of the operator are not counted.
    return f"{'at most ' * bool(data.hub_dataset or not data.rows)}{most:,} row{'s' * (most != 1)}"


def _evaluate(fields: _Body) -> Tuple[Args, str]:
    values = {key: fields.number(key) for key in ("batch_size", "max_length", "limit")}
    metric, task = fields.choice("metric", ("auto", "binary", "macro")), _task(fields)
    fields.text("model", required=True)
    # The last two are how older clients name the dataset. One is enough.
    names = ("dataset_ref", "test_file", "dataset")
    key = next((name for name in names if name in fields), "dataset_ref")
    fields.unused.update({*names} - {key})
    fields.text(key, required=True)
    model, head_from, whole = fields.model("model"), fields.model("head_from"), fields.dataset(key)
    dataset = _enough_rows(whole, values["limit"])
    _check_time(model, dataset, "limit", values["limit"], values["max_length"] or "512")
    # Like the name of a merge: with the settings that are not the usual ones.
    title, limit, length = f"{model.label} on {dataset.label}", int(values["limit"] or 0), values["max_length"] or "512"
    if 0 < limit < (whole.rows or math.inf):
        title += f", {_rows_used(whole, limit)}"
    if length != "512":
        title += f", {int(length):,} tokens"
    if metric in ("binary", "macro"):
        title += ", class 1 only" if metric == "binary" else ", average over all classes"
    return [(None, model), *_given(test_file=dataset, task=task, head_from=head_from, metric=metric, **values)], title


def _enough_rows(data: Source, limit: Optional[str]) -> Source:
    """Of a dataset on Hugging Face, as many rows as the command line tool reads to pick `limit` of them. Then both pick
    the same ones."""
    if not data.hub_dataset or not data.rows or not int(limit or 0):
        return data
    rows = min(data.rows, max(int(limit or 0), SAMPLED_FROM))
    return replace(data, rows=rows, hub_dataset=replace(data.hub_dataset, rows=rows))


def _export(fields: _Body) -> Tuple[Args, str]:
    format_ = fields.choice("format", list(FORMATS)) or "huggingface"
    max_length = fields.number("max_length")
    title, whole = FORMATS[format_], format_ == "huggingface"
    if not library.features().get(format_, True):
        raise UserError(f"This server cannot write {title} files.", "Pick another format.", field="format")
    model = fields.model("model", required=True)
    if whole:           # nothing is traced, so no length is needed
        max_length = None
        fields.unused.add("max_length")
    # The slash: not only the file itself, but a folder with its tokenizer.
    output = OUTPUT["export"] + "/" * (not whole)
    return [(None, model), *_given(format=format_, max_length=max_length, output=output)], f"{model.label} as {title}"


# Measured for models like CodeBERT, with 12 layers of width 768: seconds of one CPU for a row of 256 tokens.
_SECONDS_PER_ROW = 0.36
_GRAPHICS_CARD = Path("/dev/nvidiactl").exists()        # many times faster than any CPU


def _check_time(model: Source, data: Source, field: str, limit: Optional[str], tokens: str,
                swaps_from: Optional[int] = None) -> None:
    """Refuse at once what cannot end within the time limit, instead of letting it block the queue until then.

    This is an estimate, so it only refuses what would need several times as long.
    """
    folder = _folder(model)
    about = facts.model_facts(folder) or {} if folder else {}
    layers, width = about.get("num_hidden_layers"), about.get("hidden_size")
    rows = min(int(limit or 0) or math.inf, data.rows or math.inf)
    if _GRAPHICS_CARD or not layers or not width or rows == math.inf:
        return
    rounds = 1 if swaps_from is None else swaps_from * layers
    # Most models read no more than 512 tokens, whatever the request says. And a row has at most as many as bytes.
    length = min(int(tokens), 512, data.path.stat().st_size / data.rows if data.path and data.rows else math.inf)
    size = layers / 12 * (width / 768) ** 2 * length / 256
    seconds = rows * rounds * size * _SECONDS_PER_ROW / config.WORKER_THREADS
    if seconds > 4 * config.WORKER_TIMEOUT_SEC:
        unit = 3600 if seconds >= 3600 else 60
        possible = float(f"{rows * config.WORKER_TIMEOUT_SEC / seconds:.2g}")
        length_field = field.replace("limit", "max_length")
        raise UserError(f"This would take about {_duration(math.ceil(seconds / unit) * unit)}, but a job may run for "
                        f"{_duration(config.WORKER_TIMEOUT_SEC)} on this server.",
                        f"Use fewer rows, {possible:,.0f} at most, a smaller {length_field}, or "
                        f"{'smaller models' if swaps_from else 'a smaller model'}." if possible >= 1 else
                        "Use fewer rows and fewer models.", field=field)


_READERS = {"inspect": _inspect, "merge": _merge, "evaluate": _evaluate, "export": _export}


def _task(fields: _Body) -> Optional[str]:
    return fields.choice("task", [t["name"] for t in library.tasks()]) if "task" in fields else None


def _weights(fields: _Body, count: int) -> Optional[str]:
    """Weights come as "1,1,0.5" or as a list. Returned as text without anything that is not a number."""
    given = fields._fields.get("weights")
    if given is None or given == "":
        return None
    entries = given.split(",") if isinstance(given, str) else given
    try:
        numbers = [float(w) for w in entries]
    except (TypeError, ValueError, OverflowError):
        numbers = [math.nan]
    if type(entries) is not list or any(type(w) is bool for w in entries) \
            or not all(math.isfinite(n) and n >= 0 for n in numbers):
        raise UserError("weights must be numbers, 0 or higher, such as 1,1,0.5.", field="weights")
    if len(numbers) != count:
        raise UserError(f"weights must have one number per model ({count}), but there are {len(numbers)}.",
                        field="weights")
    if not any(numbers):
        raise UserError("At least one of the weights must be above 0.", field="weights")
    return ",".join(f"{n:g}" if float(f"{n:g}") == n else repr(n) for n in numbers)


def _for_first_rows(kind: str, args: Args) -> str:
    """The command, if a dataset on Hugging Face has more rows than this server reads. Without a limit, it would then
    use all of them, and people who run it would get other scores than on the page."""
    option, usual = ("--limit", "0") if kind == "evaluate" else ("--eval-limit", str(_DEFAULTS["eval_limit"]))
    limit = next((value for name, value in args if name == option and isinstance(value, str)), usual)
    most = next((value.rows for _, value in args if isinstance(value, Source) and value.hub_dataset), None)
    if most and not 0 < int(limit) <= most:
        args = [*(arg for arg in args if arg[0] != option), (option, str(most))]
    return _as_command(kind, args)


def _as_command(kind: str, args: Args) -> str:
    """The same job as a command for a terminal. What only this server has appears as ./name."""
    names = file_names(value for _, value in args if isinstance(value, Source))
    words = ["mergese", kind]
    for option, value in sorted(args, key=lambda arg: arg[0] is not None):     # models first
        if isinstance(value, Source):
            is_known = value.everywhere or value.ref.startswith("/")    # the latter: a path, where those are allowed
            value = value.ref if is_known else f"./{names[value]}"
        words += [word for word in (option, value) if word is not None]
    return shlex.join(words)
