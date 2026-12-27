"""What the other test_engine_*.py files share: running commands on the tiny models, and reading what comes out.

Those files test MergeSE the way a user meets it: a command goes in; messages, reports and
model folders come out.
"""
import json
import shutil
import sys
from pathlib import Path

import torch
import transformers     # here, because its log keeps the stderr that it finds at first, and in a test that is closed soon
from click.testing import CliRunner
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mergese import cli  # noqa: E402


def run(*args, code: int = 0) -> str:
    """Run a command, check how it ends, and return everything it printed."""
    result = CliRunner().invoke(cli, [str(a) for a in args])
    assert result.exit_code == code, f"exit code {result.exit_code}, not {code}:\n{result.output}"
    if code:
        # The contract with the web server: the output ends with the error, in plain words.
        assert "\nError: " in "\n" + result.output, result.output
        assert code == 1 or "Traceback" not in result.output
    return result.output


def error(*args) -> str:
    """Run a command that has to be refused, and return the message."""
    return ("\n" + run(*args, code=2)).split("\nError: ")[-1]


def report(folder: Path, *args) -> dict:
    """Run a command that has to work, and return its JSON report. `folder` is for temporary files."""
    path = folder / f"report-{len(list(folder.glob('report-*.json')))}.json"
    run(*args, "--json-out", path)
    return json.loads(path.read_text(encoding="utf-8"))


def f1(folder: Path, model: Path, csv: Path, *args) -> float:
    return report(folder, "evaluate", model, "--test-file", csv, *args)["f1"]


def tensors(model: Path) -> dict:
    """All weights in a model folder, with a separate classifier as classifier.weight and classifier.bias."""
    found = load_file(model / "model.safetensors")
    if (model / "classifier_head.safetensors").exists():
        head = load_file(model / "classifier_head.safetensors")
    elif (model / "classifier_head.bin").exists():
        head = torch.load(model / "classifier_head.bin", weights_only=True)["classifier"]
    else:
        head = {}
    return {**found, **{f"classifier.{n}": t for n, t in head.items()}}


def by_hand(folder: Path, rows: list, max_length: int = 64) -> tuple:
    """Token ids and logits, computed with transformers alone."""
    tok = transformers.AutoTokenizer.from_pretrained(folder)
    batch = tok(*map(list, zip(*rows)), padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    batch = {n: batch[n] for n in ("input_ids", "attention_mask")}
    with torch.no_grad():
        if (folder / "classifier_head.bin").exists():
            head = torch.load(folder / "classifier_head.bin", weights_only=True)["classifier"]
            first = transformers.AutoModel.from_pretrained(folder).eval()(**batch).last_hidden_state[:, 0]
            return batch, first @ head["weight"].T + head["bias"]
        full = transformers.AutoModelForSequenceClassification.from_pretrained(folder).eval()
        return batch, full(**batch).logits


def assert_same(a: dict, b: dict) -> None:
    assert sorted(a) == sorted(b)
    assert [n for n in a if not torch.equal(a[n], b[n])] == []


def rewrite(source: Path, target: Path, change=lambda name, t: (name, t), form: str = "safetensors") -> Path:
    """Copy a model folder, with changed tensors (and names) or in another file format."""
    shutil.copytree(source, target)
    weights = dict(change(n, t) for n, t in load_file(target / "model.safetensors").items())
    (target / "model.safetensors").unlink()
    if form == "safetensors":
        save_file(weights, target / "model.safetensors", metadata={"format": "pt"})
    elif form == "sharded":
        names = {n: f"model-0000{1 + i % 2}-of-00002.safetensors" for i, n in enumerate(sorted(weights))}
        for file in set(names.values()):
            save_file({n: t for n, t in weights.items() if names[n] == file}, target / file,
                      metadata={"format": "pt"})
        (target / "model.safetensors.index.json").write_text(json.dumps({"metadata": {},
                                                                         "weight_map": names}))
    else:
        torch.save(weights, target / "pytorch_model.bin", _use_new_zipfile_serialization=form == "bin")
    return target


def edit_json(path: Path, **values) -> None:
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **values}))
