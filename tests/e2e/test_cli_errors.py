"""Typical mistakes on the command line. Each must end in exit code 2 and one plain sentence that names
the thing to fix, without a traceback and without a half-made result."""
from __future__ import annotations

import os
import pickle
import zipfile

import pytest

from . import models
from .harness import assert_refused, mergese, read_json


@pytest.fixture
def merging(tiny, tmp_path):
    """Run a merge that is fine except for what the test changes."""
    def run(*options, first="clone_a", second="clone_b", base="base", output="out"):
        return mergese("merge", tiny / first, tiny / second, "--base", tiny / base, "--method", "average",
                       "-o", tmp_path / output, *options)
    return run


@pytest.fixture
def evaluating(tiny, tmp_path):
    """Evaluate a two-label model on a CSV file with the given content."""
    def run(content, *options, model="vuln_hf"):
        data = tmp_path / "rows.csv"
        data.write_bytes(content if isinstance(content, bytes) else content.encode())
        return mergese("evaluate", tiny / model, "--test-file", data, "--max-length", "64",
                       "--json-out", tmp_path / "report.json", *options)
    return run


# ---- models ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("command", [
    ["merge", "{tiny}/clone_a", "{gone}", "--base", "{tiny}/base", "-o", "{out}"],
    ["merge", "{tiny}/clone_a", "{tiny}/clone_b", "--base", "{gone}", "-o", "{out}"],
    ["merge", "{tiny}/clone_a", "nobody/no-such-model", "--base", "{tiny}/base", "-o", "{out}"],
    ["inspect", "{tiny}/clone_a", "{gone}"],
    ["evaluate", "{gone}", "--test-file", "{tiny}/pairs.csv"],
    ["export", "{gone}", "-o", "{out}"],
], ids=["merge", "merge, the base", "merge, a Hub name while offline", "inspect", "evaluate", "export"])
def test_model_that_does_not_exist(tiny, tmp_path, command):
    places = {"tiny": tiny, "gone": tmp_path / "no-such-model", "out": tmp_path / "out"}
    run = mergese(*(part.format(**places) for part in command))
    assert_refused(run, "no-such-model")
    assert not (tmp_path / "out" / "config.json").exists(), "a failed command left something that looks like a model"


@pytest.mark.parametrize("command", ["merge", "inspect"])
def test_a_single_model_is_not_enough(tiny, tmp_path, command):
    options = ["--base", tiny / "base", "-o", tmp_path / "out"] if command == "merge" else []
    assert_refused(mergese(command, tiny / "clone_a", *options), ("two", "2", "at least"))


def test_base_of_another_size(merging, tiny, tmp_path):
    models.smaller_model(tiny / "base", tmp_path / "small-base", hidden=32)
    assert_refused(merging(base=tmp_path / "small-base"), "48", "32")


def _cut_in_half(folder):
    weights = folder / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:weights.stat().st_size // 2])


def _without_config(folder):
    (folder / "config.json").unlink()


def _without_weights(folder):
    (folder / "model.safetensors").unlink()


@pytest.mark.parametrize("damage, mentions", [
    (_cut_in_half, ("damaged", "incomplete", "corrupt", "truncated", "broken", "read", "load", "open")),
    (_without_config, "config.json"),
    (_without_weights, ("weights", "model.safetensors")),
], ids=["half a weights file", "no config.json", "no weights"])
def test_damaged_model_folder(merging, tiny, tmp_path, damage, mentions):
    damage(models.copy_model(tiny / "clone_b", tmp_path / "bad-copy"))
    assert_refused(merging(second=tmp_path / "bad-copy"), "bad-copy", mentions)


class _Payload:
    """A pickle that runs code when it is opened, like a booby-trapped checkpoint."""
    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (os.system, (f"touch '{self.marker}'",))


@pytest.mark.parametrize("file", ["pytorch_model.bin", "classifier_head.bin"])
def test_checkpoint_with_hidden_code_is_refused_and_not_run(merging, tiny, tmp_path, file):
    marker = tmp_path / "the-code-was-run"
    trap = models.copy_model(tiny / "clone_b", tmp_path / "trap", keep_weights=file != "pytorch_model.bin")
    with zipfile.ZipFile(trap / file, "w") as z:                       # the layout torch.save writes
        z.writestr("archive/data.pkl", pickle.dumps({"classifier": _Payload(marker)}, protocol=2))
        z.writestr("archive/version", "3\n")
        z.writestr("archive/byteorder", "little")
    run = merging(second=trap)
    assert not marker.exists(), "opening the checkpoint ran the code hidden in it"
    if run.code or file == "pytorch_model.bin":
        assert_refused(run, (file, "trap"))
    else:
        assert any(file in w or "trap" in w for w in run.warnings()), run.report(
            "The classifier was not read, and nobody told the user.")


# ---- options ---------------------------------------------------------------------------------------

NONSENSE = {
    "--weights 1,1,1": ["weight", ("2", "two"), ("3", "three")],
    "--weights a,b": ["weight"],
    "--weights 0,0": ["weight"],
    "--weights nan,1": ["weight"],
    "--method ties --trim-percentile 150": [("trim-percentile", "trim percentile")],
    "--method dare-ties --drop-rate 1": [("drop-rate", "drop_rate", "drop rate")],
    "--method pcb --pcb-ratio 0": [("pcb-ratio", "pcb ratio")],
    "--method architecture": ["--eval-data"],
    "--source-base -": ["--source-base"],           # given once for two models
}


@pytest.mark.parametrize("options", NONSENSE)
def test_merge_option_that_makes_no_sense(merging, tmp_path, options):
    assert_refused(merging(*options.split()), *NONSENSE[options])
    assert not (tmp_path / "out" / "config.json").exists()


def test_folder_with_files_is_not_overwritten(merging, tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "notes.txt").write_text("my results")
    assert_refused(merging(), "out", ("empty", "already", "exists"))
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["notes.txt"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write anywhere")
def test_folder_without_write_permission(merging, tmp_path):
    (tmp_path / "read-only").mkdir(mode=0o500)
    assert_refused(merging(output="read-only/out"), "read-only", ("permission", "write", "writable"))


def test_report_in_a_folder_that_does_not_exist(evaluating, tiny, tmp_path):
    """Create the folder or refuse at once, but do not lose the result of a long run."""
    run = evaluating((tiny / "single.csv").read_bytes(), "--json-out", tmp_path / "new-folder" / "r.json")
    if run.code == 0:
        assert read_json(tmp_path / "new-folder" / "r.json")["accuracy"] == 1.0
    else:
        assert_refused(run, "new-folder")


# ---- data ------------------------------------------------------------------------------------------

GOOD = "code,label\nint alpha eval,1\nint alpha beta,0\n"
THIRD_ROW = ("row 3", "row 4", "line 4")             # with or without counting the header


@pytest.mark.parametrize("content, mentions", [
    ("", [("empty", "no rows", "no data")]),
    ("code,label\n", [("empty", "no rows", "no data", "no examples")]),
    (GOOD + "int beta,vulnerable\n", ["label", ("vulnerable", *THIRD_ROW)]),
    (GOOD + "int beta,\n", ["label"]),
    (GOOD + "int beta,0.5\n", ["label", ("0.5", *THIRD_ROW)]),
    (GOOD + "int beta,-1\n", ["label", ("-1", *THIRD_ROW)]),
    (GOOD + "int beta,5\n", ["label", "5"]),
    ("source,target\nint alpha,1\n", ["code", "label", ("column", "header")]),
    ("code\nint alpha\n", ["label", ("column", "header")]),
    (b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + bytes(range(256)) * 20, [("csv", "text", "utf-8", "utf8", "encoding", "column")]),
], ids=["empty file", "header only", "text label", "blank label", "fractional label", "negative label",
        "label the model does not know", "unknown columns", "no label column", "a photo"])
def test_csv_that_cannot_be_used(evaluating, tmp_path, content, mentions):
    assert_refused(evaluating(content), *mentions)
    assert not (tmp_path / "report.json").exists(), "a result was written although the data is unusable"


def test_csv_that_does_not_exist(tiny, tmp_path):
    run = mergese("evaluate", tiny / "vuln_hf", "--test-file", tmp_path / "no-such-file.csv")
    assert_refused(run, "no-such-file.csv")


def test_dataset_name_that_does_not_exist(tiny):
    assert_refused(mergese("evaluate", tiny / "vuln_hf", "--dataset", "no-such-benchmark"), "no-such-benchmark")


def _excel(content: bytes) -> bytes:
    return b"\xef\xbb\xbf" + content.replace(b"\n", b"\r\n")


def _one_huge_cell(content: bytes) -> bytes:
    return content + b'"' + b"int alpha beta\n" * 12_000 + b'",0\n'


@pytest.mark.parametrize("change, n_extra", [(_excel, 0), (_one_huge_cell, 1)],
                         ids=["saved by Excel (byte order mark, CRLF)", "a 180,000 character function"])
def test_unusual_but_correct_csv(evaluating, tiny, tmp_path, change, n_extra):
    evaluating(change((tiny / "single.csv").read_bytes().replace(b"\r\n", b"\n"))).ok()
    report = read_json(tmp_path / "report.json")
    assert report["n_examples"] == 120 + n_extra
    assert report["accuracy"] > 0.99


@pytest.mark.parametrize("encoding", ["latin-1", "utf-16"])          # utf-16: what Windows calls Unicode
def test_csv_in_another_encoding_works_or_is_explained(evaluating, tiny, tmp_path, encoding):
    run = evaluating(((tiny / "single.csv").read_text(encoding="utf-8") + "int größe,0\n").encode(encoding))
    if run.code:
        assert_refused(run, ("utf-8", "utf8", "encoding"))
    else:
        assert read_json(tmp_path / "report.json")["n_examples"] == 121


def test_three_classes_without_naming_a_task(evaluating, tiny, tmp_path):
    """The default task has two classes. Three labels in the data are no reason to crash."""
    run = evaluating((tiny / "multi.csv").read_bytes(), model="commit_hf")
    if run.code:
        assert_refused(run, ("--task", "--metric"))
    else:
        report = read_json(tmp_path / "report.json")
        assert (report["mode"], report["num_classes"], report["accuracy"]) == ("macro", 3, 1.0)


def test_rows_longer_than_the_model_can_read(tiny, tmp_path):
    """These models read 64 tokens; --max-length is left at its default of 512."""
    data = models.write_rows(tmp_path / "long.csv", [["int alpha " * 60 + "eval", "eval " + "int alpha " * 60]], [0, 1])
    run = mergese("evaluate", tiny / "vuln_hf", "--test-file", data, "--json-out", tmp_path / "r.json")
    if run.code:
        assert_refused(run, ("max-length", "max_length"), "64")
    else:
        assert read_json(tmp_path / "r.json")["truncated_examples"] == 2


def test_unknown_command():
    assert_refused(mergese("merg"), "merg")
