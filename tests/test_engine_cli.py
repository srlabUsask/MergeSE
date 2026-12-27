"""The contract that the web server relies on: exit codes, messages, progress, and the inspection report."""
import codecs
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

import mergese
import mergese_data
import mergese_models
from test_engine_checkpoints import bias_free, layer, part, renamed
from test_engine_fixtures import edit_json, error, report, rewrite, run, tensors


def test_version():
    assert mergese.__version__ == "2.1.0"
    assert "2.1.0" in run("--version")


class PanicException(BaseException):
    """What libraries that are written in Rust raise, such as tokenizers. It is no Exception."""


@pytest.mark.parametrize("failure", [KeyError, PanicException])
def test_an_unexpected_failure_ends_with_a_plain_sentence(models, tmp_path, monkeypatch, failure):
    def broken(*args, **kwargs):
        raise failure("some detail")
    monkeypatch.setattr(mergese, "_merge_each", broken)
    text = run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o",
               tmp_path / "out", code=1)
    before, _, last = text.rpartition("Error: ")
    assert "Traceback" in before and failure.__name__ in before
    assert failure.__name__ not in last and "issues" in last


@pytest.mark.parametrize("failure, words", [
    (OSError(28, "No space left on device"), "disk is full"), (OSError(122, "Disk quota exceeded"), "disk quota"),
    (OSError(27, "File too large"), "`ulimit -f`"),
    (SafetensorError("Error while serializing: I/O error: No space left on device (os error 28)"), "disk is full"),
    (SafetensorError("Error while serializing: I/O error: Disk quota exceeded (os error 122)"), "disk quota"),
    (SafetensorError("Error while serializing: I/O error: File too large (os error 27)"), "`ulimit -f`"),
    (MemoryError(), "not enough memory"), (RuntimeError("DefaultCPUAllocator: can't allocate memory"), "memory"),
    (RuntimeError("can't start new thread"), "`ulimit -u`"),
    (PanicException('ThreadPoolBuildError { kind: IOError(Os { code: 11, message: "Resource temporarily unavailable" }) }'),
     "`ulimit -u`")],
    ids=str)
def test_a_full_machine_is_not_a_defect(models, tmp_path, monkeypatch, failure, words):
    def broken(*args, **kwargs):
        raise failure
    monkeypatch.setattr(mergese, "save_model", broken)
    assert words in error("merge", models / "clone_a", models / "clone_b", "--base", models / "base",
                          "-o", tmp_path / "out")


@pytest.mark.parametrize("failure, words", [
    (MemoryError(), "There is not enough memory for this."), (RuntimeError("can't start new thread"), "The system does not allow"),
    (ImportError("tokenizers.abi3.so: failed to map segment from shared object"), "There is not enough memory for this."),
    (RuntimeError("std::bad_alloc"), "There is not enough memory for this."),
    (ValueError("Could not allocate bytes object!"), "There is not enough memory for this.")],
    ids=["memory", "threads", "library", "C++", "protobuf"])
@pytest.mark.parametrize("place", ["safetensors.safe_open", "torch.load", "transformers.AutoConfig.from_pretrained",
                                   "transformers.AutoModel.from_config", "transformers.AutoTokenizer.from_pretrained",
                                   "huggingface_hub.snapshot_download"])
def test_what_the_computer_lacks_is_not_the_fault_of_a_file(models, monkeypatch, place, failure, words):
    """With `ulimit -v`, an intact model was called damaged, and people were told to download it again."""
    def broken(*args, **kwargs):
        raise failure
    monkeypatch.setattr(place, broken)
    message = error("inspect", models / "clone_a", "org/not-here" if "hub" in place else models / "clone_b")
    assert words in message and "damaged" not in message and "config.json" not in message and "no folder" not in message


@pytest.mark.parametrize("args", [
    ("merge", "a", "b"), ("merge", "a", "--base", "b", "-o", "c"),
    ("merge", "a", "b", "--base", "c", "-o", "d", "--x"),
    ("merge", "a", "b", "--base", "c", "-o", "d", "--drop-rate", "1"),
    ("merge", "a", "b", "--base", "c", "-o", "d", "--pcb-ratio", "0"),
    ("merge", "a", "b", "--base", "c", "-o", "d", "--pcb-lambda", "nan"),
    ("inspect", "a"), ("evaluate",), ("nonsense",),
])
def test_wrong_options_are_refused_with_exit_code_2(args):
    assert error(*args)


MERGE = ("merge", "a", "b", "--base", "c", "-o", "d")


@pytest.mark.parametrize("args, what", [
    (("merge", "a", "", "--base", "c", "-o", "d"), "The name of a model"), ((*MERGE, "--base", ""), "--base"),
    ((*MERGE, "-o", " "), "--output"), ((*MERGE, "--weights", ""), "--weights"),
    ((*MERGE, "--source-base", "-", "--source-base", ""), "--source-base"), ((*MERGE, "--json-out", ""), "--json-out"),
    (("inspect", "a", "b", "--base", ""), "--base"), (("export", "a", "-o", ""), "--output"),
    (("evaluate", "", "--test-file", "t"), "The name of a model"), (("evaluate", "a", "--test-file", ""), "--test-file"),
    (("evaluate", "a", "--test-file", "t", "--head-from", ""), "--head-from")], ids=lambda x: x if isinstance(x, str) else x[0])
def test_an_empty_value_is_not_passed_over(args, what):
    """In a script, it comes from a variable whose name is misspelt. An empty --base ended in a traceback, an empty
    --output was the current folder, and with empty --weights all models counted the same, without a word."""
    assert error(*args) == f"{what} is empty. If it comes from a variable in a script, check that this variable is set.\n"


def test_empty_values_in_python_and_where_they_stand_for_the_default(models, tmp_path):
    a, b, base = (str(models / name) for name in ("clone_a", "clone_b", "base"))
    with pytest.raises(mergese.UserError, match="One of the models has an empty name."):
        mergese.merge_checkpoints([a, b], "", str(tmp_path / "out"))
    with pytest.raises(mergese.UserError, match="The output folder has no name."):
        mergese.merge_checkpoints([a, b], base, "")
    run("merge", a, b, "--base", base, "-o", tmp_path / "out", "--task", "", "--device", "")


def test_progress_comes_once_per_second(models, tmp_path, monkeypatch):
    clock = iter(range(100_000))        # every look at the clock comes half a second after the last one
    monkeypatch.setattr(mergese.time, "monotonic", lambda: next(clock) / 2)
    text = run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o",
               tmp_path / "out")
    text += run("evaluate", tmp_path / "out", "--test-file", models / "pairs.csv", "--batch-size", 8)
    text += run("inspect", models / "clone_a", models / "clone_b", models / "vuln_hf", "--base",
                models / "base")
    steps = [json.loads(line.split(" ", 1)[1]) for line in text.splitlines()
             if line.startswith("[progress] ")]
    for label, total in (("Merging tensors", 39), ("Scoring examples", 120), ("Comparing models", 3)):
        phase = [s for s in steps if s["label"] == label]
        assert all(set(s) == {"done", "total", "label"} and s["total"] == total for s in phase)
        assert phase[-1]["done"] == total
        assert len(phase) <= {39: 21, 120: 9, 3: 3}[total]


def test_the_output_is_whole_short_lines(models, tmp_path):
    """The web server reads the output line by line, as it comes from a process of its own. Progress bars that
    redraw themselves, colours, reports of the libraries and very wide tables made that hard to read."""
    program = Path(mergese.__file__)
    jobs = [("merge", models / "vuln_hf", models / "vuln_hf_b", "--base", models / "base", "-o",
             tmp_path / "out"),
            ("evaluate", models / "clone_a", "--test-file", models / "pairs.csv"),
            ("inspect", models / "clone_a", models / "clone_b", models / "vuln_hf", "--base",
             models / "base"),
            ("export", models / "vuln_hf", "-o", tmp_path / "exported")]
    started = [subprocess.Popen([sys.executable, str(program), *map(str, job)], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT) for job in jobs]
    for process in started:
        text = process.communicate(timeout=120)[0].decode("utf-8")
        assert process.returncode == 0, text
        assert "\r" not in text and "\x1b" not in text, text
        assert not re.search(r"it/s|LOAD REPORT|UserWarning|FutureWarning|Loading weights", text), text
        drawn = [line for line in text.splitlines() if re.match(r" \S|\s*─", line)]
        assert drawn and max(map(len, drawn)) <= 110


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no pseudo-terminals")
def test_nothing_is_cut_off_or_broken_in_a_narrow_terminal(models, tmp_path):
    """Rich shortened long values with an ellipsis, and broke task names that people have to copy."""
    def in_terminal(*args):
        import fcntl
        import pty
        import struct
        import termios
        child, terminal = pty.fork()
        if child == 0:          # what runs in here sees a terminal
            os.environ.pop("COLUMNS", None)
            os.execv(sys.executable, [sys.executable, mergese.__file__, *map(str, args)])
        fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 80, 0, 0))
        text = part = b""
        while part or not text:
            try:
                part = os.read(terminal, 4096)
            except OSError:         # how Linux says that the other side is gone
                break
            text += part
        assert os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) == 0, text.decode()
        return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text.decode())
    assert "vulnerability_detection " in in_terminal("tasks")
    text = in_terminal("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o",
                       tmp_path / "a-long-name-for-a-folder-that-does-not-fit-into-the-table")
    assert "Merging tensors ━" in text and "[progress]" not in text and "…" not in text


def test_warnings_are_printed_and_reported(models, tmp_path):
    path = tmp_path / "report.json"
    text = run("merge", models / "clone_a", models / "base", "--base", models / "base", "-o",
               tmp_path / "out", "--json-out", path)
    printed = re.findall(r"^Warning: (.*)$", text, re.M)
    assert printed and printed == json.loads(path.read_text())["warnings"]
    assert "Warning" not in run("merge", models / "clone_a", models / "clone_b", "--base", models / "base",
                                "-o", tmp_path / "out")


def test_a_report_that_cannot_be_written_is_noticed_first(models, tmp_path):
    message = error("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o",
                    tmp_path / "out", "--json-out", tmp_path)
    assert "Cannot write the report" in message and not (tmp_path / "out").exists()


def test_a_place_that_cannot_hold_a_result_is_noticed_first(models, tmp_path):
    """An export to a folder that is closed to the user went through all the work. Then it failed, with the name of a
    temporary file in the message."""
    file, closed = tmp_path / "file", tmp_path / "closed"
    file.write_text("mine")
    merge = ("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o")
    export = ("export", models / "clone_a", "-o")
    assert f"{file} is a file. Give the name of a folder." in error(*merge, file)
    for args, folder in ((merge, file / "new"), (export, file / "new"), ((*export, file / "new" / "model.onnx"), None)):
        message = error(*args, *([folder] if folder else []))
        assert f"Cannot create the folder {file / 'new'}: Not a directory." in message
    assert "Not a directory" in error("inspect", models / "clone_a", models / "clone_b", "--json-out", file / "new" / "r.json")
    assert file.read_text() == "mine"
    if os.geteuid() == 0:
        return          # nothing is closed to root
    closed.mkdir(mode=0o500)
    for args in ((*merge, closed), (*export, closed), (*export, closed / "model.onnx")):
        assert f"Cannot write to the folder {closed}: permission denied." in error(*args)


def test_a_folder_that_somebody_has_deleted_meanwhile(models, tmp_path, monkeypatch):
    (tmp_path / "gone").mkdir()
    monkeypatch.chdir(tmp_path / "gone")
    (tmp_path / "gone").rmdir()
    said = error("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", "made")
    assert said == "Cannot create the folder made: No such file or directory.\n"


def test_a_command_that_fails_leaves_no_empty_folders(models, tmp_path, monkeypatch):
    """After a slip in the name of a model, there was an empty folder with the name of the result."""
    monkeypatch.chdir(tmp_path)
    merge = ("merge", models / "clone_a", "./slip", "--base", models / "base", "-o")
    commands = [(*merge, "new/merged"), ("export", "./slip", "-o", "new/folder"), ("export", "./slip", "-o", "new/model.onnx"),
                ("evaluate", "./slip", "--test-file", models / "pairs.csv", "--json-out", "new/reports/one.json")]
    for args in commands:
        assert "There is no folder ./slip." in error(*args)
        assert not Path("new").exists(), args
    # What was there before stays.
    Path("new/merged").mkdir(parents=True)
    Path("new/notes.txt").write_text("mine")
    for args in commands:
        error(*args)
    assert sorted(p.name for p in Path("new").iterdir()) == ["merged", "notes.txt"]


@pytest.mark.parametrize("name, content", [
    ("test.csv", None), ("results.json", '{"accuracy": 0.9, "f1": 0.8}'), ("list.json", "[1, 2]"), ("notes.txt", "x")])
def test_a_report_does_not_replace_another_file(models, tmp_path, name, content):
    """With the name of the test data after --json-out, `evaluate` scored the model and then replaced the data."""
    path = tmp_path / name
    path.write_text(content or (models / "pairs.csv").read_text())
    before = path.read_bytes()
    data = path if content is None else models / "pairs.csv"
    for command in (("evaluate", models / "clone_a", "--test-file", data),
                    ("merge", models / "clone_a", models / "clone_b", "--base", models / "base",
                     "-o", tmp_path / "out")):
        message = error(*command, "--json-out", path)
        assert f"There is already a file {path}, and it is not a report of MergeSE." in message
        assert "--json-out" in message and path.read_bytes() == before and not (tmp_path / "out").exists()


@pytest.mark.parametrize("content", [
    "", '{"schema": 1, "kind": "merge", "mergese_version": "2.1.0", "elapsed_sec": 1}',
    # what 2.0.0 wrote
    '{"verdict": "RISKY", "models": [], "pairs": [], "base": null}',
    '{"accuracy": 0.9, "precision": 0.9, "recall": 0.9, "f1": 0.9, "n_examples": 9, "pair_mode": true}'])
def test_a_report_replaces_an_earlier_one(models, tmp_path, content):
    path = tmp_path / "report.json"
    path.write_text(content)
    run("inspect", models / "clone_a", models / "clone_b", "--json-out", path)
    assert json.loads(path.read_text())["kind"] == "inspect"


def test_a_report_that_does_not_fit_leaves_the_earlier_one(models, tmp_path):
    """The first half of the new one took its place. That is no JSON, so the same command was refused from then on."""
    resource = pytest.importorskip("resource")
    path = tmp_path / "report.json"
    command = ("inspect", *[models / "clone_a", models / "clone_b"] * 20, "--json-out", path)
    run(*command)
    before = path.read_text()
    assert len(before) > 12_000             # more than the copies of settings that the command makes for itself
    done = subprocess.run([sys.executable, mergese.__file__, *command], capture_output=True, text=True,
                          preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (10_000, 10_000)))
    assert done.returncode == 2 and "`ulimit -f`" in done.stderr and "Verdict: " in done.stdout
    assert path.read_text() == before and list(tmp_path.iterdir()) == [path]
    run(*command)


def test_a_report_goes_into_the_file_that_is_there(models, tmp_path):
    """Others may have a link to it or the right to read it, and a script may have it open. In a container, it can also
    be the only file that can be written."""
    path, link = tmp_path / "runs" / "monday.json", tmp_path / "latest.json"
    path.parent.mkdir()
    link.symlink_to(path)
    with path.open("w+") as script:
        path.chmod(0o640)
        path.parent.chmod(0o555)
        run("inspect", models / "clone_a", models / "clone_b", "--json-out", link)
        path.parent.chmod(0o755)
        assert json.load(script)["kind"] == "inspect"
    assert link.is_symlink() and path.stat().st_mode & 0o777 == 0o640 and list(path.parent.iterdir()) == [path]


def test_a_report_does_not_replace_what_the_command_made(models, tmp_path):
    """Nothing of that name is there when the work starts."""
    text = run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", tmp_path / "out",
               "--json-out", tmp_path / "out" / "config.json", code=2)
    assert "Merge complete" in text and "is not a report of MergeSE" in text
    assert json.loads((tmp_path / "out" / "config.json").read_text())["model_type"] == "roberta"


@pytest.mark.parametrize("stream, printed", [("stdout", "Evaluation of"), ("stderr", "holds pairs of code")])
def test_a_report_among_what_the_command_prints(models, tmp_path, stream, printed):
    """Batch systems send both streams to log files. Opened by its name, /dev/stdout is that file: the report replaced
    what earlier programs and the command itself had printed, and zeros took the place of the rest."""
    log = tmp_path / "job.log"
    log.write_text("an earlier program\n")
    with log.open("a") as out:
        streams = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, stream: out}
        done = subprocess.run([sys.executable, mergese.__file__, "evaluate", models / "clone_a", "--test-file",
                               models / "pairs.csv", "--task", "vulnerability_detection", "--json-out",
                               f"/dev/{stream}"], text=True, **streams)
    text = log.read_text()
    assert done.returncode == 0, text
    assert text.startswith("an earlier program\n") and printed in text and "\0" not in text
    assert json.loads(text[text.index("\n{\n"):])["kind"] == "evaluate"


@pytest.mark.parametrize("encoding, shown", [("cp1252", r"\u5408\u5e76"), ("cp1252:replace", "??"), ("ascii", "\u5408\u5e76"), ("utf-8", "\u5408\u5e76")])
def test_letters_that_the_terminal_does_not_know(models, tmp_path, encoding, shown):
    """On Windows, output that goes into a file has only the letters of one language. A merge of models with other letters in
    their names ended with an error, after all the work was done."""
    for name in "ab":
        shutil.copytree(models / f"clone_{name}", tmp_path / f"\u68c0\u6d4b\u5668-{name}")
    done = subprocess.run([sys.executable, mergese.__file__, "merge", tmp_path / "\u68c0\u6d4b\u5668-a", tmp_path / "\u68c0\u6d4b\u5668-b", "--base",
                           models / "base", "-o", tmp_path / "\u5408\u5e76"], capture_output=True, encoding="utf-8",
                          env={**os.environ, "PYTHONIOENCODING": encoding})
    assert done.returncode == 0, done.stderr
    assert f"{tmp_path}/{shown}" in done.stdout
    assert "\u68c0\u6d4b\u5668-a" in (tmp_path / "\u5408\u5e76" / "README.md").read_text(encoding="utf-8")


def test_names_of_classes_that_the_terminal_does_not_know(models, tmp_path, make):
    """All examples were scored, and then the program ended with an error, and with no report."""
    model = make("vuln_hf", "m", classes=["sicher", "L\u00fccke \u6f0f\u6d1e"])
    done = subprocess.run([sys.executable, mergese.__file__, "evaluate", model, "--test-file", models / "single.csv", "--json-out", tmp_path / "r"],
                          capture_output=True, env={**os.environ, "LC_ALL": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0"})
    assert done.returncode == 0 and rb"L\xfccke \u6f0f\u6d1e" in done.stdout, done.stderr
    assert json.loads((tmp_path / "r").read_text())["n_examples"] == 120
    # The name of a file can hold bytes that are no text. They stay what they are, as in the output of other programs.
    codecs.register_error("mergese", mergese._escaped)
    assert "r\udce9sum\udce9 \u6f0f \ud800".encode("ascii", "mergese") == rb"r" b"\xe9" rb"sum" b"\xe9" rb" \u6f0f \ud800"


def test_a_row_of_a_table_is_one_line_of_the_report(models, tmp_path):
    """The confusion matrix of 1,000 classes holds a million numbers. With one number on a line, that was 11 MB."""
    report = {"labels": ["[\n  1,\n  2\n]", "[1,  2]"], "matrix": [[1, 20], [300, 4]], "none": [], "f1": [0.5, None]}
    text = mergese._as_json(report)
    assert '"matrix": [\n    [1, 20],\n    [300, 4]\n  ]' in text and json.loads(text) == report

    command = ("evaluate", models / "clone_a", "--test-file", models / "pairs.csv", "--json-out")
    run(*command, tmp_path / "report.json")
    for text in ((tmp_path / "report.json").read_text(), run(*command, "/dev/stdout")):
        assert re.search(r'"matrix": \[\n +\[\d+, \d+\],\n +\[\d+, \d+\]\n +\]', text), text


# ---- names of models and data ------------------------------------------------

def test_the_address_of_a_page_does_as_well_as_a_name(models, tmp_path, monkeypatch):
    """People copy it from their browser. MergeSE said that such a model "only works on a MergeSE server"."""
    find = mergese_models.find_folder       # all tiny models are on the Hub now, and the pairs are a dataset there
    monkeypatch.setattr(mergese_models, "find_folder", lambda ref, **options: (
        models / ref[len("somebody/"):] if ref.startswith("somebody/") else find(ref, **options)))
    monkeypatch.setattr(mergese_data.HubDataset, "download", lambda self, target, **options: (
        shutil.copyfile(models / "pairs.csv", target) and ([], False, "d" * 40)))
    page = "https://huggingface.co/somebody/{}".format
    data = "https://huggingface.co/datasets/somebody/pairs/viewer"

    def made(*args) -> dict:
        assert "huggingface.co" not in run(*args, "--json-out", tmp_path / "report.json")
        return json.loads((tmp_path / "report.json").read_text())
    two = (page("clone_a"), page("clone_b") + "/tree/main", "--base", page("base"))
    seen = made("inspect", *two)
    assert seen["base"] == "somebody/base"
    assert [m["path"] for m in seen["models"]] == ["somebody/clone_a", "somebody/clone_b"]
    seen = made("merge", *two, "--source-base", "-", "--source-base", page("vuln_hf"), "-o", tmp_path / "merged")
    assert seen["base"] == "somebody/base" and [(m["model"], m["source_base"]) for m in seen["models"]] == [
        ("somebody/clone_a", "somebody/base"), ("somebody/clone_b", "somebody/vuln_hf")]
    assert "- somebody/clone_b\n" in (tmp_path / "merged" / "README.md").read_text()
    seen = made("merge", page("clone_a"), page("clone_b"), "--base", page("clone_a"), "--method", "architecture",
                "--eval-data", data, "--eval-limit", 8, "-o", tmp_path / "swapped")
    assert seen["parameters"]["eval_data"] == "hf-dataset://somebody/pairs"
    # Whoever made a dataset can change it at any time, too.
    versions = {"hf-dataset://somebody/pairs": "d" * 40}
    assert seen["hub_versions"] == versions and "hub_versions" not in seen["stats"]
    assert f"- Versions on Hugging Face: hf-dataset://somebody/pairs {'d' * 40}" in (tmp_path / "swapped/README.md").read_text()
    for option in ("--test-file", "--dataset"):
        seen = made("evaluate", page("base"), "--head-from", page("clone_a"), option, data, "--limit", 8)
        assert [seen[key] for key in ("model", "head", "dataset")] == [
            "somebody/base", "from:somebody/clone_a", "hf-dataset://somebody/pairs"]
        assert seen["hub_versions"] == versions

    assert made("export", page("clone_a"), "-o", tmp_path / "exported")["model"] == "somebody/clone_a"


def test_a_dataset_that_goes_on_after_the_rows_that_were_read(models, tmp_path, monkeypatch):
    monkeypatch.setattr(mergese_data.HubDataset, "download", lambda self, target, **options: (
        shutil.copyfile(models / "pairs.csv", target) and ([], bool(self.rows), "d" * 40)))
    for limit, printed in ((0, "120"), (8, "8 (a random sample of the first 120)"), (120, "120 (the first ones of the dataset)")):
        shown = run("evaluate", models / "clone_a", "--test-file", "hf-dataset://somebody/pairs", "--limit", limit,
                    "--json-out", tmp_path / "report.json")
        assert re.search(r"Examples\W+(.*?)\W*\n", shown)[1] == printed.rstrip(")"), shown
        assert json.loads((tmp_path / "report.json").read_text())["first_rows_only"] is bool(limit)


@pytest.mark.parametrize("name, words", [
    ("server://a", "a name on a MergeSE server, and only works there"),
    ("job://3f2a/merged", "a name on a MergeSE server, and only works there"),
    ("https://example.org/a", "not a model that MergeSE can open"),
    ("hf://somebody/a", "not a model that MergeSE can open"),
    ("bundled://bigclonebench", "not a model that MergeSE can open"),
    ("https://huggingface.co/datasets/somebody/a", "hf-dataset://somebody/a is not a model"),
    ("https://huggingface.co/spaces/somebody/a", "cannot tell which model"),
])
def test_names_that_stand_for_no_model(models, name, words):
    message = error("inspect", models / "clone_a", name)
    assert words in message and ("MergeSE server" in message) == ("server" in words)


def test_a_dataset_without_its_prefix(models):
    for option in ("--test-file", "--dataset"):
        assert "write hf-dataset://somebody/pairs." in error("evaluate", models / "clone_a", option, "somebody/pairs")


def test_python_programs_can_pass_paths(models, tmp_path):
    """They have Path objects at hand. These failed with "'PosixPath' object has no attribute 'strip'"."""
    two, base = [models / "clone_a", models / "clone_b"], models / "base"
    made = [mergese.inspect_models(two, base),
            mergese.merge_checkpoints(two, base, tmp_path / "merged", source_bases=[base, None]),
            mergese.evaluate_model(tmp_path / "merged", models / "pairs.csv", limit=8, head_from=two[0]),
            mergese.export_model(tmp_path / "merged", tmp_path / "exported")]
    assert [json.loads(json.dumps(r))["kind"] for r in made] == ["inspect", "merge", "evaluate", "export"]


def test_tasks():
    listed = json.loads(run("tasks", "--json"))
    assert {"clone_detection", "custom"} <= {t["name"] for t in listed}
    assert "vulnerability_detection" in run("tasks")


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------

def inspect(folder, *args):
    made = report(folder, "inspect", *args)
    assert made["reasons"] and all(r[-1] in ".?" for r in made["reasons"])
    return made


def test_models_that_fit(models, tmp_path):
    made = inspect(tmp_path, models / "clone_a", models / "clone_b", "--base", models / "base")
    assert made["verdict"] == "COMPATIBLE" and made["base"] == str(models / "base")
    assert {k: v for k, v in made["models"][0].items() if k != "tokenizer_signature"} == {
        "path": str(models / "clone_a"), "model_type": "roberta", "hidden_size": 48, "num_hidden_layers": 2,
        "vocab_size": 42, "architectures": ["RobertaModel"], "num_labels": 2, "has_head": True,
        "recorded_base": None, "source_base": str(models / "base"), "shared_tensors": 39, "skipped_tensors": 0}
    pair, = made["pairs"]
    assert set(pair) == {"a", "b", "cosine", "sign_agreement", "norm_a", "norm_b", "shared_params"}
    assert 0.3 < pair["cosine"] < 1 and 0.5 < pair["sign_agreement"] < 1 and pair["shared_params"] == 45600


def test_what_inspect_says_about_the_changes(models, tmp_path):
    base, a, b = (tensors(models / m) for m in ("base", "clone_a", "clone_b"))
    x, y = (torch.cat([(m[n] - base[n]).flatten().double() for n in sorted(base)]) for m in (a, b))
    args = (models / "clone_a", models / "clone_b", "--base", models / "base")
    pair, = inspect(tmp_path, *args)["pairs"]
    assert (pair["norm_a"], pair["norm_b"]) == pytest.approx((x.norm().item(), y.norm().item()))
    assert pair["cosine"] == pytest.approx((x @ y / x.norm() / y.norm()).item())
    assert pair["sign_agreement"] == pytest.approx((((x * y) > 0).sum() / ((x * y) != 0).sum()).item())
    assert f"{x.norm():.2f}" != f"{y.norm():.2f}"
    text = run("inspect", *args)
    assert re.search(rf"Change A +Change B(.|\n)* {x.norm():.2f} +{y.norm():.2f} ", text)


def test_models_that_merge_refuses_are_incompatible(models, tmp_path):
    """They were called RISKY, although `mergese merge` does not accept them."""
    from transformers import RobertaConfig, RobertaModel
    flat, base, two = tmp_path / "flat", models / "base", (models / "clone_a", models / "clone_b")
    RobertaModel(RobertaConfig.from_pretrained(base, num_hidden_layers=1)).save_pretrained(flat)
    for args in ((models / "clone_a", flat, "--base", base), (*two, "--base", flat),
                 (*two, "--base", base, "--source-base", "-", "--source-base", flat),
                 (*two, "--base", flat, "--source-base", base, "--source-base", base), (models / "clone_a", flat)):
        made = inspect(tmp_path, *args)
        assert made["verdict"] == "INCOMPATIBLE" and made["pairs"] == []
        assert "number of layers" in made["reasons"][0] and str(flat) in made["reasons"][0]
        if "--base" in args:
            assert made["reasons"][0] in error("merge", *args, "-o", tmp_path / "out")


def test_an_incomplete_base_is_incompatible(models, tmp_path):
    """`mergese merge` refuses it, so it must not be called COMPATIBLE."""
    base = tmp_path / "base"
    shutil.copytree(models / "base", base)
    weights = {n: t for n, t in load_file(base / "model.safetensors").items() if n != "encoder.layer.1.output.dense.bias"}
    save_file(weights, base / "model.safetensors", metadata={"format": "pt"})
    args = (models / "clone_a", models / "clone_b", "--base", base)
    made = inspect(tmp_path, *args)
    assert made["verdict"] == "INCOMPATIBLE" and "encoder.layer.1.output.dense.bias" in made["reasons"][0]
    assert "is incomplete" in error("merge", *args, "-o", tmp_path / "out")


def test_broken_weights_in_the_base_are_incompatible(models, tmp_path):
    bad = rewrite(models / "base", tmp_path / "bad", lambda name, t: (name, t * float("nan")))
    made = inspect(tmp_path, models / "clone_a", models / "clone_b", "--base", bad)
    assert made["verdict"] == "INCOMPATIBLE" and f"in {bad}," in made["reasons"][0]


def test_broken_weights_that_nothing_reads_do_no_harm(models, tmp_path):
    """RoBERTa's classifier does not use the pooler, so neither does a merge of such models."""
    odd = tmp_path / "odd"
    shutil.copytree(models / "vuln_hf", odd)
    save_file({**load_file(odd / "model.safetensors"), "roberta.pooler.dense.weight": torch.full((48, 48), float("nan"))},
              odd / "model.safetensors", metadata={"format": "pt"})
    args = (odd, models / "vuln_hf_b", "--base", models / "base")
    assert inspect(tmp_path, *args)["verdict"] == "COMPATIBLE"
    run("merge", *args, "-o", tmp_path / "out")


def test_a_model_with_broken_weights_is_incompatible(models, tmp_path):
    """It was called COMPATIBLE, with a cosine of 1, and the report was not valid JSON (NaN)."""
    bad = rewrite(models / "clone_a", tmp_path / "bad", lambda name, t: (name, t * float("nan")))
    made = inspect(tmp_path, models / "clone_b", bad, "--base", models / "base")
    assert made["verdict"] == "INCOMPATIBLE" and made["pairs"] == []
    assert "not numbers" in made["reasons"][0] and str(bad) in made["reasons"][0]


@pytest.mark.parametrize("part", ["classifier.out_proj.weight", "encoder.layer.1.output.dense.weight"])
@pytest.mark.parametrize("base", [True, False], ids=["with base", "without base"])
def test_broken_weights_are_found_wherever_they_are(models, tmp_path, part, base):
    """Without --base only the shapes were looked at, and never the classifier."""
    bad = rewrite(models / "vuln_hf", tmp_path / "bad", lambda name, t: (name, t * float("nan") if name.endswith(part) else t))
    options = ("--base", models / "base") if base else ()
    made = inspect(tmp_path, models / "vuln_hf_b", bad, *options)
    assert made["verdict"] == "INCOMPATIBLE" and made["pairs"] == []
    assert "not numbers" in made["reasons"][0] and str(bad) in made["reasons"][0]


@pytest.fixture
def make(models, tmp_path):
    """Copies a tiny model and changes it: without its tokenizer or classifier, with another base on record, with
    names for its classes, or with other tensors."""
    def make(source, name, tokenizer=True, classifier=True, base=None, classes=None, change=None):
        left = ([] if tokenizer else ["tokenizer*", "special*"]) + ([] if classifier else ["classifier_head*"])
        folder = shutil.copytree(models / source, tmp_path / name, ignore=shutil.ignore_patterns(*left))
        if base:
            edit_json(folder / "best_metrics.json", model_name=base)
        if classes:
            edit_json(folder / "config.json", id2label=dict(enumerate(classes)),
                      label2id={c: i for i, c in enumerate(classes)})
        if change:
            weights = change(load_file(folder / "model.safetensors"))
            save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})
        return folder
    return make


def other_words(folder):
    text = (folder / "tokenizer.json").read_text()
    (folder / "tokenizer.json").write_text(text.replace('"eval"', '"evaluate"'))
    return folder


def two_more_words(folder):
    """As `resize_token_embeddings` leaves a model."""
    name, size = "embeddings.word_embeddings.weight", json.loads((folder / "config.json").read_text())["vocab_size"]
    weights = load_file(folder / "model.safetensors")
    save_file({**weights, name: torch.cat([weights[name], weights[name][:2]])}, folder / "model.safetensors",
              metadata={"format": "pt"})
    edit_json(folder / "config.json", vocab_size=size + 2)
    return folder


def ten_kinds_of_pieces(folder):
    name, weights = "embeddings.token_type_embeddings.weight", load_file(folder / "model.safetensors")
    save_file({**weights, name: weights[name].repeat(10, 1)}, folder / "model.safetensors", metadata={"format": "pt"})
    edit_json(folder / "config.json", type_vocab_size=10)
    return folder


def frozen(models, make):
    """A model of which only the classifier was trained."""
    base = load_file(models / "base" / "model.safetensors")
    return make("vuln_hf_b", "frozen", change=lambda own: {
        **own, **{f"roberta.{n}": t for n, t in base.items() if not n.startswith("pooler.")}})


def merged_from(base, folder):
    """As if it had come out of a merge. The report in there has no paths, only the names of the folders."""
    edit_json(folder / "merge_report.json", method="ties", base=base, recorded_base=base)
    return folder


def none_can_be_used(change):
    """Two fine-tuned models from a script that built its own kind of classifier, and their base."""
    return lambda m, make: (make("vuln_hf", "a", change=change), make("vuln_hf_b", "b", change=change), m / "base")


# (what is special, two models and their base, words of each thing to know)
SPECIAL = [
    ("nothing", lambda m, make: (m / "clone_a", m / "clone_b", m / "base"), []),
    ("other classes", lambda m, make: (m / "vuln_hf", m / "commit_hf", m / "base"),
     ["has 2 classes and", "to test it, borrow the classifier"]),
    ("other kinds of classifiers", lambda m, make: (m / "clone_a", m / "vuln_hf", m / "base"),
     ["in a separate file"]),
    ("a base with a classifier", lambda m, make: (m / "vuln_hf", m / "commit_hf", m / "vuln_hf_b"),
     ["The result keeps the classifier of its base (2 classes)."]),
    ("a base with a classifier that looks new", lambda m, make: (
        m / "vuln_hf", m / "commit_hf", make("vuln_hf_b", "new", change=bias_free)),
     ["The result has no classifier: to test it, borrow the classifier"]),
    ("one is only an encoder", lambda m, make: (make("clone_a", "a", classifier=False), m / "clone_b", m / "base"),
     ["has no trained classifier"]),
    ("all are only encoders", lambda m, make: (
        make("clone_a", "a", classifier=False), make("clone_b", "b", classifier=False), m / "base"), []),
    ("the classifiers have a name of their own", none_can_be_used(lambda own: renamed(own, "clf")),
     ["but called `clf.*`, which MergeSE can use if you rename it", "The result has no classifier, so it cannot be scored by itself."]),
    ("the classifiers are a linear layer", none_can_be_used(
        lambda own: {**part(own, "roberta."), **layer("classifier", 2, 48)}),
     ["it has one linear layer of 2 x 48", "The result has no classifier, so it cannot be scored by itself."]),
    ("the classifiers read pairs side by side", none_can_be_used(
        lambda own: {**own, "classifier.dense.weight": torch.randn(48, 96)}),
     ["as if it read two pieces of code side by side", "The result has no classifier, so it cannot be scored by itself."]),
    ("one is the base", lambda m, make: (m / "clone_a", m / "base", m / "base"),
     ["is identical to its base, so it can only weaken what the other models learned.", "has no trained classifier"]),
    ("only the classifier was trained", lambda m, make: (m / "vuln_hf", frozen(m, make), m / "base"),
     ["The encoder of", "so it can only weaken what the other models learned. Its classifier is merged."]),
    ("only a classifier was trained, and it cannot be merged", lambda m, make: (
        m / "commit_hf", frozen(m, make), m / "base"),
     ["is identical to its base, so it can only weaken what the other models learned.", "The classifiers cannot be merged"]),
    ("a copy", lambda m, make: (m / "clone_a", make("clone_a", "a"), m / "base"), ["are copies of the same model"]),
    ("listed twice", lambda m, make: (m / "clone_a", m / "clone_a", m / "base"), ["is listed twice"]),
    ("no tokenizer and no origin", lambda m, make: (make("clone_a", "a", tokenizer=False), m / "clone_b", m / "base"),
     ["has no tokenizer, so it is not certain that it reads code like the base", "was fine-tuned from that base"]),
    ("no tokenizer, but made from the base", lambda m, make: (
        make("clone_a", "a", tokenizer=False, base="somebody/base"), m / "clone_b", m / "base"), []),
    ("another tokenizer", lambda m, make: (other_words(make("clone_a", "a")), m / "clone_b", m / "base"),
     ["not the same tokenizer as the base"]),
    ("a base without a tokenizer", lambda m, make: (
        m / "clone_a", m / "clone_b", make("base", "silent", tokenizer=False)),
     ["The merged model gets the one that all fine-tuned models have"]),
    ("one comes from another base", lambda m, make: (
        make("clone_a", "a", base="somebody/other"), m / "clone_b", m / "base"),
     ["Another base than the one used here is on record",
      "If somebody/other is a pre-trained model, merge with `--source-base somebody/other --source-base -`, so that"]),
    ("each comes from another base", lambda m, make: (
        make("clone_a", "a", base="somebody/other"), make("clone_b", "b", base="somebody/third"), m / "base"),
     ["If somebody/other and somebody/third are pre-trained models, merge with",
      "--source-base somebody/other --source-base somebody/third"]),
    ("one is a merge that started from another base", lambda m, make: (
        merged_from("other", make("clone_a", "a")), m / "clone_b", m / "base"),
     ["If other is a pre-trained model, merge with `--source-base <folder of other> --source-base -`"]),
    ("all come from one other base", lambda m, make: (
        make("clone_a", "a", base="./other"), make("clone_b", "b", base="somebody/other"), m / "base"),
     ["Going by their files, all models were fine-tuned from somebody/other.", "use somebody/other as --base"]),
    ("all are merges that started from one other folder", lambda m, make: (
        merged_from("other", make("clone_a", "a")), merged_from("other", make("clone_b", "b")), m / "base"),
     ["Going by their files, all models were fine-tuned from other.", "use <folder of other> as --base"]),
    ("a tensor is missing", lambda m, make: (make("clone_a", "a", change=lambda own: {
        n: t for n, t in own.items() if n != "encoder.layer.0.output.dense.bias"}), m / "clone_b", m / "base"),
     ["lacks 1 of the encoder's tensors (encoder.layer.0.output.dense.bias). What is missing counts as not changed"]),
    ("more words than the base", lambda m, make: (two_more_words(make("clone_a", "a")), m / "clone_b", m / "base"),
     ["does not take part in the merge of embeddings.word_embeddings.weight (its shape is [44, 48], the base has "
      "[42, 48])."]),
    # UniXcoder next to CodeBERT. The reason of the first tensor stood behind the names of all.
    ("more words and more kinds of pieces", lambda m, make: (
        two_more_words(ten_kinds_of_pieces(make("clone_a", "a"))), m / "clone_b", m / "base"),
     ["of embeddings.token_type_embeddings.weight (its shape is [10, 48], the base has [1, 48]), "
      "embeddings.word_embeddings.weight (its shape is [44, 48], the base has [42, 48])."]),
    ("classes in another order", lambda m, make: (
        make("clone_a", "a", classes=["no", "yes"]), make("clone_b", "b", classes=["yes", "no"]), m / "base"),
     ["do not agree on what their classes mean"]),
]


@pytest.mark.parametrize("build, words", [case[1:] for case in SPECIAL], ids=[case[0] for case in SPECIAL])
def test_inspect_says_what_merge_will_say(models, tmp_path, make, build, words):
    """`inspect` called models RISKY that `merge` took without a warning, and the other way round."""
    a, b, base = build(models, make)
    seen = inspect(tmp_path, a, b, "--base", base)
    warnings = report(tmp_path, "merge", a, b, "--base", base, "-o", tmp_path / "merged")["warnings"]
    assert seen["verdict"] == ("RISKY" if words else "COMPATIBLE")
    assert warnings == (seen["reasons"] if words else [])
    assert all(word in " ".join(warnings) for word in words), warnings
    assert all(any(word in w for word in words) for w in warnings), warnings
    assert seen["warnings"] == []


def test_a_fine_tuned_model_as_the_base_is_noticed(models, tmp_path, make, hub_base):
    """All three come from one model, so nothing seemed wrong. But then the merge also adds the way back from what the base
    had learned. It is an easy slip: a detector as --base."""
    a, b = make("clone_a", "a", base=hub_base), make("clone_b", "b", base=hub_base)
    more = lambda own: {n: t * 1.01 if t.is_floating_point() else t for n, t in own.items()}       # noqa: E731
    for tuned in (make("clone_b", "c", base=hub_base, change=more), merged_from(hub_base, make("base", "d", change=more)),
                  make("vuln_hf", "e", base=hub_base, change=lambda own: renamed(own, "clf"))):
        reasons = risks(tmp_path, a, b, "--base", tuned)
        assert f"all models were fine-tuned from {hub_base}. If {tuned} is not that model, use {hub_base} as --base." in reasons
        assert reasons in run("merge", a, b, "--base", tuned, "-o", tmp_path / "merged")
    # A copy of the base without a classifier, as `mergese export` makes one, says where it comes from, too.
    copy = make("base", "copy", base=hub_base)
    assert inspect(tmp_path, a, b, "--base", copy)["verdict"] == "COMPATIBLE"


def test_what_is_no_risk_is_not_claimed_to_be_there(models, tmp_path, make):
    """Verdicts said that all models have the same classifier and tokenizer, whatever they had."""
    bare = [make(name, name, classifier=False, tokenizer=False, base="somebody/base")
            for name in ("clone_a", "clone_b")]
    for base in ((), ("--base", models / "base")):
        made = inspect(tmp_path, *bare, *base)
        assert made["verdict"] == "COMPATIBLE"
        assert "None of them has a trained classifier" in " ".join(made["reasons"])
        assert "going by the model that they were fine-tuned from" in " ".join(made["reasons"])
    # Nobody knows its tokenizer, but it reads code like itself.
    alone = make("clone_a", "alone", tokenizer=False)
    assert inspect(tmp_path, alone, alone)["reasons"] == [f"{alone} is listed twice. Did you mean to use another one?"]


def test_the_tokenizer_of_a_model_without_one_is_that_of_its_base(models, tmp_path, make, hub_base):
    a = make("clone_a", "a", tokenizer=False, base=hub_base)
    # It comes from a model with another name, but with the same tokenizer.
    reasons = risks(tmp_path, a, models / "clone_b", "--base", models / "base")
    assert "reads code" not in reasons and f"{a} from {hub_base}" in reasons
    # A base that comes from that model, too, but has learned other words.
    for name, own in (("b", None), ("c", hub_base)):
        reasons = risks(tmp_path, a, models / "clone_b", "--base", other_words(make("base", name, base=own)))
        assert f"{a}, {models / 'clone_b'}: not the same tokenizer as the base" in reasons


def test_a_base_without_a_tokenizer_gets_that_of_its_own_base(models, tmp_path, make, hub_base):
    """None of the folders has tokenizer files: `model.save_pretrained()` alone writes none."""
    a, b, base = (make(name, name, tokenizer=False, base=hub_base) for name in ("clone_a", "clone_b", "base"))
    said = f"so the one of {hub_base} is used, the model it was made from."
    assert any(said in reason for reason in inspect(tmp_path, a, b, "--base", base)["reasons"])
    made = report(tmp_path, "merge", a, b, "--base", base, "-o", tmp_path / "merged")
    assert any(w.startswith(str(base)) and said in w for w in made["warnings"])
    for name in "tokenizer.json", "tokenizer_config.json":
        assert (tmp_path / "merged" / name).read_bytes() == (models / "base" / name).read_bytes()
    # The models are compared with it, too.
    odd = other_words(make("clone_a", "odd"))
    assert f"{odd}: not the same tokenizer as the base" in risks(tmp_path, odd, b, "--base", base)


def test_what_no_model_has_cannot_be_merged(models, tmp_path, make):
    """Three files that were all cut off in the same way, for example by the script that saved them."""
    gone = "encoder.layer.0.output.dense.bias"
    a, b, base = (make(name, name, change=lambda own: {n: t for n, t in own.items() if n != gone})
                  for name in ("clone_a", "clone_b", "base"))
    said = error("merge", a, b, "--base", base, "-o", tmp_path / "merged")
    assert gone in said and str(base) in said
    # The way for people who merge with their own code.
    with pytest.raises(mergese.UserError, match="would be incomplete") as e:
        mergese.save_merged_checkpoint(str(base), load_file(a / "model.safetensors"), str(tmp_path / "merged"))
    assert gone in e.value.message and str(base) in e.value.message


def test_local_folders_are_compared_without_the_hub(models, tmp_path, make, monkeypatch):
    """The tokenizer of a recorded base was looked up there. On a network that does not answer, that took minutes for
    each model."""
    import huggingface_hub
    asked = []

    def snapshot_download(ref, local_files_only=False, **options):
        asked.append((ref, local_files_only))
        raise huggingface_hub.errors.LocalEntryNotFoundError("It was never downloaded.")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    a, b = (make(f"clone_{name}", name, tokenizer=False, base="some-lab/some-base") for name in "ab")
    pair = a, b, "--base", models / "base"
    assert f"{a} has no tokenizer, so it is not certain that it reads code like the base" in risks(tmp_path, *pair)
    run("merge", *pair, "-o", tmp_path / "merged")
    assert set(asked) == {("some-lab/some-base", True)}


def test_a_merge_of_encoders_on_request_says_nothing_about_classifiers(models, tmp_path, make):
    same = frozen(models, make)
    for other, warnings in ((models / "commit_hf", []), (same, [
            f"{same} is identical to its base, so it can only weaken what the other models learned."])):
        made = report(tmp_path, "merge", models / "vuln_hf", other, "--base", models / "base", "--encoder-only",
                      "-o", tmp_path / "merged")
        assert made["warnings"] == warnings


def risks(folder, *args):
    made = inspect(folder, *args)
    assert made["verdict"] == "RISKY"
    return " ".join(made["reasons"])


def test_reasons_for_a_risk(models, tmp_path):
    base = ("--base", models / "base")
    assert "2 classes" in risks(tmp_path, models / "vuln_hf", models / "commit_hf", *base)
    assert "no trained classifier" in risks(tmp_path, models / "vuln_hf", models / "base")
    assert "identical to its base" in risks(tmp_path, models / "clone_a", models / "base", *base)
    shutil.copytree(models / "clone_a", tmp_path / "copy")
    for options in ((), base):
        assert "copies of the same model" in risks(tmp_path, models / "clone_a", tmp_path / "copy", *options)
    shutil.copytree(models / "base", tmp_path / "silent", ignore=shutil.ignore_patterns("tokenizer*", "special*"))
    assert "has no tokenizer" in risks(tmp_path, models / "clone_a", models / "clone_b", "--base", tmp_path / "silent")

    a = tmp_path / "a"
    shutil.copytree(models / "clone_a", a)
    edit_json(a / "best_metrics.json", model_name="somebody/other-base")
    assert "--source-base somebody/other-base --source-base -" in risks(tmp_path, a, models / "clone_b",
                                                                        *base)
    text = (a / "tokenizer.json").read_text()
    (a / "tokenizer.json").write_text(text.replace('"eval"', '"evaluate"'))
    assert "same tokenizer" in risks(tmp_path, a, models / "clone_b")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (a / name).unlink()
    assert "has no tokenizer" in risks(tmp_path, a, models / "clone_b")


def test_each_model_is_compared_with_its_own_base(models, tmp_path, make):
    """The difference between two bases counted as something that a model had learned. So the changes of GraphCodeBERT
    models looked 14 times as large as those of CodeBERT models."""
    base = ("--base", models / "base")
    moved = lambda weights: {name: t + 1 if t.is_floating_point() else t for name, t in weights.items()}    # noqa: E731
    other = make("base", "other", change=moved)
    a, b = models / "clone_a", make("clone_b", "b", change=moved, base=str(other))
    usual, = inspect(tmp_path, a, models / "clone_b", *base)["pairs"]

    wrong = inspect(tmp_path, a, b, *base)
    assert wrong["pairs"][0]["norm_b"] > 10 * usual["norm_b"] and wrong["verdict"] == "RISKY"
    assert f"--source-base - --source-base {other}" in wrong["reasons"][0]

    options = (*base, "--source-base", "-", "--source-base", other)
    made = inspect(tmp_path, a, b, *options)
    pair, = made["pairs"]
    assert {**pair, "b": usual["b"]} == {k: pytest.approx(v, rel=1e-4) if isinstance(v, float) else v for k, v in usual.items()}
    assert [m["source_base"] for m in made["models"]] == [str(models / "base"), str(other)]
    assert made["verdict"] == "COMPATIBLE" and "compared with its own base" in " ".join(made["reasons"])
    assert "compared to its own base" in run("inspect", a, b, *options)
    assert report(tmp_path, "merge", a, b, *options, "-o", tmp_path / "merged")["warnings"] == []


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    """Puts a copy of a model into the download cache, under a name on the Hub."""
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub"))

    def download(model, name):
        place = tmp_path / "hub" / f"models--{name.replace('/', '--')}"
        (place / "refs").mkdir(parents=True)
        (place / "refs" / "main").write_text("a" * 40)
        return shutil.copytree(model, place / "snapshots" / ("a" * 40))
    return download


def both(folder, *args) -> list:
    """The warnings of a merge, which are the reasons of `inspect`, too."""
    warnings = report(folder, "merge", *args, "-o", folder / "merged")["warnings"]
    seen = inspect(folder, *args)
    assert (seen["verdict"], seen["reasons"]) == ("RISKY", warnings) if warnings else seen["verdict"] == "COMPATIBLE"
    return warnings


def test_a_recorded_base_is_only_advised_if_it_can_be_a_pretrained_model(models, tmp_path, make, downloads):
    """A detector that was trained further names the first one. MergeSE advised to use that as its base, and so to take out
    what it had learned: the F1 of a real model fell from 0.90 to 0.00."""
    args = (make("vuln_hf", "a", base="lab/detector"), models / "vuln_hf_b", "--base", models / "base")
    advice = "The difference between the bases then gets merged, too. {} with `--source-base {} --source-base -`, so that only"
    warning, = both(tmp_path, *args)
    assert f"{tmp_path / 'a'} from lab/detector" in warning
    assert advice.format("If lab/detector is a pre-trained model, merge", "lab/detector") in warning

    # Nobody has to guess about models that are here. The files of this one do not say where it comes from. What else is odd
    # about it does not matter here.
    detector = downloads(make("vuln_hf_b", "b", change=lambda own: {**own, **layer("unknown", 3, 5)}), "lab/detector")
    assert both(tmp_path, *args) == []
    # It comes from the base, under another name. Then all is well.
    edit_json(detector / "best_metrics.json", model_name="somebody/base")
    assert both(tmp_path, *args) == []
    edit_json(detector / "best_metrics.json", model_name="somebody/other")
    warning, = both(tmp_path, *args)
    assert f"{tmp_path / 'a'} from somebody/other" in warning and "lab/detector" not in warning
    assert advice.format("If somebody/other is a pre-trained model, merge", "somebody/other") in warning
    other = downloads(models / "base", "somebody/other") / "model.safetensors"
    warning, = both(tmp_path, *args)
    assert advice.format("Merge", "somebody/other") in warning
    # With a part that MergeSE does not know, nobody can tell whether it is one.
    save_file({**load_file(other), **layer("projection", 48, 48)}, other, metadata={"format": "pt"})
    warning, = both(tmp_path, *args)
    assert advice.format("If somebody/other is a pre-trained model, merge", "somebody/other") in warning
    # Two that name each other, and one that names a folder on another computer.
    edit_json(detector / "best_metrics.json", model_name="lab/older")
    edit_json(downloads(detector, "lab/older") / "best_metrics.json", model_name="lab/detector")
    assert both(tmp_path, *args) == []
    edit_json(detector / "best_metrics.json", model_name="/home/somebody/pretrained")
    assert both(tmp_path, *args) == []


@pytest.mark.parametrize("place", [0, 1, 2])
def test_the_advised_options_fit_if_a_model_has_the_weight_0(models, tmp_path, make, place):
    """There was none for the model that is left out, so `merge` refused what it had advised itself."""
    trio, weights = [make("vuln_hf", "a", base=str(make("base", "other"))), models / "vuln_hf_b"], [1, 1]
    typed = ["-", str(make("base", "third"))]
    for row, one in ((trio, models / "commit_hf"), (weights, 0), (typed, str(models / "base"))):
        row.insert(place, one)
    args = ("merge", *trio, "--base", models / "base", "--weights", ",".join(map(str, weights)), "-o", tmp_path / "merged")
    advised = [str(tmp_path / "other") if own == "-" and model == tmp_path / "a" else own for own, model in zip(typed, trio)]
    for given in ((), typed):
        warning, = report(tmp_path, *args, *(word for own in given for word in ("--source-base", own)))["warnings"]
        options = re.search("merge with `(.+)`, so", warning)[1].split()
        assert options[::2] == ["--source-base"] * 3 and report(tmp_path, *args, *options)["warnings"] == []
    assert options[1::2] == advised


def leads_nowhere(file):
    file.unlink()
    file.symlink_to("nowhere")


def is_a_folder(file):
    file.unlink()
    file.mkdir()


def is_closed(file):
    if os.geteuid() == 0:
        pytest.skip("nothing is closed to root")
    file.chmod(0)


def makes_no_sense(file):
    edit_json(file, architectures=3)


@pytest.mark.parametrize("name, damage", [
    ("model.safetensors", leads_nowhere), ("model.safetensors", is_a_folder), ("model.safetensors", is_closed),
    ("config.json", is_closed), ("config.json", makes_no_sense)])
def test_a_model_that_nobody_asked_for_stops_nothing(models, tmp_path, make, downloads, name, damage):
    """`merge` and `inspect` look into the model that a detector names as its origin. They ended with an error if a file
    of it could not be read, as in a download cache that was copied without its links or that several people use."""
    damage(downloads(models / "vuln_hf_b", "lab/detector") / name)
    warning, = both(tmp_path, make("vuln_hf", "a", base="lab/detector"), models / "vuln_hf_b", "--base", models / "base")
    assert "If lab/detector is a pre-trained model, merge" in warning


@pytest.mark.parametrize("name", ["tokenizer.json", "tokenizer_config.json"])
def test_the_tokenizer_of_a_base_that_nobody_asked_for_stops_nothing(models, tmp_path, make, downloads, name):
    a = make("clone_a", "a", tokenizer=False, base="lab/other")
    is_closed(downloads(models / "base", "lab/other") / name)
    warnings = both(tmp_path, a, models / "clone_b", "--base", models / "base")
    assert any(f"{a} has no tokenizer, so it is not certain that it reads code like the base" in w for w in warnings)
    # Here it is needed, so there is a reason to say what is wrong with it.
    message = error("evaluate", a, "--test-file", models / "pairs.csv")
    assert "that of lab/other, the model it was made from, cannot be read either (Permission denied: " in message
    assert f"/{name})." in message and "Copy the tokenizer files" not in message


def test_models_that_come_from_one_base_in_several_steps(models, tmp_path, make, downloads):
    a, b = make("vuln_hf", "a", base="lab/detector"), make("vuln_hf_b", "b", base="somebody/base")
    assert "lab/detector" in risks(tmp_path, a, b)
    made = inspect(tmp_path, a, make("vuln_hf_b", "c", base="lab/detector"), "--base", make("base", "detector"))
    assert made["reasons"][-1] == "All were fine-tuned from lab/detector."
    downloads(make("vuln_hf_b", "d", base="somebody/base"), "lab/detector")
    for base in ((), ("--base", models / "base")):
        made = inspect(tmp_path, a, b, *base)
        assert made["verdict"] == "COMPATIBLE" and "fine-tuned from lab/detector" not in " ".join(made["reasons"])


@pytest.mark.parametrize("build", [
    lambda make: make("vuln_hf_b", "pretrained", change=bias_free),
    lambda make: make("base", "pretrained", change=lambda own: {**own, **layer("projection", 48, 48)})],
    ids=["a new classifier", "a part that MergeSE does not know"])
def test_a_merge_names_a_base_that_may_be_a_pretrained_model(models, tmp_path, make, build):
    """MergeSE cannot tell, and wrote down nothing. Merged again, onto another base, the result was called COMPATIBLE."""
    made = report(tmp_path, "merge", models / "clone_a", models / "clone_b", "--base", build(make), "-o", tmp_path / "first")
    assert made["recorded_base"] == str(tmp_path / "pretrained")
    found = both(tmp_path, tmp_path / "first", models / "clone_b", "--base", models / "base")
    assert any(f"{tmp_path / 'first'} from pretrained. " in w and
               "If pretrained is a pre-trained model, merge with `--source-base <folder of pretrained> --source-base -`" in w
               for w in found), found


@pytest.mark.parametrize("origin", ["somebody/pretrained", None])
def test_a_layer_swap_never_names_the_model_that_it_starts_from(models, tmp_path, make, origin):
    """That one is fine-tuned, also if its classifier looks new, as after a training with LoRA."""
    detector = make("vuln_hf_b", "detector", change=bias_free, base=origin)
    made = report(tmp_path, "merge", models / "vuln_hf", models / "vuln_hf_b", "--base", detector, "--method", "architecture",
                  "--eval-data", models / "single.csv", "-o", tmp_path / "merged")
    assert made["recorded_base"] == origin


# (what is given as --source-base, how one can tell that it had learned something)
OWN_BASES = [
    ("a detector", lambda make: make("vuln_hf_b", "x"), "has a classifier"),
    ("a detector with a separate classifier", lambda make: make("clone_b", "x"), "has a classifier"),
    ("a detector whose classifier MergeSE cannot use", lambda make: make(
        "vuln_hf_b", "x", change=lambda own: renamed(own, "clf")), "has a classifier"),
    ("a merged encoder", lambda make: merged_from("base", make("clone_b", "x", classifier=False)), "came out of a merge"),
    ("a pre-trained model", lambda make: make("base", "x"), ""),
    ("a pre-trained model that was saved with a new classifier", lambda make: make("vuln_hf_b", "x", change=bias_free), ""),
    ("a pre-trained model with a part that MergeSE does not know", lambda make: make(
        "base", "x", change=lambda own: {**own, **layer("projection", 16, 48)}), ""),
]


@pytest.mark.parametrize("build, sign", [case[1:] for case in OWN_BASES], ids=[case[0] for case in OWN_BASES])
def test_a_fine_tuned_model_as_a_source_base_is_noticed(models, tmp_path, make, build, sign):
    """MergeSE had opened it and knew its classifier, but called the merge COMPATIBLE."""
    more = lambda own: {n: t * 1.01 if t.is_floating_point() else t for n, t in own.items()}       # noqa: E731
    a, b = make("vuln_hf", "a", change=more), make("vuln_hf_b", "b", change=more)
    x, base = build(make), models / "base"
    text = (f"{x}, the --source-base of {{}}, {sign}, so it is a fine-tuned model itself. What it had learned is left out of the "
            f"merge. If it was made from {base}, give - in its place. Otherwise, give the pre-trained model that it was made from.")
    assert both(tmp_path, a, b, "--base", base, "--source-base", x, "--source-base", "-") == [text.format(a)] * bool(sign)
    found = both(tmp_path, a, b, "--base", base, "--source-base", x, "--source-base", x)
    assert found == [text.format(f"{a} and {b}")] if sign else all("fine-tuned model itself" not in w for w in found)
    # The merge starts from it, so what it had learned stays.
    assert not any("fine-tuned model itself" in w for w in both(tmp_path, a, b, "--base", x, "--source-base", "-", "--source-base", x))


@pytest.mark.parametrize("change, words", [
    (lambda own: {n: t * float("nan") if n == "embeddings.LayerNorm.bias" else t for n, t in own.items()}, "not numbers"),
    (lambda own: {n: t for n, t in own.items() if n != "embeddings.LayerNorm.bias"}, "is incomplete. It lacks embeddings.LayerNorm.bias."),
    (None, "identical to its own base"),
], ids=["broken", "incomplete", "the model itself"])
def test_bases_that_merge_refuses_are_incompatible(models, tmp_path, make, change, words):
    other = make("base", "other", change=change) if change else models / "clone_b"
    args = (models / "clone_a", models / "clone_b", "--base", models / "base", "--source-base", "-", "--source-base", other)
    made = inspect(tmp_path, *args)
    assert made["verdict"] == "INCOMPATIBLE" and made["pairs"] == []
    assert words in made["reasons"][0] and str(other) in made["reasons"][0]
    assert made["reasons"][0] in error("merge", *args, "-o", tmp_path / "out")


def test_wrong_use_of_bases_in_inspect(models):
    two = (models / "clone_a", models / "clone_b")
    message = error("inspect", *two, "--source-base", "-", "--source-base", models / "base")
    assert "--source-base" in message and "needs --base" in message
    message = error("inspect", *two, "--base", models / "base", "--source-base", models / "base")
    assert "There are 2 models, but --source-base was given for 1." in message
    assert "nowhere" in error("inspect", *two, "--base", models / "base", "--source-base", "-", "--source-base", "./nowhere")


def test_models_from_different_bases(models, tmp_path):
    for name, base in (("a", "microsoft/codebert-base"), ("b", "microsoft/graphcodebert-base")):
        shutil.copytree(models / "clone_a", tmp_path / name)
        edit_json(tmp_path / name / "best_metrics.json", model_name=base)
    text = risks(tmp_path, tmp_path / "a", tmp_path / "b")
    assert "different bases" in text and "--source-base" in text


@pytest.mark.parametrize("arrow", [True, False])
def test_a_crash_while_python_shuts_down(tmp_path, arrow):
    """The threads of Arrow, which reads the datasets of the Hub, crash Python on its way out if they still have work.
    A command that had refused a dataset ended with "Aborted (core dumped)" and code 134 then."""
    program = """
import os, sys, tempfile, types
if %r:
    sys.modules["pyarrow"] = types.ModuleType("pyarrow")
class Busy:
    def __del__(self, crash=os.abort):
        crash()
busy, folder = Busy(), tempfile.TemporaryDirectory(dir=sys.argv.pop())
import mergese
sys.argv[1:] = ["evaluate", "nowhere", "--test-file", "none.csv"]
print("the last words")
mergese.main()
""" % arrow
    done = subprocess.run([sys.executable, "-c", program, tmp_path], capture_output=True, text=True, cwd=Path(mergese.__file__).parent)
    assert "Error: " in done.stderr
    assert (done.returncode == 2) is arrow, "without Arrow, this test has to crash"
    assert not arrow or done.stdout == "the last words\n"
    assert not list(tmp_path.iterdir()), "a temporary folder was left behind"


@pytest.mark.parametrize("options, shown", [([], False), (["--verbose"], True)])
def test_libraries_are_quiet(options, shown):
    """With many answers, Hugging Face sends "Warning: ... Please set a HF_TOKEN". Nobody needs one for public models, and
    it looked like a warning of MergeSE's own."""
    program = (f"import mergese; mergese.cli({[*options, 'tasks']!r}, standalone_mode=False)\n"
               "from huggingface_hub.utils import logging\n"
               "logging.get_logger('huggingface_hub.somewhere').warning('Please set a HF_TOKEN')")
    env = {k: v for k, v in os.environ.items() if not k.endswith("_VERBOSITY")}
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, env=env, cwd=Path(mergese.__file__).parent)
    assert done.returncode == 0, done.stderr
    assert ("Please set a HF_TOKEN" in done.stderr) is shown
