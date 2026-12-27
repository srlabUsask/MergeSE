"""Exports: the file has to give the scores of the trained model, for any input."""
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import torch
import transformers
from safetensors.torch import load_file

import mergese
from test_engine_fixtures import assert_same, by_hand, edit_json, error, report, rewrite, run, tensors

ROWS = [("eval int float", "return eval for"), ("while if else", "print open"),
        ("map list " * 20, "eval " * 9)]

needs_onnx = pytest.mark.skipif(
    any(__import__("importlib").util.find_spec(m) is None for m in ("onnx", "onnxscript", "onnxruntime")),
    reason="onnx, onnxscript or onnxruntime is not installed")
needs_torchscript = pytest.mark.skipif(not hasattr(torch.jit, "trace"), reason="PyTorch 2.16 dropped "
                                                                               "TorchScript")
exports_gpt2 = pytest.mark.skipif([4, 54] <= [int(n) for n in transformers.__version__.split(".")[:2]] < [5, 0],
                                  reason="PyTorch cannot follow how these versions of transformers mask the padding")


def run_onnx(path, batch):
    import onnxruntime
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return torch.from_numpy(session.run(None, {n: t.numpy() for n, t in batch.items()})[0])


def run_torchscript(path, batch):
    with torch.no_grad():
        return torch.jit.load(str(path))(**batch)


FORMATS = [pytest.param("onnx", run_onnx, marks=needs_onnx),
           pytest.param("torchscript", run_torchscript, marks=needs_torchscript)]


@pytest.mark.parametrize("fmt, load", FORMATS)
def test_an_exported_file_does_not_say_who_made_it(models, tmp_path, fmt, load):
    """TorchScript files named the folders of the Python modules, and with them the user. People publish such files,
    also next to papers whose reviewers must not know the authors."""
    out = tmp_path / f"model.{fmt}"
    run("export", models / "clone_a", "--format", fmt, "-o", out)
    if zipfile.is_zipfile(out):
        with zipfile.ZipFile(out) as z:
            content = b"".join(z.read(name) for name in z.namelist())
    else:
        content = out.read_bytes()
    for place in (Path(torch.__file__).parents[1], Path(mergese.__file__).parent, tmp_path, models):
        assert str(place).encode() not in content, place


@pytest.mark.parametrize("method", ["ties", "architecture"])
def test_a_folder_does_not_say_who_made_it(models, tmp_path, monkeypatch, method):
    """The model card had short names in the place of paths, but the report next to it still named the user."""
    home, swap = tmp_path / "alice", method == "architecture"
    for name, source in (("clone_a", "clone_a"), ("clone_b", "clone_b"), ("other", "base"),
                         ("base", "clone_a" if swap else "base")):
        shutil.copytree(models / source, home / name)
    shutil.copyfile(models / "pairs.csv", home / "pairs.csv")
    edit_json(home / "clone_b" / "best_metrics.json", model_name="/home/carol/unixcoder")
    edit_json(home / "base" / "best_metrics.json", model_name="/home/carol/codebert")
    # transformers wrote this until version 4.26.
    edit_json(home / "base" / "tokenizer_config.json", name_or_path=f"{home}/base", tokenizer_file=None,
              special_tokens_map_file=f"{home}/.cache/huggingface/0123abc")

    def merge(place, out):
        more = ["--eval-data", f"{place}/pairs.csv", "--eval-limit", 9] if swap else \
            ["--source-base", f"{place}/other", "--source-base", "-"]
        full = report(tmp_path, "merge", f"{place}/clone_a", f"{place}/clone_b", "--base", f"{place}/base",
                      "--method", method, *more, "-o", out)
        in_folder = json.loads((out / "merge_report.json").read_text())
        assert {*in_folder} == {*full} and [m["model"] for m in full["models"]] == [f"{place}/clone_a", f"{place}/clone_b"]
        return in_folder

    made = merge(home, home / "merged")
    assert [m["model"] for m in made["models"]] == ["clone_a", "clone_b"]
    assert (made["base"], made["recorded_base"]) == ("base", "codebert" if swap else "base")
    run("export", home / "merged", "-o", home / "exported")
    for file in (*(home / "merged").iterdir(), *(home / "exported").iterdir()):
        content = file.read_bytes()
        assert not [name for name in (b"alice", b"carol") if name in content], file
    # Relative paths stay as they were typed, so that the command in the model card works again in the same place.
    monkeypatch.chdir(tmp_path)
    assert [m["model"] for m in merge("alice", home / "again")["models"]] == ["alice/clone_a", "alice/clone_b"]


@pytest.mark.parametrize("fmt, load", FORMATS)
@pytest.mark.parametrize("name", ["clone_a", "commit_hf"])
def test_an_exported_file_gives_the_trained_scores(models, tmp_path, name, fmt, load):
    """A classifier in its own file was ignored: the export had a random one, and nothing said so."""
    path = tmp_path / "model.bin"
    run("export", models / name, "--format", fmt, "-o", path)
    for rows in (ROWS[:1], ROWS[:2], ROWS, ROWS * 3):       # other batch sizes and lengths than were traced
        batch, wanted = by_hand(models / name, rows)
        assert torch.allclose(load(path, batch), wanted, atol=1e-5)


@pytest.mark.parametrize("fmt, load", FORMATS)
def test_the_report_of_an_exported_file(models, tmp_path, fmt, load):
    path = tmp_path / "out" / "model.bin"
    made = report(tmp_path, "export", models / "clone_a", "--format", fmt, "-o", path)
    assert made["output_kind"] == "logits" and made["includes_head"] is True
    assert made["can_evaluate"] is False, "`mergese evaluate` reads folders"
    assert made["check"]["compared_with_pytorch"] is True and made["check"]["max_difference"] < 1e-4
    # One file, and all of it: the newer ONNX exporter puts the weights into a second one.
    assert [p.name for p in path.parent.iterdir()] == ["model.bin"]
    assert made["files"] == [{"name": "model.bin", "size": path.stat().st_size,
                              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}]
    assert made["size"] == path.stat().st_size > 150_000


@pytest.mark.parametrize("fmt, load", FORMATS)
def test_an_encoder_is_exported_as_what_it_is(models, tmp_path, fmt, load):
    """Without a classifier there are no logits, and the export says so instead of adding random ones."""
    text = run("export", models / "base", "--format", fmt, "-o", tmp_path / "model.bin", "--json-out", tmp_path / "report.json")
    batch, _ = by_hand(models / "clone_a", ROWS)
    with torch.no_grad():
        wanted = transformers.AutoModel.from_pretrained(models / "base").eval()(**batch).last_hidden_state
    real = batch["attention_mask"].bool()
    assert torch.allclose(load(tmp_path / "model.bin", batch)[real], wanted[real], atol=1e-5)
    assert re.search("^Warning: .*no trained classifier", text, re.M)
    made = json.loads((tmp_path / "report.json").read_text())
    assert made["output_kind"] == "embeddings" and made["includes_head"] is False


def output_of(code):
    """What people get who copy this code and run it as it is, for a row that is longer than the tiny models can read."""
    found = {}
    exec(code.replace("return a;", "return a; " * 40), found)       # noqa: S102 - our own code
    return torch.as_tensor(found["output"])


LONG = [("int f(int a) { " + "return a; " * 40 + " }", "int g(int b) { return b; }")]


@pytest.mark.parametrize("where", ["alone", "new folder", "empty folder"])
@pytest.mark.parametrize("fmt, load", FORMATS)
@pytest.mark.parametrize("name", ["clone_a", "commit_hf", "base"])
def test_the_code_for_an_exported_file_works(models, tmp_path, monkeypatch, name, fmt, load, where):
    """It had "path/to/the/model" in it, because the tokenizer was not part of any export, and it read 512 tokens from
    every model."""
    file, out = {"onnx": "model.onnx", "torchscript": "model.pt"}[fmt], tmp_path / "out"
    monkeypatch.chdir(tmp_path)
    if where == "empty folder":
        out.mkdir()
    made = report(tmp_path, "export", models / name, "--format", fmt,
                  "-o", {"alone": f"out/{file}", "new folder": "out/", "empty folder": out}[where])
    told = made["how_to_load"]
    assert {f["name"] for f in made["files"]} == {p.name for p in out.iterdir()}
    if where == "alone":
        assert [p.name for p in out.iterdir()] == [file]
        assert told["text"].startswith(f"The tokenizer is not part of this file. The code takes it from {models / name}. To ")
    else:
        found = {p.name for p in out.iterdir()} - {"special_tokens_map.json"}       # only transformers 4 writes this one
        assert found == {file, "config.json", "tokenizer.json", "tokenizer_config.json", "README.md"}
        assert told["text"] == "" and told["code"] in (card := (out / "README.md").read_text())
        assert card.startswith(f"# {name}\n") and str(models) not in card
        assert not [f for f in out.iterdir() if str(models).encode() in f.read_bytes()]
        monkeypatch.chdir(out)
    output = output_of(told["code"])
    if name == "base":
        batch, _ = by_hand(models / "clone_a", LONG)
        wanted = transformers.AutoModel.from_pretrained(models / name).eval()(**batch).last_hidden_state
    else:
        _, wanted = by_hand(models / name, LONG)
    assert torch.allclose(output, wanted, atol=1e-5)


@pytest.mark.parametrize("fmt, load", FORMATS)
def test_a_file_from_a_model_with_a_tokenizer_of_its_own(models, tmp_path, monkeypatch, fmt, load, hub_base):
    """Nobody needs that of its base then. It may not know all words that the model has learned."""
    shutil.copytree(models / "clone_a", tmp_path / "a")
    edit_json(tmp_path / "a" / "best_metrics.json", model_name=hub_base)
    monkeypatch.chdir(tmp_path)
    told = report(tmp_path, "export", "a", "--format", fmt, "-o", "alone")["how_to_load"]
    assert "The code takes it from a. To " in told["text"]
    assert torch.allclose(output_of(told["code"]), by_hand(models / "clone_a", LONG)[1], atol=1e-5)


@pytest.mark.parametrize("fmt, load", FORMATS)
def test_a_file_from_a_model_without_a_tokenizer(models, tmp_path, monkeypatch, fmt, load, hub_base):
    """The page told people to take the tokenizer from the model's folder. From a folder without one, transformers 5 makes
    an empty tokenizer without a word, and every row of code then looked the same: the accuracy fell from .585 to .420."""
    shutil.copytree(models / "clone_a", tmp_path / "a")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (tmp_path / "a" / name).unlink()
    edit_json(tmp_path / "a" / "best_metrics.json", model_name=hub_base)
    _, wanted = by_hand(models / "clone_a", LONG)
    monkeypatch.chdir(tmp_path)
    told = report(tmp_path, "export", "a", "--format", fmt, "-o", "alone")["how_to_load"]
    assert f"takes it from {hub_base}, the model it was made from." in told["text"]
    assert f'AutoTokenizer.from_pretrained("{hub_base}")' in told["code"]
    assert torch.allclose(output_of(told["code"].replace(hub_base, str(models / "base"))), wanted, atol=1e-5)
    told = report(tmp_path, "export", "a", "--format", fmt, "-o", "together/")["how_to_load"]
    monkeypatch.chdir("together")
    assert torch.allclose(output_of(told["code"]), wanted, atol=1e-5)


@pytest.mark.parametrize("fmt, load", FORMATS)
def test_a_file_from_a_merged_model_says_how_it_was_made(models, tmp_path, fmt, load):
    run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", tmp_path / "merged")
    assert "The code to use it is in " in run("export", tmp_path / "merged", "--format", fmt, "-o", f"{tmp_path}/out/")
    assert (tmp_path / "out" / "merge_report.json").read_bytes() == (tmp_path / "merged" / "merge_report.json").read_bytes()
    assert "\nMade from base.\n\nThis is a merged model. merge_report.json says how it was made.\n" in (
        tmp_path / "out" / "README.md").read_text()


@pytest.mark.parametrize("fmt, load", FORMATS)
@pytest.mark.parametrize("name, folder", [("mine.bin", "mine"), ("clone_a.pt", "clone_a_export"), ("mine", "mine_export"),
                                          ("bert-1.5", "bert-1.5_export"), ("my model.PT", "my model")])
def test_the_folder_that_is_advised_can_be_used(models, tmp_path, monkeypatch, fmt, load, name, folder):
    """It was the file that had just been written, the folder of the model itself, or a part of a name with a dot."""
    monkeypatch.chdir(tmp_path)
    shutil.copytree(models / "clone_a", "clone_a")
    if fmt == "onnx":
        name = re.sub(r"(?i)\.pt$", ".onnx", name)
    said = " ".join(run("export", "clone_a", "--format", fmt, "-o", name).split())
    advice = said.partition("with the code to run them, give a folder: ")[2]
    assert shlex.split(advice)[:4] == ["--format", fmt, "--output", f"{folder}/"], said
    run("export", "clone_a", *shlex.split(advice)[:4])
    assert (tmp_path / folder / "README.md").is_file()


@pytest.mark.parametrize("name", ["clone_a", "commit_hf", "base"])
def test_a_hugging_face_export_is_complete(models, tmp_path, monkeypatch, name):
    out = tmp_path / "out"
    made = report(tmp_path, "export", models / name, "-o", out)
    assert made["can_evaluate"] is (name != "base")
    assert_same(tensors(out), tensors(models / name))
    assert (out / "classifier_head.safetensors").exists() == (name == "clone_a")
    assert not list(out.glob("*.bin"))
    assert made["check"] == {"compared_with_pytorch": True, "max_difference": 0.0}
    assert {f["name"] for f in made["files"]} == {p.name for p in out.iterdir()}
    # The code in the README has to work for whoever gets the folder.
    code = re.search(r"```python\n(.*?)\n```", (out / "README.md").read_text(), re.S).group(1)
    assert made["how_to_load"]["code"] == code
    assert ("AutoModelForSequenceClassification does not read" in made["how_to_load"]["text"]) == (name == "clone_a")
    monkeypatch.chdir(out)
    found = {}
    exec(code.replace("return a;", "return a; " * 40), found)       # noqa: S102 - our own model card
    if name != "base":
        assert torch.allclose(found["logits"], by_hand(models / name, LONG)[1], atol=1e-6)


@pytest.mark.parametrize("names, said", [
    (["safe", "vulnerable"], "one column per class\n"), (["1", "0"], "one column per class: 1, 0\n")])
def test_the_code_of_a_folder_says_in_which_order_the_classes_come(models, tmp_path, names, said):
    shutil.copytree(models / "vuln_hf", tmp_path / "model")
    edit_json(tmp_path / "model" / "config.json", id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)})
    run("export", tmp_path / "model", "-o", tmp_path / "out")
    assert said in (tmp_path / "out" / "README.md").read_text()


@pytest.mark.parametrize("name, fmt", [
    pytest.param("model.onnx", "onnx", marks=needs_onnx),
    *(pytest.param(name, "torchscript", marks=needs_torchscript) for name in ("model.pt", "model.pts", "MODEL.TS")),
    ("model", "huggingface"), ("codebert-v1.2", "huggingface")])
def test_the_ending_of_the_output_decides_the_format(models, tmp_path, name, fmt):
    """`export ./merged --output merged.onnx` made a folder with this name and said that all went well."""
    out = tmp_path / name
    made = report(tmp_path, "export", models / "clone_a", "-o", out)
    assert made["format"] == fmt and out.is_dir() == (fmt == "huggingface")
    assert re.search(rf"Format +{fmt}\b", run("export", models / "clone_a", "-o", tmp_path / f"again-{name}"))
    if fmt != "huggingface":
        batch, wanted = by_hand(models / "clone_a", ROWS)
        assert torch.allclose({"onnx": run_onnx, "torchscript": run_torchscript}[fmt](out, batch), wanted, atol=1e-5)


@pytest.mark.parametrize("fmt, name, meant", [
    ("huggingface", "model.onnx", "onnx"), ("huggingface", "model.pt", "torchscript"),
    ("onnx", "model.pt", "torchscript"), ("torchscript", "model.onnx", "onnx")])
def test_a_format_that_contradicts_the_name_is_refused(models, tmp_path, fmt, name, meant):
    message = error("export", models / "clone_a", "--format", fmt, "-o", tmp_path / name)
    assert f"--format {fmt}" in message and name in message and meant in message
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["out", pytest.param("model.onnx", marks=needs_onnx),
                                  pytest.param("model.pt", marks=needs_torchscript)])
def test_a_limit_for_the_size_of_files(models, tmp_path, name):
    """Shared computers often have one. PyTorch's writer for TorchScript files even aborted the whole program."""
    resource = pytest.importorskip("resource")

    def limited():
        resource.setrlimit(resource.RLIMIT_FSIZE, (100_000, 100_000))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    done = subprocess.run([sys.executable, mergese.__file__, "export", models / "clone_a", "-o", tmp_path / name],
                          capture_output=True, text=True, preexec_fn=limited)
    last = (done.stdout + done.stderr).splitlines()[-1]
    assert done.returncode == 2 and last.startswith("Error: ") and "`ulimit -f`" in last, done.stderr
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_an_exported_merge_keeps_its_model_card(models, tmp_path):
    run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", tmp_path / "merged")
    run("export", tmp_path / "merged", "-o", tmp_path / "out")
    assert_same(tensors(tmp_path / "out"), tensors(tmp_path / "merged"))
    for name in ("README.md", "merge_report.json"):
        assert (tmp_path / "out" / name).read_bytes() == (tmp_path / "merged" / name).read_bytes()


def test_a_borrowed_tokenizer_is_part_of_the_export(models, tmp_path, hub_base):
    shutil.copytree(models / "clone_a", tmp_path / "a")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (tmp_path / "a" / name).unlink()
    edit_json(tmp_path / "a" / "best_metrics.json", model_name=hub_base)
    run("export", tmp_path / "a", "-o", tmp_path / "out")
    assert (tmp_path / "out" / "tokenizer.json").exists()
    assert "mergese-" not in (tmp_path / "out" / "tokenizer_config.json").read_text()      # where it was read
    assert not (tmp_path / "out" / "best_metrics.json").exists()


@pytest.mark.parametrize("fmt, name", [("huggingface", "out"), pytest.param("onnx", "out", marks=needs_onnx),
                                       pytest.param("onnx", "out/", marks=needs_onnx)])
def test_an_export_that_differs_is_not_kept(models, tmp_path, monkeypatch, fmt, name):
    monkeypatch.setattr(mergese, "_EXPORT_TOLERANCE", -1.0)
    text = run("export", models / "clone_a", "--format", fmt, "-o", f"{tmp_path}/{name}", code=1)
    assert "does not give the same results" in text
    assert not (tmp_path / "out").exists() and not list(tmp_path.glob("*.partial"))


@needs_onnx
@pytest.mark.parametrize("fmt", ["huggingface", pytest.param("onnx", marks=needs_onnx),
                                 pytest.param("torchscript", marks=needs_torchscript)])
@pytest.mark.parametrize("name, gives", [("clone_a", "scores"), ("base", "values")])
@pytest.mark.parametrize("broken", ["all weights", "one word"])
def test_broken_weights_are_not_the_fault_of_the_export(models, tmp_path, name, gives, broken, fmt):
    """It said that the exported model is different by up to inf, and advised another format and a report on GitHub."""
    word = transformers.AutoTokenizer.from_pretrained(models / name).convert_tokens_to_ids("for")

    def spoil(tensor_name, t):
        if broken == "all weights":
            return tensor_name, t * float("nan")
        if tensor_name.endswith("word_embeddings.weight"):              # only the longest of the examples has it
            t = t.clone()
            t[word] = float("nan")
        return tensor_name, t
    bad = rewrite(models / name, tmp_path / "bad", spoil)
    message = error("export", bad, "--format", fmt, "-o", tmp_path / "out")
    assert f"{bad} gives {gives} that are not numbers (NaN), so its weights are broken. Train or merge it again." in message
    assert "--format" not in message and "github" not in message and not (tmp_path / "out").exists()


def test_an_export_that_was_not_checked_says_so(models, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    text = run("export", models / "clone_a", "--format", "onnx", "-o", tmp_path / "model.onnx", "--json-out",
               tmp_path / "report.json")
    assert "Warning: The ONNX file was not checked" in text and re.search(r"Checked +no\b", text)
    made = json.loads((tmp_path / "report.json").read_text())
    assert made["check"] == {"compared_with_pytorch": False, "max_difference": None}


@needs_onnx
def test_an_export_keeps_nothing_for_a_training(models, tmp_path, monkeypatch):
    """That took 1 GB more for a model like CodeBERT, and two exports at once more than the server's container has."""
    real, seen = torch.onnx.export, []
    monkeypatch.setattr(torch.onnx, "export", lambda *a, **k: seen.append(torch.is_grad_enabled()) or real(*a, **k))
    run("export", models / "clone_a", "--format", "onnx", "-o", tmp_path / "model.onnx")
    assert seen == [False]


@needs_torchscript
@pytest.mark.parametrize("bad", ["fails", "has another shape"])
def test_an_export_that_fits_one_size_only_is_not_kept(models, tmp_path, monkeypatch, bad):
    """Some architectures, such as Longformer, are traced for the length of the example and no other."""
    def run_traced(*batch):
        if bad == "fails":
            raise RuntimeError("shape '[1, 2, 16, 1]' is invalid for input of size 36")
        return torch.zeros(1)
    monkeypatch.setattr(torch.jit, "load", lambda path: run_traced)
    text = run("export", models / "clone_a", "--format", "torchscript", "-o", tmp_path / "model.pt", code=1)
    assert "cannot read inputs of every size" in text and "Traceback" not in text
    assert not list(tmp_path.glob("model.pt*"))


@pytest.mark.parametrize("fmt, part, function, kind", [
    pytest.param("onnx", torch.onnx, "export", "an ONNX file", marks=needs_onnx),
    pytest.param("torchscript", torch.jit, "trace", "a TorchScript file", marks=needs_torchscript)])
def test_a_model_that_pytorch_cannot_write(models, tmp_path, monkeypatch, fmt, part, function, kind):
    """The Fourier transform of FNet has no counterpart in ONNX. That ended in a traceback, and in "Please report it"."""
    def refuse(*args, **options):
        raise RuntimeError("\nExporting 'aten::fft_fftn' is not supported. Feel free to request support.\nGraph: ...")
    monkeypatch.setattr(part, function, refuse)
    text = run("export", models / "clone_a", "--format", fmt, "-o", tmp_path / "out" / "model", code=1)
    assert f"PyTorch cannot write this model as {kind} (Exporting 'aten::fft_fftn' is not supported). Please try" in text
    assert "Traceback" not in text and "Graph" not in text and not (tmp_path / "out").exists()


@pytest.mark.parametrize("version, file, known", [
    ("4.53.3", "masking_utils.py", False), ("4.54.0", "masking_utils.py", True), ("4.57.6", "masking_utils.py", True),
    ("5.3.0", "masking_utils.py", False), ("5.4.0", "masking_utils.py", True), ("5.8.1", "masking_utils.py", True),
    ("5.8.1", "modeling_fnet.py", False), ("5.9.0", "masking_utils.py", False)])
@pytest.mark.parametrize("fmt, part, function, kind", [
    pytest.param("onnx", torch.onnx, "export", "an ONNX file", marks=needs_onnx),
    pytest.param("torchscript", torch.jit, "trace", "a TorchScript file", marks=needs_torchscript)])
def test_versions_of_transformers_that_cannot_be_exported(models, tmp_path, monkeypatch, fmt, part, function, kind,
                                                          version, file, known):
    """With 5.4 to 5.8, no model can be written, and with 4.54 to 4.57, none like GPT-2. People were asked to report
    "tuple index out of range" to us, although a newer version is all that they need."""
    inside = compile("raise IndexError('tuple index out of range')", f"/lib/transformers/{file}", "exec")

    def refuse(*args, **options):
        # Not before: transformers puts another module in the place of its own when it is used for the first time.
        monkeypatch.setattr(sys.modules["transformers"], "__version__", version)
        exec(inside)        # noqa: S102 - our own code
    monkeypatch.setattr(part, function, refuse)
    text = run("export", models / "clone_a", "--format", fmt, "-o", tmp_path / "out" / "model", code=1)
    assert f"PyTorch cannot write this model as {kind}" in text and "Traceback" not in text
    assert (f'transformers {version}, which is installed, masks the padding. Newer versions do it in another way: '
            'pip install "transformers>=5.9"\n' in text) == known
    assert ("(tuple index out of range). Please try another --format." in text) != known


@pytest.mark.parametrize("fmt, part, function", [
    pytest.param("onnx", torch.onnx, "export", marks=needs_onnx),
    pytest.param("torchscript", torch.jit, "trace", marks=needs_torchscript)])
def test_an_export_that_the_computer_cannot_do(models, tmp_path, monkeypatch, fmt, part, function):
    """Another format does not help then."""
    def refuse(*args, **options):
        raise RuntimeError("DefaultCPUAllocator: can't allocate memory: you tried to allocate 12345 bytes.")
    monkeypatch.setattr(part, function, refuse)
    message = error("export", models / "clone_a", "--format", fmt, "-o", tmp_path / "model")
    assert "not enough memory" in message and "another --format" not in message


@needs_onnx
def test_an_export_that_the_computer_cannot_check(models, tmp_path, monkeypatch):
    """That says nothing about the file. It was called one that cannot read inputs of every size."""
    def full(*args, **options):
        raise RuntimeError("Failed to allocate memory for requested buffer of size 12345")
    monkeypatch.setattr("onnxruntime.InferenceSession.run", full)
    message = error("export", models / "clone_a", "--format", "onnx", "-o", tmp_path / "out" / "model.onnx")
    assert "not enough memory" in message and "every size" not in message and not (tmp_path / "out").exists()


@needs_onnx
@pytest.mark.skipif(not Path("/proc/self/task").exists(), reason="only Linux lists them there")
def test_the_check_of_an_onnx_file_starts_no_threads(models, tmp_path, monkeypatch):
    """It started one for each processor. Where a limit of the system refused one of them, it waited for ever, and only
    `kill -9` ended it."""
    import onnxruntime
    started = []

    class Session(onnxruntime.InferenceSession):
        def __init__(self, *args, **kwargs):
            before = len(os.listdir("/proc/self/task"))
            super().__init__(*args, **kwargs)
            started.append(len(os.listdir("/proc/self/task")) - before)
    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    run("export", models / "clone_a", "--format", "onnx", "-o", tmp_path / "model.onnx")
    assert started == [0]


@needs_onnx
def test_a_model_that_does_not_fit_in_an_onnx_file(models, tmp_path, monkeypatch):
    """Above 2 GB torch wrote each tensor to a file of its own. The report listed one file of 0.0 MB."""
    monkeypatch.setattr(mergese, "_ONNX_LIMIT", 1000)
    message = error("export", models / "clone_a", "--format", "onnx", "-o", tmp_path / "out" / "model.onnx")
    assert "2 GB" in message and "torchscript" in message
    assert not (tmp_path / "out").exists()


def test_a_pytorch_without_torchscript(models, tmp_path, monkeypatch):
    monkeypatch.delattr(torch.jit, "trace", raising=False)
    message = error("export", models / "clone_a", "--format", "torchscript", "-o", tmp_path / "model.pt")
    assert "ONNX" in message and "torch<2.16" in message and len(message.strip().splitlines()) == 1


@needs_onnx
@pytest.mark.parametrize("missing, advice", [
    (("onnx", "onnxscript", "onnxruntime"), "packages onnx and onnxscript, and onnxruntime to check the result. Install with: "),
    (("onnxscript", "onnxruntime"), "package onnxscript, and onnxruntime to check the result. Install with: "),
    (("onnx",), "package onnx. Install with: ")])
def test_all_missing_packages_are_named_at_once(models, tmp_path, monkeypatch, missing, advice):
    """Who installed the two for the export got a warning after it: the file was not checked, for want of a third."""
    for name in missing:
        monkeypatch.setitem(sys.modules, name, None)
    assert error("export", models / "clone_a", "--format", "onnx", "-o", tmp_path / "model.onnx").endswith(
        f"ONNX export needs the Python {advice}pip install {' '.join(missing)}\n")


@needs_onnx
def test_where_an_export_may_go(models, tmp_path):
    (tmp_path / "notes.txt").write_text("mine")
    refused = error("export", models / "clone_a", "-o", tmp_path)
    assert "notes.txt" in refused and refused.endswith("Choose a new or empty folder.\n")
    refused = error("export", models / "clone_a", "--format", "onnx", "-o", tmp_path)
    assert "notes.txt" in refused
    assert f"a new or empty folder, or give the name of the file to write, such as {tmp_path / 'model.onnx'}." in refused
    (tmp_path / "model.onnx").write_text("mine")        # then this advice would only lead to the next refusal
    refused = error("export", models / "clone_a", "--format", "onnx", "-o", tmp_path)
    assert "model.onnx, notes.txt" in refused and refused.endswith("Choose a new or empty folder.\n")
    assert "is a file. Give the name of a folder." in error("export", models / "clone_a", "--format", "onnx", "-o",
                                                            f"{tmp_path / 'notes.txt'}/")


@pytest.mark.parametrize("fmt, load", FORMATS)
def test_an_export_is_not_a_model_to_go_on_with(models, tmp_path, fmt, load):
    """For TorchScript, it said that there are no weights in the folder."""
    run("export", models / "clone_a", "--format", fmt, "-o", f"{tmp_path}/out/")
    kind = {"onnx": "an ONNX file (model.onnx)", "torchscript": "a TorchScript file (model.pt)"}[fmt]
    assert (f"the weights are only there in {kind}, which can neither be merged nor scored. Use the model that it was made "
            "from.") in error("evaluate", tmp_path / "out", "--test-file", models / "pairs.csv")


def test_weights_under_another_name_are_no_program(models, tmp_path):
    folder = shutil.copytree(models / "clone_a", tmp_path / "a")
    torch.save(load_file(folder / "model.safetensors"), folder / "model.pt")
    (folder / "model.safetensors").unlink()
    assert "there are no weights in this folder. MergeSE looks for model.safetensors or pytorch_model.bin." in (
        error("evaluate", folder, "--test-file", models / "pairs.csv"))


def test_an_export_never_replaces_anything(models, tmp_path):
    """An earlier merge in the output folder was deleted without a word, and any file was overwritten."""
    merged = tmp_path / "merged"
    run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", merged)
    before = {p.name: p.read_bytes() for p in merged.iterdir()}
    assert "already has other files in it" in error("export", models / "vuln_hf", "-o", merged)
    for name in ("model.safetensors", "README.md"):
        message = error("export", merged, "--format", "onnx", "-o", merged / name)
        assert "There is already a file" in message, message
    assert {p.name: p.read_bytes() for p in merged.iterdir()} == before


def test_a_copy_of_a_hub_model_remembers_its_name(models, tmp_path):
    """Whoever cannot open the original with a newer PyTorch is told to make a copy. As a base, the copy counted
    as another model, and the advice was to use the original."""
    commit = tmp_path / "models--somebody--tiny-base" / "snapshots" / ("0" * 40)        # as it lies in the cache
    shutil.copytree(models / "base", commit)
    run("export", commit, "-o", tmp_path / "copy")
    a = tmp_path / "a"
    shutil.copytree(models / "clone_a", a)
    edit_json(a / "best_metrics.json", model_name="somebody/tiny-base")
    made = report(tmp_path, "merge", a, models / "clone_b", "--base", tmp_path / "copy", "-o", tmp_path / "out")
    assert made["warnings"] == []
