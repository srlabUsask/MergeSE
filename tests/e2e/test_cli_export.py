"""`mergese export`: in any format, the exported model must answer exactly like the one it came from."""
from __future__ import annotations

import warnings

import pytest
import torch

from . import models
from .contract import EXPORT_REPORT, departures
from .harness import assert_refused, mergese, read_json

FILES = {"onnx": "model.onnx", "torchscript": "model.pt", "huggingface": "."}
ROWS = {"clone_a": "pairs.csv", "vuln_hf": "single.csv"}


def ask(exported, kind, encoded) -> torch.Tensor:
    """Run the exported file the way its users will: without MergeSE."""
    if kind == "onnx":
        import onnxruntime
        settings = onnxruntime.SessionOptions()
        settings.intra_op_num_threads = 2
        session = onnxruntime.InferenceSession(str(exported), settings, providers=["CPUExecutionProvider"])
        names = [i.name for i in session.get_inputs()]
        assert set(names) == {"input_ids", "attention_mask"}, f"unexpected inputs: {names}"
        return torch.from_numpy(session.run(None, {n: encoded[n].numpy() for n in names})[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)               # TorchScript works, but newer torch versions warn
        model = torch.jit.load(str(exported)).eval()
    out = model(encoded["input_ids"], encoded["attention_mask"])
    return out[0] if isinstance(out, (tuple, list)) else out["logits"] if isinstance(out, dict) else out


def questions(tiny, name) -> dict:
    """Texts (one or two columns) of different number and length. Exports are traced with one example, and
    whatever that example has in common with the model's answer is easily frozen in."""
    columns, _ = models.rows_of(tiny / ROWS[name])
    return {"one short function": [c[:1] for c in columns],
            "five functions of different length": [c[1:6] for c in columns],
            "a function of 200 words": [[" ".join(c[:28])] for c in columns]}


@pytest.mark.parametrize("name, kind", [
    ("clone_a", "onnx"), ("vuln_hf", "onnx"), ("clone_a", "torchscript"), ("vuln_hf", "torchscript"),
    ("clone_a", "huggingface")])
def test_exported_model_answers_like_the_original(tiny, tmp_path, name, kind):
    source, exported = models.undecided(tiny / "wide" / name, tmp_path / name), tmp_path / "export" / FILES[kind]
    run = mergese("export", source, "--format", kind, "-o", exported).ok()
    wrong = []
    for what, texts in questions(tiny, name).items():
        expected = models.logits(source, texts, max_length=512)
        if kind == "huggingface":
            assert models.read(exported).head, run.report("The exported folder has no classifier.")
            answer = models.logits(exported, texts, max_length=512)
        else:
            answer = ask(exported, kind, models.tokenise(source, texts, max_length=512))
        if answer.shape != expected.shape:
            wrong.append(f"{what}: answer has shape {tuple(answer.shape)}, expected {tuple(expected.shape)}")
        elif (answer - expected).abs().max() > 1e-3:
            wrong.append(f"{what}: {answer[0].tolist()} instead of {expected[0].tolist()}")
    assert not wrong, run.report("The exported model gives other answers. " + "; ".join(wrong))


def test_encoder_export_says_that_it_gives_embeddings(tiny, tmp_path):
    source, exported = tiny / "wide" / "base", tmp_path / "encoder.pt"
    mergese("export", source, "--format", "torchscript", "-o", exported, "--json-out", tmp_path / "r.json").ok()
    report = read_json(tmp_path / "r.json")
    assert not departures(report, EXPORT_REPORT)
    assert (report["format"], report["output_kind"], report["includes_head"]) == ("torchscript", "embeddings", False)
    assert report["check"]["compared_with_pytorch"] and report["check"]["max_difference"] < 1e-3
    assert [(f["name"], f["size"]) for f in report["files"]] == [("encoder.pt", exported.stat().st_size)]

    encoded = models.tokenise(source, questions(tiny, "vuln_hf")["five functions of different length"], 512)
    expected, answer = models.hidden_states(models.read(source), encoded), ask(exported, "torchscript", encoded)
    if answer.ndim == 2:                                             # one vector per text: the first token's
        expected = expected[:, 0]
    seen = encoded["attention_mask"].bool() if answer.ndim == 3 else ...
    torch.testing.assert_close(answer[seen], expected[seen], atol=1e-3, rtol=0)


@pytest.mark.parametrize("command", ["merge", "inspect", "evaluate", *(f"export {kind}" for kind in FILES)])
def test_a_command_leaves_nothing_elsewhere(tiny, tmp_path, command):
    """ONNX Runtime, which checks an ONNX file, does: in the home folder, newer versions keep a number for this computer
    and what they are going to tell Microsoft about it."""
    pair, base, out = [tiny / "vuln_hf", tiny / "vuln_hf_b"], ["--base", tiny / "base"], tmp_path / "out"
    commands = {"merge": [*pair, *base, "-o", out], "inspect": [*pair, *base],
                "evaluate": [pair[0], "--dataset", tiny / "single.csv", "--limit", 9],
                **{f"export {kind}": [pair[0], "--format", kind, "-o", out / name] for kind, name in FILES.items()}}
    home, temporary = tmp_path / "home", tmp_path / "tmp"
    for folder in (home, temporary):
        folder.mkdir()
    mergese(command.split()[0], *commands[command], HOME=str(home), TMPDIR=str(temporary)).ok()
    assert [str(p) for folder in (home, temporary) for p in folder.rglob("*") if p.is_file()] == []


def test_model_that_reads_fewer_tokens_than_the_default(tiny, tmp_path):
    """--max-length defaults to 512; these models read 64."""
    source, exported = tiny / "vuln_hf", tmp_path / "model.pt"
    run = mergese("export", source, "--format", "torchscript", "-o", exported)
    if run.code:
        assert_refused(run, ("max-length", "max_length"), "64")
    else:
        texts = questions(tiny, "vuln_hf")["five functions of different length"]
        answer = ask(exported, "torchscript", models.tokenise(source, texts))
        torch.testing.assert_close(answer, models.logits(source, texts), atol=1e-3, rtol=0)
