"""Opening model folders: everything that can be wrong with one gets a sentence that helps."""
import errno
import importlib.util
import itertools
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest
import torch
import transformers
from safetensors.torch import load_file, save_file

import mergese
import mergese_models
from test_engine_checkpoints import bias_free, renamed
from test_engine_fixtures import assert_same, edit_json, error, f1, report, rewrite, run, tensors


def merge_with(folder, models, tmp_path):
    return ("merge", folder, models / "clone_b", "--base", models / "base", "-o", tmp_path / "merged")


def test_an_old_pytorch_file_says_what_to_do(models, tmp_path, monkeypatch):
    """PyTorch 2.16 no longer reads the format of microsoft/codebert-base. That was a traceback."""
    old = rewrite(models / "clone_a", tmp_path / "old", form="old bin")

    def load(*args, **kwargs):
        assert kwargs["weights_only"] is True
        raise pickle.UnpicklingError("Unsupported operand 118")
    monkeypatch.setattr(torch, "load", load)
    message = error(*merge_with(old, models, tmp_path))
    assert "old file format" in message and 'pip install "torch<2.16"' in message and "safetensors" in message


class Payload:
    def __reduce__(self):
        return open, ("was-run", "w")


def test_a_file_with_code_in_it_is_not_opened(models, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bad = rewrite(models / "clone_a", tmp_path / "bad", form="bin")
    torch.save({"encoder.layer.0.output.dense.weight": Payload()}, bad / "pytorch_model.bin")
    assert "can run code" in error(*merge_with(bad, models, tmp_path))
    shutil.copytree(models / "clone_a", tmp_path / "head")
    torch.save({"classifier": Payload(), "num_labels": 2}, tmp_path / "head" / "classifier_head.bin")
    said = error(*merge_with(tmp_path / "head", models, tmp_path))
    assert "can run code" in said and "model_state_dict" not in said            # no training checkpoint looks like this
    assert not (tmp_path / "was-run").exists()


def damage(kind, folder):
    weights = folder / "model.safetensors"
    if kind == "git lfs":
        weights.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
    elif kind == "cut off":
        weights.write_bytes(weights.read_bytes()[:-1000])
    elif kind == "damaged header":
        weights.write_bytes(weights.read_bytes().replace(b'"F32"', b'"F31"', 1))
    elif kind == "not weights":
        weights.write_text("<html>404</html>")
    elif kind == "no weights":
        weights.unlink()
    elif kind == "tensorflow only":
        weights.rename(folder / "tf_model.h5")
    elif kind == "adapter":
        weights.rename(folder / "adapter_model.safetensors")
        (folder / "config.json").rename(folder / "adapter_config.json")
    elif kind == "adapter with config":
        weights.rename(folder / "adapter_model.safetensors")
        (folder / "adapter_config.json").write_text("{}")
    elif kind == "no config":
        (folder / "config.json").unlink()
    elif kind == "unknown architecture":
        edit_json(folder / "config.json", model_type="nonsense")
    elif kind == "no architecture":
        edit_json(folder / "config.json", model_type=None)
    elif kind == "names the wrong way round":
        edit_json(folder / "config.json", id2label={"safe": 0, "vulnerable": 1})
    elif kind == "half a config":
        text = (folder / "config.json").read_text()
        (folder / "config.json").write_text(text[:len(text) // 2])
    elif kind == "other sizes":
        edit_json(folder / "config.json", vocab_size=99)
    elif kind == "no encoder":
        edit_json(folder / "config.json", model_type="trocr")
    elif kind == "impossible sizes":
        edit_json(folder / "config.json", num_attention_heads=5)
    elif kind == "weights of something else":
        own = load_file(weights)
        save_file({f"tower.block{i}": t for i, t in enumerate(own.values())}, weights, metadata={"format": "pt"})
    elif kind == "odd index":
        weights.rename(folder / "model-00001-of-00002.safetensors")
        (folder / "model.safetensors.index.json").write_text('{"weight_map": ["a", "b"]}')


@pytest.mark.parametrize("kind, reason", [
    ("git lfs", "git lfs pull"),
    ("cut off", "damaged or incomplete"),
    ("damaged header", "damaged or incomplete"),
    ("not weights", "damaged or incomplete"),
    ("no weights", "no weights in this folder"),
    ("tensorflow only", "tf_model.h5"),
    ("adapter", "LoRA adapter"),
    ("adapter with config", "LoRA adapter"),
    ("no config", "no config.json"),
    ("unknown architecture", "does not describe an architecture that transformers"),
    ("no architecture", "does not say what kind of model this is"),
    ("no encoder", 'transformers has no encoder for the architecture "trocr"'),
    ("names the wrong way round", "has an entry that transformers cannot use"),
    ("half a config", "config.json is damaged"),
    ("other sizes", "do not fit"),
    ("impossible sizes", "not a multiple of the number of attention heads"),
    ("weights of something else", "none of the tensors has a name that a roberta model uses"),
    ("odd index", "model-00002-of-00002.safetensors"),
])
def test_what_is_wrong_with_a_folder(models, tmp_path, kind, reason):
    shutil.copytree(models / "clone_a", tmp_path / "a")
    damage(kind, tmp_path / "a")
    message = error(*merge_with(tmp_path / "a", models, tmp_path))
    assert reason in message and str(tmp_path / "a") in message, message


def test_a_missing_part_of_the_weights(models, tmp_path):
    a = rewrite(models / "clone_a", tmp_path / "a", form="sharded")
    (a / "model-00002-of-00002.safetensors").unlink()
    assert "the weights are incomplete. Missing: model-00002-of-00002.safetensors." in error(*merge_with(a, models, tmp_path))
    (a / "model.safetensors.index.json").unlink()       # the file names alone say so, too
    assert "model-00002-of-00002.safetensors" in error(*merge_with(a, models, tmp_path))


def test_weights_with_a_name_of_their_own(models, tmp_path):
    a = tmp_path / "a"
    shutil.copytree(models / "clone_a", a)
    (a / "model.safetensors").rename(a / "my-detector.safetensors")
    assert f1(tmp_path, a, models / "pairs.csv") > 0.95
    shutil.copy(a / "my-detector.safetensors", a / "older.safetensors")       # which one is it?
    assert "there are no weights in this folder. MergeSE looks for model.safetensors" in error(*merge_with(a, models, tmp_path))


def test_an_index_cannot_point_out_of_its_folder(models, tmp_path):
    """transformers 4 follows an index out of its folder. On the web server that is another user's model."""
    a = rewrite(models / "clone_a", tmp_path / "a", form="sharded")
    index = json.loads((a / "model.safetensors.index.json").read_text())
    index["weight_map"]["embeddings.word_embeddings.weight"] = "../secret/model.safetensors"
    (a / "model.safetensors.index.json").write_text(json.dumps(index))
    assert "outside the model folder" in error(*merge_with(a, models, tmp_path))


def test_settings_of_an_absurd_size_are_not_read(tmp_path):
    """Somebody else may have written them, and JSON can take many times its size in memory."""
    path = tmp_path / "best_metrics.json"
    path.write_text('{"model_name": "a"}')
    size = path.stat().st_size
    assert mergese_models._read_json(path, limit=size) == {"model_name": "a"}
    assert mergese_models._read_json(path, limit=size - 1) == {}


def test_settings_cannot_name_files_outside_the_model(models, tmp_path, monkeypatch):
    """transformers opens the files that a tokenizer's settings name, wherever they are. On the web server they
    could belong to somebody else. So transformers never gets the folder, only a copy without such settings."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "private.txt").write_text("mine")
    a = tmp_path / "a"
    shutil.copytree(models / "clone_a", a)
    good = json.loads((a / "tokenizer_config.json").read_text())
    edit_json(a / "tokenizer_config.json", one=str(tmp_path / "private.txt"), two="private.txt", three="../b/vocab.json",
              four=["fine", {"deeper": "../b"}], fast_tokenizer_files=["tokenizer.4.0.0.json"], five="</s> or a/b",
              tokenizer_file="/home/somebody/.cache/0123abc", vocab_file=None)
    edit_json(a / "config.json", configuration_files=["config.4.0.0.json"])
    (a / "special_tokens_map.json").write_text(json.dumps({"bos_token": "<s>", "one": str(tmp_path / "private.txt")}))
    with mergese_models._clean_copy(a, "config.json", *mergese_models.TOKENIZER_FILES) as copy:
        assert json.loads((copy / "tokenizer_config.json").read_text()) == {**good, "five": "</s> or a/b"}
        assert json.loads((copy / "special_tokens_map.json").read_text()) == {"bos_token": "<s>"}
        assert "configuration_files" not in json.loads((copy / "config.json").read_text())
    assert not copy.exists()

    opened = []
    for auto in (transformers.AutoConfig, transformers.AutoTokenizer):
        def note(place, *args, real=auto.from_pretrained, **kwargs):
            opened.append(place)
            return real(place, *args, **kwargs)
        monkeypatch.setattr(auto, "from_pretrained", note)
    assert f1(tmp_path, a, models / "pairs.csv") > 0.95
    run(*merge_with(a, models, tmp_path))
    assert len(opened) > 4 and all(Path(place).name.startswith("mergese-") for place in opened), opened


SETTINGS = ("config.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")


@pytest.mark.parametrize("name", SETTINGS)
def test_a_large_file_of_settings_is_not_passed_on(models, tmp_path, name):
    """What cannot be checked is not opened. Above the limit, transformers was given all settings, also those that name
    files of somebody else. The message on config.json was that it holds no valid JSON, which was not true."""
    a = tmp_path / "a"
    shutil.copytree(models / "clone_a", a)
    old = json.loads((a / name).read_text()) if (a / name).exists() else {}
    limit = mergese_models._MAX_JSON
    for size in (limit, limit + 1):
        settings = {**old, "vocab_file": str(models / "pairs.csv")} if name != "added_tokens.json" else old
        (a / name).write_text(json.dumps(settings).ljust(size))
        assert (a / name).stat().st_size == size
        if size == limit:
            assert f1(tmp_path, a, models / "pairs.csv") > 0.95
    message = error("evaluate", a, "--test-file", models / "pairs.csv")
    assert f"{name} is larger than 4 MB, so it cannot be the right file. Copy or download it again" in message
    assert name == "config.json" or f"The tokenizer of {a} cannot be read (" in message


@pytest.mark.parametrize("content", ["[]", "<html>404</html>", "[" * 100_000], ids=["list", "page", "nested"])
@pytest.mark.parametrize("name", SETTINGS)
def test_settings_that_are_none(models, tmp_path, name, content):
    a = tmp_path / "a"
    shutil.copytree(models / "clone_a", a)
    (a / name).write_text(content)
    message = error("evaluate", a, "--test-file", models / "pairs.csv")
    assert f"{name} is damaged: it does not hold a JSON object. Copy or download it again" in message


@pytest.mark.parametrize("name, reason", [("./nowhere", "no folder"), ("/no/such/place", "no folder"),
                                          ("a/b/c", "no folder"), ("what is this", "neither a folder nor"),
                                          (" ", "name of a model is empty")])
def test_a_model_that_is_not_there(models, tmp_path, name, reason):
    assert reason in error(*merge_with(name, models, tmp_path))


def test_a_model_that_is_not_open_to_everybody(monkeypatch):
    import huggingface_hub

    class GatedRepoError(Exception):
        pass

    def closed(*args, **kwargs):
        raise GatedRepoError("403")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", closed)
    message = error("inspect", "somebody/gated", "somebody/other")
    assert "somebody/gated is a gated model. Ask for access on its Hugging Face page, then run `hf auth login`" in message


def message_after(monkeypatch, problem: Exception, off: str = "") -> str:
    """What a command says when a download ends like this. `off` is the setting that forbids downloads."""
    import huggingface_hub
    for name in "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE":
        monkeypatch.setenv(name, "1" if name == off else "")
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", bool(off))

    def failed(*args, **kwargs):
        raise problem
    monkeypatch.setattr(huggingface_hub, "snapshot_download", failed)
    return error("inspect", "somebody/model", "somebody/other")


@pytest.mark.parametrize("problem, words", [
    (OSError(errno.EDQUOT, "Disk quota exceeded"), "Your disk quota is used up. Delete what you no longer need"),
    (OSError(errno.ENOSPC, "No space left on device"), "The disk is full. Free some space"),
    (RuntimeError("Data processing error: No space left on device (os error 28)"), "The disk is full. Free some space"),
    (PermissionError(errno.EACCES, "Permission denied", "/opt/hub"), "Permission denied: /opt/hub. Downloads"),
], ids=["quota", "disk", "disk in other words", "permission"])
def test_a_download_that_this_computer_refuses(monkeypatch, problem, words):
    """The advice was to check the spelling and the internet connection, also if the home folder was full."""
    said = message_after(monkeypatch, problem)
    assert f"somebody/model could not be downloaded. {words}" in said and "internet" not in said
    assert "Downloads are kept in " in said and "set the environment variable HF_HOME to another folder." in said


def answered(status: int) -> Exception:
    """The error of the Hub's library after such an answer. It looks for an earlier download before it gives up."""
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
    problem = LocalEntryNotFoundError("cannot find the appropriate snapshot folder")
    problem.__cause__ = HfHubHTTPError(str(status), response=types.SimpleNamespace(status_code=status, headers={}, request=None))
    return problem


CHECK = "from the Hugging Face Hub. Check the spelling and your internet connection."


@pytest.mark.parametrize("problem, words", [
    (answered(429), ". Hugging Face is receiving too many requests from here. Try again in a few minutes."),
    (answered(503), ". Hugging Face has a problem at the moment (error 503). Try again in a few minutes."),
    (answered(403), f" {CHECK}"),
    (ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused"), f" {CHECK}"),
    (RuntimeError("surprise"), f" {CHECK} The library that downloads it says: surprise"),
], ids=["busy", "broken", "refused", "no network", "unknown"])
def test_a_download_that_does_not_work(monkeypatch, problem, words):
    said = message_after(monkeypatch, problem)
    assert said.strip().endswith(f"There is no folder somebody/model here, and it could not be downloaded{words}")


@pytest.mark.parametrize("setting", ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"])
def test_a_model_that_was_never_downloaded_when_downloads_are_off(monkeypatch, setting):
    """The advice was to check the internet connection. A computer without one is the reason for this setting."""
    from huggingface_hub.constants import HF_HUB_CACHE
    from huggingface_hub.errors import LocalEntryNotFoundError
    said = message_after(monkeypatch, LocalEntryNotFoundError("outgoing traffic has been disabled"), off=setting)
    assert said.strip() == ("There is no folder somebody/model here, and no earlier download of a model with that name in "
                            f"{HF_HUB_CACHE}. MergeSE cannot download it while {setting} is set.")


def test_a_model_of_which_only_the_settings_were_downloaded(models, tmp_path):
    """The library returns what it has when it cannot ask the Hub. Often that is what the tokenizer needed."""
    place = tmp_path / "models--somebody--model" / "snapshots" / "0123"
    shutil.copytree(models / "base", place, ignore=shutil.ignore_patterns("*.safetensors"))
    reason = "only the settings of this model were downloaded before"
    assert reason in error("inspect", place, models / "clone_a")
    shutil.copytree(place, tmp_path / "own")
    said = error("inspect", tmp_path / "own", models / "clone_a")
    assert "there are no weights in this folder" in said and reason not in said


@pytest.fixture
def earlier_download(tmp_path, monkeypatch):
    """earlier_download(folder, "config.json") is what is left of somebody/model if only these files of it were downloaded
    before, and there is no internet now. The library knows of the others, and of the `more` ones."""
    import huggingface_hub
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    versions = itertools.count(1)

    def install(model, *files, more=()):
        place, commit = tmp_path / "hub" / "models--somebody--model", f"{next(versions):040x}"
        shutil.rmtree(place, ignore_errors=True)
        for folder in ("refs", "trees", f"snapshots/{commit}"):
            (place / folder).mkdir(parents=True)
        for name in files:
            shutil.copyfile(model / name, place / "snapshots" / commit / name)
        (place / "refs" / "main").write_text(commit)
        known = {name: {"size": 1, "blob_id": "0" * 40} for name in (*(p.name for p in model.iterdir()), *more)}
        (place / "trees" / f"{commit}.json").write_text(json.dumps({"format_version": 1, "files": known}))
        return hasattr(huggingface_hub, "get_cached_repo_tree")         # older versions give the folder as it is
    return install


def test_an_earlier_download_that_lacks_files(models, tmp_path, monkeypatch, earlier_download):
    """Programs download only what they need themselves. From huggingface_hub 1.22 on, that is an error if there is no
    internet, and MergeSE said that nothing had been downloaded."""
    clone, pair = models / "clone_a", (models / "clone_b", "--base", models / "base")
    files = sorted(p.name for p in clone.iterdir())
    others = ["training_args.json", "requirements.txt", "pytorch_model.bin", "checkpoint-500/model.safetensors", "README.md"]
    earlier_download(clone, *files, more=others)
    made = report(tmp_path, "inspect", "somebody/model", *pair)
    assert (made["verdict"], made["warnings"]) == ("COMPATIBLE", [])                    # MergeSE reads none of those
    settings = [name for name in files if name in mergese_models.TOKENIZER_FILES]
    for off in (True, False):
        # What transformers.AutoModel wants
        knows = earlier_download(clone, *(name for name in files if name not in settings), more=others)
        if not off:
            monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
            monkeypatch.setattr("huggingface_hub.constants.ENDPOINT", "http://127.0.0.1:9")     # nobody answers there
        made = report(tmp_path, "merge", "somebody/model", *pair, "-o", tmp_path / f"merged-{off}")
        assert not knows or made["warnings"][0] == (
            f"The earlier download of somebody/model lacks {', '.join(settings)}. MergeSE " + (
                "goes on without them, because HF_HUB_OFFLINE is set." if off else
                "could not download them now, so it goes on without them."))
        assert made["head"]["status"] == "merged"
        for name in "config.json", "model.safetensors":         # but not the weights in another format
            earlier_download(clone, *(n for n in files if n != name), more=others)
            said = error("inspect", "somebody/model", *pair)
            assert not knows or said.strip().endswith(f"The earlier download of somebody/model lacks {name}" + (
                ". MergeSE cannot download it while HF_HUB_OFFLINE is set." if off else
                ", and it could not be downloaded from the Hugging Face Hub. Check your internet connection."))
    earlier_download(clone, more=others)
    said = error("inspect", "somebody/model", *pair)
    assert not knows or "lacks config.json, model.safetensors, and they could not be downloaded" in said


def test_the_weights_that_an_earlier_download_lacks(models, tmp_path, earlier_download):
    """Those in one of the two formats are enough."""
    pair = (models / "clone_b", "--base", models / "base")
    sharded, binary = (rewrite(models / "clone_a", tmp_path / form, form=form) for form in ("sharded", "bin"))
    files, second = [p.name for p in sharded.iterdir()], "model-00002-of-00002.safetensors"
    knows = earlier_download(sharded, *(name for name in files if name != second), more=["pytorch_model.bin"])
    said = error("inspect", "somebody/model", *pair)
    assert not knows or f"The earlier download of somebody/model lacks {second}. MergeSE cannot download it" in said
    earlier_download(binary, *(p.name for p in binary.iterdir()), more=["model.safetensors", "README.md"])
    assert report(tmp_path, "inspect", "somebody/model", *pair)["warnings"] == []
    # A classifier in a file of its own is not a part of them.
    files = [p.name for p in models.joinpath("clone_a").iterdir()]
    earlier_download(models / "clone_a", *files, more=["classifier_head.safetensors"])
    assert report(tmp_path, "inspect", "somebody/model", *pair)["warnings"] == [
        "The earlier download of somebody/model lacks classifier_head.safetensors. MergeSE goes on without it, because "
        "HF_HUB_OFFLINE is set."] * knows
    # Nor are the files that say where the model comes from.
    others = ["best_metrics.json", "classifier_head.bin", "clone_detection_config.json", "merge_report.json"]
    earlier_download(models / "clone_a", *(name for name in files if name not in others), more=others)
    warnings = report(tmp_path, "inspect", "somebody/model", *pair)["warnings"]
    assert not knows or warnings[0] == (f"The earlier download of somebody/model lacks {', '.join(others)}. MergeSE goes on "
                                        "without them, because HF_HUB_OFFLINE is set.")
    # What is missing would not help here.
    (binary / "pytorch_model.bin").rename(binary / "tf_model.h5")
    earlier_download(binary, *(p.name for p in binary.iterdir()), more=["training_args.json"])
    assert "only there in a format MergeSE does not read (tf_model.h5)" in error("inspect", "somebody/model", *pair)


def test_an_earlier_download_of_a_model_that_is_closed_now(models, monkeypatch, earlier_download):
    """What Hugging Face says is more use than advice about the internet connection."""
    from huggingface_hub.errors import GatedRepoError

    def closed(*args, **kwargs):
        raise GatedRepoError("403", response=types.SimpleNamespace(status_code=403, headers={}, request=None))
    knows = earlier_download(models / "clone_a", "config.json")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    monkeypatch.setattr("huggingface_hub.hf_api.HfApi.repo_info", closed)
    said = error("inspect", "somebody/model", models / "clone_b")
    assert not knows or "somebody/model is a gated model. Ask for access on its Hugging Face page" in said


def test_an_earlier_download_of_a_tokenizer_that_lacks_files(models, tmp_path, earlier_download):
    """That of the model that another one was made from. The message was that it cannot be read, but not that files are
    missing, although transformers reads it without most of them."""
    shutil.copytree(models / "clone_a", tmp_path / "a")
    for path in (tmp_path / "a").iterdir():
        if path.name in mergese_models.TOKENIZER_FILES:
            path.unlink()
    edit_json(tmp_path / "a" / "best_metrics.json", model_name="somebody/model")
    files = sorted(p.name for p in models.joinpath("base").iterdir())
    test = ("evaluate", tmp_path / "a", "--test-file", models / "pairs.csv")
    for there in (files, [name for name in files if name != "model.safetensors"]):      # a tokenizer needs no weights
        earlier_download(models / "base", *there)
        told = " ".join(report(tmp_path, *test)["warnings"])
        assert "so the one of somebody/model is used" in told and "earlier download" not in told
    lacks = "The earlier download of somebody/model lacks {}. MergeSE goes on without it, because HF_HUB_OFFLINE is set."
    for gone in ("tokenizer_config.json", "config.json"):
        if earlier_download(models / "base", *(name for name in files if name not in (gone, "model.safetensors"))):
            made = report(tmp_path, *test)
            assert made["warnings"][0] == lacks.format(gone) and made["f1"] > 0.95
    if earlier_download(models / "base", *(name for name in files if name != "tokenizer.json")):
        told = " ".join(run(*test, code=2).split())
        assert lacks.format("tokenizer.json") in told
        assert "that of somebody/model, the model it was made from, cannot be read either" in told
    # Two models are only compared with it. Nothing is needed from there.
    other = ("inspect", tmp_path / "a", models / "clone_b", "--base", models / "base")
    assert not [w for w in report(tmp_path, *other)["warnings"] if "earlier download" in w]


def test_a_file_is_not_a_model(models, tmp_path):
    assert "Pass the model folder" in error(*merge_with(models / "clone_a" / "model.safetensors", models,
                                                        tmp_path))


def test_a_classifier_file_of_another_kind(models, tmp_path):
    shutil.copytree(models / "clone_a", tmp_path / "a")
    deep = {"dense.weight": torch.ones(48, 48), "out.weight": torch.ones(2, 48)}
    torch.save({"classifier": deep, "num_labels": 2}, tmp_path / "a" / "classifier_head.bin")
    message = error("evaluate", tmp_path / "a", "--test-file", models / "pairs.csv")
    assert "not the kind MergeSE reads" in message
    made = report(tmp_path, *merge_with(tmp_path / "a", models, tmp_path))
    assert made["head"]["status"] == "none" and "not the kind MergeSE reads" in made["head"]["reason"]


def test_a_classifier_file_of_a_larger_model(models, tmp_path):
    a = tmp_path / "a"
    shutil.copytree(models / "clone_a", a)
    torch.save({"classifier": {"weight": torch.ones(2, 768), "bias": torch.ones(2)}, "num_labels": 2}, a / "classifier_head.bin")
    reason = "its classifier_head.bin expects 768 numbers per example, but this encoder gives 48"
    assert reason in error("evaluate", a, "--test-file", models / "pairs.csv")
    torch.save(torch.ones(2, 48), a / "classifier_head.bin")
    assert "classifier_head.bin does not hold named tensors" in error("evaluate", a, "--test-file", models / "pairs.csv")


def test_a_classifier_file_with_nothing_but_the_layer(models, tmp_path):
    """As `torch.save(classifier.state_dict(), ...)` writes it. The refusal described just what was in the file."""
    shutil.copytree(models / "clone_a", tmp_path / "a")
    file = tmp_path / "a" / "classifier_head.bin"
    torch.save(torch.load(file, weights_only=True)["classifier"], file)
    assert f1(tmp_path, tmp_path / "a", models / "pairs.csv") == f1(tmp_path, models / "clone_a", models / "pairs.csv")


def test_a_classifier_file_without_a_dropout(models, tmp_path):
    """The metadata of safetensors is text, so a value that was never set is saved as "None"."""
    shutil.copytree(models / "clone_a", tmp_path / "a")
    save_file(torch.load(tmp_path / "a" / "classifier_head.bin", weights_only=True)["classifier"],
              tmp_path / "a" / "classifier_head.safetensors", metadata={"dropout": "None"})
    assert f1(tmp_path, tmp_path / "a", models / "pairs.csv") > 0.95


@pytest.mark.parametrize("weights, left_out", [
    (["model.safetensors", "pytorch_model.bin"], ["pytorch_model.bin"]), (["pytorch_model.bin"], []),
    (["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json"], []),
])
def test_what_is_downloaded_of_a_model(tmp_path, monkeypatch, weights, left_out):
    """Everything that MergeSE reads, and not a second copy of the weights in another format."""
    import huggingface_hub
    from huggingface_hub.utils import filter_repo_objects
    needed = ["config.json", *weights, "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "vocab.txt",
              "special_tokens_map.json", "spiece.model", "classifier_head.bin", "classifier_head.safetensors",
              "best_metrics.json", "merge_report.json"]
    others = ["README.md", "tf_model.h5", "flax_model.msgpack", "onnx/model.onnx", "onnx/config.json", "train.py"]

    def download(ref, allow_patterns, ignore_patterns, **options):
        for name in filter_repo_objects(needed + others, allow_patterns=allow_patterns, ignore_patterns=ignore_patterns):
            (tmp_path / name).write_text("x")
        return str(tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    mergese_models.find_folder("somebody/model")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(set(needed) - set(left_out))


def test_nobody_waits_for_the_hub_without_a_word(tmp_path, monkeypatch, capsys):
    """On a network that does not answer, a command stood still for minutes and said nothing."""
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *args, **options: str(tmp_path))
    mergese_models.find_folder("somebody/model")
    assert capsys.readouterr().err == ""
    monkeypatch.setattr(mergese_models, "_PATIENCE", 0.1)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *args, **options: time.sleep(1) or str(tmp_path))
    mergese_models.find_folder("somebody/model", weights=False)
    assert capsys.readouterr().err == "Getting somebody/model from Hugging Face. This can take some minutes.\n"


def test_models_from_the_download_cache_go_by_their_id(models, tmp_path):
    """The web server passes cache folders on. Messages and files should name what the user picked."""
    base, unused = (shutil.copytree(models / name, tmp_path / "hub" / f"models--somebody--tiny-{name}" / "snapshots" / "0123abc")
                    for name in ("base", "clone_b"))
    text = run("merge", models / "clone_a", base, unused, "--base", base, "--weights", "1,1,0", "-o", tmp_path / "merged")
    assert "Warning: somebody/tiny-base is identical to its base" in text
    config = json.loads((tmp_path / "merged" / "config.json").read_text())
    assert config["_name_or_path"] == "somebody/tiny-base"
    card = (tmp_path / "merged" / "README.md").read_text()
    # The Hub links the card to these models. The one with the weight 0 did not go into the merge.
    assert "base_model:\n- somebody/tiny-base\n" in card and "- somebody/tiny-clone_b" not in card and "snapshots" not in card


@pytest.mark.parametrize("name, origin", [("base", "somebody/thing"), ("clone_a", None), ("vuln_hf", None)])
def test_an_export_from_the_hub_says_where_it_comes_from(models, tmp_path, name, origin):
    """Of a base, that keeps it recognisable. A fine-tuned model, on the other hand, was not made from itself."""
    folder = tmp_path / "hub" / "models--somebody--thing" / "snapshots" / "0123abc"
    shutil.copytree(models / name, folder)
    run("export", folder, "-o", tmp_path / "copy")
    assert json.loads((tmp_path / "copy" / "config.json").read_text()).get("_name_or_path") == origin
    edit_json(folder / "config.json", _name_or_path="somebody/pretrained")
    run("export", folder, "-o", tmp_path / "second")
    assert json.loads((tmp_path / "second" / "config.json").read_text())["_name_or_path"] == "somebody/pretrained"


def test_an_export_of_a_model_whose_classifier_cannot_be_used(models, tmp_path):
    """Only its encoder gets into the copy, but that is still a fine-tuned one. As the base of itself, nothing of it would be
    left in a merge."""
    folder = tmp_path / "hub" / "models--somebody--thing" / "snapshots" / "0123abc"
    shutil.copytree(models / "vuln_hf", folder)
    save_file(renamed(load_file(folder / "model.safetensors"), "clf"), folder / "model.safetensors", metadata={"format": "pt"})
    run("export", folder, "-o", tmp_path / "copy")
    assert mergese_models.recorded_base(tmp_path / "copy") is None


@pytest.mark.parametrize("change, itself", [(dict, None), (bias_free, "lab/detector")],
                         ids=["trained", "with LoRA, which leaves biases at 0"])
def test_a_model_that_somebody_saved_from_a_fine_tuned_one(models, tmp_path, change, itself):
    """The way for people who merge with their own code. After LoRA, the classifier looks like the new one that transformers
    adds to a pre-trained model. So the result names the model, and warnings about it say "if it is a pre-trained model"."""
    tuned = shutil.copytree(models / "vuln_hf", tmp_path / "hub" / "models--lab--detector" / "snapshots" / "0123abc")
    save_file(change(tensors(tuned)), tuned / "model.safetensors", metadata={"format": "pt"})
    for origin in (None, "somebody/pretrained"):
        edit_json(tuned / "config.json", _name_or_path=origin)
        mergese.save_merged_checkpoint(str(tuned), {}, str(tmp_path / "saved"))
        assert mergese_models.recorded_base(tmp_path / "saved") == (origin or itself)


def test_scripts_can_give_folders_as_path_objects(models, tmp_path):
    """All other functions take them, and in 2.0.0 these two did, too. They ended with "no attribute 'strip'"."""
    opened = mergese.load_model(models / "vuln_hf")
    assert opened.path == str(models / "vuln_hf")
    mergese.save_merged_checkpoint(models / "vuln_hf", opened.state_dict, tmp_path / "saved")
    assert_same(tensors(tmp_path / "saved"), tensors(models / "vuln_hf"))


@pytest.mark.skipif(not Path("/proc/self/maps").exists(), reason="only Linux says it there")
def test_a_model_in_memory_does_not_reserve_its_file_for_each_tensor(models, tmp_path):
    """An evaluation, a layer swap and an export hold a whole model. For one of 500 MB, they took 100 to 200 GB of addresses.
    Where a shared computer allows less (ulimit -v), they ended with "not enough memory"."""
    shutil.copytree(models / "clone_a", tmp_path / "one")
    weights = mergese_models.load_model(str(tmp_path / "one")).state_dict
    held = {name: weights[name] for name in weights}
    reserved = [line for line in Path("/proc/self/maps").read_text().splitlines()
                if line.endswith(str(tmp_path / "one" / "model.safetensors"))]
    assert len(held) > 20 and reserved == []


def test_names_that_are_not_written_in_utf_8(models, tmp_path, monkeypatch):
    """Folders from older systems and archives have some. The libraries that read and write models do not know such names, and
    MergeSE said that the model is damaged. A layer swap lost its result when it wrote the name of the test data."""
    folder, made = tmp_path / os.fsdecode("Mod\u00e8les".encode("latin-1")), tmp_path / "made"
    try:
        folder.mkdir()
    except OSError:
        pytest.skip("this system has no such names")
    a, b, base = (models / name for name in ("clone_a", "clone_b", "base"))
    for model in (a, b, base):
        shutil.copytree(model, folder / model.name)
    rows = folder / os.fsdecode("donn\u00e9es.csv".encode("latin-1"))
    shutil.copy(models / "pairs.csv", rows)
    before = sorted(folder.iterdir())
    monkeypatch.chdir(folder)
    for command in [("evaluate", folder / "clone_a", "--test-file", rows), ("inspect", a, folder / "clone_b"),
                    ("merge", a, folder / "clone_b", "--base", base, "-o", made), ("merge", a, b, "--base", folder / "base", "-o", made),
                    ("merge", a, b, "--base", base, "-o", folder / "made"), ("merge", a, b, "--base", base, "-o", "made"),
                    ("export", a, "-o", folder / "made"), ("export", a, "-o", "model.onnx"), ("export", "clone_a", "-o", made)]:
        said = run(*command, code=2)
        assert "only know names in UTF-8, and Mod\\xe8les is not written in it. Give it another name." in said, command
        assert "[progress]" not in said and "Warning" not in said, "it says so before the work starts"
    assert sorted(folder.iterdir()) == before and not made.exists()
    # Everything else can have such a name.
    for command in [("evaluate", a, "--test-file", rows, "--json-out", folder / "report.json"),
                    ("merge", a, b, "--base", a, "--method", "architecture", "--eval-data", rows, "-o", made)]:
        done = subprocess.run([sys.executable, mergese.__file__, *command], capture_output=True)
        assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert json.loads((folder / "report.json").read_text())["n_examples"] == 120
    assert "--eval-data 'donn\\udce9es.csv'" in (made / "README.md").read_text(encoding="utf-8")
    assert json.loads((made / "merge_report.json").read_text())["parameters"]["eval_data"] == rows.name


@pytest.mark.skipif(not Path("/proc/self/maps").exists(), reason="only Linux tells what is mapped")
def test_a_bin_file_stays_on_the_disk_until_it_is_used(models):
    """Or else three models of 500 MB need 1.5 GB at once."""
    file = models / "clone_a" / "classifier_head.bin"
    weights = mergese_models._read_torch_file(file)
    assert weights and str(file) in Path("/proc/self/maps").read_text()


def test_links_to_names_that_are_not_written_in_utf_8(models, tmp_path):
    """A merge was lost after all the work, because it was read again under its real name."""
    folder, link = tmp_path / os.fsdecode(b"Mod\xe8les"), tmp_path / "link"
    try:
        folder.mkdir()
    except OSError:
        pytest.skip("this system has no such names")
    link.symlink_to(folder)
    shutil.copytree(models / "clone_a", folder / "a")
    run("merge", link / "a", models / "clone_b", "--base", models / "base", "-o", link / "made")
    run("export", link / "made", "--format", "huggingface", "-o", link / "exported")
    assert f1(tmp_path, link / "exported", models / "pairs.csv") == f1(tmp_path, link / "made", models / "pairs.csv")


@pytest.mark.skipif(sys.platform != "linux", reason="other systems always write names in UTF-8, or in UTF-16")
def test_names_in_utf_8_where_the_system_says_something_else(models, tmp_path):
    """PyTorch then opens a file by another name than Python. MergeSE said that the classifier holds Python objects."""
    folder = tmp_path / "Mod\u00e8les"
    shutil.copytree(models / "clone_a", folder / "a")
    assert (folder / "a" / "classifier_head.bin").is_file(), "PyTorch reads this one, and other libraries the rest"

    def started(*arguments, **more):
        env = {**os.environ, "LC_ALL": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0", **more}
        return subprocess.run([sys.executable, mergese.__file__, *map(str, arguments)], env=env, cwd=tmp_path, capture_output=True,
                              encoding="utf-8")

    done = started("merge", "Mod\u00e8les/a", models / "clone_b", "--base", models / "base", "-o", "Mod\u00e8les/made")
    assert done.returncode == 0, done.stderr
    done = started("evaluate", "Mod\u00e8les/made", "--test-file", models / "pairs.csv", "--json-out", "r.json")
    assert done.returncode == 0, done.stderr
    run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", tmp_path / "wanted")
    assert json.loads((tmp_path / "r.json").read_text())["f1"] == f1(tmp_path, tmp_path / "wanted", models / "pairs.csv")
    done = started("export", "Mod\u00e8les/a", "-o", "Mod\u00e8les/h")
    assert done.returncode == 0 and "| Mod\u00e8les/h " in done.stdout, done.stderr or done.stdout

    # What PyTorch writes by itself needs the same name for both.
    for command in [("export", "Mod\u00e8les/a", "-o", "Mod\u00e8les/a.onnx"),
                    ("export", "Mod\u00e8les/a", "-o", "Mod\u00e8les/t/", "--format", "torchscript")]:
        done = started(*command)
        assert done.returncode == 2 and "Python uses ascii for Mod" in done.stderr, done.stderr
        assert "Set the environment variable PYTHONUTF8=1." in done.stderr and "[progress]" not in done.stdout
    assert sorted(p.name for p in folder.iterdir()) == ["a", "h", "made"]
    done = started("export", "Mod\u00e8les/a", "-o", "Mod\u00e8les/a.onnx", PYTHONUTF8="1")
    assert done.returncode == 0 and "Mod\u00e8les/a.onnx" in done.stdout, done.stderr


@pytest.mark.parametrize("more", [(), ("results.json",)], ids=["complete", "lacks a file that nobody needs"])
def test_downloads_in_a_folder_that_is_not_written_in_utf_8(models, tmp_path, monkeypatch, earlier_download, more):
    earlier_download(models / "clone_a", *(p.name for p in (models / "clone_a").iterdir()), more=more)
    cache = tmp_path / os.fsdecode("Mod\u00e8les".encode("latin-1"))
    try:
        (tmp_path / "hub").rename(cache)
    except OSError:
        pytest.skip("this system has no such names")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(cache))
    said = run("evaluate", "somebody/model", "--test-file", models / "pairs.csv", code=2)
    assert "only know names in UTF-8, and Mod\\xe8les is not written in it. Give it another name." in said


def test_half_precision_is_kept(models, tmp_path):
    def half(name, t):
        return name, t.to(torch.float16)
    base, a = (rewrite(models / m, tmp_path / m, half) for m in ("base", "clone_a"))
    run("merge", a, a, "--base", base, "--trim-percentile", 0, "-o", tmp_path / "merged")
    merged, wanted = tensors(tmp_path / "merged"), tensors(a)
    assert {t.dtype for n, t in merged.items() if "classifier" not in n} == {torch.float16}
    assert all(torch.allclose(merged[n].float(), wanted[n].float(), atol=1e-3) for n in wanted)


@pytest.mark.parametrize("umask", [0o022, 0o002, 0o077], ids="{:03o}".format)
def test_a_new_model_has_the_rights_of_any_other_new_file(models, tmp_path, umask):
    """safetensors 0.8 writes files that nobody else can read. In a folder that a group shares, the others saw a model
    whose weights they could not open."""
    before = os.umask(umask)
    try:
        run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", tmp_path / "merged",
            "--json-out", tmp_path / "report.json")
        run("export", tmp_path / "merged", "-o", tmp_path / "exported")
        if importlib.util.find_spec("onnxscript"):
            run("export", tmp_path / "merged", "-o", tmp_path / "model.onnx")
        if hasattr(torch.jit, "trace"):
            run("export", tmp_path / "merged", "-o", tmp_path / "model.pt")
    finally:
        os.umask(before)
    rights = {str(p.relative_to(tmp_path)): oct(p.stat().st_mode & 0o777) for p in tmp_path.rglob("*") if p.is_file()}
    assert {f"{folder}/{name}" for folder in ("merged", "exported")
            for name in ("model.safetensors", "classifier_head.safetensors", "README.md")} <= set(rights)
    assert rights == dict.fromkeys(rights, oct(0o666 & ~umask))
