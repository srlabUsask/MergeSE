"""Merging, from the command to the model folder it writes."""
import csv
import hashlib
import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import mergese
import mergese_models
from test_engine_fixtures import assert_same, edit_json, error, f1, report, rewrite, run, tensors
from mergese import average_merge, dare_ties_merge, pcb_merge, ties_merge, wudi_merge

METHODS = {
    "ties": (),
    "dare-ties": ("--method", "dare-ties"),
    "average": ("--method", "average"),
    "wudi": ("--method", "wudi", "--wudi-steps", "20"),
    "pcb": ("--method", "pcb", "--pcb-ratio", "0.3"),
    "pcb per tensor": ("--method", "pcb", "--pcb-scope", "tensor", "--pcb-ratio", "0.5"),
}


@pytest.fixture(scope="session")
def plain(models, tmp_path_factory):
    """The TIES merge of clone_a and clone_b that other merges are compared with."""
    out = tmp_path_factory.mktemp("plain") / "merged"
    run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", out)
    return out


# ---------------------------------------------------------------------------
# Trained classifiers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
def test_merge_keeps_the_trained_classifier(models, tmp_path, method):
    """The merge used to be a bare encoder. `evaluate` then made up a random classifier, and the
    same merged model scored 1.0 in one run and 0.0 in the next."""
    out = tmp_path / "merged"
    run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", out,
        *METHODS[method])
    saved = tensors(out)
    assert saved["classifier.weight"].shape == (2, 48) and saved["classifier.bias"].shape == (2,)
    assert saved["classifier.weight"].any()
    scores = {f1(tmp_path, out, models / "pairs.csv") for _ in range(3)}
    assert len(scores) == 1 and scores.pop() > 0.95


def test_separate_classifiers_are_averaged(models, tmp_path):
    """With --method average there is nothing to interpret: every tensor is the mean, classifier included."""
    out = tmp_path / "merged"
    made = report(tmp_path, "merge", models / "clone_a", models / "clone_b", "--base", models / "base",
                  "--method", "average", "-o", out)
    a, b, merged = tensors(models / "clone_a"), tensors(models / "clone_b"), tensors(out)
    assert sorted(merged) == sorted(a)
    for name in merged:
        assert torch.allclose(merged[name], (a[name] + b[name]) / 2, atol=1e-6), name
    assert made["head"] == {"status": "merged", "num_labels": 2, "reason": made["head"]["reason"]}
    assert made["can_evaluate"] is True
    assert made["tensors"]["merged"] == len(merged) and made["tensors"]["kept_from_base"] == 0


def test_classifiers_inside_the_model_are_merged(models, tmp_path):
    """Full classification checkpoints give one that transformers loads as it is."""
    from transformers import RobertaForSequenceClassification
    out = tmp_path / "merged"
    made = report(tmp_path, "merge", models / "vuln_hf", models / "vuln_hf_b", "--base", models / "base",
                  "--method", "average", "-o", out)
    a, b, merged = tensors(models / "vuln_hf"), tensors(models / "vuln_hf_b"), tensors(out)
    assert sorted(merged) == sorted(a) and "classifier.out_proj.weight" in merged
    for name in merged:
        assert torch.allclose(merged[name], (a[name] + b[name]) / 2, atol=1e-6), name
    model, info = RobertaForSequenceClassification.from_pretrained(out, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert made["can_evaluate"] and f1(tmp_path, out, models / "single.csv") > 0.9


@pytest.mark.parametrize("pooler", [True, False], ids=["base with pooler", "base without pooler"])
def test_a_classifier_that_reads_the_pooler(models, tmp_path, pooler):
    """BERT's classifier reads the pooler. A merged one needs a merged pooler, also if the base has none."""
    from transformers import BertConfig, BertForSequenceClassification, BertModel
    config = BertConfig(vocab_size=42, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=16, max_position_embeddings=66, pad_token_id=1)
    torch.manual_seed(0)
    for name, model in (("base", BertModel(config, add_pooling_layer=pooler)),
                        ("a", BertForSequenceClassification(config)),
                        ("b", BertForSequenceClassification(config))):
        model.save_pretrained(tmp_path / name)
        for file in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copyfile(models / "base" / file, tmp_path / name / file)
    out = tmp_path / "merged"
    made = report(tmp_path, "merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "--method",
                  "average", "-o", out)
    a, b, merged = tensors(tmp_path / "a"), tensors(tmp_path / "b"), tensors(out)
    assert sorted(merged) == sorted(a) and "bert.pooler.dense.weight" in merged
    for name in merged:
        assert torch.allclose(merged[name], (a[name] + b[name]) / 2, atol=1e-6), name
    assert made["tensors"]["skipped"] == [] and made["tensors"]["merged"] == len(merged)
    assert made["can_evaluate"]
    f1(tmp_path, out, models / "single.csv")


def test_dropout_is_averaged_and_travels_along(models, tmp_path):
    from safetensors import safe_open
    b = tmp_path / "b"
    shutil.copytree(models / "clone_b", b)
    head = torch.load(b / "classifier_head.bin", weights_only=True)
    torch.save({**head, "dropout": 0.3}, b / "classifier_head.bin")
    run("merge", models / "clone_a", b, "--base", models / "base", "-o", tmp_path / "merged")
    with safe_open(tmp_path / "merged" / "classifier_head.safetensors", "pt") as f:
        assert f.metadata()["num_labels"] == "2"
        assert float(f.metadata()["dropout"]) == pytest.approx(0.2)


def test_dare_draws_other_masks_for_the_classifier(models, tmp_path):
    """As in the paper's code: the values themselves are the changes, and the seed is 1337 higher."""
    out = tmp_path / "merged"
    run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "--method", "dare-ties",
        "--seed", 3, "-o", out)
    a, b, merged = ({n: t for n, t in tensors(m).items() if n.startswith("classifier.")}
                    for m in (models / "clone_a", models / "clone_b", out))
    zeros = {n: torch.zeros_like(t) for n, t in a.items()}
    assert_same(merged, dare_ties_merge(zeros, [a, b], [1, 1], 20.0, 0.3, 3 + 1337)[0])


def test_different_classifiers_merge_the_encoder_only(models, tmp_path):
    out = tmp_path / "merged"
    made = report(tmp_path, "merge", models / "vuln_hf", models / "commit_hf", "--base", models / "base",
                  "-o", out)
    assert made["head"]["status"] == "none" and made["head"]["num_labels"] is None
    assert "2 classes" in made["head"]["reason"] and "3 classes" in made["head"]["reason"]
    assert made["can_evaluate"] is False
    assert not any("classifier" in n for n in tensors(out))
    left = [s["name"] for s in made["tensors"]["skipped"]]
    assert left.count("classifier.out_proj.weight") == 2
    # Such a model has no scores of its own, but can borrow a classifier.
    assert "--head-from" in error("evaluate", out, "--test-file", models / "single.csv")
    scored = report(tmp_path, "evaluate", out, "--head-from", models / "vuln_hf", "--test-file",
                    models / "single.csv")
    assert scored["head"] == f"from:{models / 'vuln_hf'}"


def test_a_base_with_a_classifier_keeps_it_if_the_others_differ(models, tmp_path):
    out = tmp_path / "merged"
    made = report(tmp_path, "merge", models / "vuln_hf", models / "commit_hf", "--base", models / "vuln_hf_b",
                  "-o", out)
    assert made["head"]["status"] == "from_base" and made["head"]["num_labels"] == 2 and made["can_evaluate"]
    base, merged = tensors(models / "vuln_hf_b"), tensors(out)
    assert sorted(merged) == sorted(base)
    kept = [n for n in merged if torch.equal(merged[n], base[n])]
    assert kept == [n for n in merged if n.startswith("classifier.")] and len(kept) == 4


def test_one_class_or_several_labels_per_example(models, tmp_path):
    """Two outputs can also stand for two labels that an example may have at the same time. Such classifiers were merged
    with others without a word, and `inspect` found nothing."""
    for name in "one", "two":
        shutil.copytree(models / ("vuln_hf" if name == "one" else "vuln_hf_b"), tmp_path / name)
        edit_json(tmp_path / name / "config.json", problem_type="multi_label_classification")
    pair = (models / "vuln_hf_b", tmp_path / "one", "--base", models / "base")
    made = report(tmp_path, "merge", *pair, "-o", tmp_path / "mixed")
    why = (f"{models / 'vuln_hf_b'} chooses one class for each example, but {tmp_path / 'one'} does not: its config.json "
           'says "problem_type": "multi_label_classification"')
    assert made["head"]["status"] == "none" and why in made["head"]["reason"]
    assert any(why in reason for reason in report(tmp_path, "inspect", *pair)["reasons"])
    assert report(tmp_path, "merge", tmp_path / "one", tmp_path / "two", "--base", models / "base",
                  "-o", tmp_path / "alike")["head"]["status"] == "merged"


@pytest.mark.parametrize("other, reason", [("commit_hf", "3 classes"), ("clone_a", "separate file"),
                                           ("base", "no trained classifier")])
def test_include_heads_refuses_classifiers_that_do_not_match(models, tmp_path, other, reason):
    message = error("merge", models / "vuln_hf", models / other, "--base", models / "base", "--include-heads",
                    "-o", tmp_path / "merged")
    assert reason in message and "--include-heads" in message


def test_the_hint_names_a_model_that_can_lend_a_classifier(models, tmp_path):
    """It named the first model, also if that one was a bare encoder. The model card advised to borrow the classifier of one
    of the models, also if none of them had one."""
    base, card = ("--base", models / "base", "-o", tmp_path / "merged"), tmp_path / "merged" / "README.md"
    text = run("merge", models / "base", models / "vuln_hf", *base)
    assert f"--head-from {models / 'vuln_hf'} " in text
    command = "\n\n    mergese evaluate <this folder> --head-from <fine-tuned model> --test-file <your data.csv>\n\n"
    assert f"\n\nTo test it, borrow the classifier of vuln_hf:{command}" in card.read_text()
    run("merge", models / "base", models / "vuln_hf", models / "clone_a", *base)
    assert f"\n\nTo test it, borrow the classifier of vuln_hf or clone_a:{command}" in card.read_text()
    run("merge", models / "vuln_hf", models / "clone_a", *base)
    assert f"\n\nTo test it, borrow the classifier of one of the fine-tuned models:{command}" in card.read_text()
    text = run("merge", models / "base", models / "base", *base)
    advice = ("None of the models has a trained classifier that MergeSE can use, so the result cannot be tested yet. Train "
              "one on top of it, or use --head-from with a fine-tuned model of the same architecture")
    assert f"{advice}.\n" in text and f"\n\n{advice}:{command}" in card.read_text() and "borrow" not in card.read_text()
    # One that does not choose a class per row can be merged, but not scored.
    shutil.copytree(models / "vuln_hf", tmp_path / "several")
    edit_json(tmp_path / "several" / "config.json", problem_type="multi_label_classification")
    text = run("merge", tmp_path / "several", models / "clone_a", *base)
    assert f"--head-from {models / 'clone_a'} " in text
    assert f"\n\nTo test it, borrow the classifier of clone_a:{command}" in card.read_text()
    assert f"{advice}.\n" in run("merge", tmp_path / "several", models / "base", *base) and "borrow" not in card.read_text()
    reason, = (r for r in report(tmp_path, "inspect", tmp_path / "several", models / "base", *base[:2])["reasons"]
               if "cannot be merged" in r)
    assert reason.endswith("The result has no classifier, so it cannot be scored by itself.")
    # The copy of an encoder does not come from any fine-tuned models.
    run("export", models / "base", "-o", tmp_path / "copy")
    assert (f"\n\nTo test it, borrow the classifier of a fine-tuned model of the same architecture:{command}"
            in (tmp_path / "copy" / "README.md").read_text())
    # A model with a classifier needs no other.
    run("merge", models / "clone_a", models / "clone_b", *base)
    run("export", models / "clone_a", "-o", tmp_path / "detector")
    for text in card.read_text(), (tmp_path / "detector" / "README.md").read_text():
        assert "## How to load it" in text and "borrow" not in text and "--head-from" not in text


def test_encoder_only_leaves_the_classifiers_out(models, tmp_path, plain):
    made = report(tmp_path, "merge", models / "clone_a", models / "clone_b", "--base", models / "base",
                  "--encoder-only", "-o", tmp_path / "merged")
    assert made["head"]["status"] == "none" and "--encoder-only" in made["head"]["reason"]
    assert_same(tensors(tmp_path / "merged"), {n: t for n, t in tensors(plain).items()
                                               if "classifier" not in n})


def test_a_base_with_a_classifier_gives_a_real_difference(models, tmp_path):
    """The classifiers' own values stand in for task vectors only if the base has nothing to compare with."""
    out = tmp_path / "merged"
    run("merge", models / "vuln_hf_b", models / "vuln_hf_b", "--base", models / "vuln_hf",
        "--trim-percentile", 50, "-o", out)
    base, tuned, merged = (tensors(p) for p in (models / "vuln_hf", models / "vuln_hf_b", out))
    name = "classifier.dense.weight"
    change = tuned[name] - base[name]
    wanted, _ = ties_merge({name: base[name]}, [{name: change}] * 2, [1, 1], 50)
    assert torch.equal(merged[name], wanted[name])
    assert not torch.allclose(merged[name], ties_merge({name: torch.zeros_like(change)},
                                                       [{name: tuned[name]}] * 2, [1, 1], 50)[0][name])


def test_each_classifier_is_compared_with_that_of_its_own_base(models, tmp_path):
    """Two models that learned the same, one of them from a base that is somewhere else entirely."""
    def move(name, t):
        return name, t + 0.25
    other = rewrite(models / "vuln_hf", tmp_path / "other", move)
    moved = rewrite(models / "vuln_hf_b", tmp_path / "moved", move)
    made = report(tmp_path, "merge", models / "vuln_hf_b", moved, "--base", models / "vuln_hf", "--source-base", "-",
                  "--source-base", other, "--method", "average", "-o", tmp_path / "merged")
    assert made["head"]["status"] == "merged"
    wanted, merged = tensors(models / "vuln_hf_b"), tensors(tmp_path / "merged")
    assert all(torch.allclose(merged[n], wanted[n], atol=1e-5) for n in wanted)


def test_classifiers_of_which_only_some_have_an_origin(models, tmp_path):
    """One came from a fine-tuned model, the other from a bare encoder. Only their own values can be compared."""
    run("merge", models / "vuln_hf_b", models / "vuln_hf", "--base", models / "vuln_hf", "--source-base", "-",
        "--source-base", models / "base", "--method", "average", "-o", tmp_path / "merged")
    a, b, merged = (tensors(p) for p in (models / "vuln_hf_b", models / "vuln_hf", tmp_path / "merged"))
    for name in ("classifier.dense.weight", "classifier.out_proj.bias"):
        assert torch.allclose(merged[name], (a[name] + b[name]) / 2, atol=1e-6), name


@pytest.mark.parametrize("pair", [("vuln_hf", "vuln_hf_b"), ("clone_a", "clone_b")], ids=["inside", "separate file"])
@pytest.mark.parametrize("a, b, conflict", [
    (("safe", "vulnerable"), ("vulnerable", "safe"), 'a calls class 0 "safe", b calls it "vulnerable"'),
    (("safe", "vulnerable"), ("Safe", "vulnerable "), None), (("not_clone", "clone"), ("Not-Clone", "Clone"), None),
    (("LABEL_0", "LABEL_1"), ("1", "0"), 'a calls class 0 "0", b calls it "1"'),      # see the test of evaluate
    (("LABEL_0", "LABEL_1"), ("1.0", "0.0"), 'a calls class 0 "0", b calls it "1.0"'),
    (("LABEL_0", "LABEL_1"), ("True", "False"), 'a calls class 0 "0", b calls it "True"'),
    (("0.0", "1.0"), ("true", "false"), 'a calls class 0 "0.0", b calls it "true"'),
    (("True", "False"), ("1", "0"), None), (("1.0", "0.0"), ("TRUE", "FALSE"), None),
    (("True", "False"), ("vulnerable", "safe"), 'a calls class 0 "True", b calls it "vulnerable"'),
    # Nothing says which of the two words means True. A script that sorts its labels makes clone class 0.
    (("False", "True"), ("clone", "not_clone"), 'a calls class 0 "False", b calls it "clone"'),
    (("False", "True"), ("safe", "vulnerable"), 'a calls class 0 "False", b calls it "safe"'),
    (("vulnerable", "safe"), ("0.0", "1.0"), 'a calls class 0 "vulnerable", b calls it "0.0"'),
    (("True", "unknown"), ("False", "True"), 'a calls class 0 "True", b calls it "False"'),
    (("0", "1"), ("1", "0"), 'a calls class 0 "0", b calls it "1"'),
    (("0", "1"), ("True", "False"), 'a calls class 0 "0", b calls it "True"'),
    (("LABEL_0", "LABEL_1"), ("0", "1"), None), (("0", "1"), ("safe", "vulnerable"), None),
    (("79", "89"), ("0", "1"), None), (("0", "1"), ("0.0", "1.0"), None),
    (("False", "True"), ("0.0", "1.0"), None), (("LABEL_0", "LABEL_1"), ("False", "True"), None),
    (("LABEL_0", "LABEL_1"), ("True", "unknown"), None),
    (("list", "List"), ("List", "list"), 'a calls class 0 "list", b calls it "List"'),
    (("list", "List"), ("list", "List"), None), (("other", "other"), ("other", "other"), None),
])
def test_class_names_that_disagree_are_warned_about(models, tmp_path, monkeypatch, pair, a, b, conflict):
    """Models with a separate classifier file were not asked for the names of their classes."""
    monkeypatch.chdir(tmp_path)
    for name, model, classes in (("a", pair[0], a), ("b", pair[1], b)):
        shutil.copytree(models / model, name)
        edit_json(Path(name, "config.json"), id2label=dict(enumerate(classes)),
                  label2id={c: i for i, c in enumerate(classes)})
    made = report(tmp_path, "merge", "a", "b", "--base", models / "base", "-o", "out")
    assert [conflict in w for w in made["warnings"]] == ([True] if conflict else [])
    checked = report(tmp_path, "inspect", "a", "b", "--base", models / "base")
    assert checked["verdict"] == ("RISKY" if conflict else "COMPATIBLE")


@pytest.mark.parametrize("pair", [("vuln_hf", "vuln_hf_b"), ("clone_a", "clone_b")], ids=["inside", "separate file"])
@pytest.mark.parametrize("a, b, merged", [("", "safe vulnerable", "safe vulnerable"), ("0 1", "safe vulnerable", "safe vulnerable"),
                                          ("", "0 1", "0 1"), ("safe vulnerable", "0 1", "safe vulnerable")])
def test_the_merged_model_knows_the_names_of_its_classes(models, tmp_path, pair, a, b, merged):
    """Also if only the second model has them, or if the first one only has numbers for names."""
    def about(names):
        return {"id2label": {str(i): n for i, n in enumerate(names)}, "label2id": {n: i for i, n in enumerate(names)}}
    for folder, model, names in ((tmp_path / "a", pair[0], a), (tmp_path / "b", pair[1], b)):
        shutil.copytree(models / model, folder)
        edit_json(folder / "config.json", **about(names.split() or ["LABEL_0", "LABEL_1"]))
    run("merge", tmp_path / "a", tmp_path / "b", "--base", models / "base", "-o", tmp_path / "merged")
    config = json.loads((tmp_path / "merged" / "config.json").read_text())
    assert {k: config[k] for k in ("id2label", "label2id")} == about(merged.split())


# ---------------------------------------------------------------------------
# One set of names for all checkpoints
# ---------------------------------------------------------------------------

def gamma(name, t):
    return name.replace("LayerNorm.weight", "LayerNorm.gamma").replace("LayerNorm.bias", "LayerNorm.beta"), t


def roberta(name, t):
    return f"roberta.{name}", t


def module(name, t):
    return f"module.{name}", t


@pytest.mark.parametrize("base, tuned, form", [
    (None, gamma, "safetensors"), (gamma, None, "safetensors"), (roberta, None, "safetensors"),
    (None, roberta, "safetensors"), (roberta, module, "safetensors"), (gamma, gamma, "safetensors"),
    (None, None, "sharded"), (None, None, "bin"), (None, None, "old bin"),
], ids=lambda v: getattr(v, "__name__", str(v)))
def test_names_and_files_do_not_change_the_result(models, tmp_path, plain, base, tuned, form):
    """LayerNorms stored as gamma and beta kept the base's values without a word, and a base saved
    with a `roberta.` prefix (such as microsoft/graphcodebert-base) could not be merged at all."""
    same = lambda name, t: (name, t)        # noqa: E731
    b = rewrite(models / "base", tmp_path / "base", base or same, form)
    a1 = rewrite(models / "clone_a", tmp_path / "a", tuned or same, form)
    if form == "old bin":
        try:
            torch.load(b / "pytorch_model.bin", weights_only=True)
        except Exception:
            pytest.skip("PyTorch 2.16 no longer opens these files")
    out = tmp_path / "merged"
    run("merge", a1, models / "clone_b", "--base", b, "-o", out)
    assert_same(tensors(out), tensors(plain))


def test_what_is_left_out_is_listed_with_a_reason(models, tmp_path, plain):
    """microsoft/graphcodebert-base comes with a language-model head and without a pooler."""
    base = rewrite(models / "base", tmp_path / "base", roberta)
    from safetensors.torch import load_file, save_file
    weights = {n: t for n, t in load_file(base / "model.safetensors").items() if "pooler" not in n}
    save_file({**weights, "lm_head.dense.weight": torch.ones(48, 48), "odd.thing": torch.ones(3),
               "roberta.embeddings.position_ids": torch.arange(66)[None]}, base / "model.safetensors",
              metadata={"format": "pt"})
    made = report(tmp_path, "merge", models / "clone_a", models / "clone_b", "--base", base, "-o",
                  tmp_path / "out")
    reasons = {s["name"]: s["reason"] for s in made["tensors"]["skipped"]}
    assert "language-model head" in reasons["lm_head.dense.weight"]
    assert "not a tensor that MergeSE knows" in reasons["odd.thing"]
    assert "counter" in reasons["roberta.embeddings.position_ids"]
    assert "has no such tensor" in reasons["pooler.dense.weight"]
    assert_same(tensors(tmp_path / "out"), {n: t for n, t in tensors(plain).items() if "pooler" not in n})


def test_a_tensor_that_no_classifier_reads_is_listed_without_a_warning(models, tmp_path):
    """microsoft/graphcodebert-base has no pooler, and RoBERTa classifiers do not use one."""
    from safetensors.torch import load_file, save_file
    own = tmp_path / "own-base"
    shutil.copytree(models / "base", own)
    weights = {n: t for n, t in load_file(own / "model.safetensors").items() if "pooler" not in n}
    save_file(weights, own / "model.safetensors", metadata={"format": "pt"})
    made = report(tmp_path, "merge", models / "clone_a", models / "clone_b", "--base", models / "base",
                  "--source-base", own, "--source-base", "-", "-o", tmp_path / "merged")
    assert [s["name"] for s in made["tensors"]["skipped"]] == ["pooler.dense.bias", "pooler.dense.weight"]
    assert made["warnings"] == []


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", METHODS)
def test_only_the_ratios_of_weights_matter(models, tmp_path, method):
    """TIES multiplied by the weights without dividing by them: 0.5,0.5 gave half the update of 1,1."""
    results = []
    for i, weights in enumerate(("1,1", "0.5,0.5", "1e308,1e308", "2,1", "0.5,0.25")):
        run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "--weights", weights,
            "-o", tmp_path / str(i), *METHODS[method])
        results.append(tensors(tmp_path / str(i)))
    assert_same(results[0], results[1])
    assert_same(results[0], results[2])
    assert_same(results[3], results[4])
    assert any(not torch.equal(results[0][n], results[3][n]) for n in results[0])


SETTINGS = {        # of each method, in the order in which its function takes them, with values that are not the usual ones
    "ties": (ties_merge, {"trim_percentile": 60.0}),
    "dare-ties": (dare_ties_merge, {"trim_percentile": 90.0, "drop_rate": 0.6, "seed": 7}),
    "average": (average_merge, {}),
    "wudi": (wudi_merge, {"wudi_steps": 3, "wudi_lr": 0.001}),
    "pcb": (pcb_merge, {"pcb_ratio": 0.4, "pcb_lambda": 1.5, "pcb_scope": "tensor"}),
}


def test_the_tests_know_every_method():
    """A method that is missing in one of their tables would get fewer tests, and nobody would notice."""
    known = {name: {*method.settings} - {"device"} for name, method in mergese._METHODS.items() if method.merge}
    assert {name: {*settings} for name, (_, settings) in SETTINGS.items()} == known, "SETTINGS"
    for file in ("test_engine_merge.py", "e2e/test_cli_merge.py", "e2e/test_merge_functions.py"):
        text = (Path(__file__).parent / file).read_text(encoding="utf-8")
        table, = re.findall(r"^METHODS = \{.*?\}$", text, re.S | re.M)
        assert [name for name in known if f'"{name}": ' not in table] == [], f"METHODS in tests/{file}"


@pytest.mark.parametrize("method", SETTINGS)
def test_every_setting_reaches_the_method(models, tmp_path, method):
    """An option that is read and then forgotten gives a good model, only not the one that was asked for."""
    function, settings = SETTINGS[method]
    models_ab = (models / "clone_a", models / "clone_b")
    options = [str(x) for name, value in settings.items() for x in ("--" + name.replace("_", "-"), value)]
    run("merge", *models_ab, "--base", models / "base", "--method", method, "--weights", "3,1", *options, "-o", tmp_path / "out")
    base, a, b = (tensors(m) for m in (models / "base", *models_ab))
    names = sorted(base)

    def directly(**settings):
        return function({n: base[n] for n in names}, [{n: m[n] - base[n] for n in names} for m in (a, b)], [3, 1],
                        *settings.values(), *["cpu"] * ("device" in mergese._METHODS[method].settings))[0]
    merged, wanted = tensors(tmp_path / "out"), directly(**settings)
    for n in names:
        assert torch.allclose(merged[n], wanted[n], atol=1e-6), n
    for name in settings:
        other = directly(**{**settings, name: mergese._DEFAULTS[name]})
        assert any(not torch.allclose(other[n], wanted[n], atol=1e-6) for n in names), f"{name} makes no difference"
    if method == "average":
        for n in ("classifier.weight", "classifier.bias"):
            assert torch.allclose(merged[n], (3 * a[n] + b[n]) / 4, atol=1e-6)


def test_ties_is_the_weighted_average_of_the_models_that_agree():
    base = {"w": torch.zeros(4)}
    changes = [{"w": torch.tensor([1.0, 4.0, 1.0, 1.0])}, {"w": torch.tensor([4.0, -1.0, 0.0, -2.0])}]
    merged, _ = ties_merge(base, changes, [3.0, 1.0], trim_percentile=0)
    # both agree: (3*1 + 1*4) / 4; the first wins the second and is alone in the third
    # the last one: 3*1 beats 1*2, although 2 is the larger change
    assert merged["w"].tolist() == pytest.approx([7 / 4, 4.0, 1.0, 1.0])


@pytest.mark.parametrize("weights, reason", [("0,0", "all 0"), ("-1,2", "negative"), ("inf,1", "finite"),
                                             ("1", "2 models"), ("a,b", "numbers")])
def test_weights_that_cannot_work_are_refused(models, tmp_path, weights, reason):
    assert reason in error("merge", models / "clone_a", models / "clone_b", "--base", models / "base",
                           f"--weights={weights}", "-o", tmp_path / "merged")
    assert not (tmp_path / "merged").exists()


@pytest.mark.parametrize("given, meant", [("clone_a clone_b --weights 0.7 0.3", "0.7,0.3"),
                                          ("clone_a clone_b --weights 0.7, 0.3", "0.7,0.3"),
                                          ("clone_a clone_b clone_a --weights 1 1 .5", "1,1,.5"),
                                          ("--weights 2 1 clone_a clone_b", "2,1")])
def test_weights_with_spaces_between_them(models, tmp_path, monkeypatch, given, meant):
    """Other commands take lists like this. The answer was that there are three models, but only one weight."""
    monkeypatch.chdir(models)
    said = error("merge", *given.split(), "--base", "base", "-o", tmp_path / "merged")
    assert "The weights have spaces between them" in said and f"Use commas: --weights {meant}" in said


def test_a_model_can_have_a_number_as_its_name(models, tmp_path, monkeypatch):
    """Like the folder of a run or an epoch."""
    monkeypatch.chdir(tmp_path)
    assert "There is no folder 1 here" in error("merge", "1", "2", "--base", models / "base", "-o", "merged")
    for name in ("1", "2"):
        shutil.copytree(models / "clone_a", name)
    assert "Merge complete" in run("merge", "1", "2", "--base", models / "base", "--weights", "0.7,0.3", "-o", "merged")
    said = error("merge", "1", "2", "--base", models / "base", "--weights", "0.7", "0.3", "-o", "merged")
    assert "so these were taken for models: 0.3." in said and "Use commas: --weights 0.7,0.3" in said


@pytest.mark.parametrize("given, missing", [("1 2 --weights 0.7,0.3", 1), ("clone_a clone_b 3 --weights 0.2,0.3,0.5", 3)])
def test_a_missing_model_with_a_number_as_its_name(models, tmp_path, monkeypatch, given, missing):
    """There is a weight for each model, so none of them is one. But the answer was about spaces between the weights."""
    monkeypatch.chdir(models)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)       # nobody asks the Hub for "1"
    said = error("merge", *given.split(), "--base", "base", "-o", tmp_path / "merged")
    assert f"There is no folder {missing} here" in said and "spaces" not in said


@pytest.mark.parametrize("place", [0, 2], ids=["first", "last"])
@pytest.mark.parametrize("method", METHODS)
def test_a_model_with_the_weight_0_is_left_out(models, tmp_path, monkeypatch, method, place):
    """With PCB, it had a say in which changes of the others survive. With every method, it counted when MergeSE decided
    whether the classifiers can be merged. The one of commit_hf has another number of classes."""
    monkeypatch.chdir(models)
    two, three, options = ["vuln_hf", "vuln_hf_b"], ["vuln_hf", "vuln_hf_b"], ("--base", "base", *METHODS[method])
    three.insert(place, "commit_hf")
    weights = ",".join("0" if name == "commit_hf" else "1" for name in three)
    alone = report(tmp_path, "merge", *two, *options, "-o", tmp_path / "two")
    made = report(tmp_path, "merge", *three, "--weights", weights, *options, "-o", tmp_path / "three")
    assert_same(tensors(tmp_path / "three"), tensors(tmp_path / "two"))
    assert all(made[key] == alone[key] for key in ("head", "warnings", "tensors", "stats"))
    assert made["head"]["status"] == "merged"
    # The report says what was asked for.
    assert [(m["model"], m["weight"], m["has_head"]) for m in made["models"]] == [
        (name, 0.0, None) if name == "commit_hf" else (name, 1.0, True) for name in three]


def test_what_is_said_about_a_model_with_the_weight_0(models, tmp_path, monkeypatch):
    monkeypatch.chdir(models)
    args = ("merge", "vuln_hf", "commit_hf", "vuln_hf_b", "--base", "base", "--weights", "2,0,1")
    assert run(*args, "-o", tmp_path / "merged").startswith("Left out, because its weight is 0: commit_hf.\n")
    card = (tmp_path / "merged" / "README.md").read_text()
    assert "# vuln_hf + vuln_hf_b\n\nMade from 2 fine-tuned models with" in card and "| commit_hf |" not in card
    assert " ".join(again(card)).startswith("mergese merge vuln_hf commit_hf vuln_hf_b --base base ")
    run(*again(card)[1:-1], tmp_path / "again")
    assert_same(tensors(tmp_path / "again"), tensors(tmp_path / "merged"))
    # It is not even opened, but it is an input all the same.
    assert "one of the input models" in error("merge", "vuln_hf", "vuln_hf_b", tmp_path / "merged", "--base", "base",
                                              "--weights", "1,1,0", "-o", tmp_path / "merged")


def test_the_card_says_if_a_name_in_its_command_stands_for_a_folder(models, tmp_path):
    """The command also names a model with the weight 0, and nobody finds a folder on the Hub."""
    a, b, base = (shutil.copytree(models / name, tmp_path / "hub" / f"models--lab--{name}" / "snapshots" / "0123abc")
                  for name in ("clone_a", "clone_b", "base"))
    for more, folders in ((), False), ((models / "commit_hf", "--weights", "1,1,0"), True):
        run("merge", a, b, *more, "--base", base, "-o", tmp_path / "merged")
        card = (tmp_path / "merged" / "README.md").read_text()
        assert again(card)[:4] == ["mergese", "merge", "lab/clone_a", "lab/clone_b"]
        assert ("Names that are not on the Hugging Face Hub stand for folders." in card) == folders


@pytest.mark.parametrize("method", METHODS)
def test_all_weights_but_one_can_be_0(models, tmp_path, method):
    """Somebody tries out all weights from 1,0 to 0,1."""
    made = report(tmp_path, "merge", models / "clone_a", models / "commit_hf", "--base", models / "base",
                  "--weights", "1,0", *METHODS[method], "-o", tmp_path / "merged")
    assert made["warnings"] == [] and made["head"]["status"] == "merged"
    assert f1(tmp_path, tmp_path / "merged", models / "pairs.csv") > 0.95
    if method == "average":
        alone, merged = tensors(models / "clone_a"), tensors(tmp_path / "merged")
        assert all(torch.allclose(merged[n], alone[n], atol=1e-6) for n in alone)
    assert "# clone_a\n\nMade from 1 fine-tuned model with" in (tmp_path / "merged" / "README.md").read_text()


@pytest.mark.parametrize("weights", [[3, 1], "3,1", torch.tensor([3, 1])], ids=["a list", "like the option", "a tensor"])
def test_python_takes_weights_as_numbers_or_like_the_option(models, tmp_path, weights):
    made = mergese.merge_checkpoints([models / "clone_a", models / "clone_b"], models / "base", tmp_path / "merged", weights=weights)
    assert [m["weight"] for m in made["models"]] == [3.0, 1.0]


# ---------------------------------------------------------------------------
# Models with different bases and tokenizers
# ---------------------------------------------------------------------------

@pytest.fixture
def cross_base(models, tmp_path):
    """clone_b as if it had been fine-tuned from another base: both are moved by the same amount."""
    def move(name, t):
        return name, t + 0.25
    rewrite(models / "base", tmp_path / "other-base", move)
    moved = rewrite(models / "clone_b", tmp_path / "moved", move)
    edit_json(moved / "best_metrics.json", model_name="somebody/other-base")
    return tmp_path


def test_each_model_is_compared_with_its_own_base(models, plain, cross_base):
    """All task vectors were taken against one base, so the difference between two bases was merged, too."""
    args = ("merge", models / "clone_a", cross_base / "moved", "--base", models / "base", "--method",
            "average")
    run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "--method", "average",
        "-o", cross_base / "wanted")
    made = report(cross_base, *args, "--source-base", "-", "--source-base", cross_base / "other-base",
                  "-o", cross_base / "right")
    wanted, right = tensors(cross_base / "wanted"), tensors(cross_base / "right")
    for name in wanted:
        assert torch.allclose(right[name], wanted[name], atol=1e-5), name
    assert [m["source_base"] for m in made["models"]] == [str(models / "base"),
                                                          str(cross_base / "other-base")]
    assert made["warnings"] == []

    # Without the option the result is off by half the distance between the bases, and there is a warning.
    wrong = report(cross_base, *args, "-o", cross_base / "wrong")
    off = tensors(cross_base / "wrong")["pooler.dense.bias"] - wanted["pooler.dense.bias"]
    assert off.mean() > 0.1
    assert any("--source-base - --source-base somebody/other-base" in w for w in wrong["warnings"])


def test_all_models_come_from_one_other_base(models, tmp_path, monkeypatch):
    """The advice was to name it once for each model as --source-base. That moves what they learned to a base that none
    of them has seen."""
    monkeypatch.chdir(tmp_path)
    for name in ("clone_a", "clone_b"):
        shutil.copytree(models / name, name)
        edit_json(Path(name, "best_metrics.json"), model_name="somebody/right-base")
    shutil.copytree(models / "base", "right-base")
    shutil.copytree(models / "base", "wrong")
    options = ("merge", "clone_a", "clone_b", "-o", "merged", "--base")
    warning, = report(tmp_path, *options, "wrong")["warnings"]
    assert "If wrong is not that model, use somebody/right-base as --base" in warning and "--source-base" not in warning
    assert report(tmp_path, *options, "right-base")["warnings"] == []
    # This base has another name, but it is the same model.
    assert report(tmp_path, *options, "wrong", *("--source-base", "right-base") * 2)["warnings"] == []


def test_a_wrong_base_shows_in_the_weights(models, cross_base):
    """Since version 4.50, transformers does not write into config.json what a model was made from. Then `inspect` called two
    detectors from different bases COMPATIBLE, and their merge took nearly every pair for a clone, without a warning."""
    base, other = models / "base", cross_base / "other-base"
    far = [rewrite(models / name, cross_base / f"far_{name[-1]}", lambda n, t: (n, t + 0.25)) for name in ("clone_a", "clone_b")]
    near = rewrite(models / "clone_a", cross_base / "near", lambda n, t: (n, t))
    for model in (*far, near):
        (model / "best_metrics.json").unlink(missing_ok=True)

    def away(model, start):
        """Only the encoders count, without the vectors of the words: see test_what_counts_as_another_base."""
        names = sorted(n for n in tensors(start) if not n.startswith(("classifier.", "embeddings.word_embeddings.")))
        now, before = (torch.cat([tensors(m)[n].flatten() for n in names]) for m in (model, start))
        return f"{(now - before).norm() / before.norm():.0%}"

    def said(*args):
        seen = report(cross_base, "inspect", *args)
        reasons = seen["reasons"] if seen["verdict"] == "RISKY" else []
        if "--base" in args:
            assert report(cross_base, "merge", *args, "-o", cross_base / "merged")["warnings"] == reasons
        return reasons

    why, what_to_do = "Fine-tuning rarely changes a model so much, so", (
        "The difference between the two then gets merged, too. Name the right base with --source-base, or with --base if all "
        "models come from it. A few models differ as much because they were trained for very long: ignore this only if you "
        "know that the base is right.")
    assert said(models / "clone_a", far[1], "--base", base) == [
        f"{far[1]} differs by {away(far[1], base)} from {base}. {why} it probably comes from another base. {what_to_do}"]
    assert said(*far, "--base", base) == [
        f"{far[0]} differs by {away(far[0], base)} from {base}, {far[1]} differs by {away(far[1], base)} from {base}. "
        f"{why} they probably come from another base. {what_to_do}"]
    # What two trainings changed adds up, so this says less.
    assert said(models / "clone_a", far[1]) == [
        f"{far[1]} differs by {away(far[1], models / 'clone_a')} from {models / 'clone_a'}. Either they come from different "
        "bases, or they were trained for long. To find out, name the base with --base. Then each model is compared with it."]
    # If the files of both say where they come from, that is enough.
    for model in (near, far[1]):
        edit_json(model / "best_metrics.json", model_name="somebody/base")
        assert bool(said(near, far[1])) == (model == near)
    (far[1] / "best_metrics.json").unlink()
    # The advice helps.
    assert said(*far, "--base", other) == said(models / "clone_a", far[1], "--base", base, "--source-base", "-", "--source-base", other) == []
    # So does a wrong base of its own, and what the files say is enough.
    assert f"{far[1]} differs by" in " ".join(said(models / "clone_a", far[1], "--base", other, *("--source-base", base) * 2))
    reason, = said(models / "clone_a", cross_base / "moved", "--base", base)
    assert "on record" in reason and "differs by" not in reason


@pytest.mark.parametrize("distance, of_words, unseen, says", [
    (0.37, 0.05, 0, False), (0.38, 0.05, 0, True), (0.37, 3.0, 0, False), (2.0, 2.0, 0, True), (2.0, 2.0, 0.005, True),
    (2.0, 2.0, 0.015, False)])
def test_what_counts_as_another_base(models, tmp_path, distance, of_words, unseen, says):
    """A model that writes text also uses the vectors of its words for that, so training changes all of them, and more than
    anything else. 13 of 103 public models made from CodeT5 or PLBART were said to come from another base for that reason.

    A very high learning rate changes a model as much. But training does not turn the vectors of words that it never sees,
    it only makes them shorter (weight decay)."""
    words = "embeddings.word_embeddings.weight"

    def train(far, of_words, kept):
        def change(name, t):
            step = torch.randn_like(t)
            changed = t + step * ((of_words if name == words else far) * t.norm() / step.norm())
            if name == words:
                changed[:kept] = t[:kept] * 0.9
            return name, changed
        return change
    torch.manual_seed(0)
    base = rewrite(models / "base", tmp_path / "base", lambda n, t: (n, torch.randn(1000, 48) if n == words else t))
    edit_json(base / "config.json", vocab_size=1000)
    near = rewrite(base, tmp_path / "near", train(0.05, 0.05, 0))
    far = rewrite(base, tmp_path / "far", train(distance, of_words, round(1000 * unseen)))
    seen = report(tmp_path, "inspect", near, far, "--base", base)
    found = [reason.split(". ")[0] for reason in seen["reasons"] if "differs by" in reason]
    assert found == [f"{far} differs by {distance:.0%} from {base}"] * says


def test_a_base_that_no_model_comes_from(models, cross_base):
    """Even if each model is compared with its own base, what it learned is then added to a model that it never saw. With
    two real clone detectors the F1 fell from 0.87 to 0.82 and from 0.95 to 0.75, without a warning. The page always says
    where each model comes from, so there it happened to everybody who picked a wrong base."""
    base, other = models / "base", cross_base / "other-base"
    third = rewrite(base, cross_base / "third", lambda name, t: (name, t - 1))
    args = (models / "clone_a", cross_base / "moved", "--base", third)

    def warnings(*own):
        found = report(cross_base, "merge", *args, *own, "-o", cross_base / "merged")["warnings"]
        checked = report(cross_base, "inspect", *args, *own)
        assert (checked["verdict"], checked["reasons"]) == ("RISKY", found) if found else checked["verdict"] == "COMPATIBLE"
        return found

    warning, = warnings("--source-base", base, "--source-base", other)
    assert f"starts from {third}, but none of the models was fine-tuned from it. They come from {base} and {other}." in warning
    assert warning.endswith(f"To avoid that, use {base} or {other} as --base.")
    args = (models / "clone_a", models / "clone_b", "--base", third)
    warning, = warnings("--source-base", base, "--source-base", base)
    assert f"They come from {base}." in warning and warning.endswith(f"use {base} as --base.")
    args = (models / "clone_a", cross_base / "moved", "--base", other)
    assert warnings("--source-base", base, "--source-base", "-") == []      # One of them does come from this base.
    args = (models / "clone_a", cross_base / "moved", "--base", base)
    assert warnings("--source-base", base, "--source-base", other) == []


def test_source_base_is_given_for_every_model_or_none(models, tmp_path):
    message = error("merge", models / "clone_a", models / "clone_b", "--base", models / "base",
                    "--source-base", models / "base", "-o", tmp_path / "merged")
    assert "2 models" in message and '"-"' in message


@pytest.mark.parametrize("file, key", [("best_metrics.json", "model_name"), ("merge_report.json", "base"),
                                       ("clone_detection_config.json", "model_name"),
                                       ("config.json", "_name_or_path")])
def test_a_recorded_base_is_found_wherever_it_is(models, tmp_path, file, key):
    shutil.copytree(models / "clone_a", tmp_path / "a")
    edit_json(tmp_path / "a" / file, **{key: "somebody/other-base"})
    text = run("merge", tmp_path / "a", models / "clone_b", "--base", models / "base", "-o",
               tmp_path / "merged")
    assert re.search(r"^Warning: .*somebody/other-base", text, re.M)


@pytest.mark.parametrize("name", ["/data/runs/checkpoint-500", "results/checkpoint-500", "myproject/checkpoint-500",
                                  "best_model", "saved_models/codebert", "./somebody/other-base"])
def test_a_folder_in_name_or_path_is_not_a_base(models, tmp_path, name):
    """transformers 4 puts the folder there that a model was last loaded from: often the model itself. The advice
    was to use it as --source-base, which cancels all that the model has learned."""
    shutil.copytree(models / "clone_a", tmp_path / "a")
    edit_json(tmp_path / "a" / "config.json", _name_or_path=name)
    args = (tmp_path / "a", models / "clone_b", "--base", models / "base")
    assert "Warning" not in run("merge", *args, "-o", tmp_path / "merged")
    assert "Verdict: COMPATIBLE" in run("inspect", *args)


def test_a_base_without_an_owner_in_its_name(models, tmp_path):
    shutil.copytree(models / "clone_a", tmp_path / "a")
    edit_json(tmp_path / "a" / "config.json", _name_or_path="roberta-base")
    said = run("merge", tmp_path / "a", models / "clone_b", "--base", models / "base", "-o", tmp_path / "merged")
    assert "from roberta-base" in said and "`--source-base roberta-base --source-base -`" in said


def test_a_model_is_not_its_own_origin(models, tmp_path):
    """A model that was loaded from the Hub, saved and uploaded again has its own id in config.json."""
    tuned = tmp_path / "hub" / "models--somebody--tuned" / "snapshots" / "0123abc"
    shutil.copytree(models / "clone_a", tuned)
    edit_json(tuned / "config.json", _name_or_path="somebody/tuned")
    text = run("merge", tuned, models / "clone_b", "--base", models / "base", "-o", tmp_path / "merged")
    assert "Warning" not in text


@pytest.mark.parametrize("origin", ["somebody/pretrained", None])
@pytest.mark.parametrize("method", ["architecture", "ties"])
def test_a_merge_that_starts_from_a_fine_tuned_model(models, tmp_path, damaged, method, origin):
    """As every layer swap does. The next merge took its base for the pre-trained model, and advised to leave out all that
    this one had learned: the F1 of a real model fell from 0.90 to 0.00."""
    detector = shutil.copytree(damaged, tmp_path / "hub" / "models--lab--detector" / "snapshots" / "0123abc")
    edit_json(detector / "config.json", _name_or_path=origin)
    options = ("--eval-data", models / "pairs.csv") if method == "architecture" else ()
    made = report(tmp_path, "merge", models / "clone_a", models / "clone_b", "--base", detector, "--method", method, *options,
                  "-o", tmp_path / "merged")
    assert made["recorded_base"] == origin
    run("export", tmp_path / "merged", "-o", tmp_path / "exported")
    for folder in (tmp_path / "merged", tmp_path / "exported"):
        assert json.loads((folder / "config.json").read_text()).get("_name_or_path") == origin
        assert mergese_models.recorded_base(folder) == origin

    def said(base):
        return report(tmp_path, "merge", tmp_path / "merged", models / "clone_b", "--base", base, "-o", tmp_path / "next")["warnings"]
    assert said(detector) == said(shutil.copytree(models / "base", tmp_path / "pretrained")) == []
    assert any(f"{tmp_path / 'merged'} from {origin}" in w for w in said(models / "base")) == bool(origin)


def test_a_layer_swap_that_does_not_say_what_its_base_was_made_from(models, tmp_path):
    """Then nothing is known, and it is better to say nothing than to name a fine-tuned model."""
    swapped = shutil.copytree(models / "clone_a", tmp_path / "swapped")
    edit_json(swapped / "merge_report.json", method="architecture", base="lab/detector")
    edit_json(swapped / "config.json", _name_or_path="lab/detector")
    assert mergese_models.recorded_base(swapped) is None
    assert report(tmp_path, "merge", swapped, models / "clone_b", "--base", models / "base", "-o", tmp_path / "merged")["warnings"] == []


def test_reports_say_which_version_of_a_model_was_used(models, tmp_path):
    """Whoever trained a model can replace it on Hugging Face at any time. Then the same command gives another result."""
    def cached(source, name, commit):
        folder = tmp_path / "hub" / f"models--{name.replace('/', '--')}" / "snapshots" / (commit * 40)
        return shutil.copytree(models / source, folder)

    a, base, own = cached("clone_a", "some-lab/clones", "a"), cached("base", "microsoft/small", "b"), cached("base", "gpt2", "c")
    b = shutil.copytree(models / "clone_b", tmp_path / "local")
    bases = ("--base", base, "--source-base", own, "--source-base", "-")
    used = {"some-lab/clones": "a" * 40, "microsoft/small": "b" * 40, "gpt2": "c" * 40}
    assert report(tmp_path, "inspect", a, b, *bases)["hub_versions"] == used
    made = report(tmp_path, "merge", a, b, *bases, "-o", tmp_path / "merged")
    assert made["hub_versions"] == used == json.loads((tmp_path / "merged" / "merge_report.json").read_text())["hub_versions"]
    card = (tmp_path / "merged" / "README.md").read_text()
    assert f"- Versions on Hugging Face: gpt2 {'c' * 40}, microsoft/small {'b' * 40}, some-lab/clones {'a' * 40}\n" in card

    bare = shutil.copytree(models / "clone_b", tmp_path / "bare", ignore=shutil.ignore_patterns("classifier_head*"))
    test = ("--test-file", models / "pairs.csv")
    assert report(tmp_path, "evaluate", bare, "--head-from", a, *test)["hub_versions"] == {"some-lab/clones": "a" * 40}
    assert report(tmp_path, "export", a, "-o", tmp_path / "exported")["hub_versions"] == {"some-lab/clones": "a" * 40}

    made = report(tmp_path, "merge", b, models / "clone_a", "--base", models / "base", "-o", tmp_path / "own")
    assert made["hub_versions"] == {} and "Versions" not in (tmp_path / "own" / "README.md").read_text()
    assert report(tmp_path, "evaluate", b, *test)["hub_versions"] == {}


@pytest.mark.parametrize("name", ["clone_a", "vuln_hf"])
@pytest.mark.parametrize("options", [(), ("--encoder-only",)], ids=["", "encoder only"])
def test_a_model_as_its_own_source_base_is_refused(models, tmp_path, name, options):
    """Nothing of it would be left in the merge, and the only sign was a warning."""
    shutil.copytree(models / name, tmp_path / "again")
    message = error("merge", models / name, models / f"{name[:-2] if name == 'clone_a' else name}_b", "--base", models / "base",
                    "--source-base", tmp_path / "again", "--source-base", "-", "-o", tmp_path / "merged", *options)
    assert str(models / name) in message and "identical to its own base" in message and "--source-base" in message
    assert not (tmp_path / "merged").exists()


def test_another_tokenizer_is_warned_about(models, tmp_path):
    """The models' tokenizers were never opened, so this warning could not appear."""
    shutil.copytree(models / "clone_a", tmp_path / "a")
    text = (tmp_path / "a" / "tokenizer.json").read_text()
    (tmp_path / "a" / "tokenizer.json").write_text(text.replace('"eval"', '"evaluate"'))
    out = run("merge", tmp_path / "a", models / "clone_b", "--base", models / "base", "-o",
              tmp_path / "merged")
    assert re.search(r"^Warning: .*tmp.*/a: not the same tokenizer", out, re.M)
    assert (tmp_path / "merged" / "tokenizer.json").read_bytes() == (models / "base" / "tokenizer.json").read_bytes()


def test_the_settings_of_the_vocabulary_come_from_the_base(models, tmp_path):
    """So do the tokenizer and the word embeddings. With the padding token of a fine-tuned model in config.json, say,
    RoBERTa counts its positions from another place, and the scores change without an error."""
    settings = {"vocab_size": 43, "max_position_embeddings": 67, "type_vocab_size": 2, "pad_token_id": 2, "bos_token_id": 3,
                "eos_token_id": 4, "sep_token_id": 4, "cls_token_id": 3, "mask_token_id": 42}
    pair = [rewrite(models / name, tmp_path / name, lambda n, t: (
        n, torch.cat([t, t[:1]]) if n.endswith("embeddings.weight") else t)) for name in ("vuln_hf", "vuln_hf_b")]
    for folder in pair:
        edit_json(folder / "config.json", **settings, classifier_dropout=0.3)
    run("merge", *pair, "--base", models / "base", "-o", tmp_path / "merged")
    base, merged = (json.loads((m / "config.json").read_text()) for m in (models / "base", tmp_path / "merged"))
    assert {k: merged.get(k) for k in settings} == {k: base.get(k) for k in settings}
    assert merged["classifier_dropout"] == 0.3, "the classifier is that of the fine-tuned models"


# ---------------------------------------------------------------------------
# What must not be merged
# ---------------------------------------------------------------------------

def test_models_that_do_not_fit_are_refused(models, tmp_path):
    """Four attention heads in one model and two in the other: the shapes agree, the meaning does not."""
    shutil.copytree(models / "clone_a", tmp_path / "a")
    edit_json(tmp_path / "a" / "config.json", num_attention_heads=2)
    assert "attention heads" in error("merge", tmp_path / "a", models / "clone_b", "--base", models / "base",
                                      "-o", tmp_path / "merged")


@pytest.mark.parametrize("method", METHODS)
def test_a_broken_model_does_not_spread(models, tmp_path, method):
    """One NaN used to be merged into the result without a word."""
    def broken(name, t):
        if name == "encoder.layer.1.output.dense.weight":
            t[3, 3] = float("nan")
        return name, t
    rewrite(models / "clone_a", tmp_path / "a", broken)
    message = error("merge", tmp_path / "a", models / "clone_b", "--base", models / "base", "-o",
                    tmp_path / "merged", *METHODS[method])
    assert "encoder.layer.1.output.dense.weight" in message and "not numbers" in message
    assert not (tmp_path / "merged").exists()


def test_a_broken_base_is_named(models, tmp_path):
    """The message was about the fine-tuned model "or its base", which leaves the search to the reader."""
    bad = rewrite(models / "base", tmp_path / "bad", lambda name, t: (name, t * float("nan")))
    message = error("merge", models / "clone_a", models / "clone_b", "--base", bad, "-o", tmp_path / "out")
    assert f"in {bad}," in message and "clone" not in message


@pytest.mark.parametrize("part, options", [
    ("encoder.layer.1.output.dense.weight", ["--source-base", "base", "--source-base", "base"]),
    ("embeddings.word_embeddings.weight", []), ("classifier.dense.weight", ["--encoder-only"])])
def test_a_broken_base_does_not_spread(models, tmp_path, part, options):
    """What the base alone has was not looked at: all of it if the models come from bases of their own, tensors of
    another shape, and its classifier if those of the models are not merged. The result was broken, the exit code 0."""
    def broken(name, t):
        if not name.endswith(part):
            return name, t
        if "embeddings" in part:
            t = torch.cat([t, t[:1]])
        t[3, 3] = float("nan")
        return name, t
    bad = rewrite(models / "vuln_hf", tmp_path / "bad", broken)
    edit_json(bad / "config.json", vocab_size=len(tensors(bad)["roberta.embeddings.word_embeddings.weight"]))
    options = [models / o if o == "base" else o for o in options]
    message = error("merge", models / "clone_a", models / "clone_b", "--base", bad, *options, "-o", tmp_path / "out")
    assert re.search(f"{part} holds values that are not numbers .* in {bad},", message)
    assert not (tmp_path / "out").exists()


def test_a_broken_classifier_does_not_spread(models, tmp_path):
    def broken(name, t):
        return name, t * float("inf") if name == "classifier.out_proj.weight" else t
    bad = rewrite(models / "vuln_hf_b", tmp_path / "bad", broken)
    message = error("merge", models / "vuln_hf", bad, "--base", models / "base", "-o", tmp_path / "merged")
    assert "classifier.out_proj.weight" in message and "not numbers" in message and str(bad) in message


def test_a_broken_classifier_of_the_base_does_not_spread(models, tmp_path):
    """The classifiers are added to that of the base if all of them are of one kind."""
    def times(factor):
        return lambda name, t: (name, t * factor if name == "classifier.dense.weight" else t)
    bad = rewrite(models / "vuln_hf", tmp_path / "bad", times(float("nan")))
    third = rewrite(models / "vuln_hf_b", tmp_path / "third", times(1.1))
    message = error("merge", models / "vuln_hf_b", third, "--base", bad, *["--source-base", models / "vuln_hf"] * 2,
                    "--include-heads", "-o", tmp_path / "out")
    assert re.search(f"classifier.dense.weight holds values that are not numbers .* in {bad},", message)
    assert not (tmp_path / "out").exists()


def test_a_broken_model_is_named_in_an_architecture_merge(models, tmp_path):
    """The candidate is broken, not the base that it is tried in."""
    def broken(name, t):
        return name, t * float("nan") if name == "encoder.layer.1.output.dense.weight" else t
    bad = rewrite(models / "clone_b", tmp_path / "bad", broken)
    message = error("merge", models / "clone_a", bad, "--base", models / "clone_a", "--method",
                    "architecture", "--eval-data", models / "pairs.csv", "-o", tmp_path / "merged")
    assert "not numbers" in message and str(bad) in message


def test_a_model_that_was_not_trained_is_pointed_out(models, tmp_path):
    out = run("merge", models / "clone_a", models / "base", "--base", models / "base", "-o",
              tmp_path / "merged")
    assert re.search(r"^Warning: .*base is identical to its base", out, re.M)


# ---------------------------------------------------------------------------
# The output folder
# ---------------------------------------------------------------------------

def test_a_model_given_twice_is_pointed_out(models, tmp_path):
    """The usual slip after copy and paste. The result keeps its full score, as if the merge had cost nothing."""
    (tmp_path / "link").symlink_to(models / "clone_a")
    base = ("--base", models / "base", "--method", "average")
    made = report(tmp_path, "merge", models / "clone_a", models / "clone_b", models / "clone_a", *base, "-o", tmp_path / "x")
    assert ["is listed twice" in w for w in made["warnings"]] == [True]
    made = report(tmp_path, "merge", models / "clone_a", tmp_path / "link", *base, "-o", tmp_path / "y")
    assert ["are the same folder" in w for w in made["warnings"]] == [True]
    shutil.copytree(models / "clone_a", tmp_path / "copy")
    made = report(tmp_path, "merge", models / "clone_a", tmp_path / "copy", *base, "-o", tmp_path / "z")
    assert ["are copies of the same model" in w for w in made["warnings"]] == [True]


@pytest.fixture
def silent_base(models, tmp_path):
    """The base as `model.save_pretrained()` alone leaves it: without a tokenizer."""
    shutil.copytree(models / "base", tmp_path / "silent", ignore=shutil.ignore_patterns("tokenizer*", "special*"))
    return tmp_path / "silent"


def test_a_base_without_a_tokenizer(models, tmp_path, silent_base):
    """The merged folder had none, and its own loading code gave every piece of code the same scores."""
    pair = (models / "clone_a", models / "clone_b")
    made = report(tmp_path, "merge", *pair, "--base", silent_base, "-o", tmp_path / "merged")
    assert any("has no tokenizer" in w and str(models / "clone_a") in w for w in made["warnings"])
    assert (tmp_path / "merged" / "tokenizer.json").read_bytes() == (models / "clone_a" / "tokenizer.json").read_bytes()
    assert made["can_evaluate"] and f1(tmp_path, tmp_path / "merged", models / "pairs.csv") > 0.95


@pytest.mark.parametrize("change", ["other words", "none", "more words than the base knows"])
def test_nobody_has_the_right_tokenizer(models, tmp_path, silent_base, change):
    pair = []
    for name in ("clone_a", "clone_b"):
        pair.append(tmp_path / name)
        shutil.copytree(models / name, pair[-1])
        if change == "none":
            for file in pair[-1].glob("tokenizer*"):
                file.unlink()
    if change == "other words":
        text = (pair[1] / "tokenizer.json").read_text()
        (pair[1] / "tokenizer.json").write_text(text.replace('"eval"', '"evaluate"'))
    if change == "more words than the base knows":
        for model in pair:
            text = (model / "tokenizer.json").read_text()
            (model / "tokenizer.json").write_text(text.replace('"down": 41', '"down": 4100'))
    out = tmp_path / "merged"
    text = run("merge", *pair, "--base", silent_base, "-o", out)
    assert "Warning: " in text and "To test it: mergese evaluate" not in text
    assert json.loads((out / "merge_report.json").read_text())["can_evaluate"] is False
    card = (out / "README.md").read_text()
    assert "Copy the tokenizer files" in card and "mergese evaluate" not in card


def test_a_merged_model_with_one_output_is_not_called_testable(models, tmp_path, monkeypatch, capsys):
    pair = []
    for name in ("vuln_hf", "vuln_hf_b"):
        pair.append(rewrite(models / name, tmp_path / name, lambda n, t: (
            n, t[1:] if n.startswith("classifier.out_proj.") else t)))
        edit_json(pair[-1] / "config.json", id2label={"0": "LABEL_0"}, label2id={"LABEL_0": 0})
    text = run("merge", *pair, "--base", models / "base", "-o", tmp_path / "out")
    assert "does not choose one class per example" in text and "To test it" not in text
    made = json.loads((tmp_path / "out" / "merge_report.json").read_text())
    assert made["head"]["status"] == "merged" and made["can_evaluate"] is False
    assert made["evaluate_problem"] in text and made["evaluate_problem"] in (tmp_path / "out" / "README.md").read_text()
    # softmax of a single number is 1, so the code in the card called every example positive.
    assert report(tmp_path, "export", pair[0], "-o", tmp_path / "exported")["can_evaluate"] is False
    for folder in ("out", "exported"):
        assert "softmax" not in (tmp_path / folder / "README.md").read_text()
        capsys.readouterr()
        check_card(tmp_path / folder, monkeypatch)
        assert "tensor([[1.]])" not in capsys.readouterr().out


def test_scores_of_the_base_do_not_travel(models, tmp_path):
    """The base's best_metrics.json was copied, so a merged model came with somebody else's scores."""
    shutil.copytree(models / "vuln_hf", tmp_path / "base")
    edit_json(tmp_path / "base" / "best_metrics.json", f1=0.895)
    out = tmp_path / "merged"
    run("merge", models / "vuln_hf", models / "vuln_hf_b", "--base", tmp_path / "base", "-o", out)
    tokenizer = {p.name for p in (models / "vuln_hf").iterdir() if "token" in p.name}
    assert {p.name for p in out.iterdir()} == {
        "README.md", "config.json", "merge_report.json", "model.safetensors", *tokenizer}


def test_the_output_folder_has_to_be_free(models, tmp_path, plain):
    out = tmp_path / "merged"
    args = ("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", out)
    out.mkdir()
    (out / "notes.txt").write_text("mine")
    assert "notes.txt" in error(*args)
    (out / "notes.txt").unlink()
    run(*args, "--encoder-only")
    # An earlier merge is replaced, not mixed with the new one. Not all of it has to be there.
    (out / "README.md").unlink()
    run(*args)
    assert_same(tensors(out), tensors(plain))
    run(*args, "--encoder-only")
    assert not (out / "classifier_head.safetensors").exists()


def test_a_report_has_no_warnings_of_other_merges(models, tmp_path, monkeypatch):
    """A script that merged in two threads found the warnings of one merge in the report of the other."""
    save = mergese.save_model

    def while_others_merge(*args, **kwargs):
        other = threading.Thread(target=mergese.logger.warning, args=["Said by another merge."])
        other.start()
        other.join()
        mergese.logger.warning("Said by this merge.")
        return save(*args, **kwargs)
    monkeypatch.setattr(mergese, "save_model", while_others_merge)
    made = report(tmp_path, "merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", tmp_path / "merged")
    assert made["warnings"] == ["Said by this merge."]


@pytest.mark.parametrize("usual", [torch.float64, torch.bfloat16])
def test_a_script_that_uses_another_number_format(models, tmp_path, usual):
    """After torch.set_default_dtype, no model with a separate classifier could be scored, and DARE dropped other values
    for the same seed."""
    two, base, rows = [models / "clone_a", models / "clone_b"], models / "base", models / "pairs.csv"
    mergese.merge_checkpoints(two, base, tmp_path / "wanted", method="dare-ties")
    before = torch.get_default_dtype()
    torch.set_default_dtype(usual)
    try:
        mergese.merge_checkpoints(two, base, tmp_path / "out", method="dare-ties")
        assert mergese.evaluate_model(two[0], rows)["f1"] == f1(tmp_path, two[0], rows)
    finally:
        torch.set_default_dtype(before)
    assert_same(tensors(tmp_path / "out"), tensors(tmp_path / "wanted"))


def test_a_report_that_lists_itself(models, tmp_path, plain):
    """Two merges that wrote into one folder at the same time left such a report. After that, no merge into this folder
    worked any more."""
    out = shutil.copytree(plain, tmp_path / "merged")
    files = json.loads((out / "merge_report.json").read_text())["files"]
    edit_json(out / "merge_report.json", files=[*files, {"name": "merge_report.json", "sha256": 64 * "0"}])
    run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", out)
    assert_same(tensors(out), tensors(plain))


def test_a_failed_save_leaves_nothing_behind(models, tmp_path, monkeypatch, plain):
    """Half a model used to stay in the folder, and the next attempt was refused because of it."""
    import safetensors.torch
    out = tmp_path / "merged"
    args = ("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", out)

    def full_disk(tensors, name, **_):
        Path(name).write_bytes(b"half")
        raise OSError(28, "No space left on device")
    with monkeypatch.context() as patch:
        patch.setattr(safetensors.torch, "save_file", full_disk)
        assert "disk is full" in error(*args)
        assert "disk is full" in error("export", plain, "-o", tmp_path / "exported")
    assert not out.exists() and not (tmp_path / "exported").exists()
    run(*args)
    assert_same(tensors(out), tensors(plain))


def content(folder: Path) -> dict:
    return {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file() and p.name[0] != "."}


@pytest.mark.parametrize("failure", [OSError(28, "No space left on device"), KeyboardInterrupt()], ids=["full disk", "Ctrl+C"])
def test_an_earlier_merge_stays_until_the_new_one_is_complete(models, tmp_path, monkeypatch, capsys, failure):
    """It was deleted first. If the new one could not be written, both were gone, and the card that said how to make the
    earlier one again, too."""
    pair, base, out = [models / "clone_a", models / "clone_b"], models / "base", tmp_path / "merged"
    mergese.merge_checkpoints(pair, base, out, encoder_only=True)
    before = content(out)

    def fail(folder, *args, **options):
        (folder / "config.json").write_text("{}")
        (folder / "classifier_head.safetensors").write_text("half")
        raise failure
    with monkeypatch.context() as patch:
        patch.setattr(mergese, "save_model", fail)
        with pytest.raises(type(failure)):
            mergese.merge_checkpoints(pair, base, out)
    assert content(out) == before and [p.name for p in out.iterdir() if p.is_dir()] == []
    assert f"The earlier merge is still in {out}." in capsys.readouterr().err
    mergese.merge_checkpoints(pair, base, out)
    assert "classifier_head.safetensors" in content(out) and [p.name for p in out.iterdir() if p.is_dir()] == []


@pytest.mark.parametrize("name, code, ignored", [("SIGTERM", 143, False), ("SIGHUP", 129, False), ("SIGHUP", 0, True)],
                         ids=["batch system", "lost connection", "nohup"])
def test_an_earlier_merge_stays_if_the_new_one_is_stopped(models, tmp_path, name, code, ignored):
    """Python ends at once at these signals. What it had written stayed, and the next run refused the folder."""
    out = tmp_path / "merged"
    merge = ("merge", *(str(models / name) for name in ("clone_a", "clone_b")), "--base", str(models / "base"), "-o", str(out))
    run(*merge)
    before = content(out)
    program = f"""if True:
        import os, signal, mergese
        save, put_back = mergese.save_model, mergese._put_back
        def stopped(folder, *args, **options):
            (folder / "config.json").write_text("half")
            os.kill(os.getpid(), signal.{name})
            return save(folder, *args, **options)
        def impatient(out):
            os.kill(os.getpid(), signal.{name})     # the same signal once more, in the middle of the clean-up
            put_back(out)
        mergese.save_model, mergese._put_back = stopped, impatient
        # What the tests themselves were started with (nohup) goes on in their children.
        signal.signal(signal.{name}, signal.SIG_IGN if {ignored} else signal.SIG_DFL)
        mergese.main()
        """
    ended = subprocess.run([sys.executable, "-c", program, *merge], capture_output=True, text=True, cwd=Path(mergese.__file__).parent)
    assert ended.returncode == code and "Traceback" not in ended.stderr, ended.stderr
    if code:
        assert f"MergeSE was stopped ({name})." in ended.stderr and f"The earlier merge is still in {out}." in ended.stderr
        assert content(out) == before
    else:
        assert json.loads(content(out)["config.json"]) and content(out)["model.safetensors"] == before["model.safetensors"]
    assert [p.name for p in out.iterdir() if p.is_dir()] == []


class Stopped(BaseException):
    pass


def stop_at(step: int, for_good: bool, patch) -> None:
    """The `step`-th change to a file or folder does not take place. After Ctrl+C the program can still clean up. After
    `kill -9`, `for_good`, there are no changes any more."""
    steps = itertools.count(1)

    def counted(real):
        def change(path, *args, **options):
            now = next(steps)
            if now == step and real.__name__ == "write_text":
                real(path, args[0][:len(args[0]) // 2])
            if now == step or for_good and now > step:
                raise Stopped
            return real(path, *args, **options)
        return change
    for name in ("mkdir", "rename", "replace", "rmdir", "touch", "unlink", "write_text"):
        patch.setattr(Path, name, counted(getattr(Path, name)))


@pytest.mark.parametrize("earlier", [True, False], ids=["earlier merge", "empty folder"])
@pytest.mark.parametrize("event", ["Ctrl+C", "kill -9", "kill -9 after a failure"])
def test_an_earlier_merge_is_not_lost_at_any_moment(tmp_path, monkeypatch, event, earlier):
    """No program can clean up after `kill -9`, or after a power cut. The next run has to notice what happened."""
    def merge(kind, *names):
        files = [*names, "config.json", "model.safetensors"]
        listed = [{"name": n, "sha256": hashlib.sha256(kind.encode()).hexdigest()} for n in files]
        return {**dict.fromkeys(files, kind), "merge_report.json": json.dumps({"of": kind, "files": listed})}

    def write(folder, files):
        for name, text in files.items():
            (folder / name).write_text(text)

    def found(folder):
        return {name: text.decode() for name, text in content(folder).items()}
    old, new = merge("old", "classifier_head.safetensors") if earlier else {}, merge("new", "vocab.txt")
    ends = set()
    for step in itertools.count(1):
        out = tmp_path / str(step)
        out.mkdir()
        write(out, old)
        stopped = True
        with monkeypatch.context() as patch:
            stop_at(step, event != "Ctrl+C", patch)
            try:
                with mergese._new_contents(out):
                    write(out, new)
                    if event == "kill -9 after a failure":
                        raise OSError(28, "No space left on device")
                stopped = False
            except OSError:
                stopped = False
            except Stopped:
                pass
        if event == "Ctrl+C":
            assert found(out) in (old, new)
        aside = out / ".mergese-earlier-merge"
        try:
            mergese._output_folder(str(out), [], replace_merge=True)
        except mergese.UserError as e:
            assert event != "Ctrl+C" and (str(aside) in e.message) == earlier and found(aside) == old
            for name in found(out):
                assert name in e.message
                (out / name).unlink()
            mergese._output_folder(str(out), [], replace_merge=True)
            assert found(out) == old
        assert found(out) in (old, new) and not aside.exists()
        ends.add("old" if found(out) == old else "new")
        if not stopped:
            break
    assert found(out) == (old if event == "kill -9 after a failure" else new) and ends == {"old", "new"}


@pytest.mark.parametrize("earlier", [(), ("config.json", "vocab.txt")], ids=["empty folder", "earlier merge"])
def test_only_one_run_writes_into_a_folder(tmp_path, earlier):
    """Two that ended at the same moment left the weights of one merge with the report of the other, and both reported a
    success."""
    new = {"config.json": b"new", "model.safetensors": b"new", "merge_report.json": b'{"files": []}'}
    for name in earlier:
        (tmp_path / name).write_bytes(b"old")
    listed = [{"name": name, "sha256": hashlib.sha256(b"old").hexdigest()} for name in earlier]
    if listed:
        (tmp_path / "merge_report.json").write_text(json.dumps({"files": listed}))
    with mergese._new_contents(tmp_path):
        assert content(tmp_path) == {}
        for name, data in new.items():
            with pytest.raises(mergese.UserError, match="This result was not saved, because another run is writing into"):
                with mergese._new_contents(tmp_path):
                    pytest.fail("two at once")
            (tmp_path / name).write_bytes(data)
            if name != "merge_report.json":         # one that starts now
                with pytest.raises(mergese.UserError, match="Another run is writing into .* or was stopped while it did"):
                    mergese._output_folder(str(tmp_path), [], replace_merge=True)
    assert content(tmp_path) == new and not (tmp_path / ".mergese-earlier-merge").exists()


def test_an_earlier_merge_that_another_program_has_open(models, tmp_path):
    """A network file system keeps a deleted file as .nfs... until every program has closed it, for example a notebook. So
    the folder that it was in stays, too. That is no sign of another run."""
    out = tmp_path / "merged"
    args = ("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", out)
    run(*args)
    (out / ".mergese-earlier-merge").mkdir()
    (out / ".mergese-earlier-merge" / ".nfs000000000a1b2c").touch()
    for _ in range(2):
        run(*args)


def test_a_merge_that_was_killed_is_noticed(models, tmp_path):
    """The earlier merge waits in a hidden folder then, where nobody would look for it."""
    out, test = tmp_path / "merged", ("--test-file", models / "pairs.csv")
    args = ("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", out)
    run(*args, "--encoder-only")
    aside = out / ".mergese-earlier-merge"
    aside.mkdir()
    for path in [p for p in out.iterdir() if p.is_file()]:
        path.rename(aside / path.name)
    (out / "config.json").write_text("{}")
    (out / ".tmpAb12Cd").write_text("the first half of the weights")
    assert f"The earlier merge that this folder held is in {aside}." in error("evaluate", out, *test)
    for command in (args, ("export", models / "clone_a", "-o", out)):
        said = error(*command)
        assert f"The earlier merge is in {aside}. The new files (.tmpAb12Cd, config.json) may not be complete." in said
    for name in (".tmpAb12Cd", "config.json"):
        (out / name).unlink()
    assert f"The earlier merge is back in {out}." in run(*args)
    assert not aside.exists() and f1(tmp_path, out, models / "pairs.csv") > 0.95


def test_a_first_merge_that_was_killed_is_noticed(models, tmp_path, monkeypatch):
    """The next run called what it had left "other files", and advised to choose another folder."""
    out, aside = tmp_path / "merged", tmp_path / "merged" / ".mergese-earlier-merge"
    args = ("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", out)

    def killed(folder, *args, **options):
        (folder / "config.json").write_text("{}")
        for name in ("rmdir", "unlink"):            # nothing is cleaned up after `kill -9`
            patch.setattr(Path, name, lambda *args, **options: None)
        raise KeyboardInterrupt
    with monkeypatch.context() as patch:
        patch.setattr(mergese, "save_model", killed)
        with pytest.raises(KeyboardInterrupt):
            mergese.merge_checkpoints([models / "clone_a", models / "clone_b"], models / "base", out)
    said = error(*args)
    assert f"Another run is writing into {out}, or was stopped while it did." in said and "(config.json)" in said
    assert "earlier merge" not in said and "earlier merge" not in error("evaluate", out, "--test-file", models / "pairs.csv")
    (out / "config.json").unlink()
    run(*args)
    assert not aside.exists() and f1(tmp_path, out, models / "pairs.csv") > 0.95


def test_an_input_is_never_overwritten(models, tmp_path):
    shutil.copytree(models / "clone_a", tmp_path / "a")
    assert "one of the input models" in error("merge", tmp_path / "a", models / "clone_b", "--base",
                                              models / "base", "-o", tmp_path / "a")
    assert_same(tensors(tmp_path / "a"), tensors(models / "clone_a"))


def test_merge_report(models, tmp_path):
    out = tmp_path / "merged"
    made = report(tmp_path, "merge", models / "clone_a", models / "clone_b", "--base", models / "base",
                  "--method", "dare-ties", "--seed", 7, "--weights", "1,0.5", "-o", out)
    own = [{**m, "model": Path(m["model"]).name, "source_base": "base"} for m in made["models"]]
    assert json.loads((out / "merge_report.json").read_text()) == {
        **made, "base": "base", "recorded_base": "base", "models": own}
    assert {k: made[k] for k in ("schema", "kind", "mergese_version", "method", "base")} == {
        "schema": 1, "kind": "merge", "mergese_version": "2.1.0", "method": "dare-ties",
        "base": str(models / "base")}
    assert made["models"] == [
        {"model": str(models / m), "source_base": str(models / "base"), "weight": w, "has_head": True}
        for m, w in (("clone_a", 1.0), ("clone_b", 0.5))]
    assert made["parameters"] == {"trim_percentile": 20.0, "drop_rate": 0.3, "seed": 7}
    assert made["num_parameters"] == sum(t.numel() for t in tensors(out).values())
    assert {"trimmed_fraction", "sign_conflict_fraction"} <= set(made["stats"])
    on_disk = {p.name: p.stat().st_size for p in out.iterdir() if p.name != "merge_report.json"}
    assert {f["name"]: f["size"] for f in made["files"]} == on_disk and made["size"] == sum(on_disk.values())
    assert {f["name"]: f["sha256"] for f in made["files"]} == {
        name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in on_disk}
    assert made["elapsed_sec"] > 0 and made["warnings"] == []


# ---------------------------------------------------------------------------
# Methods and their settings
# ---------------------------------------------------------------------------

def test_each_method_runs_its_own_function(models, tmp_path, monkeypatch):
    """A method that nobody had connected to a function was a plain average, without a word."""
    table = {name: method for name, method in mergese._METHODS.items() if name != "architecture"}
    assert len({method.merge for method in table.values()}) == len(table)
    for name, method in table.items():
        called = []

        def noted(*args, own=method.merge, called=called, **more):
            called.append(own)
            return own(*args, **more)
        monkeypatch.setitem(mergese._METHODS, name, method._replace(merge=noted))
        made = report(tmp_path, "merge", models / "clone_a", models / "clone_b", "--base", models / "base",
                      "--method", name, "-o", tmp_path / name)
        # Whoever gives no settings gets the values that --help shows.
        usual = {option.name: option.default for option in mergese.cli.commands["merge"].params}
        assert called == [method.merge] * 2 and made["method"] == name        # once more for the classifiers
        assert {**usual, "device": "cpu", **made["parameters"]} == {**usual, "device": "cpu"}
        assert list(made["parameters"]) == list(method.settings)


@pytest.mark.parametrize("method, options, words", [
    ("ties", ("--drop-rate", 0.1), "--drop-rate belongs to --method dare-ties, and this is a ties merge. "
                                   "Add --method dare-ties, or leave --drop-rate out."),
    ("ties", ("--drop-rate", 0.3), "--drop-rate belongs to --method dare-ties"),          # its usual value, but typed
    ("average", ("--trim-percentile", 30), "--trim-percentile belongs to --method ties and --method dare-ties, and "
                                           "this is an average merge. Choose one of these, or leave --trim-percentile "
                                           "out."),
    ("pcb", ("--wudi-steps", 5), "--method wudi"),
    ("wudi", ("--pcb-scope", "tensor"), "--method pcb"),
    ("ties", ("--eval-data", "no.csv"), "--eval-data belongs to --method architecture"),
    ("dare-ties", ("--eval-limit", 5), "--method architecture"),
    ("average", ("--task", "clone_detection"), "--task belongs to --method architecture"),
    ("architecture", ("--trim-percentile", 30), "this is an architecture merge"),
    ("architecture", ("--weights", "1,2"), "--weights has no effect in an architecture merge"),
    ("architecture", ("--source-base", "-", "--source-base", "x"), "--source-base has no effect"),
    ("architecture", ("--encoder-only",), "--encoder-only has no effect"),
    ("architecture", ("--include-heads",), "--include-heads has no effect"),
])
def test_a_setting_that_the_method_does_not_use_is_refused(models, tmp_path, method, options, words):
    """It was ignored without a word: an experiment with three drop rates gave three times the same model."""
    data = ("--eval-data", models / "pairs.csv") if method == "architecture" else ()
    assert words in error("merge", models / "clone_a", models / "clone_b", "--base", models / "clone_a",
                          "--method", method, *data, *options, "-o", tmp_path / "merged")
    assert not (tmp_path / "merged").exists()


def test_settings_that_do_no_harm_are_accepted(models, tmp_path):
    """People give these to every method in a loop."""
    args = ("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", tmp_path / "merged")
    made = report(tmp_path, *args, "--device", "cuda", "--task", "", "--eval-data", "")
    assert made["warnings"] == [] and made["parameters"] == {"trim_percentile": 20.0}
    made = report(tmp_path, *args, "--seed", 3)
    assert made["warnings"] == ["--seed changes nothing here. Only --method dare-ties uses it."]
    assert made["parameters"] == {"trim_percentile": 20.0}


def test_the_model_card_tells_how_to_make_the_model_again(models, tmp_path, monkeypatch, cross_base):
    out = tmp_path / "merged"
    run("merge", models / "clone_a", cross_base / "moved", "--base", models / "base", "--method", "dare-ties",
        "--source-base", "-", "--source-base", cross_base / "other-base", "--weights", "2,1.23456789",
        "--seed", 5, "-o", out)
    card = (out / "README.md").read_text()
    assert str(tmp_path) not in card and str(models) not in card        # no paths from this computer
    command = shlex.split(re.search(r"^    (mergese merge .*)$", card, re.M).group(1))
    assert "| clone_a | base | 2 |\n| moved | other-base | 1.23456789 |\n" in card
    # Run it where the models are called what the card calls them.
    place = tmp_path / "place"
    place.mkdir()
    for name, target in (("clone_a", models / "clone_a"), ("moved", cross_base / "moved"),
                         ("base", models / "base"), ("other-base", cross_base / "other-base")):
        (place / name).symlink_to(target)
    monkeypatch.chdir(place)
    run(*command[1:])
    assert_same(tensors(place / "merged"), tensors(out))


def again(card: str) -> list:
    """The command that a model card gives for making the model again."""
    return shlex.split(re.search(r"^    (mergese merge .*)$", card, re.M).group(1))


def test_the_model_card_names_models_so_that_they_can_be_told_apart(models, tmp_path, monkeypatch):
    """Most training scripts call the folder checkpoint-best-f1. Both rows of the table said the same."""
    monkeypatch.chdir(tmp_path)
    for kind, name in (("clone", "clone_a"), ("defect", "clone_b")):
        shutil.copytree(models / name, tmp_path / kind / "saved_models" / "checkpoint-best-f1")
    (tmp_path / "latest").symlink_to(models / "clone_a")
    (tmp_path / "base").symlink_to(models / "base")
    pair = [f"{kind}/saved_models/checkpoint-best-f1" for kind in ("clone", "defect")]
    run("merge", *pair, "latest", "--base", "base", "-o", "runs/first")
    card = (tmp_path / "runs" / "first" / "README.md").read_text()
    assert f"# {pair[0]} + {pair[1]} + latest\n" in card and "clone_a" not in card, "a link goes by its own name"
    # Relative paths stay as they are, so the command works where the merge was made.
    command = again(card)
    assert command[:6] == ["mergese", "merge", *pair, "latest", "--base"] and command[-1] == "runs/first"
    shutil.move(tmp_path / "runs", tmp_path / "before")
    run(*command[1:])
    assert_same(tensors(tmp_path / "runs" / "first"), tensors(tmp_path / "before" / "first"))

    (tmp_path / "here").mkdir()
    monkeypatch.chdir(tmp_path / "here")
    run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", ".")
    assert again((tmp_path / "here" / "README.md").read_text())[-1] == "."


@pytest.mark.parametrize("pair, base", [(("vuln_hf", "commit_hf"), "base"), (("vuln_hf", "commit_hf"), "vuln_hf_b"),
                                        (("clone_a", "vuln_hf"), "base")])
def test_no_model_card_shows_paths_of_this_computer(models, tmp_path, pair, base):
    """The sentence about the classifiers did, when they were not merged."""
    a = tmp_path / "somebody" / pair[0]
    shutil.copytree(models / pair[0], a)
    edit_json(a / "best_metrics.json", model_name="somebody/other-base")
    run("merge", a, models / pair[1], "--base", models / base, "-o", tmp_path / "out")
    card = (tmp_path / "out" / "README.md").read_text()
    assert str(tmp_path) not in card and str(models) not in card
    assert "- Classifier: " in card and pair[1] in card
    # What the merge warned about concerns everybody who uses the model, too.
    assert "Another base than the one used here is on record" in card


def test_a_message_of_transformers_does_not_show_them_either(models, tmp_path, monkeypatch):
    def refuse(place, **options):
        raise OSError(f"Can't load tokenizer for '{place}'.")
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", refuse)
    monkeypatch.chdir(models)
    run("merge", "clone_a", "clone_b", "--base", "base", "-o", tmp_path / "out")
    for name in ("README.md", "merge_report.json"):
        text = (tmp_path / "out" / name).read_text()
        assert "Can't load tokenizer for 'base'" in text and str(models) not in text and str(tmp_path) not in text


def test_the_model_card_does_not_make_up_an_origin(models, tmp_path, damaged):
    """The column said "Fine-tuned from" and showed --base, for an architecture merge another fine-tune."""
    run("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", tmp_path / "ties")
    card = (tmp_path / "ties" / "README.md").read_text()
    assert "| Model | Compared with | Weight |" in card and "Fine-tuned from" not in card
    made = report(tmp_path, "merge", models / "clone_a", models / "clone_b", "--base", damaged, "--method", "architecture",
                  "--eval-data", models / "pairs.csv", "--eval-limit", 20, "-o", tmp_path / "swapped")
    assert [(m["source_base"], m["weight"]) for m in made["models"]] == [(None, None)] * 2
    card = (tmp_path / "swapped" / "README.md").read_text()
    assert "Compared with" not in card and "Weight" not in card
    assert "\n- clone_a\n- clone_b\n" in card


def check_card(out: Path, monkeypatch) -> None:
    """Run the loading code of a model card on two rows of different lengths, and compare what it computes with
    MergeSE's own answer."""
    from mergese_models import Runner, load_model
    card = (out / "README.md").read_text()
    code = re.search(r"```python\n(.*?)\n```", card, re.S).group(1)
    if (out / "merge_report.json").is_file():
        told = json.loads((out / "merge_report.json").read_text())["how_to_load"]
        assert told["code"] == code and told["text"] in card, "the report, and so the web page, tells something else"
    monkeypatch.chdir(out)
    found = {}
    code = code.replace("max_length=512", "max_length=64").replace('; }"]', '; }", "eval int"]')
    exec(code, found)       # noqa: S102 - our own model card
    runner = Runner(load_model(str(out)))
    rows = [("int f(int a) { return a; }", "int g(int b) { return b; }"), ("eval int", "eval int")]
    ours = runner.run(runner.encode(rows if runner.head else [row[:1] for row in rows], 64))
    theirs = found["logits"] if runner.head else found["vectors"]
    assert torch.allclose(theirs, ours if runner.head else ours[:, 0], atol=1e-6)


@pytest.mark.parametrize("pair, options", [
    (("clone_a", "clone_b"), ()), (("vuln_hf", "vuln_hf_b"), ()),
    (("clone_a", "clone_b"), ("--encoder-only",)),
], ids=["separate classifier", "classifier inside", "encoder only"])
def test_the_loading_code_in_the_model_card_works(models, tmp_path, monkeypatch, pair, options):
    out = tmp_path / "merged"
    run("merge", *(models / m for m in pair), "--base", models / "base", "-o", out, *options)
    check_card(out, monkeypatch)


@pytest.mark.parametrize("pair, options", [
    (("clone_a", "clone_b"), ()), (("vuln_hf", "vuln_hf_b"), ()), (("clone_a", "clone_b"), ("--encoder-only",)),
], ids=["separate classifier", "classifier inside", "encoder only"])
def test_the_loading_code_works_in_half_precision(models, tmp_path, monkeypatch, pair, options):
    """The merged encoder is as precise as the base, the classifier as its model. transformers 5 keeps both as
    they are, and the code in the card stopped at the first product of the two."""
    base = rewrite(models / "base", tmp_path / "base", lambda n, t: (n, t.to(torch.float16)))
    edit_json(base / "config.json", dtype="float16", torch_dtype="float16")
    out = tmp_path / "merged"
    run("merge", *(models / m for m in pair), "--base", base, "-o", out, *options)
    assert tensors(out)["embeddings.word_embeddings.weight" if pair[0] == "clone_a" else
                        "roberta.embeddings.word_embeddings.weight"].dtype == torch.float16
    check_card(out, monkeypatch)


@pytest.mark.parametrize("options", [(), ("--encoder-only",)], ids=["with classifier", "encoder only"])
def test_the_encoder_half_of_a_t5_model(models, tmp_path, monkeypatch, options):
    """How clone detectors made from CodeT5 are often saved. AutoModel would add an untrained decoder."""
    from transformers import T5Config, T5EncoderModel
    vocabulary = json.loads((models / "base" / "config.json").read_text())["vocab_size"]
    torch.manual_seed(0)
    model = T5EncoderModel(T5Config(vocab_size=vocabulary, d_model=32, d_kv=8, d_ff=64, num_layers=2,
                                    num_heads=4, pad_token_id=1, eos_token_id=2))
    for name in ("base", "a", "b"):
        if name != "base":
            for p in model.parameters():
                p.data += 0.02 * torch.randn_like(p)
        model.save_pretrained(tmp_path / name)
        for file in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copyfile(models / "base" / file, tmp_path / name / file)
        if name != "base":
            save_file({"weight": torch.randn(2, 32), "bias": torch.randn(2)},
                      tmp_path / name / "classifier_head.safetensors")
    out = tmp_path / "merged"
    run("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "--method", "average",
        "-o", out, *options)
    a, b, merged = (tensors(tmp_path / m) for m in ("a", "b", "merged"))
    assert all(torch.allclose(t, (a[n] + b[n]) / 2, atol=1e-6) for n, t in merged.items())
    check_card(out, monkeypatch)


# ---------------------------------------------------------------------------
# Architecture merges
# ---------------------------------------------------------------------------

@pytest.fixture
def damaged(models, tmp_path):
    """clone_a with its last layer replaced by noise, so that a layer swap can only help."""
    def noise(name, t):
        if name.startswith("encoder.layer.1."):
            t = torch.randn(t.shape, generator=torch.Generator().manual_seed(1))
        return name, t
    return rewrite(models / "clone_a", tmp_path / "damaged", noise)


def test_architecture_merge_uses_the_trained_classifier(models, tmp_path, damaged):
    """With a base that has no classifier it used to climb towards a random one."""
    message = error("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "--method",
                    "architecture", "--eval-data", models / "pairs.csv", "-o", tmp_path / "no")
    assert "needs a trained classifier" in message

    made = report(tmp_path, "merge", models / "clone_a", models / "clone_b", "--base", damaged, "--method",
                  "architecture", "--eval-data", models / "pairs.csv", "-o", tmp_path / "merged")
    assert made["stats"]["base_score"] < 0.9 < made["stats"]["final_score"]
    assert made["stats"]["layer_winners"][1] == 0
    assert made["head"]["status"] == "from_base" and made["can_evaluate"]
    base, merged = tensors(damaged), tensors(tmp_path / "merged")
    assert all(torch.equal(merged[f"classifier.{n}"], base[f"classifier.{n}"]) for n in ("weight", "bias"))
    assert made["tensors"]["merged"] == 16 * sum(w >= 0 for w in made["stats"]["layer_winners"])
    assert f1(tmp_path, tmp_path / "merged", models / "pairs.csv") == made["stats"]["final_score"]


@pytest.mark.parametrize("task, metric", [("commit_classification", "macro"), ("clone_detection", "binary")])
def test_an_architecture_merge_scores_as_evaluate_does(models, tmp_path, damaged, monkeypatch, task, metric):
    sizes, batches = set(), mergese.Examples.batches
    monkeypatch.setattr(mergese.Examples, "batches", lambda self, size: sizes.add(size) or batches(self, size))
    made = report(tmp_path, "merge", models / "clone_a", models / "clone_b", "--base", damaged, "--method", "architecture",
                  "--eval-data", models / "pairs.csv", "--eval-limit", 41, "--eval-max-length", 16, "--eval-batch-size", 7,
                  "--task", task, "-o", tmp_path / "out")
    assert sizes == {7} and made["stats"]["scored_examples"] == 41 and made["stats"]["metric_mode"] == metric
    assert made["warnings"] == []           # one says that these models cannot read the usual 256 tokens
    for score, model in (("base_score", damaged), ("final_score", tmp_path / "out")):
        assert made["stats"][score] == pytest.approx(f1(
            tmp_path, model, models / "pairs.csv", "--limit", 41, "--max-length", 16, "--metric", metric)), score


def test_equal_models_are_equal_files(models, tmp_path):
    """People compare checksums. The notes in a classifier's file came in another order each time."""
    from mergese import load_model, save_model
    for name in ("clone_a", "vuln_hf"):
        model = load_model(str(models / name))
        for i in range(6):
            save_model(tmp_path / str(i) / name, model.state_dict, model, model)
    files = {p.relative_to(tmp_path / "0") for p in (tmp_path / "0").rglob("*") if p.is_file()}
    assert {"classifier_head.safetensors", "model.safetensors"} <= {f.name for f in files}
    for file in files:
        assert len({(tmp_path / str(i) / file).read_bytes() for i in range(6)}) == 1, file
    with safe_open(tmp_path / "0" / "clone_a" / "classifier_head.safetensors", "pt") as f:
        assert f.metadata() == {"format": "pt", "num_labels": "2", "dropout": "0.1"}
    assert_same(tensors(tmp_path / "0" / "clone_a"), tensors(models / "clone_a"))


def test_scripts_can_save_what_they_merged(models, tmp_path, caplog):
    """The documents of 2.0.0 called everything in mergese.py the API, so scripts may use this one."""
    from mergese import load_model, save_merged_checkpoint
    base, tuned = (load_model(str(models / name)).state_dict for name in ("clone_a", "clone_b"))
    mine = {name: (base[name] + tuned[name]) / 2 for name in base if "layer.1." not in name}
    out = str(tmp_path / "out")
    for prefix, more in (("", {}), ("module.roberta.", {"lm_head.bias": torch.ones(3)})):
        given = {name if name.startswith("classifier.") else prefix + name: t for name, t in mine.items()}
        caplog.clear()
        assert save_merged_checkpoint(str(models / "clone_a"), {**given, **more}, out, prefer_safetensors=False) == out
        saved = tensors(tmp_path / "out")
        assert set(saved) == set(base) and all(torch.equal(saved[name], mine.get(name, base[name])) for name in base)
        assert [f"has no such tensors, so they were not saved: {name}." in caplog.text for name in more] == [True] * len(more)
        assert bool(caplog.text) == bool(more)
    assert f1(tmp_path, tmp_path / "out", models / "pairs.csv") > 0         # it has the tokenizer of clone_a, too
    with pytest.raises(mergese.UserError, match="is one of the input models"):
        save_merged_checkpoint(str(models / "clone_a"), mine, str(models / "clone_a"))


def test_scripts_replace_an_earlier_merge_as_a_whole(models, tmp_path):
    """Its classifier, report and model card stayed. The new encoder was then scored with the old classifier, as if that
    was its own, and got a perfect F1."""
    from mergese import load_model, save_merged_checkpoint
    base, out, fresh = str(models / "base"), tmp_path / "out", tmp_path / "fresh"
    merge = ("merge", models / "clone_a", models / "clone_b", "--base", base, "-o", out)
    run(*merge)
    mine = {name: t * 1.5 for name, t in load_model(base).state_dict.items()}
    for folder in (out, fresh):
        save_merged_checkpoint(base, mine, str(folder))
    assert_same(tensors(out), tensors(fresh))
    assert [p.name for p in sorted(out.iterdir())] == [p.name for p in sorted(fresh.iterdir())]
    assert str(models) not in (out / "merge_report.json").read_text(), "people publish this folder"
    assert "has no trained classifier" in error("evaluate", out, "--test-file", models / "pairs.csv")
    # Attempts can also build on each other.
    save_merged_checkpoint(base, load_model(str(out)).state_dict, str(out))
    assert_same(tensors(out), mine)
    run(*merge)


@pytest.mark.parametrize("change, words", [
    (lambda t: t.numpy(), "is of the type ndarray, and not a tensor of PyTorch. Turn it into one with torch.as_tensor(...)."),
    (lambda t: t.flatten(), "has the shape [2304], and not [48, 48] as in the base."),
], ids=["an array of numpy", "another shape"])
def test_a_script_that_makes_a_mistake_keeps_its_earlier_result(models, tmp_path, change, words):
    """It was gone. With an array, there was nothing in its place, and with another shape a model that cannot be opened."""
    from mergese import load_model, save_merged_checkpoint
    base, out, name = str(models / "base"), tmp_path / "out", "module.roberta.encoder.layer.1.attention.self.query.weight"
    mine = {f"module.roberta.{n}": t * 1.5 for n, t in load_model(base).state_dict.items()}
    save_merged_checkpoint(base, mine, str(out))
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(mergese.UserError) as error:
        save_merged_checkpoint(base, {**mine, name: change(mine[name])}, str(out))
    assert str(error.value) == f"{name} {words}"
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_scripts_cannot_overwrite_other_files(models, tmp_path):
    """A trained model in the folder was lost without a word. The commands refuse that."""
    from mergese import load_model, save_merged_checkpoint
    base, tuned = str(models / "base"), tmp_path / "tuned"
    shutil.copytree(models / "vuln_hf", tuned)
    before = {p.name: p.read_bytes() for p in tuned.iterdir()}
    with pytest.raises(mergese.UserError, match="already has other files in it"):
        save_merged_checkpoint(base, load_model(base).state_dict, str(tuned))
    assert {p.name: p.read_bytes() for p in tuned.iterdir()} == before


@pytest.mark.parametrize("file", ["model.safetensors", "README.md"])
def test_a_merge_that_somebody_worked_on_is_not_replaced(models, tmp_path, file):
    """Somebody trained the merged model further, saved it in its folder and ran the script with the merge again. The
    trained model was gone, and MergeSE did not say a word. So was what people had written into the model card."""
    from transformers import AutoModelForSequenceClassification
    from mergese import load_model, save_merged_checkpoint
    base, out = str(models / "base"), tmp_path / "merged"
    args = ("merge", models / "clone_a", models / "clone_b", "--base", base, "-o", out)
    run(*args)
    run(*args)                                      # as the merge left it, it makes way
    if file == "README.md":
        with open(out / file, "a", encoding="utf-8") as card:
            card.write("Our results with this model\n")
    else:                                           # the size of the file stays the same
        model = AutoModelForSequenceClassification.from_pretrained(out)
        model.classifier.out_proj.bias.data += 1
        model.save_pretrained(out)
    mine = content(out)
    said = error(*args)
    assert f"The merge in {out} was changed after it was made (" in said and file in said
    with pytest.raises(mergese.UserError, match="was changed after it was made"):
        save_merged_checkpoint(base, load_model(base).state_dict, str(out))
    assert content(out) == mine


def test_a_report_that_does_not_know_its_files_is_no_reason_to_replace_them(models, tmp_path):
    out = tmp_path / "merged"
    args = ("merge", models / "clone_a", models / "clone_b", "--base", models / "base", "-o", out)
    known = report(tmp_path, *args)["files"]
    edit_json(out / "merge_report.json", files=[{"name": f["name"], "size": f["size"]} for f in known])
    before = content(out)
    assert "already has other files in it (README.md, classifier_head.safetensors, config.json, ...)" in error(*args)
    assert content(out) == before
    # And whatever it says, it only speaks for its own folder.
    (tmp_path / "notes.txt").write_text("mine")
    edit_json(out / "merge_report.json", files=[*known, {"name": "../notes.txt", "sha256": hashlib.sha256(b"mine").hexdigest()}])
    run(*args)
    assert (tmp_path / "notes.txt").read_text() == "mine"


def test_the_data_that_chose_the_layers_is_no_test(models, tmp_path, damaged):
    """The score on it is too good, because the layers were taken for doing well there. Nobody was told."""
    with open(models / "pairs.csv", newline="", encoding="utf-8") as f:
        header, *rows = csv.reader(f)
    swap = ("merge", models / "clone_a", models / "clone_b", "--base", damaged, "--method", "architecture",
            "--eval-data", models / "pairs.csv", "--eval-limit", 60, "-o", tmp_path / "swapped")
    made = report(tmp_path, *swap)
    assert "To test it on data that did not choose its layers: mergese evaluate" in run(*swap)
    assert "but not with the data that chose its layers" in (tmp_path / "swapped" / "README.md").read_text()

    def warnings(model, change=lambda row: row, header=header, rows=rows, **options):
        with open(tmp_path / "test.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f, **options).writerows([header, *map(change, rows)])
        made = report(tmp_path, "evaluate", model, "--test-file", tmp_path / "test.csv")
        found = [w for w in made["warnings"] if "too good" in w]
        assert made["layers_chosen_on_this_data"] == bool(found)
        return found

    warning, = warnings(tmp_path / "swapped")
    assert warning.startswith(f"{tmp_path / 'swapped'} has layers that were chosen because they scored well on rows of test.csv")
    # The same code in another file, as after an upload.
    assert warnings(tmp_path / "swapped", lambda row: [row[2] + ".0", "x", *row[:2]], ["label", "id", *header[:2]], delimiter=";")
    assert not warnings(tmp_path / "swapped", rows=rows[1:]) and not warnings(damaged)
    for other in (lambda row: [row[1], row[0], row[2]], lambda row: [row[0], "x", row[2]]):
        assert not warnings(tmp_path / "swapped", other)

    # What an earlier merge had written there, or somebody else.
    path = tmp_path / "swapped" / "merge_report.json"
    digest, = made["layers_chosen_on"]
    for noted, known in ((digest, False), ({digest: 1}, False), ([], False), (None, False), ([1, None, {}, digest], True)):
        path.write_text(json.dumps({**made, "layers_chosen_on": noted}))
        assert bool(warnings(tmp_path / "swapped")) == known, noted
    assert report(tmp_path, "merge", tmp_path / "swapped", models / "clone_b", "--base", models / "base",
                  "-o", tmp_path / "next")["layers_chosen_on"] == [digest]
    path.unlink()
    assert not warnings(tmp_path / "swapped")


def test_a_merge_remembers_the_data_that_chose_layers_of_its_models(models, tmp_path, damaged):
    """A merge made from a layer swap got a score that is too good without a word."""
    def merge(name, *args):
        return report(tmp_path, "merge", *args, "-o", tmp_path / name)["layers_chosen_on"]

    pairs = models / "pairs.csv"
    digest, = merge("swapped", models / "clone_a", models / "clone_b", "--base", damaged, "--method", "architecture",
                    "--eval-data", pairs)
    assert merge("average", tmp_path / "swapped", models / "clone_b", "--base", models / "base", "--method", "average") == [digest]
    assert merge("from_it", models / "clone_a", models / "clone_b", "--base", tmp_path / "swapped") == [digest]
    assert merge("without", models / "clone_a", models / "clone_b", "--base", models / "base") == []
    run("export", tmp_path / "average", "--output", tmp_path / "exported")
    # Uploads leave the model card out.
    (tmp_path / "exported" / "README.md").unlink()
    run("export", tmp_path / "exported", "--output", tmp_path / "again")
    mergese.save_merged_checkpoint(str(tmp_path / "swapped"), {}, str(tmp_path / "by script"))
    for name in ("average", "from_it", "exported", "again", "by script", "without"):
        said = report(tmp_path, "evaluate", tmp_path / name, "--test-file", pairs)
        assert said["layers_chosen_on_this_data"] == (name != "without"), name

    # Other data adds its own mark, but only if it chose something, and only the models count whose layers were taken.
    with open(tmp_path / "other.csv", "w") as f:
        f.writelines(pairs.read_text().splitlines(keepends=True)[:41])
    swap = ("--method", "architecture", "--eval-data", tmp_path / "other.csv")
    both = merge("both", models / "clone_a", models / "clone_b", "--base", damaged, *swap)
    assert len(both) == 1 and both != [digest]
    assert merge("two", tmp_path / "swapped", tmp_path / "both", "--base", models / "base") == sorted([digest, *both])
    assert merge("nothing", tmp_path / "swapped", models / "clone_b", "--base", models / "clone_b", *swap) == []
    assert merge("only_base", models / "clone_b", tmp_path / "both", "--base", tmp_path / "swapped", *swap) in (
        [digest], sorted([digest, *both]))


def test_an_architecture_merge_that_changes_nothing_says_so(models, tmp_path):
    made = report(tmp_path, "merge", models / "clone_a", models / "clone_b", "--base", models / "clone_b", "--method",
                  "architecture", "--eval-data", models / "pairs.csv", "--eval-limit", 20, "-o", tmp_path / "out")
    assert made["stats"]["layer_winners"] == [-1, -1]
    assert any("No layer swap scored better" in w for w in made["warnings"])


@pytest.mark.parametrize("turned, answers", [       # answer of the base, for so many rows, with this label
    ([(1, 60, 0), (0, 60, 1)], "0% of the rows that have it, and to 100% of the others"),
    # It finds 95% of one class and 60% of the other. Nothing was said about such a base.
    ([(1, 38, 0), (0, 2, 0), (0, 24, 1), (1, 16, 1)], "40% of the rows that have it, and to 95% of the others"),
], ids=["good base", "lopsided base"])
def test_a_layer_swap_says_if_the_labels_seem_turned(models, tmp_path, damaged, turned, answers):
    """Noise in place of a trained layer scored better then, and the report called that an improvement."""
    header, *rows = (models / "pairs.csv").read_text().splitlines()
    answered = {n: [row[:-1] for row in rows if row[-1] == str(n)] for n in (0, 1)}         # clone_a is always right
    (tmp_path / "turned.csv").write_text("\n".join([header, *(
        f"{answered[n].pop()}{label}" for n, count, label in turned for _ in range(count))]))

    def merged(name, data):
        made = report(tmp_path, "merge", models / "clone_a", damaged, "--base", models / "clone_a", "--method",
                      "architecture", "--task", "commit_classification", "--eval-data", data, "--eval-max-length", 64,
                      "-o", tmp_path / name)
        return made["stats"], [w for w in made["warnings"] if "opposite" in w]
    stats, (hint,) = merged("worse", tmp_path / "turned.csv")
    assert stats["layer_winners"] == [-1, 1] and stats["improvement"] > 0
    assert hint.startswith("The swaps that make the model worse may be getting the better scores. The base "
                           f"{models / 'clone_a'} is worse than guessing: it gives the label 1 to {answers}. The labels in "
                           "turned.csv may mean the opposite of what the model learned")
    stats, hints = merged("same", models / "pairs.csv")
    assert stats["layer_winners"] == [-1, -1] and not hints


def test_a_layer_swap_says_if_three_classes_seem_to_have_other_numbers(models, tmp_path):
    header, *rows = (models / "multi.csv").read_text().splitlines()
    (tmp_path / "other.csv").write_text("\n".join([header, *(row[:-1] + str((int(row[-1]) + 1) % 3) for row in rows)]))
    for data, hints in (models / "multi.csv", 0), (tmp_path / "other.csv", 1):
        made = report(tmp_path, "merge", models / "commit_hf", models / "vuln_hf", "--base", models / "commit_hf", "--method",
                      "architecture", "--eval-data", data, "-o", tmp_path / data.stem)
        found = [w for w in made["warnings"] if "in another order than the model" in w]
        assert len(found) == hints and all(w.startswith(
            "The swaps that make the model worse may be getting the better scores. The base "
            f"{models / 'commit_hf'} gives the label ") for w in found), made["warnings"]


def test_architecture_merge_does_not_try_identical_layers(models, tmp_path, damaged):
    """The base is often listed among the models. Swapping in its own layers cost a third of the run."""
    args = ("merge", damaged, models / "clone_b", "--base", damaged, "--method", "architecture",
            "--eval-data", models / "pairs.csv")
    first = report(tmp_path, *args, "-o", tmp_path / "1")
    again = report(tmp_path, *args, "-o", tmp_path / "2")
    assert first["stats"]["swaps_tried"] == 2       # clone_b's two layers, and none of the base's
    assert first["stats"] == again["stats"]
    assert_same(tensors(tmp_path / "1"), tensors(tmp_path / "2"))


def test_a_layer_swap_with_one_model_besides_the_base(models, tmp_path, damaged):
    """It was refused with "A merge needs at least 2 models", although the base of a layer swap is one of them."""
    options = ("--base", damaged, "--method", "architecture", "--eval-data", models / "pairs.csv")
    both = report(tmp_path, "merge", f"{damaged.parent}/./damaged", models / "clone_a", *options, "-o", tmp_path / "both")
    one = report(tmp_path, "merge", models / "clone_a", *options, "-o", tmp_path / "one")
    assert one["stats"]["final_score"] == both["stats"]["final_score"] > both["stats"]["base_score"]
    assert_same(tensors(tmp_path / "one"), tensors(tmp_path / "both"))
    # Most layers are often those of the base, and the card of the first one did not count it.
    for name in ("one", "both"):
        card = (tmp_path / name / "README.md").read_text()
        assert "\n# damaged + clone_a\n\nMade from 2 fine-tuned models with [MergeSE]" in card
        assert "\n\n- damaged\n- clone_a\n\n- Base: damaged\n" in card
    assert "A merge needs at least 2 models" in error("merge", damaged, *options, "-o", tmp_path / "no")


# ---------------------------------------------------------------------------
# Same input, same result
# ---------------------------------------------------------------------------

def test_a_seed_gives_the_same_merge_in_every_process(models, tmp_path):
    """Python orders sets differently in each process. That must not reach the random numbers."""
    code = ("import sys, mergese; mergese.merge_checkpoints(sys.argv[2:4], sys.argv[1], sys.argv[4], "
            "'dare-ties', seed=int(sys.argv[5]))")
    root = Path(__file__).resolve().parents[1]
    jobs = []
    for i, (hash_seed, seed) in enumerate((("1", 3), ("2", 3), ("2", 4))):
        jobs.append(subprocess.Popen(
            [sys.executable, "-c", code, *(str(models / m) for m in ("base", "vuln_hf", "vuln_hf_b")),
             str(tmp_path / str(i)), str(seed)],
            cwd=root, env={**os.environ, "PYTHONHASHSEED": hash_seed, "OMP_NUM_THREADS": "2"}))
    assert [job.wait(timeout=120) for job in jobs] == [0, 0, 0]
    a, b, c = (tensors(tmp_path / str(i)) for i in range(3))
    assert_same(a, b)
    assert any(not torch.equal(a[n], c[n]) for n in a)


def test_the_python_function_checks_its_input(models, tmp_path):
    from mergese import merge_checkpoints
    from mergese_tasks import UserError
    pair, base = [str(models / "clone_a"), str(models / "clone_b")], str(models / "base")
    for args, options in (((pair[:1], base), {}), ((pair, base), {"method": "sum"}),
                          ((pair, base), {"weights": [1, 2, 3]}), ((pair, base), {"method": "architecture"}),
                          # These ended in a ValueError or a TypeError, which does not say what to do.
                          ((pair, base), {"weights": ["a", 1]}), ((pair, base), {"weights": [None, 1]}), ((pair, base), {"weights": 1}),
                          # These gave the base unchanged, or an error from inside PyTorch.
                          ((pair, base), {"trim_percentile": 120}), ((pair, base), {"trim_percentile": float("nan")}),
                          ((pair, base), {"method": "dare-ties", "drop_rate": -0.5}),
                          ((pair, base), {"drop_rate": 0.1}), ((pair, base), {"method": "pcb", "trim_percentile": 20}),
                          ((pair, base), {"method": "wudi", "wudi_steps": 0}), ((pair, base), {"method": "wudi", "wudi_lr": 0}),
                          ((pair, base), {"method": "pcb", "pcb_ratio": 2}), ((pair, base), {"method": "pcb", "pcb_scope": "all"}),
                          ((pair, pair[0]), {"method": "architecture", "eval_data": str(models / "pairs.csv"), "task": "clones"})):
        with pytest.raises(UserError):
            merge_checkpoints(*args, str(tmp_path / "merged"), **options)
    assert not (tmp_path / "merged").exists()
