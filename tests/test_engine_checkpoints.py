"""Checkpoints that hold more than one encoder or classifier, or a classifier that MergeSE cannot use.

LineVul and other training scripts wrap a whole model of transformers in one of their own and save everything: what
they trained, and what came with the wrapped model and never saw a training step.
"""
import argparse
import json
import re
import shutil

import numpy as np
import pytest
import torch
import transformers
from safetensors.torch import save_file

import tiny_models
from mergese_models import LazyTensors, _never_trained, load_model
from test_engine_families import ROWS, config, family
from test_engine_fixtures import assert_same, edit_json, error, report, run, tensors


def part(weights: dict, name: str) -> dict:
    return {n: t for n, t in weights.items() if n.startswith(name)}


def inside(wrapper: str, weights: dict) -> dict:
    return {wrapper + n: t for n, t in weights.items()}


def untrained(folder, seed: int = 0) -> dict:
    """The weights of a new model with the settings of this one, as transformers makes it."""
    torch.manual_seed(seed)
    settings = transformers.AutoConfig.from_pretrained(folder)
    return dict(transformers.AutoModelForSequenceClassification.from_config(settings).state_dict())


def linevul(tuned: dict, new: dict) -> dict:
    """The script's own class is a classifier of transformers, and it trains another one that it wraps."""
    return {**part(new, "roberta."), **part(tuned, "classifier."),
            **inside("encoder.", {**part(tuned, "roberta."), **part(new, "classifier.")})}


def linevul_with_pooler(tuned: dict, new: dict) -> dict:
    """Here the encoder that nobody trained is the larger one."""
    return {**linevul(tuned, new), "roberta.pooler.dense.weight": torch.randn(48, 48),
            "roberta.pooler.dense.bias": torch.zeros(48)}


def graphcodebert(tuned: dict, new: dict) -> dict:
    """The wrapped model brings a classifier of its own, and the script trains another one."""
    return {**inside("encoder.", {**part(tuned, "roberta."), **part(new, "classifier.")}), **part(tuned, "classifier.")}


def codexglue(tuned: dict, new: dict) -> dict:
    """The wrapped model is only an encoder."""
    return {**inside("encoder.", again(tuned, "roberta.", "")), **part(tuned, "classifier.")}


def save(source, target, weights: dict, form: str = "bin"):
    """A copy of a model folder with other weights in it."""
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("*.safetensors", "*.bin"))
    if form == "bin":
        torch.save(weights, target / "pytorch_model.bin")
    else:
        save_file({n: t.clone() for n, t in weights.items()}, target / "model.safetensors", metadata={"format": "pt"})
    return target


# ---------------------------------------------------------------------------
# Which of them counts
# ---------------------------------------------------------------------------

UNTRAINED = {linevul: "`roberta.*` and `encoder.classifier.*`", graphcodebert: "`encoder.classifier.*`",
             linevul_with_pooler: "`roberta.*` and `encoder.classifier.*`"}


def said(caplog) -> list:
    return [r.getMessage() for r in caplog.records if r.name == "mergese"]


def both_scored(folder, original, models) -> list:
    """The reports on a checkpoint and on the plain model that it was made from."""
    return [report(folder.parent, "evaluate", m, "--test-file", models / "single.csv") for m in (folder, original)]


@pytest.mark.parametrize("form", ["bin", "safetensors"])
@pytest.mark.parametrize("layout", UNTRAINED)
def test_only_what_was_trained_is_scored(models, tmp_path, layout, form):
    """MergeSE took the encoder with the shorter name, and the classifier that came first in the file. In these files
    nobody had trained them, and a perfect detector got an F1 of 0."""
    tuned = tensors(models / "vuln_hf")
    folder = save(models / "vuln_hf", tmp_path / "a", layout(tuned, untrained(models / "vuln_hf")), form)
    made, plain = both_scored(folder, models / "vuln_hf", models)
    assert made["confusion"] == plain["confusion"] and made["f1"] > 0.95
    note, *others = made["warnings"]
    assert others == plain["warnings"]
    assert f"also holds the tensors {UNTRAINED[layout]}, which were never trained" in note
    assert "uses `encoder.roberta.*` and `classifier.*`" in note
    assert_same(dict(load_model(str(folder)).state_dict), dict(load_model(str(models / "vuln_hf")).state_dict))


def test_the_trained_classifier_may_have_other_outputs(models, tmp_path):
    """LineVul gives the wrapped model a single output, and its own classifier two."""
    tuned, new = tensors(models / "vuln_hf"), untrained(models / "vuln_hf")
    new.update({"classifier.out_proj.weight": torch.randn(1, 48), "classifier.out_proj.bias": torch.zeros(1)})
    folder = save(models / "vuln_hf", tmp_path / "a", linevul(tuned, new))
    assert report(tmp_path, "evaluate", folder, "--test-file", models / "single.csv")["f1"] > 0.95


@pytest.mark.parametrize("layout", [linevul, graphcodebert])
def test_such_models_are_merged_like_others(models, tmp_path, layout):
    names = ("vuln_hf", "vuln_hf_b")
    pair = [save(models / n, tmp_path / n, layout(tensors(models / n), untrained(models / n, seed)))
            for seed, n in enumerate(names)]
    base = ("--base", models / "base")
    run("merge", *(models / n for n in names), *base, "-o", tmp_path / "wanted")
    text = run("merge", *pair, *base, "-o", tmp_path / "merged", "--json-out", tmp_path / "merged.json")
    assert_same(tensors(tmp_path / "merged"), tensors(tmp_path / "wanted"))
    made = json.loads((tmp_path / "merged.json").read_text())
    left = {s["name"] for s in made["tensors"]["skipped"] if s["reason"] == f"{pair[0]}: never trained"}
    new = untrained(models / "vuln_hf")
    assert left == {*(part(new, "roberta.") if layout is linevul else ()),
                    *inside("encoder.", part(new, "classifier."))}
    checked = report(tmp_path, "inspect", *pair, *base)
    assert checked["verdict"] == "COMPATIBLE"
    for command in (made, checked):
        assert [(str(m) in w, "never trained" in w) for m, w in zip(pair, command["warnings"])] == [(True, True)] * 2
    assert text.count("Warning: ") == 2

    exported = report(tmp_path, "export", pair[0], "-o", tmp_path / "copy")
    assert "never trained" in exported["warnings"][0]
    assert_same(tensors(tmp_path / "copy"), tensors(models / "vuln_hf"))


def again(weights: dict, name: str, other: str) -> dict:
    """The tensors that start with `name` once more under another one, as when a script keeps them in two attributes."""
    return {other + n[len(name):]: t for n, t in part(weights, name).items()}


@pytest.mark.parametrize("copies", [
    lambda t: {**t, **inside("model.", t)},
    lambda t: {**t, **again(t, "classifier.", "head.")},
    lambda t: {**again(t, "classifier.", "head."), **t},
    lambda t: {**again(t, "classifier.out_proj.", "score."), **t},
    lambda t: {**inside("model.", t), **again(t, "roberta.", "encoder."), **again(t, "classifier.", "head.")},
], ids=["everything", "the classifier", "the classifier, and the copy comes first", "its last layer",
        "everything, with other names"])
def test_two_copies_are_as_good_as_one(models, tmp_path, copies):
    """MergeSE compared parts with equal names only, and refused one classifier with two names as two."""
    folder = save(models / "vuln_hf", tmp_path / "a", copies(tensors(models / "vuln_hf")))
    made, plain = both_scored(folder, models / "vuln_hf", models)
    assert made["confusion"] == plain["confusion"] and made["warnings"] == plain["warnings"]


@pytest.mark.parametrize("size", [{"hidden_size": 96, "intermediate_size": 192}, {"num_hidden_layers": 4}],
                         ids=["wider", "deeper"])
@pytest.mark.parametrize("first", ["student", "teacher"])
def test_the_teacher_of_a_smaller_model_is_left_out(models, tmp_path, first, size):
    """A script that trains a small model to do what a large one does can save both. config.json fits only one."""
    settings = transformers.AutoConfig.from_pretrained(models / "vuln_hf", **size)
    torch.manual_seed(0)
    large = transformers.AutoModelForSequenceClassification.from_config(settings).state_dict()
    both = {"student": tensors(models / "vuln_hf"), "teacher": {n: t + 0.001 for n, t in large.items()}}
    order = sorted(both, key=lambda who: who != first)
    folder = save(models / "vuln_hf", tmp_path / "a",
                  {n: t for who in order for n, t in inside(f"{who}.", both[who]).items()})
    made, plain = both_scored(folder, models / "vuln_hf", models)
    assert made["confusion"] == plain["confusion"]
    note, *others = made["warnings"]
    assert others == plain["warnings"]
    assert "holds the tensors `teacher.roberta.*` and `teacher.classifier.*`, which do not fit its config.json" in note
    assert "uses `student.roberta.*` and `student.classifier.*`" in note
    assert {n for n, _ in load_model(str(folder)).left_out} == set(inside("teacher.", both["teacher"]))


def test_two_trained_encoders_are_refused(models, tmp_path):
    """Nothing in the file says which one the training script reads."""
    a, b = (tensors(models / n) for n in ("vuln_hf", "vuln_hf_b"))
    folder = save(models / "vuln_hf", tmp_path / "a", {**a, **inside("teacher.", b)})
    for command in (("evaluate", folder, "--test-file", models / "single.csv"),
                    ("export", folder, "-o", tmp_path / "copy"), ("inspect", folder, models / "vuln_hf_b"),
                    ("merge", folder, models / "vuln_hf_b", "--base", models / "base", "-o", tmp_path / "merged")):
        message = error(*command)
        assert str(folder) in message and "2 encoders, `roberta.*` and `teacher.roberta.*`" in message
        assert "Keep only the tensors of that one." in message


def bias_free(t: dict) -> dict:
    """A classifier after a training with LoRA, which changes no bias."""
    return {n: torch.zeros_like(x) if "classifier" in n and n.endswith("bias") else x for n, x in t.items()}


@pytest.mark.parametrize("change", [dict, bias_free], ids=["trained", "with LoRA, which leaves biases at 0"])
def test_of_two_trained_classifiers_none_is_used(models, tmp_path, change):
    a, b = (change(tensors(models / n)) for n in ("vuln_hf", "vuln_hf_b"))
    folder = save(models / "vuln_hf", tmp_path / "a", {**inside("encoder.", a), **part(b, "classifier.")})
    reason = "it holds 2 classifiers, `encoder.classifier.*` and `classifier.*`, and nothing shows which of them"
    assert reason in error("evaluate", folder, "--test-file", models / "single.csv")
    made = report(tmp_path, "merge", folder, models / "vuln_hf_b", "--base", models / "base", "-o",
                  tmp_path / "merged")
    assert made["head"]["status"] == "none" and reason in made["head"]["reason"]
    assert not part(tensors(tmp_path / "merged"), "classifier")
    left = {s["name"] for s in made["tensors"]["skipped"] if reason in s["reason"]}
    assert left == {n for n in torch.load(folder / "pytorch_model.bin", weights_only=True) if "classifier" in n}


@pytest.mark.parametrize("first", [True, False])
def test_a_few_names_like_those_of_an_encoder_are_none(models, tmp_path, first):
    """The prefix that most names have is that of the encoder, wherever it comes in the file, and however long it is."""
    tuned = tensors(models / "vuln_hf")
    few = inside("a.much.longer.", {n: t + 1 for n, t in part(tuned, "roberta.embeddings.").items()})
    folder = save(models / "vuln_hf", tmp_path / "a", {**few, **tuned} if first else {**tuned, **few})
    opened = load_model(str(folder))
    assert_same(dict(opened.state_dict), dict(load_model(str(models / "vuln_hf")).state_dict))
    assert {n for n, _ in opened.left_out} == set(few)


# What a script calls the model of transformers that it wraps. Some of these could also be the name of a classifier.
WRAPPERS = ("", "module.", "encoder.", "module.encoder.", "classifier.", "cls.", "head.", "module.bert_classifier.")


@pytest.mark.parametrize("wrap", [
    *(lambda t, wrapper=wrapper: inside(wrapper, t) for wrapper in WRAPPERS),
    lambda t: {**inside("encoder.", part(t, "roberta.")), **part(t, "classifier.")},
    lambda t: {("encoder" + n[7:] if n.startswith("roberta.") else n): x for n, x in t.items()},
], ids=[*(f"{wrapper}roberta." for wrapper in WRAPPERS), "only the encoder", "encoder."])
def test_a_wrapper_around_one_model_changes_nothing(models, tmp_path, caplog, wrap):
    folder = save(models / "vuln_hf", tmp_path / "a", wrap(tensors(models / "vuln_hf")))
    opened = load_model(str(folder))
    assert_same(dict(opened.state_dict), dict(load_model(str(models / "vuln_hf")).state_dict))
    assert opened.head is not None and opened.left_out == [] and said(caplog) == []


# ---------------------------------------------------------------------------
# How to tell what was never trained
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["albert", "bert", "gpt2", "plbart", "roberta", "t5", "xlnet", "deberta-v2",
                                  "distilbert", "electra", "mpnet"])
def test_the_first_step_of_a_training_can_be_seen(tmp_path, kind):
    """transformers starts every bias at 0 and every layer norm at 1. That tells new parts from trained ones."""
    torch.manual_seed(0)
    model = transformers.AutoModelForSequenceClassification.from_config(config(kind))
    tokenizer = tiny_models.save_tokenizer(tmp_path / "new")
    model.save_pretrained(tmp_path / "new")
    batch = tokenizer([r[0] for r in ROWS], padding=True, return_tensors="pt")
    model.train()
    model(**batch, labels=torch.tensor([0, 1, 1, 0])).loss.backward()
    torch.optim.AdamW(model.parameters(), lr=1e-5).step()
    model.save_pretrained(tmp_path / "tuned")
    new, tuned = (load_model(str(tmp_path / n)) for n in ("new", "tuned"))
    assert tuned.head.doubts == []
    assert len(new.head.doubts) == (kind != "gpt2"), "the classifier of GPT-2 has no bias"

    both = {**inside("old.", tensors(tmp_path / "new")), **tensors(tmp_path / "tuned")}
    save(tmp_path / "tuned", tmp_path / "both", both)
    if kind == "t5":                        # neither has its encoder, and layer norms alone prove nothing
        assert "2 encoders" in error("export", tmp_path / "both", "-o", tmp_path / "copy")
    elif kind != "gpt2":
        assert_same(dict(load_model(str(tmp_path / "both")).state_dict), dict(tuned.state_dict))


@pytest.mark.parametrize("change, new", [
    ({}, True),
    ({"dense.bias": torch.tensor([0, 1e-9])}, False),
    ({"norm.weight": torch.tensor([1, 0.999])}, False),
    ({"out.weight": torch.tensor([[0.1, 0]])}, False),
], ids=["as it was made", "a bias", "a layer norm", "a weight of 0, which only a merge leaves"])
def test_a_single_value_shows_that_a_part_was_trained(change, new):
    weights = {"dense.weight": torch.ones(2, 2), "dense.bias": torch.zeros(2), "norm.weight": torch.ones(2),
               "out.weight": torch.ones(1, 2), **change}
    read = LazyTensors(weights, weights.get, lambda n: tuple(weights[n].shape))
    assert _never_trained({n: n for n in weights}, read) is new


def test_a_merged_classifier_is_no_new_one(tmp_path):
    """TIES and its like set small values to 0. Of the two biases of a BERT classifier, none may be left."""
    family(tmp_path, "bert")
    for method, *options in (("ties", "--trim-percentile", 90), ("pcb", "--pcb-ratio", 0.001)):
        out = tmp_path / method
        run("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "--method", method, *options,
            "-o", out)
        assert not tensors(out)["classifier.bias"].any()
        assert load_model(str(out)).head is not None


# ---------------------------------------------------------------------------
# Classifiers whose scores can be wrong
# ---------------------------------------------------------------------------

def test_a_classifier_without_biases_is_used_with_a_warning(models, tmp_path):
    """This does not prove that it was never trained: LoRA leaves every bias at 0. MergeSE refused to score such
    detectors, and left their classifiers out of a merge."""
    pair = [save(models / n, tmp_path / n, bias_free(tensors(models / n)), "safetensors")
            for n in ("vuln_hf", "vuln_hf_b")]
    test = ("--task", "vulnerability_detection", "--test-file", models / "single.csv")
    scored = report(tmp_path, "evaluate", pair[0], *test)
    assert scored["f1"] > 0.9
    assert scored["warnings"] == [
        f"{pair[0]}: all biases of `classifier.dense.*` and `classifier.out_proj.*` are 0, as in a new model. That is "
        "normal if the training left them as they were, as LoRA does. Otherwise this part was never trained, and the "
        "scores mean nothing."]
    lent = report(tmp_path, "evaluate", models / "vuln_hf_b", "--head-from", pair[0], *test)
    assert lent["warnings"] == scored["warnings"]
    assert report(tmp_path, "evaluate", pair[0], "--head-from", models / "vuln_hf", *test)["warnings"] == []
    assert report(tmp_path, "export", pair[0], "-o", tmp_path / "copy")["warnings"] == scored["warnings"]

    base = ("--base", models / "base")
    made = report(tmp_path, "merge", *pair, *base, "--method", "average", "-o", tmp_path / "merged")
    checked = report(tmp_path, "inspect", *pair, *base)
    assert made["head"]["status"] == "merged" and checked["verdict"] == "COMPATIBLE"
    for command in (made, checked):
        assert [w.split(": ")[0] for w in command["warnings"]] == list(map(str, pair))
    merged, a, b = (tensors(folder) for folder in (tmp_path / "merged", *pair))
    for n in part(merged, "classifier."):
        assert torch.allclose(merged[n], (a[n] + b[n]) / 2, atol=1e-6), n


@pytest.fixture
def started(models, tmp_path):
    """A pre-trained model with a new classifier that somebody saved once, and two trainings that started from it."""
    start = untrained(models / "vuln_hf")
    save(models / "vuln_hf", tmp_path / "start", start)
    for seed, name in enumerate(("a", "b"), start=1):
        dice = torch.Generator().manual_seed(seed)
        tuned = {n: t + 0.01 * torch.randn(t.shape, generator=dice) for n, t in start.items()}
        save(models / "vuln_hf", tmp_path / name, tuned)
    return tmp_path


def test_a_new_classifier_in_the_base_is_where_the_others_started(started):
    """Then what a model learned is its difference to that one. MergeSE took the whole classifier for it, and TIES set
    most of the merged one to 0."""
    made = report(started, "merge", started / "a", started / "b", "--base", started / "start", "--method", "ties",
                  "--trim-percentile", 50, "-o", started / "merged")
    assert made["head"]["status"] == "merged" and made["warnings"] == []
    start = torch.load(started / "start" / "pytorch_model.bin", weights_only=True)["classifier.dense.weight"]
    difference = tensors(started / "merged")["classifier.dense.weight"] - start
    assert 0 < difference.abs().max() < 0.1 and 0.1 < (difference == 0).float().mean() < 0.5


def test_a_new_classifier_in_the_base_is_not_kept(models, started):
    """It would give random scores."""
    made = report(started, "merge", started / "a", models / "commit_hf", "--base", started / "start", "-o",
                  started / "merged")
    assert made["head"]["status"] == "none" and made["can_evaluate"] is False
    assert not part(tensors(started / "merged"), "classifier")
    left = [s["name"] for s in made["tensors"]["skipped"]
            if s["reason"] == f"{started / 'start'}: classifiers were not merged"]
    assert sorted(left) == sorted(part(untrained(models / "vuln_hf"), "classifier."))


@pytest.mark.parametrize("kind, layer", [("distilbert", "pre_classifier"), ("deberta-v2", "pooler.dense"),
                                         ("bert", "bert.pooler.dense")])
def test_a_layer_that_a_script_does_not_use(models, tmp_path, kind, layer):
    """In LineVul's layout, the script's own class is a classifier of transformers. For these architectures that has two
    layers, and the script replaces only the second one. MergeSE ran what the script trained behind the first one, which
    nobody had trained, and a perfect detector got an F1 of 0."""
    family(tmp_path, kind)
    new = untrained(tmp_path / "a")
    tuned = {**tensors(tmp_path / "a"), **part(new, layer)}
    encoder = f"{kind.partition('-')[0]}."
    test = ("--test-file", models / "single.csv")
    for name, wrapped in (("whole", {**tuned, **part(new, "classifier.")}), ("encoder", part(tuned, encoder))):
        folder = save(tmp_path / "a", tmp_path / f"script-{name}", {
            **new, **part(tuned, "classifier."), **inside("encoder.", wrapped)})
        used = f"encoder.{layer}" if layer.startswith(encoder) else layer
        assert (f"a part of its classifier, `{used}.*`, was never trained (all biases are still 0), so your training "
                "script does not seem to use it, and the rest is one linear layer of 2 x 16, `classifier.*`, which "
                "MergeSE can use if you save it as classifier_head.safetensors, and only if your training script "
                "applies it to the first token") in error("evaluate", folder, *test)

    # Without the other parts, it can come from a training with LoRA that kept this layer as it was.
    folder = save(tmp_path / "a", tmp_path / "lora", {**tuned, "temperature": torch.ones(1)})
    notes = report(tmp_path, "evaluate", folder, *test)["warnings"]
    assert any(f"all biases of `{layer}.*` are 0, as in a new model" in note for note in notes)


@pytest.fixture
def bert(tmp_path):
    """The folder of a BERT classifier: one linear layer that reads the pooler."""
    return family(tmp_path, "bert") / "a"


def test_what_a_linear_layer_of_bert_reads(models, tmp_path, bert):
    """In a script's own class it can read the first token, and its tensors have the same names. If nothing tells that
    transformers made this classifier, MergeSE says how it runs it."""
    test = ("--test-file", models / "single.csv")
    plain = report(tmp_path, "evaluate", bert, *test)
    assert not [w for w in plain["warnings"] if "pooler" in w]
    tuned = tensors(bert)
    copies = [save(bert, tmp_path / "script", tuned), save(bert, tmp_path / "wrapped", {
        **inside("encoder.", {**part(tuned, "bert."), **part(untrained(bert), "classifier.")}),
        **part(tuned, "classifier.")})]
    edit_json(copies[0] / "config.json", architectures=["BertForMaskedLM"])
    for folder in copies:
        made = report(tmp_path, "evaluate", folder, *test)
        assert made["confusion"] == plain["confusion"]
        assert (f"{folder}: its classifier is one linear layer, and MergeSE applies it to the output of the pooler, as "
                "BertForSequenceClassification does. If your training script applies it to the first token, the scores "
                "are wrong. Then save it as classifier_head.safetensors.") in made["warnings"]


def test_a_linear_layer_of_bert_without_a_pooler(models, tmp_path, bert):
    """It cannot have read one. A merge took the pooler of the base for it."""
    pair = [save(bert.parent / n, tmp_path / f"{n}-script", {
        n: t for n, t in tensors(bert.parent / n).items() if "pooler" not in n}) for n in "ab"]
    reason = ("it has one linear layer of 2 x 16, `classifier.*`, which MergeSE can use if you save it as "
              "classifier_head.safetensors, and only if your training script applies it to the first token")
    message = error("evaluate", pair[0], "--test-file", models / "single.csv")
    assert reason in message and "pooler" not in message
    made = report(tmp_path, "merge", *pair, "--base", bert.parent / "base", "-o", tmp_path / "merged")
    assert made["head"]["status"] == "none" and reason in made["head"]["reason"]


def test_a_linear_layer_of_bert_with_another_name(models, tmp_path, bert):
    """Then nothing at all shows what it reads."""
    test = ("--test-file", models / "single.csv")
    folder = save(bert, tmp_path / "script", renamed(tensors(bert), "fc"))
    assert ("it has one linear layer of 2 x 16, `fc.*`, which MergeSE can use if you save it as "
            "classifier_head.safetensors, and only if your training script applies it to the first token; if it "
            "applies it to the output of the pooler, rename it to `classifier.*` instead"
            ) in error("evaluate", folder, *test)


# ---------------------------------------------------------------------------
# Classifiers that MergeSE cannot use, and why
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("layout", [codexglue, graphcodebert])
def test_a_classifier_that_does_not_fit_is_not_replaced_by_a_new_one(models, tmp_path, layout):
    """Both scripts for clone detection train one that reads two pieces of code side by side, so it is twice as wide.
    GraphCodeBERT's files also hold a new one that fits, and MergeSE scored the models with it."""
    tuned, new = tensors(models / "vuln_hf"), untrained(models / "vuln_hf")
    tuned["classifier.dense.weight"] = torch.randn(48, 96)
    a = save(models / "vuln_hf", tmp_path / "a", layout(tuned, new))
    test = ("--test-file", models / "single.csv")
    message = error("evaluate", a, *test)
    assert ("of a kind that MergeSE cannot run: classifier.dense.weight is 48 x 96 instead of 48 x 48, as if it read two "
            "pieces of code side by side.") in message
    assert "classes" not in message, "it has as many outputs as its config.json says"
    # The encoder is as good as ever.
    lent = report(tmp_path, "evaluate", a, "--head-from", models / "vuln_hf", *test)
    assert lent["f1"] > 0.95
    made = report(tmp_path, "merge", a, models / "vuln_hf_b", "--base", models / "base", "-o", tmp_path / "merged")
    assert made["head"]["status"] == "none" and "48 x 96 instead of 48 x 48" in made["head"]["reason"]


def layer(name: str, *shape: int) -> dict:
    return {f"{name}.weight": torch.randn(shape), f"{name}.bias": torch.randn(shape[0])}


def renamed(weights: dict, name: str) -> dict:
    return {n.replace("classifier.", f"{name}."): t for n, t in weights.items()}


@pytest.mark.parametrize("change, settings, reason", [
    (lambda t: {**part(t, "roberta."), **layer("classifier", 2, 48)}, {},
     "it has one linear layer of 2 x 48, `classifier.*`, which MergeSE can use if you save it as "
     "classifier_head.safetensors, and only if your training script applies it to the first token"),
    (lambda t: {**part(t, "roberta."), **layer("model.fc", 5, 48)}, {},
     "it has one linear layer of 5 x 48, `model.fc.*`, which MergeSE can use if you save it"),
    (lambda t: {**inside("encoder.", bias_free(t)), **layer("fc", 2, 48)}, {},
     "it has one linear layer of 2 x 48, `fc.*`, which MergeSE can use if you save it"),
    (lambda t: renamed(t, "clf"), {},
     "it has a classifier like that of RobertaForSequenceClassification, but called `clf.*`, which MergeSE can use if "
     "you rename it to `classifier.*`, and only if your training script runs it in the same way"),
    (lambda t: renamed(t, "model.out_layers"), {},
     "it has a classifier like that of RobertaForSequenceClassification, but called `model.out_layers.*`, which"),
    (lambda t: {**part(t, "roberta."), **layer("classifier", 2, 48), **layer("pre_classifier", 48, 48)}, {},
     "it holds 2 classifiers, `classifier.*` and `pre_classifier.*`, and nothing shows which of them your training "
     "script uses: keep only the tensors of that one, unless it uses them together, which MergeSE cannot do"),
    (lambda t: {**inside("encoder.", bias_free(t)), **layer("fc1", 48, 48), **layer("fc2", 2, 48)}, {},
     "all biases of `encoder.classifier.*` are 0, as in a new model, and your training script seems to use other "
     "tensors, which MergeSE does not know: fc1.weight 48 x 48, fc1.bias 48, fc2.weight 2 x 48 and 1 more"),
    (lambda t: t, {"id2label": {i: f"kind {i}" for i in range(3)}},
     "its classifier has 2 outputs, but its config.json stands for 3 classes: correct id2label there"),
    (lambda t: {n: x[:1] if "out_proj" in n else x for n, x in t.items()}, {},
     "its classifier has 1 output, but its config.json stands for 2 classes: with one entry in id2label there, MergeSE "
     "can merge it, but not score it"),
    (lambda t: {n: x for n, x in t.items() if not n.startswith("classifier.out_proj.")}, {},
     "its classifier is incomplete: classifier.out_proj.weight is missing"),
    (lambda t: {**again(t, "classifier.out_proj.", "score."), **t, "classifier.dense.weight": torch.randn(48, 64)}, {},
     "its classifier is of a kind that MergeSE cannot run: classifier.dense.weight is 48 x 64 instead of 48 x 48"),
    (lambda t: {**part(t, "roberta."), **layer("classifier.fc", 48, 48), **layer("classifier.classifier", 2, 48)}, {},
     "its classifier is of a kind that MergeSE cannot run: classifier.fc.weight is 48 x 48, classifier.fc.bias is 48"),
    (lambda t: {**part(t, "roberta."), **layer("fc1", 48, 48), **layer("fc2", 2, 48)}, {},
     "it is an encoder with tensors that MergeSE does not know: fc1.weight 48 x 48, fc1.bias 48, fc2.weight 2 x 48 "),
    (lambda t: part(t, "roberta."), {}, "it is an encoder without a classifier"),
    (lambda t: t, {"architectures": ["RobertaForTokenClassification"]},
     "it was trained for another kind of task than classifying code"),
], ids=["linear layer", "linear layer with an unknown name", "linear layer next to a new classifier", "other name",
        "unknown name", "two layers in two places", "unknown layers next to a new classifier",
        "other number of classes", "one output", "incomplete", "other kind, and a part of it twice",
        "a part with the name of the whole", "unknown layers", "none", "other task"])
def test_the_reason_against_a_classifier_is_true(models, tmp_path, change, settings, reason):
    """A checkpoint with one linear layer on top was called an encoder without a classifier."""
    folder = save(models / "vuln_hf", tmp_path / "a", change(tensors(models / "vuln_hf")))
    edit_json(folder / "config.json", **settings)
    message = error("evaluate", folder, "--test-file", models / "single.csv")
    assert f"{folder} has no trained classifier that MergeSE can use: " in message and reason in message
    assert ("If it was merged from models that have a classifier" in message) is reason.endswith("without a classifier")
    assert "side by side" not in message
    made = report(tmp_path, "merge", folder, models / "vuln_hf_b", "--base", models / "base", "-o", tmp_path / "merged")
    assert made["head"]["status"] == "none" and reason in made["head"]["reason"]
    exported = report(tmp_path, "export", folder, "-o", tmp_path / "copy")
    assert exported["includes_head"] is False and any(reason in w for w in exported["warnings"])


@pytest.mark.parametrize("kind", ["distilbert", "deberta-v2", "electra", "modernbert"])
def test_one_linear_layer_where_transformers_has_two(models, tmp_path, kind):
    """Its names fit the second one, and the message was that the classifier is incomplete."""
    base = family(tmp_path, kind) / "base"
    folder = save(base, tmp_path / "script", {**tensors(base), **layer("classifier", 2, 16)})
    assert "it has one linear layer of 2 x 16, `classifier.*`, which MergeSE can use if you save it as" in \
        error("evaluate", folder, "--test-file", models / "single.csv")


def test_an_architecture_for_which_transformers_has_no_classifier(tmp_path):
    """CodeGen is one. Its encoder can be merged, and it can have a classifier of a script."""
    settings = transformers.CodeGenConfig(vocab_size=42, n_positions=64, n_embd=16, n_layer=1, n_head=4, rotary_dim=4)
    transformers.AutoModel.from_config(settings).save_pretrained(tmp_path / "a")
    assert load_model(str(tmp_path / "a")).no_head == "it is an encoder without a classifier"
    script = save(tmp_path / "a", tmp_path / "script", {**tensors(tmp_path / "a"), **layer("fc", 2, 16)})
    assert "it has one linear layer of 2 x 16, `fc.*`, which MergeSE can use if" in load_model(str(script)).no_head


def test_the_number_of_classes_of_bert(models, tmp_path, bert):
    """Its classifier is one linear layer, too. That is no reason to have it saved in another way."""
    edit_json(bert / "config.json", id2label={i: f"kind {i}" for i in range(3)})
    assert "its classifier has 2 outputs, but its config.json stands for 3 classes: correct id2label there" in \
        error("evaluate", bert, "--test-file", models / "single.csv")


@pytest.mark.parametrize("name", ["Bert", "Roberta"])
@pytest.mark.parametrize("task", ["TokenClassification", "QuestionAnswering", "MultipleChoice"])
def test_a_classifier_for_another_task_is_not_used(tmp_path, task, name):
    """One that BERT was trained with to label single words has the names and shapes of one for a whole piece of code.
    With RoBERTa it looks like a linear layer on the first token."""
    torch.manual_seed(0)
    getattr(transformers, f"{name}For{task}")(config(name.lower())).save_pretrained(tmp_path / "a")
    opened = load_model(str(tmp_path / "a"))
    assert opened.head is None and opened.no_head == "it was trained for another kind of task than classifying code"


def test_the_advice_for_a_linear_layer_works(models, tmp_path):
    """clone_a is an encoder with such a layer on the first token. Here it is in the same file."""
    folder = save(models / "clone_a", tmp_path / "a", tensors(models / "clone_a"))
    test = ("--test-file", models / "pairs.csv")
    assert "one linear layer of 2 x 48, `classifier.*`" in error("evaluate", folder, *test)
    weights = tensors(models / "clone_a")
    save_file({n: weights[f"classifier.{n}"] for n in ("weight", "bias")}, folder / "classifier_head.safetensors")
    made, wanted = (report(tmp_path, "evaluate", m, *test) for m in (folder, models / "clone_a"))
    assert made["confusion"] == wanted["confusion"]


@pytest.mark.parametrize("name", ["classifier", "model.fc"])
def test_nothing_is_said_about_a_copy_of_the_separate_classifier(models, tmp_path, name):
    """This is how the advice above leaves a checkpoint: the layer is still in it, too."""
    folder = save(models / "clone_a", tmp_path / "a", renamed(tensors(models / "clone_a"), name))
    shutil.copy(models / "clone_a" / "classifier_head.bin", folder)
    made, plain = (report(tmp_path, "evaluate", m, "--test-file", models / "pairs.csv")
                   for m in (folder, models / "clone_a"))
    assert made["confusion"] == plain["confusion"] and made["warnings"] == plain["warnings"]


@pytest.mark.parametrize("name", ["classifier", "model.fc"])
def test_a_separate_classifier_file_wins_and_the_other_one_is_named(models, tmp_path, caplog, name):
    folder = save(models / "vuln_hf", tmp_path / "a", renamed(tensors(models / "vuln_hf"), name))
    save_file({"weight": torch.randn(2, 48), "bias": torch.randn(2)}, folder / "classifier_head.safetensors")
    made = report(tmp_path, "evaluate", folder, "--test-file", models / "single.csv")
    assert (f"also holds the classifier `{name}.*`. MergeSE leaves it out and uses `roberta.*` and "
            "classifier_head.safetensors.") in made["warnings"][0]
    caplog.clear()
    assert load_model(str(folder)).head.kind == "file" and said(caplog) == made["warnings"][:1]


# ---------------------------------------------------------------------------
# What a training saves next to the model
# ---------------------------------------------------------------------------

def optimizer_state(weights: dict) -> dict:
    """That of an optimizer after its first step."""
    parameters = [torch.nn.Parameter(t.clone()) for t in weights.values()]
    optimizer = torch.optim.AdamW(parameters)
    sum(p.sum() for p in parameters).backward()
    optimizer.step()
    return optimizer.state_dict()


def tutorial(weights: dict) -> dict:
    """As in the tutorials of PyTorch. The last loss is a tensor in many scripts."""
    return {"epoch": 3, "model_state_dict": weights, "optimizer_state_dict": optimizer_state(weights),
            "loss": torch.tensor(0.1)}


def lightning(weights: dict) -> dict:
    return {"epoch": 1, "pytorch-lightning_version": "2.5", "state_dict": inside("model.", weights),
            "callbacks": {"ModelCheckpoint": {"best_model_score": torch.tensor(0.9)}},
            "optimizer_states": [optimizer_state(weights)]}


def for_a_restart(weights: dict) -> dict:
    return {"optimizer": optimizer_state(weights), "random": torch.get_rng_state(), "confusion": torch.ones(2, 2),
            "class_weights": torch.tensor([0.2, 0.8]), "model": weights}


@pytest.mark.parametrize("layout, entry", [(tutorial, "model_state_dict"), (lightning, "state_dict"),
                                           (for_a_restart, "model")])
def test_a_training_checkpoint_is_opened(models, tmp_path, layout, entry):
    """MergeSE said that its weights do not belong to its config.json, because "none of the 0 tensors" had a name that
    it knows. They were one level deeper."""
    names = ("vuln_hf", "vuln_hf_b")
    pair = [save(models / n, tmp_path / n, layout(tensors(models / n))) for n in names]
    for folder, name in zip(pair, names):
        assert_same(dict(load_model(str(folder)).state_dict), dict(load_model(str(models / name)).state_dict))
    base = ("--base", models / "base")
    text = run("merge", *pair, *base, "-o", tmp_path / "merged")
    for folder in pair:
        assert f"{folder}: the weights are in the entry `{entry}` of pytorch_model.bin." in text
    assert "Warning" not in text
    run("merge", *(models / n for n in names), *base, "-o", tmp_path / "wanted")
    assert_same(tensors(tmp_path / "merged"), tensors(tmp_path / "wanted"))


def test_weights_count_and_not_an_average_of_them_in_the_same_file(models, tmp_path):
    """Some scripts put the average of the last steps next to the weights, as one more entry."""
    weights = tensors(models / "vuln_hf")
    folder = save(models / "vuln_hf", tmp_path / "a", {**weights, "ema": {n: t / 2 for n, t in weights.items()}})
    assert_same(dict(load_model(str(folder)).state_dict), dict(load_model(str(models / "vuln_hf")).state_dict))


def test_a_checkpoint_with_several_models_is_refused(models, tmp_path, monkeypatch):
    """The advice has to work as it is printed."""
    weights = tensors(models / "vuln_hf")
    folder = save(models / "vuln_hf", tmp_path / "a", {
        "model_state_dict": weights, "ema_state_dict": {n: t / 2 for n, t in weights.items()}, "epoch": 3})
    test = ("--test-file", models / "single.csv")
    message = error("evaluate", folder, *test)
    assert f"{folder}: pytorch_model.bin holds weights in several entries: `model_state_dict`, `ema_state_dict`." in message
    assert message.count("Rename this file to all.bin") == 1
    monkeypatch.chdir(folder)
    (folder / "pytorch_model.bin").rename("all.bin")
    exec(message[message.index("import torch;"):], {})          # noqa: S102 - our own advice
    assert report(tmp_path, "evaluate", folder, *test)["f1"] > 0.95


def test_a_checkpoint_with_the_arguments_of_the_script_is_not_opened(models, tmp_path, monkeypatch):
    """Many scripts save them, or a score of NumPy. To open such a file can run code, so that is up to the person. The advice
    has to work as it is printed."""
    folder = save(models / "vuln_hf", tmp_path / "a", {
        "args": argparse.Namespace(lr=2e-5), "best_f1": np.float64(0.9), "model_state_dict": tensors(models / "vuln_hf")})
    test = ("--test-file", models / "single.csv")
    message = error("evaluate", folder, *test)
    assert "can run code" in message and "If you trust this file" in message
    monkeypatch.chdir(folder)
    (folder / "pytorch_model.bin").rename("all.bin")
    exec(message[message.index("import torch;"):], {})          # noqa: S102 - our own advice
    assert report(tmp_path, "evaluate", folder, *test)["f1"] > 0.95


@pytest.mark.parametrize("saved, there", [
    (lambda t: {}, ""), (lambda t: {"epoch": 3, "optimizer": optimizer_state(t)}, ", only: epoch, optimizer"),
    (lambda t: {"checkpoint": {"model": t}}, ", only: checkpoint"), (lambda t: dict(enumerate(t.values())), ", only: 0, 1, 2 and"),
], ids=["nothing", "an optimizer", "deeper", "tensors without names"])
def test_a_file_without_a_model_says_what_is_in_it(models, tmp_path, saved, there):
    folder = save(models / "vuln_hf", tmp_path / "a", saved(tensors(models / "vuln_hf")))
    message = error("evaluate", folder, "--test-file", models / "single.csv")
    assert f"{folder}: MergeSE finds no weights in pytorch_model.bin{there}" in message and "config.json" not in message


def test_an_adapter_next_to_the_weights_is_named(models, tmp_path):
    """transformers uses both if peft is installed. MergeSE left the adapter out without a word."""
    shutil.copytree(models / "vuln_hf", tmp_path / "a")
    (tmp_path / "a" / "adapter_config.json").write_text('{"peft_type": "LORA"}')
    for command in (("evaluate", tmp_path / "a", "--test-file", models / "single.csv"),
                    ("merge", tmp_path / "a", models / "vuln_hf_b", "--base", models / "base", "-o", tmp_path / "out")):
        assert [w for w in report(tmp_path, *command)["warnings"] if "a also holds a LoRA adapter, which MergeSE does not" in w]


# ---------------------------------------------------------------------------
# Quantized weights
# ---------------------------------------------------------------------------

def bitsandbytes_8(layer: str, t) -> dict:
    top = t.abs().amax(dim=1)
    return {f"{layer}.weight": (t / top[:, None] * 127).round().to(torch.int8), f"{layer}.SCB": top,
            f"{layer}.weight_format": torch.tensor(0, dtype=torch.uint8)}


def bitsandbytes_4(layer: str, t) -> dict:
    return {f"{layer}.weight": torch.zeros(t.numel() // 2, 1, dtype=torch.uint8), f"{layer}.weight.absmax": torch.ones(8),
            f"{layer}.weight.quant_map": torch.ones(16),
            f"{layer}.weight.quant_state.bitsandbytes__nf4": torch.zeros(9, dtype=torch.uint8)}


def gptq(layer: str, t) -> dict:
    return {f"{layer}.qweight": torch.zeros(6, 48, dtype=torch.int32), f"{layer}.scales": torch.ones(1, 48).half(),
            f"{layer}.qzeros": torch.zeros(1, 6, dtype=torch.int32), f"{layer}.g_idx": torch.zeros(48, dtype=torch.int32)}


def quanto(layer: str, t) -> dict:
    return {f"{layer}.weight._data": t.to(torch.int8), f"{layer}.weight._scale": torch.ones(48, 1)}


def floats_of_8_bits(layer: str, t) -> dict:
    return {f"{layer}.weight": t.to(torch.float8_e4m3fn), f"{layer}.weight_scale": torch.ones(1)}


@pytest.mark.parametrize("name", ["clone_a", "vuln_hf"])
@pytest.mark.parametrize("quantize, form", [(bitsandbytes_8, "safetensors"), (bitsandbytes_8, "bin"),
                                            (bitsandbytes_4, "safetensors"), (gptq, "safetensors"),
                                            (quanto, "safetensors"), (floats_of_8_bits, "safetensors"),
                                            (floats_of_8_bits, "bin")])
def test_quantized_weights_are_refused(models, tmp_path, quantize, form, name):
    """Such a model was merged without its main weights, which were taken for counters. Version 2.0.0 merged the whole
    numbers as if they were the weights."""
    short = {}
    for n, t in tensors(models / name).items():
        inner = ".layer." in n and t.dim() == 2
        short.update(quantize(n[:-len(".weight")], t) if inner else {n: t})
    folder = save(models / name, tmp_path / "a", short, form)
    edit_json(folder / "config.json", quantization_config={"quant_method": quantize.__name__})
    for command in (("evaluate", folder, "--test-file", models / "pairs.csv"), ("export", folder, "-o", tmp_path / "x"),
                    ("inspect", folder, models / "clone_b", "--base", models / "base"),
                    ("merge", folder, models / "clone_b", "--base", models / "base", "-o", tmp_path / "out")):
        assert "a: the weights are quantized (8 bits or less for each number)" in error(*command)


def test_quantized_weights_that_belong_to_no_layer(tmp_path):
    """The experts of gpt-oss are stored like this. Such weights of an XLNet have no `.weight` in their names, either."""
    family(tmp_path, "xlnet")
    weights = tensors(tmp_path / "a")
    alone = [n for n, t in weights.items() if ".rel_attn." in n and t.dim() == 3]
    counters = {f"{n}_calls": torch.tensor([3]) for n in alone}
    opened = load_model(str(save(tmp_path / "a", tmp_path / "counted", {**weights, **counters})))
    assert {name for name, _ in opened.left_out} == set(counters), "these are not the weights in a short form"

    short = {n: t for n, t in weights.items() if n not in alone}
    short.update({f"{n}_{part}": torch.zeros(8, dtype=torch.uint8) for n in alone for part in ("blocks", "scales")})
    folder = save(tmp_path / "a", tmp_path / "short", short)
    assert "short: the weights are quantized" in error("merge", folder, tmp_path / "b", "--base", tmp_path / "base",
                                                       "-o", tmp_path / "out")


def test_a_model_that_was_quantized_as_a_whole(models, tmp_path):
    """Nothing is left in it that looks like a weight. MergeSE said that the weights do not belong to its config.json."""
    folder = save(models / "clone_a", tmp_path / "a", {
        n: t.to(torch.float8_e4m3fn) for n, t in tensors(models / "clone_a").items()}, "safetensors")
    assert "a: the weights are quantized" in error("evaluate", folder, "--test-file", models / "pairs.csv")


@pytest.mark.parametrize("norm", [("weight", "bias"), ("gamma", "beta")], ids=["new names", "old names"])
def test_whole_numbers_next_to_the_weights_are_only_counters(models, tmp_path, norm):
    counters = {f"roberta.{n}": torch.tensor([3]) for n in (
        "embeddings.position_ids", "encoder.layer.0.output.dense.calls", "encoder.layer.0.output.LayerNorm.num_batches_tracked")}
    weights = {re.sub(r"(?<=LayerNorm\.)\w+$", lambda m: norm[m[0] in ("bias", "beta")], n): t
               for n, t in tensors(models / "vuln_hf").items()}
    assert f"roberta.embeddings.LayerNorm.{norm[0]}" in weights
    folder = save(models / "vuln_hf", tmp_path / "a", {**weights, **counters})
    opened = load_model(str(folder))
    assert_same(dict(opened.state_dict), dict(load_model(str(models / "vuln_hf")).state_dict))
    assert opened.left_out == [(name, "a fixed counter, not a trained weight") for name in counters]


# ---------------------------------------------------------------------------
# What else is left out
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("change, settings, name", [
    (lambda t: t, {"num_hidden_layers": 1}, "roberta.encoder.layer.1.attention.output.LayerNorm.weight 48, "),
    (lambda t: {**t, "adapter.weight": torch.ones(2, 3)}, {}, "adapter.weight 2 x 3"),
    (lambda t: {**t, **layer("other_task", 5, 48)}, {}, "other_task.weight 5 x 48, other_task.bias 5"),
], ids=["more layers than config.json says", "a part of its own", "a layer for another task"])
def test_what_config_json_has_no_place_for_is_named(models, tmp_path, change, settings, name):
    """evaluate and export left such tensors out without a word."""
    folder = save(models / "vuln_hf", tmp_path / "a", change(tensors(models / "vuln_hf")))
    edit_json(folder / "config.json", **settings)
    for command in (("evaluate", folder, "--test-file", models / "single.csv"),
                    ("export", folder, "-o", tmp_path / "copy")):
        note = report(tmp_path, *command)["warnings"][0]
        assert "also holds tensors that its config.json has no place for: " in note and "the results can differ" in note
        assert name in note


@pytest.mark.parametrize("name", ["loss_fct.weight", "module.criterion.weight", "cross_entropy.weight", "class_weights",
                                  "bce.pos_weight", "classification_loss.weight"])
def test_nothing_is_said_about_how_much_a_loss_counts_each_class(models, tmp_path, caplog, name):
    """Scripts for data with few vulnerable rows save this, too. MergeSE warned that the results can differ, or took it
    for a second classifier."""
    folder = save(models / "vuln_hf", tmp_path / "a", {**tensors(models / "vuln_hf"), name: torch.tensor([0.2, 0.8])})
    opened = load_model(str(folder))
    assert_same(dict(opened.state_dict), dict(load_model(str(models / "vuln_hf")).state_dict))
    assert opened.left_out == [(name, "only used in training")] and said(caplog) == []


def test_a_matrix_in_a_loss_is_named(models, tmp_path):
    """ArcFace is a loss, and what it learns can be all that a script has for a classifier."""
    folder = save(models / "vuln_hf", tmp_path / "a", {
        **part(tensors(models / "vuln_hf"), "roberta."), "loss_fct.W": torch.randn(48, 2)})
    assert "it is an encoder with tensors that MergeSE does not know: loss_fct.W 48 x 2" in \
        error("evaluate", folder, "--test-file", models / "single.csv")


@pytest.mark.parametrize("name, kind, extra", [
    ("RobertaForMaskedLM", "roberta", {"roberta.embeddings.position_ids": torch.arange(66)[None]}),
    ("BertForPreTraining", "bert", {}),
    ("AlbertForPreTraining", "albert", {}),
    ("ElectraForPreTraining", "electra", {}),
    ("DebertaV2ForMaskedLM", "deberta-v2", {"deberta.embeddings.position_embeddings.weight": torch.ones(66, 16)}),
    ("DistilBertForMaskedLM", "distilbert", {}),
    ("MixtralForCausalLM", "mixtral", {}),
    ("MPNetForMaskedLM", "mpnet", {}),
    ("ModernBertForMaskedLM", "modernbert", {}),
    ("NomicBertForMaskedLM", "nomic_bert", {}),
    ("GPT2LMHeadModel", "gpt2", {f"transformer.h.0.attn.{n}": torch.ones(1) for n in ("bias", "masked_bias")}),
    ("XLNetLMHeadModel", "xlnet", {}),
    ("T5ForConditionalGeneration", "t5",
     {"decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight": torch.ones(32, 2)}),
    ("PLBartForConditionalGeneration", "plbart", {"final_logits_bias": torch.ones(1, 42)}),
])
def test_nothing_is_said_about_what_pre_training_leaves_behind(tmp_path, caplog, name, kind, extra):
    """No classifier uses a language-model head, and the scores do not depend on it."""
    if not hasattr(transformers, name):
        pytest.skip(f"transformers {transformers.__version__} does not have it yet")
    torch.manual_seed(0)
    model = getattr(transformers, name)(config(kind))
    model.save_pretrained(tmp_path / "saved")
    folder = save(tmp_path / "saved", tmp_path / "a", {**model.state_dict(), **extra})
    alone = load_model(str(folder))
    assert alone.head is None and alone.no_head == (
        "it has an encoder and a decoder, but no classifier" if name in ("T5ForConditionalGeneration",
                                                                        "PLBartForConditionalGeneration") else
        "it is an encoder without a classifier")
    save_file({"weight": torch.randn(2, 16), "bias": torch.randn(2)}, folder / "classifier_head.safetensors")
    assert load_model(str(folder)).head is not None
    assert said(caplog) == []
    assert not [why for _, why in alone.left_out if "not a tensor that MergeSE knows" in why]
