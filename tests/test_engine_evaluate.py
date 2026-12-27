"""Scoring a model: what `mergese evaluate` accepts, what it refuses, and the numbers it gives."""
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

import mergese
import mergese_data
import mergese_models
from mergese_models import Head, names_of_classes
from test_engine_fixtures import by_hand, edit_json, error, f1, report, rewrite, run


@pytest.fixture
def sheet(models, tmp_path):
    """Write a small CSV file: `sheet(rows, header, ...)`. The rows start from ten that are right."""
    with open(models / "pairs.csv", newline="", encoding="utf-8") as f:
        good = list(csv.reader(f))[1:11]

    def write(change=lambda rows: rows, header=("code1", "code2", "label"), encoding="utf-8"):
        path = tmp_path / "test.csv"
        with open(path, "w", newline="", encoding=encoding) as f:
            csv.writer(f).writerows([list(header), *change([list(r) for r in good])])
        return path
    return write


def replace(row, column, value):
    """A change to one cell. Rows are numbered as in a spreadsheet, with the header as row 1."""
    def change(rows):
        rows[row - 2][column] = value
        return rows
    return change


# ---------------------------------------------------------------------------
# Only trained classifiers are scored
# ---------------------------------------------------------------------------

def test_a_model_without_a_classifier_is_refused(models):
    """transformers adds a random classifier, and `evaluate` printed its score as if it meant something."""
    message = error("evaluate", models / "base", "--test-file", models / "pairs.csv")
    assert "no trained classifier" in message and "--head-from" in message


def test_head_from_borrows_a_trained_classifier(models, tmp_path):
    """clone_a without its classifier, and with that of clone_a again, is clone_a."""
    shutil.copytree(models / "clone_a", tmp_path / "bare")
    (tmp_path / "bare" / "classifier_head.bin").unlink()
    own = report(tmp_path, "evaluate", models / "clone_a", "--test-file", models / "pairs.csv")
    lent = report(tmp_path, "evaluate", tmp_path / "bare", "--head-from", models / "clone_a",
                  "--test-file", models / "pairs.csv")
    assert own["head"] == "own" and lent["head"] == f"from:{models / 'clone_a'}"
    assert lent["f1"] == own["f1"] > 0.95 and lent["confusion"] == own["confusion"]


def test_head_from_reads_classifiers_inside_a_model(models, tmp_path):
    from transformers import RobertaForSequenceClassification
    bare = tmp_path / "bare"
    RobertaForSequenceClassification.from_pretrained(models / "commit_hf").roberta.save_pretrained(bare)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(models / "base" / name, bare / name)
    own = report(tmp_path, "evaluate", models / "commit_hf", "--test-file", models / "multi.csv")
    lent = report(tmp_path, "evaluate", bare, "--head-from", models / "commit_hf", "--test-file",
                  models / "multi.csv")
    assert lent["confusion"] == own["confusion"]


@pytest.mark.parametrize("lender, reason", [("base", "no trained classifier that MergeSE can use"),
                                            ("small", "hidden size")])
def test_head_from_has_to_fit(models, tmp_path, lender, reason):
    if lender == "small":
        from transformers import RobertaConfig, RobertaForSequenceClassification
        config = RobertaConfig.from_pretrained(models / "base", hidden_size=24)
        RobertaForSequenceClassification(config).save_pretrained(tmp_path / "small")
    source = models / "base" if lender == "base" else tmp_path / "small"
    assert reason in error("evaluate", models / "clone_a", "--head-from", source, "--test-file",
                           models / "pairs.csv")


def test_an_incomplete_model_is_refused(models, tmp_path):
    """transformers fills in missing tensors with random numbers, too."""
    from safetensors.torch import load_file, save_file
    shutil.copytree(models / "clone_a", tmp_path / "a")
    weights = load_file(tmp_path / "a" / "model.safetensors")
    del weights["encoder.layer.1.attention.self.query.weight"]
    save_file(weights, tmp_path / "a" / "model.safetensors", metadata={"format": "pt"})
    message = error("evaluate", tmp_path / "a", "--test-file", models / "pairs.csv")
    assert "incomplete" in message and "encoder.layer.1.attention.self.query.weight" in message


def test_a_model_that_gives_nan_is_refused(models, tmp_path):
    rewrite(models / "clone_a", tmp_path / "a", lambda n, t: (n, t * float("nan")))
    assert "not numbers" in error("evaluate", tmp_path / "a", "--test-file", models / "pairs.csv")


# ---------------------------------------------------------------------------
# CSV files as people have them
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("change, options", [
    (lambda rows: rows, {"encoding": "utf-8-sig"}),                 # Excel's invisible mark
    (lambda rows: [[a, b, f" {n}"] for a, b, n in rows], {}),
    (lambda rows: [[a, b, f"{n}.0"] for a, b, n in rows], {}),
    # more than the 131072 characters that Python's csv module allows by default
    (lambda rows: [[a + " x" * 100_000, b, n] for a, b, n in rows[:2]] + rows[2:], {}),
    (lambda rows: rows[:5] + [["", "", ""], []] + rows[5:], {}),
    (lambda rows: rows, {"header": ("Code1", " code2 ", "LABEL")}),
    (lambda rows: rows, {"header": ("func1", "func2", "target")}),
], ids=["byte order mark", "space before label", "1.0", "long code", "blank rows", "header in capitals", "other names"])
def test_usual_csv_files_are_read(models, tmp_path, sheet, change, options):
    made = report(tmp_path, "evaluate", models / "clone_a", "--test-file", sheet(change, **options))
    assert made["n_examples"] == 10 and made["accuracy"] >= 0.8


@pytest.mark.parametrize("change, options, expected", [
    (replace(4, 2, ""), {}, ["row 4", "label is empty"]),
    (replace(5, 2, "clone"), {}, ["row 5", '"clone"', "0 or 1"]),
    (replace(6, 2, "5"), {}, ["row 6", "label is 5", "0 or 1"]),
    (replace(6, 2, "-1"), {}, ["row 6", '"-1" is not a class number']),
    (replace(6, 2, "0.5"), {}, ["row 6", '"0.5"']),
    (lambda rows: [*rows[:3], rows[3][:1], *rows[4:]], {}, ["row 5", "only 1 of the 3 cells"]),
    (lambda rows: [[*r[:2], "x", r[2]] for r in rows], {}, ["row 2", "double quotes"]),
    (lambda rows: rows, {"header": ("code1", "code2", "answer")}, ["no column called label", "answer"]),
    (lambda rows: rows, {"header": ("a", "b", "label")}, ["code,label", "a, b"]),
    (lambda rows: [[*r, "0"] for r in rows], {"header": ("code1", "code2", "label", "label")}, ["more than one column called label"]),
    (lambda rows: [], {}, ["empty", "no labelled rows"]),
    (replace(3, 0, "naïve"), {"encoding": "latin-1"}, ["UTF-8", "row 3"]),
    (lambda rows: rows, {"encoding": "utf-16"}, ["UTF-8"]),
], ids=["no label", "word as label", "unknown class", "negative", "fraction", "missing cells",
        "unquoted commas", "no label column", "no code column", "two label columns", "only a header", "latin-1", "utf-16"])
def test_csv_mistakes_are_named_with_their_row(models, sheet, change, options, expected):
    """All of these ended in a traceback, or in a score of rows that were never read."""
    message = error("evaluate", models / "clone_a", "--test-file", sheet(change, **options))
    assert all(part in message for part in expected), message


def test_an_empty_file_and_a_missing_file(models, tmp_path):
    (tmp_path / "empty.csv").write_text("")
    assert "empty.csv is empty" in error("evaluate", models / "clone_a", "--test-file",
                                         tmp_path / "empty.csv")
    assert "nowhere.csv" in error("evaluate", models / "clone_a", "--test-file", tmp_path / "nowhere.csv")


def test_only_the_first_mistakes_are_listed(models, sheet):
    message = error("evaluate", models / "clone_a", "--test-file",
                    sheet(lambda rows: [[a, b, "?"] for a, b, _ in rows]))
    assert "10 rows" in message and "and 5 more" in message and "row 7" not in message


@pytest.mark.parametrize("name, rows", [("vuln_hf", "single.csv"), ("clone_a", "pairs.csv")],
                         ids=["classifier inside", "separate classifier"])
def test_labels_may_be_class_names(models, tmp_path, name, rows):
    shutil.copytree(models / name, tmp_path / "named")
    edit_json(tmp_path / "named" / "config.json", id2label={"0": "no", "1": "yes"}, label2id={"no": 0, "yes": 1})
    words = relabelled(models / rows, tmp_path / "words.csv", ["no", "Yes"])
    made = report(tmp_path, "evaluate", tmp_path / "named", "--test-file", words)
    assert made["f1"] > 0.95 and made["label_names"] == {"0": "no", "1": "yes"}


@pytest.mark.parametrize("name, rows, names", [
    # A classifier file with two outputs, next to the config.json of an encoder that once had three classes.
    ("clone_a", "pairs.csv", {"0": "bad", "1": "fair", "2": "good"}),
    # These are counted from 1. Nobody can tell whether output 1 is called safe or vulnerable.
    ("vuln_hf", "single.csv", {"1": "safe", "2": "vulnerable"}),
], ids=["another classifier", "counted from 1"])
def test_class_names_that_do_not_fit_are_ignored(models, tmp_path, name, rows, names):
    shutil.copytree(models / name, tmp_path / "a")
    edit_json(tmp_path / "a" / "config.json", id2label=names, label2id={n: int(i) for i, n in names.items()})
    turned = relabelled(models / rows, tmp_path / "turned.csv", ["1", "0"])
    for data, score in ((models / rows, 1), (turned, 0)):
        made = report(tmp_path, "evaluate", tmp_path / "a", "--test-file", data)
        assert made["f1"] == pytest.approx(score, abs=0.05) and made["positive_class"] == {"label": 1, "name": None, "in_data": "1"}
        assert "label_names" not in made and not any("calls class" in w for w in made["warnings"])


def test_two_names_for_three_outputs():
    """If config.json also says "num_labels": 3, transformers 5 does without the names. Here they gave a KeyError."""
    assert names_of_classes({"id2label": {"0": "1", "1": "0"}}, 3) == {}


def renumbered(source, target, order, names):
    """A copy of a model with its outputs in another order, and `names` for them in config.json."""
    rewrite(source, target, lambda name, t: (name, t[order] if name.startswith("classifier.out_proj.") else t))
    if (target / "classifier_head.bin").exists():
        head = torch.load(target / "classifier_head.bin", weights_only=True)
        head["classifier"] = {n: t[order] for n, t in head["classifier"].items()}
        torch.save(head, target / "classifier_head.bin")
    edit_json(target / "config.json", id2label={str(i): name for i, name in enumerate(names)},
              label2id={name: i for i, name in enumerate(names)})
    return target


def relabelled(source, target, names):
    """A copy of a CSV file in which `names[n]` takes the place of label n."""
    with open(source, newline="") as f:
        header, *rows = csv.reader(f)
    with open(target, "w", newline="") as f:
        csv.writer(f).writerows([header, *([*code, names[int(n)]] for *code, n in rows)])
    return target


@pytest.mark.parametrize("name, rows, order, names", [
    ("vuln_hf", "single.csv", [1, 0], ["1", "0"]), ("commit_hf", "multi.csv", [2, 0, 1], ["2", "0", "1"]),
    ("vuln_hf", "single.csv", [1, 0], ["1.0", "0.0"]), ("commit_hf", "multi.csv", [2, 0, 1], ["2.0", "0.0", "1.0"]),
    ("vuln_hf", "single.csv", [1, 0], ["True", "False"]), ("clone_a", "pairs.csv", [1, 0], ["true", "false"]),
])
def test_classes_that_are_numbered_in_another_order(models, tmp_path, name, rows, order, names):
    """`{label: i for i, label in enumerate(data.label.unique())}` in a training script gives {0: "1", 1: "0"}
    when the first row is a 1. The numbers were taken for places, and a perfect model scored 0."""
    plain = report(tmp_path, "evaluate", models / name, "--test-file", models / rows)
    model = renumbered(models / name, tmp_path / "model", order, names)
    made = report(tmp_path, "evaluate", model, "--test-file", models / rows)
    same = ("f1", "confusion", "per_class", "mode")
    assert {k: made[k] for k in same} == {k: plain[k] for k in same} and made["f1"] > 0.95
    told = [w for w in made["warnings"] if f"in this order: {', '.join(names)} (id2label" in w]
    assert len(told) == 1, "nobody is told how the labels were read"
    assert ("True counts as 1 and False as 0." in told[0]) == (names[0].lower() == "true")
    if len(names) > 2:
        return
    # The class with the number 1 is the one that is called 1 or True, and not the second one.
    called = {str(n): names[order.index(n)] for n in (0, 1)} if "." not in names[0] and names[0] != "1" else {}
    assert made["positive_class"] == {"label": 1, "name": called.get("1"), "in_data": "1"} and made.get("label_names", {}) == called
    # The words of the data mean the same as its numbers, and need no explanation if they are names of the model.
    words = relabelled(models / rows, tmp_path / "words.csv", ["False", "True"])
    spelled = report(tmp_path, "evaluate", model, "--test-file", words)
    assert {k: spelled[k] for k in same} == {k: plain[k] for k in same}
    assert any("in this order" in w for w in spelled["warnings"]) == (not called)


@pytest.mark.parametrize("name, rows, said", [("vuln_hf", "single.csv", "10"), ("commit_hf", "multi.csv", "201")])
def test_classes_that_are_called_by_their_own_numbers(models, tmp_path, name, rows, said):
    """A model whose config.json has {"0": "0", "1": "1"} for names, and data whose classes are called 1 and 0, in this
    order. A script can have taken the labels for names, or its data had these names. Each time, the model knows all
    answers, but if MergeSE guesses, it scores 0 in one of the two cases."""
    model = renumbered(models / name, tmp_path / "model", list(range(len(said))), sorted(said))
    with open(models / rows, newline="") as f:
        header, *found = csv.reader(f)
    with open(tmp_path / "labels.csv", "w", newline="") as f:       # the model learned the labels in this file
        csv.writer(f).writerows([[*header, "label_name"], *([*code, n, said[int(n)]] for *code, n in found)])
    with open(tmp_path / "names.csv", "w", newline="") as f:        # and the names in this one
        csv.writer(f).writerows([[*header, "label_name"], *([*code, said.index(n), n] for *code, n in found)])
    for file in ("labels.csv", "names.csv"):
        message = error("evaluate", model, "--test-file", tmp_path / file)
        assert "not clear which class of the model the label" in message and "in the column label." in message
    # What the message advises is enough.
    corrected = shutil.copytree(model, tmp_path / "corrected")
    edit_json(corrected / "config.json", id2label=json.loads(re.search('"id2label": ({.*?})', message)[1]))
    task = ("--task", "vulnerability_detection" if len(said) == 2 else "commit_classification")
    made = report(tmp_path, "evaluate", corrected, "--test-file", tmp_path / "labels.csv", *task)
    assert made["f1"] > 0.95 and not made["warnings"] and "label_names" not in made
    if made["mode"] == "binary":                        # the F1 of the class that has the label 1 in the data
        assert made["positive_class"] == {"label": 0, "name": None, "in_data": "1"}
    # This file has the names of names.csv in the column label. The scores are those of a model without names.
    plain = report(tmp_path, "evaluate", models / name, "--test-file", models / rows, *task)
    same = report(tmp_path, "evaluate", model, "--test-file", models / rows, *task)
    assert {**plain, "model": "", "elapsed_sec": 0} == {**same, "model": "", "elapsed_sec": 0} and same["f1"] > 0.95


def test_a_layer_swap_knows_the_order_of_the_classes(models, tmp_path):
    base = renumbered(models / "vuln_hf", tmp_path / "base", [1, 0], ["True", "False"])
    made = report(tmp_path, "merge", models / "vuln_hf", models / "vuln_hf_b", "--base", base,
                  "--method", "architecture", "--eval-data", models / "single.csv", "-o", tmp_path / "out")
    assert made["stats"]["base_score"] > 0.95


def test_classes_with_other_numbers_for_names(models, tmp_path):
    """Kinds of weaknesses go by CWE numbers, and that is what the test data holds."""
    model = renumbered(models / "commit_hf", tmp_path / "model", [0, 1, 2], ["79", "89", "125"])
    rows = relabelled(models / "multi.csv", tmp_path / "cwe.csv", ["79", "89", "125"])
    made = report(tmp_path, "evaluate", model, "--test-file", rows)
    assert made["f1"] > 0.95 and made["label_names"] == {"0": "79", "1": "89", "2": "125"}
    message = error("evaluate", model, "--test-file", models / "multi.csv")
    assert "labels must be its class names (79, 89, 125)" in message and "0 to 2" not in message


def test_classes_that_differ_only_in_upper_and_lower_case(models, tmp_path):
    """Type names do: list and List, dict and Dict. The last one won, and a perfect model scored 0.56."""
    names = ["list", "List", "None"]
    plain = report(tmp_path, "evaluate", models / "commit_hf", "--test-file", models / "multi.csv")
    model = renumbered(models / "commit_hf", tmp_path / "model", [0, 1, 2], names)
    for spelling in (names, ["list", "List", "none"]):          # there is only one class called None
        rows = relabelled(models / "multi.csv", tmp_path / "types.csv", spelling)
        made = report(tmp_path, "evaluate", model, "--test-file", rows)
        assert made["confusion"] == plain["confusion"] and made["f1"] == plain["f1"]
    for unknown in ("LIST", "Tuple"):
        rows = relabelled(models / "multi.csv", tmp_path / "types.csv", ["list", "List", unknown])
        assert f'the label "{unknown}" is not the name of a class' in error("evaluate", model, "--test-file", rows)


@pytest.mark.parametrize("names, spelling, both_ways", [
    (["1", "2", "3"], ["1", "2", "3"], False), (["1", "2", "3"], ["1.0", "2.0", "3.0"], False),
    (["-1", "0", "1"], ["-1", "0", "1"], False), (["-1", "0", "1"], ["-1.0", "0.0", "1.0"], False),
    (["1.0", "2.0", "9.0"], ["1", "2", "9"], False),
    (["none", "1", "2"], ["0", "1", "2"], False),
    (["2", "1", "7"], ["2", "1", None], True), (["none", "2", "1"], [None, "2", "1"], True),
])
def test_class_names_of_which_some_are_numbers(models, tmp_path, names, spelling, both_ways):
    """A number in the file is the name of a class, if classes have such names. If it could also be the place of a
    class, somebody has to be told how it was read."""
    with open(models / "multi.csv", newline="") as f:
        header, *rows = csv.reader(f)
    with open(tmp_path / "some.csv", "w", newline="") as f:
        csv.writer(f).writerows([header, *(row for row in rows if spelling[int(row[-1])] is not None)])
    plain = report(tmp_path, "evaluate", models / "commit_hf", "--test-file", tmp_path / "some.csv")
    model = renumbered(models / "commit_hf", tmp_path / "model", [0, 1, 2], names)
    made = report(tmp_path, "evaluate", model, "--test-file", relabelled(tmp_path / "some.csv", tmp_path / "named.csv", spelling))
    assert made["confusion"] == plain["confusion"] and made["f1"] == plain["f1"]
    assert any("taken for these names" in w for w in made["warnings"]) is both_ways


def test_a_number_that_is_no_class_name(models, tmp_path):
    """0 and 1 are names here, so 2 cannot be a place."""
    model = renumbered(models / "commit_hf", tmp_path / "model", [0, 1, 2], ["-1", "0", "1"])
    message = error("evaluate", model, "--test-file", models / "multi.csv")
    assert 'the label "2" is not the name of a class' in message and "its class names (-1, 0, 1)" in message


@pytest.mark.parametrize("name, rows, last", [("vuln_hf", "single.csv", 2), ("commit_hf", "multi.csv", 3)])
def test_labels_that_start_at_1(models, tmp_path, name, rows, last):
    """The advice was to delete the rows with the last label. What was left got a wrong score."""
    path = relabelled(models / rows, tmp_path / "from1.csv", ["1", "2", "3"])
    message = error("evaluate", models / name, "--test-file", path)
    assert "numbered from 1" in message and "Subtract 1 from every label" in message and "delete" not in message
    with open(path, newline="") as f:
        kept = [row for row in csv.reader(f) if row[-1] != str(last)]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(kept)
    made = report(tmp_path, "evaluate", models / name, "--test-file", path)
    assert any(("belongs to class 1." if last == 2 else "None of the") in w for w in made["warnings"])


def one_output(source, target):
    """A classifier with a single output, which is how the CodeXGLUE script for Devign trains."""
    rewrite(source, target, lambda name, t: (name, t[1:] if name.startswith("classifier.out_proj.") else t))
    edit_json(target / "config.json", id2label={"0": "LABEL_0"}, label2id={"LABEL_0": 0})
    return target


def test_a_model_with_one_output_cannot_be_scored(models, tmp_path):
    """The message was about the labels: "whole numbers from 0 to 0. Fix these rows or delete them"."""
    message = error("evaluate", one_output(models / "vuln_hf", tmp_path / "a"), "--test-file", models / "single.csv")
    assert "does not choose one class per example" in message and "row" not in message


@pytest.mark.parametrize("kind", ["regression", "multi_label_classification"])
def test_a_model_that_was_not_trained_to_choose_cannot_be_scored(models, tmp_path, kind):
    """The highest of its outputs is not its answer. transformers writes into config.json what a model was trained for."""
    folder = tmp_path / "a"
    shutil.copytree(models / "vuln_hf", folder)
    edit_json(folder / "config.json", problem_type=kind)
    message = error("evaluate", folder, "--test-file", models / "single.csv")
    assert f'does not choose one class per example (its config.json says "problem_type": "{kind}")' in message
    edit_json(folder / "config.json", problem_type="single_label_classification")
    assert f1(tmp_path, folder, models / "single.csv") > 0.95


def test_the_python_function_checks_its_settings(models):
    """metric="binary_f1" returned the macro F1 under that name, and a misspelt task counted as none."""
    from mergese import evaluate_model
    from mergese_tasks import UserError
    for options, words in (({"metric": "binary_f1"}, "'auto', 'binary', 'macro'"), ({"task": "comit_classification"}, "'commit_classification'"),
                           ({"batch_size": 0}, "--batch-size"), ({"max_length": 2}, "--max-length"), ({"limit": -1}, "--limit")):
        with pytest.raises(UserError) as e:
            evaluate_model(str(models / "vuln_hf"), str(models / "single.csv"), **options)
        assert words in e.value.format_message(), e.value


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_three_classes_get_the_macro_f1(models, tmp_path):
    """With the default task this was a traceback about labels in {0, 1}."""
    made = report(tmp_path, "evaluate", models / "commit_hf", "--test-file", models / "multi.csv")
    assert made["mode"] == "macro" and made["num_classes"] == 3
    assert made["f1"] == pytest.approx(sum(c["f1"] for c in made["per_class"].values()) / 3)
    assert any("macro F1" in w for w in made["warnings"])
    assert "two classes" in error("evaluate", models / "commit_hf", "--test-file", models / "multi.csv",
                                  "--metric", "binary")


def test_the_main_score_says_which_class_it_is_about(models, tmp_path):
    """Two detectors with the same answers looked 0.14 apart, because one numbers its classes the other way round. So it
    is the class that the data calls 1."""
    test = ("--test-file", "bundled://clcdsa", "--limit", 80)
    made = {}
    for clone, order, names in ((1, [0, 1], ["not_clone", "clone"]), (0, [1, 0], ["clone", "not_clone"])):
        model = renumbered(models / "clone_a", tmp_path / names[0], order, names)
        made[clone] = report(tmp_path, "evaluate", model, *test)
        assert f"(F1 of class {clone}, clone)" in run("evaluate", model, *test)
        assert made[clone]["positive_class"] == {"label": clone, "name": "clone", "in_data": "1"}
        assert made[clone]["f1"] == made[clone]["per_class"][str(clone)]["f1"]
    same = ("f1", "precision", "recall", "accuracy")
    assert [made[0][key] for key in same] == [made[1][key] for key in same]
    assert made[0]["per_class"]["1"]["f1"] != made[0]["f1"]


def test_words_as_labels_do_not_say_which_class_the_main_score_is_about(models, tmp_path):
    """Then it is class 1 of the model, and nobody was told. So one of two models with the same answers looked better."""
    with open(mergese_data.sample("clcdsa"), newline="") as f:
        _, *rows = csv.reader(f)
    called = ["different", "clone"]
    for name, header, labels in (("words.csv", ["label"], lambda n: [called[n]]),
                                 ("advised.csv", ["label", "label_name"], lambda n: [n, called[n]])):
        with open(tmp_path / name, "w", newline="") as f:
            csv.writer(f).writerows([["code1", "code2", *header], *([*code, *labels(int(n))] for *code, n in rows[:80])])
    plain, turned = (renumbered(models / "clone_a", tmp_path / f"model {names[0]}", order, names)
                     for order, names in (([0, 1], called), ([1, 0], called[::-1])))

    def scored(model, file, *options):
        made = report(tmp_path, "evaluate", model, "--test-file", tmp_path / file, *options)
        return made["f1"], (made.get("positive_class") or {}).get("name"), [w for w in made["warnings"] if "about class" in w]
    note = ("No label in words.csv is 1, so F1, precision and recall are about class 1 ({}) of {}. Another model can have another "
            "class 1, and then their scores cannot be compared. To have one class for all models, use the labels 0 and 1, and "
            "say in a column label_name what they mean.")
    first, second = scored(plain, "words.csv"), scored(turned, "words.csv")
    assert (first[1:], second[1:]) == (("clone", [note.format("clone", plain)]), ("different", [note.format("different", turned)]))
    assert first[0] != second[0]
    # A borrowed classifier brings its own class 1.
    assert scored(plain, "words.csv", "--head-from", turned)[1:] == second[1:]
    # What the note advises is enough. And a mean over both classes is the same for all models anyway.
    assert scored(plain, "advised.csv") == scored(turned, "advised.csv") == (first[0], "clone", [])
    assert scored(plain, "words.csv", "--metric", "macro") == scored(turned, "words.csv", "--metric", "macro")
    assert scored(plain, "words.csv", "--metric", "macro")[1:] == (None, [])
    # A layer swap keeps what improves this score.
    made = report(tmp_path, "merge", plain, turned, "--base", turned, "--method", "architecture", "--eval-data",
                  tmp_path / "words.csv", "--eval-limit", 40, "-o", tmp_path / "out")
    assert note.format("different", turned) in made["warnings"]


@pytest.mark.parametrize("names, labels, told", [
    (["safe", "vulnerable"], ["safe", "vulnerable"], True), (["79", "89"], ["79", "89"], True),
    (["safe", "vulnerable"], ["False", "True"], False), (["False", "True"], ["false", "true"], False),
    (["safe", "vulnerable"], ["0", "1.0"], False), (["none", "1"], ["none", "1"], False),
    (["safe", "vulnerable"], ["vulnerable", "vulnerable"], False),          # one class: the score means nothing anyway
])
def test_who_is_told_what_the_main_score_is_about(models, tmp_path, names, labels, told):
    model = renumbered(models / "vuln_hf", tmp_path / "model", [0, 1], names)
    rows = relabelled(models / "single.csv", tmp_path / "rows.csv", labels)
    made = report(tmp_path, "evaluate", model, "--test-file", rows, "--task", "vulnerability_detection")
    assert ["No label in rows.csv is 1" in w for w in made["warnings"]] == ([True] if told else [False] * len(made["warnings"]))
    in_data = names[1] if told or set(labels) == {names[1]} else "1"
    assert made["positive_class"] == {"label": 1, "name": names[1], "in_data": in_data}


def test_a_layer_swap_improves_the_same_score(models, tmp_path):
    """The F1 of what the data calls 1, however the models number their classes."""
    scores = []
    for order, names in ([0, 1], ["not_clone", "clone"]), ([1, 0], ["clone", "not_clone"]):
        a, b = (renumbered(models / name, tmp_path / names[0] / name, order, names) for name in ("clone_a", "clone_b"))
        made = report(tmp_path, "merge", a, b, "--base", a, "--method", "architecture", "--eval-data",
                      "bundled://clcdsa", "--eval-limit", 40, "-o", tmp_path / names[0] / "out")
        scores.append([made["stats"][key] for key in ("base_score", "final_score")])
    assert scores[0] == scores[1]


def test_the_class_of_the_main_score_without_a_name(models, tmp_path):
    test = ("--test-file", models / "pairs.csv")
    assert report(tmp_path, "evaluate", models / "clone_a", *test)["positive_class"] == {"label": 1, "name": None, "in_data": "1"}
    assert "(F1 of class 1)" in run("evaluate", models / "clone_a", *test)
    # A mean over all classes is about none of them.
    assert "positive_class" not in report(tmp_path, "evaluate", models / "clone_a", *test, "--metric", "macro")
    # If the model has no names, those of the data say what is meant.
    made = report(tmp_path, "evaluate", models / "clone_a", "--test-file", "bundled://clcdsa", "--limit", 8)
    assert made["positive_class"] == {"label": 1, "name": "clone", "in_data": "1"}
    assert [*made["label_names"].items()] == [("0", "not_clone"), ("1", "clone")]       # the first row is a clone


def test_labels_that_seem_to_mean_the_opposite(models, tmp_path):
    """Nothing in such a file says what its numbers mean. But a model that is nearly always wrong knows the answers."""
    def hints(model, rows, *options):
        made = report(tmp_path, "evaluate", model, "--test-file", rows, "--task", "vulnerability_detection", *options)
        found = [w for w in made["warnings"] if "opposite" in w]
        assert (made["doubt"] == "swapped_labels") is bool(found)
        return found
    turned = relabelled(models / "single.csv", tmp_path / "turned.csv", ["1", "0"])
    (hint,) = hints(models / "vuln_hf", turned)
    assert "turned.csv" in hint and "calls class" not in hint
    named = renumbered(models / "vuln_hf", tmp_path / "named", [0, 1], ["safe", "vulnerable"])
    (hint,) = hints(named, turned)
    assert "The model calls class 0 safe and class 1 vulnerable." in hint
    assert not hints(models / "vuln_hf", models / "single.csv")
    # A few rows prove nothing.
    with open(turned, newline="") as f:
        header, *rows = csv.reader(f)
    with open(tmp_path / "few.csv", "w", newline="") as f:
        csv.writer(f).writerows([header, *[r for r in rows if r[1] == "0"], *[r for r in rows if r[1] == "1"][:9]])
    assert not hints(models / "vuln_hf", tmp_path / "few.csv")
    # 1.0 is no name, but the data may have one.
    with open(tmp_path / "said.csv", "w", newline="") as f:
        csv.writer(f).writerows([[*header, "label_name"], *([*r, ["safe", "vulnerable"][int(r[1])]] for r in rows)])
    for order, names in ([1, 0], ["1.0", "0.0"]), ([0, 1], ["0", "1"]):
        numbers = renumbered(models / "vuln_hf", tmp_path / f"numbers {names[0]}", order, names)
        (hint,) = hints(numbers, tmp_path / "said.csv")
        assert "said.csv calls class 0 safe and class 1 vulnerable." in hint
        assert "calls class" not in hints(numbers, turned)[0]
    # Two names need not be those of the classes 0 and 1. The sample leaves out the only row with a 2.
    with open(tmp_path / "some.csv", "w", newline="") as f:
        csv.writer(f).writerows([[*header, "label_name"], ["f()", "2", "other"],
                                 *([*r, ["", "vulnerable"][int(r[1])]] for r in rows)])
    (hint,) = hints(models / "vuln_hf", tmp_path / "some.csv", "--limit", 60)
    assert "some.csv may mean the opposite" in hint and "calls class" not in hint


@pytest.mark.parametrize("names, labels", [
    (["safe", "vulnerable"], [["safe"], ["vulnerable"]]), (["safe", "vulnerable"], [["1", "safe"], ["0", "vulnerable"]]),
    (["79", "89"], [["79"], ["89"]]), (["False", "True"], [["False"], ["True"]]),
], ids=["words", "names of numbers", "numbers as names", "True and False"])
def test_class_names_the_wrong_way_round(models, tmp_path, names, labels):
    """The names in config.json are typed by hand now and then. Such a model is wrong about nearly every row. It was said
    that it is no better than guessing, and a layer swap kept the layers that made the model worse, without a word."""
    model = renumbered(models / "vuln_hf", tmp_path / "model", [0, 1], names[::-1])
    with open(models / "single.csv", newline="") as f:
        header, *rows = csv.reader(f)
    with open(tmp_path / "rows.csv", "w", newline="") as f:
        csv.writer(f).writerows([["code", "label", "label_name"][:1 + len(labels[0])], *([code, *labels[int(n)]] for code, n in rows)])
    test = (tmp_path / "rows.csv", "--task", "vulnerability_detection")

    made = report(tmp_path, "evaluate", model, "--test-file", *test)
    advice = 'If it is the config.json, put this there: "id2label": '
    (hint,) = [w for w in made["warnings"] if advice in w]
    assert made["f1"] < 0.05 and made["doubt"] == "swapped_labels" and " is worse than guessing: " in hint
    assert (f"The names of the classes may be the wrong way round in the config.json of {model} or in rows.csv, or these rows are "
            "very different from the training data." in hint)
    merged = report(tmp_path, "merge", models / "clone_a", models / "clone_b", "--base", model, "--method", "architecture",
                    "--eval-data", *test, "-o", tmp_path / "out")
    assert [w for w in merged["warnings"] if advice in w] == [
        f"The swaps that make the model worse may be getting the better scores. {hint.replace('The model', f'The base {model}', 1)}"]
    # What the warning advises is enough.
    edit_json(model / "config.json", id2label=json.loads(hint.split(advice)[1]))
    made = report(tmp_path, "evaluate", model, "--test-file", *test)
    assert made["f1"] > 0.95 and made["doubt"] is None


@pytest.mark.parametrize("names, labels, called", [
    (["vulnerable", "safe"], [0, 1], ["safe", "vulnerable"]), (["LABEL_0", "LABEL_1"], [1, 0], ["safe", "vulnerable"]),
    (["0", "1"], [0, 1], ["1", "0"]),
], ids=["names the wrong way round", "turned labels", "labels for names"])
def test_the_advice_about_names_says_which_config_json_it_means(models, tmp_path, names, labels, called):
    """A borrowed classifier brings the names of its classes along. The advice was about "its config.json", and in that of the
    encoder, what it says changed nothing."""
    lender = renumbered(models / "vuln_hf", tmp_path / "lender", [0, 1], names)
    with open(models / "single.csv", newline="") as f:
        header, *rows = csv.reader(f)
    with open(tmp_path / "rows.csv", "w", newline="") as f:
        csv.writer(f).writerows([[*header, "label_name"], *([code, labels[int(n)], called[int(n)]] for code, n in rows)])
    test = ("evaluate", models / "vuln_hf", "--head-from", lender, "--test-file", tmp_path / "rows.csv", "--task",
            "vulnerability_detection")
    advice = error(*test) if names == ["0", "1"] else report(tmp_path, *test)["warnings"][-1]
    assert f"the config.json of {lender}" in advice
    edit_json(lender / "config.json", id2label=json.loads(re.search('"id2label": ({.*?})', advice)[1]))
    made = report(tmp_path, *test)
    assert made["f1"] > 0.95 and made["doubt"] is None


def test_the_advice_about_turned_labels_helps(models, tmp_path):
    """In each case, somebody does what the warning says. The model is right about nearly every row of the original file."""
    def scored(model, rows):
        made = report(tmp_path, "evaluate", model, "--test-file", rows, "--task", "vulnerability_detection")
        return made["f1"], [w for w in made["warnings"] if "opposite" in w]
    names = ["safe", "vulnerable"]
    plain, named = models / "vuln_hf", renumbered(models / "vuln_hf", tmp_path / "named", [0, 1], names)
    turned = relabelled(models / "single.csv", tmp_path / "turned.csv", ["1", "0"])
    with open(turned, newline="") as f:
        header, *rows = csv.reader(f)
    with open(tmp_path / "both.csv", "w", newline="") as f:     # what 0 and 1 stand for in turned.csv
        csv.writer(f).writerows([[*header, "label_name"], *([*r, names[1 - int(r[1])]] for r in rows)])

    score, (hint,) = scored(plain, turned)
    assert score < 0.2 and hint.endswith("say what the classes are called, both in a column label_name of the file and as "
                                         f"id2label in the config.json of {plain}.")
    score, (hint,) = scored(named, turned)
    assert score < 0.2 and hint.endswith("The model calls class 0 safe and class 1 vulnerable. If the file means it the "
                                         "other way round, give it a column label_name with these names.")
    # The outputs of the second model stand in another order.
    copies = shutil.copytree(plain, tmp_path / "copy"), renumbered(plain, tmp_path / "other", [1, 0], ["1", "0"])
    for model in copies:
        score, (hint,) = scored(model, tmp_path / "both.csv")
        said, advised = hint.split(f'If the model learned it the other way round, put this into the config.json of {model}: "id2label": ')
        assert score < 0.2 and said.endswith("both.csv calls class 0 vulnerable and class 1 safe. ")
        edit_json(model / "config.json", id2label=json.loads(advised))
    for model in (named, *copies):
        score, hints = scored(model, tmp_path / "both.csv")
        assert score > 0.95 and not hints


def test_the_advice_about_three_classes_in_another_order_helps(models, tmp_path):
    """Scripts number the kinds of a commit in different ways. Somebody does what the warning says, in each case."""
    def scored(model, rows):
        made = report(tmp_path, "evaluate", model, "--test-file", rows, "--task", "commit_classification")
        return made["f1"], made["doubt"], made["warnings"]
    names = ["corrective", "adaptive", "perfective"]
    plain, named = models / "commit_hf", renumbered(models / "commit_hf", tmp_path / "named", [0, 1, 2], names)
    turned = relabelled(models / "multi.csv", tmp_path / "turned.csv", ["1", "2", "0"])
    with open(turned, newline="") as f:
        header, *rows = csv.reader(f)
    with open(tmp_path / "both.csv", "w", newline="") as f:     # what the numbers stand for in turned.csv
        csv.writer(f).writerows([[*header, "label_name"], *([*r, names[int(r[1]) - 1]] for r in rows)])

    assert scored(plain, models / "multi.csv")[0] > 0.95
    said = (r"The model gives the label (\d)( \(\w+\))? to 1?\d\d% of the rows with the label (\d)( \(\w+\))?, and to \d% of those that "
            "have it. The labels in {} may number the classes in another order than the model, or its rows are very different from "
            "the training data. If it is the labels, {}")
    for model, file, advice in (
            (plain, "turned.csv", "say what the classes are called, both in a column label_name of the file and as id2label in the "
                                  f"config.json of {plain}."),
            (named, "turned.csv", "give the file a column label_name with the names that the model has for its classes: 0 corrective, "
                                  "1 adaptive, 2 perfective."),
            (plain, "both.csv", f"put the names of the classes into the config.json of {plain} as id2label, in the order in which it "
                                "learned them. The file has these: 0 perfective, 1 corrective, 2 adaptive.")):
        score, doubt, (hint,) = scored(model, tmp_path / file)
        assert score < 0.2 and doubt == "swapped_labels" and re.fullmatch(said.format(re.escape(file), re.escape(advice)), hint), hint
    # `named` has the names in its config.json, in the order in which the model learned them. With another order, nothing was said.
    score, doubt, warnings = scored(named, tmp_path / "both.csv")
    assert score > 0.95 and doubt is None and not any("order" in w for w in warnings)
    wrong = renumbered(plain, tmp_path / "wrong", [0, 1, 2], names[1:] + names[:1])
    score, doubt, warnings = scored(wrong, tmp_path / "both.csv")
    assert score < 0.2 and doubt == "swapped_labels" and f"in the config.json of {wrong} or in both.csv" in warnings[-1]


@pytest.fixture
def picky(models, tmp_path):
    """clone_a with a made-up classifier. Its answers depend on the order of a pair and on where it is cut."""
    shutil.copytree(models / "clone_a", tmp_path / "picky")
    path = tmp_path / "picky" / "classifier_head.bin"
    head = torch.load(path, weights_only=True)
    weight = torch.randn(2, 48, generator=torch.Generator().manual_seed(0))
    torch.save({**head, "classifier": {"weight": weight, "bias": torch.zeros(2)}}, path)
    with open(models / "pairs.csv", newline="") as f:
        gap = by_hand(tmp_path / "picky", [(r["code1"], r["code2"]) for r in csv.DictReader(f)])[1] @ torch.tensor([-1.0, 1.0])
    torch.save({**head, "classifier": {"weight": weight, "bias": torch.tensor([gap.quantile(0.3).item(), 0.0])}}, path)
    return tmp_path / "picky"


def test_the_scores_are_those_of_transformers(models, tmp_path, picky):
    """Swapped columns or an ignored option would change every score, and look just as plausible."""
    with open(models / "pairs.csv", newline="") as f:
        rows = [(r["code1"], r["code2"], int(r["label"])) for r in csv.DictReader(f)]

    def wanted(max_length, swapped=False):
        logits = by_hand(picky, [(b, a) if swapped else (a, b) for a, b, _ in rows], max_length)[1]
        matrix = [[0, 0], [0, 0]]
        for (_, _, label), guess in zip(rows, logits.argmax(-1).tolist()):
            matrix[label][guess] += 1
        return matrix
    assert wanted(64) != wanted(64, swapped=True) and wanted(64) != wanted(16), "this model would show nothing"

    test = ("--test-file", models / "pairs.csv")
    for length in (64, 16):
        assert report(tmp_path, "evaluate", picky, *test, "--max-length", length)["confusion"]["matrix"] == wanted(length)
    # A borrowed classifier takes the place of the model's own.
    assert report(tmp_path, "evaluate", models / "clone_a", "--head-from", picky, *test)["confusion"]["matrix"] == wanted(64)
    macro = report(tmp_path, "evaluate", picky, *test, "--metric", "macro")
    assert macro["mode"] == "macro" and macro["f1"] == pytest.approx(sum(c["f1"] for c in macro["per_class"].values()) / 2)
    assert macro["f1"] != report(tmp_path, "evaluate", picky, *test)["f1"]


def test_data_that_looks_wrong_is_pointed_out(models, tmp_path, sheet):
    def warnings(path, *options):
        return report(tmp_path, "evaluate", models / "clone_a", "--test-file", path, *options)["warnings"]
    assert any("2 rows without code (rows 3, 5). They are scored" in w for w in warnings(sheet(
        lambda rows: [[a, "" if i in (1, 3) else b, n] for i, (a, b, n) in enumerate(rows)])))
    assert any("a row without code (row 9). It is scored" in w for w in warnings(sheet(
        lambda rows: [[a, "" if i == 7 else b, n] for i, (a, b, n) in enumerate(rows)])))
    assert any("holds pairs of code, but the task vulnerability_detection is about single pieces" in w
               for w in warnings(models / "pairs.csv", "--task", "vulnerability_detection"))
    for options in ((), ("--limit", 1)):
        assert any("Every row used from test.csv belongs to class 1." in w for w in warnings(
            sheet(lambda rows: [[a, b, 1] for a, b, _ in rows]), *options))


def test_labels_of_another_task_are_refused(models):
    """Three classes scored with a two-class model used to give a macro F1 of 0.56."""
    assert "row" in error("evaluate", models / "vuln_hf", "--test-file", models / "multi.csv", "--task",
                          "custom")


def test_the_report_adds_up(models, tmp_path):
    made = report(tmp_path, "evaluate", models / "clone_a", "--test-file", models / "pairs.csv")
    with open(models / "pairs.csv", newline="") as f:
        labels = [int(r["label"]) for r in csv.DictReader(f)]
    assert {k: made[k] for k in ("schema", "kind", "mode", "n_examples", "n_available", "task", "dataset",
                                 "device", "pair_mode", "num_classes", "head", "warnings")} == {
        "schema": 1, "kind": "evaluate", "mode": "binary", "n_examples": len(labels),
        "n_available": len(labels), "task": "clone_detection", "dataset": str(models / "pairs.csv"),
        "device": "cpu", "pair_mode": True, "num_classes": 2, "head": "own", "warnings": []}
    assert made["doubt"] is None and made["first_rows_only"] is False
    assert made["confusion"]["labels"] == [0, 1]
    (tn, fp), (fn, tp) = made["confusion"]["matrix"]        # a row is a true label, a column a predicted one
    assert [tn + fp, fn + tp] == [labels.count(0), labels.count(1)] == [
        made["per_class"][c]["support"] for c in ("0", "1")]
    assert made["accuracy"] == (tn + tp) / len(labels)
    assert made["f1"] == made["per_class"]["1"]["f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn))


def test_some_rows_of_a_file_sorted_by_label(models, tmp_path):
    """The first 40 rows are all of class 0. For them, a model that is always right has an F1 of 0."""
    with open(models / "single.csv", newline="") as f:
        header, *rows = csv.reader(f)
    rows.sort(key=lambda r: r[1])

    def score(rows, *args):
        with open(tmp_path / "sorted.csv", "w", newline="") as f:
            csv.writer(f).writerows([header, *rows])
        args = ("evaluate", models / "vuln_hf", "--test-file", tmp_path / "sorted.csv", "--task",
                "vulnerability_detection", *args)
        return report(tmp_path, *args), run(*args)
    made, printed = score(rows, "--limit", 40)
    assert (made["n_examples"], made["n_available"], made["warnings"]) == (40, len(rows), [])
    assert made["f1"] > 0.9 and f"40 (a random sample of {len(rows)})" in printed
    # Data of one class can still be scored, but its F1 must not be taken for a result.
    made, _ = score([r for r in rows if r[1] == "0"])
    assert made["accuracy"] > 0.9 and made["f1"] == 0
    assert ["belongs to class 0." in w and "means nothing" in w for w in made["warnings"]] == [True]
    assert made["doubt"] == "one_class"


def test_confusion_matrix_has_true_labels_in_rows():
    from mergese import _compute_metrics
    made = _compute_metrics([0, 0, 0, 2, 2, 1], [0, 2, 2, 2, 1, 1], mode="macro")
    assert made["confusion"] == {"labels": [0, 1, 2], "matrix": [[1, 0, 2], [0, 1, 0], [0, 1, 1]]}
    assert made["per_class"]["0"] == {"precision": 1.0, "recall": pytest.approx(1 / 3), "f1": 0.5,
                                      "support": 3}
    # The mean over the classes, however many rows each has: 1/2, 2/3 and 2/5.
    assert made["f1"] == pytest.approx((1 / 2 + 2 / 3 + 2 / 5) / 3)
    assert made["precision"] == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)
    assert made["recall"] == pytest.approx((1 / 3 + 1 + 1 / 2) / 3)


# ---------------------------------------------------------------------------
# Length, tokenizer, precision
# ---------------------------------------------------------------------------

def test_long_examples_are_counted_and_cut_where_the_model_ends(models, tmp_path, sheet, caplog):
    """The tiny models read 64 tokens. Asking for more ended in an index error."""
    just_right, one_more = ([" ".join(["int"] * n), " ".join(["int"] * 30), 0] for n in (30, 31))     # plus 4 marks
    path = sheet(lambda rows: [[a + " int" * 100, b, n] for a, b, n in rows[:2]] + [just_right, one_more] + rows[4:])
    made = report(tmp_path, "evaluate", models / "clone_a", "--test-file", path, "--max-length", 500)
    assert made["truncated_examples"] == 3 and made["max_length"] == 64
    assert "Token indices" not in caplog.text, "the library says that these lead to errors"
    assert any("64 tokens" in w for w in made["warnings"])
    # Without the option the model's own limit is used, which is nothing to warn about.
    assert report(tmp_path, "evaluate", models / "clone_a", "--test-file", path)["warnings"] == []


@pytest.fixture
def no_tokenizer(models, tmp_path):
    shutil.copytree(models / "clone_a", tmp_path / "a")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (tmp_path / "a" / name).unlink()
    return tmp_path / "a"


def test_a_missing_tokenizer_is_not_guessed(models, no_tokenizer):
    """transformers 5 makes up an empty tokenizer, older versions were given that of CodeBERT.
    Both read the code as something else, and the score was simply wrong."""
    assert "has no tokenizer." in error("evaluate", no_tokenizer, "--test-file", models / "pairs.csv")
    edit_json(no_tokenizer / "best_metrics.json", model_name="nobody/base")
    message = error("evaluate", no_tokenizer, "--test-file", models / "pairs.csv")
    assert "has no tokenizer, and that of nobody/base, the model it was made from, cannot be read either." in message


def test_the_tokenizer_of_the_recorded_base_is_used_and_said_so(models, tmp_path, no_tokenizer, hub_base):
    edit_json(no_tokenizer / "best_metrics.json", model_name=hub_base)
    made = report(tmp_path, "evaluate", no_tokenizer, "--test-file", models / "pairs.csv")
    assert made["f1"] > 0.95
    assert len(made["warnings"]) == 1 and hub_base in made["warnings"][0]


def test_a_folder_recorded_in_a_model_is_not_opened(models, no_tokenizer):
    """On the web server, the model can come from a stranger and the folder belong to somebody else."""
    edit_json(no_tokenizer / "best_metrics.json", model_name=str(models / "base"))
    message = error("evaluate", no_tokenizer, "--test-file", models / "pairs.csv")
    assert "has no tokenizer" in message and "Copy the tokenizer files" in message


@pytest.mark.parametrize("typed", [lambda folder: folder, lambda folder: folder.relative_to(folder.parents[1])],
                         ids=["whole path", "relative path"])
def test_the_name_of_a_folder_is_not_looked_up_on_the_hub(models, tmp_path, monkeypatch, typed):
    """The report in a merged model names the folder of its base. On the Hub, "pretrained/codebert" could be anybody's
    model. The folder got this name if it was typed like this, or if the models have the same last name."""
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda ref, **options: pytest.fail(f"asked for {ref}"))
    a, b, base = (typed(shutil.copytree(models / name, tmp_path / "lab" / owner / "codebert",
                                        ignore=shutil.ignore_patterns("tokenizer*")))
                  for name, owner in (("clone_a", "clones"), ("clone_b", "more"), ("base", "pretrained")))
    monkeypatch.chdir(tmp_path / "lab")
    run("merge", a, b, "--base", base, "-o", tmp_path / "merged")
    mergese.save_merged_checkpoint(base, mergese.load_model(a).state_dict, tmp_path / "by script")
    assert [mergese_models.recorded_base(tmp_path / name) for name in ("merged", "by script")] == ["codebert"] * 2
    monkeypatch.chdir(tmp_path)
    assert "has no tokenizer." in error("evaluate", tmp_path / "merged", "--test-file", models / "pairs.csv")
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(models / "base" / name, tmp_path / "merged" / name)
    run("export", tmp_path / "merged", "-o", tmp_path / "exported")
    assert "_name_or_path" not in json.loads((tmp_path / "exported" / "config.json").read_text())


def test_a_tokenizer_with_more_words_than_the_model_is_refused(models, tmp_path):
    shutil.copytree(models / "clone_a", tmp_path / "a")
    text = (tmp_path / "a" / "tokenizer.json").read_text()
    (tmp_path / "a" / "tokenizer.json").write_text(text.replace('"down": 41', '"down": 4100'))
    assert "does not belong to it" in error("evaluate", tmp_path / "a", "--test-file", models / "pairs.csv")


def test_a_tokenizer_without_a_padding_token(models, tmp_path):
    """GPT-2 and its like have none. The model's config says which token it was trained with."""
    shutil.copytree(models / "clone_a", tmp_path / "a")
    edit_json(tmp_path / "a" / "tokenizer_config.json", pad_token=None)
    edit_json(tmp_path / "a" / "tokenizer.json", padding=None)
    assert f1(tmp_path, tmp_path / "a", models / "pairs.csv") > 0.95
    edit_json(tmp_path / "a" / "config.json", pad_token_id=None)
    assert "no padding token" in error("evaluate", tmp_path / "a", "--test-file", models / "pairs.csv")


@pytest.mark.parametrize("form", ["safetensors", "bin"])
@pytest.mark.parametrize("name", ["float16", "bfloat16"])
def test_half_precision_models_are_scored(models, tmp_path, name, form):
    rewrite(models / "clone_a", tmp_path / "half", lambda n, t: (n, t.to(getattr(torch, name))), form)
    edit_json(tmp_path / "half" / "config.json", dtype=name, torch_dtype=name)
    assert f1(tmp_path, tmp_path / "half", models / "pairs.csv") > 0.95


def test_the_tokenizer_does_not_speak_of_errors(models, sheet):
    """Long texts are cut. But who called the function from Python read that they "will result in indexing errors"."""
    file = sheet(lambda rows: [[row[0] * 200, *row[1:]] for row in rows])
    code = f"import mergese; print(mergese.evaluate_model({str(models / 'clone_a')!r}, {str(file)!r})['truncated_examples'])"
    env = {name: value for name, value in os.environ.items() if name != "TRANSFORMERS_VERBOSITY"}      # as other tests leave it
    done = subprocess.run([sys.executable, "-c", code], cwd=Path(mergese.__file__).parent, env=env, capture_output=True,
                          text=True, timeout=120)
    assert done.stdout.split()[-1] == "10" and "indexing errors" not in done.stderr, done.stderr


def test_scores_do_not_depend_on_the_batch_size(models, tmp_path):
    runs = [report(tmp_path, "evaluate", models / "clone_a", "--test-file", models / "pairs.csv",
                   "--batch-size", n)
            for n in (1, 7, 120)]
    assert runs[0]["confusion"] == runs[1]["confusion"] == runs[2]["confusion"]


def test_a_benchmark_name_is_not_a_file(models):
    for name in (name for task in mergese.all_tasks() for name in task.benchmarks):
        assert f"knows the benchmark {name}, but does not" in error("evaluate", models / "vuln_hf", "--dataset", name)
    for name in ("Devign", "BigVul", "Big Vul", "Bugs.jar", "POJ104"):
        assert f"knows the benchmark {name}, but does not" in error("evaluate", models / "vuln_hf", "--dataset", name)
    assert "--test-file" in error("evaluate", models / "vuln_hf")
    assert "no benchmark with that name" in error("evaluate", models / "vuln_hf", "--dataset", "nonsense")
    # Two files: one of them was ignored. The name of a benchmark next to its file was the way to go in version 2.0.
    two = ("evaluate", models / "vuln_hf", "--test-file", models / "single.csv", "--limit", 8, "--dataset")
    for other in (models / "pairs.csv", "bundled://bigclonebench"):
        assert "--dataset means the same as --test-file" in error(*two, other)
    for harmless in ("devign", "Big-Vul", models / "single.csv", ""):
        assert "--dataset" not in run(*two, harmless)
    # These two were benchmarks in the list of 2.0, but there is no code to classify in the one, and no trace of the other.
    for gone in ("commitbench", "datasets/comment-consistency"):
        assert f"Warning: --dataset {gone} is not used, because" in " ".join(run(*two, gone).split())


def test_a_device_that_is_not_there(models):
    assert "--device cpu" in error("evaluate", models / "clone_a", "--test-file", models / "pairs.csv",
                                   "--device", "cuda")


def test_a_graphics_card_is_used_if_there_is_one(monkeypatch):
    assert mergese._pick_device(None) == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert mergese._pick_device(None) == "cuda"


def test_one_answer_for_every_row_is_pointed_out(models, tmp_path):
    """A model that calls everything a clone has an F1 score of .667 on balanced data, which looks fair."""
    stuck = rewrite(models / "vuln_hf", tmp_path / "stuck", lambda name, t: (
        name, torch.tensor([-100.0, 100.0]) if name == "classifier.out_proj.bias" else t))
    args = ("--test-file", models / "single.csv", "--task", "vulnerability_detection")
    made = report(tmp_path, "evaluate", stuck, *args)
    assert made["f1"] == pytest.approx(2 / 3) and made["accuracy"] == 0.5
    assert ["all 120 rows the label 1, so" in w for w in made["warnings"]] == [True]
    assert not report(tmp_path, "evaluate", models / "vuln_hf", *args)["warnings"]


@pytest.mark.parametrize("header, labels", [
    (["code", "label"], [["safe"], ["vulnerable"]]), (["code", "label", "label_name"], [["1", "safe"], ["0", "vulnerable"]]),
], ids=["words", "other numbers"])
def test_warnings_say_what_a_class_is_called(models, tmp_path, header, labels):
    """They only gave its number in the model. In the file it can have another one, or none."""
    model = renumbered(models / "vuln_hf", tmp_path / "model", [0, 1], ["safe", "vulnerable"])
    with open(models / "single.csv", newline="") as f:
        rows = [(row["code"], int(row["label"])) for row in csv.DictReader(f)]

    def said(rows):
        with open(tmp_path / "rows.csv", "w", newline="") as f:
            csv.writer(f).writerows([header, *([code, *labels[truth]] for code, truth in rows)])
        return report(tmp_path, "evaluate", model, "--test-file", tmp_path / "rows.csv", "--task", "vulnerability_detection")["warnings"][-1]
    assert "Every row used from rows.csv belongs to class 1 (vulnerable)." in said([row for row in rows if row[1] == 1])
    code = next(code for code, truth in rows if truth == 1)
    assert "The model gives all 120 rows the label 1 (vulnerable), so" in said([(code, truth) for _, truth in rows])


def test_a_model_that_answers_both_classes_alike_is_pointed_out(models, tmp_path):
    """A published detector called 92% of the vulnerable functions vulnerable, and 87% of the others. With an F1 of .642
    it looked like the best model of the table, but the same answer for every row has .649."""
    with open(models / "single.csv", newline="") as f:
        header, *rows = csv.reader(f)
    code, label = header.index("code"), header.index("label")
    by_answer = [[r[code] for r in rows if r[label] == answer] for answer in "01"]      # vuln_hf is always right

    def notes(alike, others, *options, names=("", ""), rows=(50, 50)):
        """What is said about a file where the model calls so many of the `rows` of class 1 and of class 0 a 1."""
        made = [(by_answer[i >= of - n][i % 60], str(truth)) for truth, n, of in ((1, alike, rows[0]), (0, others, rows[1]))
                for i in range(of)]
        with open(tmp_path / "alike.csv", "w", newline="") as f:
            csv.writer(f).writerows([["code", "label", *["label_name"] * any(names)],
                                     *([text, truth, *[names[int(truth)]] * any(names)] for text, truth in made)])
        out = report(tmp_path, "evaluate", models / "vuln_hf", "--test-file", tmp_path / "alike.csv",
                     "--task", "vulnerability_detection", *options)
        assert [out["per_class"][c]["recall"] for c in "10"] == [alike / rows[0], (rows[1] - others) / rows[1]]
        return out["doubt"], out["warnings"]

    said = ("The model hardly tells the two classes apart: it gives the label 1 to 92% of the rows that have it, and to "
            "86% of the others. With this label for every row, the F1 of class 1 would be 0.667.")
    assert notes(46, 43) == notes(46, 43, "--metric", "macro") == ("guessing", [said])
    assert notes(46, 43, names=("safe", "vulnerable")) == ("guessing", [said.replace("label 1 to", "label 1 (vulnerable) to")])
    assert notes(46, 40) == (None, []) == notes(15, 1)          # better, also with an F1 of .455
    assert notes(1, 0, rows=(11, 130)) == (None, [])            # careful: a rare class is hard to find
    all_the_same = "The model gives all 100 rows the label {}, so it does not tell the classes apart.{}"
    assert notes(50, 50) == ("one_label", [all_the_same.format(1, " Its F1 score can look good all the same.")]), "said once"
    assert notes(0, 0) == ("one_label", [all_the_same.format(0, "")]), "an F1 of 0 does not look good"
    # Fewer of the right rows than of the others: that can still be chance with so few rows, or not.
    assert notes(15, 29) == ("guessing", [
        "The model is no better than guessing: it gives the label 1 to 30% of the rows that have it, and to 58% of the "
        "others. With this label for every row, the F1 of class 1 would be 0.667."])
    turned = ("The model is worse than guessing: it gives the label 1 to 10% of the rows that have it, and to 60% of the "
              "others. The labels in alike.csv may mean the opposite of what the model learned, or its rows are very "
              "different from the training data. ")
    doubt, (said,) = notes(5, 30)
    assert doubt == "swapped_labels" and said.startswith(turned)
    doubt, (said,) = notes(5, 30, names=("safe", "vulnerable"))
    assert doubt == "swapped_labels" and said.startswith(turned.replace("label 1 to", "label 1 (vulnerable) to"))
    # What a published detector for Devign says about 200 rows with exchanged labels: it finds 90% of one class, 39% of the
    # other. Of these it was said that it hardly tells the classes apart.
    assert notes(11, 37, rows=(106, 94))[0] == "swapped_labels"


@pytest.mark.parametrize("called_1, rows, doubt, said", [       # so many rows of class 1 and of class 0 are called 1
    ((1, 9), (10, 10), "swapped_labels", "is worse than guessing"), ((1, 8), (9, 9), None, ""),         # nine rows prove nothing
    ((450, 549), (1000, 1000), "guessing", "hardly tells"), ((450, 551), (1000, 1000), "swapped_labels", "is worse than guessing"),
    ((549, 450), (1000, 1000), "guessing", "hardly tells"), ((551, 450), (1000, 1000), None, ""),
    ((12, 14), (30, 30), "guessing", "hardly tells"), ((12, 16), (30, 30), "guessing", "is no better than guessing"),
    # With 1 for every row, the F1 of this rare class would be .182. It is .186 for the first model and .192 for the second.
    ((20, 95), (100, 900), "guessing", "hardly tells"), ((50, 370), (100, 900), None, ""),
])
def test_where_a_doubt_begins(called_1, rows, doubt, said):
    labels = [1] * rows[0] + [0] * rows[1]
    predicted = [int(i < n) for n, of in zip(called_1, rows) for i in range(of)]
    examples = types.SimpleNamespace(labels=labels, by_number=True, positive=1, class_names={}, named_by_model=False, path=Path("x.csv"),
                                     model="the model")
    scores = mergese._compute_metrics(labels, predicted)
    found, why = mergese._doubt(Head("file", {}, 2), examples, predicted, scores)
    assert found == doubt and said in (why or "")
    # The data can also have two of the three classes that a model knows.
    found, why = mergese._doubt(Head("file", {}, 3), examples, predicted, scores)
    assert found == doubt and (found != "swapped_labels" or "in another order than the model" in why)


@pytest.mark.parametrize("matrix, found", [         # a row for each class of the data, a column for each label it can get
    ([[0, 40, 0], [0, 0, 40], [40, 0, 0]], "0 to 100% of the rows with the label 2, and to 0% of those that have it"),
    ([[4, 36, 0], [30, 10, 0], [0, 0, 40]], "1 to 90% of the rows with the label 0, and to 25% of those that have it"),
    ([[40, 0, 0], [0, 40, 0], [0, 0, 40]], None), ([[0, 0, 0], [0, 40, 0], [0, 0, 40]], None),
    # One class is taken for another, or two cannot be told apart. That says nothing about their numbers.
    ([[2, 38, 0], [0, 40, 0], [0, 0, 40]], None), ([[19, 21, 0], [21, 19, 0], [0, 0, 40]], None),
    ([[2, 38, 0], [30, 2, 8], [0, 0, 40]], "1 to 95% of the rows with the label 0, and to 5% of those that have it"),
    ([[2, 38, 0], [2, 2, 36], [2, 0, 38]], None),
    # The model gives the most frequent label to most rows, whatever they are. The others show the order all the same.
    ([[70, 30, 0], [85, 15, 0], [40, 0, 60]], None),
    ([[60, 40, 0], [98, 2, 0], [40, 0, 60]], "0 to 98% of the rows with the label 1, and to 60% of those that have it"),
    # No row of the data has the labels 2 and 3, so all rows but those of class 0 have to do.
    ([[0, 0, 40, 0], [0, 0, 0, 40], [0, 0, 0, 0], [0, 0, 0, 0]], "3 to 100% of the rows with the label 1, and to 0% of the others"),
    ([[0, 0, 40, 0], [0, 0, 0, 40], [0, 0, 9, 0], [0, 0, 0, 0]], "3 to 100% of the rows with the label 1, and to 0% of the others"),
    # Of ten rows, a share says little, so it has to differ much.
    ([[0, 40, 0], [6, 2, 2], [0, 0, 40]], "1 to 100% of the rows with the label 0, and to 20% of those that have it"),
    ([[160, 240, 0, 0], [6, 3, 1, 0], [0, 0, 160, 240], [1, 0, 6, 3]], None),
    # Nine rows of a class prove nothing.
    ([[0, 9, 0], [0, 0, 9], [9, 0, 0]], None), ([[0, 10, 0], [10, 0, 0], [0, 0, 1]], "in another order"),
    ([[0, 10, 0], [9, 0, 0], [0, 0, 40]], None), ([[80, 0, 0], [0, 0, 0], [0, 0, 0]], None),
])
def test_where_the_doubt_about_three_classes_begins(matrix, found):
    """The scores of such a model were low, and nothing said that the numbers may stand for other classes."""
    count = range(len(matrix))
    labels, predicted = ([(i, j)[which] for i in count for j in count for _ in range(matrix[i][j])] for which in (0, 1))
    examples = types.SimpleNamespace(labels=labels, by_number=True, positive=1, class_names={}, named_by_model=False, path=Path("x.csv"),
                                     model="the model")
    head, scores = Head("file", {}, len(matrix)), mergese._compute_metrics(labels, predicted, "macro")
    why = mergese._turned_labels(head, examples, scores)
    assert bool(why) == bool(found) and (found or "") in (why or "")
    if len(set(labels)) > 1:
        assert mergese._doubt(head, examples, predicted, scores) == (("swapped_labels", why) if found else (None, None))
    # The names of the classes can be in the wrong order as well.
    examples.by_number = False
    named = mergese._turned_labels(head, examples, scores)
    assert named == (why and why.split(" The labels in ")[0] + (
        " The names of the classes may be in another order than the model learned them, in the config.json of the model or in x.csv, or "
        "these rows are very different from the training data. If it is the config.json, correct the order in id2label there."))


def test_a_model_that_guesses_is_not_told_that_the_labels_are_turned():
    """However often it says 1, and however many rows a class has. But a model that is right about two thirds of the rows
    is told so if the labels are turned."""
    dice = random.Random(0)

    def told(ones, rows):
        """Does the warning come if a model calls these shares of the rows of the classes 0 and 1 a 1?"""
        shares = [sum(dice.random() < share for _ in range(n)) / n for share, n in zip(ones, rows)]
        per_class = {c: {"support": n, "recall": abs(int(c) - 1 + share), "f1": 0.0} for c, n, share in zip("01", rows, shares)}
        examples = types.SimpleNamespace(by_number=True, positive=1, class_names={}, named_by_model=False, path=Path("x.csv"),
                                         model="the model")
        return mergese._turned_labels(Head("file", {}, 2), examples, {"per_class": per_class}) is not None
    sizes = [10, 15, 30, 100, 300]
    guesses = [told([share] * 2, [dice.choice(sizes), dice.choice(sizes)]) for share in [.02, .1, .3, .5, .7, .9, .98] * 1500]
    assert sum(guesses) / len(guesses) < 0.002
    # With many rows, chance explains no difference at all. But such a small one means nothing.
    assert not told([.50, .45], [10_000, 10_000])
    assert sum(told([.67, .33], [150, 150]) for _ in range(500)) / 500 > 0.99
    assert sum(told([.95, .40], [30, 60]) for _ in range(500)) / 500 > 0.95       # finds one class better than the other
