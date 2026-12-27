"""`mergese merge`: is the result what the method promises, trained classifier included?"""
from __future__ import annotations

import pytest
import torch
from safetensors import safe_open

from . import models
from .harness import assert_refused, mergese, read_json
from .models import differences, expected_encoder, expected_head, published_ties, read, weighted_mean

METHODS = {     # and the settings that a report has to list
    "average": set(), "ties": {"trim_percentile"}, "dare-ties": {"trim_percentile", "drop_rate", "seed"},
    "wudi": {"wudi_steps", "wudi_lr"}, "pcb": {"pcb_ratio", "pcb_lambda", "pcb_scope"},
    "architecture": {"eval_data", "eval_limit"}}
# Two fine-tunes of one task, and rows they were not trained on. In the first pair the classifier is a
# file beside the encoder; in the second it is part of the model, as Transformers saves it.
PAIRS = {"separate": ("clone_a", "clone_b", "pairs.csv"), "inside": ("vuln_hf", "vuln_hf_b", "single.csv")}


def by(method, rows=None):
    """Options for a method. The architecture search needs labelled rows; WUDI is quick with fewer steps."""
    extra = {"architecture": ["--eval-data", rows, "--eval-max-length", "64"], "wudi": ["--wudi-steps", "40"]}
    return ["--method", method, *extra.get(method, [])]


def base_for(method, first):
    """The architecture search improves a model that already classifies, so it starts from the first model,
    as the page does it. All other methods start from what the models were fine-tuned from."""
    return first if method == "architecture" else "base"


def every_tensor(folder) -> dict:
    model = read(folder)
    return {**model.encoder, **{f"classifier {k}": v for k, v in (model.head or {}).items()}}


def likeness(head: dict, other: dict) -> float:
    """Cosine similarity of two classifiers. An untrained one scores about 0 against a trained one."""
    a, b = (torch.cat([h[k].double().flatten() for k in sorted(other)]) for h in (head, other))
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("layout", PAIRS)
def test_merged_model_keeps_a_trained_classifier(merge, tiny, layout, method):
    a, b, rows = PAIRS[layout]
    merged = merge(a, b, *by(method, tiny / rows), base=base_for(method, a)).ok()
    result, first, second = read(merged.folder), read(tiny / a), read(tiny / b)

    assert result.head, merged.run.report(
        "The merge reports success, but the classifier is gone. The user gets an encoder that cannot classify.")
    assert {k: v.shape for k, v in result.head.items()} == {k: v.shape for k, v in first.head.items()}
    assert result.separate == first.separate, "the classifier is not stored the way the fine-tunes store it"
    assert likeness(result.head, expected_head([first, second], weighted_mean)) > 0.3, (
        "The classifier in the merged model has nothing to do with the trained ones; it looks random.")
    score = models.accuracy(merged.folder, tiny / rows)
    assert score > 0.9, f"both fine-tunes score 1.0 on {rows}, but the merged model only {score:.3f}"


@pytest.mark.parametrize("layout", PAIRS)
def test_merged_folder_opens_in_plain_transformers(merge, tiny, layout):
    from transformers import AutoModel, AutoModelForSequenceClassification
    a, b, rows = PAIRS[layout]
    folder = merge(a, b, *by("average")).ok().folder
    unsafe = [p.name for p in folder.iterdir() if p.suffix in (".bin", ".pt", ".pth", ".pkl")]
    assert not unsafe, f"merged models must be written as safetensors only, found {unsafe}"

    texts, _ = models.rows_of(tiny / rows)
    encoded = models.tokenise(folder, texts)
    kind = AutoModelForSequenceClassification if layout == "inside" else AutoModel
    model, loading = kind.from_pretrained(str(folder), output_loading_info=True)
    missing = {k for k in loading["missing_keys"] if not k.startswith("pooler.")}
    assert not missing, f"Transformers fills these with random numbers: {sorted(missing)}"
    with torch.no_grad():
        opened = model.eval()(**encoded)
    if layout == "inside":
        assert opened.logits.shape[1] == 2
        torch.testing.assert_close(opened.logits, models.logits(folder, texts), atol=1e-4, rtol=0)
    else:
        file = folder / "classifier_head.safetensors"
        assert file.exists(), f"the classifier is missing, there is only {sorted(p.name for p in folder.iterdir())}"
        with safe_open(str(file), "pt") as head:
            assert set(head.keys()) == {"weight", "bias"}
            about = head.metadata() or {}
        assert about.get("num_labels") == "2" and float(about.get("dropout", "nan")) == pytest.approx(0.1), (
            f"classifier_head.safetensors must say how many labels and how much dropout it has, got {about}")
        expected = models.hidden_states(read(folder), encoded)
        torch.testing.assert_close(opened.last_hidden_state, expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize("weights", [None, "3,1"])
@pytest.mark.parametrize("layout", PAIRS)
def test_average_is_the_weighted_mean(merge, tiny, layout, weights):
    a, b, _ = PAIRS[layout]
    merged = merge(a, b, *by("average"), *(["--weights", weights] if weights else [])).ok()
    pair, result = [read(tiny / a), read(tiny / b)], read(merged.folder)
    shares = [float(w) for w in weights.split(",")] if weights else [1.0, 1.0]
    assert not differences(result.encoder, expected_encoder(read(tiny / "base"), pair, weighted_mean, shares))
    assert not differences(result.head or {}, expected_head(pair, weighted_mean, shares)), (
        "the encoder is right, but the classifier is not the mean of the two classifiers")


@pytest.mark.parametrize("layout", PAIRS)
def test_ties_without_trimming_follows_the_published_method(merge, tiny, layout):
    a, b, _ = PAIRS[layout]
    merged = merge(a, b, *by("ties"), "--trim-percentile", "0", "--weights", "3,1").ok()
    pair, result = [read(tiny / a), read(tiny / b)], read(merged.folder)
    wrong = differences(result.encoder, expected_encoder(read(tiny / "base"), pair, published_ties, [3, 1]))
    assert not wrong, f"{len(wrong)} encoder tensors are not base + TIES of the updates, e.g. {wrong[:3]}"
    # The base has no classifier, so there is no update to speak of. Both readings are sensible: apply
    # TIES to the classifiers themselves (as the paper's code does), or take their weighted mean.
    heads = [differences(result.head or {}, expected_head(pair, f, [3, 1])) for f in (published_ties, weighted_mean)]
    assert not all(heads), f"the classifier is neither the TIES merge nor the weighted mean: {heads[0]}"


@pytest.mark.parametrize("method, weights", [("ties", "0.5,0.5"), *((m, "3,3") for m in METHODS if m != "architecture")])
def test_only_the_ratio_of_the_weights_matters(merge, method, weights):
    usual = merge("clone_a", "clone_b", *by(method)).ok()
    scaled = merge("clone_a", "clone_b", *by(method), "--weights", weights).ok()
    wrong = differences(every_tensor(scaled.folder), every_tensor(usual.folder))
    assert not wrong, (f"--weights {weights} says 'equal shares', like the default, but gives another model: "
                       f"{len(wrong)} tensors differ, e.g. {wrong[:3]}")


@pytest.mark.parametrize("method", ["average", "ties", "wudi", "pcb"])
def test_order_of_the_models_does_not_matter(merge, method):
    one_way = merge("clone_a", "clone_b", *by(method)).ok()
    other_way = merge("clone_b", "clone_a", *by(method)).ok()
    assert not differences(every_tensor(other_way.folder), every_tensor(one_way.folder), 1e-4)


def test_weights_belong_to_the_models_in_the_order_given(merge):
    options = [*by("ties"), "--trim-percentile", "0", "--weights"]
    one_way = merge("clone_a", "clone_b", *options, "3,1").ok()
    other_way = merge("clone_b", "clone_a", *options, "1,3").ok()
    assert not differences(every_tensor(other_way.folder), every_tensor(one_way.folder))


def test_dare_repeats_itself_for_the_same_seed_only(merge):
    usual, same, other = (merge("clone_a", "clone_b", *by("dare-ties"), *seed).ok().folder
                          for seed in ([], ["--seed", "42"], ["--seed", "7"]))
    assert models.same_numbers(same, usual), "seed 42 is the documented default"
    assert not models.same_numbers(other, usual), "--seed 7 changed nothing"


@pytest.mark.parametrize("layout", PAIRS)
def test_encoder_only_merge_needs_and_accepts_a_borrowed_classifier(merge, tiny, tmp_path, layout):
    a, b, rows = PAIRS[layout]
    merged = merge(a, b, *by("average"), "--encoder-only").ok()
    assert read(merged.folder).head is None, "--encoder-only must leave the classifier out"
    report = read_json(merged.folder / "merge_report.json")
    assert (report["head"]["status"], report["can_evaluate"]) == ("none", False)

    evaluate = ["evaluate", merged.folder, "--test-file", tiny / rows, "--max-length", "64"]
    assert_refused(mergese(*evaluate), "classifier", "--head-from")

    mergese(*evaluate, "--head-from", tiny / a, "--json-out", tmp_path / "r.json").ok()
    report = read_json(tmp_path / "r.json")
    assert report["accuracy"] == pytest.approx(models.accuracy(merged.folder, tiny / rows, head_from=tiny / a), abs=1e-3)
    assert report["head"].startswith("from:") and a in report["head"]


@pytest.mark.parametrize("model, options", [
    pytest.param("clone_a", ["--method", "ties", "--trim-percentile", "0", "--weights", "3,1"], id="ties"),
    pytest.param("vuln_hf", ["--method", "average"], id="average")])
def test_merging_a_model_with_itself_gives_that_model(merge, tiny, model, options):
    merged = merge(model, model, *options).ok()
    wrong = differences(every_tensor(merged.folder), every_tensor(tiny / model))
    assert not wrong, f"{len(wrong)} tensors changed, e.g. {wrong[:3]}"


@pytest.mark.parametrize("own_base", ["base", "-"])
def test_each_model_is_compared_with_the_base_it_came_from(merge, tiny, tmp_path, own_base):
    """clone_b as if it had been fine-tuned from another pre-trained model: what it learned is the same,
    so --source-base must lead to the same merged model as when both started from one base."""
    elsewhere = models.another_start(tiny / "base", tmp_path / "other-base")
    moved = models.transplanted(tiny / "clone_b", tiny / "base", elsewhere, tmp_path / "clone-b-moved")
    merged = merge("clone_a", moved, *by("average"), "--source-base",
                   own_base if own_base == "-" else tiny / own_base, "--source-base", elsewhere).ok()
    usual = merge("clone_a", "clone_b", *by("average")).ok()
    assert not differences(every_tensor(merged.folder), every_tensor(usual.folder))

    sources = [m["source_base"] for m in read_json(merged.folder / "merge_report.json")["models"]]
    assert "other-base" in str(sources[1]), f"the report does not say which base was used: {sources}"


@pytest.mark.parametrize("rows", ["mixed", "sorted by label"])
def test_architecture_search_repairs_a_broken_layer(merge, tiny, tmp_path, rows):
    """The base is a working classifier except for one layer. Only a swap of that layer helps.

    Files often list one class first. Then a search that looks at the first rows sees a single class, for
    which no swap can improve the F1 score. The help text promises a sample of the rows."""
    broken = models.damaged(tiny / "vuln_hf", tmp_path / "broken", layer=0)
    data, options = tiny / "single.csv", []
    if rows == "sorted by label":
        [texts], labels = models.rows_of(data)
        labels, texts = zip(*sorted(zip(labels, texts)))
        data, options = models.write_rows(tmp_path / "sorted.csv", [texts], labels), ["--eval-limit", "40"]
    before = models.accuracy(broken, data)
    merged = merge("vuln_hf", "vuln_hf_b", *by("architecture", data), *options, base=broken).ok()
    after = models.accuracy(merged.folder, data)
    assert before < 0.8 < 0.95 < after, f"accuracy was {before:.3f} before the search and {after:.3f} after it"


@pytest.mark.parametrize("other, why", [
    pytest.param("commit_hf", ("label", "class"), id="another number of labels"),
    pytest.param("clone_a", ("classifier", "head"), id="another kind of classifier")])
def test_classifiers_that_do_not_fit_are_left_out_and_the_user_is_told(merge, tiny, other, why):
    """vuln_hf knows 2 labels and commit_hf 3; clone_a has another kind of classifier."""
    merged = merge("vuln_hf", other, *by("average")).ok()
    report = read_json(merged.folder / "merge_report.json")
    assert read(merged.folder).head is None
    assert (report["head"]["status"], report["can_evaluate"]) == ("none", False)
    assert any(word in report["head"]["reason"].lower() for word in why), report["head"]
    said = " ".join(merged.run.output.split()).replace(f"{tiny}/", "")
    assert " ".join(report["head"]["reason"].split()) in said, merged.run.report(
        "Nothing tells the user that the classifier was left out.")
    pair = [read(tiny / "vuln_hf"), read(tiny / other)]
    assert not differences(read(merged.folder).encoder, expected_encoder(read(tiny / "base"), pair, weighted_mean))
