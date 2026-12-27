"""`mergese inspect`: a verdict to trust before spending hours on a merge, with its reasons."""
from __future__ import annotations

import pytest
import torch

from . import models
from .contract import INSPECT_REPORT, departures
from .harness import assert_refused, mergese, read_json
from .models import read


@pytest.fixture
def inspect(tiny, tmp_path):
    """Return the report on two models, compared with a base, and the output on screen."""
    def run(first, second):
        done = mergese("inspect", tiny / first, tiny / second, "--base", tiny / "base",
                       "--json-out", tmp_path / "report.json").ok()
        return read_json(tmp_path / "report.json"), done
    return run


def comparison(tiny, first, second, with_head) -> dict:
    """What inspect should find, worked out from the raw files."""
    base, a, b = (read(tiny / name) for name in ("base", first, second))
    names = [n for n in base.encoder if n in a.encoder and n in b.encoder]
    va, vb = (torch.cat([(m.encoder[n].double() - base.encoder[n].double()).flatten() for n in names]
                        + [t.double().flatten() for _, t in sorted(m.head.items()) if with_head]) for m in (a, b))
    return {"shared_params": va.numel(), "norm_a": va.norm().item(), "norm_b": vb.norm().item(),
            "cosine": torch.nn.functional.cosine_similarity(va, vb, dim=0).item()}


@pytest.mark.parametrize("first, second", [("clone_a", "clone_b"), ("vuln_hf", "vuln_hf_b")],
                         ids=["classifier in its own file", "classifier inside, names start with roberta."])
def test_two_fine_tunes_of_one_task(inspect, tiny, first, second):
    report, _ = inspect(first, second)
    assert not departures(report, INSPECT_REPORT)
    assert report["verdict"] == "COMPATIBLE", report["reasons"]
    assert report["reasons"] and all(r.strip() for r in report["reasons"]), "the verdict is not explained"
    assert [(m["num_labels"], m["has_head"]) for m in report["models"]] == [(2, True)] * 2
    [pair] = report["pairs"]
    assert first in pair["a"] and second in pair["b"]
    options = [comparison(tiny, first, second, with_head) for with_head in (False, True)]
    expected = next((o for o in options if o["shared_params"] == pair["shared_params"]), None)
    assert expected, f"{pair['shared_params']} shared parameters, expected {[o['shared_params'] for o in options]}"
    assert {k: pair[k] for k in expected} == pytest.approx(expected, rel=1e-3)


def test_models_of_different_size(inspect, merge, tiny, tmp_path):
    small = models.smaller_model(tiny / "base", tmp_path / "small")
    report, _ = inspect("clone_a", small)
    assert report["verdict"] == "INCOMPATIBLE"
    assert "48" in str(report["reasons"]) and "32" in str(report["reasons"]), report["reasons"]
    assert_refused(merge("clone_a", small, "--method", "average").run, "48", "32")


def test_models_that_read_text_differently(inspect, merge, tiny, tmp_path):
    """Two words have swapped numbers in one vocabulary. The shapes fit, but the merged model would misread
    every input for one of the two. Verdict and merge must agree on how bad that is."""
    other = models.with_other_vocabulary(tiny / "clone_b", tmp_path / "other-vocabulary")
    report, _ = inspect("clone_a", other)
    assert report["verdict"] != "COMPATIBLE"
    about = ("tokenizer", "vocabular")
    assert any(word in str(report["reasons"]).lower() for word in about), report["reasons"]
    run = merge("clone_a", other, "--method", "average").run
    if report["verdict"] == "INCOMPATIBLE":
        assert_refused(run, about)
    else:
        assert any(word in w.lower() for w in run.ok().warnings() for word in about), run.report(
            "inspect calls this risky, but merge says nothing.")


def test_models_that_started_from_different_bases(inspect, tiny, tmp_path):
    a = models.with_config(tiny / "clone_a", tmp_path / "a", _name_or_path="microsoft/codebert-base")
    b = models.with_config(tiny / "clone_b", tmp_path / "b", _name_or_path="microsoft/unixcoder-base")
    report, _ = inspect(a, b)
    assert [m["recorded_base"] for m in report["models"]] == ["microsoft/codebert-base", "microsoft/unixcoder-base"]
    assert report["verdict"] != "COMPATIBLE", "the task vectors have different starting points"
    assert "codebert-base" in str(report["reasons"]) and "unixcoder-base" in str(report["reasons"]), report["reasons"]


def test_different_number_of_labels(inspect):
    report, _ = inspect("vuln_hf", "commit_hf")
    assert [m["num_labels"] for m in report["models"]] == [2, 3]
    assert any(word in str(report["reasons"]).lower() for word in ("label", "class")), report["reasons"]
