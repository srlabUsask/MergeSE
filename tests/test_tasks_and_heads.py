"""Tests for the task registry, the metrics, and tensors that do not fit together."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mergese import (  # noqa: E402
    _compute_task_vector,
    _compute_metrics,
)
import mergese_tasks  # noqa: E402
from test_engine_fixtures import report  # noqa: E402


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

def test_registry_has_expected_tasks():
    names = set(mergese_tasks.names())
    for required in (
        "clone_detection", "vulnerability_detection", "defect_prediction",
        "code_smell_detection", "commit_classification", "code_review",
        "comment_classification", "type_inference", "exception_type", "custom",
    ):
        assert required in names, f"missing task: {required}"


def test_registry_specs_are_consistent():
    for t in mergese_tasks.all_tasks():
        assert t.input_kind in ("single", "pair", "auto")
        assert t.metric in ("binary_f1", "macro_f1", "accuracy", "auto")
        # pair tasks must have code1/code2 columns (except custom/auto)
        if t.input_kind == "pair" and t.csv_columns:
            assert "code1" in t.csv_columns and "code2" in t.csv_columns


def test_pick_metric_uses_task_then_labels():
    vuln = mergese_tasks.get("vulnerability_detection")
    commit = mergese_tasks.get("commit_classification")
    custom = mergese_tasks.get("custom")
    assert mergese_tasks.pick_metric(vuln,   [0, 1, 0, 1])     == "binary"
    assert mergese_tasks.pick_metric(commit, [0, 1, 2, 0])     == "macro"
    assert mergese_tasks.pick_metric(custom, [0, 1, 0, 1])     == "binary"
    assert mergese_tasks.pick_metric(custom, [0, 1, 2, 0])     == "macro"
    assert mergese_tasks.pick_metric(None,   [0, 0, 1, 1])     == "binary"


def test_custom_goes_by_the_classes_of_the_model(models, tmp_path):
    """Its description said that the labels of the test data decide. They did, up to 2.0.0."""
    rows = [row for row in (models / "multi.csv").read_text().splitlines() if not row.endswith(",2")]
    (tmp_path / "two.csv").write_text("\n".join(rows) + "\n")
    for model, mode in ("commit_hf", "macro"), ("vuln_hf", "binary"):
        made = report(tmp_path, "evaluate", models / model, "--test-file", tmp_path / "two.csv", "--task", "custom")
        assert made["mode"] == mode
    description = mergese_tasks.get("custom").description
    assert "binary F1 if the model has two classes, else macro F1" in description


# ---------------------------------------------------------------------------
# tensors of other shapes
# ---------------------------------------------------------------------------

def test_compute_task_vector_leaves_out_other_shapes():
    base = {
        "encoder.weight":    torch.zeros(4, 4),
        "classifier.weight": torch.zeros(2, 4),   # binary head in base
    }
    model = {
        "encoder.weight":    torch.ones(4, 4),
        "classifier.weight": torch.ones(5, 4),    # 5-class head in fine-tuned model
    }
    delta = _compute_task_vector(model, base, base.keys())
    assert "encoder.weight" in delta
    assert "classifier.weight" not in delta


# ---------------------------------------------------------------------------
# multi-class metric
# ---------------------------------------------------------------------------

def test_metrics_binary_mode():
    m = _compute_metrics([0, 1, 1, 0, 1], [0, 1, 0, 0, 1], mode="binary")
    assert m["mode"] == "binary"
    assert m["accuracy"] == pytest.approx(4 / 5)
    # tp=2, fp=0, fn=1 -> prec=1, rec=2/3, f1=4/5
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"]    == pytest.approx(2 / 3)
    assert m["f1"]        == pytest.approx(0.8)
    with pytest.raises(ValueError):         # a row without an answer must not drop out unnoticed
        _compute_metrics([0, 1, 1], [0, 1], mode="binary")


def test_metrics_macro_mode():
    y_true = [0, 1, 2, 0, 1, 2]
    y_pred = [0, 1, 1, 0, 2, 2]
    m = _compute_metrics(y_true, y_pred, mode="macro")
    assert m["mode"] == "macro"
    assert m["num_classes"] == 3
    assert "per_class" in m and set(m["per_class"].keys()) == {"0", "1", "2"}
    # macro-F1 must lie within [0, 1]
    assert 0.0 <= m["f1"] <= 1.0


def test_macro_f1_leaves_out_classes_that_never_occur():
    """Like that of scikit-learn. An F1 of 0 for class 1 would pull down a model that has no row wrong."""
    m = _compute_metrics([0, 2, 2], [0, 2, 2], mode="macro")
    assert m["f1"] == 1.0 and m["num_classes"] == 2
    # A class that only the model sees in the data does count.
    assert _compute_metrics([0, 2], [0, 1], mode="macro")["f1"] == pytest.approx(1 / 3)


def test_metrics_auto_picks_binary_for_01():
    m = _compute_metrics([0, 1, 1, 0], [0, 1, 1, 1], mode="auto")
    assert m["mode"] == "binary"


def test_metrics_auto_picks_macro_for_multiclass():
    m = _compute_metrics([0, 1, 2, 0], [0, 2, 1, 0], mode="auto")
    assert m["mode"] == "macro"


# ---------------------------------------------------------------------------
# architecture-greedy eval must tolerate TF-era LayerNorm key names
# ---------------------------------------------------------------------------
#
# Stress testing against the deployed service showed `architecture_greedy_merge`
# failing on bundled fine-tunes trained with older HuggingFace Transformers:
# those checkpoints save LayerNorm params under `LayerNorm.gamma`/`.beta`
# while modern Transformers names them `LayerNorm.weight`/`.bias`. The
# strict=True load_state_dict path blew up with a Missing-keys error. We now
# remap the keys inside eval_fn before the load; this test pins that remap.

def test_layernorm_key_remap_translates_gamma_beta():
    """Verify the normalisation path renames all gamma/beta LayerNorm keys."""
    from mergese_models import _normalize_layernorm_keys
    old_sd = {
        "embeddings.LayerNorm.gamma": torch.ones(4),
        "embeddings.LayerNorm.beta": torch.zeros(4),
        "encoder.layer.0.attention.output.LayerNorm.gamma": torch.ones(4),
        "encoder.layer.0.attention.output.LayerNorm.beta": torch.zeros(4),
        "encoder.layer.0.output.LayerNorm.gamma": torch.ones(4),
        "encoder.layer.0.output.LayerNorm.beta": torch.zeros(4),
        # Non-LayerNorm key: must pass through untouched.
        "encoder.layer.0.attention.self.query.weight": torch.randn(4, 4),
    }
    renamed = _normalize_layernorm_keys(old_sd)
    assert "embeddings.LayerNorm.weight" in renamed
    assert "embeddings.LayerNorm.bias" in renamed
    assert "encoder.layer.0.attention.output.LayerNorm.weight" in renamed
    assert "encoder.layer.0.attention.output.LayerNorm.bias" in renamed
    assert "encoder.layer.0.output.LayerNorm.weight" in renamed
    assert "encoder.layer.0.output.LayerNorm.bias" in renamed
    assert "encoder.layer.0.attention.self.query.weight" in renamed
    assert not any(k.endswith(".gamma") or k.endswith(".beta") for k in renamed)


def test_layernorm_key_remap_is_a_noop_for_modern_checkpoint():
    """A modern state_dict must pass through unchanged - same object, zero copy."""
    from mergese_models import _normalize_layernorm_keys
    modern_sd = {
        "embeddings.LayerNorm.weight": torch.ones(4),
        "embeddings.LayerNorm.bias": torch.zeros(4),
    }
    out = _normalize_layernorm_keys(modern_sd)
    assert out is modern_sd, "no-op must return the same dict object"
