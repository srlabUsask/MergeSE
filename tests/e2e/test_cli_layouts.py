"""Checkpoints come in many wrappings: name prefixes, old names, .bin files, shards, half precision.
The numbers inside are what counts, so the result must be the same as for the plain version."""
from __future__ import annotations

import shutil
from functools import partial

import pytest

from . import models
from .harness import mergese, read_json
from .models import differences, expected_encoder, expected_head, read, weighted_mean

BASES = {
    "language model with roberta. prefix": models.as_language_model,
    "LayerNorm.gamma and .beta": models.with_old_layernorm_names,
    "pytorch_model.bin": models.as_bin,
    "pytorch_model.bin from before 2020": partial(models.as_bin, old_format=True),
    "three shards": models.as_shards,
}


def with_a_forgotten_backup(src, dst):
    """Transformers reads model.safetensors and nothing else; other weight files must not leak in."""
    models.copy_model(src, dst)
    shutil.copy(src.parent / "base" / "model.safetensors", dst / "model_before_training.safetensors")
    return dst


FINE_TUNES = {
    "roberta. prefix and separate classifier": ("clone_a", models.with_wrapper_names),
    "pytorch_model.bin": ("clone_a", models.as_bin),
    "classifier_head.safetensors": ("clone_a", models.with_safe_head),
    "LayerNorm.gamma and .beta": ("vuln_hf", models.with_old_layernorm_names),
    "three shards": ("vuln_hf", models.as_shards),
    "backup file next to the model": ("vuln_hf", with_a_forgotten_backup),
    "half precision": ("vuln_hf", models.in_half_precision),
}
PARTNER = {"clone_a": "clone_b", "vuln_hf": "vuln_hf_b"}
ROWS = {"clone_a": "pairs.csv", "vuln_hf": "single.csv"}


def check_mean(merged, tiny, base, first, partner, rows, tolerance=1e-5):
    merged.ok()
    pair, result = [read(tiny / first), read(tiny / partner)], read(merged.folder)
    wrong = differences(result.encoder, expected_encoder(read(base), pair, weighted_mean), tolerance)
    assert not wrong, merged.run.report(f"{len(wrong)} encoder tensors are not the mean, e.g. {wrong[:3]}.")
    wrong = differences(result.head or {}, expected_head(pair, weighted_mean), tolerance)
    assert not wrong, merged.run.report(f"The classifier is not the mean of the two: {wrong}.")
    assert models.accuracy(merged.folder, tiny / rows) > 0.9


@pytest.mark.parametrize("wrapping", BASES)
def test_base_in_another_wrapping(merge, tiny, tmp_path, wrapping):
    base = BASES[wrapping](tiny / "base", tmp_path / "base")
    check_mean(merge("clone_a", "clone_b", "--method", "average", base=base),
               tiny, base, "clone_a", "clone_b", "pairs.csv")


@pytest.mark.parametrize("wrapping", FINE_TUNES)
def test_fine_tune_in_another_wrapping(merge, tiny, tmp_path, wrapping):
    name, wrap = FINE_TUNES[wrapping]
    variant = wrap(tiny / name, tmp_path / name)
    check_mean(merge(variant, PARTNER[name], "--method", "average"), tiny, tiny / "base", name, PARTNER[name],
               ROWS[name], tolerance=4e-3 if wrapping == "half precision" else 1e-5)


@pytest.mark.parametrize("name, wrap", [
    ("clone_a", lambda src, dst: models.as_bin(models.with_old_layernorm_names(src, f"{dst}-1"), dst)),
    ("clone_a", lambda src, dst: models.with_safe_head(models.with_wrapper_names(src, f"{dst}-1"), dst)),
    ("vuln_hf", models.as_shards),
    ("vuln_hf", models.in_half_precision),
], ids=["old names in a .bin file", "roberta. prefix and classifier_head.safetensors", "shards", "half precision"])
def test_evaluation_does_not_depend_on_the_wrapping(tiny, tmp_path, name, wrap):
    # A model that is right in some rows only. A random classifier would sometimes hit 0.0, 0.5 or 1.0,
    # but not these four numbers.
    model = models.undecided(tiny / name, tmp_path / name)
    expected = models.by_hand(*models.predictions(model, tiny / ROWS[name]), macro=False)[0]
    mergese("evaluate", wrap(model, tmp_path / "wrapped"), "--test-file", tiny / ROWS[name], "--max-length", "64",
            "--json-out", tmp_path / "r.json").ok()
    report = read_json(tmp_path / "r.json")
    assert {k: report[k] for k in expected} == pytest.approx(expected), "the wrapping changed the model's answers"
