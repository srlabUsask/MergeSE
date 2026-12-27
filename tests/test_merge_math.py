"""Unit tests for the core merge math.

These exercise the algorithmic kernels without needing any HuggingFace
checkpoints - they construct synthetic state dicts directly.
"""
import math
import sys
import weakref
from pathlib import Path
from unittest.mock import Mock

import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mergese import (  # noqa: E402
    architecture_greedy_merge,
    _trim_by_percentile,
    _dare_drop,
    _elect_sign,
    ties_merge,
    dare_ties_merge,
    average_merge,
    pcb_merge,
    wudi_merge,
    _pcb_scores,
    _pcb_threshold,
    _compare,
)
from mergese_tasks import UserError  # noqa: E402


def _sd(seed: int, shape=(8, 8)):
    g = torch.Generator().manual_seed(seed)
    return {"w": torch.randn(*shape, generator=g)}


with_each_method = pytest.mark.parametrize("merge", [
    lambda base, changes, weights: ties_merge(base, changes, weights, 20.0),
    lambda base, changes, weights: dare_ties_merge(base, changes, weights, 20.0, 0.3, 42),
    average_merge, pcb_merge, wudi_merge], ids=["ties", "dare-ties", "average", "pcb", "wudi"])


@with_each_method
@pytest.mark.parametrize("weights", [[1.0, 1.0], [1.0] * 4], ids=["too few", "too many"])
def test_every_model_needs_a_weight(merge, weights):
    """For scripts that call these functions. A model without a weight was left out without a word."""
    with pytest.raises((ValueError, RuntimeError)):
        merge(_sd(0), [_sd(1), _sd(2), _sd(3)], weights)


@with_each_method
def test_a_model_with_the_weight_0_changes_nothing(merge):
    """PCB compares the changes of the models with each other, and looked at this one, too."""
    changes = [_sd(1), _sd(2), _sd(3)]
    merged, _ = merge(_sd(0), changes, [1.0, 2.0, 0.0])
    wanted, _ = merge(_sd(0), changes[:2], [1.0, 2.0])
    assert torch.equal(merged["w"], wanted["w"])


def test_trim_zeros_below_percentile():
    t = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    trimmed, frac = _trim_by_percentile({"w": t}, 20.0)
    assert (trimmed["w"] == 0).sum().item() == 2  # bottom 20%
    assert math.isclose(frac, 0.2, rel_tol=1e-6)


def test_trim_handles_huge_tensors():
    """Regression: torch.quantile() fails for >16M-element tensors; the embedding
    table of a RoBERTa-base checkpoint is 50265 × 768 ≈ 38.6M elements."""
    big = torch.randn(50265, 768)
    trimmed, frac = _trim_by_percentile({"w": big}, 20.0)
    assert trimmed["w"].shape == big.shape
    assert 0.18 < frac < 0.22  # ~20% trimmed, allowing for ties at the cutoff


def test_dare_drops_and_rescales():
    t = torch.ones(10000)
    gen = torch.Generator().manual_seed(0)
    out = _dare_drop({"w": t}, 0.3, gen)["w"]
    # Mean should be ≈ 1.0 because non-dropped entries are scaled by 1/(1-p)
    assert abs(out.mean().item() - 1.0) < 0.05
    # ~30% of entries should be zero
    zero_frac = (out == 0).float().mean().item()
    assert 0.25 < zero_frac < 0.35


def test_dare_drops_other_entries_in_every_model():
    """Two equal models: with one mask for both, half of the changes would be lost. By chance it is a quarter."""
    base, change = {"w": torch.zeros(40_000)}, {"w": torch.ones(40_000)}
    merged, stats = dare_ties_merge(base, [change, change], [1, 1], trim_percentile=0, drop_rate=0.5, seed=1)
    assert (merged["w"] == 0).float().mean().item() == pytest.approx(0.25, abs=0.02)
    assert set(merged["w"].tolist()) == {0.0, 2.0}      # what is left is scaled up
    assert stats["trimmed_fraction"] == 0


def test_dare_ties_reports_what_trimming_removed():
    """Dropped changes are the smallest ones, so trimming by less than the drop rate removes nothing more. The
    report gave the drop as trimmed."""
    base = {"w": torch.zeros(20_000)}
    changes = [_sd(seed, (20_000,)) for seed in (1, 2)]
    plain, stats = dare_ties_merge(base, changes, [1, 1], trim_percentile=0, drop_rate=0.3, seed=1)
    assert stats["trimmed_fraction"] == 0
    same, stats = dare_ties_merge(base, changes, [1, 1], trim_percentile=20, drop_rate=0.3, seed=1)
    assert stats["trimmed_fraction"] == 0 and torch.equal(same["w"], plain["w"])
    other, stats = dare_ties_merge(base, changes, [1, 1], trim_percentile=50, drop_rate=0.3, seed=1)
    assert stats["trimmed_fraction"] == pytest.approx(0.2, abs=0.01) and not torch.equal(other["w"], plain["w"])


def test_elect_sign_majority():
    d1 = {"w": torch.tensor([+1.0, -1.0, +1.0])}
    d2 = {"w": torch.tensor([+1.0, +1.0, -1.0])}
    d3 = {"w": torch.tensor([-1.0, +1.0, +1.0])}
    elected = _elect_sign([d1, d2, d3], [1, 1, 1])["w"]
    # +,+,+
    assert torch.equal(elected, torch.tensor([1.0, 1.0, 1.0]))


def test_average_merge_reduces_to_mean_delta():
    base = {"w": torch.zeros(4)}
    deltas = [
        {"w": torch.tensor([1.0, 1.0, 1.0, 1.0])},
        {"w": torch.tensor([3.0, 3.0, 3.0, 3.0])},
    ]
    merged, stats = average_merge(base, deltas, [1.0, 1.0])
    assert torch.allclose(merged["w"], torch.tensor([2.0, 2.0, 2.0, 2.0]))


def test_ties_merge_resolves_conflicts():
    base = {"w": torch.zeros(4)}
    deltas = [
        {"w": torch.tensor([+1.0, +1.0, -1.0,  0.0])},
        {"w": torch.tensor([+1.0, -1.0, -1.0, +0.5])},
    ]
    merged, stats = ties_merge(base, deltas, [1.0, 1.0], 0.0)
    # Position 0: both +; should be ≈ +1
    assert merged["w"][0].item() > 0.5
    # Position 2: both -; should be ≈ -1
    assert merged["w"][2].item() < -0.5
    assert stats["method"] == "ties"


def test_elect_sign_handles_ragged_deltas():
    """Regression: when `_compute_task_vector` filters a shape-mismatched
    tensor out of one model's delta (e.g. CodeBERT 50265-vocab base vs
    UniXcoder 51416-vocab), the resulting deltas have different keysets.
    The sign-election pass must walk the UNION of keys, not deltas[0].keys(),
    and treat missing entries as a zero vote - without this fix the TIES/
    DARE-TIES/average mergers KeyError'd on prod with these three HF
    checkpoints as inputs."""
    # Both models have 'shared'; only model 1 has 'only_in_1'; only model 2 has 'only_in_2'.
    d1 = {"shared": torch.tensor([+1.0, -1.0]), "only_in_1": torch.tensor([+1.0])}
    d2 = {"shared": torch.tensor([+1.0, +1.0]), "only_in_2": torch.tensor([-1.0])}
    elected = _elect_sign([d1, d2], [1.0, 1.0])
    assert set(elected.keys()) == {"shared", "only_in_1", "only_in_2"}
    # The exclusive keys come straight from the one model that had them.
    assert elected["only_in_1"].item() == 1.0
    assert elected["only_in_2"].item() == -1.0


def test_ties_merge_survives_ragged_deltas():
    """End-to-end: TIES on three deltas with mismatched keysets must produce
    a merged state dict and not crash on `d[name]` for a key one model lacks."""
    base = {
        "shared": torch.zeros(4),
        "only_in_1": torch.zeros(2),
        "only_in_2": torch.zeros(2),
    }
    d1 = {"shared": torch.tensor([1.0, 1.0, -1.0, 0.0]),
          "only_in_1": torch.tensor([0.5, 0.5])}
    d2 = {"shared": torch.tensor([1.0, -1.0, -1.0, 0.5]),
          "only_in_2": torch.tensor([0.5, 0.5])}
    d3 = {"shared": torch.tensor([1.0, 1.0, -1.0, 0.0])}  # third model missing both exclusives
    merged, stats = ties_merge(base, [d1, d2, d3], [1.0, 1.0, 1.0], 0.0)
    # Base keys all present in output; exclusives got only their one model's contribution.
    assert set(merged.keys()) == set(base.keys())
    assert merged["only_in_1"][0].item() > 0  # d1 contributed
    assert merged["only_in_2"][0].item() > 0  # d2 contributed
    assert stats["method"] == "ties"


def test_average_merge_survives_ragged_deltas():
    base = {"a": torch.zeros(2), "b": torch.zeros(2)}
    # Only the first model has 'b'; averaging must not KeyError on d['b'] for d2.
    deltas = [
        {"a": torch.tensor([2.0, 2.0]), "b": torch.tensor([4.0, 4.0])},
        {"a": torch.tensor([4.0, 4.0])},  # no 'b'
    ]
    merged, _ = average_merge(base, deltas, [1.0, 1.0])
    assert torch.allclose(merged["a"], torch.tensor([3.0, 3.0]))
    # 'b' takes the one model's half-weighted delta (only d1 contributed, with norm_w=0.5).
    assert torch.allclose(merged["b"], torch.tensor([2.0, 2.0]))


def test_dare_ties_runs_and_is_deterministic():
    base = {"w": torch.zeros(64)}
    g = torch.Generator().manual_seed(0)
    d1 = {"w": torch.randn(64, generator=g)}
    d2 = {"w": torch.randn(64, generator=g)}
    a, _ = dare_ties_merge(base, [d1, d2], [1.0, 1.0], 20.0, 0.3, seed=7)
    b, _ = dare_ties_merge(base, [d1, d2], [1.0, 1.0], 20.0, 0.3, seed=7)
    assert torch.allclose(a["w"], b["w"])


def test_settings_that_make_no_sense_are_refused_in_python_too():
    """The command line checks its options before. A program that calls these functions gets the same words."""
    base, change = {"w": torch.zeros(4)}, {"w": torch.ones(4)}
    with pytest.raises(UserError, match="--drop-rate must be at least 0 and below 1"):
        dare_ties_merge(base, [change], [1.0], 20.0, 1.0, seed=7)
    with pytest.raises(UserError, match="--pcb-scope must be one of global, tensor"):
        pcb_merge(base, [change], [1.0], scope="layer")
    with pytest.raises(UserError, match="at least one model besides the base"):
        architecture_greedy_merge(base, [], lambda tensors: 1.0)


def test_pcb_scores_by_hand():
    """The formula in the notes of `_pcb_scores`, calculated with plain numbers."""
    changes = [[3.0, -1.0, 2.0, 0.5], [0.5, 1.0, 0.0, -2.0], [1.0, -1.0, 1.0, 1.0]]     # the last ones are all as large
    unit = [[x / math.sqrt(sum(y * y for y in row) / 4) for x in row] for row in changes]
    for k, row in enumerate(changes):
        low, high = min(x * x for x in row), max(x * x for x in row)
        for i, x in enumerate(row):
            within = math.exp(3 * (x * x - low) / (high - low or 1))
            between = math.tanh(unit[k][i] * sum(u[i] for u in unit))
            assert _pcb_scores([torch.tensor(c) for c in changes])[k, i].item() == pytest.approx(within * between, rel=1e-5)


def test_pcb_scores_penalise_cross_task_conflict():
    """Position 1 has a 2-vs-1 disagreement; every other position is unanimous.

    All magnitudes are ±1, so the intra-balancing term is flat and any score
    difference comes purely from inter-balancing (cross-task competition).
    """
    d1 = torch.tensor([1.0, +1.0, 1.0, 1.0])
    d2 = torch.tensor([1.0, +1.0, 1.0, 1.0])
    d3 = torch.tensor([1.0, -1.0, 1.0, 1.0])
    s = _pcb_scores([d1, d2, d3])
    assert s.shape == (3, 4)
    # Unanimous position scores positive for every task.
    assert (s[:, 0] > 0).all()
    # At the contested position the majority still scores positive...
    assert s[0, 1] > 0 and s[1, 1] > 0
    # ...while the dissenting task is pushed negative, so it loses the drop.
    assert s[2, 1] < 0
    # Consensus beats contested for the majority tasks.
    assert s[0, 0] > s[0, 1]


def test_pcb_scores_zero_out_a_deadlocked_position():
    """Two tasks in exact opposition cancel: no consensus, so no update."""
    d1 = torch.tensor([1.0, +1.0, 1.0, 1.0])
    d2 = torch.tensor([1.0, -1.0, 1.0, 1.0])
    s = _pcb_scores([d1, d2])
    assert torch.allclose(s[:, 1], torch.zeros(2), atol=1e-6)
    assert (s[:, 0] > 0).all()


def test_pcb_scores_favour_a_tasks_own_dominant_parameters():
    """Intra-balancing: within one task, the large update outranks the noise."""
    d1 = torch.tensor([5.0, 0.01, 0.01, 0.01])
    d2 = torch.tensor([5.0, 0.01, 0.01, 0.01])
    s = _pcb_scores([d1, d2])
    assert s[0, 0] > s[0, 1]


def test_pcb_threshold_keeps_requested_fraction():
    scores = torch.arange(1000, dtype=torch.float32)
    thr = _pcb_threshold(scores, 0.1)
    kept = (scores > thr).sum().item()
    assert 95 <= kept <= 105
    # ratio of 1.0 means "keep everything" -> no threshold at all
    assert _pcb_threshold(scores, 1.0) is None


def test_pcb_threshold_is_exact_without_sorting():
    """The cutoff is counted instead of sorted, which needs a fraction of the memory. It must be the same
    number that sorting gives, also among ties, zeros, tiny and negative scores."""
    g = torch.Generator().manual_seed(0)
    mixed = torch.randn(5000, generator=g) * torch.randn(5000, generator=g).exp() ** 6
    for scores in (mixed, mixed.round(), -mixed.abs(), mixed * 1e-42, torch.zeros(10),
                   torch.tensor([2.0, -1.0])):
        for ratio in (0.001, 0.1, 0.37, 0.5, 0.999):
            k = scores.numel() - max(1, math.ceil(ratio * scores.numel()))
            wanted = scores.sort().values[k - 1].item() if k >= 1 else None
            assert _pcb_threshold(scores, ratio) == wanted
            assert _pcb_threshold(lambda whole=scores: iter([whole[:1], whole[1:7], whole[7:]]), ratio) == wanted
    assert _pcb_threshold(mixed, 1.0) is None


def test_pcb_scores_of_slices_are_the_scores_of_the_whole():
    from mergese import _pcb_ranges
    g = torch.Generator().manual_seed(1)
    deltas = [torch.randn(1000, generator=g) * s for s in (1.0, 0.01, 5.0)]
    ranges = _pcb_ranges(deltas)
    slices = [_pcb_scores([d[i:i + 300] for d in deltas], ranges) for i in range(0, 1000, 300)]
    assert torch.equal(torch.cat(slices, dim=1), _pcb_scores(deltas))


@pytest.mark.parametrize("scope", ["global", "tensor"])
def test_pcb_merges_large_tensors_like_small_ones(monkeypatch, scope):
    """An embedding table is scored in slices. Each one has to know the range of the whole table."""
    g = torch.Generator().manual_seed(2)
    base = {"table": torch.randn(40, 25, generator=g), "bias": torch.randn(7, generator=g)}
    changes = [{n: torch.randn(t.shape, generator=g) * torch.linspace(0.1, 3, t.numel()).reshape(t.shape)
                for n, t in base.items()} for _ in range(3)]
    whole, wanted = pcb_merge(base, changes, [1, 2, 3], ratio=0.2, scope=scope)
    monkeypatch.setattr("mergese._PCB_SLICE", 64)
    sliced, stats = pcb_merge(base, changes, [1, 2, 3], ratio=0.2, scope=scope)
    assert all(torch.equal(sliced[n], whole[n]) for n in base) and stats == wanted


def test_pcb_progress_ends_at_its_total():
    base = {"a": torch.zeros(50), "b": torch.zeros(5)}
    deltas = [{n: torch.arange(1.0, 1 + t.numel()) * s for n, t in base.items()} for s in (1, -2)]
    for ratio, scope in ((0.1, "global"), (0.999, "global"), (1.0, "global"), (0.1, "tensor"),
                         (0.999, "tensor")):
        update = Mock()
        pcb_merge(base, deltas, [1, 1], ratio=ratio, scope=scope, progress_cb=update)
        seen = [call.args for call in update.call_args_list]
        assert seen == sorted(seen) and seen[-1][0] == seen[-1][1]


def test_merges_do_not_hold_whole_models():
    """Three base-size models used to be in memory at once, several times over: up to 11 GB on a 6 GB server.
    One tensor of each model is needed at a time; a second one may still be around."""
    from mergese import average_merge, dare_ties_merge, wudi_merge
    from mergese_models import LazyTensors
    names = [f"encoder.{i}.weight" for i in range(20)]
    alive = []

    def models():
        def read(name):
            t = torch.ones(4, 4) * (1 + names.index(name))
            alive.append(weakref.ref(t))
            assert sum(ref() is not None for ref in alive) <= 6
            return t
        return [LazyTensors(names, read, lambda name: (4, 4)) for _ in range(3)]
    base = {n: torch.zeros(4, 4) for n in names}
    for merge, options in ((ties_merge, (20.0,)), (dare_ties_merge, (20.0, 0.3, 1)), (average_merge, ()),
                           (pcb_merge, (0.5,)), (pcb_merge, (0.5, 1.0, "tensor")), (wudi_merge, (2,))):
        alive.clear()
        merged, _ = merge(base, models(), [1, 1, 1], *options)
        assert list(merged) == names


def test_pcb_merge_prefers_the_consensus_direction():
    base = {"w": torch.zeros(4)}
    deltas = [
        {"w": torch.tensor([+1.0, +1.0, +1.0, +1.0])},
        {"w": torch.tensor([+1.0, +1.0, +1.0, -1.0])},
        {"w": torch.tensor([+1.0, +1.0, +1.0, -1.0])},
    ]
    merged, stats = pcb_merge(base, deltas, [1.0, 1.0, 1.0], ratio=1.0, lam=1.0)
    assert stats["method"] == "pcb"
    # Positions 0-2 are unanimous -> the merged delta keeps the shared direction.
    assert merged["w"][0].item() > 0.5
    # Position 3 is 2-vs-1 -> the merged delta follows the majority.
    assert merged["w"][3].item() < 0.0


def test_pcb_leaves_out_changes_that_fight_the_others():
    """They have a negative score and count for nothing, also if nothing is dropped. Calculated with plain numbers."""
    changes, weights = [[1.0, 2.0], [1.0, 2.5], [1.0, -0.5]], [1.0, 2.0, 1.0]
    scores = _pcb_scores([torch.tensor(c) for c in changes]).tolist()       # test_pcb_scores_by_hand checks these
    assert scores[2][1] < 0 < min(scores[0][1], scores[1][1])
    merged, _ = pcb_merge({"w": torch.zeros(2)}, [{"w": torch.tensor(c)} for c in changes], weights, ratio=1.0)
    for i, value in enumerate(merged["w"].tolist()):
        counted = [(w * s[i], c[i]) for w, s, c in zip(weights, scores, changes) if s[i] > 0]
        assert value == pytest.approx(sum(share * c for share, c in counted) / sum(share for share, _ in counted))


def test_pcb_merge_drops_all_but_the_kept_ratio():
    base = {"w": torch.zeros(1000)}
    g = torch.Generator().manual_seed(3)
    deltas = [{"w": torch.randn(1000, generator=g)} for _ in range(3)]
    merged, stats = pcb_merge(base, deltas, [1.0, 1.0, 1.0], ratio=0.1)
    assert stats["kept_fraction"] == 300 / 3000         # of the scores of 3 tasks for 1000 parameters
    # Positions where every task was dropped receive no update at all.
    assert (merged["w"] == 0).sum().item() > 0


def test_pcb_lambda_scales_the_merged_task_vector():
    base = {"w": torch.zeros(64)}
    g = torch.Generator().manual_seed(11)
    deltas = [{"w": torch.randn(64, generator=g)} for _ in range(2)]
    a, _ = pcb_merge(base, deltas, [1.0, 1.0], ratio=0.5, lam=1.0)
    b, _ = pcb_merge(base, deltas, [1.0, 1.0], ratio=0.5, lam=2.0)
    assert torch.allclose(b["w"], 2.0 * a["w"], atol=1e-6)


def test_pcb_merge_is_deterministic():
    base = {"w": torch.zeros(128)}
    g = torch.Generator().manual_seed(5)
    deltas = [{"w": torch.randn(128, generator=g)} for _ in range(3)]
    a, _ = pcb_merge(base, deltas, [1.0, 1.0, 1.0], ratio=0.2)
    b, _ = pcb_merge(base, deltas, [1.0, 1.0, 1.0], ratio=0.2)
    assert torch.equal(a["w"], b["w"])


def test_pcb_scope_tensor_applies_ratio_per_tensor():
    """Global ranking lets one tensor dominate the budget; per-tensor doesn't."""
    base = {"big": torch.zeros(2000), "small": torch.zeros(50)}
    g = torch.Generator().manual_seed(9)
    deltas = [
        {"big": torch.randn(2000, generator=g) * 10.0,
         "small": torch.randn(50, generator=g) * 0.001}
        for _ in range(2)
    ]
    per_tensor, st = pcb_merge(base, deltas, [1.0, 1.0], ratio=0.1, scope="tensor")
    # Per-tensor scoping guarantees the small tensor keeps ~10% of its own
    # entries rather than being crowded out by the large one.
    assert (per_tensor["small"] != 0).sum().item() > 0
    assert st["pcb_scope"] == "tensor"


def test_pcb_rejects_invalid_ratio():
    base = {"w": torch.zeros(4)}
    deltas = [{"w": torch.ones(4)}, {"w": torch.ones(4)}]
    with pytest.raises(UserError, match="pcb-ratio"):
        pcb_merge(base, deltas, [1.0, 1.0], ratio=0.0)


def test_how_alike_two_changes_are():
    a, b = torch.tensor([3.0, 4.0, 0.0, 2.0]), torch.tensor([4.0, -3.0, 5.0, 0.0])
    found = _compare([(a, b)])
    assert found["cosine"] == pytest.approx(0)                      # 3 x 4 - 4 x 3
    assert found["sign_agreement"] == pytest.approx(1 / 2)          # of the two values that both changed
    assert found["norm_a"] == pytest.approx(29 ** 0.5) and found["shared_params"] == 4
    assert _compare([(a, a)])["cosine"] == pytest.approx(1) and _compare([(a, -a)])["cosine"] == pytest.approx(-1)
    assert _compare([(a[:2], b[:2]), (a[2:], b[2:])]) == pytest.approx(found)       # tensor by tensor


# ---- binary metric must reject out-of-domain labels / preds -----------------

def test_binary_metric_rejects_out_of_domain(monkeypatch):
    """y_true=[1,1], y_pred=[1,2] previously returned precision=recall=F1=1.0
    because class 2 silently disappeared from the FN count. Now hard-fails."""
    from mergese import _compute_metrics
    with pytest.raises(ValueError, match=r"\{0, 1\}|\{0,1\}"):
        _compute_metrics([1, 1], [1, 2], mode="binary")
    with pytest.raises(ValueError):
        _compute_metrics([0, 1, 2], [0, 1, 0], mode="binary")
    # The in-domain case still works, and accuracy/f1 come out sensibly.
    r = _compute_metrics([0, 1, 1, 0], [0, 1, 0, 0], mode="binary")
    assert r["mode"] == "binary"
    assert 0.0 <= r["f1"] <= 1.0


# ---- heterogeneous head detection must examine every head tensor ------------

@pytest.mark.parametrize("classes, width, words", [
    (3, 768, "a has 2 classes and b has 3 classes"), (2, 512, "are built differently"), (2, 768, None),
])
def test_head_mismatch_in_out_proj_detected(classes, width, words):
    """Two RoBERTa-style specialists where `classifier.dense` is shape-compatible
    but `classifier.out_proj` differs must be flagged as heterogeneous. The
    previous code checked only the first head tensor seen and missed this."""
    from types import SimpleNamespace
    from mergese import _head_problem
    from mergese_models import Head

    def model(path, classes, width):
        shapes = {"classifier.dense.weight": (768, 768), "classifier.dense.bias": (768,),
                  "classifier.out_proj.weight": (classes, width), "classifier.out_proj.bias": (classes,)}
        return SimpleNamespace(path=path, head=Head("model", shapes, classes), config={})
    problem = _head_problem([model("a", 2, 768), model("b", classes, width)])
    assert problem is None if words is None else words in problem


# ---- NaN/Inf weights must be rejected by the CLI ----------------------------

def test_cmd_merge_rejects_nan_weights():
    import click.testing
    from mergese import cli
    runner = click.testing.CliRunner()
    r = runner.invoke(cli, [
        "merge", "a", "b",
        "--base", "base",
        "--method", "ties",
        "--weights", "nan,1",
        "--output", "/tmp/mergese_test_out_should_not_exist",
    ])
    assert r.exit_code != 0
    assert "finite" in (r.output + str(r.exception)).lower()
    # Infs too
    r2 = runner.invoke(cli, [
        "merge", "a", "b",
        "--base", "base",
        "--method", "average",
        "--weights", "inf,1",
        "--output", "/tmp/mergese_test_out_should_not_exist",
    ])
    assert r2.exit_code != 0


@pytest.mark.parametrize("wrapper", ["", "module.", "encoder."])
def test_merge_prefix_aligns_wrapped_specialists(wrapper):
    """A bare encoder base + wrapped `AutoModelForSequenceClassification`
    specialists is a legit input combo that previously triggered a hard
    fail. The names of a wrapped model (`bert.`, `module.bert.`, ...) are
    translated to those of the bare encoder, and nothing is lost on the way."""
    from transformers import BertConfig, BertForSequenceClassification, BertModel
    from mergese_models import _canonical_names, _layout
    config = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=16)
    wrapped = [wrapper + n for n in BertForSequenceClassification(config).state_dict()]
    found, left = _canonical_names(wrapped, _layout(config))
    assert left == [] and sorted(found.values()) == sorted(wrapped)
    assert set(found) == {*BertModel(config).state_dict(), "classifier.weight", "classifier.bias"}


def test_torchscript_wrapper_unwraps_dict_output():
    """This failed because transformers models return
    ModelOutput (a dict-like namedtuple), which torch.jit.trace refuses
    with "Encountering a dict at the output of the tracer...". The export
    wraps the model in a Module that returns a plain tensor."""
    from mergese_models import _runnable

    class _Fake(torch.nn.Module):
        def forward(self, input_ids, attention_mask, return_dict=True):
            scores = input_ids.float() @ torch.ones(input_ids.shape[1], 2)
            return {"logits": scores} if return_dict else (scores, "something else")

    batch = (torch.tensor([[1, 2, 3]]), torch.ones(1, 3, dtype=torch.long))
    wrapped = _runnable(_Fake())
    assert torch.equal(wrapped(*batch), torch.tensor([[6.0, 6.0]]))
    if hasattr(torch.jit, "trace"):
        assert torch.equal(torch.jit.trace(wrapped, batch, strict=False)(*batch), torch.tensor([[6.0, 6.0]]))


# ---- architecture (greedy) merge --------------------------------------------

def test_architecture_greedy_merge_hillclimbs_when_better():
    """Pin the greedy contract: when a specialist's layer scores strictly
    higher on eval_fn, keep the swap; when neither improves, keep base."""
    import torch
    # Minimal "state dict" with two encoder layers.
    def _sd(a0, a1):
        return {
            "encoder.layer.0.weight": torch.tensor([a0]),
            "encoder.layer.1.weight": torch.tensor([a1]),
            # a non-layer tensor that must not get swept into any layer slice:
            "classifier.weight": torch.tensor([99.0]),
        }
    base = _sd(1.0, 1.0)
    spec_a = _sd(2.0, 1.0)   # improves layer 0 if eval_fn rewards it
    spec_b = _sd(1.0, 3.0)   # improves layer 1 if eval_fn rewards it

    # eval_fn: score = sum of layer-0 and layer-1 tensor values. The classifier
    # is ignored so we can tell layer swaps apart from accidental head copies.
    def eval_fn(sd):
        return float(sd["encoder.layer.0.weight"].item() + sd["encoder.layer.1.weight"].item())

    from mergese import architecture_greedy_merge
    merged, stats = architecture_greedy_merge(
        base_sd=base, specialist_sds=[spec_a, spec_b], eval_fn=eval_fn,
    )
    # Both layers took the better specialist's weights.
    assert merged["encoder.layer.0.weight"].item() == 2.0
    assert merged["encoder.layer.1.weight"].item() == 3.0
    assert merged["classifier.weight"].item() == 99.0   # classifier untouched
    assert stats["layer_winners"] == [0, 1]  # specialist 0 won L0, specialist 1 won L1
    assert stats["final_score"] > stats["base_score"]


def test_architecture_greedy_keeps_base_when_no_swap_helps():
    import torch
    sd = {"encoder.layer.0.weight": torch.tensor([5.0])}
    base = sd
    worse = {"encoder.layer.0.weight": torch.tensor([-99.0])}
    from mergese import architecture_greedy_merge
    merged, stats = architecture_greedy_merge(
        base_sd=base, specialist_sds=[worse],
        eval_fn=lambda s: float(s["encoder.layer.0.weight"].item()),
    )
    assert merged["encoder.layer.0.weight"].item() == 5.0
    assert stats["layer_winners"] == [-1]
    assert stats["final_score"] == stats["base_score"]


def test_architecture_greedy_does_not_score_what_it_knows():
    """The shipped example lists the base among the models. Each of its layers was scored again: a third of
    the run, for a result that is known."""
    from mergese import architecture_greedy_merge
    base = {f"encoder.layer.{i}.w": torch.full((2,), float(i)) for i in range(3)}
    other = {name: t + 1 for name, t in base.items()}
    scored = []
    merged, stats = architecture_greedy_merge(base, [dict(base), other], lambda sd: scored.append(sd) or 0.5)
    assert len(scored) == 1 + 3         # the base itself, and the other model's three layers
    assert stats["layer_winners"] == [-1, -1, -1] and stats["swaps_tried"] == 3


def test_architecture_merge_detects_encoder_layout():
    """Covers both the bare-encoder and classification-head-wrapped layouts."""
    from mergese import _encoder_layer_prefixes
    bare = ["encoder.layer.0.weight", "encoder.layer.1.weight", "pooler.weight"]
    pfx, n = _encoder_layer_prefixes(bare)
    assert pfx == "encoder.layer." and n == 2
    wrapped = ["bert.encoder.layer.0.weight", "bert.encoder.layer.1.weight",
               "bert.encoder.layer.2.weight", "classifier.weight"]
    pfx, n = _encoder_layer_prefixes(wrapped)
    assert pfx == "bert.encoder.layer." and n == 3
    import pytest
    with pytest.raises(ValueError, match="encoder.layer"):
        _encoder_layer_prefixes(["no.such.pattern.0"])


# ---- the greedy layer search ----------------------------------------------

_transformers_ok = False
try:
    import transformers as _tx  # noqa: F401
    _transformers_ok = True
except Exception:
    _transformers_ok = False

_needs_transformers = pytest.mark.skipif(
    not _transformers_ok,
    reason="transformers unavailable in this environment",
)


def _plant_head(base_dir, hidden=16):
    """Give a bare encoder a classifier in its own file, as the clone detectors have it."""
    head = torch.nn.Linear(hidden, 2)
    torch.save({"num_labels": 2, "dropout": 0.1, "classifier": head.state_dict()},
               base_dir / "classifier_head.bin")
    return head.state_dict()


@_needs_transformers
def test_build_architecture_eval_fn_accepts_task(monkeypatch, tmp_path):
    """`--task clone_detection` previously NameError'd on `_REGISTRY`
    because mergese.py imports the registry under a different name. Pin
    that supplying a valid task name reaches the metric-mode logic
    without crashing. We mock out the heavy transformers path and just
    exercise the branch that failed."""
    import csv as _csv
    from mergese import _build_architecture_eval_fn
    # Build a 2-row CSV so the empty-dataset check passes.
    csv_path = tmp_path / "e.csv"
    with csv_path.open("w", newline="") as fh:
        w = _csv.writer(fh); w.writerow(["code", "label"])
        w.writerow(["x", "0"]); w.writerow(["y", "1"])
    # Stub a tiny bare encoder so we don't need a real HF checkpoint.
    base_dir = tmp_path / "base"; base_dir.mkdir()
    # Save a minimal BertModel so AutoModel.from_pretrained works.
    from transformers import BertConfig, BertModel, BertTokenizerFast
    cfg = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=32,
                     max_position_embeddings=16)
    m = BertModel(cfg)
    for p in m.parameters(): p.data = p.data.contiguous()
    m.save_pretrained(base_dir, safe_serialization=True)
    vocab = {"[PAD]":0,"[UNK]":1,"[CLS]":2,"[SEP]":3,"[MASK]":4,
             **{f"t{i}":i+5 for i in range(40)}}
    (base_dir / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast.from_pretrained(base_dir).save_pretrained(base_dir)      # version 5 ignores vocab_file=
    _plant_head(base_dir)       # a base without a trained classifier is refused
    # A task argument must not NameError.
    eval_fn = _build_architecture_eval_fn(
        base_path=str(base_dir), resolved_eval_csv=str(csv_path),
        limit=2, batch_size=1, max_length=8, device="cpu",
        task="clone_detection",
    )
    # Can score the base's own state dict (no key mismatch).
    import transformers
    base_sd = transformers.AutoModel.from_pretrained(str(base_dir)).state_dict()
    score = eval_fn(base_sd)
    assert 0.0 <= float(score) <= 1.0


@_needs_transformers
def test_architecture_eval_fn_rejects_empty_eval_csv(monkeypatch, tmp_path):
    """A CSV with only the header previously produced a successful merge
    with zero scored examples. Reject at eval-fn build time."""
    import csv as _csv, click
    from mergese import _build_architecture_eval_fn
    csv_path = tmp_path / "empty.csv"
    with csv_path.open("w", newline="") as fh:
        _csv.writer(fh).writerow(["code", "label"])  # header only
    base_dir = tmp_path / "base"; base_dir.mkdir()
    from transformers import BertConfig, BertModel, BertTokenizerFast
    cfg = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=32,
                     max_position_embeddings=16)
    m = BertModel(cfg)
    for p in m.parameters(): p.data = p.data.contiguous()
    m.save_pretrained(base_dir, safe_serialization=True)
    (base_dir / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n")
    BertTokenizerFast(vocab_file=str(base_dir / "vocab.txt")).save_pretrained(base_dir)
    _plant_head(base_dir)
    with pytest.raises(click.UsageError, match="empty"):
        _build_architecture_eval_fn(
            base_path=str(base_dir), resolved_eval_csv=str(csv_path),
            limit=200, batch_size=4, max_length=16, device="cpu", task="",
        )


@_needs_transformers
def test_architecture_eval_fn_strict_rejects_wrong_layout(monkeypatch, tmp_path):
    """Previously strict=False silently discarded all encoder weights
    whose keys didn't match the shell (bare-encoder merged_sd vs
    classification-head shell with `bert.encoder.` prefix). A wrapper prefix
    is now understood, and names that cannot be are refused, so the hill climb
    never silently scores identical copies of the base."""
    import csv as _csv, click
    from mergese import _build_architecture_eval_fn
    csv_path = tmp_path / "e.csv"
    with csv_path.open("w", newline="") as fh:
        w = _csv.writer(fh); w.writerow(["code", "label"]); w.writerow(["x", "0"])
    base_dir = tmp_path / "base"; base_dir.mkdir()
    from transformers import BertConfig, BertModel, BertTokenizerFast
    cfg = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=32,
                     max_position_embeddings=16)
    m = BertModel(cfg)
    for p in m.parameters(): p.data = p.data.contiguous()
    m.save_pretrained(base_dir, safe_serialization=True)
    (base_dir / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n")
    BertTokenizerFast(vocab_file=str(base_dir / "vocab.txt")).save_pretrained(base_dir)
    _plant_head(base_dir)
    eval_fn = _build_architecture_eval_fn(
        base_path=str(base_dir), resolved_eval_csv=str(csv_path),
        limit=1, batch_size=1, max_length=8, device="cpu", task="",
    )
    sd = m.state_dict()
    assert eval_fn({f"bert.{k}": v for k, v in sd.items()}) == eval_fn(sd)
    with pytest.raises(click.UsageError, match="cannot be scored"):
        eval_fn({f"x_{k}": v for k, v in sd.items()})


@_needs_transformers
def test_architecture_eval_fn_loads_classification_shell(monkeypatch, tmp_path):
    """A wrapped BertForSequenceClassification
    checkpoint has keys like `bert.encoder.layer.N.*` + `classifier.*`.
    Loading those into a bare AutoModel shell was failing with strict=True
    even though the previous iteration of the code worked without a task.
    Eval builder must detect the wrapped layout and use a classification
    shell to match."""
    import csv as _csv
    from mergese import _build_architecture_eval_fn
    from transformers import (BertConfig, BertForSequenceClassification,
                              BertTokenizerFast)
    cfg = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=32,
                     max_position_embeddings=16, num_labels=2)
    m = BertForSequenceClassification(cfg)
    for p in m.parameters(): p.data = p.data.contiguous()
    base_dir = tmp_path / "cls"; base_dir.mkdir()
    m.save_pretrained(base_dir, safe_serialization=True)
    (base_dir / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n")
    BertTokenizerFast(vocab_file=str(base_dir / "vocab.txt")).save_pretrained(base_dir)
    csv_path = tmp_path / "e.csv"
    with csv_path.open("w", newline="") as fh:
        w = _csv.writer(fh); w.writerow(["code", "label"])
        w.writerow(["x", "0"]); w.writerow(["y", "1"])

    eval_fn = _build_architecture_eval_fn(
        base_path=str(base_dir), resolved_eval_csv=str(csv_path),
        limit=2, batch_size=1, max_length=8, device="cpu", task="clone_detection",
    )
    # The eval fn must successfully score the wrapped-cls state dict (the
    # same thing on disk) without raising.
    base_sd = m.state_dict()
    score = eval_fn(base_sd)
    assert 0.0 <= float(score) <= 1.0
    # Provenance must report the trained head, not a random one.
    assert not eval_fn.meta["uses_random_head"]
    assert "AutoModelForSequenceClassification" in eval_fn.meta["head_source"]


@_needs_transformers
def test_architecture_eval_fn_is_deterministic_under_repeated_scoring(monkeypatch, tmp_path):
    """The Dropout module was constructed but never
    put in eval mode, so repeated scoring of the SAME state dict returned
    different F1s (0.00, 0.22, 0.40, 0.55 observed) and the greedy search
    could accept noise as improvement. Fix: dropout.eval(). Pin that
    repeated calls return identical scores."""
    import csv as _csv
    from mergese import _build_architecture_eval_fn
    from transformers import BertConfig, BertModel, BertTokenizerFast
    cfg = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=32,
                     max_position_embeddings=16,
                     hidden_dropout_prob=0.5,
                     attention_probs_dropout_prob=0.5)
    m = BertModel(cfg)
    for p in m.parameters(): p.data = p.data.contiguous()
    base_dir = tmp_path / "bare"; base_dir.mkdir()
    m.save_pretrained(base_dir, safe_serialization=True)
    (base_dir / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n")
    BertTokenizerFast(vocab_file=str(base_dir / "vocab.txt")).save_pretrained(base_dir)
    _plant_head(base_dir)
    csv_path = tmp_path / "e.csv"
    with csv_path.open("w", newline="") as fh:
        w = _csv.writer(fh); w.writerow(["code", "label"])
        for _ in range(8): w.writerow(["foo", "0"]); w.writerow(["bar", "1"])

    eval_fn = _build_architecture_eval_fn(
        base_path=str(base_dir), resolved_eval_csv=str(csv_path),
        limit=16, batch_size=4, max_length=8, device="cpu", task="",
    )
    base_sd = m.state_dict()
    scores = [eval_fn(base_sd) for _ in range(5)]
    # All 5 scores identical - no dropout randomness bleeding through.
    assert len(set(scores)) == 1, f"non-deterministic scoring: {scores}"
    assert eval_fn.meta["uses_random_head"] is False
