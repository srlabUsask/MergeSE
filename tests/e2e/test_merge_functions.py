"""The merge arithmetic on random numbers, against short reference versions and against rules that every
sensible merge obeys. The functions run in the interpreter under test, in one go."""
from __future__ import annotations

import random
import subprocess
from pathlib import Path

import pytest
import torch

from .conftest import once
from .harness import PYTHON, ROOT, user_env
from .models import published_ties, weighted_mean

RUNNER = """
import sys, torch
sys.path.insert(0, sys.argv[1])
import mergese
cases = torch.load(sys.argv[2], weights_only=False)
torch.save([getattr(mergese, name)(*args)[0] for name, args in cases], sys.argv[3])
"""
# Arguments after (base, updates, weights).
METHODS = {"average": ("average_merge",), "ties": ("ties_merge", 20.0), "dare-ties": ("dare_ties_merge", 20.0, 0.3, 42),
           "wudi": ("wudi_merge", 25, 1e-3, "cpu"), "pcb": ("pcb_merge", 0.3), "pcb per tensor": ("pcb_merge", 0.3, 1.0, "tensor")}
ROUNDS = 12


def problem(rng: random.Random, sizes=None) -> tuple:
    """A random base, the updates of two to four models, and their weights."""
    noise = torch.Generator().manual_seed(rng.randrange(2**31))
    sizes = sizes or {"encoder.layer.0.output.dense.weight": (rng.randint(1, 9), rng.randint(1, 9)),
                      "encoder.layer.0.output.dense.bias": (rng.randint(1, 9),),
                      "embeddings.word_embeddings.weight": (rng.randint(1, 30), 4)}
    base = {name: torch.randn(size, generator=noise) for name, size in sizes.items()}
    updates = [{name: 0.1 * torch.randn(size, generator=noise) for name, size in sizes.items()}
               for _ in range(rng.randint(2, 4))]
    return base, updates, [round(rng.uniform(0.1, 5), 3) for _ in updates]


def trimmed(update: torch.Tensor, percentile: float) -> torch.Tensor:
    """The update without its smallest `percentile` percent of values."""
    drop = round(update.numel() * percentile / 100)
    out = update.clone().flatten()
    out[out.abs().argsort()[:drop]] = 0
    return out.reshape(update.shape)


class Batch:
    """Collects merges under a name, so that all of them can run in one process."""
    def __init__(self):
        self.calls, self.names = [], {}

    def add(self, name, method, base, updates, weights):
        function, *extra = method
        self.names.setdefault(name, []).append(len(self.calls))
        self.calls.append((function, (base, updates, weights, *extra)))


def all_merges() -> tuple:
    rng, batch, inputs = random.Random(2024), Batch(), {}
    for i in range(ROUNDS):
        base, updates, weights = problem(rng)
        inputs[i] = base, updates, weights
        batch.add("ties, nothing trimmed", ("ties_merge", 0.0), base, updates, weights)
        batch.add("dare, nothing dropped", ("dare_ties_merge", 20.0, 0.0, 1), base, updates, weights)
        # One tensor with 20 values: 5 percent steps then drop a whole number of them, with nothing to round.
        percentile = rng.choice([5, 10, 25, 50, 75, 90])
        one = problem(rng, {"x.dense.weight": (4, 5)})
        inputs["trim", i] = *one, percentile
        batch.add("ties, trimmed", ("ties_merge", float(percentile)), *one)
        order = rng.sample(range(len(updates)), len(updates))
        for name, method in METHODS.items():
            batch.add(name, method, base, updates, weights)
            batch.add(f"{name}, all weights doubled", method, base, updates, [2 * w for w in weights])
            batch.add(f"{name}, weights as shares", method, base, updates, [w / sum(weights) for w in weights])
            batch.add(f"{name}, other order", method, base, [updates[k] for k in order], [weights[k] for k in order])
        for name in ("average", "wudi"):
            batch.add(f"{name}, twins", METHODS[name], base, [updates[0]] * len(weights), weights)
        batch.add("ties, twins", ("ties_merge", 0.0), base, [updates[0]] * len(weights), weights)
        batch.add("pcb, twins", ("pcb_merge", 1.0), base, [updates[0]] * len(weights), weights)
    return batch, inputs


@pytest.fixture(scope="session")
def merges(shared):
    """name -> list of merged models, one for each round; and the inputs of each round."""
    batch, inputs = all_merges()

    def run(folder: Path):
        torch.save(batch.calls, folder / "cases.pt")
        done = subprocess.run([PYTHON, "-c", RUNNER, str(ROOT), str(folder / "cases.pt"), str(folder / "results.pt")],
                              env=user_env(), cwd=folder, capture_output=True, text=True, timeout=120)
        return done.returncode, done.stderr[-3000:]

    code, errors = once(shared / "merge-functions", run)
    assert code == 0, f"the merge functions cannot be called: {errors}"
    results = torch.load(shared / "merge-functions" / "results.pt", weights_only=False)
    return {name: [results[i] for i in where] for name, where in batch.names.items()}, inputs


def allowed(method) -> float:
    """WUDI ends in Adam steps of a fixed size (here 0.001), which turn rounding noise into visible digits."""
    return 5e-3 if method == "wudi" else 1e-5


def compare(actual: list, expected: list, tolerance=1e-5):
    off = [max((got[name].double() - want[name].double()).abs().max().item() for name in want)
           for got, want in zip(actual, expected, strict=True)]
    assert max(off) <= tolerance, f"{sum(o > tolerance for o in off)} of {len(off)} random cases are off, by up to {max(off):.3g}"


@pytest.mark.parametrize("name, combine", [("average", weighted_mean), ("ties, nothing trimmed", published_ties)])
def test_same_as_the_reference(merges, name, combine):
    results, inputs = merges
    compare(results[name], [{n: base[n] + combine([u[n] for u in updates], weights) for n in base}
                            for base, updates, weights in (inputs[i] for i in range(ROUNDS))])


def test_ties_trims_the_smallest_updates(merges):
    results, inputs = merges
    expected = []
    for i in range(ROUNDS):
        base, updates, weights, percentile = inputs["trim", i]
        expected.append({n: base[n] + published_ties([trimmed(u[n], percentile) for u in updates], weights) for n in base})
    compare(results["ties, trimmed"], expected)


def test_dare_without_dropping_is_ties(merges):
    compare(merges[0]["dare, nothing dropped"], merges[0]["ties"])


@pytest.mark.parametrize("change", ["all weights doubled", "weights as shares"])
@pytest.mark.parametrize("method", METHODS)
def test_only_the_ratio_of_the_weights_matters(merges, method, change):
    compare(merges[0][f"{method}, {change}"], merges[0][method], allowed(method))


@pytest.mark.parametrize("method", [m for m in METHODS if m != "dare-ties"])
def test_order_of_the_models_does_not_matter(merges, method):
    compare(merges[0][f"{method}, other order"], merges[0][method], allowed(method))


@pytest.mark.parametrize("method", ["average", "ties", "wudi", "pcb"])
def test_identical_models_give_that_model(merges, method):
    results, inputs = merges
    itself = [{n: base[n] + updates[0][n] for n in base} for base, updates, _ in (inputs[i] for i in range(ROUNDS))]
    compare(results[f"{method}, twins"], itself, allowed(method))
