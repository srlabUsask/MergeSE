"""The shared fixture must have the property the other tests rely on."""
import csv
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tiny_models import build  # noqa: E402


@pytest.fixture(scope="module")
def root(tmp_path_factory) -> Path:
    return build(tmp_path_factory.mktemp("tiny"))


def _data(root, name):
    rows = list(csv.DictReader((root / name).open(encoding="utf-8")))
    cols = [[r[c] for r in rows] for c in rows[0] if c != "label"]
    tok = transformers.AutoTokenizer.from_pretrained(str(root / "base"))
    enc = tok(*cols, padding=True, truncation=True, max_length=64, return_tensors="pt")
    return enc, torch.tensor([int(r["label"]) for r in rows])


def _average(a, b):
    return {k: (a[k] + b[k]) / 2 for k in a}


def test_single_input_pair_averages_well(root):
    enc, y = _data(root, "single.csv")
    load = transformers.AutoModelForSequenceClassification.from_pretrained
    a, b = load(str(root / "vuln_hf")).eval(), load(str(root / "vuln_hf_b")).eval()
    acc = {}
    with torch.no_grad():
        acc["a"] = (a(**enc).logits.argmax(-1) == y).float().mean().item()
        acc["b"] = (b(**enc).logits.argmax(-1) == y).float().mean().item()
        a.load_state_dict(_average(a.state_dict(), b.state_dict()))
        acc["average"] = (a(**enc).logits.argmax(-1) == y).float().mean().item()
    assert min(acc.values()) > 0.9, acc


def test_the_model_with_three_classes_knows_them(root):
    enc, y = _data(root, "multi.csv")
    model = transformers.AutoModelForSequenceClassification.from_pretrained(str(root / "commit_hf")).eval()
    with torch.no_grad():
        assert (model(**enc).logits.argmax(-1) == y).float().mean().item() > 0.9


def test_pair_input_pair_averages_well(root):
    enc, y = _data(root, "pairs.csv")

    def parts(name):
        head = torch.load(root / name / "classifier_head.bin", map_location="cpu", weights_only=False)
        return transformers.AutoModel.from_pretrained(str(root / name)).eval(), head["classifier"]

    (ea, ha), (eb, hb) = parts("clone_a"), parts("clone_b")

    def accuracy(enc_model, head):
        with torch.no_grad():
            cls = enc_model(**enc).last_hidden_state[:, 0]
            return ((cls @ head["weight"].T + head["bias"]).argmax(-1) == y).float().mean().item()

    acc = {"a": accuracy(ea, ha), "b": accuracy(eb, hb)}
    ea.load_state_dict(_average(ea.state_dict(), eb.state_dict()))
    acc["average"] = accuracy(ea, _average(ha, hb))
    assert min(acc.values()) > 0.9, acc
