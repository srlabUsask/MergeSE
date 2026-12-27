"""What the library says about a model without opening it: the page decides by it what can be done with the model."""
import json
import os

import pytest

pytest.importorskip("flask")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from safetensors.torch import save_file  # noqa: E402

from mergese_models import load_model  # noqa: E402
from test_engine_families import CONFIGS, family  # noqa: E402
from test_engine_fixtures import tensors  # noqa: E402
from test_server_support import load_server, make_model, model_files, safetensors  # noqa: E402


@pytest.mark.parametrize("ending", ["safetensors", "bin"])
@pytest.mark.parametrize("kind", sorted(CONFIGS))
def test_the_library_sees_every_classifier(monkeypatch, tmp_path, kind, ending):
    """It said "no classifier" of detectors made from CodeT5 or PLBART, and of LineVul as its authors publish it, whose
    config.json is that of the pre-trained model. So the page wanted another one for their evaluation."""
    if not hasattr(transformers, CONFIGS[kind][0]):
        pytest.skip("not in this version of transformers")
    s = load_server(monkeypatch, tmp_path)
    family(tmp_path, kind, classes=(2, 3))
    (tmp_path / "a" / "config.json").write_bytes((tmp_path / "base" / "config.json").read_bytes())
    for name, classes in (("base", None), ("a", 2), ("b", 3)):
        folder = tmp_path / name
        if ending == "bin":
            torch.save(tensors(folder), folder / "pytorch_model.bin")
            (folder / "model.safetensors").unlink()
        told = s.facts.model_facts(folder)
        assert (told["has_head"], told["num_labels"]) == (classes is not None, classes), name
        assert told["has_head"] == (load_model(str(folder)).head is not None), "the command line tool knows better"


@pytest.mark.parametrize("name, wanted", [
    ("model.classifier.out_proj", (True, 5)), ("classifier.classifier", (True, 5)),
    ("clf.out", (None, None)), ("head", (None, None)),                      # only the command line tool can tell
    ("cls.predictions.decoder", (False, None)), ("lm_head", (False, None)), ("pooler.dense", (False, None)),
])
def test_what_the_name_of_a_layer_tells(monkeypatch, tmp_path, name, wanted):
    s = load_server(monkeypatch, tmp_path)
    folder = make_model(tmp_path / "model")
    for number, save in enumerate((lambda t: save_file(t, folder / "model.safetensors"),
                                   lambda t: torch.save(t, folder / "pytorch_model.bin"),
                                   lambda t: torch.save(t, folder / "pytorch_model.bin", pickle_protocol=4),
                                   lambda t: torch.save(t, folder / "pytorch_model.bin", _use_new_zipfile_serialization=False))):
        for file in (*folder.glob("*.safetensors"), *folder.glob("*.bin")):
            file.unlink()
        model = {"encoder.layer.0.dense.weight": torch.zeros(4, 4), "scale": torch.tensor(1.5),
                 "filter": torch.zeros(3, 1, 2, 2).half(), f"{name}.weight": torch.nn.Parameter(torch.zeros(5, 4)),
                 f"{name}.bias": torch.zeros(5)}
        save(model)
        told = s.facts.model_facts(folder)
        assert (told["has_head"], told["num_labels"]) == wanted, number
        assert s.facts._shapes(folder) == {n: list(t.shape) for n, t in model.items()}, number


@pytest.mark.parametrize("form", [{}, {"pickle_protocol": 4}, {"_use_new_zipfile_serialization": False}],
                         ids=["new", "protocol 4", "old"])
@pytest.mark.parametrize("around", [
    lambda t: {"epoch": 3, "model_state_dict": t, "loss": torch.tensor(0.1)},
    lambda t: {"state_dict": {f"model.{n}": torch.nn.Parameter(x) for n, x in t.items()}, "optimizer_states": []},
    # A pickle holds each text only once. The names of the tensors are then only pointed at.
    lambda t: {"optimizer": {"param_groups": [{"param_names": list(t)}]}, "model": t},
], ids=["epoch first", "Lightning", "names first"])
def test_the_library_sees_the_classifier_in_a_training_checkpoint(monkeypatch, tmp_path, around, form):
    """It said "no classifier" of such a model, or did not know its classes."""
    s = load_server(monkeypatch, tmp_path)
    folder = make_model(tmp_path / "model")
    (folder / "model.safetensors").unlink()
    model = {"classifier.weight": torch.zeros(3, 4), "classifier.bias": torch.zeros(3), "encoder.layer.0.dense.weight": torch.zeros(4, 4)}
    torch.save(around(model), folder / "pytorch_model.bin", **form)
    told = s.facts.model_facts(folder)
    assert (told["has_head"], told["num_labels"]) == (True, 3)
    found = {n.removeprefix("model."): shape for n, shape in s.facts._shapes(folder).items()}
    assert found.items() >= {n: list(t.shape) for n, t in model.items()}.items()


def test_facts_from_pickle_files(monkeypatch, tmp_path):
    """The operator's own models may hold pickle files. What they say is read, but nothing in them is run."""
    s = load_server(monkeypatch, tmp_path, MERGESE_CHECKPOINTS=tmp_path / "ckpts")
    client, folder = s.app.app.test_client(), tmp_path / "ckpts" / "mine"

    def facts():
        (entry,) = client.get("/api/library").get_json()["server"]
        return entry["model"]["has_head"], entry["model"]["num_labels"]

    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"model_type": "roberta"}))
    torch.save({"classifier.weight": torch.zeros(3, 4)}, folder / "pytorch_model.bin")
    assert facts() == (True, 3)
    # Files that come later are noticed without a restart.
    (folder / "pytorch_model.bin").unlink()
    (folder / "model.safetensors").write_bytes(safetensors())
    assert facts() == (False, None)
    layer = {"weight": torch.zeros(300, 4), "bias": torch.zeros(300)}
    torch.save({"classifier": layer, "dropout": 0.1, "num_labels": 300}, folder / "classifier_head.bin")
    assert facts() == (True, 300)
    torch.save(torch.nn.Linear(4, 5).state_dict(), folder / "classifier_head.bin")
    assert facts() == (True, 5)

    class Trap:
        def __reduce__(self):
            return os.mkdir, (str(tmp_path / "trapped"),)
    torch.save({"classifier": Trap(), "num_labels": 300}, folder / "classifier_head.bin")
    assert facts() == (True, None) and not (tmp_path / "trapped").exists()
    torch.save({"num_labels": 300, "classifier": layer}, folder / "classifier_head.bin", _use_new_zipfile_serialization=False)
    assert facts() == (True, 300)               # as it was until 2020
    (folder / "classifier_head.bin").write_bytes(b"damaged")
    assert facts() == (True, None)
    for file in ("classifier_head.bin", "model.safetensors"):
        (folder / file).unlink()
    weights = folder / "pytorch_model.bin"
    torch.save({"classifier.weight": torch.zeros(3, 4), "other": Trap()}, weights)
    assert facts() == (True, 3) and not (tmp_path / "trapped").exists()
    whole = weights.read_bytes()
    too_long = {"n" * 1000 + str(i): torch.zeros(1) for i in range(1100)}
    for damage in (lambda: weights.write_bytes(b""), lambda: weights.write_bytes(b"damaged"),
                   lambda: weights.write_bytes(whole[:-100]), lambda: torch.save({}, weights),
                   lambda: torch.save(too_long, weights)):
        damage()
        assert facts() == (None, None)          # not known, which is not the same as none


def test_a_model_is_looked_up_again_after_every_change(monkeypatch, tmp_path):
    """The clock that files get their time from moves in steps of some milliseconds."""
    s = load_server(monkeypatch, tmp_path, MERGESE_CHECKPOINTS=tmp_path / "ckpts")
    folder = make_model(tmp_path / "ckpts" / "mine")
    config = folder / "config.json"
    then = config.stat().st_mtime_ns
    assert s.facts.model_facts(folder)["vocab_size"] == 9
    config.write_bytes(model_files(vocab_size=50_000)["config.json"])
    os.utime(config, ns=(then, then))
    assert s.facts.model_facts(folder)["vocab_size"] == 50_000
    config.write_bytes(model_files(vocab_size=60_000)["config.json"])      # later, and just as large
    os.utime(config, ns=(then, then + 10 ** 9))
    assert s.facts.model_facts(folder)["vocab_size"] == 60_000
