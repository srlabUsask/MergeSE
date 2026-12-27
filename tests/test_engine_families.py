"""Models that are built differently from RoBERTa: CodeT5, PLBART, CodeGPT, BERT and others.

They are tiny here and not trained. What counts is that MergeSE computes what transformers computes, and
that a merge treats every tensor as what it is.
"""
import csv
import json
import re
import shutil
import subprocess
import sys

import pytest
import torch
from safetensors.torch import save_file

import mergese
import tiny_models
import transformers
from mergese_models import Runner, _layout, _what_it_computes, load_model
from test_engine_export import exports_gpt2, needs_onnx, needs_torchscript, run_onnx, run_torchscript
from test_engine_fixtures import assert_same, edit_json, error, report, rewrite, run, tensors
from test_engine_merge import check_card

SMALL = {"hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 32,
         "max_position_embeddings": 66}
CONFIGS = {
    "albert": ("AlbertConfig", {**SMALL, "embedding_size": 8}),
    "bert": ("BertConfig", SMALL),
    "deberta-v2": ("DebertaV2Config", {**SMALL, "relative_attention": True, "position_biased_input": False}),
    "distilbert": ("DistilBertConfig", {"dim": 16, "n_layers": 2, "n_heads": 2, "hidden_dim": 32}),
    "electra": ("ElectraConfig", {**SMALL, "embedding_size": 8}),
    "fnet": ("FNetConfig", {**SMALL, "type_vocab_size": 2}),
    "gpt2": ("GPT2Config", {"n_embd": 16, "n_layer": 2, "n_head": 2, "n_inner": 40, "n_positions": 66}),
    "esm": ("EsmConfig", {**SMALL, "mask_token_id": 3, "position_embedding_type": "rotary"}),
    "gte": ("GteConfig", SMALL),                                                                # not in transformers 4.40
    "ibert": ("IBertConfig", SMALL),
    "jina_embeddings_v3": ("JinaEmbeddingsV3Config", SMALL),                                    # not in transformers 4.40
    "mixtral": ("MixtralConfig", {**SMALL, "num_key_value_heads": 1, "num_local_experts": 3}),
    "modernbert": ("ModernBertConfig", {**SMALL, "cls_token_id": 0, "sep_token_id": 2}),        # not in transformers 4.40
    "mpnet": ("MPNetConfig", SMALL),
    "mra": ("MraConfig", SMALL),
    "nomic_bert": ("NomicBertConfig", SMALL),                                                   # not in transformers 4.40
    "plbart": ("PLBartConfig", {"d_model": 16, "encoder_layers": 1, "decoder_layers": 1, "encoder_attention_heads": 2,
                                "decoder_attention_heads": 2, "encoder_ffn_dim": 32, "decoder_ffn_dim": 32,
                                "max_position_embeddings": 66}),
    "roberta": ("RobertaConfig", {**SMALL, "type_vocab_size": 1}),
    "t5": ("T5Config", {"d_model": 16, "d_kv": 8, "d_ff": 32, "num_layers": 2, "num_heads": 2,
                        "decoder_start_token_id": 1}),
    "ultrabert": ("UltrabertConfig", SMALL),                                                    # not in transformers 4.40
    "xlnet": ("XLNetConfig", {"d_model": 16, "n_layer": 2, "n_head": 2, "d_inner": 32}),
}
ROWS = [("eval int",), ("while if else print open close " * 6,), ("map",), ("sort add sub mul " * 3,)]


def config(kind: str, **settings):
    if kind not in transformers.CONFIG_MAPPING:
        pytest.skip(f"transformers {transformers.__version__} does not have it yet")
    if kind == "mra":
        pytest.importorskip("transformers.models.mra.modeling_mra", reason="older versions need setuptools for it")
    name, own = CONFIGS[kind]
    return getattr(transformers, name)(vocab_size=42, pad_token_id=1, bos_token_id=0, eos_token_id=2, **own, **settings)


def save(model, folder, seed: int = 0, classes: int = 0, by: float = 0.1, **tokenizer):
    """Save a model after moving its weights a little, as training would. `classes` adds a classifier file."""
    dice = torch.Generator().manual_seed(seed)
    if seed:
        with torch.no_grad():
            for p in model.parameters():
                p += by * torch.randn(p.shape, generator=dice)
    model.save_pretrained(folder)
    tiny_models.save_tokenizer(folder, **tokenizer)
    if classes:
        torch.save({"classifier": {"weight": torch.randn(classes, 16, generator=dice), "bias": torch.zeros(classes)},
                    "dropout": 0.1, "num_labels": classes}, folder / "classifier_head.bin")
    return folder


def family(root, kind: str, classes=(2, 2), **tokenizer):
    """A pre-trained model and two fine-tunes of it, a and b, that have their classifier inside."""
    torch.manual_seed(0)
    save(transformers.AutoModel.from_config(config(kind)), root / "base", **tokenizer)
    for seed, (name, n) in enumerate(zip("ab", classes), start=1):
        model = transformers.AutoModelForSequenceClassification.from_pretrained(root / "base", num_labels=n)
        save(model, root / name, seed, **tokenizer)
    return root


def by_transformers(folder, rows, **extra):
    """The class scores that transformers gives each row by itself."""
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(folder).eval()
    with torch.no_grad():
        return torch.cat([model(**tokenizer(*row, return_tensors="pt"), **extra).logits for row in rows])


# ---------------------------------------------------------------------------
# WUDI
# ---------------------------------------------------------------------------

def interference(merged, changes) -> float:
    """What WUDI makes small: how much of the difference to each model its own inputs would notice."""
    return sum(float(((merged - c) @ c.T).pow(2).sum() / c.pow(2).sum()) for c in changes)


@pytest.mark.parametrize("kind", ["albert", "gpt2", "plbart", "roberta", "t5"])
def test_wudi_is_for_linear_layers(tmp_path, kind):
    """It picked its layers by names that only fit BERT and RoBERTa. In a CodeT5 encoder it also worked on the
    embeddings, in ALBERT it left out a layer, and those of GPT-2 were merged along their outputs."""
    from transformers.pytorch_utils import Conv1D
    family(tmp_path, kind)
    for method, options in (("average", ()), ("wudi", ("--wudi-steps", 60, "--wudi-lr", 1e-3))):
        run("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "--method", method, *options,
            "--encoder-only", "-o", tmp_path / method)
    model = transformers.AutoModel.from_pretrained(tmp_path / "wudi")
    base, mean, wudi = (load_model(str(tmp_path / n)).state_dict for n in ("base", "average", "wudi"))
    a, b = (load_model(str(tmp_path / n)).state_dict for n in "ab")
    kinds = {f"{name}.weight": type(m) for name, m in model.named_modules()}
    linear = [n for n in wudi if n in a and issubclass(kinds.get(n, object), (torch.nn.Linear, Conv1D))]
    assert len(linear) >= 6
    for name in wudi:
        if name not in linear:
            assert torch.equal(wudi[name], mean[name]), f"{name} is no linear layer"
            continue
        # GPT-2 stores [inputs, outputs], all others [outputs, inputs].
        turn = (lambda t: t.T) if kinds[name] is Conv1D else (lambda t: t)
        changes = [turn(m[name] - base[name]) for m in (a, b)]
        assert interference(turn(wudi[name] - base[name]), changes) < \
            0.9 * interference(turn(mean[name] - base[name]), changes), name


def test_wudi_is_for_separate_classifiers_too(tmp_path):
    """Such a classifier is a linear layer, but the architecture of the model does not know about it."""
    torch.manual_seed(0)
    encoder = transformers.AutoModel.from_config(config("roberta"))
    save(encoder, tmp_path / "base")
    for seed, name in enumerate("ab", start=1):
        save(transformers.AutoModel.from_pretrained(tmp_path / "base"), tmp_path / name, seed, classes=3)
    merged = {}
    for method, options in (("wudi", ("--wudi-steps", 300, "--wudi-lr", 0.01)), ("average", ())):
        run("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "--method", method, *options,
            "-o", tmp_path / method)
        merged[method] = tensors(tmp_path / method)
    a, b = (tensors(tmp_path / name)["classifier.weight"] for name in "ab")
    wudi, mean = (merged[method]["classifier.weight"] for method in ("wudi", "average"))
    assert torch.allclose(mean, (a + b) / 2, atol=1e-6)
    assert interference(wudi, [a, b]) < 0.9 * interference(mean, [a, b])
    assert torch.equal(merged["wudi"]["classifier.bias"], merged["average"]["classifier.bias"])


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("kind", ["bert", "esm", "gpt2", "gte", "mixtral", "nomic_bert", "plbart", "roberta", "t5",
                                  "xlnet"])
def test_a_row_scores_the_same_alone_and_next_to_longer_ones(tmp_path, kind, side):
    """Some tokenizers are set to pad on the left. Then the classifier read padding in the place of code, and
    scores depended on --batch-size. XLNet, which reads the last token, was not scored at all."""
    family(tmp_path, kind, padding_side=side)
    runner = Runner(load_model(str(tmp_path / "a")))
    together = runner.run(runner.encode(ROWS, 64))
    assert torch.allclose(together, by_transformers(tmp_path / "a", ROWS), atol=1e-5)
    assert together.std(dim=0).min() > 1e-4, "these rows would not show a mix-up"


# From version 5 on, transformers has other tensors in memory for these than in files.
OTHERS_IN_MEMORY = ["gte", "jina_embeddings_v3", "mixtral", "nomic_bert"]


@pytest.mark.parametrize("saved", ["save_pretrained", "torch.save"])
@pytest.mark.parametrize("kind", [*OTHERS_IN_MEMORY, "ibert", "ultrabert"])
def test_models_with_other_tensors_in_memory(tmp_path, monkeypatch, kind, saved):
    """All experts of a layer of Mixtral are one tensor there, and what is one in the file of a Nomic BERT, such as
    CodeRankEmbed, are three. These models were called incomplete. Version 2.0.0 had merged them.

    I-BERT stores numbers that are no parameters, and UltraBERT has another name for its encoder in files."""
    family(tmp_path, kind)
    wanted, stored = by_transformers(tmp_path / "a", ROWS), set(tensors(tmp_path / "a"))
    whole = transformers.AutoModelForSequenceClassification
    a, b = (whole.from_pretrained(tmp_path / name) for name in "ab")
    if saved == "torch.save":       # as many training scripts do it: with the names in memory
        for name, model in (("a", a), ("b", b)):
            (tmp_path / name / "model.safetensors").unlink()
            torch.save(model.state_dict(), tmp_path / name / "pytorch_model.bin")
    runner = Runner(load_model(str(tmp_path / "a")))
    assert torch.allclose(runner.run(runner.encode(ROWS, 64)), wanted, atol=1e-5)

    made = report(tmp_path, "merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "--method", "average",
                  "-o", tmp_path / "merged")
    assert made["head"]["status"] == "merged"
    assert {s["reason"] for s in made["tensors"]["skipped"]} <= {"the classifier does not use it"}      # the pooler
    assert not [w for w in made["warnings"] if "differs by" not in w]           # these models are far from their base
    if kind in OTHERS_IN_MEMORY:
        assert set(tensors(tmp_path / "merged")) == stored, "older versions of transformers only know the names in files"
    merged, info = whole.from_pretrained(tmp_path / "merged", output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    for (name, new), x, y in zip(merged.named_parameters(), a.parameters(), b.parameters(), strict=True):
        assert torch.allclose(new, (x + y) / 2, atol=1e-6), name
    check_card(tmp_path / "merged", monkeypatch)


def test_whole_numbers_that_a_model_makes_itself(tmp_path):
    """The file of an MRA model has the numbers of its positions. They are no weights, so MergeSE does not read them,
    and then it called the model incomplete."""
    family(tmp_path, "mra")
    runner = Runner(load_model(str(tmp_path / "a")))
    assert torch.allclose(runner.run(runner.encode(ROWS, 64)), by_transformers(tmp_path / "a", ROWS), atol=1e-5)


@pytest.mark.parametrize("kind", ["plbart", "t5"])
def test_word_vectors_that_a_model_uses_twice(monkeypatch, kind):
    """transformers 5.0.0 does not tie them in a model that is only built for its shapes. With it, every CodeT5 was called
    incomplete."""
    monkeypatch.setattr(transformers.PreTrainedModel, "init_weights", lambda self: None)        # as it is there
    layout, twice = _layout(config(kind)), {"encoder.embed_tokens.weight", "decoder.embed_tokens.weight"}
    assert twice <= set(layout.aliases) and not twice & set(layout.encoder)


def test_a_model_of_texts_and_pictures():
    """Nothing stands before the names of its encoder in a file."""
    if "gemma3" not in transformers.CONFIG_MAPPING:
        pytest.skip(f"transformers {transformers.__version__} does not have it yet")
    layout = _layout(transformers.AutoConfig.for_model("gemma3"))
    inside = "language_model.model.embed_tokens.weight" if layout.in_memory else "language_model.embed_tokens.weight"
    assert list(layout.classifier) == ["score.weight"] and inside in layout.in_full and layout.in_full == set(layout.encoder)


@pytest.mark.parametrize("kind", [*OTHERS_IN_MEMORY, "xlnet"])
def test_linear_layers_that_are_others_in_memory(tmp_path, kind):
    """WUDI would only average the experts: they are no layers of their own there. Tensors of three dimensions that are
    no matrices in files either, as in XLNet, are not for WUDI."""
    model = load_model(str(family(tmp_path, kind) / "a"))
    matrices = {n for n, t in model.state_dict.items() if t.dim() == 2 and not re.search("embed|_bias", n)}
    differ = matrices ^ {n for n in model.layout.linear if n in model.state_dict}
    assert len(matrices) >= 6 and not [n for n in differ if not n.endswith(".gate.weight")]     # what chooses the experts


@pytest.mark.parametrize("kind", OTHERS_IN_MEMORY)
def test_what_is_missing_of_a_model_with_other_tensors_in_memory(tmp_path, kind):
    """transformers cannot put such tensors together then. That ended in a traceback."""
    family(tmp_path, kind)
    (tmp_path / "data.csv").write_text("code,label\nint a;,0\nint b;,1\n")
    weights = tensors(tmp_path / "a")
    gone = next(n for n in weights if re.search(r"experts\.1\.w1|qkv.*weight", n))
    del weights[gone]
    save_file(weights, tmp_path / "a" / "model.safetensors", metadata={"format": "pt"})
    message = error("evaluate", tmp_path / "a", "--test-file", tmp_path / "data.csv")
    assert "a is incomplete. It lacks " in message and gone.split(".", 1)[1] in message, message


@pytest.mark.parametrize("inside", [True, False], ids=["classifier inside", "encoder only"])
@pytest.mark.parametrize("kind", ["bert", "roberta", "ultrabert", *OTHERS_IN_MEMORY])
def test_other_weights_are_put_in_place(tmp_path, kind, inside):
    """As a layer swap does it for each candidate, some tensors after the others. It goes by names."""
    family(tmp_path, kind)
    a, b = tmp_path / "a", tmp_path / "b"
    if not inside:
        a, b = (save(transformers.AutoModelForSequenceClassification.from_pretrained(p).base_model, tmp_path / f"only_{p.name}")
                for p in (a, b))
    runner, other = Runner(load_model(str(a))), load_model(str(b))
    batch = runner.encode(ROWS, 64)
    before = runner.run(batch)
    new = [(n, t) for n, t in other.state_dict.items() if n in other.layout.encoder]
    for some in (new[::2], new[1::2]):
        runner.swap(dict(some))
    if inside:
        model, theirs = (transformers.AutoModelForSequenceClassification.from_pretrained(p) for p in (a, b))
        model.base_model.load_state_dict(theirs.base_model.state_dict())
        wanted = by_transformers(save(model, tmp_path / "swapped"), ROWS)
    else:
        wanted = Runner(other).run(batch)
    assert torch.allclose(runner.run(batch), wanted, atol=1e-5) and not torch.allclose(before, wanted, atol=1e-3)


def test_a_detector_that_keeps_only_the_encoder_of_codet5(tmp_path):
    """Its config.json is that of the whole CodeT5, which has a decoder, too, but nothing of it counts for the scores."""
    torch.manual_seed(0)
    model = save(transformers.T5ForConditionalGeneration(config("t5")), tmp_path / "a", 1, classes=2)
    runner = Runner(load_model(str(model)))
    wanted = runner.run(runner.encode(ROWS, 64))
    weights = tensors(model)
    encoder = {n: t for n, t in weights.items() if not n.startswith("decoder.")}
    assert 0 < len(encoder) < len(weights)
    save_file(encoder, model / "model.safetensors", metadata={"format": "pt"})
    runner = Runner(load_model(str(model)))
    assert torch.equal(runner.run(runner.encode(ROWS, 64)), wanted)


def test_a_kind_of_model_that_never_has_a_classifier(tmp_path):
    """transformers builds none for CodeGen. Models of this kind can still be merged."""
    torch.manual_seed(0)
    settings = transformers.CodeGenConfig(vocab_size=42, n_positions=66, n_embd=16, n_layer=2, n_head=2, rotary_dim=4,
                                          bos_token_id=0, eos_token_id=2, pad_token_id=1)
    save(transformers.CodeGenForCausalLM(settings), tmp_path / "base")
    for seed, name in enumerate("ab", start=1):
        save(transformers.CodeGenForCausalLM.from_pretrained(tmp_path / "base"), tmp_path / name, seed)
    made = report(tmp_path, "merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "--method", "average",
                  "-o", tmp_path / "merged")
    assert made["head"]["status"] == "none" and "is an encoder without a classifier" in made["head"]["reason"]
    assert {n["name"] for n in made["tensors"]["skipped"]} == {"lm_head.weight", "lm_head.bias"}
    old, a, b, new = (load_model(str(tmp_path / n)).state_dict for n in ("base", "a", "b", "merged"))
    assert len(new) == made["tensors"]["merged"] > 10
    for name, tensor in new.items():
        assert torch.allclose(tensor, old[name] + ((a[name] - old[name]) + (b[name] - old[name])) / 2, atol=1e-6), name
    transformers.AutoModel.from_pretrained(tmp_path / "merged")


def writers(root, kind: str, **settings):
    """A pre-trained model that writes text, and two fine-tunes of it, a and b."""
    torch.manual_seed(0)
    save(transformers.AutoModelForSeq2SeqLM.from_config(config(kind, **settings)), root / "base")
    for seed, name in enumerate("ab", start=1):
        save(transformers.AutoModelForSeq2SeqLM.from_pretrained(root / "base"), root / name, seed, by=0.02)


@pytest.mark.parametrize("kind, tied", [("plbart", True), ("t5", True), ("t5", False)])
def test_models_that_write_text(tmp_path, kind, tied):
    """Two CodeT5 models that write summaries became one that does. But the report said that only the encoder was merged,
    and the README.md, that this is an encoder."""
    writers(tmp_path, kind, tie_word_embeddings=tied)
    models = (tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base")
    run("merge", *models, "--method", "average", "-o", tmp_path / "merged")
    assert json.loads((tmp_path / "merged" / "merge_report.json").read_text())["head"]["reason"] == (
        "Encoder and decoder were merged, but no classifier, because a has no trained classifier that MergeSE can use (it "
        "has an encoder and a decoder, but no classifier).")
    card = (tmp_path / "merged" / "README.md").read_text()
    assert "This model has an encoder and a decoder, but no classifier, so it gives no scores by itself." in card
    assert "is an encoder." not in card and ("AutoModelForSeq2SeqLM instead of" in card) == tied
    assert ("The layer that turns its output into text is not in it." in card) == (not tied)
    code = re.search(r"```python\n(.*?)\n```", card, re.S)[1]
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path / "merged", capture_output=True, text=True, timeout=90)
    assert done.stdout.strip() == "torch.Size([1, 16])", done.stderr
    if not tied:                    # Transformers 4 and 5 write this down under two names
        for name in ("a", "b", "base"):
            edit_json(tmp_path / name / "config.json", tie_word_embeddings=False, scale_decoder_outputs=None)
        run("merge", *models, "-o", tmp_path / "again")
        assert "The layer that turns its output into text is not in it." in (tmp_path / "again" / "README.md").read_text()
    if tied:
        a, b, merged = (transformers.AutoModelForSeq2SeqLM.from_pretrained(tmp_path / name).eval() for name in ("a", "b", "merged"))
        text = {"input_ids": torch.tensor([[0, 7, 8, 9, 2]]), "decoder_input_ids": torch.tensor([[2, 0, 11, 12]])}
        with torch.no_grad():
            for ours, others in zip(a.parameters(), b.parameters(), strict=True):
                ours.copy_((ours + others) / 2)
            assert torch.allclose(merged(**text).logits, a(**text).logits, atol=1e-5)


def test_models_that_write_text_count_like_encoders_without_a_classifier(tmp_path):
    """They can be the base of a merge, nobody is warned that they have no classifier, and a merge of them is known as one."""
    writers(tmp_path, "t5")
    a, b, base, merged = (tmp_path / name for name in ("a", "b", "base", "merged"))
    made = report(tmp_path, "merge", a, b, "--base", base, "-o", merged)
    assert made["warnings"] == [] and made["recorded_base"] == str(base)
    (tmp_path / "data.csv").write_text("code,label\nint a;,0\nint b;,1\n")
    message = error("evaluate", merged, "--test-file", tmp_path / "data.csv")
    assert "If it was merged from models that have a classifier, score it with that of one of them" in message
    warning, = report(tmp_path, "merge", a, b, "--base", base, "--source-base", merged, "--source-base", "-",
                      "-o", tmp_path / "again")["warnings"]
    assert f"{merged}, the --source-base of {a}, came out of a merge, so it is a fine-tuned model itself." in warning


@pytest.mark.parametrize("distance, says", [(0.54, False), (0.56, True)])
@pytest.mark.parametrize("kind", ["plbart", "t5"])
def test_models_that_write_text_may_change_more(tmp_path, kind, distance, says):
    """Of 286 public ones, 16 are further from their base than any of 289 detectors and other encoders: see
    test_what_counts_as_another_base."""
    writers(tmp_path, kind)

    def train(name, t):
        step = torch.randn_like(t)
        return name, t + step * (distance * t.norm() / step.norm())
    far = rewrite(tmp_path / "base", tmp_path / "far", train)
    for others in (("--base", tmp_path / "base"), ()):
        first = tmp_path / ("a" if others else "base")
        found = [r for r in report(tmp_path, "inspect", first, far, *others)["reasons"] if "differs by" in r]
        assert [r.split(". ")[0] for r in found] == [f"{far} differs by {distance:.0%} from {tmp_path / 'base'}"] * says


@pytest.mark.parametrize("kind", ["gpt2", "t5"])
def test_a_layer_swap_is_not_for_every_kind(tmp_path, kind):
    family(tmp_path, kind)
    (tmp_path / "data.csv").write_text("code,label\nint a;,0\nint b;,1\n")
    message = error("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "a", "--method", "architecture",
                    "--eval-data", tmp_path / "data.csv", "-o", tmp_path / "merged")
    assert "swaps the layers of BERT and RoBERTa style encoders" in message
    assert f"{tmp_path / 'a'} is built differently. Use one of the other methods" in message


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("kind", ["nomic_bert", "roberta", "xlnet"])
def test_a_separate_classifier_reads_the_first_token(tmp_path, kind, side):
    """That of XLNet, too, although the classifier that transformers builds into it reads the last one."""
    torch.manual_seed(0)
    folder = save(transformers.AutoModel.from_config(config(kind)), tmp_path / "a", seed=1, classes=2, padding_side=side)
    encoder = transformers.AutoModel.from_pretrained(folder).eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
    head = torch.load(folder / "classifier_head.bin", weights_only=True)["classifier"]
    with torch.no_grad():
        first = torch.cat([encoder(**tokenizer(*row, return_tensors="pt")).last_hidden_state[:, 0] for row in ROWS])
    runner = Runner(load_model(str(folder)))
    assert torch.allclose(runner.run(runner.encode(ROWS, 64)), first @ head["weight"].T + head["bias"], atol=1e-5)


@pytest.mark.parametrize("own", [False, True], ids=["encoder without pooler", "encoder with pooler"])
def test_a_borrowed_classifier_that_reads_the_pooler(tmp_path, own):
    """That of BERT was trained together with a pooler. An encoder that has none takes this one, a merged one keeps its
    own."""
    family(tmp_path, "bert")
    encoder = transformers.BertModel.from_pretrained(tmp_path / "a", add_pooling_layer=own)
    whole = transformers.BertForSequenceClassification.from_pretrained(tmp_path / "b")
    whole.bert.load_state_dict(encoder.state_dict(), strict=own)
    wanted = by_transformers(save(whole, tmp_path / "whole"), ROWS)
    runner = Runner(load_model(str(save(encoder, tmp_path / "encoder"))), load_model(str(tmp_path / "b")))
    assert torch.allclose(runner.run(runner.encode(ROWS, 64)), wanted, atol=1e-5)


@pytest.mark.parametrize("options", [(), ("--encoder-only",)], ids=["with classifier", "encoder only"])
def test_the_card_of_a_model_whose_tokenizer_names_no_padding(tmp_path, monkeypatch, options):
    """That of GPT-2 does not. MergeSE reads its number in config.json, but the code in the card stopped. Now the files
    that MergeSE writes name it."""
    family(tmp_path, "gpt2")
    for name in "base", "a", "b":
        for file in "tokenizer_config.json", "special_tokens_map.json":     # the second: only from transformers 4
            if (tmp_path / name / file).exists():
                edit_json(tmp_path / name / file, pad_token=None)
        assert transformers.AutoTokenizer.from_pretrained(tmp_path / name).pad_token is None
    run("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "-o", tmp_path / "out", *options)
    made = report(tmp_path, "export", tmp_path / "a", "-o", tmp_path / "copy")
    assert made["how_to_load"]["code"] in (tmp_path / "copy" / "README.md").read_text()
    for name in "out", "copy":
        assert transformers.AutoTokenizer.from_pretrained(tmp_path / name).pad_token == "<pad>"
        assert "pad_token" not in (tmp_path / name / "README.md").read_text()
        check_card(tmp_path / name, monkeypatch)
    # Others need no such line, and keep their own padding token: they never look at the number in their config.
    family(tmp_path / "others", "bert")
    edit_json(tmp_path / "others" / "a" / "config.json", pad_token_id=PADDING["<s>"])
    run("export", tmp_path / "others" / "a", "-o", tmp_path / "bert")
    assert "pad_token" not in (tmp_path / "bert" / "README.md").read_text()
    assert transformers.AutoTokenizer.from_pretrained(tmp_path / "bert").pad_token == "<pad>"


@needs_torchscript
@pytest.mark.parametrize("kind", ["gpt2", "roberta", "xlnet"])
def test_the_code_people_get_puts_the_padding_on_the_right_side(tmp_path, monkeypatch, kind):
    """A model with a tokenizer that pads on the left was scored right, but the files and the code that MergeSE gives to
    others padded on the left. Short rows then got other scores as soon as they stood next to longer ones."""
    family(tmp_path, kind, padding_side="left")
    side = "left" if kind == "xlnet" else "right"           # its classifier reads the last token
    run("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "-o", tmp_path / "merged")
    run("export", tmp_path / "a", "-o", tmp_path / "copy")
    for name in "merged", "copy":
        assert transformers.AutoTokenizer.from_pretrained(tmp_path / name).padding_side == side
        assert "padding_side" not in (tmp_path / name / "README.md").read_text()
    if kind == "roberta":
        alone = report(tmp_path, "export", tmp_path / "a", "-o", tmp_path / "model.pt")["how_to_load"]["code"]
        assert '\ntokenizer.padding_side = "right"' in alone
        rows, found = [("int f(int a) { return a; }", "int g(int b) { return b; }"), ("return a;", "return b;")], {}
        first, both = (", ".join(json.dumps(list(column)) for column in zip(*some)) for some in (rows[:1], rows))
        assert first in alone
        exec(alone.replace(first, both), found)     # noqa: S102 - our own code
        assert torch.allclose(found["output"], by_transformers(tmp_path / "a", rows), atol=1e-5)


@needs_torchscript
@pytest.mark.parametrize("where", ["out/", "out/mine.pt"])
@pytest.mark.parametrize("kind", ["bert with token types", "one output", "classes in another order",
                                  pytest.param("gpt2 without a padding token", marks=exports_gpt2)])
def test_the_code_for_a_file_fits_the_model(tmp_path, monkeypatch, capsys, kind, where):
    """It was only tried with models like CodeBERT."""
    one, turned = kind == "one output", kind == "classes in another order"
    family(tmp_path, kind.split()[0] if "with" in kind else "roberta", classes=(1, 1) if one else (2, 2), token_types="types" in kind)
    if "gpt2" in kind:
        edit_json(tmp_path / "a" / "tokenizer_config.json", pad_token=None)
        (tmp_path / "a" / "special_tokens_map.json").unlink(missing_ok=True)
    if turned:
        edit_json(tmp_path / "a" / "config.json", id2label={"0": "1", "1": "0"}, label2id={"1": 0, "0": 1})
    monkeypatch.chdir(tmp_path)
    told = report(tmp_path, "export", "a", "--format", "torchscript", "-o", where)["how_to_load"]
    if where.endswith("/"):
        monkeypatch.chdir("out")
    capsys.readouterr()
    found = {}
    exec(told["code"], found)       # noqa: S102 - our own code
    wanted = by_transformers(tmp_path / "a", [("int f(int a) { return a; }", "int g(int b) { return b; }")])
    assert torch.allclose(found["output"], wanted, atol=1e-5)
    place = int(wanted.argmax())
    assert capsys.readouterr().out.strip() == (str(found["output"]) if one else str([1 - place]) if turned else f"tensor([{place}])")


def test_padding_that_only_the_tokenizer_knows(tmp_path):
    """GPT-2 looks for the last token before the padding, and gave up on any batch without its number."""
    family(tmp_path, "gpt2")
    wanted = by_transformers(tmp_path / "a", ROWS)
    edit_json(tmp_path / "a" / "config.json", pad_token_id=None)
    runner = Runner(load_model(str(tmp_path / "a")))
    assert torch.allclose(runner.run(runner.encode(ROWS, 64)), wanted, atol=1e-5)


@pytest.mark.parametrize("kind", ["plbart", "t5"])
def test_code_with_an_end_token_in_it(tmp_path, kind):
    """"</s>" is also an HTML tag. The classifiers of CodeT5 and PLBART read the last end token, and transformers
    refuses rows that do not have equally many. One such row stopped the whole evaluation."""
    family(tmp_path, kind)
    rows = [("print map",), ("print </s> map",), ("</s> list </s> open",), ("list",), ("</s> eval",)]
    runner = Runner(load_model(str(tmp_path / "a")))
    batch, wanted = runner.encode(rows, 64), by_transformers(tmp_path / "a", rows)
    assert torch.allclose(runner.run(batch), wanted, atol=1e-5)
    with open(tmp_path / "rows.csv", "w", newline="") as f:
        csv.writer(f).writerows([("code", "label"), *((code, i % 2) for i, (code,) in enumerate(rows))])
    assert report(tmp_path, "evaluate", tmp_path / "a", "--test-file", tmp_path / "rows.csv")["n_examples"] == len(rows)


# What a config.json can say about how somebody ran or stored a model.
HOW_IT_WAS_RUN = {
    "flash attention": {"attn_implementation": "flash_attention_2"},
    "older names": {"_attn_implementation": "flash_attention_2", "_attn_implementation_internal": "flash_attention_2",
                    "_attn_implementation_autoset": True},
    "experts": {"experts_implementation": "of another version"},
    "tuples": {"return_dict": False},
    "memory": {"chunk_size_feed_forward": 7},
    "more outputs": {"output_attentions": True, "output_hidden_states": True, "torchscript": True},
    "left from QLoRA": {"quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": True}},
    "fused layers": {"fusion_config": {"of another version": True}},
}


@pytest.mark.parametrize("settings", HOW_IT_WAS_RUN.values(), ids=HOW_IT_WAS_RUN)
def test_how_a_model_was_run_changes_nothing(tmp_path, settings):
    """MergeSE handed these settings on to transformers. That refused a model trained with flash attention or QLoRA on
    computers without them, or downloaded compiled code. Others ended in a traceback."""
    for kind in ("roberta", "gpt2", "t5"):
        folder = family(tmp_path / kind, kind) / "a"
        plain = load_model(str(folder))
        runner = Runner(plain)
        batch = runner.encode(ROWS, 64)
        wanted = runner.run(batch)
        edit_json(folder / "config.json", **settings)
        changed = load_model(str(folder))
        assert torch.allclose(Runner(changed).run(batch), wanted, atol=1e-6, rtol=0)
        assert changed.config == plain.config, "it costs time or memory"


def test_a_merged_model_runs_everywhere(tmp_path, monkeypatch):
    """How its base or the fine-tuned models were run does not go into its config.json. Its code stopped there."""
    family(tmp_path, "gpt2")
    monkeypatch.chdir(tmp_path)
    run("merge", "a", "b", "--base", "base", "-o", "wanted")
    settings = {k: v for some in HOW_IT_WAS_RUN.values() for k, v in some.items()}
    for name in ("base", "a", "b"):
        edit_json(tmp_path / name / "config.json", **settings, configuration_files=["config.4.0.0.json"])
    run("merge", "a", "b", "--base", "base", "-o", "out")
    assert_same(tensors(tmp_path / "out"), tensors(tmp_path / "wanted"))
    assert json.loads((tmp_path / "out" / "config.json").read_text()) == \
        json.loads((tmp_path / "wanted" / "config.json").read_text())
    check_card(tmp_path / "out", monkeypatch)


def test_a_part_of_a_model_has_settings_of_its_own():
    """A class can have the name of such a setting, too."""
    kinds = {"torchscript": 0, "onnx": 1}
    assert _what_it_computes({"model_type": "whole", "torchscript": True, "label2id": kinds, "encoder": {
        "model_type": "part", "hidden_size": 8, "attn_implementation": "flash_attention_2"}}) == {
            "model_type": "whole", "label2id": kinds, "encoder": {"model_type": "part", "hidden_size": 8}}


@pytest.mark.parametrize("fmt, load", [pytest.param("onnx", run_onnx, marks=needs_onnx),
                                       pytest.param("torchscript", run_torchscript, marks=needs_torchscript)])
@pytest.mark.parametrize("kind", ["plbart", "t5"])
def test_an_export_reads_code_with_an_end_token_in_it(tmp_path, kind, fmt, load):
    """Three rows with one, two and three end tokens got wrong scores from an exported file, without an error."""
    family(tmp_path, kind)
    run("export", tmp_path / "a", "--format", fmt, "-o", tmp_path / "file")
    rows = [("print map",), ("print </s> map",), ("</s> list </s> open",)]
    batch = Runner(load_model(str(tmp_path / "a"))).encode(rows, 64)
    assert (batch["input_ids"] == 2).sum(dim=1).tolist() == [1, 2, 3]
    assert torch.allclose(load(tmp_path / "file", batch), by_transformers(tmp_path / "a", rows), atol=1e-4)


def test_who_is_told_where_the_second_piece_starts(tmp_path):
    """BERT's own classifier is trained with token types. The scripts that write a separate one pass none."""
    pairs = [("eval int", "map list"), ("open close", "print")]
    family(tmp_path, "bert", token_types=True)
    runner = Runner(load_model(str(tmp_path / "a")))
    ours = runner.run(runner.encode(pairs, 64))
    assert runner.inputs == ["input_ids", "attention_mask", "token_type_ids"]
    assert torch.allclose(ours, by_transformers(tmp_path / "a", pairs), atol=1e-5)
    # Would it show?
    tokenizer = transformers.AutoTokenizer.from_pretrained(tmp_path / "a", model_input_names=["input_ids", "attention_mask"])
    model = transformers.AutoModelForSequenceClassification.from_pretrained(tmp_path / "a").eval()
    batch = tokenizer(*map(list, zip(*pairs)), padding=True, return_tensors="pt")
    with torch.no_grad():
        assert not torch.allclose(ours, model(**batch).logits, atol=1e-3)

    encoder = transformers.AutoModel.from_pretrained(tmp_path / "base")
    folder = save(encoder, tmp_path / "separate", seed=3, classes=2, token_types=True)
    runner = Runner(load_model(str(folder)))
    assert runner.inputs == ["input_ids", "attention_mask"]
    head = torch.load(folder / "classifier_head.bin", weights_only=True)["classifier"]
    with torch.no_grad():
        first = encoder.eval()(**batch).last_hidden_state[:, 0]
    assert torch.allclose(runner.run(runner.encode(pairs, 64)), first @ head["weight"].T + head["bias"], atol=1e-5)


@pytest.mark.parametrize("kind", ["deberta-v2", "distilbert", "mpnet", "plbart", "roberta", "t5"])
def test_token_types_that_a_model_has_no_use_for(tmp_path, monkeypatch, kind):
    """Many tokenizers make them for any model. DistilBERT, T5 and others do not take them, which ended in a traceback with
    older versions of transformers. RoBERTa knows only one type, and stopped at the second piece of a pair."""
    pairs = [("eval int", "map list"), ("open close", "print")]
    family(tmp_path, kind, token_types=True)
    family(tmp_path / "plain", kind)
    runner = Runner(load_model(str(tmp_path / "a")))
    assert "token_type_ids" in runner.tokenizer.model_input_names and runner.inputs == ["input_ids", "attention_mask"]
    assert torch.allclose(runner.run(runner.encode(pairs, 64)), by_transformers(tmp_path / "plain" / "a", pairs), atol=1e-5)
    run("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "-o", tmp_path / "merged")
    check_card(tmp_path / "merged", monkeypatch)


def test_the_encoder_says_how_many_token_types_there_are(tmp_path, monkeypatch):
    """And not the model that lends its classifier."""
    pairs = [("eval int", "map list"), ("open close", "print")]
    for types in (1, 2):
        monkeypatch.setitem(CONFIGS, "bert", ("BertConfig", {**SMALL, "type_vocab_size": types}))
        family(tmp_path / str(types), "bert", token_types=True)
    for own, lent in ((1, 2), (2, 1)):
        runner = Runner(load_model(str(tmp_path / f"{own}/base")), load_model(str(tmp_path / f"{lent}/a")))
        assert runner.inputs == ["input_ids", "attention_mask", "token_type_ids"][:own + 1]
        assert runner.run(runner.encode(pairs, 64)).shape == (2, 2)


@needs_onnx
@pytest.mark.parametrize("kind", ["deberta-v2", "distilbert", "plbart", "roberta", "t5"])
def test_an_onnx_file_has_only_the_inputs_that_the_model_reads(tmp_path, kind):
    """It cannot have an input that nothing depends on. So the check of the file failed for all DeBERTa classifiers, and they
    were told that it could not read inputs of every size."""
    family(tmp_path, kind, token_types=True)
    made = report(tmp_path, "export", tmp_path / "a", "-o", tmp_path / "a.onnx")
    assert made["inputs"] == ["input_ids", "attention_mask"] and made["check"]["max_difference"] < 1e-4


@needs_onnx
def test_only_the_reason_is_shown_if_pytorch_cannot_write_a_model(tmp_path):
    """PyTorch printed the graph of the model, and it came in the middle of our message if the output went to a file.
    The server did not find the message then."""
    model = family(tmp_path, "fnet") / "a"
    command = [sys.executable, mergese.__file__, "export", str(model), "--format", "onnx", "-o", f"{tmp_path}/out/"]
    ended = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert ended.returncode == 1 and "graph(" not in ended.stdout and len(ended.stdout) < 3000
    assert re.search(r"^Error: PyTorch cannot write this model as an ONNX file \(Exporting the operator 'aten::fft_fftn' "
                     r"to ONNX opset version 17 is not supported\)\. Please try another --format\.", ended.stdout, re.M)


@pytest.mark.parametrize("kind", ["bert", "fnet"])
def test_a_tokenizer_that_does_not_list_the_attention_mask(tmp_path, kind):
    """Nothing says then where the padding begins, and MergeSE stopped with a traceback. The tokenizers of FNet are like
    this, because the model does not take a mask."""
    family(tmp_path, kind, token_types=True)
    edit_json(tmp_path / "a" / "tokenizer_config.json", model_input_names=["input_ids", "token_type_ids"])
    rows = ROWS if kind == "bert" else ROWS[:1]       # FNet mixes all tokens of a row, its padding too
    runner = Runner(load_model(str(tmp_path / "a")))
    assert torch.allclose(runner.run(runner.encode(rows, 64)), by_transformers(tmp_path / "a", rows), atol=1e-5)


@pytest.mark.parametrize("shape", ["classifier inside", "separate classifier", "encoder only"])
@pytest.mark.parametrize("kind", ["bert", "fnet"])
def test_the_card_of_a_model_without_an_attention_mask_in_its_tokenizer(tmp_path, monkeypatch, kind, shape):
    """The code there asked the tokenizer for a mask that it does not make. Or it did without, and then gave other numbers
    than MergeSE as soon as there were two rows of different lengths."""
    family(tmp_path, kind, token_types=True)
    for seed, name in enumerate(("base", "a", "b")):
        if shape == "separate classifier" and seed:
            shutil.rmtree(tmp_path / name)
            save(transformers.AutoModel.from_pretrained(tmp_path / "base"), tmp_path / name, seed, 2, token_types=True)
        edit_json(tmp_path / name / "tokenizer_config.json", model_input_names=["input_ids", "token_type_ids"])
    run("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "-o", tmp_path / "merged",
        *["--encoder-only"] * (shape == "encoder only"))
    check_card(tmp_path / "merged", monkeypatch)


# ---------------------------------------------------------------------------
# CodeT5: an encoder and a decoder, of which most detectors only keep the encoder
# ---------------------------------------------------------------------------

@pytest.fixture
def codet5(tmp_path):
    """The usual pre-trained checkpoint, which writes text and so has a decoder."""
    torch.manual_seed(0)
    return save(transformers.T5ForConditionalGeneration(config("t5")), tmp_path / "codet5")


def detector(codet5, name: str, seed: int, classes: int):
    """How a detector made from CodeT5 is often saved: the encoder half, and a classifier in its own file."""
    return save(transformers.T5EncoderModel.from_pretrained(codet5), codet5.parent / name, seed, classes)


FORMATS = [pytest.param("huggingface", None), pytest.param("onnx", run_onnx, marks=needs_onnx),
           pytest.param("torchscript", run_torchscript, marks=needs_torchscript)]


def check_encoder(folder, out, monkeypatch, lender, formats=FORMATS):
    """A merged encoder can be scored with a borrowed classifier, exported, and loaded as its card says."""
    csv_file = folder / "rows.csv"
    csv_file.write_text("code,label\neval int,0\nmap list open,1\nprint,1\n")
    made = report(folder, "evaluate", out, "--head-from", lender, "--test-file", csv_file)
    assert made["n_examples"] == 3
    runner = Runner(load_model(str(out)))
    batch = runner.encode(ROWS, 64)
    hidden = runner.run(batch)
    for fmt, load in (f.values for f in formats):
        target = folder / f"export-{fmt}"
        run("export", out, "--format", fmt, "-o", target)
        if load:
            real = batch["attention_mask"].bool()
            assert torch.allclose(load(target, batch)[real], hidden[real], atol=1e-4)
        else:
            check_card(target, monkeypatch)
    check_card(out, monkeypatch)
    return hidden


@pytest.mark.parametrize("classes, options", [((2, 3), ()), ((2, 2), ("--encoder-only",))])
def test_codet5_detectors_with_different_classifiers(tmp_path, codet5, monkeypatch, classes, options):
    """The merged model was saved with CodeT5's own decoder, which nobody had trained. Nothing could open it:
    evaluate --head-from, export and the code in its model card all ended in a traceback."""
    a, b = (detector(codet5, name, i, n) for i, (name, n) in enumerate(zip("ab", classes), start=1))
    out = tmp_path / "merged"
    made = report(tmp_path, "merge", a, b, "--base", codet5, "--method", "average", *options, "-o", out)
    assert made["head"]["status"] == "none" and made["head"]["reason"].startswith("Only the encoder was merged, because ")
    assert json.loads((out / "config.json").read_text())["architectures"] == ["T5EncoderModel"]
    merged, x, y = tensors(out), tensors(a), tensors(b)
    assert sorted(merged) == sorted(n for n in x if not n.startswith("classifier."))
    assert all(torch.allclose(t, (x[n] + y[n]) / 2, atol=1e-6) for n, t in merged.items())
    left = {s["name"]: s["reason"] for s in made["tensors"]["skipped"]}
    assert "classifiers were not merged" in left["classifier.weight"]
    check_encoder(tmp_path, out, monkeypatch, a)


def test_whole_codet5_classifiers_that_differ(tmp_path, monkeypatch):
    """These have trained their decoder, too, so the merged model keeps it. By itself, it is read by its encoder."""
    family(tmp_path, "t5", classes=(2, 3))
    out = tmp_path / "merged"
    made = report(tmp_path, "merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "--method", "average", "-o", out)
    assert made["head"]["reason"].startswith("Encoder and decoder were merged, but no classifier, because ")
    assert json.loads((out / "config.json").read_text())["architectures"] == ["T5Model"]
    a, b, merged = (tensors(tmp_path / n) for n in ("a", "b", "merged"))
    assert any(n.startswith("decoder.") for n in merged)
    assert all(torch.allclose(t, (a[f"transformer.{n}"] + b[f"transformer.{n}"]) / 2, atol=1e-6) for n, t in merged.items())
    hidden = check_encoder(tmp_path, out, monkeypatch, tmp_path / "a")
    encoder = transformers.T5EncoderModel.from_pretrained(out).eval()
    batch = transformers.AutoTokenizer.from_pretrained(out)([r[0] for r in ROWS], padding=True, return_tensors="pt")
    with torch.no_grad():
        assert torch.allclose(hidden, encoder(**batch).last_hidden_state, atol=1e-5)


def test_only_one_of_the_models_has_a_decoder(tmp_path, monkeypatch):
    """What this one changed in it is in the merged model."""
    family(tmp_path, "t5")
    a, b, base = tmp_path / "a", tmp_path / "b", tmp_path / "base"
    half, out = detector(base, "half", 3, 2), tmp_path / "merged"
    made = report(tmp_path, "merge", half, b, "--base", base, "--method", "average", "-o", out)
    assert made["head"]["reason"].startswith("Encoder and decoder were merged, but no classifier, because ")
    name = "decoder.block.1.layer.2.DenseReluDense.wo.weight"
    old, theirs, merged = tensors(base)[name], tensors(b)[f"transformer.{name}"], tensors(out)[name]
    assert torch.allclose(merged, (old + theirs) / 2, atol=1e-6) and not torch.allclose(old, theirs, atol=1e-3)
    check_encoder(tmp_path, out, monkeypatch, a, FORMATS[:1])


def test_a_base_without_the_decoder_that_the_models_have(tmp_path):
    """Their trained decoders were left out without a word, and nothing could score the result."""
    family(tmp_path, "t5")
    half = save(transformers.T5EncoderModel.from_pretrained(tmp_path / "base"), tmp_path / "half")
    both = (tmp_path / "a", tmp_path / "b", "--base", half)
    message = error("merge", *both, "-o", tmp_path / "merged")
    assert "also has a decoder" in message and "Use the whole one as the base." in message
    checked = report(tmp_path, "inspect", *both)
    assert checked["verdict"] == "INCOMPATIBLE" and checked["reasons"][0] in message
    # With the whole one, nothing is missing, and nothing says so.
    made = report(tmp_path, "merge", *both[:3], tmp_path / "base", "-o", tmp_path / "merged")
    assert made["head"]["status"] == "merged" and made["how_to_load"]["text"] == ""


def test_a_tensor_that_a_file_holds_more_than_once(tmp_path, codet5):
    """A pytorch_model.bin of CodeT5 holds the word embeddings under three names. They were merged once, as they
    should be, but the report called the other names tensors that MergeSE does not know."""
    a, b = (detector(codet5, name, seed, 2) for seed, name in enumerate("ab", start=1))
    for folder in (codet5, a, b):
        weights = tensors(folder)
        weights = {n: t for n, t in weights.items() if not n.startswith("classifier.")}
        names = ["encoder.embed_tokens.weight"] + ["decoder.embed_tokens.weight"] * (folder is codet5)
        (folder / "model.safetensors").unlink()
        torch.save({**weights, **dict.fromkeys(names, weights["shared.weight"])}, folder / "pytorch_model.bin")
    made = report(tmp_path, "merge", a, b, "--base", codet5, "--method", "average", "-o", tmp_path / "merged")
    left = {s["name"]: s["reason"] for s in made["tensors"]["skipped"]}
    assert not [n for n in left if "embed_tokens" in n]
    assert "the fine-tuned models do not have this part" in left["decoder.final_layer_norm.weight"]
    x, y, merged = (torch.load(p / "pytorch_model.bin", weights_only=True) if p != tmp_path / "merged" else tensors(p)
                    for p in (a, b, tmp_path / "merged"))
    assert torch.allclose(merged["shared.weight"], (x["shared.weight"] + y["shared.weight"]) / 2, atol=1e-6)


def test_an_unknown_tensor_is_still_listed(tmp_path, codet5):
    a, b = (detector(codet5, name, seed, 2) for seed, name in enumerate("ab", start=1))
    weights = {n: t for n, t in tensors(a).items() if not n.startswith("classifier.")}
    (a / "model.safetensors").unlink()
    torch.save({**weights, "adapter.weight": torch.ones(2, 2)}, a / "pytorch_model.bin")
    made = report(tmp_path, "merge", a, b, "--base", codet5, "--method", "average", "-o", tmp_path / "merged")
    reasons = {s["name"]: s["reason"] for s in made["tensors"]["skipped"]}
    assert "not a tensor that MergeSE knows in a t5 model" in reasons["adapter.weight"]


def test_a_classifier_of_t5_needs_an_end_token(tmp_path):
    """Without one there is nothing it could read. That was an index error."""
    family(tmp_path, "t5")
    path = tmp_path / "a" / "tokenizer.json"
    settings = json.loads(path.read_text())
    settings["post_processor"] = None
    path.write_text(json.dumps(settings))
    (tmp_path / "rows.csv").write_text("code,label\neval int,0\nmap,1\n")
    assert "end" in error("evaluate", tmp_path / "a", "--test-file", tmp_path / "rows.csv")


# ---------------------------------------------------------------------------
# GPT-2 and its like: a padding token that each training script chooses
# ---------------------------------------------------------------------------

PADDING = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "int": 5, "[PAD]": 42}


def name_padding(folder, word) -> None:
    """Which token the files of a tokenizer name for padding."""
    for file in "tokenizer_config.json", "special_tokens_map.json":         # the second: only from transformers 4
        if (folder / file).exists():
            edit_json(folder / file, pad_token=word)


def tune(folder, word) -> None:
    """What a script has to do before it can train GPT-2 in batches. "[PAD]" is a new token, as many scripts add it."""
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(folder)
    tokenizer.add_special_tokens({"pad_token": word})
    model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)


def in_one_batch(folder, rows=ROWS):
    """The class scores that transformers gives rows of different lengths together."""
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(folder).eval()
    with torch.no_grad():
        return model(**tokenizer([code for code, in rows], padding=True, return_tensors="pt")).logits


@pytest.fixture
def gpt2(tmp_path):
    """Neither the config nor the tokenizer of GPT-2 names a padding token, and the tokenizer adds nothing to the code."""
    family(tmp_path, "gpt2")
    for name in "base", "a", "b":
        edit_json(tmp_path / name / "config.json", pad_token_id=None)
        edit_json(tmp_path / name / "tokenizer.json", post_processor=None)
        name_padding(tmp_path / name, None)
    return tmp_path


@pytest.mark.parametrize("a, b, merged", [
    ("</s>", "</s>", "</s>"), ("<unk>", "<unk>", "<unk>"), ("[PAD]", "[PAD]", "</s>"), ("int", "int", "</s>"),
    ("[PAD]", "<unk>", "</s>"),
], ids=["the end token", "another special token", "a new token", "a word", "different ones"])
def test_a_merged_gpt2_classifier_works_right_away(gpt2, monkeypatch, a, b, merged):
    """Its config and tokenizer came from the base and named no padding token. MergeSE refused to score it, and the
    code in its model card stopped at the second row."""
    tune(gpt2 / "a", a)
    tune(gpt2 / "b", b)
    out = gpt2 / "merged"
    made = report(gpt2, "merge", gpt2 / "a", gpt2 / "b", "--base", gpt2 / "base", "--method", "average", "-o", out)
    assert made["head"]["status"] == "merged" and made["can_evaluate"] is True
    run("export", out, "-o", gpt2 / "copy")
    for folder in out, gpt2 / "copy":
        assert json.loads((folder / "config.json").read_text())["pad_token_id"] == PADDING[merged]
        tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
        assert tokenizer.pad_token == merged
        assert tokenizer("print int")["input_ids"] == [12, 5], "a special token is cut out of every word"
        assert torch.allclose(in_one_batch(folder), by_transformers(folder, ROWS), atol=1e-5)
        check_card(folder, monkeypatch)
    assert not [w for w in made["warnings"] if "padding" in w], "the classifier reads the same token with any of them"


def test_the_merged_model_has_no_padding_token_that_its_base_does_not_know(gpt2):
    """The scripts of these models added one, so its number is larger than any in the base."""
    for name in "a", "b":
        tune(gpt2 / name, "[PAD]")
    for file in (gpt2 / "base").glob("*token*"):
        file.unlink()
    made = report(gpt2, "merge", gpt2 / "a", gpt2 / "b", "--base", gpt2 / "base", "--method", "average", "-o", gpt2 / "merged")
    settings = json.loads((gpt2 / "merged" / "config.json").read_text())
    assert settings["vocab_size"] == json.loads((gpt2 / "a" / "config.json").read_text())["pad_token_id"]
    assert settings.get("pad_token_id") is None and made["can_evaluate"] is False


def test_a_word_that_is_used_as_padding_stays_a_word(gpt2, monkeypatch):
    """Some scripts pad with the number 0, which is "!" in GPT-2. In the files of a tokenizer, it would be a special token
    from then on, and "!=" would be read as two."""
    edit_json(gpt2 / "a" / "config.json", pad_token_id=PADDING["int"])
    run("export", gpt2 / "a", "-o", gpt2 / "copy")
    tokenizer = transformers.AutoTokenizer.from_pretrained(gpt2 / "copy")
    assert tokenizer.pad_token is None and tokenizer("print int")["input_ids"] == [12, 5]
    assert "\ntokenizer.pad_token = 'int' " in (gpt2 / "copy" / "README.md").read_text()
    check_card(gpt2 / "copy", monkeypatch)


def test_the_scores_of_gpt2_do_not_depend_on_the_padding_token(gpt2):
    """MergeSE says so if the models had different ones."""
    tune(gpt2 / "a", "</s>")
    wanted = by_transformers(gpt2 / "a", ROWS)
    for word in "<pad>", "<unk>", "<s>":
        name_padding(gpt2 / "a", word)
        edit_json(gpt2 / "a" / "config.json", pad_token_id=PADDING[word])
        assert torch.allclose(in_one_batch(gpt2 / "a"), wanted, atol=1e-5), word


@pytest.mark.parametrize("word, merged", [("<pad>", "<pad>"), ("</s>", "</s>"), ("[PAD]", "<pad>")])
def test_padding_that_the_tokenizer_of_the_base_names(gpt2, monkeypatch, word, merged):
    """That of CodeGPT names one, but its config does not. MergeSE could score the merged model, and nobody else."""
    name_padding(gpt2 / "base", "<pad>")
    for name in "a", "b":
        tune(gpt2 / name, word)
    out = gpt2 / "merged"
    run("merge", gpt2 / "a", gpt2 / "b", "--base", gpt2 / "base", "--method", "average", "-o", out)
    assert transformers.AutoTokenizer.from_pretrained(out).pad_token == merged
    assert torch.allclose(in_one_batch(out), by_transformers(out, ROWS), atol=1e-5)
    check_card(out, monkeypatch)


def test_a_base_that_names_its_padding_token_keeps_it(gpt2):
    edit_json(gpt2 / "base" / "config.json", pad_token_id=PADDING["<unk>"])
    for name in "a", "b":
        tune(gpt2 / name, "</s>")
    run("merge", gpt2 / "a", gpt2 / "b", "--base", gpt2 / "base", "--method", "average", "-o", gpt2 / "merged")
    assert json.loads((gpt2 / "merged" / "config.json").read_text())["pad_token_id"] == PADDING["<unk>"]
    assert transformers.AutoTokenizer.from_pretrained(gpt2 / "merged").pad_token == "<unk>"


def test_a_vocabulary_without_special_tokens(gpt2, monkeypatch):
    """Then the merged model pads with the word that the models were trained with."""
    for name in "base", "a", "b":
        edit_json(gpt2 / name / "tokenizer.json", added_tokens=[])
        named = [f"{kind}_token" for kind in ("bos", "eos", "unk", "sep", "pad", "cls", "mask")]
        edit_json(gpt2 / name / "tokenizer_config.json", **dict.fromkeys(named), added_tokens_decoder={})
        (gpt2 / name / "special_tokens_map.json").unlink(missing_ok=True)
        edit_json(gpt2 / name / "config.json", pad_token_id=None if name == "base" else PADDING["int"])
    out = gpt2 / "merged"
    made = report(gpt2, "merge", gpt2 / "a", gpt2 / "b", "--base", gpt2 / "base", "--method", "average", "-o", out)
    assert made["can_evaluate"] is True
    assert json.loads((out / "config.json").read_text())["pad_token_id"] == PADDING["int"]
    check_card(out, monkeypatch)


def test_a_merged_gpt2_classifier_that_still_needs_a_tokenizer(gpt2):
    """It can be scored as soon as somebody puts one next to it."""
    for name in "a", "b":
        tune(gpt2 / name, "</s>")
    for path in (gpt2 / "base").glob("*token*.json"):
        path.unlink()
    path = gpt2 / "b" / "tokenizer.json"
    path.write_text(path.read_text().replace('"down"', '"sideways"'))
    out = gpt2 / "merged"
    made = report(gpt2, "merge", gpt2 / "a", gpt2 / "b", "--base", gpt2 / "base", "--method", "average", "-o", out)
    assert made["can_evaluate"] is False and "has no tokenizer" in made["evaluate_problem"]
    # A borrowed classifier does not help then.
    made = report(gpt2, "merge", gpt2 / "a", gpt2 / "b", "--base", gpt2 / "base", "--encoder-only", "-o", gpt2 / "encoder")
    card = (gpt2 / "encoder" / "README.md").read_text()
    assert "has no tokenizer" in made["evaluate_problem"] and made["evaluate_problem"] in card and "--head-from" not in card
    for path in (gpt2 / "a").glob("*token*.json"):
        (out / path.name).write_bytes(path.read_bytes())
    assert torch.allclose(in_one_batch(out), by_transformers(out, ROWS), atol=1e-5)


@exports_gpt2
@pytest.mark.parametrize("fmt, load", [pytest.param("onnx", run_onnx, marks=needs_onnx),
                                       pytest.param("torchscript", run_torchscript, marks=needs_torchscript)])
def test_an_exported_gpt2_classifier_reads_rows_of_any_length(gpt2, fmt, load):
    for name in "a", "b":
        tune(gpt2 / name, "</s>")
    run("merge", gpt2 / "a", gpt2 / "b", "--base", gpt2 / "base", "--method", "average", "-o", gpt2 / "merged")
    run("export", gpt2 / "merged", "--format", fmt, "-o", gpt2 / "file")
    tokenizer = transformers.AutoTokenizer.from_pretrained(gpt2 / "merged")
    batch = tokenizer([code for code, in ROWS], padding=True, return_tensors="pt")
    batch = {n: batch[n] for n in ("input_ids", "attention_mask")}
    assert torch.allclose(load(gpt2 / "file", batch), by_transformers(gpt2 / "merged", ROWS), atol=1e-4)


@exports_gpt2
def test_a_merged_gpt2_encoder_works_with_a_borrowed_classifier(gpt2, monkeypatch):
    for name in "a", "b":
        tune(gpt2 / name, "</s>")
    out = gpt2 / "merged"
    run("merge", gpt2 / "a", gpt2 / "b", "--base", gpt2 / "base", "--method", "average", "--encoder-only", "-o", out)
    check_encoder(gpt2, out, monkeypatch, gpt2 / "a")


def test_a_token_that_ends_every_row_is_no_padding(gpt2):
    """The classifiers of these models read it, because they were trained with another padding token."""
    for name in "base", "a", "b":
        tiny_models.save_tokenizer(gpt2 / name)
        name_padding(gpt2 / name, None)
    for name in "a", "b":
        tune(gpt2 / name, "[PAD]")
    out = gpt2 / "merged"
    run("merge", gpt2 / "a", gpt2 / "b", "--base", gpt2 / "base", "--method", "average", "-o", out)
    scores = in_one_batch(out)
    assert torch.allclose(scores, by_transformers(out, ROWS), atol=1e-5)
    name_padding(out, "<pad>")
    edit_json(out / "config.json", pad_token_id=1)
    assert torch.allclose(scores, in_one_batch(out), atol=1e-5)
    # Here it does make a difference which token the models had.
    tune(gpt2 / "b", "</s>")
    pair = (gpt2 / "a", gpt2 / "b", "--base", gpt2 / "base")
    made = report(gpt2, "merge", *pair, "--method", "average", "-o", gpt2 / "merged_again")
    said = [w for w in made["warnings"] if "padding" in w]
    assert said == [f"The fine-tuned models were trained with different padding tokens: [PAD] ({gpt2 / 'a'}) and </s> "
                    f"({gpt2 / 'b'}). So their classifiers learned to read different tokens. The merged model uses <unk>. "
                    "Check its scores."]
    assert said[0] in report(gpt2, "inspect", *pair)["reasons"]


@pytest.mark.parametrize("trained_with, named", [("</s>", "<pad>"), ("[PAD]", "<pad>"), ("int", "</s>")])
def test_a_tokenizer_that_pads_with_another_token_than_its_config(gpt2, trained_with, named):
    """That happens if somebody copies the tokenizer files of the base, as MergeSE advises where they are missing. The
    score of a row then depended on the length of its neighbours."""
    tune(gpt2 / "a", trained_with)
    for path in (gpt2 / "base").glob("*token*.json"):
        (gpt2 / "a" / path.name).write_bytes(path.read_bytes())
    name_padding(gpt2 / "a", named)
    wanted = by_transformers(gpt2 / "a", ROWS)
    runner = Runner(load_model(str(gpt2 / "a")))
    assert torch.allclose(runner.run(runner.encode(ROWS, 64)), wanted, atol=1e-5)
