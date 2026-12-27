"""Checkpoints for the end-to-end tests, and plain-torch answers to hold MergeSE against.

Nothing here imports MergeSE. If the tests and the tool shared code, they could share a bug.
"""
from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

SEPARATE_HEAD = "classifier_head"            # file name of a classifier that is kept beside the encoder
WRAPPER = "roberta."                         # name prefix inside a RobertaFor... checkpoint


# ---- reading a checkpoint ------------------------------------------------------------------------

@dataclass
class Checkpoint:
    folder: Path
    config: dict
    encoder: dict           # tensors, named as in a bare RobertaModel
    head: dict | None       # the classifier's tensors, or None
    separate: bool          # True: the classifier is a file of its own; False: it is in the model


def raw_tensors(folder: Path) -> dict:
    """Every tensor of the model itself, exactly as stored."""
    found = {}
    files = [f for f in sorted(Path(folder).glob("model*.safetensors"))]
    for f in files:
        found.update(load_file(str(f)))
    if not files:
        for f in sorted(Path(folder).glob("pytorch_model*.bin")):
            found.update(torch.load(str(f), map_location="cpu", weights_only=True))
    return found


def _modern(name: str) -> str:
    name = name[len(WRAPPER):] if name.startswith(WRAPPER) else name
    return name.replace("LayerNorm.gamma", "LayerNorm.weight").replace("LayerNorm.beta", "LayerNorm.bias")


def read(folder) -> Checkpoint:
    """Read a model folder as the contract describes it, in any of its layouts."""
    folder = Path(folder)
    stored = {_modern(k): v for k, v in raw_tensors(folder).items()}
    assert stored, f"no model weights in {folder.name}: {sorted(p.name for p in folder.glob('*'))}"
    inside = {k[len("classifier."):]: v for k, v in stored.items() if k.startswith("classifier.")}
    encoder = {k: v for k, v in stored.items() if k.startswith(("embeddings.", "encoder.", "pooler."))}
    beside = None
    if (folder / f"{SEPARATE_HEAD}.safetensors").is_file():
        beside = load_file(str(folder / f"{SEPARATE_HEAD}.safetensors"))
    elif (folder / f"{SEPARATE_HEAD}.bin").is_file():
        beside = torch.load(str(folder / f"{SEPARATE_HEAD}.bin"), weights_only=True)["classifier"]
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    return Checkpoint(folder, config, encoder, beside or inside or None, beside is not None)


# ---- what the merge methods should give ----------------------------------------------------------

def weighted_mean(deltas, weights):
    return sum(w * d.double() for w, d in zip(weights, deltas)) / sum(weights)


def published_ties(deltas, weights):
    """TIES (Yadav et al., 2023) with nothing trimmed: at each position the sign of the weighted sum
    wins, and the result is the weighted mean of the models that have that sign."""
    deltas = [d.double() for d in deltas]
    winner = sum(w * d for w, d in zip(weights, deltas)).sign()
    agree = [(d.sign() == winner) & (winner != 0) for d in deltas]
    total = sum(w * d * a for w, d, a in zip(weights, deltas, agree))
    count = sum(w * a.double() for w, a in zip(weights, agree))
    return torch.where(count > 0, total / count.clamp(min=1e-30), torch.zeros_like(total))


def expected_encoder(base: Checkpoint, models, combine, weights=None) -> dict:
    """base + combine(what each model learned), for the tensors that all models have. The rest is no part of
    the result: a classifier saved by Transformers, for example, has no `pooler` and does not need one."""
    weights = weights or [1.0] * len(models)
    shared = {k: v.double() for k, v in base.encoder.items() if all(k in m.encoder for m in models)}
    return {k: start + combine([m.encoder[k].double() - start for m in models], weights) for k, start in shared.items()}


def expected_head(models, combine, weights=None) -> dict:
    """The merged classifier when the base has none, so there is nothing to subtract."""
    weights = weights or [1.0] * len(models)
    return {k: combine([m.head[k] for m in models], weights) for k in models[0].head}


def differences(actual: dict, expected: dict, tolerance: float = 1e-5) -> list:
    """Human-readable list of the tensors that are missing or off by more than `tolerance`."""
    out = []
    for name, want in expected.items():
        got = actual.get(name)
        if got is None:
            out.append(f"{name}: missing")
        elif tuple(got.shape) != tuple(want.shape):
            out.append(f"{name}: shape {tuple(got.shape)}, expected {tuple(want.shape)}")
        else:
            worst = (got.double() - want.double()).abs().max().item()
            if not worst <= tolerance:           # also true for NaN
                out.append(f"{name}: off by up to {worst:.3g}")
    return out


def same_numbers(folder, other) -> bool:
    """Whether two model folders hold the same tensors, to the last bit. The files themselves may differ,
    because safetensors writes its notes about the file in random order."""
    def stored(place):
        return {f"{f.name}: {k}": v for f in Path(place).glob("*.safetensors") for k, v in load_file(str(f)).items()}
    a, b = stored(folder), stored(other)
    return bool(a) and a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# ---- running a checkpoint ------------------------------------------------------------------------

def rows_of(csv_path) -> tuple:
    """(list of text columns, list of integer labels)."""
    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    names = ["code1", "code2"] if "code1" in rows[0] else ["code"]
    return [[r[n] for r in rows] for n in names], [int(r["label"]) for r in rows]


def write_rows(path, texts, labels, relabel=lambda i, label: label, **csv_options) -> Path:
    """The opposite of rows_of, with a chance to change labels on the way."""
    names = ["code1", "code2"] if len(texts) == 2 else ["code"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh, **csv_options)
        out.writerow([*names, "label"])
        out.writerows([*columns, relabel(i, label)] for i, (*columns, label) in enumerate(zip(*texts, labels)))
    return Path(path)


def tokenise(folder, texts, max_length=64):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(folder))
    return tok(*texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")


def hidden_states(ckpt: Checkpoint, enc) -> torch.Tensor:
    from transformers import RobertaConfig, RobertaModel
    fields = {k: v for k, v in ckpt.config.items() if k not in ("dtype", "torch_dtype", "architectures")}
    model = RobertaModel(RobertaConfig(**fields), add_pooling_layer=False).float().eval()
    wanted = set(model.state_dict())
    model.load_state_dict({k: v.float() for k, v in ckpt.encoder.items() if k in wanted}, strict=False)
    missing = {k for k in wanted if "position_ids" not in k} - set(ckpt.encoder)
    assert not missing, f"{ckpt.folder.name} lacks encoder weights: {sorted(missing)[:3]}"
    with torch.no_grad():
        return model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state


def apply_head(head: dict, hidden: torch.Tensor) -> torch.Tensor:
    """The two kinds of classifier the contract knows, written out."""
    first = hidden[:, 0]
    if "weight" in head:                                             # one linear layer, separate file
        return first @ head["weight"].float().T + head["bias"].float()
    inner = torch.tanh(first @ head["dense.weight"].float().T + head["dense.bias"].float())
    return inner @ head["out_proj.weight"].float().T + head["out_proj.bias"].float()


def logits(folder, texts, max_length=64, head_from=None) -> torch.Tensor:
    ckpt = read(folder)
    head = read(head_from).head if head_from else ckpt.head
    assert head, f"{Path(folder).name} holds no classifier"
    return apply_head(head, hidden_states(ckpt, tokenise(folder, texts, max_length)))


def predictions(folder, csv_path, max_length=64, head_from=None) -> tuple:
    """(true labels, predicted labels), computed without MergeSE."""
    texts, labels = rows_of(csv_path)
    return labels, logits(folder, texts, max_length, head_from).argmax(-1).tolist()


def accuracy(folder, csv_path, **kw) -> float:
    truth, guess = predictions(folder, csv_path, **kw)
    return sum(t == g for t, g in zip(truth, guess)) / len(truth)


def by_hand(truth, guess, macro) -> tuple:
    """Accuracy, precision, recall, F1 and the confusion matrix, straight from their definitions."""
    classes = sorted({*truth, *guess})
    matrix = [[sum(t == row and g == column for t, g in zip(truth, guess)) for column in classes] for row in classes]
    scores = {}
    for i, c in enumerate(classes):
        hits, said, real = matrix[i][i], sum(row[i] for row in matrix), sum(matrix[i])
        p, r = hits / said if said else 0.0, hits / real if real else 0.0
        scores[c] = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}
    total = {k: sum(s[k] for s in scores.values()) / len(classes) for k in scores[classes[0]]} if macro else scores[1]
    total["accuracy"] = sum(t == g for t, g in zip(truth, guess)) / len(truth)
    return total, scores, classes, matrix


# ---- the same model in other clothes -------------------------------------------------------------

def copy_model(src, dst, keep_weights=True) -> Path:
    shutil.copytree(src, dst)
    if not keep_weights:
        for f in [*Path(dst).glob("model*.safetensors"), *Path(dst).glob("pytorch_model*.bin")]:
            f.unlink()
    return Path(dst)


def rewrite(src, dst, change) -> Path:
    """Copy `src`, storing `change(tensors)` as its weights."""
    dst = copy_model(src, dst, keep_weights=False)
    save_file({k: v.contiguous().clone() for k, v in change(raw_tensors(src)).items()},
              str(dst / "model.safetensors"), metadata={"format": "pt"})
    return dst


def damaged(src, dst, layer=1) -> Path:
    """A copy with noise in place of one layer, so that Layer swap finds something better."""
    dice = torch.Generator().manual_seed(3)
    return rewrite(src, dst, lambda sd: {k: torch.randn(v.shape, generator=dice) if f".layer.{layer}." in k else v
                                         for k, v in sd.items()})


def with_old_layernorm_names(src, dst) -> Path:
    """LayerNorm.gamma / LayerNorm.beta, as written by Transformers before version 4."""
    return rewrite(src, dst, lambda sd: {
        k.replace("LayerNorm.weight", "LayerNorm.gamma").replace("LayerNorm.bias", "LayerNorm.beta"): v
        for k, v in sd.items()})


def with_wrapper_names(src, dst) -> Path:
    """A bare encoder saved from inside a bigger model, so each name starts with `roberta.`."""
    return rewrite(src, dst, lambda sd: {WRAPPER + k: v for k, v in sd.items()})


def as_language_model(src, dst) -> Path:
    """Like roberta-base on the Hub: saved from a RobertaForMaskedLM, with an lm_head and no pooler."""
    config = json.loads((Path(src) / "config.json").read_text())
    config["architectures"] = ["RobertaForMaskedLM"]
    size, vocab = config["hidden_size"], config["vocab_size"]
    gen = torch.Generator().manual_seed(5)
    extra = {"lm_head.dense.weight": torch.randn(size, size, generator=gen) * 0.02,
             "lm_head.dense.bias": torch.zeros(size), "lm_head.bias": torch.zeros(vocab),
             "lm_head.layer_norm.weight": torch.ones(size), "lm_head.layer_norm.bias": torch.zeros(size)}
    dst = rewrite(src, dst, lambda sd: {
        **{WRAPPER + k: v for k, v in sd.items() if not k.startswith("pooler.")}, **extra})
    (dst / "config.json").write_text(json.dumps(config))
    return dst


def as_bin(src, dst, old_format=False) -> Path:
    """pytorch_model.bin in place of safetensors; `old_format` is how the real codebert-base is stored."""
    dst = copy_model(src, dst, keep_weights=False)
    torch.save(raw_tensors(src), str(dst / "pytorch_model.bin"),
               _use_new_zipfile_serialization=not old_format)
    return dst


def as_shards(src, dst, parts=3, pickled=False) -> Path:
    """Weights spread over several files plus an index, as large checkpoints are saved; `pickled` makes .bin files."""
    stored = raw_tensors(src)
    dst = copy_model(src, dst, keep_weights=False)
    stem, end = ("pytorch_model", "bin") if pickled else ("model", "safetensors")
    names = sorted(stored)
    weight_map = {}
    for i in range(parts):
        chunk = names[i::parts]
        file = f"{stem}-{i + 1:05d}-of-{parts:05d}.{end}"
        tensors = {k: stored[k].clone() for k in chunk}
        if pickled:
            torch.save(tensors, str(dst / file))
        else:
            save_file(tensors, str(dst / file), metadata={"format": "pt"})
        weight_map.update({k: file for k in chunk})
    total = sum(v.numel() * v.element_size() for v in stored.values())
    (dst / f"{stem}.{end}.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}))
    return dst


def with_safe_head(src, dst) -> Path:
    """The separate classifier as classifier_head.safetensors in place of the .bin file."""
    dst = copy_model(src, dst)
    old = dst / f"{SEPARATE_HEAD}.bin"
    head = torch.load(str(old), weights_only=True)
    save_file({k: v.contiguous().clone() for k, v in head["classifier"].items()},
              str(dst / f"{SEPARATE_HEAD}.safetensors"),
              metadata={"num_labels": str(head["num_labels"]), "dropout": str(head["dropout"])})
    old.unlink()
    return dst


def in_half_precision(src, dst) -> Path:
    dst = rewrite(src, dst, lambda sd: {k: v.half() if v.is_floating_point() else v for k, v in sd.items()})
    config = json.loads((dst / "config.json").read_text())
    config["dtype"] = config["torch_dtype"] = "float16"
    (dst / "config.json").write_text(json.dumps(config))
    return dst


def with_room_for(src, dst, tokens=512) -> Path:
    """The same model accepting `tokens` tokens, as CodeBERT does. The tiny ones stop at 64, which would
    make every test that uses the tool's default length of 512 about that and nothing else."""
    def widen(sd):
        out = dict(sd)
        for k, v in sd.items():
            if k.endswith("position_embeddings.weight"):
                more = v[2:].repeat(tokens // 64 + 1, 1)[:tokens + 2 - len(v)]
                out[k] = torch.cat([v, more])
        return out
    dst = rewrite(src, dst, widen)
    for name, key, value in (("config.json", "max_position_embeddings", tokens + 2),
                             ("tokenizer_config.json", "model_max_length", tokens)):
        data = json.loads((dst / name).read_text())
        data[key] = value
        (dst / name).write_text(json.dumps(data))
    return dst


def another_start(src, dst, seed=11, noise=0.05) -> Path:
    """A second pre-trained base: same shape and tokenizer as `src`, clearly different weights."""
    gen = torch.Generator().manual_seed(seed)
    return rewrite(src, dst, lambda sd: {k: v + noise * torch.randn(v.shape, generator=gen) for k, v in sd.items()})


def undecided(src, dst) -> Path:
    """`src` with so much noise that it gives any of its labels, and that each word, its position and the
    padding count. The trained models look for one word and forgive nearly every other mistake.
    With these seeds, 5 to 33 of the 120 test rows get another label when the padding is not masked."""
    return another_start(src, dst, seed={"clone_a": 3, "vuln_hf": 2, "commit_hf": 2}[Path(src).name], noise=0.3)


def transplanted(model, old_base, new_base, dst) -> Path:
    """What `model` would be had the same fine-tuning started from `new_base` instead of `old_base`."""
    old, new = raw_tensors(old_base), raw_tensors(new_base)
    return rewrite(model, dst, lambda sd: {k: v - old[k] + new[k] if k in old else v for k, v in sd.items()})


def smaller_model(src, dst, hidden=32) -> Path:
    """Same tokenizer, different hidden size: nothing that could ever be merged with `src`."""
    from transformers import RobertaConfig, RobertaModel
    config = json.loads((Path(src) / "config.json").read_text())
    fields = {k: v for k, v in config.items() if k not in ("architectures", "dtype")}
    torch.manual_seed(0)
    model = RobertaModel(RobertaConfig(**{**fields, "hidden_size": hidden}))
    dst = copy_model(src, dst, keep_weights=False)
    for extra in dst.glob(f"{SEPARATE_HEAD}.*"):
        extra.unlink()
    model.save_pretrained(str(dst))
    return dst


def t5_encoder(src, dst) -> tuple:
    """A CodeT5-like encoder with the tokenizer of `src` and a classifier in its own file, all untrained.
    Returns the folder and a function (texts -> logits)."""
    from transformers import T5Config, T5EncoderModel
    torch.manual_seed(0)
    size, vocab = 48, json.loads((Path(src) / "config.json").read_text())["vocab_size"]
    model = T5EncoderModel(T5Config(vocab_size=vocab, d_model=size, d_kv=12, d_ff=96, num_layers=2, num_heads=4,
                                    pad_token_id=1, decoder_start_token_id=0)).eval()
    head = {"weight": torch.randn(2, size), "bias": torch.zeros(2)}
    model.save_pretrained(str(dst))
    for file in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(Path(src) / file, Path(dst) / file)
    torch.save({"classifier": head, "dropout": 0.1, "num_labels": 2}, str(Path(dst) / f"{SEPARATE_HEAD}.bin"))

    def answer(texts):
        with torch.no_grad():
            return apply_head(head, model(**tokenise(src, texts)).last_hidden_state)
    return Path(dst), answer


def t5_classifier(src, dst) -> Path:
    """What transformers saves of a detector made from CodeT5, untrained. Its classifier is called
    `classification_head`."""
    from transformers import T5Config, T5ForSequenceClassification
    torch.manual_seed(0)
    vocab = json.loads((Path(src) / "config.json").read_text())["vocab_size"]
    model = T5ForSequenceClassification(T5Config(
        vocab_size=vocab, d_model=48, d_kv=12, d_ff=96, num_layers=2, num_heads=4, pad_token_id=1, eos_token_id=2,
        decoder_start_token_id=1))
    model.save_pretrained(str(dst))
    for file in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy(Path(src) / file, Path(dst) / file)
    return Path(dst)


def with_other_vocabulary(src, dst) -> Path:
    """Same size, but two words have swapped ids: every input would be misread after a merge."""
    dst = copy_model(src, dst)
    tok = json.loads((dst / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tok["model"]["vocab"]
    vocab["eval"], vocab["return"] = vocab["return"], vocab["eval"]
    (dst / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")
    return dst


def with_config(src, dst, **fields) -> Path:
    dst = copy_model(src, dst)
    config = json.loads((dst / "config.json").read_text())
    config.update(fields)
    (dst / "config.json").write_text(json.dumps(config))
    return dst


# ---- the standard set ----------------------------------------------------------------------------

def build(root: Path) -> Path:
    """tests/tiny_models.py, plus wide/<name> variants of its models with room for 512 tokens."""
    import tiny_models
    tiny_models.build(root)
    (root / "wide").mkdir()
    for name in ("base", "clone_a", "clone_b", "vuln_hf", "vuln_hf_b", "commit_hf"):
        with_room_for(root / name, root / "wide" / name)
    return root
