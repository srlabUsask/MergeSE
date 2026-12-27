"""Tiny, really-trained RoBERTa checkpoints for fast, offline tests.

`build(root)` writes a base encoder and fine-tunes of it that solve toy tasks
almost perfectly. The pairs clone_a + clone_b and vuln_hf + vuln_hf_b also score
near 1.0 after a plain 50/50 average, which test_tiny_models.py checks without
using any MergeSE code. Not every pair of good models has this property.

These tasks are so separable that a merge which LOSES its classifier scores
either ~1.0 or ~0.0, depending on the random head it is given at load time. One
good score therefore proves nothing: also assert that the output holds the
expected classifier tensors, and that two evaluations agree.

Layout written under `root`:
    base/          bare encoder (RobertaModel), no classifier
    clone_a/       encoder + classifier_head.bin   (pair task, 2 labels)
    clone_b/       same task, different seed and data
    vuln_hf/       RobertaForSequenceClassification (single input, 2 labels)
    vuln_hf_b/     same task, half trained with vuln_hf and then on its own data
    commit_hf/     RobertaForSequenceClassification (single input, 3 labels)
    pairs.csv      code1,code2,label   held-out rows for clone_*
    single.csv     code,label          held-out rows for vuln_*
    multi.csv      code,label          held-out rows for commit_hf (0..2)
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

WORDS = ("int float return for while if else print open close read write list map "
         "sort add sub mul div eval exec safe check file socket token user name data "
         "alpha beta gamma delta left right up down").split()
SPECIAL = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
HIDDEN, LAYERS, MAXLEN = 48, 2, 64


def save_tokenizer(out: Path, token_types: bool = False, padding_side: str = "right"):
    """Write the tokenizer of all tiny models. With `token_types`, it also tells the pieces of a pair apart, as BERT's does."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast
    vocab = {w: i for i, w in enumerate([*SPECIAL, *WORDS])}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", pair="<s> $A </s> </s>:1 $B:1 </s>:1",
        special_tokens=[("<s>", 0), ("</s>", 2)])
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tk, bos_token="<s>", eos_token="</s>", cls_token="<s>", sep_token="</s>",
        unk_token="<unk>", pad_token="<pad>", mask_token="<mask>", model_max_length=MAXLEN, padding_side=padding_side,
        model_input_names=["input_ids", *["token_type_ids"] * token_types, "attention_mask"])
    fast.save_pretrained(str(out))
    return fast


def _rows(kind: str, n: int, rng: random.Random):
    """Balanced toy rows. pair: do both snippets contain the marker word `eval`
    (or neither)?  single: does it contain `eval`?  multi: eval / exec / neither."""
    plain = [w for w in WORDS if w not in ("eval", "exec")]
    def snip(mark=None):
        words = [rng.choice(plain) for _ in range(rng.randint(4, 8))]
        if mark:
            words.insert(rng.randrange(len(words)), mark)
        return " ".join(words)
    out = []
    for i in range(n):
        if kind == "pair":
            label = i % 2
            mark = "eval" if label else None
            out.append((snip(mark), snip(mark), label))
        elif kind == "single":
            out.append((snip("eval" if i % 2 else None), i % 2))
        else:
            out.append((snip([None, "eval", "exec"][i % 3]), i % 3))
    rng.shuffle(out)
    return out


def _write_csv(path: Path, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["code1", "code2", "label"] if len(rows[0]) == 3 else ["code", "label"])
        w.writerows(rows)


def _train(model, forward, tok, rows, steps: int, seed: int) -> None:
    import torch
    torch.manual_seed(seed)
    rng = random.Random(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(steps):
        batch = rng.sample(rows, 32)
        cols = [[r[i] for r in batch] for i in range(len(batch[0]) - 1)]
        enc = tok(*cols, padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt")
        loss = torch.nn.functional.cross_entropy(forward(enc), torch.tensor([r[-1] for r in batch]))
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()


def build(root) -> Path:
    """Create every checkpoint under `root` (about ten seconds on a CPU)."""
    import torch
    from transformers import RobertaConfig, RobertaForSequenceClassification, RobertaModel
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(min(4, prev_threads))
    torch.manual_seed(0)
    cfg = dict(vocab_size=len(SPECIAL) + len(WORDS), hidden_size=HIDDEN, num_hidden_layers=LAYERS,
               num_attention_heads=4, intermediate_size=96, max_position_embeddings=MAXLEN + 2,
               type_vocab_size=1, pad_token_id=1, bos_token_id=0, eos_token_id=2,
               hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
    base = RobertaModel(RobertaConfig(**cfg))
    base.eval()
    base.save_pretrained(str(root / "base"))
    tok = save_tokenizer(root / "base")

    def sidecar(name, seed):
        torch.manual_seed(seed)
        enc = RobertaModel.from_pretrained(str(root / "base"))
        torch.manual_seed(7)            # same head init, as fine-tunes of one recipe share
        head = torch.nn.Linear(HIDDEN, 2)
        both = torch.nn.ModuleList([enc, head])
        _train(both, lambda e: head(enc(**e).last_hidden_state[:, 0]), tok,
               _rows("pair", 400, random.Random(seed)), 120, seed)
        out = root / name
        enc.save_pretrained(str(out))
        tok.save_pretrained(str(out))
        torch.save({"classifier": head.state_dict(), "dropout": 0.1, "num_labels": 2},
                   out / "classifier_head.bin")
        (out / "clone_detection_config.json").write_text(json.dumps({"num_labels": 2, "dropout": 0.1}))

    def wrapped(name, seeds, kind, labels):
        """Train on the data of each seed in turn. Models that share their first seed stay close
        enough to average well, as fine-tunes of one pre-trained model do."""
        torch.manual_seed(7)
        model = RobertaForSequenceClassification.from_pretrained(str(root / "base"), num_labels=labels)
        for seed in seeds:
            _train(model, lambda e: model(**e).logits, tok, _rows(kind, 400, random.Random(seed)),
                   120 // len(seeds), seed)
        model.save_pretrained(str(root / name))
        tok.save_pretrained(str(root / name))

    sidecar("clone_a", 1)
    sidecar("clone_b", 2)
    wrapped("vuln_hf", [3], "single", 2)
    wrapped("vuln_hf_b", [3, 4], "single", 2)
    wrapped("commit_hf", [9], "multi", 3)       # with some other seeds, old versions of torch only learn two classes
    held = random.Random(99)
    _write_csv(root / "pairs.csv", _rows("pair", 120, held))
    _write_csv(root / "single.csv", _rows("single", 120, held))
    _write_csv(root / "multi.csv", _rows("multi", 120, held))
    torch.set_num_threads(prev_threads)
    return root


if __name__ == "__main__":
    import sys
    print(build(sys.argv[1]))
