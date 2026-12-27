"""Tokenizers in all the ways in which people publish and copy them: complete, incomplete, and of an unusual kind.

transformers 5 opens the files that most models of an architecture have. If a folder has others, it makes up a tokenizer
from a few special tokens, which reads any code as nothing. A score computed with that one looks like any other.
"""
import json
import re
import shutil
import string
import sys
from fnmatch import fnmatch
from pathlib import Path

import pytest
import tokenizers
import torch
import transformers

import mergese_models
import tiny_models
from mergese_models import Runner, load_model
from test_engine_export import needs_torchscript
from test_engine_families import ROWS, by_transformers, config, family, save
from test_engine_fixtures import edit_json, error, report, run
from test_engine_merge import check_card

MARKS = ["<extra_id_1>", "<extra_id_0>"]
SNIPPETS = [("eval int",), ("while if else print",), ("map",), ("sort add sub mul",)]      # also for pieces of words


def word_list(folder) -> dict:
    """The vocabulary of BERT and its like: a list of words."""
    words = ["[CLS]", "[PAD]", "[SEP]", "[UNK]", "[MASK]", *tiny_models.WORDS]
    (folder / "vocab.txt").write_text("\n".join(words) + "\n")
    return {w: i for i, w in enumerate(words)}


def pieces(folder) -> dict:
    """The vocabulary of RoBERTa, GPT-2 and CodeT5: pieces of words, and the rules that put them together."""
    letters = string.ascii_lowercase
    words = {w: i for i, w in enumerate([*tiny_models.SPECIAL, *MARKS, "Ġ", *letters, "ev", "al", "eval"])}
    (folder / "vocab.json").write_text(json.dumps(words))
    (folder / "merges.txt").write_text("#version: 0.2\ne v\na l\nev al\n")
    return words


def like_codet5(folder) -> dict:
    """The files of Salesforce/codet5-small. Older versions of transformers saved special tokens with their settings,
    and version 5 does not open a list of such tokens."""
    def token(text):
        return {"content": text, "single_word": False, "lstrip": text in ("<mask>", *MARKS), "rstrip": False,
                "normalized": True}
    named = {f"{name}_token": token(text) for name, text in (
        ("bos", "<s>"), ("eos", "</s>"), ("unk", "<unk>"), ("sep", "</s>"), ("pad", "<pad>"), ("cls", "<s>"),
        ("mask", "<mask>"))}
    edit_json(folder / "special_tokens_map.json", **named, additional_special_tokens=[token(t) for t in MARKS])
    edit_json(folder / "tokenizer_config.json", errors="replace", add_prefix_space=False, model_max_length=512,
              tokenizer_class="RobertaTokenizer", **{k: {**t, "__type": "AddedToken"} for k, t in named.items()})
    edit_json(folder / "added_tokens.json")
    return pieces(folder)


def like_codegpt(folder) -> dict:
    """The files of microsoft/CodeGPT-small-py. They name a word for unknown ones that is not in the vocabulary."""
    words = pieces(folder)
    words.update({f"more{i}": i for i in range(len(words), 42)})
    (folder / "vocab.json").write_text(json.dumps(words))
    names = {"bos_token": "<s>", "eos_token": "</s>", "pad_token": "<pad>", "unk_token": "<|UNKNOWN|>"}
    for file in "tokenizer_config.json", "special_tokens_map.json":
        edit_json(folder / file, **names)
    return words


def without_tokenizer(folder: Path) -> Path:
    for name in mergese_models.TOKENIZER_FILES:
        (folder / name).unlink(missing_ok=True)
    return folder


def numbers(folder, code: str) -> list:
    """What a model gets to read."""
    return load_model_runner(folder).encode([(code,)], 64)["input_ids"][0].tolist()


def load_model_runner(folder) -> Runner:
    return Runner(load_model(str(folder)))


def scores(folder, rows=ROWS) -> torch.Tensor:
    runner = load_model_runner(folder)
    return runner.run(runner.encode(rows, 64))


@pytest.fixture
def rows(tmp_path):
    (tmp_path / "rows.csv").write_text("code,label\neval int,0\nmap list open,1\nprint,1\n")
    return tmp_path / "rows.csv"


# ---------------------------------------------------------------------------
# Tokenizers that transformers makes up
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind, files", [("roberta", word_list), ("gpt2", word_list), ("bert", pieces), ("t5", pieces)])
def test_a_made_up_tokenizer_is_refused(tmp_path, rows, kind, files):
    """CodeT5 is a T5 model with the vocabulary of RoBERTa. MergeSE itself told people to copy vocab.json and
    merges.txt. Then all code was read as unknown words, and a perfect detector got an F1 of 0.67."""
    folder = without_tokenizer(family(tmp_path, kind) / "a")
    words = files(folder)
    there, usual, eval_int = "vocab.json and merges.txt", "RobertaTokenizer", ["<s>", "eval", "Ġ", *"int", "</s>"]
    if files is word_list:
        there, usual, eval_int = "vocab.txt", "BertTokenizer", ["[CLS]", "eval", "int", "[SEP]"]
    assert f"cannot be read (tokenizer_config.json is missing, which says how to read {there}: copy it" in \
        error("evaluate", folder, "--test-file", rows)
    edit_json(folder / "tokenizer_config.json", tokenizer_class=usual)
    assert numbers(folder, "eval int") == [words[w] for w in eval_int]


@pytest.mark.parametrize("kind", ["t5", "roberta", "gpt2", "bert"])
def test_rules_without_words_are_no_tokenizer(tmp_path, rows, kind):
    """merges.txt says how to put pieces together, but not which there are. transformers 5 opened CodeT5 with this file
    alone, and a perfect detector got an F1 of 0.67."""
    folder = without_tokenizer(family(tmp_path, kind) / "a")
    pieces(folder)
    (folder / "vocab.json").unlink()
    assert (f"The tokenizer of {folder} cannot be read (vocab.json is missing: copy it from the model it was "
            "fine-tuned from)") in error("evaluate", folder, "--test-file", rows)


def test_a_made_up_tokenizer_that_somebody_saved(tmp_path, rows):
    """It has a tokenizer.json, next to the vocabulary that nobody ever read."""
    folder = without_tokenizer(family(tmp_path, "roberta") / "a")
    word_list(folder)
    empty = tokenizers.Tokenizer(tokenizers.models.BPE({w: i for i, w in enumerate(tiny_models.SPECIAL)}, []))
    empty.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    empty.save(str(folder / "tokenizer.json"))
    edit_json(folder / "tokenizer_config.json", tokenizer_class="RobertaTokenizer")
    message = error("evaluate", folder, "--test-file", rows)
    assert "cannot be read (vocab.txt holds 42 words, and hardly any of them were read. The files may be" in message


# ---------------------------------------------------------------------------
# Files that transformers does not open as they are
# ---------------------------------------------------------------------------

def test_the_files_of_codet5(tmp_path, monkeypatch):
    """MergeSE refused them and said to update transformers, of which people had the newest version."""
    family(tmp_path, "t5")
    for name in "base", "a", "b":
        words = like_codet5(without_tokenizer(tmp_path / name))
    code, wanted = "eval <mask><extra_id_0>int", [words[w] for w in ("<s>", "eval", "<mask>", MARKS[1], *"int", "</s>")]
    assert numbers(tmp_path / "a", code) == wanted
    if transformers.__version__ < "5":      # it opens the files as they are. There a mark takes the blank before it.
        assert numbers(tmp_path / "a", "eval <extra_id_0>")[1:-1] == [words["eval"], words[MARKS[1]]]
    # What MergeSE writes, others can open without it.
    run("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "-o", tmp_path / "merged")
    run("export", tmp_path / "a", "-o", tmp_path / "copy")
    for made in "merged", "copy":
        assert transformers.AutoTokenizer.from_pretrained(tmp_path / made)(code)["input_ids"] == wanted
        check_card(tmp_path / made, monkeypatch)


@pytest.mark.parametrize("kind", ["bert", "gpt2", "roberta", pytest.param("t5", marks=pytest.mark.skipif(
    transformers.__version__ < "5", reason="version 4 adds 100 words for T5, which this small model does not know"))])
def test_a_tokenizer_json_alone_is_used_as_it_is(tmp_path, monkeypatch, kind):
    """transformers 5 took the words from it, but not the way to split code into them. For CodeT5 that failed."""
    family(tmp_path, kind, token_types=kind == "bert")
    runner, pairs = load_model_runner(tmp_path / "a"), [("eval int", "map list"), ("open close", "print")]
    wanted = [runner.run(runner.encode(rows, 64)) for rows in (ROWS, pairs)]
    for name in "base", "a", "b":
        for file in "tokenizer_config.json", "special_tokens_map.json":     # the second: only from transformers 4
            (tmp_path / name / file).unlink(missing_ok=True)
    runner = load_model_runner(tmp_path / "a")
    assert all(torch.equal(runner.run(runner.encode(rows, 64)), w) for rows, w in zip((ROWS, pairs), wanted))
    run("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "-o", tmp_path / "merged")
    check_card(tmp_path / "merged", monkeypatch)


def test_a_tokenizer_json_of_an_unusual_kind(tmp_path, monkeypatch):
    """A RoBERTa model with a tokenizer of its own, here one that knows whole words only. Its other settings count."""
    family(tmp_path, "roberta")
    wanted = scores(tmp_path / "a")
    for name in "base", "a", "b":
        settings = {"tokenizer_class": "RobertaTokenizer", "pad_token": "<pad>", "model_max_length": 48}
        (tmp_path / name / "tokenizer_config.json").write_text(json.dumps(settings))
        (tmp_path / name / "special_tokens_map.json").unlink(missing_ok=True)
    assert torch.equal(scores(tmp_path / "a"), wanted)
    run("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "-o", tmp_path / "merged")
    check_card(tmp_path / "merged", monkeypatch)
    opened = transformers.AutoTokenizer.from_pretrained(tmp_path / "merged")
    assert (opened.pad_token, opened.model_max_length) == ("<pad>", 48)
    assert opened("eval int")["input_ids"] == numbers(tmp_path / "a", "eval int")


def own_tokenizer(folder, model, pre_tokenizer, normalizer=None, ends=("<s>", "</s>"), **settings) -> dict:
    """A tokenizer that somebody made with the package `tokenizers`, as transformers 4 saves it. Returns its words."""
    tokenizer, files = tokenizers.Tokenizer(model), without_tokenizer(folder)
    tokenizer.pre_tokenizer = pre_tokenizer
    if normalizer:
        tokenizer.normalizer = normalizer
    words = tokenizer.get_vocab()
    tokenizer.post_processor = tokenizers.processors.TemplateProcessing(
        single=f"{ends[0]} $A {ends[1]}", special_tokens=[(end, words[end]) for end in ends])
    tokenizer.save(str(files / "tokenizer.json"))
    edit_json(files / "tokenizer_config.json", **{"pad_token": "<pad>", "unk_token": "<unk>", **settings})
    return words


def byte_pairs(words) -> tokenizers.models.BPE:
    return tokenizers.models.BPE(words, [("e", "v"), ("a", "l"), ("ev", "al")], unk_token="<unk>")


def whole_words(words) -> tokenizers.models.WordLevel:
    return tokenizers.models.WordLevel({**words, "Ġint": len(words)}, unk_token="<unk>")


BYTES = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)


@pytest.mark.parametrize("in_order", [True, False], ids=["", "with its entries in another order"])
@pytest.mark.parametrize("model, pre_tokenizer, normalizer, code, read", [
    (byte_pairs, BYTES, tokenizers.normalizers.Lowercase(), "EVAL Int", ["eval", "Ġ", *"int"]),
    (byte_pairs, tokenizers.pre_tokenizers.Whitespace(), None, "eval int", ["eval", *"int"]),
    (whole_words, BYTES, None, "eval int", ["eval", "Ġint"]),
], ids=["small letters", "no blanks", "whole words"])
def test_a_tokenizer_json_that_reads_code_in_its_own_way(tmp_path, monkeypatch, model, pre_tokenizer, normalizer, code,
                                                          read, in_order):
    """transformers 5 takes the words from it, and splits code as most RoBERTa models do. A perfect detector whose
    tokenizer ignores capital letters got an F1 of 0.67."""
    family(tmp_path, "roberta")
    for name in "base", "a", "b":
        folder = tmp_path / name
        words = own_tokenizer(folder, model(pieces(folder)), pre_tokenizer, normalizer, add_prefix_space=False,
                              tokenizer_class="RobertaTokenizer")
        saved = json.loads((folder / "tokenizer.json").read_text())
        (folder / "tokenizer.json").write_text(json.dumps(saved, sort_keys=not in_order))
    wanted = [words[w] for w in ("<s>", *read, "</s>")]
    assert numbers(tmp_path / "a", code) == wanted
    run("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "-o", tmp_path / "merged")
    assert transformers.AutoTokenizer.from_pretrained(tmp_path / "merged")(code)["input_ids"] == wanted
    check_card(tmp_path / "merged", monkeypatch)


@needs_torchscript
def test_the_tokenizer_of_an_exported_file_is_one_that_transformers_reads(tmp_path):
    """The code for the file opened that of the model, which transformers 5 reads in another way than it was made."""
    folder = family(tmp_path, "roberta") / "a"
    words = own_tokenizer(folder, byte_pairs(pieces(folder)), BYTES, tokenizers.normalizers.Lowercase(),
                          add_prefix_space=False, tokenizer_class="RobertaTokenizer")
    run("export", folder, "--format", "torchscript", "-o", f"{tmp_path}/out/")
    assert transformers.AutoTokenizer.from_pretrained(tmp_path / "out")("EVAL")["input_ids"] == [
        words[w] for w in ("<s>", "eval", "</s>")]
    told = report(tmp_path, "export", folder, "-o", tmp_path / "alone.pt")["how_to_load"]
    if mergese_models._own_tokenizer(folder).changes:
        assert f"transformers misreads that of {folder}, so export the model to a folder" in told["text"]
        assert 'from_pretrained("path/to/that/folder")' in told["code"]
    else:           # transformers 4 reads it as it is
        assert f'from_pretrained("{folder}")' in told["code"]


@pytest.mark.parametrize("settings, read", [
    ({"do_lower_case": True}, "int"), ({"do_lower_case": False}, "INT"), ({}, "INT"),
], ids=["ignore capital letters", "heed capital letters", "no word about it"])
def test_what_tokenizer_config_says_about_capital_letters_counts(tmp_path, settings, read):
    """transformers believes it, and not tokenizer.json. If it says nothing, transformers does as for most BERT models,
    and a model with the vocabulary of bert-base-cased did not see any capital letter."""
    folder = family(tmp_path, "bert") / "a"
    words = {w: i for i, w in enumerate(["[CLS]", "[PAD]", "[SEP]", "[UNK]", "int", "INT", "todo", "TODO"])}
    own_tokenizer(folder, tokenizers.models.WordPiece(words, unk_token="[UNK]"),
                  tokenizers.pre_tokenizers.BertPreTokenizer(), tokenizers.normalizers.BertNormalizer(lowercase=False),
                  ends=("[CLS]", "[SEP]"), pad_token="[PAD]", unk_token="[UNK]", tokenizer_class="BertTokenizer",
                  **settings)
    assert numbers(folder, "INT") == [words[w] for w in ("[CLS]", read, "[SEP]")]


def test_a_tokenizer_json_that_only_looks_different(tmp_path):
    """Where it differs from the others does not matter for a single row. Then its other settings stay as they are."""
    folder, split = family(tmp_path, "roberta") / "a", tokenizers.pre_tokenizers.ByteLevel
    letters = {w: i for i, w in enumerate([*tiny_models.SPECIAL, *sorted(split.alphabet())])}
    own_tokenizer(folder, tokenizers.models.BPE(letters, []), split(add_prefix_space=False, trim_offsets=False),
                  tokenizer_class="RobertaTokenizer")
    file = tokenizers.Tokenizer.from_file(str(folder / "tokenizer.json"))
    file.enable_padding(pad_id=1, pad_token="<pad>", length=512)
    file.enable_truncation(8)
    file.save(str(folder / "tokenizer.json"))
    assert mergese_models._own_tokenizer(folder).changes == ()


def test_the_first_files_of_gpt2(tmp_path, monkeypatch):
    """They hold no settings. A merged model needs one: the token that its tokenizer pads with."""
    family(tmp_path, "gpt2")
    for name in "base", "a", "b":
        words = pieces(without_tokenizer(tmp_path / name))
        end = words.setdefault("<|endoftext|>", len(words))
        (tmp_path / name / "vocab.json").write_text(json.dumps(words))
        edit_json(tmp_path / name / "config.json", pad_token_id=None if name == "base" else end)
    out = tmp_path / "out"
    run("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "-o", out)
    assert sorted(p.name for p in out.glob("*token*.json")) == ["tokenizer_config.json"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(out)
    assert tokenizer.pad_token == "<|endoftext|>"
    assert tokenizer("eval int")["input_ids"] == [words[w] for w in ("eval", "Ġ", *"int")]
    check_card(out, monkeypatch)


def test_the_files_of_codegpt(tmp_path, monkeypatch, rows):
    """transformers gives the word for unknown ones the next free number. MergeSE then said that the tokenizer has too
    many words to belong to the model, and refused every classifier made from CodeGPT."""
    family(tmp_path, "gpt2")
    for name in "base", "a", "b":
        words = like_codegpt(without_tokenizer(tmp_path / name))
    assert numbers(tmp_path / "a", "eval int") == [words[w] for w in ("eval", "Ġ", *"int")]
    assert torch.allclose(scores(tmp_path / "a", SNIPPETS), by_transformers(tmp_path / "a", SNIPPETS), atol=1e-5)
    # A base without a tokenizer gets that of the fine-tuned models.
    without_tokenizer(tmp_path / "base")
    made = report(tmp_path, "merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "-o", tmp_path / "out")
    assert made["can_evaluate"] is True
    assert sum("gets the one that all fine-tuned models have" in w for w in made["warnings"]) == 1
    check_card(tmp_path / "out", monkeypatch)
    # One word more is too many.
    (tmp_path / "a" / "vocab.json").write_text(json.dumps({**words, "more42": 42}))
    assert "numbers its words up to 42, but the model only knows 42 words" in \
        error("evaluate", tmp_path / "a", "--test-file", rows)


def test_a_padding_token_that_the_files_of_the_base_name_twice(tmp_path, monkeypatch):
    """If tokenizer_config.json is as old as that of CodeGPT, transformers believes special_tokens_map.json."""
    family(tmp_path, "gpt2")
    for name in "base", "a", "b":
        words = like_codegpt(without_tokenizer(tmp_path / name))
        edit_json(tmp_path / name / "config.json", pad_token_id=None if name == "base" else words["</s>"])
    run("merge", tmp_path / "a", tmp_path / "b", "--base", tmp_path / "base", "-o", tmp_path / "out")
    assert transformers.AutoTokenizer.from_pretrained(tmp_path / "out").pad_token == "</s>"
    check_card(tmp_path / "out", monkeypatch)


def test_a_padding_token_that_the_tokenizer_does_not_know(tmp_path, rows):
    """Many scripts add one to GPT-2, and some do not save the tokenizer. With the files of the base, which MergeSE
    advises to copy, the evaluation ended in a traceback."""
    folder = family(tmp_path, "gpt2") / "a"
    model = transformers.AutoModelForSequenceClassification.from_pretrained(folder)
    model.resize_token_embeddings(43)
    model.config.pad_token_id = 42
    model.save_pretrained(folder)
    tokenizer = transformers.AutoTokenizer.from_pretrained(folder)
    tokenizer.pad_token = None
    tokenizer.save_pretrained(folder)
    message = error("evaluate", folder, "--test-file", rows)
    assert f"{folder} was trained with a padding token (number 42) that its tokenizer does not know." in message
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})        # as the message says
    tokenizer.save_pretrained(folder)
    assert torch.allclose(scores(folder), by_transformers(folder, ROWS), atol=1e-5)


@pytest.mark.parametrize("name", ["tokenizer_config.json", "special_tokens_map.json"])
def test_settings_cannot_swap_the_vocabulary(tmp_path, name):
    """transformers opens the file that a setting names, before that of the model. On a web server it can belong to
    somebody else. MergeSE only looked for such settings in tokenizer_config.json."""
    folder, other = without_tokenizer(family(tmp_path, "roberta") / "a"), tmp_path / "other"
    other.mkdir()
    words, others = like_codet5(folder), [*reversed(pieces(other))]
    (other / "vocab.json").write_text(json.dumps({w: i for i, w in enumerate(others)}))
    edit_json(folder / name, vocab_file=str(other / "vocab.json"))
    assert numbers(folder, "eval int") == [words[w] for w in ("<s>", "eval", "Ġ", *"int", "</s>")]


@pytest.mark.parametrize("place", ["/home/somebody/.cache/huggingface/0123abc", None])
def test_where_a_tokenizer_was_when_it_was_saved(tmp_path, place):
    """transformers before 4.27 wrote that down, and all versions before 5 look for the file there."""
    folder = family(tmp_path, "roberta") / "a"
    wanted = numbers(folder, "eval int")
    edit_json(folder / "tokenizer_config.json", tokenizer_file=place, special_tokens_map_file=place)
    assert numbers(folder, "eval int") == wanted


# ---------------------------------------------------------------------------
# The reason
# ---------------------------------------------------------------------------

def cut(path):
    path.write_bytes(path.read_bytes()[:100])


def placeholder(path):
    path.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:4d7a\nsize 703051\n")


@pytest.mark.parametrize("change, name, reason", [
    (Path.unlink, "merges.txt", "merges.txt is missing: copy it from the model it was fine-tuned from"),
    (Path.unlink, "vocab.json", "vocab.json is missing: copy it from the model it was fine-tuned from"),
    (cut, "vocab.json", "vocab.json is damaged or incomplete. Copy or download it again"),
    (placeholder, "vocab.json", "vocab.json is a Git LFS placeholder, not the file itself. Run `git lfs pull`"),
])
def test_the_reason_against_a_tokenizer_is_true(tmp_path, rows, change, name, reason):
    """Whatever was wrong, the advice was to update transformers."""
    folder = without_tokenizer(family(tmp_path, "roberta") / "a")
    like_codet5(folder)
    change(folder / name)
    message = error("evaluate", folder, "--test-file", rows)
    assert f"The tokenizer of {folder} cannot be read ({reason}" in message
    assert "Copy the tokenizer files" not in message and "upgrade" not in message


@pytest.mark.parametrize("settings", [{"tokenizer_class": "RobertaTokenizer"}, {
    "tokenizer_class": "TheirTokenizer", "auto_map": {"AutoTokenizer": ["theirs.TheirTokenizer", None]}}])
def test_what_transformers_says_is_told(tmp_path, rows, settings):
    """The first files belong to different models, and the second need code that is not run. Some messages name the
    folder: that has to be the one that people know, and not the copy that MergeSE has opened."""
    folder = without_tokenizer(family(tmp_path, "roberta") / "a")
    (pieces if "auto_map" in settings else word_list)(folder)
    edit_json(folder / "tokenizer_config.json", **settings)
    message = error("evaluate", folder, "--test-file", rows)
    assert (f"cannot be read (transformers {transformers.__version__} says: " in message
            or "cannot be read (vocab.txt holds 42 words, and hardly any of them were read. " in message)
    assert "The files may be incomplete, or belong to another model)." in message
    assert "mergese-" not in message


def test_a_missing_package_is_named(tmp_path, rows, monkeypatch):
    """The vocabulary of PLBART is a file of SentencePiece, which transformers does not install."""
    monkeypatch.setitem(sys.modules, "sentencepiece", None)
    family(tmp_path, "plbart")
    (tmp_path / "a" / "sentencepiece.bpe.model").write_bytes(b"not opened")
    assert load_model(str(tmp_path / "a")).tokenizer_vocab, "with a tokenizer.json, it works without the package"
    without_tokenizer(tmp_path / "a")
    (tmp_path / "a" / "sentencepiece.bpe.model").write_bytes(b"not opened")
    assert "(it needs two more Python packages: pip install --upgrade sentencepiece protobuf)." in \
        error("evaluate", tmp_path / "a", "--test-file", rows)


@pytest.mark.parametrize("saved_with, reason", [
    ("99.1.0", "with transformers 99.1.0, and only {} is installed: pip install --upgrade transformers tokenizers)."),
    ("4.40.0", "transformers {} says: "),
])
def test_an_update_is_only_advised_if_it_can_help(tmp_path, rows, saved_with, reason):
    folder = family(tmp_path, "roberta") / "a"
    (folder / "tokenizer.json").write_text('{"model": {"type": "Later", "vocab": {"eval": 0}}}')
    edit_json(folder / "config.json", transformers_version=saved_with)
    message = error("evaluate", folder, "--test-file", rows)
    assert reason.format(transformers.__version__) in message
    assert ("upgrade" in message) == (saved_with > "9")


def test_who_follows_the_advice_gets_the_right_scores(tmp_path, rows):
    """A detector made from CodeT5 that was saved without its tokenizer. With the two files that the message named,
    its F1 was 0.67 instead of 1, and with all files, the message was that transformers is too old."""
    family(tmp_path, "t5")
    words = like_codet5(without_tokenizer(tmp_path / "base"))
    folder = without_tokenizer(tmp_path / "a")
    message = error("evaluate", folder, "--test-file", rows)
    assert f"{folder} has no tokenizer. Copy the tokenizer files of the model it was fine-tuned from" in message
    named = re.findall(r"[\w*]+\.\w+", message.split("all that it has of ")[1])
    assert [f for f in mergese_models.TOKENIZER_FILES if not any(fnmatch(f, n) for n in named)] == []
    for name in named:
        for file in (tmp_path / "base").glob(name):
            shutil.copy(file, folder)
    assert numbers(folder, "eval int") == [words[w] for w in ("<s>", "eval", "Ġ", *"int", "</s>")]


def test_why_the_tokenizer_of_the_recorded_base_cannot_be_read(tmp_path, rows, monkeypatch):
    """To copy its files, as MergeSE advises elsewhere, would not help here."""
    family(tmp_path, "plbart")
    (without_tokenizer(tmp_path / "base") / "sentencepiece.bpe.model").write_bytes(b"not opened")
    folder, find = without_tokenizer(tmp_path / "a"), mergese_models.find_folder
    edit_json(folder / "best_metrics.json", model_name="somebody/base")
    monkeypatch.setattr(mergese_models, "find_folder",
                        lambda ref, **options: tmp_path / "base" if ref == "somebody/base" else find(ref, **options))
    monkeypatch.setitem(sys.modules, "sentencepiece", None)
    message = error("evaluate", folder, "--test-file", rows)
    assert ("has no tokenizer, and that of somebody/base, the model it was made from, cannot be read either (it needs "
            "two more Python packages: pip install --upgrade sentencepiece protobuf).") in message
    assert "Copy the tokenizer files" not in message


# ---------------------------------------------------------------------------
# SentencePiece
# ---------------------------------------------------------------------------

def sentencepiece_model(path, **settings) -> None:
    with open(path, "wb") as file:
        pytest.importorskip("sentencepiece").SentencePieceTrainer.train(
            sentence_iterator=iter([" ".join(tiny_models.WORDS)] * 20), model_writer=file, vocab_size=60,
            hard_vocab_limit=False, minloglevel=2, **settings)


def test_vocabularies_of_sentencepiece(tmp_path, rows):
    """MergeSE could not read those of PLBART and DeBERTa v3, because it did not install the package for it. The order
    counts: transformers 4 cannot open the second one after some ways to look into the first."""
    numbers = {"bos_id": 0, "pad_id": 1, "eos_id": 2, "unk_id": 3}
    names = {"bos_piece": "[CLS]", "pad_piece": "[PAD]", "eos_piece": "[SEP]", "unk_piece": "[UNK]"}
    for kind, name, how in (("plbart", "sentencepiece.bpe.model", {}), ("t5", "spiece.model", numbers),
                            ("deberta-v2", "spm.model", {**numbers, **names})):
        settings = config(kind)
        settings.vocab_size, settings.num_labels = 200, 2
        torch.manual_seed(0)
        model = transformers.AutoModelForSequenceClassification.from_config(settings)
        folder = without_tokenizer(save(model, tmp_path / kind, seed=1))
        sentencepiece_model(folder / name, **how)
        ours = scores(folder, SNIPPETS)
        assert torch.allclose(ours, by_transformers(folder, SNIPPETS), atol=1e-5), kind
        assert ours.std(dim=0).min() > 1e-4, "these rows would not show a mix-up"
        assert report(tmp_path, "evaluate", folder, "--test-file", rows)["n_examples"] == 3


def test_packages_that_do_not_fit_together(tmp_path, rows, monkeypatch):
    """transformers 5 then asks for the package tiktoken, which does not help."""
    def refuse(*args, **options):
        raise ValueError("`tiktoken` is required to read a `tiktoken` file. Install it with `pip install tiktoken`.")
    folder = without_tokenizer(family(tmp_path, "t5") / "a")
    sentencepiece_model(folder / "spiece.model")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", refuse)
    assert "(the installed versions of sentencepiece and protobuf do not fit together: pip install --upgrade " in \
        error("evaluate", folder, "--test-file", rows)
