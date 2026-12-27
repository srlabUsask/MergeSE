"""Uploads: normal files of normal people must work, and what cannot work must say why at once."""
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from mergese_data import Examples
from mergese_tasks import UserError
from test_server_support import (
    CONFIG,
    finished,
    load_server,
    make_model,
    model_files,
    safetensors,
    upload,
    visitor,
    wait_until,
    zipped,
)

pytest.importorskip("flask")

MODEL = model_files(num_labels=2)
SHARDS = {"config.json": MODEL["config.json"], "model-00001-of-00002.safetensors": safetensors([("a", [2])]),
          "model-00002-of-00002.safetensors": safetensors([("b", [2])]),
          "model.safetensors.index.json": json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                                                     "b": "model-00002-of-00002.safetensors"}}).encode()}
HEAD = safetensors([("weight", [3, 3]), ("bias", [3])], {"num_labels": "3", "dropout": "0.1"})


def nothing_left(s) -> bool:
    """A refused upload leaves nothing behind."""
    folders = (s.config.INCOMING_ROOT, s.config.DATASET_UPLOADS_ROOT)
    return not any(p for f in folders for p in f.iterdir()) and \
        all(p.name.startswith("_") or p.name == ".lock" for p in s.config.UPLOADS_ROOT.iterdir())


@pytest.fixture
def s(monkeypatch, tmp_path):
    return load_server(monkeypatch, tmp_path)


@pytest.fixture
def send(s):
    """send(content) uploads a zip file as a model and returns (status, answer)."""
    client = s.app.app.test_client()

    def send(content, name="model.zip", path="/api/uploads", **form):
        answer = upload(client, path, content, name, **form)
        return answer.status_code, answer.get_json()
    return send


# ---- models ------------------------------------------------------------------

LEFTOVERS = {"training_args.bin": b"\x80\x04", "optimizer.pt": b"\x80", "scheduler.pt": b"\x80", "rng_state.pth": b"\x80",
             "trainer_state.json": b"{}", "runs/events.out.tfevents.1": b"x", "pytorch_model.bin": b"\x80", "README.md": b"hi",
             "checkpoint-500/config.json": b"{}", "checkpoint-500/model.safetensors": b"half", "checkpoint-500/optimizer.pt": b"\x80"}


def _packed(method, files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", method) as z:
        for name, content in files.items():
            z.writestr(name, content)
    return out.getvalue()


@pytest.mark.parametrize("content, ignored", [
    (zipped(MODEL), []),
    (zipped(MODEL, "clone_a/"), []),
    (zipped(MODEL, "home/me/clone_a/"), []),
    (zipped({**{f"clone_a/{n}": c for n, c in MODEL.items()}, "__MACOSX/clone_a/._config.json": b"\0", "clone_a/.DS_Store": b"\0",
             "clone_a/._model.safetensors": b"\0"}),
     ["__MACOSX/clone_a/._config.json", "clone_a/.DS_Store", "clone_a/._model.safetensors"]),
    (zipped({**MODEL, **LEFTOVERS}, "out/"), sorted(f"out/{n}" for n in LEFTOVERS)),
    (zipped({**MODEL, "training_args.bin": b"\x80"}, "./"), ["./training_args.bin"]),
    (zipped({**MODEL, "x" * 300 + "_config.json": b"{}", "tokenizer\x01.json": b"{}"}), ["x" * 300 + "_config.json", "tokenizer\x01.json"]),
    (_packed(zipfile.ZIP_DEFLATED, {**MODEL, "optimizer.pt": b"\0" * 3_000_000}), ["optimizer.pt"]),
], ids=["plain", "one folder", "three folders", "from a Mac", "output of a Trainer", "names that start with ./", "names that no disk takes",
        "leftover full of zeros"])
def test_usual_zip_files(s, send, content, ignored):
    status, answer = send(content)
    assert status == 200, answer
    assert set(answer) == {"token", "ref", "label", "size", "files", "ignored", "model"}
    assert answer["files"] == sorted(MODEL) and answer["ignored"] == sorted(ignored)
    folder = s.config.UPLOADS_ROOT / answer["token"]
    assert {p.name for p in folder.iterdir()} == {*MODEL, ".label"}, "only what a job needs is kept"
    assert (folder / "model.safetensors").read_bytes() == MODEL["model.safetensors"]
    assert answer["model"] == {**{k: CONFIG[k] for k in ("model_type", "hidden_size", "num_hidden_layers", "vocab_size")},
                               "num_labels": 2, "label_names": None, "has_head": True, "head_kind": "inside",
                               "recorded_base": None}


@pytest.mark.parametrize("names, shown", [
    ({"1": "vulnerable ", "0": "safe"}, {"0": "safe", "1": "vulnerable"}),
    ({"0": "79", "1": "89"}, {"0": "79", "1": "89"}),
    ({"0": "1", "1": "0"}, {"0": "1", "1": "0"}),
    ({"0": "0", "1": "1"}, None),
    ({"0": "0.0", "1": "1.0"}, None),
    ({"0": "LABEL_0", "1": "LABEL_1"}, None),
    ({"0": "safe", "1": "vulnerable", "2": "unknown"}, None),
    ({"no": "safe", "yes": "vulnerable"}, None),
    ({"0": "safe", "1": "x" * 5000}, {"0": "safe", "1": "x" * 80}),
    (["safe", "vulnerable"], None),
], ids=["two names", "numbers", "in another order", "their own numbers", "the same with a point", "none", "of another classifier",
        "not numbered", "very long", "a list"])
def test_what_a_model_calls_its_classes(send, names, shown):
    config = json.dumps({**CONFIG, "id2label": names}).encode()
    status, answer = send(zipped({**MODEL, "config.json": config}))
    assert status == 200 and answer["model"]["label_names"] == shown and answer["model"]["num_labels"] == 2, answer


def test_other_layouts(s, send):
    status, answer = send(zipped(SHARDS))
    assert status == 200 and answer["files"] == sorted(SHARDS)
    assert answer["model"]["has_head"] is False and answer["model"]["head_kind"] is None
    status, answer = send(zipped({**model_files(), "classifier_head.safetensors": HEAD}))
    assert status == 200 and "classifier_head.safetensors" in answer["files"]
    assert [answer["model"][k] for k in ("has_head", "num_labels", "head_kind")] == [True, 3, "separate"]
    # With a converted classifier next to it, the old file is just a leftover.
    status, answer = send(zipped({**model_files(), "classifier_head.safetensors": HEAD, "classifier_head.bin": b"\x80"}))
    assert status == 200 and answer["ignored"] == ["classifier_head.bin"]
    # The files of a folder, picked one by one, with or without the folder's name.
    client = s.app.app.test_client()
    for before, label in (("", "Uploaded model"), ("my_model/", "my_model"), ("C:\\new\\one\\", "one")):
        files = [(io.BytesIO(content), before + name) for name, content in {**MODEL, "training_args.bin": b"\x80"}.items()]
        answer = client.post("/api/uploads", data={"files": files}, content_type="multipart/form-data").get_json()
        assert answer["files"] == sorted(MODEL) and answer["label"] == label, answer
        assert answer["ignored"] == [before.replace("\\", "/") + "training_args.bin"]


@pytest.mark.parametrize("sent, name", [
    (r'filename="my_model\config.json"', "my_model/config.json"), (r'filename="C:\Users\new\模型\config.json"', "C:/Users/new/模型/config.json"),
    (r'filename="my_model\\config.json"', "my_model/config.json"), (r'filename="the \"best\" one\\config.json"', 'the "best" one/config.json'),
    ('filename="größe/100% %22best%22.json"', 'größe/100% "best".json'), ("filename=config.json", "config.json"),
    ("filename*=UTF-8''gr%C3%B6%C3%9Fe%5Cconfig.json", "größe/config.json"),
    # aiohttp
    ('filename="my_model%2Fcheckpoint-500%2Fconfig.json"', "my_model/checkpoint-500/config.json"),
    ('filename="C%3A%5Cnew%5Cconfig.json"', "C:/new/config.json"), ('filename="my%20pairs%20%28%C3%A9%29.csv"', "my pairs (é).csv"),
    ('filename="100%25.csv"', "100%.csv"), ('filename="100%.csv"', "100%.csv"), ('filename="a%2Fb c.csv"', "a%2Fb c.csv"),
    ('filename="ä%2Fb.csv"', "ä%2Fb.csv"),
])
def test_names_as_programs_send_them(s, sent, name):
    """requests on Windows sends one backslash, httpx two. The first kind got lost, and nobody found config.json. aiohttp writes
    every sign but letters and digits as %XX, also the slash between two folders, so config.json was missing there, too."""
    body = f'--xyz\r\nContent-Disposition: form-data; name="files"; {sent}\r\n\r\n{{}}\r\n--xyz--\r\n'.encode()
    with s.app.app.test_request_context(method="POST", data=body, content_type="multipart/form-data; boundary=xyz") as context:
        assert s.uploads._path(context.request.files["files"]) == name


def test_a_zero_byte_in_the_name_of_a_file(s):
    """No browser sends one, but a program can."""
    parts = [(f"m/{name}", content) for name, content in {**MODEL, "tokenizer\0.json": b"{}"}.items()]
    body = b"".join(b'--xyz\r\nContent-Disposition: form-data; name="files"; filename="' + name.encode() + b'"\r\n\r\n' + content + b"\r\n"
                    for name, content in parts) + b"--xyz--\r\n"
    answer = s.app.app.test_client().post("/api/uploads", data=body, content_type="multipart/form-data; boundary=xyz")
    assert answer.status_code == 200 and answer.get_json()["ignored"] == ["m/tokenizer\0.json"], answer.get_data(as_text=True)


def test_all_files_that_the_command_line_tool_reads(s, send):
    """The vocabularies end in .model like pickles of other programs do, but hold plain data."""
    known = {"classifier_head.safetensors": HEAD, "merge_report.json": b"{}", "best_metrics.json": b"{}",
             "clone_detection_config.json": b"{}", "sentencepiece.bpe.model": b"\n\x0e", "spiece.model": b"\n\x0e",
             "tokenizer.model": b"\n\x0e", "bpe.codes": b"a b 1\n", "vocab.txt": b"a\n", "merges.txt": b"a b\n"}
    status, answer = send(zipped({**model_files(), **known, "word2vec.model": b"\x80\x04"}))
    assert status == 200, answer
    assert set(known) < set(answer["files"]) and answer["ignored"] == ["word2vec.model"]


BASE = "microsoft/codebert-base"


@pytest.mark.parametrize("named, base", [
    ({"merge_report": BASE}, BASE), ({"best_metrics": BASE}, BASE), ({"clone_detection_config": BASE}, BASE), ({"config": BASE}, BASE),
    # What was written on purpose counts more than what transformers leaves in config.json.
    ({"merge_report": BASE, "best_metrics": "a/b", "config": "c/d"}, BASE), ({"best_metrics": BASE, "config": "c/d"}, BASE),
    # Folders of a training, which look like names on the Hub.
    ({"config": "checkpoints/best"}, None), ({"config": "org/checkpoint-500"}, None), ({"config": "/home/me/model"}, None),
    ({"config": "../a/b"}, None), ({"config": "a\0b/c"}, None), ({"config": [BASE]}, None), ({"best_metrics": {"a": 1}}, None),
    ({"config": "x" * 5000}, None), ({"config": "a/" + "x" * 300}, None), ({"best_metrics": "x" * 5000}, None),
], ids=lambda value: "+".join(value) if isinstance(value, dict) else str(value))
def test_the_base_that_a_model_names(s, send, named, base):
    files = model_files(**({"_name_or_path": named["config"]} if "config" in named else {}))
    for file, key in (("merge_report", "base"), ("best_metrics", "model_name"), ("clone_detection_config", "model_name")):
        if file in named:
            files[f"{file}.json"] = json.dumps({key: named[file]}).encode()
    status, answer = send(zipped(files))
    assert status == 200 and answer["model"]["recorded_base"] == base, answer
    assert s.app.app.test_client().get("/api/library").status_code == 200


@pytest.mark.parametrize("notes", [json.dumps({"model_name": BASE, "log": [0.5] * 1_000_000}), "[" * 200_000], ids=["large", "nested"])
def test_notes_that_are_no_notes(send, notes):
    """Reading them took 200 MB of the server's memory for each MB, or ended in an error."""
    status, answer = send(zipped({**model_files(), "best_metrics.json": notes.encode()}))
    assert status == 200 and answer["model"]["recorded_base"] is None, answer


def test_names(s, send):
    label = "My clone_a (v1.0) – größe"
    assert send(zipped(MODEL), label=label)[1]["label"] == label
    assert send(zipped(MODEL), "codebert_devign.zip")[1]["label"] == "codebert_devign"
    assert send(zipped(MODEL), "模型.zip")[1]["label"] == "模型"
    # Two folders called checkpoint-best-f1 were two rows with one name in the table of scores.
    assert [send(zipped(MODEL), name)[1]["label"] for name in ("codebert_devign.zip", "x.zip")] == ["codebert_devign 2", "x"]
    assert send(zipped(MODEL), label="codebert_devign")[1]["label"] == "codebert_devign 3"
    long = [send(zipped(MODEL), label="y" * 80)[1]["label"] for _ in range(2)]
    assert long == ["y" * 80, "y" * 78 + " 2"], "never longer than a name may be"
    # One line, not endless, and no characters that could forge a line in a log.
    assert send(zipped(MODEL), label="a\r\nERROR forged\x1b[31m\u202e" + "x" * 200)[1]["label"].startswith("a ERROR forged [31m xxx")
    library = s.app.app.test_client().get("/api/library").get_json()["uploads"]
    assert {label, "codebert_devign", "模型"} < {u["label"] for u in library}
    assert all(u["expires_at"] - u["mtime"] == 48 * 3600 and u["model"] for u in library)


def _with(**changes):
    return zipped({**MODEL, **{name.replace("__", "."): content for name, content in changes.items()}})


def _locked():
    """zipfile cannot write encrypted files, but it can be told that a file is one."""
    content = bytearray(zipped(MODEL))
    for sign, place in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        at = content.find(sign)
        while at >= 0:
            content[at + place] |= 1
            at = content.find(sign, at + 1)
    return bytes(content)


def _deflate64():
    content = bytearray(zipped(MODEL))
    for sign, place in ((b"PK\x03\x04", 8), (b"PK\x01\x02", 10)):
        at = content.find(sign)
        while at >= 0:
            content[at + place:at + place + 2] = struct.pack("<H", 9)
            at = content.find(sign, at + 1)
    return bytes(content)


def _with_hole(content, start, length=30):
    return content[:start] + content[start + length:]


def _with_header(**tensor):
    header = json.dumps({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4], **tensor}}).encode()
    return _with(model__safetensors=struct.pack("<Q", len(header)) + header + b"\0" * 4)


def _index(*names):
    return json.dumps({"weight_map": {f"part {n}": name for n, name in enumerate(names)}}).encode()


HALF = MODEL["model.safetensors"][:-5]
NOISE = b"".join(hashlib.sha256(bytes([n])).digest() for n in range(100))       # does not get smaller in a zip file


@pytest.mark.parametrize("content, words", [
    (_with(config__json=b"not json"), ["config.json is damaged"]),
    (_with(config__json=b"[]"), ["config.json is damaged"]),
    (_with(config__json=b"{}"), ["model_type"]),
    (_with(model__safetensors=b"x"), ["model.safetensors is not a complete safetensors file"]),
    (_with(model__safetensors=HALF), ["model.safetensors is incomplete", "cut off"]),
    (_with(model__safetensors=MODEL["model.safetensors"] + b"12345"), ["model.safetensors is damaged"]),
    (_with(model__safetensors=struct.pack("<Q", 2) + b"{}"), ["holds no weights"]),
    (_with(model__safetensors=struct.pack("<Q", 9) + b'{"a": [1]' + b"x" * 9), ["table of contents"]),
    (_with_header(data_offsets=[]), ["table of contents"]),
    (_with_header(data_offsets=""), ["table of contents"]),
    (_with_header(data_offsets=[0, 4.0]), ["table of contents"]),
    (_with_header(shape=[-1]), ["table of contents"]),
    (_with(model__safetensors=b"version https://git-lfs.github.com/spec/v1\noid sha256:1\nsize 5\n"), ["Git LFS", "git lfs pull"]),
    (zipped({"config.json": MODEL["config.json"], "tokenizer.json": b"{}"}), ["weights are missing", "save_pretrained"]),
    (zipped({"model.safetensors": MODEL["model.safetensors"]}), ["no config.json"]),
    (zipped({"adapter_config.json": b"{}", "adapter_model.safetensors": b"x"}), ["LoRA", "merge_and_unload"]),
    (zipped({"config.json": MODEL["config.json"], "adapter_config.json": b"{}", "adapter_model.safetensors": b"x"}), ["LoRA", "merge_and_unload"]),
    (zipped({"config.json": MODEL["config.json"], "tf_model.h5": b"x"}), ["TensorFlow"]),
    (zipped({n: c for n, c in SHARDS.items() if "00002-of" not in n}), ["incomplete", "model-00002-of-00002.safetensors"]),
    (zipped({**SHARDS, "model.safetensors.index.json": _index("model-" + "x" * 300 + ".safetensors")}), ["incomplete", "also names model-xxx"]),
    (zipped({**SHARDS, "model.safetensors.index.json": _index("\0")}), ["incomplete"]),
    (zipped({n: c for n, c in SHARDS.items() if "index" not in n}), ["model.safetensors.index.json"]),
    (zipped({**SHARDS, "model.safetensors.index.json": b"{}"}), ["model.safetensors.index.json is damaged"]),
    (zipped({"config.json": MODEL["config.json"], "pytorch_model.bin": b"\x80\x04"}), ["pickle", "torch.load", "save_file"]),
    (zipped({**model_files(), "classifier_head.bin": b"\x80\x04"}), ["pickle", "mergese export <folder> --format huggingface"]),
    (zipped({**{f"a/{n}": c for n, c in MODEL.items()}, **{f"b/{n}": c for n, c in MODEL.items()}}), ["2 models", "one model at a time"]),
    (zipped({"inner.zip": zipped(MODEL)}), ["inner.zip", "Unpack it"]),
    (zipped({}), ["empty"]),
    (b"", ["malformed zip"]),
    (zipped(MODEL)[:-100], ["malformed zip"]),
    (_with_hole(zipped(MODEL), 100), ["malformed zip"]),
    *[(_with_hole(_packed(method, {**MODEL, "tokenizer.json": NOISE}), -900), ["malformed zip"])
      for method in (zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA)],
    (_locked(), ["password"]),
    (_deflate64(), ["compress"]),
    (_packed(zipfile.ZIP_DEFLATED, {**MODEL, "vocab.txt": b"0" * 50_000_000}), ["compression ratio", "vocab.txt"]),
    (zipped({**MODEL, "../../evil.txt": b"x"}), ["escape"]),
    (zipped({**MODEL, "a/../../../evil.txt": b"x"}), ["escape"]),
    (zipped({**MODEL, "..\\..\\evil.txt": b"x"}), ["escape"]),
], ids=lambda v: v[0] if isinstance(v, list) else "")
def test_refused_at_once_with_a_reason(s, send, tmp_path, content, words):
    status, answer = send(content)
    text = f"{answer.get('error')} {answer.get('hint', '')}"
    assert status == 400, answer
    assert all(word in text for word in words), text
    assert nothing_left(s) and not list(tmp_path.rglob("evil*"))


def test_links_in_a_zip_are_not_followed(s, send, tmp_path):
    (tmp_path / "secret").write_text("secret")
    link = zipfile.ZipInfo("config.json")
    link.external_attr = 0o120777 << 16
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr(link, str(tmp_path / "secret"))
        z.writestr("model.safetensors", MODEL["model.safetensors"])
    status, answer = send(out.getvalue())
    assert status == 400 and "is a link" in answer["error"] and nothing_left(s)


def test_the_same_name_twice(s, send):
    """Scripts that send the files of a folder one by one often say only their names, not their folders. The last file of each
    name won, so an earlier state of the model could take the place of the final one, without a word."""
    client = s.app.app.test_client()
    final, earlier = MODEL, {**MODEL, "model.safetensors": MODEL["model.safetensors"][:-1] + b"\1"}

    def send_files(*files):
        answer = client.post("/api/uploads", data={"files": [(io.BytesIO(content), name) for name, content in files]},
                             content_type="multipart/form-data")
        return answer.status_code, answer.get_json()
    status, answer = send_files(*final.items(), *earlier.items())
    assert status == 400 and answer["error"].startswith("This upload holds ") and " twice" in answer["error"] and nothing_left(s)
    assert "zip file" in answer["hint"] and "path" in answer["hint"]
    # With their folders it is clear. And what is not kept may come as often as it likes.
    status, answer = send_files(*((f"out/{n}", c) for n, c in final.items()), *((f"out/last/{n}", c) for n, c in earlier.items()),
                                ("out/README.md", b"1"), ("out/README.md", b"2"))
    assert status == 200 and answer["ignored"] == ["out/README.md", *sorted(f"out/last/{n}" for n in MODEL)]
    assert (s.config.UPLOADS_ROOT / answer["token"] / "model.safetensors").read_bytes() == final["model.safetensors"]
    shutil.rmtree(s.config.UPLOADS_ROOT / answer["token"])

    # A zip file can hold a file twice as well: programs add new versions at its end.
    out = io.BytesIO()
    with warnings.catch_warnings(), zipfile.ZipFile(out, "w") as z:
        warnings.simplefilter("ignore")
        for name, content in [*final.items(), ("./model.safetensors", earlier["model.safetensors"])]:
            z.writestr(name, content)
    status, answer = send(out.getvalue())
    assert status == 400 and "holds model.safetensors twice" in answer["error"] and nothing_left(s)


def test_as_many_files_as_allowed(s):
    """The name of the upload counted as a file, too."""
    client = s.app.app.test_client()

    def send_files(count):
        files = [*MODEL.items(), *((f"notes-{n}.txt", b"x") for n in range(count - len(MODEL)))]
        return client.post("/api/uploads", data={"files": [(io.BytesIO(c), n) for n, c in files], "label": "Mine"},
                           content_type="multipart/form-data")
    assert send_files(200).get_json().get("label") == "Mine"
    answer = send_files(201)
    assert answer.status_code == 413 and "200 files" in answer.get_json()["error"]


def test_one_file_or_none(s, send):
    status, answer = send(MODEL["model.safetensors"], "model.safetensors")
    assert status == 400 and "One file alone" in answer["error"]
    answer = s.app.app.test_client().post("/api/uploads", data={"label": "x"}, content_type="multipart/form-data")
    assert answer.status_code == 400 and answer.get_json()["field"] == "file"


def test_visitors_have_a_limited_share(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=1, MERGESE_MAX_VISITOR_BYTES=3000)
    client, me = visitor(s)
    answers = [upload(client, "/api/uploads", zipped(MODEL), "m.zip", headers=me) for _ in range(12)]
    assert answers[0].status_code == 200 and answers[-1].status_code == 413
    assert "exceed the limit" in answers[-1].get_json()["error"]
    _, other = visitor(s)
    assert upload(client, "/api/uploads", zipped(MODEL), "m.zip", headers=other).status_code == 200


LARGE = zipped({**MODEL, "tokenizer.json": b'"' + b"x" * 400_000 + b'"'})


def test_the_results_of_jobs_count_as_well(monkeypatch, tmp_path):
    """Only uploads were ever refused. So one visitor could fill the disk with merges, and then nobody could do anything."""
    make_model(tmp_path / "ckpts" / "small", num_labels=2)
    (tmp_path / "ckpts" / "small" / "optimizer.pt").write_bytes(bytes(10 ** 6))        # nobody copies this
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=1, MERGESE_MAX_VISITOR_BYTES=10 ** 6,
                    MERGESE_CHECKPOINTS=tmp_path / "ckpts")
    client, me = visitor(s)
    mine = upload(client, "/api/uploads", LARGE, "slow.zip", headers=me).get_json()["ref"]

    def ask(kind, **body):
        answer = client.post(f"/api/{kind}", json=body, headers=me)
        return answer.status_code, answer.get_json()
    merge = {"models": [mine, "server://small"], "base": "server://small"}
    status, first = ask("merge", **merge)
    assert status == 202, "0.4 MB for the model and as much for the result"
    for kind, body in (("merge", merge), ("export", {"model": mine})):
        status, answer = ask(kind, **body)
        assert status == 413 and answer["error"] == (
            "Your files on this server take up 0.8 MB, including uploads and jobs that have not finished. "
            "With the result of this job, about 0.4 MB, they would exceed the limit of 1 MB."), answer
        assert "Delete" in answer["hint"]
    assert upload(client, "/api/uploads", LARGE, "m.zip", headers=me).status_code == 413, "what a running job will write counts, too"
    # The result of these is a few lines of text, and so is one of small models.
    status, second = ask("evaluate", model="server://small", dataset_ref="bundled://clcdsa")
    assert status == 202
    client.post(f"/api/jobs/{first['job_id']}/cancel", headers=me)
    finished(client, second["job_id"], me)
    assert ask("export", model="server://small")[0] == 202
    status, third = ask("merge", **merge)
    assert status == 202, "the cancelled job left nothing"
    client.post(f"/api/jobs/{third['job_id']}/cancel", headers=me)
    # Nobody knows how large the result of these will be. Only who has room at all may start them.
    unknown = {"models": ["org/one", "org/two"], "base": "org/three"}
    status, fourth = ask("merge", **unknown)
    assert status == 202
    finished(client, fourth["job_id"], me)
    (s.config.UPLOADS_ROOT / mine[len("upload://"):] / "vocab.json").write_bytes(bytes(10 ** 6))
    status, answer = ask("merge", **unknown)
    assert status == 413 and "With the result of this job they would exceed the limit" in answer["error"]
    assert ask("inspect", **unknown)[0] == 202


def test_uploads_at_the_same_time_count_together(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=1, MERGESE_MAX_VISITOR_BYTES=10 ** 6)
    client, me = visitor(s)
    both, add = threading.Barrier(2), s.uploads.add_model

    def add_slowly(*args):
        both.wait(timeout=5)            # so that the two for which there is room really come together
        return add(*args)
    monkeypatch.setattr(s.uploads, "add_model", add_slowly)
    answers = []
    threads = [threading.Thread(target=lambda: answers.append(
        upload(s.app.app.test_client(), "/api/uploads", LARGE, "m.zip", headers=me).status_code)) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(answers) == [200, 200, 413, 413, 413]


def test_two_uploads_cannot_get_the_same_space(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=1, MERGESE_MAX_VISITOR_BYTES=10 ** 6)
    count, both = s.quota._require, threading.Barrier(2)
    monkeypatch.setattr(s.quota, "_require", lambda *args: (count(*args), time.sleep(0.3)))

    def is_there_room(size):
        try:
            with s.quota.for_an_upload("somebody", size):
                both.wait(timeout=20)
                return True
        except UserError:
            both.wait(timeout=20)
            return False
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(is_there_room, [600_000, 600_000])) == [False, True]


def test_an_upload_does_not_count_twice(monkeypatch, tmp_path):
    """Between the moment when it was in its place and the end of the request, it did."""
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=1, MERGESE_MAX_VISITOR_BYTES=10 ** 6)
    client, me = visitor(s)
    add = s.uploads.add_model

    def add_and_begin_another(files, label, upload):
        answer = add(files, label, upload)
        with s.quota.for_an_upload(upload.owner, len(LARGE)):
            return answer
    monkeypatch.setattr(s.uploads, "add_model", add_and_begin_another)
    assert upload(client, "/api/uploads", LARGE, "m.zip", headers=me).status_code == 200, "there is room for two"


def test_what_does_not_count(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=1, MERGESE_MAX_VISITOR_BYTES=10 ** 6)
    client, me = visitor(s)
    # An upload that was refused.
    for _ in range(3):
        assert upload(client, "/api/uploads", bytes(400_000), "m.zip", headers=me).status_code == 400
    # What others are sending at the same time.
    with s.quota.for_an_upload("somebody else", 900_000):
        ref = upload(client, "/api/uploads", LARGE, "slow.zip", headers=me).get_json()["ref"]
    # What a job has written already, next to what it will write.
    job = client.post("/api/export", json={"model": ref}, headers=me).get_json()["job_id"]
    wait_until(lambda: "Working" in client.get(f"/api/jobs/{job}/log", headers=me).get_data(as_text=True))
    (s.config.ARTIFACTS_ROOT / job / "tmp" / "half").write_bytes(bytes(400_000))
    assert upload(client, "/api/uploads", zipped(MODEL), "m.zip", headers=me).status_code == 200


def test_what_a_zip_file_becomes_counts(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=1, MERGESE_MAX_VISITOR_BYTES=10 ** 6)
    client, me = visitor(s)
    content = _packed(zipfile.ZIP_DEFLATED, {**MODEL, "tokenizer.json": json.dumps(os.urandom(700_000).hex()).encode()})
    assert len(content) < 10 ** 6
    answer = upload(client, "/api/uploads", content, "m.zip", headers=me)
    assert answer.status_code == 413 and "exceed the limit of 1 MB" in answer.get_json()["error"] and nothing_left(s)
    # The same for test data, and for uploads whose program does not say how long they are.
    table = b"code,label\n" + b"".join(b"%s,1\n" % os.urandom(500).hex().encode() for _ in range(1500))
    answer = upload(client, "/api/datasets", _packed(zipfile.ZIP_DEFLATED, {"t.csv": table}), "t.zip", headers=me)
    assert answer.status_code == 413 and nothing_left(s)

    def send_in_pieces(path, files):
        body = b"".join(b'--xyz\r\nContent-Disposition: form-data; name="file"; filename="%s"\r\n\r\n%s\r\n'
                        % (name.encode(), content) for name, content in files.items())
        answer = client.post(path, headers={**me, "Transfer-Encoding": "chunked"}, data=body + b"--xyz--\r\n",
                             content_type="multipart/form-data; boundary=xyz",
                             environ_overrides={"CONTENT_LENGTH": "", "wsgi.input_terminated": True})
        return answer.status_code
    assert send_in_pieces("/api/datasets", {"t.csv": table}) == 413 and nothing_left(s)
    assert send_in_pieces("/api/uploads", {**MODEL, "tokenizer.json": bytes(10 ** 6)}) == 413 and nothing_left(s)
    assert send_in_pieces("/api/datasets", {"t.csv": b"code,label\nx,1\n"}) == 200
    assert send_in_pieces("/api/uploads", MODEL) == 200


def test_a_job_that_would_fill_the_disk_is_refused(monkeypatch, tmp_path):
    """MERGESE_MIN_FREE_BYTES was only compared with the space before the job."""
    s = load_server(monkeypatch, tmp_path, MERGESE_MIN_FREE_BYTES=700_000)
    client = s.app.app.test_client()
    model = upload(client, "/api/uploads", LARGE, "slow.zip").get_json()["ref"]
    disk = SimpleNamespace(free=10 ** 6)
    monkeypatch.setattr(s.storage.shutil, "disk_usage", lambda path: disk)
    merge = {"models": [model, model], "base": model}
    for deletes, advice in ((False, "Ask the operator to make room."), (True, "Old files are deleted after a while, so try "
                                                                        "again later, or ask the operator to make room.")):
        monkeypatch.setattr(s.config, "JANITOR_ENABLED", deletes)
        answer = client.post("/api/merge", json=merge)
        assert answer.status_code == 507 and "not have enough free disk space" in answer.get_json()["error"]
        assert answer.get_json()["hint"] == advice
    assert client.post("/api/inspect", json=merge).status_code == 202
    # What another job is going to write is not free, either. A report always has room.
    disk.free = 1_300_000
    assert client.post("/api/merge", json=merge).status_code == 202
    assert client.post("/api/merge", json=merge).status_code == 507
    disk.free = 10 ** 6
    assert client.post("/api/inspect", json=merge).status_code == 202


def test_uploads_at_the_same_time_that_would_fill_the_disk(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path, MERGESE_MIN_FREE_BYTES=700_000)
    monkeypatch.setattr(s.storage.shutil, "disk_usage", lambda path: SimpleNamespace(free=2 * 10 ** 6))
    client = s.app.app.test_client()
    with s.quota.for_an_upload(None, 400_000):          # as it arrives, and unpacked: 0.8 MB
        assert upload(client, "/api/uploads", LARGE, "m.zip").status_code == 507
    assert upload(client, "/api/uploads", LARGE, "m.zip").status_code == 200


def test_jobs_do_not_count_their_models_again(monkeypatch, tmp_path):
    """While a job runs, its folder holds links to what it uses."""
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=1, MERGESE_MAX_VISITOR_BYTES=10 ** 6)
    client, me = visitor(s)
    ref = upload(client, "/api/uploads", LARGE, "slow.zip", headers=me).get_json()["ref"]
    job = client.post("/api/inspect", json={"models": [ref, ref]}, headers=me).get_json()["job_id"]
    wait_until(lambda: "Working" in client.get(f"/api/jobs/{job}/log", headers=me).get_data(as_text=True))
    assert upload(client, "/api/uploads", LARGE, "b.zip", headers=me).status_code == 200


def test_uploads_while_a_job_creates_and_deletes_files(monkeypatch, tmp_path):
    """The share of a visitor is counted while their jobs go on."""
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=1)
    client, me = visitor(s)
    ref = upload(client, "/api/uploads", zipped(MODEL), "slow.zip", headers=me).get_json()["ref"]
    job = client.post("/api/export", json={"model": ref}, headers=me).get_json()["job_id"]
    scratch, stop = s.config.ARTIFACTS_ROOT / job / "tmp", threading.Event()
    wait_until(scratch.is_dir)

    def work(n):
        while not stop.is_set():
            (scratch / f"{n}/a/b").mkdir(parents=True, exist_ok=True)
            (scratch / f"{n}/a/b/c").write_bytes(b"x")
            shutil.rmtree(scratch / str(n), ignore_errors=True)
    threads = [threading.Thread(target=work, args=(n,)) for n in range(4)]
    [t.start() for t in threads]
    try:
        answers = {upload(client, "/api/uploads", zipped(MODEL), "m.zip", headers=me).status_code for _ in range(40)}
    finally:
        stop.set()
        [t.join() for t in threads]
    assert answers == {200}


def test_the_advice_for_pickles_works(s, send, tmp_path):
    """Run the snippet that people are told to run, and upload what it makes."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    shared = torch.ones(2, 3)
    try:
        torch.save({"a": shared, "tied": shared, "b": torch.zeros(3).expand(2, 3)}, tmp_path / "pytorch_model.bin")
        torch.load(tmp_path / "pytorch_model.bin", weights_only=True)
    except Exception:
        pytest.skip("this torch does not read the old format")
    old = {"config.json": MODEL["config.json"], "pytorch_model.bin": (tmp_path / "pytorch_model.bin").read_bytes()}
    snippet = send(zipped(old))[1]["hint"].split("\n", 1)[1]
    assert len(snippet.splitlines()) == 2, "two lines can be copied; more is a program"
    done = subprocess.run([sys.executable, "-c", snippet], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    status, answer = send(zipped({**old, "model.safetensors": (tmp_path / "model.safetensors").read_bytes()}))
    assert status == 200 and answer["ignored"] == ["pytorch_model.bin"], answer


# ---- datasets ----------------------------------------------------------------

def test_what_an_older_version_left_can_still_be_used(s, table):
    """Version 0.2 kept nothing about test data but its name."""
    ref = table(b"code1,code2,label\nx,y,0\nx,x,1\n", label="My rows")[1]["ref"]
    make_model(s.config.UPLOADS_ROOT / "0123456789ab", num_labels=2)
    folder = s.config.DATASET_UPLOADS_ROOT / ref.removeprefix("dataset://")
    (folder / s.uploads.FACTS).unlink()
    client = s.app.app.test_client()
    # The two addresses are older, too. Newer programs use /api/library.
    (model,), answer = client.get("/api/uploads").get_json()["uploads"], client.get("/api/datasets").get_json()
    assert (model["ref"], model["model"]["num_labels"]) == ("upload://0123456789ab", 2)
    (data,) = answer["datasets"]
    assert (data["label"], data["rows"], data["kind"]) == ("My rows", None, None) and data["size"] > 0
    assert [d["ref"] for d in answer["bundled"]][:1] == ["bundled://bigclonebench"]
    job = client.post("/api/evaluate", json={"model": model["ref"], "dataset_ref": ref, "task": "clone_detection"})
    assert finished(client, job.get_json()["job_id"])["status"] == "done"


@pytest.fixture
def table(send):
    return lambda content, name="data.csv", **form: send(content, name, "/api/datasets", **form)


@pytest.mark.parametrize("content, rows, labels", [
    (b"code,label\nx = 1,0\ny = 2,1\n", 2, {"0": 1, "1": 1}),
    (b"\xef\xbb\xbfcode,label\r\nx,0\r\ny,1\r\n", 2, {"0": 1, "1": 1}),
    (b"Code , LABEL\nx,0\n", 1, {"0": 1}),
    (b"func,target\nx,1.0\n", 1, {"1": 1}),
    (b"code;label\nx;0\n", 1, {"0": 1}),
    (b"code\tlabel\nx\t0\n", 1, {"0": 1}),
    (b'id,label,note,code\n7,2,n,"int f() {\n  return a, b;\n}"\n', 1, {"2": 1}),
    (b"code,label\nx,0\n\n\ny,1\n", 2, {"0": 1, "1": 1}),
    (b"code,label\nx,0,,\n", 1, {"0": 1}),
    ("code,label\ngröße = 1,0\n".encode(), 1, {"0": 1}),
    (b"code,label\nx,True\ny,false\n", 2, {"0": 1, "1": 1}),
], ids=["plain", "Excel", "other case", "other names", "semicolons", "tabs", "more columns", "blank rows",
        "empty cells", "umlauts", "True and False"])
def test_usual_tables(s, table, content, rows, labels):
    status, answer = table(content, r"C:\new\my rows.csv")           # as requests sends it on Windows
    assert status == 200, answer
    assert {"token", "ref", "label", "size", "columns", "rows", "kind", "label_counts", "rows_preview"} <= set(answer)
    assert (answer["rows"], answer["kind"], answer["label_counts"], answer["label"]) == (rows, "single", labels, "my rows")
    assert answer["columns"] == ["code", "label"] and len(answer["rows_preview"]) == min(rows, 3)
    assert {row["label"].lower() for row in answer["rows_preview"]} <= {*labels, "true", "false"}, "1.0 is 1"
    # What a job reads is a clean table, whatever the upload looked like.
    stored = s.config.DATASET_UPLOADS_ROOT / answer["token"] / "data.csv"
    assert stored.read_bytes().startswith(b"code,label\n") and answer["size"] == stored.stat().st_size
    listed = s.app.app.test_client().get("/api/library").get_json()["datasets"]["uploads"][0]
    assert (listed["ref"], listed["rows"], listed["kind"], listed["label_counts"]) == (answer["ref"], rows, "single", labels)


@pytest.mark.parametrize("content, columns", [
    (b"id,label_text,label,code\n1,clone,0,x\n2,not clone,1,y\n3,clone,0,z\n", ["code", "label", "label_text"]),
    (b"code1;code2;label;LABEL_NAME\nx;y;0;clone\nx;z;1\n", ["code1", "code2", "label", "LABEL_NAME"]),
    (b"code,label\nx,TRUE\ny,False\nz,1.0\n", ["code", "label"]),
    (b'code, label\n"f(a, b);", 1\n"puts(""a,"");" ,0\n', ["code", "label"]),
], ids=["names of the classes", "a row without its name", "True and False", "spaces around quotes"])
def test_a_table_means_the_same_as_on_the_command_line(s, table, tmp_path, content, columns):
    """The names decide which class of a model a number means. They were lost here, and with them the right score."""
    status, answer = table(content)
    assert status == 200 and answer["columns"] == columns == [*answer["rows_preview"][0]], answer
    assert answer["ignored_columns"] == ["id"] * (b"id," in content)
    (tmp_path / "mine.csv").write_bytes(content)
    stored = s.config.DATASET_UPLOADS_ROOT / answer["token"] / "data.csv"
    for names in ({}, {0: "not_clone", 1: "clone"}, {0: "True", 1: "False"}, {0: "true", 1: "false", 2: "unknown"}):
        here, there = (Examples(str(path), num_labels=len(names) or 2, class_names=names)
                       for path in (stored, tmp_path / "mine.csv"))
        assert here.labels == there.labels and len(here.notes) == len(there.notes)


def test_what_test_data_calls_its_classes(s, table):
    """With these names, the page knows that rows can fit although a label is higher than the classes of a model."""
    _, answer = table(b"code,label,label_name\nx,2,\ny,1, safe\nz,2,vulnerable\nw,2,Vulnerable\n")
    assert answer["label_counts"] == {"1": 1, "2": 3} and answer["label_names"] == {"1": "safe", "2": "vulnerable"}
    listed, = s.app.app.test_client().get("/api/library").get_json()["datasets"]["uploads"]
    assert listed["label_names"] == answer["label_names"]
    many = b"".join(b"x,%d,%s\n" % (n, b"y" * 5000) for n in range(500))
    names = table(b"code,label,label_name\n" + many)[1]["label_names"]
    assert len(names) == 100 and {*names.values()} == {"y" * 80}


@pytest.mark.parametrize("rows, names", [
    (b"0,safe\n1,vulnerable\n", {"0": "safe", "1": "vulnerable"}), (b"0,safe\n1,\n", {"0": "safe"}), (b"True,clone\n", {"1": "clone"}),
    # One typo, and an evaluation does not use any of the names. The answer listed them all the same.
    (b"0,safe\n1,vulnerable\n1,vulnerable?\n", None), (b"0,0\n1,1.0\n", None), (b"1,\n", None),
])
def test_an_evaluation_uses_the_names_that_an_upload_shows(s, table, rows, names):
    _, answer = table(b"code,label,label_name\n" + b"".join(b"x," + row for row in rows.splitlines(keepends=True)))
    assert answer["label_names"] == names
    used = Examples(str(s.config.DATASET_UPLOADS_ROOT / answer["token"] / "data.csv")).class_names
    assert {str(n): name for n, name in used.items()} == (names or {})


def test_pairs_and_zipped_tables(table):
    status, answer = table(b"id2,func2,func1,label\n1,b,a,1\n")
    assert status == 200 and answer["kind"] == "pair" and answer["ignored_columns"] == ["id2"]
    assert answer["rows_preview"] == [{"code1": "a", "code2": "b", "label": "1"}]
    status, answer = table(zipped({"pairs.csv": b"code1,code2,label\na,b,1\n", "__MACOSX/._pairs.csv": b"\0"}), "pairs.zip")
    assert status == 200 and (answer["kind"], answer["label"]) == ("pair", "pairs")


def test_very_long_functions(s, table):
    """Python's csv module stops at 131,072 characters. The Devign test split has a function of 142,292."""
    code = "int f() { return 0; } " * 9091      # 200,002 characters
    status, answer = table(f'code,label\n"{code}",1\nshort,0\n'.encode())
    assert status == 200 and answer["rows"] == 2 and answer["label_counts"] == {"0": 1, "1": 1}, answer
    assert len(answer["rows_preview"][0]["code"]) <= 200 and len(json.dumps(answer)) < 2000
    assert code in (s.config.DATASET_UPLOADS_ROOT / answer["token"] / "data.csv").read_text()
    # A quote that is never closed takes in the rest of the file. That needs a limit, and a reason.
    status, answer = table(b'code,label\na,0\n"b,1\n' + b"c,0\n" * 400_000)
    assert status == 400 and "after row 2" in answer["error"] and "never closed" in answer["hint"]


def test_what_is_kept_about_a_dataset_is_small(s, table):
    """The library reads it for every dataset, each time the page is opened."""
    status, answer = table(("code,label," + ",".join(f"column {n}" for n in range(50_000)) + "\nx,1\n").encode())
    assert status == 200 and len(answer["ignored_columns"]) == 50_000
    assert (s.config.DATASET_UPLOADS_ROOT / answer["token"] / ".facts.json").stat().st_size < 1000


def test_a_table_in_a_zip_file_needs_space_twice(s, table, monkeypatch):
    asked, rows = [], b"code,label\n" + b"".join(b"%s,1\n" % hashlib.sha256(b"%d" % n).hexdigest().encode() for n in range(1000))
    monkeypatch.setattr(s.hub, "require_space", lambda where, needed: asked.append(needed))
    assert table(_packed(zipfile.ZIP_DEFLATED, {"rows.csv": rows}), "rows.zip")[0] == 200
    assert asked[1:] == [len(rows)] * 2, "for the file as it was packed, and for the clean copy"


def test_a_zero_byte_in_the_code(s, table):
    """Some functions in public datasets hold one. Python 3.10 cannot read them, and they mean nothing."""
    status, answer = table(b"code,label\n" + b"int f() { return 1; },0\n" * 4000 + b"int g() {\0 return 2; },1\n")
    assert status == 200 and answer["label_counts"] == {"0": 4000, "1": 1}, answer
    assert (s.config.DATASET_UPLOADS_ROOT / answer["token"] / "data.csv").read_bytes().endswith(b"int g() { return 2; },1\n")


@pytest.mark.parametrize("content, words", [
    (b"code,label\nx,0\ny,vulnerable\n", ["row 3", '"vulnerable"', "whole numbers"]),
    (b"code,label\nx,0\ny,\n", ["row 3 is empty"]),
    (b"code,label\nx,1\nx,-1\n", ["row 3", '"-1"', "leave these rows out", "write 0 instead of -1", "start at 0"]),
    (b"code,label\nx,0.5\n", ["row 2", '"0.5"']),
    (b"code,label\nx,nan\n", ["row 2"]),
    (b"code,label\nx,1e300\n", ["row 2", '"1e300"', "not a class number"]),
    (b"code,label\n\"a\nb\",0\n\ny,bad\n", ["row 4"]),
    (b"code,label\nx,0\nint a, b;,1\n", ["Row 3 has 3 cells", "code that contains commas", "inside of it twice"]),
    (b"code;label\nx;0\nint a; int b;1\n", ["Row 3 has 3 cells", "code that contains semicolons"]),
    (b"code,label\nx,0\nonly code\n", ['Row 3 ends before the column "label". Fill in']),
    (b'code,label\nx,0\n  "f(\n)",1\n', ['before the column "label". If its first double quote', "remove the spaces"]),
    (b'code,label\nx,0\n"puts("hello");",1\n', ["in row 3 (the header is row 1), a double", "inside of it twice"]),
    (b"code\nx\n", ["no column called label", "code"]),
    (b"code,label,label\nx,0,1\n", ["more than one column called label", "rename or delete"]),
    (b"a,b,c\n1,2,3\n", ["code1,code2,label", "a, b, c"]),
    (b"code,label\n", ["no rows"]),
    (b"", ["empty"]),
    (b" \n \n", ["empty"]),
    (b"PK\x03\x04" + b"x" * 50, ["malformed zip"]),
    (zipped({"[Content_Types].xml": b"", "xl/workbook.xml": b""}), ["This is an Excel workbook", "CSV UTF-8"]),
    (zipped({"mimetype": b"", "content.xml": b""}), ["This is a LibreOffice document", "Text CSV"]),
    (zipped({"[Content_Types].xml": b"", "word/document.xml": b""}), ["no CSV file in this zip file"]),
    (zipped({"a.csv": b"", "b.csv": b""}), ["2 CSV files"]),
    (zipped({"notes.txt": b"x"}), ["no CSV file"]),
    (b"\xd0\xcf\x11\xe0" + b"\0" * 50, ["Excel workbook"]),
    (zipped({"a.csv": zipped({"b.csv": b"code,label\nx,1\n"})}), ["is a zip file"]),
    (b'{"func": "f()", "target": 1}\n{"func": "g()", "target": 0}\n', ["is a JSON Lines file, not a CSV file", "pandas"]),
    (b"\xff\xfec\0o\0", ["UTF-16"]),
    (b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR", ["not a text file"]),
    ("code,label\nx,0\ngröße,1\n".encode("latin-1"), ["not saved as UTF-8", "row 3"]),
    (b"code,label\n" + b"".join(b"x,%d\n" % n for n in range(1100)), ["more than 1,000 different values"]),
], ids=lambda v: v[0] if isinstance(v, list) else "")
def test_tables_that_cannot_work(s, table, content, words):
    status, answer = table(content)
    text = f"{answer.get('error')} {answer.get('hint', '')}"
    assert status == 400, answer
    assert all(word in text for word in words), text
    assert nothing_left(s)


def test_as_many_classes_as_allowed(s, table):
    status, answer = table(b"code,label\n" + b"".join(b"x,%d\n" % n for n in range(s.csvdata.MAX_CLASSES)))
    assert status == 200 and len(answer["label_counts"]) == 1000, answer


def test_labels_of_the_sample_data(s):
    """The page shows rows and kind for every dataset."""
    for entry in s.app.app.test_client().get("/api/library").get_json()["datasets"]["bundled"]:
        assert {"ref", "name", "label", "size", "rows", "kind", "task", "language", "description"} <= set(entry)
        assert entry["rows"] == 200 and entry["kind"] == "pair" and entry["size"] > 1000
        assert "path" not in entry
