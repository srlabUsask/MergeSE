"""Models and datasets from the Hugging Face Hub, with stand-ins for it or its libraries. Nothing here goes online."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

import mergese_data
from mergese_tasks import lacking
from test_server_support import (
    closed,
    finished,
    load_server,
    make_model,
    model_files,
    no_answer,
    told_to_the_operator,
    upload,
    wait_until,
    watch,
    zipped,
)

pytest.importorskip("flask")

GB = 1024 ** 3


FIRST, SECOND = "1" * 40, "2" * 40          # versions of a model


def program(monkeypatch, tmp_path, **settings):
    """The download program of a fresh server, in this process. As in a job, all that it leaves is in one folder."""
    load_server(monkeypatch, tmp_path, **settings)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    from server import fetch
    return fetch


@pytest.fixture
def fetch(monkeypatch, tmp_path):
    return program(monkeypatch, tmp_path)


@pytest.fixture
def for_visitors(monkeypatch, tmp_path):
    """With sign-in, it does not use the login of the operator."""
    return program(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=1)


def ask(fetch, *wanted, kept=False):
    """What the program answers."""
    answers = fetch.config.ARTIFACTS_ROOT / "answers.json"
    assert fetch.main([{"kept": kept, **item} for item in wanted], answers) == 0
    return json.loads(answers.read_text())


# ---- models ------------------------------------------------------------------

@pytest.fixture
def hub_with(monkeypatch):
    """hub_with({"config.json": 100, ...}) replaces the Hub's library by one that knows any name, always with these files.
    What the answer holds can be changed: .files, .version, .gated, .private, .broken (files that do not arrive) and .errors
    ({name: what happens when somebody asks about it})."""
    def install(files, error=None):
        hub = types.SimpleNamespace(files=files, version=FIRST, gated=False, private=False, broken=(), errors={}, downloads=[])

        class Api:
            def model_info(self, hub_id, files_metadata=False, token=None, timeout=None):
                assert timeout, "a Hub that does not answer must not hold up a job for long"
                if error or hub_id in hub.errors:
                    raise error or hub.errors[hub_id]
                return types.SimpleNamespace(sha=hub.version, gated=hub.gated, private=hub.private, siblings=[
                    types.SimpleNamespace(rfilename=n, size=s) for n, s in hub.files.items()])

            dataset_info = model_info

        def snapshot_download(hub_id, revision, allow_patterns, token):
            hub.downloads.append(sorted(allow_patterns))
            folder = sys.modules["server.hub"].snapshot(hub_id, revision)
            folder.mkdir(parents=True, exist_ok=True)
            for name in set(allow_patterns) - set(hub.broken):
                (folder / name).write_text("x")

        module = types.ModuleType("huggingface_hub")
        module.HfApi, module.errors = Api, types.SimpleNamespace(HfHubHTTPError=type("HfHubHTTPError", (OSError,), {}))
        module.snapshot_download = snapshot_download
        monkeypatch.setitem(sys.modules, "huggingface_hub", module)
        return hub
    return install


TOKENIZER = {"tokenizer.json": 9, "vocab.json": 9, "merges.txt": 9, "special_tokens_map.json": 9, "tokenizer_config.json": 9,
             "spiece.model": 9}
MODEL = {"config.json": 9, **TOKENIZER, "model.safetensors": 99}
OTHERS = {"flax_model.msgpack": 99, "tf_model.h5": 99, "rust_model.ot": 99, "onnx/model.onnx": 99, ".gitattributes": 1,
          "README.md": 1, "coreml/model.mlpackage": 99, "training_args.bin": 9, "optimizer.pt": 99, "modeling_custom.py": 1}


@pytest.mark.parametrize("files, wanted", [
    ({"model.safetensors": 99, "pytorch_model.bin": 99}, ["model.safetensors"]),
    ({"pytorch_model.bin": 99}, ["pytorch_model.bin"]),
    ({"model.safetensors.index.json": 9, "model-00001-of-00002.safetensors": 9, "model-00002-of-00002.safetensors": 9,
      "pytorch_model-00001-of-00001.bin": 9, "pytorch_model.bin.index.json": 9},
     ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json"]),
], ids=["safetensors first", "old format", "shards"])
def test_only_what_a_job_needs_is_downloaded(fetch, hub_with, files, wanted):
    """The Hub often holds the same weights three or four times, in formats that nobody here reads."""
    hub = hub_with({"config.json": 9, **TOKENIZER, **files, **OTHERS})
    answers = ask(fetch, {"model": "org/model"})
    assert hub.downloads == [sorted([*wanted, "config.json", *TOKENIZER])]
    assert answers == [{"version": FIRST, "public": True, "path": str(fetch.hub.snapshot("org/model", FIRST)), "notes": []}]
    assert ask(fetch, {"model": "org/model"}) == answers and len(hub.downloads) == 1, "it is here by now"


def test_a_model_is_complete_when_all_of_its_files_are_here(fetch, hub_with, capsys):
    """Its config and weights were enough. If a small file of the tokenizer could not be downloaded, the model read code in
    another way from then on, and its scores were wrong without a word."""
    hub = hub_with(MODEL)
    hub.broken = ["tokenizer_config.json"]
    [answer] = ask(fetch, {"model": "org/model"})
    assert answer == {"problem": "org/model could not be downloaded completely. Try again in a few minutes.", "use_kept": False,
                      "for_operator": False}
    hub.broken = []
    assert "problem" not in ask(fetch, {"model": "org/model"})[0]
    assert hub.downloads[1:] == [["tokenizer_config.json"]], "only what was missing"
    assert "Downloading org/model (1 file, 0 MB)" in capsys.readouterr().out


def test_a_new_version_is_downloaded(fetch, hub_with):
    hub = hub_with(MODEL)
    ask(fetch, {"model": "org/model"})
    hub.version = SECOND
    [answer] = ask(fetch, {"model": "org/model"})
    assert answer["version"] == SECOND and answer["path"].endswith(SECOND) and hub.downloads == [sorted(MODEL)] * 2


def test_progress_counts_what_arrives(fetch, hub_with, capsys, monkeypatch):
    """What lay in the cache before counted, too: an older version, or what a stopped download had left."""
    hub_with({**MODEL, "model.safetensors": 5_000_000})
    blobs = fetch.hub._folder("org/model") / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "old").write_bytes(b"x" * 3_000_000)
    download = sys.modules["huggingface_hub"].snapshot_download

    def slow(*args, **options):
        (blobs / "new").write_bytes(b"x" * 1_000_000)
        time.sleep(1.2)
        download(*args, **options)
    monkeypatch.setattr(sys.modules["huggingface_hub"], "snapshot_download", slow)
    ask(fetch, {"model": "org/model"})
    said = [json.loads(line[len("[progress] "):]) for line in capsys.readouterr().out.splitlines() if line.startswith("[progress] ")]
    assert [(p["done"], p["total"]) for p in said] == [(0, 5), (1, 5), (5, 5)]
    assert said[0]["label"] == "Downloading org/model (MB)"


def test_a_tokenizer_comes_without_the_weights(fetch, hub_with):
    hub = hub_with({**MODEL, **OTHERS})
    assert "problem" not in ask(fetch, {"tokenizer": "org/model"})[0]
    assert hub.downloads == [sorted(["config.json", *TOKENIZER])]
    assert (fetch.hub._folder("org/model") / ".mergese").exists(), "ours, so it can be cleaned up"


def test_a_tokenizer_has_the_same_limits_as_a_model(fetch, hub_with):
    """A model that somebody uploads can name any other as its base. So the files of that one can be anything, too."""
    hub = hub_with({"config.json": 9, "tokenizer.json": 10 ** 12})
    [answer] = ask(fetch, {"tokenizer": "org/model"})
    assert "org/model is too large" in answer["problem"] and hub.downloads == [] and not fetch.hub._folder("org/model").exists()


@pytest.mark.parametrize("files, words", [
    ({"config.json": 1, "tf_model.h5": 1}, "no weights for PyTorch"),
    ({"adapter_config.json": 1, "adapter_model.safetensors": 1}, "LoRA adapter"),
    ({"config.json": 1, "adapter_config.json": 1, "adapter_model.safetensors": 1}, "LoRA adapter"),
    ({"README.md": 1}, "no config.json"),
    ({"config.json": 1, "model.safetensors": 80 * GB}, "too large: refusing to download 80.0 GB"),
])
def test_models_that_cannot_be_used(fetch, hub_with, files, words):
    hub = hub_with(files)
    said = ask(fetch, {"model": "org/model"})[0]["problem"]
    assert words in said and "org/model" in said and not hub.downloads


def test_the_largest_size_is_a_setting(monkeypatch, tmp_path, hub_with, capsys):
    """A visitor cannot make the operator download 50 GB by typing the name of such a model."""
    fetch = program(monkeypatch, tmp_path, MERGESE_HF_PREFETCH_MAX_BYTES=10 ** 8)
    hub = hub_with({"config.json": 5 * 10 ** 7, "model.safetensors": 5 * 10 ** 7 + 1})
    said = ask(fetch, {"model": "org/huge"})[0]["problem"]
    assert "org/huge is too large: refusing to download 0.1 GB" in said and not hub.downloads
    hub.files = {"config.json": 5 * 10 ** 7, "model.safetensors": 5 * 10 ** 7}
    assert "path" in ask(fetch, {"model": "org/fits"})[0]
    log = capsys.readouterr().out
    assert "Looking up org/fits on Hugging Face\nDownloading org/fits (2 files, 100 MB)" in log
    # Visitors read this log: where the server keeps the model is none of their business.
    assert str(tmp_path) not in log


def test_a_download_leaves_room_on_the_disk(fetch, hub_with, monkeypatch):
    hub = hub_with(MODEL)
    monkeypatch.setattr(fetch.storage, "has_space", lambda where, needed: False)
    [answer] = ask(fetch, {"model": "org/model"})
    assert "The server does not have enough free disk space" in answer["problem"] and not hub.downloads
    assert answer["for_operator"], "nobody else can make room"


def test_every_line_is_written_in_one_piece(fetch, hub_with, monkeypatch):
    """Several models are looked up at the same time. Each line and its end came one after the other, so most logs began
    with "Looking up org/a on Hugging FaceLooking up org/b on Hugging Face"."""
    hub_with(MODEL).errors["org/odd"] = KeyError("surprise")
    written = []
    for stream in ("stdout", "stderr"):
        monkeypatch.setattr(sys, stream, types.SimpleNamespace(write=written.append, flush=lambda: None))
    ask(fetch, {"model": "org/odd"}, {"model": "org/model"}, kept=True)
    assert all(text.endswith("\n") for text in written)
    for start in "Looking up org/odd", "Looking up org/model", "Downloading org/model", "[progress]":
        assert any(text.startswith(start) for text in written), start
    assert [text.endswith("KeyError: 'surprise'\n") for text in written if text.startswith("Traceback")] == [True]


def _error(name, text="https://huggingface.co/api/models/x said no", status=None, module="huggingface_hub.errors", base=Exception):
    kind = type(name, (base,), {"__module__": module})
    problem = kind(text)
    if status:
        problem.response = types.SimpleNamespace(status_code=status)
    return problem


@pytest.mark.parametrize("error, words, may_pass", [
    (_error("RepositoryNotFoundError", status=404), "org/model was not found on Hugging Face", False),
    (_error("GatedRepoError", status=403), "not open to everybody", False),
    (_error("SomeError", status=429), "too many requests", True),
    (_error("SomeError", status=503), "a problem at the moment (error 503)", True),
    (ConnectionError("Max retries exceeded"), "Hugging Face could not be reached", True),
    (_error("ConnectTimeout", module="httpx"), "Hugging Face could not be reached", True),
    (_error("ConnectError", module="httpcore2._exceptions"), "Hugging Face could not be reached", True),
    (KeyError("surprise"), "for a reason that MergeSE does not know", True),
])
def test_problems_of_the_hub_in_plain_words(for_visitors, hub_with, error, words, may_pass):
    hub_with({}, error)
    [answer] = ask(for_visitors, {"model": "org/model"}, kept=True)
    said = answer["problem"]
    assert words in said and "https://" not in said and "Error" not in said and "/home" not in said
    assert not answer["for_operator"], "what a visitor typed does not belong into the server's log"
    assert answer["use_kept"] is may_pass, "what the Hub does not give to visitors, they must not get from this server either"
    assert ask(for_visitors, {"model": "org/model"}, kept=False)[0]["use_kept"] is False, "there is nothing to use instead"


CANNOT_WRITE = "The download failed because this server cannot write to its folder for files from Hugging Face."


@pytest.mark.parametrize("error, words", [
    (PermissionError(13, "Permission denied", "/home/somebody/hub"), CANNOT_WRITE), (OSError(30, "Read-only file system"), CANNOT_WRITE),
    (OSError(122, "Disk quota exceeded"), "disk quota"), (OSError(28, "No space left on device"), "The disk is full"),
    (RuntimeError("can't start new thread"), "does not allow more threads"), (MemoryError(), "not enough memory"),
    (OSError(12, "Cannot allocate memory"), "not enough memory"),
])
def test_problems_of_the_server_with_a_download(for_visitors, hub_with, capsys, error, words):
    """The visitor was sent to the operator, whose log did not say a word about it."""
    hub_with({}, error)
    [answer] = ask(for_visitors, {"model": "org/model"}, kept=True)
    assert words in answer["problem"] and answer["use_kept"] and answer["for_operator"]
    assert "org/model" not in answer["problem"] and "/home" not in answer["problem"], "it goes into the server's log"
    assert "Traceback" not in capsys.readouterr().out


def test_a_server_without_threads_for_downloads(fetch, hub_with, monkeypatch):
    """With a limit for processes, the visitor read of an unexpected error with exit code 1."""
    def start(thread):
        raise RuntimeError("can't start new thread")
    hub_with(MODEL)
    monkeypatch.setattr("threading.Thread.start", start)
    first, second = ask(fetch, {"model": "org/model"}, {"model": "org/other"}, kept=True)
    assert "does not allow more threads" in first["problem"] and first["for_operator"] and second == first


def test_with_the_login_of_the_operator_a_copy_will_always_do(fetch, hub_with):
    """The login may have expired. Everybody who can use such a server may see what is in its cache."""
    hub_with({}, _error("RepositoryNotFoundError", status=401))
    assert ask(fetch, {"model": "org/model"}, kept=True)[0]["use_kept"] is True


@pytest.mark.parametrize("item", [{"model": "org/model"}, {"dataset": {"id": "org/model", "columns": []}, "place": "/nowhere"}],
                         ids=["model", "dataset"])
def test_gated_ones_stay_closed_to_visitors(for_visitors, hub_with, item):
    """Everybody may see which files they have. If the operator had downloaded them, nothing else was asked."""
    hub = hub_with(MODEL)
    hub.gated = "manual"
    [answer] = ask(for_visitors, item, kept=True)
    assert "org/model is not open to everybody" in answer["problem"] and answer["use_kept"] is False and not hub.downloads


def test_who_may_read_a_model_is_noted(fetch, hub_with):
    hub = hub_with(MODEL)
    for gated, private, public in ((False, False, True), ("auto", False, False), (False, True, False)):
        hub.gated, hub.private = gated, private
        assert ask(fetch, {"model": "org/model"})[0]["public"] is public


def test_nobody_waits_for_a_download_to_learn_of_a_typo(fetch, hub_with):
    hub = hub_with(MODEL)
    hub.errors = {"org/typo": _error("RepositoryNotFoundError", status=404)}
    good, bad = ask(fetch, {"model": "org/large"}, {"model": "org/typo"})
    assert good is None and "org/typo was not found" in bad["problem"] and hub.downloads == []
    # But it goes on when there is something to use instead, or when only a tokenizer cannot be had.
    hub.errors = {"org/typo": ConnectionError()}
    good, bad = ask(fetch, {"model": "org/large", "kept": False}, {"model": "org/typo", "kept": True})
    assert good["version"] == FIRST and bad["use_kept"] and len(hub.downloads) == 1
    good, bad = ask(fetch, {"tokenizer": "org/other"}, {"tokenizer": "org/typo"})
    assert good["version"] == FIRST and "problem" in bad


# ---- the cache ---------------------------------------------------------------

def _cached(s, name, size, days_ago, ours=True):
    """A model in the cache, as the Hub's library stores it. If it is ours, a job has used it."""
    folder = s.hub._folder(name)
    (folder / "blobs").mkdir(parents=True)
    (folder / "blobs" / "x").write_bytes(b"\0" * size)
    s.hub.snapshot(name, FIRST).mkdir(parents=True)
    (s.hub.snapshot(name, FIRST) / "model.safetensors").symlink_to("../../blobs/x")
    if ours:
        s.hub.remember(name, "model", FIRST, True)
        (folder / ".mergese").touch()
        os.utime(folder / ".mergese", (time.time() - days_ago * 86400,) * 2)
    return folder


def test_cache_has_a_limit(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path, MERGESE_HF_CACHE_MAX_BYTES=2500)
    oldest, used, second, newest = (_cached(s, f"org/{n}", 1000, days) for n, days in (("a", 9), ("b", 8), ("c", 7), ("d", 1)))
    operators = _cached(s, "org/e", 1000, 0, ours=False)
    # Newer versions of the Hub's library keep weights in one folder for all models, with links to them. They count, too.
    shared = s.config.HUB_CACHE / "blobs" / "ab" / "x"
    shared.parent.mkdir(parents=True)
    (operators / "blobs" / "x").rename(shared)
    (operators / "blobs" / "x").symlink_to(shared)
    s.jobs.JOBS["1" * 12] = s.jobs.Job(id="1" * 12, kind="inspect", status="running",
                                       sources=[s.refs.Source("org/b", "org/b", "b", hub_model="org/b")])
    locks = [s.config.HUB_CACHE / ".locks" / f"models--org--{name}" for name in "ab"]
    for folder in locks:
        folder.mkdir(parents=True)
    s.hub.evict()
    # Least recently used first; never what a job uses, and never what the operator put there.
    assert [f.exists() for f in (oldest, used, second, newest, operators)] == [False, True, False, False, True]
    assert [f.exists() for f in locks] == [False, True], "what the library keeps to lock its files goes with the model"
    del s.jobs.JOBS["1" * 12]
    s.hub.evict()
    assert used.exists(), "2,000 bytes are within the limit"


def test_a_model_that_a_job_uses_is_not_the_oldest_any_more(lab, monkeypatch):
    """Else the bases would go first, which everybody needs all the time: they were downloaded before all others."""
    s, client = lab(DOWNLOAD)
    base, other = _cached(s, "org/base", 1000, 9), _cached(s, "org/other", 1000, 8)
    job = finished(client, client.post("/api/export", json={"model": "org/base", "format": "huggingface"}).get_json()["job_id"])
    assert job["status"] == "done", job["error"]
    monkeypatch.setattr(s.config, "HUB_CACHE_MAX_BYTES", 1500)
    s.hub.evict()
    assert base.exists() and not other.exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="nothing is closed to root")
def test_a_cache_that_several_people_share(lab):
    """What one of them downloads may be closed to the others. One such folder stopped every job with a Hub model."""
    s, client = lab(DOWNLOAD, MERGESE_HF_CACHE_MAX_BYTES=1500)
    old, new = _cached(s, "org/old", 1000, 9), _cached(s, "org/new", 1000, 8)
    with closed(_cached(s, "somebody/elses", 1000, 0, ours=False)):
        job = finished(client, client.post("/api/export", json={"model": "org/x", "format": "huggingface"}).get_json()["job_id"])
    assert job["status"] == "done", job["error"]
    assert not old.exists() and new.exists(), "the others still make room"


@pytest.mark.skipif(os.geteuid() == 0, reason="nothing is closed to root")
@pytest.mark.parametrize("rights", [0o500, 0], ids=["read only", "closed"])
def test_a_cache_that_we_cannot_write_to(fetch, hub_with, capsys, rights):
    """The visitor read of an unknown reason, above a stack trace."""
    hub = hub_with(MODEL)
    with closed(fetch.config.HUB_CACHE, rights):
        [answer] = ask(fetch, {"model": "org/model"}, kept=True)
    assert answer["problem"].startswith(CANNOT_WRITE) and answer["for_operator"]
    assert answer["use_kept"] and not hub.downloads and "Traceback" not in capsys.readouterr().out


@pytest.fixture
def small_disk(monkeypatch, tmp_path):
    """A server on a disk of 10,000 bytes, of which 2,000 stay free, with four models in its cache."""
    s = load_server(monkeypatch, tmp_path, MERGESE_MIN_FREE_BYTES=2000, MERGESE_HF_PREFETCH_MAX_BYTES=3000)
    for days, name in enumerate("dcba", 1):
        _cached(s, f"org/{name}", 1500, days)

    def usage(where):
        used = sum(p.lstat().st_size for p in s.config.HUB_CACHE.rglob("*") if p.is_file() and "blobs" in p.parts)
        return types.SimpleNamespace(free=10_000 - s.other_files - used)
    monkeypatch.setattr(s.storage.shutil, "disk_usage", usage)
    s.other_files = 0
    s.left = lambda: [name for name in "abcd" if s.hub._folder(f"org/{name}").exists()]
    return s


def test_models_make_room_for_work(small_disk):
    """They once stayed until the cache reached its own limit. On a disk smaller than that, the server then refused
    everything, for good."""
    s = small_disk
    client = s.app.app.test_client()
    small = zipped(model_files(num_labels=2))
    assert upload(client, "/api/uploads", small, "m.zip").status_code == 200 and s.left() == ["a", "b", "c", "d"]
    s.other_files = 3000            # now only 1,000 are free
    model = upload(client, "/api/uploads", small, "m.zip")
    assert model.status_code == 200 and s.left() == ["c", "d"], "no more than it takes, longest unused first"
    s.other_files = 6000
    job = client.post("/api/export", json={"model": model.get_json()["ref"]})
    assert job.status_code == 202 and s.left() == ["d"]
    finished(client, job.get_json()["job_id"])
    s.other_files = 7000
    assert client.get(f"/api/jobs/{job.get_json()['job_id']}/download").status_code == 200 and s.left() == []
    s.other_files = 9000
    answer = client.post("/api/export", json={"model": model.get_json()["ref"]})
    assert answer.status_code == 507 and "disk space" in answer.get_json()["error"]


def test_models_make_room_for_a_new_one(small_disk, monkeypatch):
    s = small_disk
    client = s.app.app.test_client()
    monkeypatch.setattr(s.config, "HUB_DOWNLOADS", True)
    job = client.post("/api/export", json={"model": "org/new"}).get_json()["job_id"]
    # How large it is, only the download will find out. 2,000 always stay free and a model may have 3,000.
    assert "Hugging Face" in finished(client, job)["error"] and s.left() == ["b", "c", "d"]


def test_cleaning_up_keeps_some_space_free(small_disk):
    s = small_disk
    s.cleanup.sweep()
    assert s.left() == ["a", "b", "c", "d"]
    s.other_files = 3500
    s.cleanup.sweep()
    assert s.left() == ["b", "c", "d"]


def test_old_versions_make_room(monkeypatch, tmp_path):
    """They stayed until the whole model was the one that was not used for the longest time."""
    s = load_server(monkeypatch, tmp_path)
    folder, theirs = _cached(s, "org/ours", 10, 0), _cached(s, "org/theirs", 10, 0, ours=False)
    for place in (folder, theirs):
        for name, days_ago in (("weights", 1), ("stopped.incomplete", 1), ("arriving.incomplete", 0)):
            (place / "blobs" / name).write_text("x")
            os.utime(place / "blobs" / name, (time.time() - days_ago * 86400,) * 2)
        new = place / "snapshots" / SECOND
        new.mkdir()
        (new / "model.safetensors").symlink_to("../../blobs/weights")
        (new / "config.json").symlink_to("../../blobs/x")           # this file did not change
        (place / "trees").mkdir()
        for version in (FIRST, SECOND):
            (place / "trees" / f"{version}.json").write_text("{}")
    s.hub.remember("org/ours", "model", SECOND, True)
    everything = sorted(str(p.relative_to(theirs)) for p in theirs.rglob("*"))

    def left(place):
        return sorted(str(p.relative_to(place)) for p in place.rglob("*") if p.name != ".mergese")
    s.jobs.JOBS["1" * 12] = s.jobs.Job(id="1" * 12, kind="inspect", status="running",
                                       sources=[s.refs.Source("org/ours", "org/ours", "ours", hub_model="org/ours")])
    s.hub.evict()
    assert left(folder) == everything, "a job uses it"
    del s.jobs.JOBS["1" * 12]
    s.hub.evict()
    assert left(folder) == ["blobs", "blobs/arriving.incomplete", "blobs/weights", "blobs/x", "snapshots", f"snapshots/{SECOND}",
                            f"snapshots/{SECOND}/config.json", f"snapshots/{SECOND}/model.safetensors", "trees", f"trees/{SECOND}.json"]
    assert left(theirs) == everything, "nothing of the operator's"


@pytest.mark.skipif(os.geteuid() == 0, reason="nothing is closed to root")
@pytest.mark.parametrize("what", ["the versions", "the files of a version"])
def test_what_cannot_be_read_is_not_deleted(monkeypatch, tmp_path, caplog, what):
    """As when a network drive is gone for a moment. The model looked like one that nobody needs, and was deleted."""
    s = load_server(monkeypatch, tmp_path)
    folder = _cached(s, "org/ours", 10, days_ago=2)
    os.utime(folder / "blobs" / "x", (time.time() - 86400,) * 2)
    old = s.hub.snapshot("org/ours", SECOND)
    old.mkdir()
    with closed(old.parent if what == "the versions" else s.hub.snapshot("org/ours", FIRST), 0o300):
        s.hub.evict()
    assert old.exists() and (s.hub.snapshot("org/ours", FIRST) / "model.safetensors").read_bytes() == b"\0" * 10
    assert "stays in the model cache as it is" in caplog.text
    s.hub.evict()
    assert not old.exists() and (folder / "blobs" / "x").exists(), "the next time it can be read"


@pytest.mark.parametrize("notes", [None, '{"org/ours": {"mod', "closed"])
def test_a_model_that_only_another_server_knows(monkeypatch, tmp_path, notes):
    """The guide says to give a second server files of its own. The two then deleted each other's models, after a day without
    use, and one server did so after its files had been moved. Other programs use the same cache, maybe without a network."""
    s = load_server(monkeypatch, tmp_path)
    folder, complete, stopped = _cached(s, "org/ours", 10, days_ago=2), *(s.hub.snapshot("org/ours", v) for v in (FIRST, SECOND))
    stopped.mkdir()
    (stopped / "config.json").symlink_to("../../blobs/x")
    (folder / "blobs" / "y.incomplete").write_text("x")
    for blob in (folder / "blobs").iterdir():
        os.utime(blob, (time.time() - 86400,) * 2)
    if notes is None:
        s.hub._KNOWN.unlink()
    else:
        s.hub._KNOWN.write_text(notes)
        s.hub._KNOWN.chmod(0 if notes == "closed" else 0o600)
    s.hub.evict()
    assert (complete / "model.safetensors").read_bytes() == b"\0" * 10
    assert not stopped.exists() and [p.name for p in (folder / "blobs").iterdir()] == ["x"]
    s.hub.remember("org/other", "model", FIRST, True)       # that writes new notes
    assert list(s.hub._known()) == ["org/other"]
    monkeypatch.setattr(s.config, "HUB_CACHE_MAX_BYTES", 5)
    s.hub.evict()
    assert not folder.exists(), "but it makes room for others"


@pytest.mark.parametrize("module, function, name", [
    (Path, "read_bytes", "_hub.json"), (Path, "iterdir", "snapshots"), (os, "scandir", SECOND),
    (os, "lstat", "model.safetensors")])
def test_nothing_is_deleted_because_the_disk_does_not_answer(monkeypatch, tmp_path, caplog, module, function, name):
    """The clean-up took that for "there is nothing", and deleted the models that people use, without a word."""
    s = load_server(monkeypatch, tmp_path)
    folder, other = _cached(s, "org/model", 10, 3), _cached(s, "org/other", 10, 2)
    new = s.hub.snapshot("org/model", SECOND)
    new.mkdir()
    (folder / "blobs" / "weights").write_text("x")
    (new / "model.safetensors").symlink_to("../../blobs/weights")
    for blob in (folder / "blobs").iterdir():
        os.utime(blob, (time.time() - 86400,) * 2)
    for model in ("org/model", "org/other"):        # of the other one, no current version is here
        s.hub.remember(model, "model", SECOND, True)
    place = {"_hub.json": s.config.ARTIFACTS_ROOT, SECOND: new.parent, "model.safetensors": new}.get(name, folder)
    with no_answer(module, function, place / name):
        s.cleanup.sweep()
    assert (new / "model.safetensors").exists() and "Stale file handle" in caplog.text
    assert other.exists() is (name == "_hub.json"), "a problem with one model does not keep the others"
    s.cleanup.sweep()
    assert (new / "model.safetensors").exists() and [p.name for p in new.parent.iterdir()] == [SECOND], "the next time"


def test_no_model_is_the_oldest_because_the_disk_does_not_answer(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path, MERGESE_HF_CACHE_MAX_BYTES=1500)
    old, new = _cached(s, "org/old", 1000, 9), _cached(s, "org/new", 1000, 1)
    with no_answer(Path, "stat", new / ".mergese"):
        s.hub.evict()
    assert new.exists() and not old.exists()


def test_no_model_is_forgotten_because_the_disk_does_not_answer(monkeypatch, tmp_path):
    """Those that nobody knows are deleted after a day."""
    s = load_server(monkeypatch, tmp_path)
    used = _cached(s, "org/used", 10, 0)
    s.hub.remember("org/used", "model", FIRST, True)
    with no_answer(os, "stat", used), no_answer(Path, "iterdir", used), pytest.raises(OSError):
        s.hub.remember("org/new", "model", FIRST, True)
    s.hub.remember("org/new", "model", FIRST, True)
    assert set(s.hub._known()) == {"org/used", "org/new"}
    shutil.rmtree(used)
    s.hub.remember("org/new", "model", SECOND, True)
    assert set(s.hub._known()) == {"org/new"}, "somebody deleted the other one"


@pytest.mark.skipif(os.geteuid() == 0, reason="nothing is closed to root")
def test_a_file_in_the_cache_that_cannot_be_deleted(lab, caplog):
    """After somebody had run the server as root. Every job with a Hub model then ended with "The server had a problem"."""
    s, client = lab(DOWNLOAD)
    folder = _cached(s, "org/model", 10, 3)
    old = folder / "blobs" / "old"
    old.touch()
    os.utime(old, (time.time() - 86400,) * 2)
    with closed(folder / "blobs", 0o500):
        job = finished(client, client.post("/api/export", json={"model": "org/x"}).get_json()["job_id"])
    assert job["status"] == "done", job["error"]
    assert f"Could not delete all of {old}. " in caplog.text


def test_a_stopped_download_stays_for_a_day(monkeypatch, tmp_path):
    """Another try goes on with the files that are complete."""
    s = load_server(monkeypatch, tmp_path)
    s.hub.claim("org/half")
    folder = s.hub._folder("org/half")
    s.hub.evict()
    assert folder.exists()
    os.utime(folder / ".mergese", (time.time() - 25 * 3600,) * 2)
    s.hub.evict()
    assert not folder.exists()


def test_who_may_use_what_lies_in_the_cache(monkeypatch, tmp_path):
    """Visitors could use, and take home, every model that the operator had ever downloaded for themselves."""
    def server(**settings):
        s = load_server(monkeypatch, tmp_path, **settings)
        return s, lambda name="org/model", what="model": s.hub.cached(name, what)
    s, cached = server(MERGESE_REQUIRE_AUTH=1)
    folder = make_model(s.hub.snapshot("org/model", FIRST))
    make_model(s.hub.snapshot("org/ours", FIRST))
    (s.hub._folder("org/ours") / ".mergese").touch()
    assert cached() is None, "nobody knows whether everybody may read it"
    s.hub.remember("org/model", "model", FIRST, public=False)
    assert cached() is None
    s.hub.remember("org/model", "model", FIRST, public=True)
    assert cached() == cached(what="tokenizer") == folder
    with no_answer(Path, "read_bytes", s.hub._KNOWN):
        assert cached() is None, "the job then asks the Hub again"
    s.hub.remember("org/model", "model", SECOND, public=True)
    assert cached() is None, "that version is not here any more"
    s.hub.remember("org/model", "model", FIRST, public=False)
    # The operator opens the cache to everybody: with their login, or without downloads.
    for settings in ({"MERGESE_REQUIRE_AUTH": 0}, {"MERGESE_REQUIRE_AUTH": 1, "HF_HUB_OFFLINE": 1}):
        s, cached = server(**settings)
        assert cached() == folder
        assert cached("org/ours") is None, "a download of this server that was never completed"


def test_who_may_use_the_rows_that_are_here(monkeypatch, tmp_path):
    """Rows that were read with the login of the operator are not for the visitors of a server with sign-in."""
    def server(**settings):
        s = load_server(monkeypatch, tmp_path, **settings)
        wanted = s.refs.dataset_source("hf-dataset://org/data", None).hub_dataset
        return s, wanted, Path(f"{s.hub.rows_place(wanted)}-1.csv")
    s, wanted, rows = server(MERGESE_REQUIRE_AUTH=1)
    assert s.hub.kept_rows(wanted) is None
    rows.write_text("code,label\nx,1\n")
    assert s.hub.kept_rows(wanted) is None, "nothing says what these are"
    # The server's folders were moved since: where the rows are now is what counts.
    about = {"path": "/where/it/was.csv", "version": FIRST, "notes": []}
    rows.with_suffix(".json").write_text(json.dumps({**about, "public": True}))
    assert s.hub.kept_rows(wanted) == {**about, "public": True, "path": str(rows)}
    rows.with_suffix(".json").write_text(json.dumps({**about, "public": False}))
    assert s.hub.kept_rows(wanted) is None
    s, wanted, same = server(MERGESE_REQUIRE_AUTH=0)
    assert same == rows and s.hub.kept_rows(wanted)["path"] == str(rows)


def test_what_a_job_waits_for_is_in_use(monkeypatch, tmp_path):
    """The tokenizer of a base was deleted to make room, right after a job had downloaded it for itself."""
    s = load_server(monkeypatch, tmp_path, MERGESE_HF_CACHE_MAX_BYTES=1)
    folder = _cached(s, "org/base", 10, 5)
    job = s.jobs.Job(id="1" * 12, kind="evaluate", status="running")
    s.jobs.JOBS[job.id] = job
    s.jobs.expect(job, [s.refs.Source("org/base", "org/base", "base", hub_model="org/base")])
    s.hub.evict()
    assert folder.exists()
    s.jobs.finish(job, "done")
    s.hub.evict()
    assert not folder.exists()


def test_a_tokenizer_alone_is_not_a_model(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    folder = make_model(s.hub.snapshot("org/base", FIRST))
    (folder / "model.safetensors").unlink()
    s.hub.remember("org/base", "tokenizer", FIRST, True)
    assert s.hub.cached("org/base") is None and s.hub.cached("org/base", "tokenizer") == folder


def test_only_folders_we_filled_are_ours(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    theirs = _cached(s, "org/theirs", 10, 0, ours=False)
    s.hub.claim("org/theirs"), s.hub.claim("org/ours")
    assert not (theirs / ".mergese").exists() and (s.hub._folder("org/ours") / ".mergese").exists()


def test_a_model_is_not_its_own_base(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    for version, name, base in (("1", "org/model", None), ("2", "org/base", "org/base")):
        folder = make_model(s.config.HUB_CACHE / "models--org--model" / "snapshots" / version, _name_or_path=name)
        assert s.facts.model_facts(folder)["recorded_base"] == base


def test_the_cache_is_where_the_hub_library_looks(monkeypatch, tmp_path):
    """TRANSFORMERS_CACHE is gone from transformers 5 and used to point somewhere else than HF_HOME. Jobs do not see this
    cache: an uploaded model can name any other as its base, and would be read with the tokenizer of that one."""
    for settings, expected in [({"HF_HOME": tmp_path / "x"}, tmp_path / "x" / "hub"),
                               ({"HF_HOME": tmp_path / "x", "HF_HUB_CACHE": tmp_path / "y"}, tmp_path / "y"),
                               ({"HF_HOME": tmp_path / "x", "TRANSFORMERS_CACHE": tmp_path / "z"}, tmp_path / "x" / "hub")]:
        s = load_server(monkeypatch, tmp_path, **settings)
        assert s.config.HUB_CACHE == expected
        job = s.jobs.Job(id="0" * 12, kind="merge")
        env = s.worker._environment(job, network=True)
        assert env["HF_HUB_CACHE"] == str(expected) and "TRANSFORMERS_CACHE" not in env
        assert s.worker._environment(job, network=False)["HF_HUB_CACHE"] == str(job.folder / "tmp" / "hub")


def test_downloads_do_not_use_the_login_of_the_operator(monkeypatch, tmp_path):
    """It opens private models, which a visitor could otherwise read by typing their names."""
    login = {"HF_TOKEN": "xyzzy", "HTTPS_PROXY": "http://proxy:1", "MERGESE_ADMIN_TOKEN": "xyzzy"}

    def env(**settings):
        s = load_server(monkeypatch, tmp_path, **login, **settings)
        return s.worker._environment(s.jobs.Job(id="0" * 12, kind="merge"), network=True)
    public = env(MERGESE_REQUIRE_AUTH=1)
    assert "xyzzy" not in json.dumps(public) and public["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1" and "HF_HOME" not in public
    assert public["HTTPS_PROXY"] == "http://proxy:1" and "HF_HUB_OFFLINE" not in public
    assert public["HF_HUB_DISABLE_SHARED_BLOBS"] == "1", "a file shared by two models would stay when both are deleted"
    own = env(MERGESE_REQUIRE_AUTH=0)
    assert own["HF_TOKEN"] == "xyzzy" and "MERGESE_ADMIN_TOKEN" not in own


# ---- downloads as part of a job ----------------------------------------------

@pytest.fixture
def lab(monkeypatch, tmp_path):
    """A server whose download process is replaced by `program`, a piece of Python."""
    make_model(tmp_path / "ckpts" / "a")

    def start(program, **settings):
        s = load_server(monkeypatch, tmp_path, MERGESE_CHECKPOINTS=tmp_path / "ckpts", **settings)
        build = s.worker._build_worker

        def replaced(job, command, network=False):
            if network:
                assert command[1:3] == ["-m", "server.fetch"]
                command = [sys.executable, "-c", program, *command[3:]]
            return build(job, command, network)
        monkeypatch.setattr(s.worker, "_build_worker", replaced)
        return s, s.app.app.test_client()
    return start


DOWNLOAD = """
import json, os, pathlib, sys, time
answers = []
for item in json.loads(sys.argv[1]):
    name = item["dataset"]["id"] if "dataset" in item else item.get("model") or item["tokenizer"]
    path = (pathlib.Path(item["place"] + "-1.csv") if "dataset" in item else
            pathlib.Path(os.environ["HF_HUB_CACHE"], "models--" + name.replace("/", "--"), "snapshots", "1" * 40))
    if not path.exists():
        print("Downloading", "the tokenizer of " * ("tokenizer" in item) + name)
        print('[progress] {"done": 1, "total": 2, "label": "Downloading"}', flush=True)
        if "dataset" in item:
            path.write_text("code,label\\nx,1\\n")
        else:
            path.mkdir(parents=True)
            (path.parents[1] / ".mergese").touch()
            (path.parents[1] / "blobs").mkdir()
            (path.parents[1] / "blobs" / "x").write_text("{}")
            (path / "tokenizer.json").symlink_to("../../blobs/x")
            if "model" in item:
                (path / "config.json").write_text('{"model_type": "roberta"}')
                (path / "model.safetensors").write_text("x")
    answers.append({"path": str(path), "version": "1" * 40, "public": True, "notes": []})
pathlib.Path(sys.argv[2]).write_text(json.dumps(answers))
"""


@pytest.mark.parametrize("sandbox", [True, False])
def test_first_use_of_a_hub_model(lab, monkeypatch, tmp_path, sandbox):
    """This used to depend on `unshare`, which Docker does not allow: there, no Hub model could be used at all.
    Names without a slash were never downloaded."""
    s, client = lab(DOWNLOAD)
    make_model(tmp_path / "ckpts" / "steps")
    if not sandbox:
        monkeypatch.setattr(s.worker, "NETNS_OK", False)
    models = ["org/one", "bert-base-uncased", "org/one", "server://steps"]
    seen = watch(s, monkeypatch)
    job_id = client.post("/api/inspect", json={"models": models, "base": "server://a"}).get_json()["job_id"]
    job = finished(client, job_id)
    assert job["status"] == "done", job
    assert [(stage, (progress or {}).get("label")) for stage, progress in seen] == [
        *[("downloading", "Downloading")] * 2, ("running", None), *[("running", "Trying layer swaps")] * 3]
    call = json.loads((s.config.ARTIFACTS_ROOT / job_id / "call.json").read_text())
    assert [Path(p).parts[-3] for p in call["argv"][-4:-1]] == ["models--org--one", "models--bert-base-uncased", "models--org--one"]
    assert job["cli"] == "mergese inspect org/one bert-base-uncased org/one ./steps --base ./a"
    assert client.get(f"/api/jobs/{job_id}/result").get_json()["result"]["hub_versions"] == {
        "org/one": FIRST, "bert-base-uncased": FIRST}
    # Now they are here. That they can be used without the Hub is known, too.
    job = finished(client, client.post("/api/inspect", json={"models": ["org/one", "server://a"]}).get_json()["job_id"])
    log = client.get(f"/api/jobs/{job['id']}/log").get_data(as_text=True)
    assert "org/one is version 1111111\n" in log and "Downloading" not in log
    assert s.hub.cached("org/one") == s.hub.snapshot("org/one", FIRST)


def test_a_model_without_a_tokenizer_gets_that_of_its_base(lab, tmp_path):
    """Jobs have no network, so the command line tool cannot download it on its own there."""
    s, client = lab(DOWNLOAD)
    (make_model(tmp_path / "ckpts" / "bare", _name_or_path="org/base", num_labels=2) / "tokenizer.json").unlink()
    make_model(s.hub.snapshot("org/private", FIRST))        # of the operator

    def log(kind, **body):
        job = finished(client, client.post(f"/api/{kind}", json=body).get_json()["job_id"])
        assert job["status"] == "done", job
        there = json.loads((s.config.ARTIFACTS_ROOT / job["id"] / "call.json").read_text())["hub"]
        assert there == ([f"models--org--base/snapshots/{FIRST}/tokenizer.json"] if kind == "evaluate" and body["model"] == "server://bare"
                         else []), "the tool sees what it needs, and nothing else of the cache"
        return client.get(f"/api/jobs/{job['id']}/log").get_data(as_text=True)
    said = "Downloading the tokenizer of org/base"
    evaluate = {"model": "server://bare", "dataset_ref": "bundled://clcdsa", "task": "clone_detection"}
    assert said not in log("merge", models=["server://bare", "server://a"], base="server://a"), "a merge reads no code"
    assert said not in log("evaluate", **{**evaluate, "model": "server://a"}), "this one has its own"
    assert said in log("evaluate", **evaluate)
    assert said not in log("evaluate", **evaluate), "it is here by now"
    assert s.hub.cached("org/base") is None, "without its weights it does not count as a model"


def test_a_full_cache_keeps_what_a_job_has_just_downloaded(lab, tmp_path):
    s, client = lab(DOWNLOAD, MERGESE_HF_CACHE_MAX_BYTES=1)
    (make_model(tmp_path / "ckpts" / "bare", _name_or_path="org/base", num_labels=2) / "tokenizer.json").unlink()
    answer = client.post("/api/evaluate", json={"model": "server://bare", "dataset_ref": "bundled://clcdsa"})
    job = finished(client, answer.get_json()["job_id"])
    assert job["status"] == "done", job["error"]
    call = json.loads((s.config.ARTIFACTS_ROOT / job["id"] / "call.json").read_text())
    assert f"models--org--base/snapshots/{FIRST}/tokenizer.json" in call["hub"]


ANSWERS = "import json, pathlib, sys; pathlib.Path(sys.argv[2]).write_text(json.dumps([%s] * len(json.loads(sys.argv[1]))))"
NOT_FOUND = ANSWERS % {"problem": "org/x was not found on Hugging Face. Check the spelling.", "use_kept": False, "for_operator": False}
AWAY = ANSWERS % {"problem": "Hugging Face could not be reached.", "use_kept": True, "for_operator": False}


def test_a_tokenizer_that_cannot_be_had_does_not_end_the_job(lab, tmp_path):
    """The command line tool knows better what is missing, and what to do about it."""
    _, client = lab(NOT_FOUND)
    (make_model(tmp_path / "ckpts" / "bare", _name_or_path="org/base", num_labels=2) / "tokenizer.json").unlink()
    job = finished(client, client.post("/api/export", json={"model": "server://bare", "format": "huggingface"}).get_json()["job_id"])
    assert job["status"] == "done", job["error"]


def test_a_hub_dataset_is_fetched_by_the_job(lab):
    """It used to be downloaded while the request waited, before anybody looked at limits."""
    s, client = lab(DOWNLOAD)
    ref = "hf-dataset://org/data#split=validation#columns=func,target"
    with s.jobs.JOBS_LOCK:                                              # no job starts before we have looked
        answer = client.post("/api/evaluate", json={"model": "server://a", "dataset_ref": ref, "limit": 50})
        assert answer.status_code == 202 and not any(s.config.HUB_DATASETS_ROOT.iterdir()), "the rows come later"
    job = finished(client, answer.get_json()["job_id"])
    assert job["status"] == "done", job
    assert job["title"] == "a on org/data (validation), at most 50 rows", "scores on two splits must not look the same"
    assert s.refs.dataset_source("hf-dataset://org/data#config=java", None).label == "org/data (java, test)"
    result = client.get(f"/api/jobs/{job['id']}/result").get_json()["result"]
    assert result["dataset"] == ref and result["warnings"] == []
    assert result["hub_versions"] == {"hf-dataset://org/data": FIRST}
    [file] = s.config.HUB_DATASETS_ROOT.iterdir()
    assert file.is_relative_to(s.config.UPLOADS_ROOT)

    def place(ref):
        return s.hub.rows_place(s.refs.dataset_source(ref, None).hub_dataset)
    assert file.name == f"{place(ref).name}-1.csv", "the same rows for the next job, whatever its limit is"
    assert place(ref) != place(ref.replace("validation", "test"))


ROWS = """
import json, pathlib, sys, types
rows = [{"code": f"f{n}()" if n != 7 else None, "label": n % 2} for n in range(300)]
split = types.SimpleNamespace(column_names=["code", "label"], features=None, select_columns=lambda names: rows,
                              num_shards=1, shard=lambda num_shards, index: split)
def load(*a, revision, **k):
    print("Reading version", revision)
    return types.SimpleNamespace(name="csv", hash=revision, as_streaming_dataset=lambda: {"test": split})
sys.modules["datasets"] = types.SimpleNamespace(load_dataset_builder=load,
    data_files=types.SimpleNamespace(resolve_pattern=None, config=types.SimpleNamespace(HF_ENDPOINT="")))
about = types.SimpleNamespace(sha=(pathlib.Path(__file__).parent / "version").read_text(), gated=False, private=False)
import huggingface_hub
huggingface_hub.HfApi = lambda: types.SimpleNamespace(dataset_info=lambda *a, **k: about)
from server import fetch
sys.exit(fetch.main(json.loads(sys.argv[1]), pathlib.Path(sys.argv[2])))
"""


def test_every_job_says_what_to_know_about_the_rows(lab, tmp_path):
    """The download said it. So the first of several evaluations had these warnings, and the others, which found the
    rows on the server, looked as if they had used all of the dataset."""
    _, client = lab(ROWS.replace("pathlib.Path(__file__).parent", f"pathlib.Path({str(tmp_path)!r})"), MERGESE_HF_DATASET_MAX_ROWS=200)
    for version, downloads in ((FIRST, True), (FIRST, False), (SECOND, True)):
        (tmp_path / "version").write_text(version)
        answer = client.post("/api/evaluate", json={"model": "server://a", "dataset_ref": "hf-dataset://org/data", "limit": 100})
        job = finished(client, answer.get_json()["job_id"])
        log = client.get(f"/api/jobs/{job['id']}/log").get_data(as_text=True)
        assert (f"Reading version {version}" in log) is downloads, log
        warnings = client.get(f"/api/jobs/{job['id']}/result").get_json()["result"]["warnings"]
        assert warnings == ["Only the first 200 rows of org/data were read. This server does not read more than that from Hugging Face. "
                            "On your own computer, MergeSE picks from more rows, so its scores differ.",
                            "1 of 200 rows of org/data was left out: it has no code or no label."]
        assert [line for line in log.splitlines() if line.startswith("Warning: ")] == [f"Warning: {w}" for w in warnings]
        assert job["summary"]["notes"] == warnings and job["summary"]["warnings"] == 2


SMALL = "On your own computer, MergeSE picks from more rows, so its scores differ."


@pytest.mark.parametrize("kind", ["evaluate", "merge"])
@pytest.mark.parametrize("most, limit, shown, read, note", [
    (5000, 0, 5000, 5000, "This server does not read more than that from Hugging Face."),
    (5000, 300, 300, 5000, "This server does not read more than that from Hugging Face."),
    (5000, 6000, 5000, 5000, "This server does not read more than that from Hugging Face."),
    (6000, 0, 6000, 6000, "This server does not read more than that from Hugging Face."),
    (6000, 300, 300, 5000, "Without a limit, this server reads 6,000."),
    (6000, 5500, 5500, 5500, "Without a limit, this server reads 6,000."),
    (8000, 0, 0, 7000, None), (8000, 7500, 7500, 7000, None),
    (400, 0, 400, 400, f"This server does not read more than that from Hugging Face. {SMALL}"),
    (400, 300, 300, 400, f"This server does not read more than that from Hugging Face. {SMALL}"),
])
def test_the_command_scores_the_same_rows(lab, tmp_path, kind, most, limit, shown, read, note):
    """The server read the first 5,000 rows of a large dataset, and the command that it showed scored all of them. If the
    operator allowed more rows, the server also picked its sample from others than the command did."""
    (tmp_path / "version").write_text(FIRST)
    make_model(tmp_path / "ckpts" / "b")
    program = ROWS.replace("pathlib.Path(__file__).parent", f"pathlib.Path({str(tmp_path)!r})").replace("range(300)", "range(7000)")
    s, client = lab(program.replace(" if n != 7 else None", ""), MERGESE_HF_DATASET_MAX_ROWS=most)
    data, option = "hf-dataset://org/data", {"evaluate": "--limit", "merge": "--eval-limit"}[kind]
    body = {"model": "server://a", "dataset_ref": data, "limit": limit} if kind == "evaluate" else {
        "models": ["server://a", "server://b"], "base": "server://a", "method": "architecture", "eval_data": data, "eval_limit": limit}
    job = finished(client, client.post(f"/api/{kind}", json=body).get_json()["job_id"])
    assert f"{option} {shown} " in job["cli"] + " ", job["cli"]
    result = client.get(f"/api/jobs/{job['id']}/result").get_json()["result"]
    assert [w for w in result["warnings"] if "org/data" in w] == [f"Only the first {read:,} rows of org/data were read. {note}"] * bool(note)
    rows, = s.config.HUB_DATASETS_ROOT.glob("*.csv")
    assert len(rows.read_text().splitlines()) == read + 1
    # What the command reads. It takes its sample from these rows, as the server does with the same number.
    reads = min(shown and max(shown, mergese_data.SAMPLED_FROM) or 7000, 7000)
    assert (reads == read) is (SMALL not in (note or "")), "if these are others, docs/WEB.md and the note say so"
    if kind == "evaluate":
        assert result["first_rows_only"] is job["summary"]["first_rows_only"] is bool(note)


def test_the_usual_limit_of_a_layer_swap_is_not_no_limit(lab, tmp_path):
    (tmp_path / "version").write_text(FIRST)
    make_model(tmp_path / "ckpts" / "b")
    _, client = lab(ROWS.replace("pathlib.Path(__file__).parent", f"pathlib.Path({str(tmp_path)!r})").replace("range(300)", "range(7000)"))
    job = finished(client, client.post("/api/merge", json={"models": ["server://a", "server://b"], "base": "server://a",
                                                           "method": "architecture", "eval_data": "hf-dataset://org/data"}).get_json()["job_id"])
    assert "--eval-limit" not in job["cli"], "it is 200 on both sides"


KILLED, ENDLESS = "import os; os.kill(os.getpid(), 9)", "import time; time.sleep(60)"
FULL_AT_THE_END = "raise OSError(28, 'No space left on device')"          # when it wanted to write its answer


@pytest.mark.parametrize("program, settings, words, level", [
    (NOT_FOUND, {}, "was not found on Hugging Face", "INFO"),
    (AWAY.replace("True", "False"), {}, "Hugging Face could not be reached", "INFO"),
    (ANSWERS % {"problem": "There is no room.", "use_kept": False, "for_operator": True}, {}, "no room", "WARNING"),
    (ANSWERS % {"problem": lacking(MemoryError()), "use_kept": False, "for_operator": True}, {},
     "The server has too little memory for this download right now. Try again later.", "WARNING"),
    (ANSWERS % {"problem": lacking(RuntimeError("can't start new thread")), "use_kept": False, "for_operator": True}, {},
     "The server cannot download anything right now, because too much else is running on it. Try again later.", "WARNING"),
    (ANSWERS % {"problem": lacking(OSError(27, "File too large")), "use_kept": False, "for_operator": True}, {},
     "The download was stopped because one of its files is larger than this server allows.", "WARNING"),
    (KILLED, {}, "stopped this download, most likely because the server ran out of memory. Try again later.", "WARNING"),
    (FULL_AT_THE_END, {}, "The disk of this server is full. Try again later, or tell the operator.", "WARNING"),
    ("raise MemoryError", {}, "The server has too little memory for this download right now. Try again later.", "WARNING"),
    ("import os; os.abort()", {}, "The download crashed (signal SIGABRT). Try it again.", "WARNING"),
    ("raise SystemExit(3)", {}, "The download stopped with an unexpected error (exit code 3).", "WARNING"),
    (ENDLESS, {"MERGESE_DOWNLOAD_TIMEOUT_SEC": 1},
     "The download from Hugging Face was stopped after 1 second. Try again later.", "WARNING"),
    ("pass", {}, "ended without a result", "WARNING"),
], ids=["not found", "away", "no room", "no memory", "no threads", "large file", "killed", "full at the end",
        "no memory at the end", "crash", "odd end", "endless", "no answer"])
def test_failed_downloads(lab, caplog, program, settings, words, level):
    """What helps against a job that needs too much, such as smaller models, does not help against these."""
    caplog.set_level("INFO")
    s, client = lab(program, **settings)
    job = finished(client, client.post("/api/export", json={"model": "org/x", "format": "huggingface"}).get_json()["job_id"])
    assert job["status"] == "error" and words in job["error"]
    why = job["error"] if level == "WARNING" else f"See {s.config.ARTIFACTS_ROOT / job['id'] / 'log.txt'}."
    assert told_to_the_operator(caplog, job) == [(level, f"Job {job['id']} ended: error. {why}")]
    assert "org/x" not in caplog.text, "a visitor typed that"


NO_ROOM = ANSWERS % {"problem": "There is no room.", "use_kept": True, "for_operator": True}


@pytest.mark.parametrize("program, settings, told", [
    (AWAY, {}, ""), (KILLED, {}, "ran out of memory"), (ENDLESS, {"MERGESE_DOWNLOAD_TIMEOUT_SEC": 1}, "stopped after 1 second"),
    (NO_ROOM, {}, "There is no room."), (NOT_FOUND, {}, ""),
    # The job goes on, so nothing may say that the server cannot run it.
    (ANSWERS % {"problem": lacking(RuntimeError("can't start new thread")), "use_kept": True, "for_operator": True}, {},
     "The server cannot download anything right now, because too much else is running on it."),
], ids=["away", "killed", "endless", "no room", "not found", "no threads"])
def test_what_is_here_will_do_if_the_hub_does_not_help(lab, caplog, program, settings, told):
    s, client = lab(program, **settings)
    make_model(s.hub.snapshot("org/x", FIRST))
    rows = Path(f"{s.hub.rows_place(s.refs.dataset_source('hf-dataset://org/data', None).hub_dataset)}-1.csv")
    rows.write_text("code,label\nx,1\n")
    rows.with_suffix(".json").write_text(json.dumps({"path": str(rows), "version": SECOND, "public": True, "notes": ["Old note."]}))
    job = finished(client, client.post("/api/evaluate", json={"model": "org/x", "dataset_ref": "hf-dataset://org/data"}).get_json()["job_id"])
    if program == NOT_FOUND:
        assert job["status"] == "error" and "not found" in job["error"]
        return
    result = client.get(f"/api/jobs/{job['id']}/result").get_json()["result"]
    assert result["hub_versions"] == {"org/x": FIRST, "hf-dataset://org/data": SECOND}
    model, note, data = result["warnings"]
    assert note == "Old note." and "copy of org/x that was here already. There may be a newer version." in model
    assert "copy of hf-dataset://org/data that was here already" in data
    # Nobody else can help, and without this line the operator would not hear of it for weeks.
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and job["id"] in r.getMessage()]
    assert len(warnings) == bool(told) and told in "".join(warnings) and "org/" not in "".join(warnings)


def test_cancel_during_a_download(lab):
    s, client = lab("""import time; print('[progress] {"done": 0, "total": 2, "label": "Downloading"}', flush=True); time.sleep(60)""")
    job = client.post("/api/export", json={"model": "org/x", "format": "huggingface"}).get_json()["job_id"]
    wait_until(lambda: client.get(f"/api/jobs/{job}").get_json()["stage"] == "downloading")
    before = time.monotonic()
    assert client.post(f"/api/jobs/{job}/cancel").get_json()["status"] == "cancelled" and time.monotonic() - before < 5
    assert s.jobs.JOBS[job].settled.is_set()


def test_downloads_can_be_switched_off(monkeypatch, tmp_path):
    for setting in ({"MERGESE_HF_AUTO_PREFETCH": 0}, {"HF_HUB_OFFLINE": 1}):
        s = load_server(monkeypatch, tmp_path, **setting)
        client = s.app.app.test_client()
        make_model(s.config.HUB_CACHE / "models--org--here" / "snapshots" / "1")
        answer = client.post("/api/export", json={"model": "org/away", "format": "huggingface"})
        assert answer.status_code == 400 and "org/away is not stored on this server" in answer.get_json()["error"]
        assert client.post("/api/export", json={"model": "org/here", "format": "huggingface"}).status_code == 202
        answer = client.post("/api/evaluate", json={"model": "org/here", "dataset_ref": "hf-dataset://a/b"})
        assert answer.status_code == 400 and answer.get_json()["field"] == "dataset_ref"


@pytest.mark.parametrize("setting, count", [({}, 4), ({"HF_HUB_OFFLINE": 1}, 1)])
def test_a_server_suggests_what_it_can_use(monkeypatch, tmp_path, setting, count):
    """The page offered four models from Hugging Face, and every job with one of them was refused."""
    s = load_server(monkeypatch, tmp_path, **setting)
    make_model(s.config.HUB_CACHE / "models--microsoft--unixcoder-base" / "snapshots" / "1")
    found = [m["ref"] for m in s.app.app.test_client().get("/api/library").get_json()["suggestions"]]
    assert len(found) == count and "microsoft/unixcoder-base" in found


# ---- rows of datasets --------------------------------------------------------

class Rows:
    """A split of a dataset that is read row by row, and counts how many were."""

    def __init__(self, rows, types_=None):
        self.rows, self.read = rows, 0
        self.column_names = list(rows[0])
        self.features = {c: types.SimpleNamespace(dtype=(types_ or {}).get(c, "string")) for c in self.column_names}
        self.num_shards = 1         # the number of its files

    def shard(self, num_shards, index):
        return self

    def select_columns(self, names):
        for row in self.rows:
            self.read += 1
            yield {n: row[n] for n in names}


@pytest.fixture
def dataset_with(monkeypatch, hub_with):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)      # whatever this computer is set to
    monkeypatch.setattr("mergese_data.can_read_hub_datasets", lambda: True)     # and whatever is installed on it

    def install(splits):
        hub_with({})
        module = types.ModuleType("datasets")
        asked = []

        def load_dataset_builder(path, name=None, **options):
            asked.append((path, name, options))
            if isinstance(splits, Exception):
                raise splits
            return types.SimpleNamespace(name="parquet", hash=options.get("revision"), as_streaming_dataset=lambda: splits)
        module.load_dataset_builder = load_dataset_builder
        module.data_files = types.SimpleNamespace(resolve_pattern=None, config=types.SimpleNamespace(HF_ENDPOINT=""))
        monkeypatch.setitem(sys.modules, "datasets", module)
        return asked
    return install


def _get(fetch, tmp_path, **wanted):
    """The answer of the program, and the lines of the file that it wrote."""
    dataset = {"id": "org/data", "split": "test", "columns": [], "subset": None, "rows": 5000, **wanted}
    [answer] = ask(fetch, {"dataset": dataset, "place": str(tmp_path / f"rows-{wanted.get('rows')}")})
    return answer, Path(answer["path"]).read_text().splitlines() if "path" in answer else None


def test_only_the_wanted_rows_are_read(fetch, dataset_with, tmp_path):
    rows = Rows([{"id": n, "func": f"f{n}()", "target": n % 2 == 1} for n in range(20_000)])
    asked = dataset_with({"test": rows})
    answer, lines = _get(fetch, tmp_path, rows=100)
    assert rows.read <= 101 and lines[:3] == ["code,label", "f0(),False", "f1(),True"] and len(lines) == 101
    # No program that comes with the dataset may run, and nothing is stored that was not asked for.
    assert asked == [("org/data", None, {"revision": FIRST, "token": None})]
    assert answer["first_rows_only"] and answer["notes"] == []
    assert _get(fetch, tmp_path, rows=100) == (answer, lines) and len(asked) == 1, "they are here by now"
    about = Path(answer["path"]).with_suffix(".json")
    about.write_text(about.read_text().replace(str(tmp_path), "/where/it/was/before/the/folder/was/moved"))
    assert _get(fetch, tmp_path, rows=100) == (answer, lines) and len(asked) == 1
    assert _get(fetch, tmp_path, rows=20_000)[0]["first_rows_only"] is False, "all rows"


def test_rows_without_code_or_label_are_left_out(fetch, dataset_with, tmp_path):
    dataset_with({"test": Rows([{"code": "x", "label": 1}, {"code": None, "label": 1}, {"code": " ", "label": 0}, {"code": "y", "label": None},
                                {"code": "y", "label": -1}, {"code": "z\0", "label": "0"}])})
    answer, lines = _get(fetch, tmp_path)
    # Whether -1 is a class, only the model can say, and that is not here yet.
    assert lines == ["code,label", "x,1", "", "", "", "y,-1", "z,0"], "the others keep their numbers"
    assert "3 of 6 rows of org/data were left out" in answer["notes"][0]


def test_names_of_classes_are_kept_with_the_rows(fetch, dataset_with, tmp_path):
    """Every later job reads this file, and the names decide which class a number means."""
    rows = Rows([{"code": "x", "label": 1}, {"code": "y", "label": 0}])
    rows.features["label"].names = ["clone", "not_clone"]
    dataset_with({"test": rows})
    assert _get(fetch, tmp_path)[1] == ["code,label,label_name", "x,1,not_clone", "y,0,clone"]


@pytest.mark.parametrize("splits, wanted, words", [
    ({"train": Rows([{"code": "x", "label": 1}]), "dev": None}, {}, ["no split called test", "train, dev"]),
    ({"test": Rows([{"text": "x", "y": 1}])}, {}, ["Its columns are: text, y", "#columns="]),
    ({"test": Rows([{"code": "x", "label": 1}])}, {"columns": ["func", "label"]}, ["no column called func", "code, label"]),
    ({"test": Rows([{"code": "x", "label": 0.5}])}, {}, ['holds "0.5"', "whole numbers"]),
    ({"test": Rows([{"code": 5, "label": 1}])}, {}, ["code does not hold text"]),
    ({"test": Rows([{"code": b"x", "label": 1}], {"code": "image"})}, {}, ["code does not hold text"]),
    ({"test": Rows([{"code": "x", "label": None}])}, {}, ["No row in the split test"]),
    (ValueError("Config name is missing.\nPlease pick one among the available configs: ['go', 'java']"), {}, ["#config=", "go, java"]),
    (_error("DatasetNotFoundError", "Dataset 'org/data' is a gated dataset on the Hub."), {}, ["not open to everybody"]),
    (_error("DatasetNotFoundError", "doesn't exist"), {}, ["org/data was not found"]),
    (RuntimeError("Dataset scripts are no longer supported, but found data.py"), {}, ["does not offer its rows as plain data files"]),
])
def test_datasets_that_cannot_be_used(fetch, dataset_with, tmp_path, splits, wanted, words):
    dataset_with(splits)
    said = _get(fetch, tmp_path, **wanted)[0]["problem"]
    assert all(word in said for word in words), said
    assert not list(tmp_path.glob("rows*")), "no half-written file for the next job to find"


def test_a_name_never_means_a_folder_of_this_server(monkeypatch, tmp_path, stand_in_hub):
    """`datasets` reads local files when a folder has the name of the dataset."""
    s = load_server(monkeypatch, tmp_path)
    (tmp_path / "tmp" / "datasets").mkdir(parents=True)
    (tmp_path / "tmp" / "datasets" / "test.csv").write_text("code,label\nsecret,1\n")
    fake = tmp_path / "lib" / "datasets"
    fake.mkdir(parents=True)
    (fake / "data_files.py").write_text("class config: HF_ENDPOINT = ''\nresolve_pattern = None\n")
    (fake / "__init__.py").write_text("import os\ndef load_dataset_builder(path, **k):\n"
                                      "    raise (RuntimeError if os.path.exists(path) else ConnectionError)()\n")
    hub, address = stand_in_hub
    hub.repos = {"tmp/datasets": {}}
    wanted = json.dumps([{"dataset": {"id": "tmp/datasets", "columns": []}, "place": str(tmp_path / "x"), "kept": False}])
    done = subprocess.run([sys.executable, "-m", "server.fetch", wanted, str(tmp_path / "answers.json")], cwd=tmp_path,
                          capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": f"{tmp_path / 'lib'}:{s.config.ROOT}", "HF_ENDPOINT": address,
                               "TMPDIR": str(tmp_path)})
    assert done.returncode == 0 and "Hugging Face could not be reached" in (tmp_path / "answers.json").read_text(), done.stderr


# ---- what a dataset may do, with the real `datasets` library ------------------

class StandInHub(BaseHTTPRequestHandler):
    """Speaks as much of the Hub's language as `datasets` needs. `repos` is {dataset: {file: content}}."""
    protocol_version = "HTTP/1.1"
    repos: dict = {}
    asked: list = []

    def log_message(self, *_):
        pass

    def _answer(self, status, content, **headers):
        content = content if isinstance(content, bytes) else json.dumps(content).encode()
        self.send_response(status)
        for name, value in {"Content-Length": len(content), **headers}.items():
            self.send_header(name.replace("_", "-"), str(value))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)

    def do_GET(self):
        self.asked.append(self.path)
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        # [/api]/datasets/<owner>/<name>/<what>/<revision>/<file or folder>
        parts = unquote(urlsplit(self.path).path).strip("/").split("/")
        is_api = parts[0] == "api"
        _, owner, name, *rest = parts[is_api:]
        dataset, what, inside = f"{owner}/{name}", rest[0] if rest else "", "/".join(rest[2:])
        files = self.repos.get(dataset, {})
        commit = hashlib.sha1(repr(files).encode()).hexdigest()

        def about(file):
            return {"type": "file", "path": file, "size": len(files[file]), "oid": hashlib.sha1(files[file]).hexdigest()}
        if is_api and what in ("", "revision"):
            self._answer(200, {"id": dataset, "sha": commit, "siblings": [{"rfilename": n} for n in files], "tags": []})
        elif what == "paths-info":
            self._answer(200, [about(n) for n in parse_qs(body.decode()).get("paths", []) if n in files])
        elif what == "tree":
            found = [n for n in files if n.startswith(f"{inside}/" if inside else "")]
            folders = {n[:n.index("/", len(inside) + 1)] for n in found if "/" in n[len(inside) + 1:]}
            self._answer(200, [about(n) for n in found if "/" not in n[len(inside) + 1:] or "recursive" in self.path]
                         + [{"type": "directory", "path": f, "oid": commit} for f in folders])
        elif inside in files:
            content, wanted = files[inside], self.headers.get("Range")
            facts = {"ETag": f'"{about(inside)["oid"]}"', "X-Repo-Commit": commit, "Accept-Ranges": "bytes"}
            if wanted:
                first, last = wanted[len("bytes="):].split("-")
                last = min(int(last or len(content)), len(content) - 1)
                facts["Content-Range"] = f"bytes {first}-{last}/{len(content)}"
                content = content[int(first):last + 1]
            self._answer(206 if wanted else 200, content, **facts)
        else:
            self._answer(404, {"error": "Entry not found"}, **{"X-Error-Code": "EntryNotFound"})

    do_HEAD = do_POST = do_GET


@pytest.fixture
def stand_in_hub():
    server = ThreadingHTTPServer(("127.0.0.1", 0), StandInHub)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    StandInHub.repos, StandInHub.asked = {}, []
    yield StandInHub, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_what_a_dataset_says_about_its_columns(monkeypatch, tmp_path, stand_in_hub):
    """It names the classes behind its numbers, and that must not get lost. It also speaks of all splits together, and
    the test split often has no labels. A job then said that it failed "for a reason that MergeSE does not know"."""
    pytest.importorskip("datasets")
    s = load_server(monkeypatch, tmp_path)
    hub, address = stand_in_hub
    label = {"name": "label", "dtype": {"class_label": {"names": {"0": "clone", "1": "not_clone"}}}}
    facts = {"dataset_info": {"features": [{"name": "code", "dtype": "string"}, label]}}
    hub.repos = {"org/data": {"README.md": b"---\n" + json.dumps(facts).encode() + b"\n---\n", "test.csv": b"code\nx\n",
                              "train.csv": b"code,label\nx,1\ny,0\n"}}
    env = {**os.environ, "PYTHONPATH": str(s.config.ROOT), "HF_ENDPOINT": address, "HF_HUB_DISABLE_XET": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1", "TMPDIR": str(tmp_path)}
    answers = {}
    for split in ("train", "test"):
        dataset = {"id": "org/data", "split": split, "columns": []}
        wanted = [{"dataset": dataset, "place": str(tmp_path / split), "kept": False}]
        subprocess.run([sys.executable, "-m", "server.fetch", json.dumps(wanted), str(tmp_path / "answers.json")],
                       cwd=tmp_path, env=env, timeout=100)
        [answers[split]] = json.loads((tmp_path / "answers.json").read_text())
    assert Path(answers["train"]["path"]).read_text() == "code,label,label_name\nx,1,not_clone\ny,0,clone\n"
    assert answers["test"]["problem"] == ("The split test of org/data has no column called label. These splits do: train. "
                                          "Choose one with #split=train."), answers
    # The command line reads the same rows, and knows their version from the library.
    code = ("from mergese_data import Examples; data = Examples('hf-dataset://org/data#split=train'); "
            "print(data.labels, data.hub_versions)")
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=100)
    assert done.stdout.splitlines()[-1:] == [f"[1, 0] {{'hf-dataset://org/data': '{answers['train']['version']}'}}"], done.stderr


def test_rows_in_a_folder_in_any_script_where_the_system_does_not_write_utf_8(start, tmp_path, stand_in_hub):
    """The program that downloads has the names in another form than the server. It put the rows where nobody found them."""
    pytest.importorskip("datasets")
    hub, address = stand_in_hub
    hub.repos = {"org/data": {"test.csv": b"code,label\nx,1\n"}}
    server = start(LC_ALL="C", PYTHONUTF8=0, PYTHONCOERCECLOCALE=0, MERGESE_UPLOADS=tmp_path / "F\u00fcr alle", HF_ENDPOINT=address,
                   HF_HUB_OFFLINE=0, HF_HUB_DISABLE_XET=1)
    job = server.ask("POST", "/api/evaluate", {"model": "server://a", "dataset_ref": "hf-dataset://org/data",
                                               "task": "vulnerability_detection"})[2]["job_id"]
    ended = wait_until(lambda: (now := server.job(job))["status"] in ("done", "error") and now, 60)
    assert ended["status"] == "done", ended["error"]
    [rows] = (tmp_path / "F\u00fcr alle" / "_hf_datasets").glob("*.csv")
    assert rows.read_text() == "code,label\nx,1\n"


def test_a_dataset_cannot_name_files_that_are_not_its_own(monkeypatch, tmp_path, stand_in_hub):
    """The README of a dataset says where its rows are. It could name the test data of another visitor, any other table
    or JSON file on the server, or an address that only the server can reach. The answer or the error would show it."""
    pytest.importorskip("datasets")
    s = load_server(monkeypatch, tmp_path)
    hub, address = stand_in_hub
    theirs = s.config.DATASET_UPLOADS_ROOT / "0123456789abcdef" / "data.csv"
    theirs.parent.mkdir(parents=True)
    theirs.write_text("code,label\nTOP SECRET,1\n")

    def readme(**facts):
        return b"---\n" + json.dumps({"configs": [{"config_name": "default", **facts}]}).encode() + b"\n---\n"
    table = b"code,label\nmine,1\n"
    good = {"org/plain": {"test.csv": table},
            "org/described": {"README.md": readme(data_files=[{"split": "test", "path": "rows/*.csv"}]), "rows/x.csv": table}}
    bad = {"org/file": readme(data_files=str(theirs)), "org/pattern": readme(data_files=f"{theirs.parent.parent}/*/data.csv"),
           "org/url": readme(data_files=f"{address}/inside.csv"), "org/scheme": readme(data_files=f"file://{theirs}"),
           "org/chain": readme(data_files=f"x.zip::{address}/inside.csv"), "org/folder": readme(data_dir=str(theirs.parent)),
           "org/up": readme(data_files="../../other/data@main/x.csv"), "org/folder-up": readme(data_dir="../.."),
           "org/other": readme(data_files="hf://datasets/other/data/x.csv")}
    hub.repos = {**good, **{name: {"README.md": text, "test.csv": table} for name, text in bad.items()},
                 "org/pictures": {"test/cat/1.png": b"x", "test/dog/2.png": b"y"}}
    env = {**os.environ, "PYTHONPATH": str(s.config.ROOT), "HF_ENDPOINT": address, "HF_HUB_DISABLE_XET": "1",
           "HF_HUB_DISABLE_TELEMETRY": "1", "TMPDIR": str(tmp_path)}
    wanted = [{"dataset": {"id": name, "columns": [], "rows": 9}, "place": str(tmp_path / name.replace("/", "-")), "kept": True}
              for name in hub.repos]
    done = subprocess.run([sys.executable, "-m", "server.fetch", json.dumps(wanted), str(tmp_path / "answers.json")], cwd=tmp_path,
                          env=env, capture_output=True, text=True, timeout=100)
    told = (tmp_path / "answers.json").read_text()
    answers = dict(zip(hub.repos, json.loads(told)))
    assert {name for name, answer in answers.items() if "path" in answer} == set(good), told + done.stderr
    assert all("it names files that are not part of it." in answers[name]["problem"] for name in bad)
    assert "org/pictures does not offer its rows as CSV, JSON or Parquet files." in answers["org/pictures"]["problem"]
    assert "SECRET" not in told + done.stdout + done.stderr and not any("inside.csv" in path for path in hub.asked)
    assert {path.name[:-17]: path.read_text() for path in tmp_path.glob("org-*.csv")} == {
        "org-plain": table.decode(), "org-described": table.decode()}
