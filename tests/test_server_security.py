"""Security-hardening tests for the web server.

These exercise the upload guards (pickle rejection, zip-bomb defenses) and the
offline-worker plumbing (HF cache detection, sandbox command construction)
without needing a running Flask server or any real checkpoints.
"""
import io
import json
import re
import struct
import sys
import tracemalloc
import zipfile

import pytest
from werkzeug.datastructures import FileStorage

from test_server_support import load_server, make_model, model_files, safetensors, upload, visitor, zipped

# The server imports Flask at module load; skip this whole file gracefully if
# the server extra isn't installed rather than erroring at collection.
pytest.importorskip("flask")


# ---- pickle / unsafe-file rejection -----------------------------------------

def test_scan_rejects_pickle_bin(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    d = tmp_path / "ckpt"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "pytorch_model.bin").write_bytes(b"\x80\x04junk")
    err = s.uploads._scan_unsafe_files(d)
    assert err and "pickle" in err.lower()


def test_scan_rejects_code_files(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    d = tmp_path / "ckpt"
    d.mkdir()
    (d / "evil.py").write_text("import os; os.system('id')")
    err = s.uploads._scan_unsafe_files(d)
    assert err is not None and "code" in err.lower()


def test_scan_allows_safetensors(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    d = tmp_path / "ckpt"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_bytes(b"\x00" * 16)
    assert s.uploads._scan_unsafe_files(d) is None


def test_validate_requires_safetensors(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    d = tmp_path / "ckpt"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "pytorch_model.bin").write_bytes(b"\x80\x04junk")
    # Even though a weights file exists, a pickle .bin must be refused.
    err = s.uploads._validate_hf_dir(d)
    assert err is not None


def test_pickle_allowed_when_opted_in(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path, MERGESE_ALLOW_PICKLE_UPLOADS="1")
    d = tmp_path / "ckpt"
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "pytorch_model.bin").write_bytes(b"\x80\x04junk")
    assert s.uploads._scan_unsafe_files(d) is None
    assert s.uploads._validate_hf_dir(d) is None


# ---- zip-bomb defenses -------------------------------------------------------

def _zip_with(members):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members:
            z.writestr(name, data)
    buf.seek(0)
    return zipfile.ZipFile(buf)


def test_zip_extract_blocks_traversal(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    zf = _zip_with([("../escape.txt", b"x")])
    err, _ = s.uploads._safe_zip_extract(zf, tmp_path / "dest")
    assert err and "escape" in err.lower()


def test_zip_extract_blocks_too_many_entries(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path, MERGESE_MAX_ARCHIVE_ENTRIES="5")
    zf = _zip_with([(f"f{i}.txt", b"x") for i in range(10)])
    dest = tmp_path / "dest"
    dest.mkdir()
    err, _ = s.uploads._safe_zip_extract(zf, dest)
    assert err and "many entries" in err.lower()


def test_zip_extract_blocks_uncompressed_bomb(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path, MERGESE_MAX_UNCOMPRESSED_BYTES="1024")
    zf = _zip_with([("big.txt", b"A" * 8192)])
    dest = tmp_path / "dest"
    dest.mkdir()
    err, _ = s.uploads._safe_zip_extract(zf, dest)
    assert err and "limit" in err.lower()


def test_zip_extract_accepts_normal_archive(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    zf = _zip_with([("config.json", b"{}"), ("model.safetensors", b"\x00" * 32)])
    dest = tmp_path / "dest"
    dest.mkdir()
    err, extracted = s.uploads._safe_zip_extract(zf, dest)
    assert err is None
    assert set(extracted) == {"config.json", "model.safetensors"}
    assert (dest / "model.safetensors").exists()


# ---- small uploads that would take much memory or time -----------------------

def _only_a_table_of_contents(entries):
    """A zip file that lists files, but holds none."""
    table = (struct.pack("<4s4B4HL2L5H2L", b"PK\x01\x02", 20, 3, 20, 0, 0, 0, 0, 33, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0) + b"a") * entries
    return table + struct.pack("<4sQ2H2L4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, entries, entries, len(table), 0) \
        + struct.pack("<4sLQL", b"PK\x06\x07", 0, len(table), 1) \
        + struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, 0xffff, 0xffff, 0xffffffff, 0xffffffff, 0)


def test_a_zip_file_with_very_many_entries(monkeypatch, tmp_path):
    """Python remembers every entry before anybody can count them: 100 MB of them took 900 MB of memory."""
    s = load_server(monkeypatch, tmp_path)
    file = FileStorage(io.BytesIO(_only_a_table_of_contents(200_000)), "model.zip")
    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="too many entries"):
            s.uploads.add_model([file], "", s.quota.Upload(None))
        assert tracemalloc.get_traced_memory()[1] < 10 * 1024 ** 2
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("parts, tensors", [(1, 100_000), (3, 20_000)], ids=["one file", "several files"])
def test_weights_with_very_many_tensors(monkeypatch, tmp_path, parts, tensors):
    """5 MB of upload, a table of contents of 100 MB: that took 18 seconds and 900 MB of memory. Real models have a few
    hundred tensors."""
    s = load_server(monkeypatch, tmp_path)
    names = [f"model-{n}.safetensors" for n in range(parts)]
    files = {"config.json": b'{"model_type": "roberta"}', **{name: safetensors([(f"{n:09}", [0]) for n in range(tensors)]) for name in names},
             "model.safetensors.index.json": json.dumps({"weight_map": {name: name for name in names}}).encode()}
    with pytest.raises(ValueError, match="tensors"):
        s.uploads.add_model([FileStorage(io.BytesIO(zipped(files)), "model.zip")], "", s.quota.Upload(None))


def test_a_table_with_whole_functions_for_names(monkeypatch, tmp_path):
    """What it calls its classes is remembered until all rows were read, and that can be the wrong column."""
    s = load_server(monkeypatch, tmp_path)
    long, many = (b"".join(b"x,%d,%04d%s\n" % (n % 200, n, b"y" * length) for n in range(rows))
                  for rows, length in ((400, 50_000), (4000, 1000)))
    source = io.BytesIO(b"code,label,label_name\n" + long + many)
    tracemalloc.start()
    try:
        about, _ = s.csvdata.clean_copy(source, tmp_path / "data.csv")
        assert about["rows"] == 4400 and about["label_names"] is None
        assert tracemalloc.get_traced_memory()[1] < 5 * 1024 ** 2
    finally:
        tracemalloc.stop()


def test_json_files_have_a_limit(monkeypatch, tmp_path):
    """20 MB of empty lists become 450 MB of memory."""
    s = load_server(monkeypatch, tmp_path)
    file = tmp_path / "config.json"
    file.write_bytes(b"[" + b"[]," * 1_000_000 + b"[]]")
    assert len(s.storage.read_json(file)) == 1_000_001
    file.write_bytes(b"[" + b"[]," * 1_500_000 + b"[]]")
    assert s.storage.read_json(file) is None


@pytest.mark.parametrize("file", ["merge_report.json", "best_metrics.json", "clone_detection_config.json"])
@pytest.mark.parametrize("content", [b"[" * 200_000, b'{"a":' * 200_000, b"[" + b"[]," * 1_500_000 + b"[]]"], ids=["lists", "objects", "large"])
def test_files_that_describe_a_model_are_read_with_care(monkeypatch, tmp_path, file, content):
    """Anybody can write them, and the server itself reads them, for the library."""
    s = load_server(monkeypatch, tmp_path)
    client = s.app.app.test_client()
    body = zipped({**model_files(), file: content})
    tracemalloc.start()
    try:
        answer = upload(client, "/api/uploads", body, "m.zip")
        assert answer.status_code == 200 and answer.get_json()["model"]["recorded_base"] is None, answer.get_data(as_text=True)
        assert client.get("/api/library").status_code == 200
        assert tracemalloc.get_traced_memory()[1] < 30 * 1024 ** 2
    finally:
        tracemalloc.stop()


# ---- offline-worker plumbing -------------------------------------------------

def test_hf_cache_detection(monkeypatch, tmp_path):
    cache = tmp_path / "hf"
    make_model(cache / "hub" / "models--org--model" / "snapshots" / "abc")
    half = cache / "hub" / "models--org--half" / "snapshots" / "abc"
    half.mkdir(parents=True)
    (half / "config.json").write_text("{}")
    s = load_server(monkeypatch, tmp_path, HF_HOME=str(cache))
    assert s.hub.cached("org/model") is not None
    assert s.hub.cached("org/not-there") is None
    # A download that stopped before the weights arrived is not a model yet.
    assert s.hub.cached("org/half") is None
    index = half / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}))
    (half / "model-1.safetensors").write_bytes(b"x")
    assert s.hub.cached("org/half") is None
    (half / "model-2.safetensors").write_bytes(b"x")
    assert s.hub.cached("org/half") is not None
    index.write_text("{}")
    assert s.hub.cached("org/half") is None


def _asked(s, monkeypatch, *refs):
    """What the Hub is asked about when a job uses these models: [(name, is there a copy here)]. None: nothing at all."""
    asked = []

    def ask_hub(job, out, wanted):
        asked.append([(item["model"], item["kept"]) for item in wanted])
        return [{"path": str(tmp / "somewhere"), "version": "1" * 40, "public": True, "notes": []} for _ in wanted]

    job = s.jobs.Job(id="0" * 12, kind="merge", sources=[s.refs.model_source(r, None) for r in refs])
    job.folder.mkdir(exist_ok=True)
    tmp = job.folder
    monkeypatch.setattr(s.worker, "_ask_hub", ask_hub)
    s.worker._fetch(job, s.worker._Output(job))
    assert len(asked) <= 1
    return asked[0] if asked else None


def test_only_names_of_the_hub_need_the_network(monkeypatch, tmp_path):
    cache = tmp_path / "hf"
    make_model(cache / "hub" / "models--org--cached" / "snapshots" / "s")
    s = load_server(monkeypatch, tmp_path, HF_HOME=str(cache), MERGESE_ALLOW_LOCAL_PATHS="1")
    # The Hub is asked about a cached one, too: there may be a newer version.
    assert _asked(s, monkeypatch, "org/cached", "org/cached") == [("org/cached", True)]
    assert _asked(s, monkeypatch, "org/uncached") == [("org/uncached", False)]
    # An id without an owner is a Hub model, too.
    assert _asked(s, monkeypatch, "bert-base-uncased") == [("bert-base-uncased", False)]
    # Absolute local paths never count as network.
    assert _asked(s, monkeypatch, str(make_model(tmp_path / "local"))) is None
    assert _asked(s, monkeypatch, "org/uncached-a", "org/cached", str(tmp_path / "local"), "org/uncached-b", "org/uncached-a") == [
        ("org/uncached-a", False), ("org/cached", True), ("org/uncached-b", False)]


def test_a_server_without_downloads_asks_nobody(monkeypatch, tmp_path):
    cache = tmp_path / "hf"
    make_model(cache / "hub" / "models--org--cached" / "snapshots" / "s")
    s = load_server(monkeypatch, tmp_path, HF_HOME=str(cache), HF_HUB_OFFLINE="1")
    assert _asked(s, monkeypatch, "org/cached") is None
    with pytest.raises(s.worker._Failed, match="org/removed is not on this server"):
        _asked_after_it_was_accepted(s, monkeypatch, "org/removed")


def _asked_after_it_was_accepted(s, monkeypatch, ref):
    """The same for a model that vanished while the job was waiting."""
    monkeypatch.setattr(s.refs, "model_source", lambda ref, owner: s.refs.Source(ref, ref, "x", hub_model=ref))
    return _asked(s, monkeypatch, ref)


def test_build_worker_uses_stripped_env_and_job_dir(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    # A secret in the server env must NOT reach the worker.
    monkeypatch.setenv("MERGESE_DB_PASSWORD", "supersecret")
    job = s.jobs.Job(id="testjob", kind="merge")
    (s.config.ARTIFACTS_ROOT / "testjob").mkdir(parents=True, exist_ok=True)
    s.library.version(), s.library.tasks()      # the server asks for these when it starts, with processes of its own

    captured = {}

    class _FakePopen:
        def __init__(self, cmd, **kw):
            captured["cmd"] = cmd
            captured["env"] = kw.get("env")
            captured["cwd"] = kw.get("cwd")
            self.pid = 1234

    monkeypatch.setattr(s.worker.subprocess, "Popen", _FakePopen)
    s.worker._build_worker(job, ["/bin/echo", "hi"])

    assert "MERGESE_DB_PASSWORD" not in captured["env"]
    assert captured["env"]["HOME"].endswith("/testjob/home")
    assert captured["cwd"].endswith("/testjob")
    # When the host supports a netns, the command is wrapped with unshare.
    if s.worker.NETNS_OK:
        assert captured["cmd"][0] == s.worker._UNSHARE_BIN
        assert "-rn" in captured["cmd"]


def test_cached_hf_snapshot_path_resolves_refs_main(monkeypatch, tmp_path):
    """`hub.cached` must resolve a cached id by reading refs/main
    and returning the matching snapshot. Needed because loading an HF id
    directly offline is unreliable across transformers versions - we always
    hand the worker the resolved path."""
    cache = tmp_path / "hf"
    model = cache / "hub" / "models--org--mini"
    rev = "deadbeef" * 4
    make_model(model / "snapshots" / rev)
    make_model(model / "snapshots" / "an-older-one")
    (model / "refs").mkdir()
    (model / "refs" / "main").write_text(rev)
    s = load_server(monkeypatch, tmp_path, HF_HOME=str(cache))
    assert s.hub.cached("org/mini") == model / "snapshots" / rev
    # Unknown id -> None
    assert s.hub.cached("org/not-cached") is None


def test_rewrite_hf_ids_to_local_paths(monkeypatch, tmp_path):
    cache = tmp_path / "hf"
    model = cache / "hub" / "models--org--cached"
    rev = "abc1234567890abc"
    make_model(model / "snapshots" / rev)
    (model / "refs").mkdir()
    (model / "refs" / "main").write_text(rev)
    s = load_server(monkeypatch, tmp_path, HF_HOME=str(cache), MERGESE_ALLOW_LOCAL_PATHS="1")
    cached, local = (s.refs.model_source(ref, None) for ref in ("org/cached", str(make_model(tmp_path / "already_here"))))
    job = s.jobs.Job(id="0" * 12, kind="merge", args=[(None, cached), (None, local), ("--trim-percentile", "20")],
                     sources=[cached, local])
    job.folder.mkdir()
    out = s.worker._Output(job)
    monkeypatch.setattr(s.worker, "_ask_hub", lambda job, out, wanted: [
        {"problem": "Hugging Face could not be reached.", "use_kept": item["kept"], "for_operator": False} for item in wanted])
    [note], versions = s.worker._fetch(job, out)
    assert "copy of org/cached that was here already" in note and versions == {"org/cached": rev}
    command = s.worker._command(job, s.worker._arguments(job, out))
    assert command[len(s.config.MERGESE_BIN):] == [
        "merge",
        "--trim-percentile=20",             # a number stays a number
        f"--json-out={job.result_path}",
        "--",
        str(model / "snapshots" / rev),     # an id becomes its local snapshot
        "in/already_here",                  # a folder of this server gets a name without its path
    ]
    # Not there and not to be had: say so rather than let the tool look for it.
    job = s.jobs.Job(id="1" * 12, kind="merge", sources=[s.refs.model_source("org/not-cached", None), cached])
    job.folder.mkdir()
    with pytest.raises(s.worker._Failed, match="Hugging Face could not be reached"):
        s.worker._fetch(job, s.worker._Output(job))


# ---- ONNX preflight now covers onnx AND onnxscript ---------------------

@pytest.mark.parametrize("missing", ["onnx", "onnxscript"])
def test_cmd_export_preflights_both_onnx_deps(monkeypatch, tmp_path, missing):
    """A missing `onnx` OR `onnxscript` package must raise a short Click
    UsageError up front, not a 30-line torch traceback. Each is pre-flighted
    independently."""
    import click.testing
    from mergese import cli
    runner = click.testing.CliRunner()

    # Build a stub HF dir so the resolver doesn't bail before preflight.
    model_dir = tmp_path / "fake_model"; model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"bert"}')
    (model_dir / "model.safetensors").write_bytes(b"\x00" * 16)

    monkeypatch.setitem(sys.modules, missing, None)     # as if it were not installed
    r = runner.invoke(cli, [
        "export", str(model_dir),
        "--format", "onnx",
        "--output", str(tmp_path / "out.onnx"),
    ])
    assert r.exit_code != 0
    assert re.search(rf"Error: ONNX export needs the Python package.* pip install .*\b{missing}\b", r.output), r.output


# ---- job endpoints must auth BEFORE JOBS.get() --------------------------
#
# Stress testing showed an unauthenticated caller could tell existing from
# nonexistent job IDs by the 401-vs-404 split. The handler now authenticates
# first, so both unauth probes return 401 regardless of id existence.

@pytest.mark.parametrize("suffix", ["", "/log", "/result", "/stream", "/download"])
def test_job_endpoints_401_without_auth_regardless_of_id(monkeypatch, tmp_path, suffix):
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH="1",
                    MERGESE_ADMIN_TOKEN="t")
    client = s.app.app.test_client()
    r_missing  = client.get(f"/api/jobs/does-not-exist{suffix}")
    r_random   = client.get(f"/api/jobs/{'f' * 12}{suffix}")
    # Both must be 401 (not a 404-vs-401 oracle). We don't assert the body
    # text so the test survives Flask's abort(401) default page just as well
    # as the Flask-CORS wrapped version.
    assert r_missing.status_code == 401, r_missing.get_data(as_text=True)
    assert r_random.status_code  == 401, r_random.get_data(as_text=True)


def test_job_cancel_401_without_auth(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH="1",
                    MERGESE_ADMIN_TOKEN="t")
    client = s.app.app.test_client()
    r = client.post("/api/jobs/does-not-exist/cancel")
    assert r.status_code == 401, r.get_data(as_text=True)


# ---- CORS whitelist (no Origin reflection) ------------------------------

def test_cors_rejects_unknown_origin(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH="1",
                    MERGESE_ADMIN_TOKEN="t")
    client = s.app.app.test_client()
    r = client.get("/api/health", headers={"Origin": "https://evil.example"})
    # Flask-CORS omits Access-Control-Allow-Origin when the origin isn't on
    # the whitelist. The one case it DOES set it to is the allowed origin.
    assert r.headers.get("Access-Control-Allow-Origin") in (None, "https://mergese.usask.ca"), \
        f"CORS reflected an unlisted origin: {r.headers.get('Access-Control-Allow-Origin')}"


def test_cors_accepts_official_origin(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH="1",
                    MERGESE_ADMIN_TOKEN="t")
    client = s.app.app.test_client()
    r = client.get("/api/health", headers={"Origin": "https://mergese.usask.ca"})
    assert r.headers.get("Access-Control-Allow-Origin") == "https://mergese.usask.ca"


@pytest.mark.parametrize("origin, site", [
    ("http://some-page.example", "cross-site"), ("http://localhost:3000", "same-site"), ("null", "cross-site"),
    (None, "cross-site")])
def test_other_web_pages_cannot_change_anything(monkeypatch, tmp_path, origin, site):
    """Without sign-in, nobody needs a token. A page that a researcher had open in Firefox or Safari could start jobs and
    store files on their computer."""
    s = load_server(monkeypatch, tmp_path)
    client, asked = s.app.app.test_client(), {"Sec-Fetch-Site": site, **({"Origin": origin} if origin else {})}
    model = upload(client, "/api/uploads", zipped(model_files()), "mine.zip").get_json()["ref"]
    for answer in (client.post("/api/inspect", data=json.dumps({"models": [model] * 2}), headers=asked),
                   upload(client, "/api/datasets", b"code,label\nx,1\n", "rows.csv", headers=asked),
                   client.delete(model.replace("upload://", "/api/uploads/"), headers=asked)):
        assert answer.status_code == 403 and "web page at another address" in answer.get_json()["error"]
    library = client.get("/api/library").get_json()
    assert [u["ref"] for u in library["uploads"]] == [model] and not library["datasets"]["uploads"] and not s.jobs.JOBS


def test_a_link_on_another_web_page_opens_mergese(monkeypatch, tmp_path):
    """Only changes are refused, or people who follow a link from a paper or a search would see an error."""
    client = load_server(monkeypatch, tmp_path).app.app.test_client()
    for address in ("/", "/js/main.js", "/api/health", "/api/library"):
        assert client.get(address, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 200


@pytest.mark.parametrize("setting", ["https://Tools.Example.edu/, https://other.example", "https://tools.example.edu:443", "*"])
def test_who_else_can_change_something(monkeypatch, tmp_path, setting):
    s = load_server(monkeypatch, tmp_path, MERGESE_CORS_ORIGINS=setting)
    client = s.app.app.test_client()
    for asked in ({},                                                                       # programs do not say it
                  {"Origin": "http://localhost", "Sec-Fetch-Site": "same-origin"},          # the page of this server
                  {"Origin": "https://mergese.usask.ca", "Sec-Fetch-Site": "cross-site"},   # those that may read, too
                  {"Origin": "http://localhost:5173", "Sec-Fetch-Site": "cross-site"},
                  {"Origin": "https://tools.example.edu", "Sec-Fetch-Site": "cross-site"}):
        answer = upload(client, "/api/datasets", b"code,label\nx,1\n", "rows.csv", headers=asked)
        assert answer.status_code == 200, (asked, answer.get_data(as_text=True))
        if asked.get("Sec-Fetch-Site") == "cross-site":
            assert answer.headers["Access-Control-Allow-Origin"] == asked["Origin"]


def test_a_page_whose_name_leads_here_is_a_new_visitor(monkeypatch, tmp_path):
    """The browser takes MergeSE for a part of that page. So with sign-in it can ask for a token, like everybody."""
    make_model(tmp_path / "ckpts" / "a")
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=1, MERGESE_CHECKPOINTS=tmp_path / "ckpts")
    client, me = visitor(s)
    assert upload(client, "/api/uploads", zipped(model_files()), "mine.zip", headers=me).status_code == 200
    page = {"Origin": "http://some-page.example", "Sec-Fetch-Site": "same-origin", "Host": "some-page.example"}
    page["Authorization"] = f"Bearer {client.post('/api/v1/anon-token', headers=page).get_json()['token']}"
    library = client.get("/api/library", headers=page).get_json()
    assert [m["ref"] for m in library["server"]] == ["server://a"] and not library["uploads"]
    assert client.post("/api/export", headers=page, json={"model": "server://a"}).status_code == 202


# ---- malformed zip -> 400, not 500 ------------------------------------

def test_malformed_zip_upload_returns_400(monkeypatch, tmp_path):
    """A client posting non-zip bytes under 'file' used to return 500; now 400."""
    s = load_server(monkeypatch, tmp_path)  # auth disabled: single-tenant mode
    client = s.app.app.test_client()
    # 'this is not a zip' - no PK\x03\x04 magic
    r = client.post(
        "/api/uploads",
        data={"file": (io.BytesIO(b"not a zip at all"), "broken.zip")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400, r.get_data(as_text=True)
    body = r.get_json() or {}
    assert "malformed zip" in body.get("error", "").lower()


def test_bad_crc_zip_upload_returns_400(monkeypatch, tmp_path):
    """A zip with an intact central directory but corrupted member body must
    still return 400 (not 500). The CRC failure fires during extraction, not
    opening - the previous fix only covered the opening path."""
    s = load_server(monkeypatch, tmp_path)
    # Build a legal ZIP with STORED compression, then flip a byte in the
    # stored file data so the CRC header no longer matches the content.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("config.json", '{"model_type": "bert"}')
        zf.writestr("model.safetensors", safetensors())
    raw = bytearray(buf.getvalue())
    # The stored file bytes begin after the local file header (30B fixed +
    # filename). "config.json" is 11 chars, so the content starts at byte 41.
    # Flip the first byte of the content.
    raw[41] ^= 0xFF
    client = s.app.app.test_client()
    r = client.post(
        "/api/uploads",
        data={"file": (io.BytesIO(bytes(raw)), "bad-crc.zip")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400, r.get_data(as_text=True)
    body = r.get_json() or {}
    err = body.get("error", "").lower()
    assert "malformed zip" in err or "crc" in err, err


def test_sse_cap_clamps_override_to_pool_size(monkeypatch, tmp_path):
    """Setting MERGESE_MAX_SSE_STREAMS higher than the thread pool minus two
    gets clamped so non-stream requests always have a thread."""
    s = load_server(monkeypatch, tmp_path,
                    MERGESE_THREADS="8",
                    MERGESE_MAX_SSE_STREAMS="100")
    assert s.config.MAX_SSE_STREAMS == 6, \
        f"expected clamp to threads-2=6, got {s.config.MAX_SSE_STREAMS}"


def test_sse_cap_default_tracks_mergese_threads(monkeypatch, tmp_path):
    """The default cap must follow MERGESE_THREADS, not GUNICORN_THREADS,
    because deploy/gunicorn.conf.py reads MERGESE_THREADS."""
    s = load_server(monkeypatch, tmp_path, MERGESE_THREADS="8")
    assert s.config.MAX_SSE_STREAMS == 6, \
        f"default should be threads-2=6, got {s.config.MAX_SSE_STREAMS}"


# ---- list/delete race ------------------------------------------------

def test_list_tolerates_deleted_entries(monkeypatch, tmp_path):
    """Simulate a child dir disappearing between iterdir() and stat().

    We can't easily inject a race from pytest, but the helpers used by the
    listing endpoints must themselves tolerate FileNotFoundError. We call
    them directly on a root containing a dir that we rmdir() mid-iteration.
    """
    s = load_server(monkeypatch, tmp_path)
    import shutil
    # load_server seeds MERGESE_UPLOADS at tmp_path/uploads, so use a sibling.
    root = tmp_path / "race_scratch"
    root.mkdir()
    (root / "a").mkdir()
    (root / "b").mkdir()
    (root / "a" / "data.txt").write_text("x")
    (root / "b" / "data.txt").write_text("y")

    # Baseline: both appear.
    entries = s.storage._safe_sorted_by_mtime(root)
    assert len(entries) == 2

    # Delete one, call again - no exception.
    shutil.rmtree(root / "a")
    entries = s.storage._safe_sorted_by_mtime(root)
    assert len(entries) == 1

    # Delete the root itself (extreme case). Returns [].
    shutil.rmtree(root)
    assert s.storage._safe_sorted_by_mtime(root) == []


# ---- SSE semaphore caps concurrent streams ---------------------------

def test_sse_stream_cap_rejects_overflow_with_429(monkeypatch, tmp_path):
    """When the SSE semaphore is exhausted, further /stream requests get 429."""
    # Set a tiny cap so we can exhaust it synchronously.
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH="0",
                    MERGESE_MAX_SSE_STREAMS="1")

    # Seed JOBS with a fake running job that has a log file.
    jid = "deadbeef1234"
    job = s.jobs.Job(id=jid, kind="merge", status="running")
    job.folder.mkdir()
    job.log_path.write_text("hello\n")

    with s.jobs.JOBS_LOCK:
        s.jobs.JOBS[jid] = job

    # Take the single slot without consuming the generator.
    assert s.web._LONG.acquire(blocking=False)

    try:
        client = s.app.app.test_client()
        r = client.get(f"/api/jobs/{jid}/stream")
        assert r.status_code == 429, r.get_data(as_text=True)
        body = r.get_json() or {}
        assert "too many open log streams" in body.get("error", "")
    finally:
        s.web._LONG.release()


# ---- download refused for pending jobs -------------------------------

def test_download_refused_when_job_not_done(monkeypatch, tmp_path):
    """A download request for a non-completed job must return 409, not stream
    an empty zip that gets cached."""
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH="0")

    jid = "f00dbabe4321"

    with s.jobs.JOBS_LOCK:
        s.jobs.JOBS[jid] = s.jobs.Job(id=jid, kind="merge", status="running")

    client = s.app.app.test_client()
    r = client.get(f"/api/jobs/{jid}/download")
    assert r.status_code == 409, r.get_data(as_text=True)
    body = r.get_json() or {}
    assert "only available for completed jobs" in body.get("error", "")
