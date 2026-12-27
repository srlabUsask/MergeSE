"""Ownership and scoping tests for the web server.

These exercise the per-caller isolation of uploads, dataset uploads, job
artifacts, and the refs.model_source / refs.dataset_source gates - without
needing a running Flask server or any real checkpoints. They also pin the
preset catalogue to refs the server will actually accept.
"""
import json
from pathlib import Path

import pytest

from test_server_support import ROOT, finished, load_server, make_model

pytest.importorskip("flask")


def _make_hf_dir(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text("{}")
    (d / "model.safetensors").write_bytes(b"\x00" * 16)


# ---- owner helpers -----------------------------------------------------------

def test_owner_roundtrip(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    d = tmp_path / "x"
    d.mkdir()
    s.storage._write_owner(d, "alice")
    assert s.storage._read_owner(d) == "alice"


def test_owns_when_auth_off(monkeypatch, tmp_path):
    """When owner=None (auth disabled), every dir is accessible."""
    s = load_server(monkeypatch, tmp_path)
    d = tmp_path / "x"
    d.mkdir()
    # No owner file, auth off -> accessible
    assert s.storage._owns(d, None) is True
    s.storage._write_owner(d, "alice")
    assert s.storage._owns(d, None) is True  # still accessible when auth off


def test_owns_requires_match_when_auth_on(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    d = tmp_path / "x"
    d.mkdir()
    # No owner file at all - a public deployment should NOT grant access.
    assert s.storage._owns(d, "alice") is False
    s.storage._write_owner(d, "alice")
    assert s.storage._owns(d, "alice") is True
    assert s.storage._owns(d, "bob") is False


# ---- refs.model_source ownership ---------------------------------------------

def test_resolve_upload_refuses_other_owner(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    token = "abc123def456"
    d = s.config.UPLOADS_ROOT / token
    _make_hf_dir(d)
    s.storage._write_owner(d, "alice")

    # Owner can resolve the ref.
    assert s.refs.model_source(f"upload://{token}", owner="alice").path == d.resolve()

    # Non-owner gets a "not found" error that does not leak existence.
    with pytest.raises(ValueError) as ei:
        s.refs.model_source(f"upload://{token}", owner="bob")
    assert "not found" in str(ei.value).lower()


def test_resolve_upload_allows_everyone_when_auth_off(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    token = "abc123def456"
    d = s.config.UPLOADS_ROOT / token
    _make_hf_dir(d)
    s.storage._write_owner(d, "alice")

    # owner=None (auth disabled / trusted single-tenant mode) -> accessible.
    assert s.refs.model_source(f"upload://{token}", owner=None).path == d.resolve()


def test_resolve_job_ref_refuses_other_owner(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    jid = "abcdef123456"
    root = s.config.ARTIFACTS_ROOT / jid
    merged = root / "merged"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}")
    (merged / "model.safetensors").write_bytes(b"weights")
    s.storage._write_owner(root, "alice")

    assert s.refs.model_source(f"job://{jid}", owner="alice").path == merged.resolve()
    with pytest.raises(ValueError) as ei:
        s.refs.model_source(f"job://{jid}", owner="bob")
    assert "not found" in str(ei.value).lower()


def test_resolve_dataset_refuses_other_owner(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    token = "ds_abcdef12"
    d = s.config.DATASET_UPLOADS_ROOT / token
    d.mkdir(parents=True)
    (d / "data.csv").write_text("code,label\nfoo,1\n")
    s.storage._write_owner(d, "alice")

    assert s.refs.dataset_source(f"dataset://{token}", owner="alice").path == (d / "data.csv").resolve()
    with pytest.raises(ValueError) as ei:
        s.refs.dataset_source(f"dataset://{token}", owner="bob")
    assert "not found" in str(ei.value).lower()


# ---- bundled refs are globally accessible -----------------------------------

def test_bundled_dataset_not_scoped_by_owner(monkeypatch, tmp_path):
    """Bundled benchmarks ship with the server and are not per-caller."""
    s = load_server(monkeypatch, tmp_path)
    idx = s.config.BENCHMARKS_ROOT / "index.json"
    if not idx.exists():
        pytest.skip("no bundled benchmarks index on disk")
    data = json.loads(idx.read_text())
    bundled = data.get("benchmarks") or []
    if not bundled:
        pytest.skip("empty bundled benchmarks index")
    name = bundled[0]["name"]
    for who in (None, "alice", "bob"):
        s.refs.dataset_source(f"bundled://{name}", owner=who)


# ---- preset catalogue is served with refs the resolver accepts --------------

def test_presets_only_use_resolvable_model_refs():
    """Every model ref shipped in a preset must be one `refs.model_source`
    will accept at request time. Historically a few presets shipped with
    `./checkpoints/<name>` fs paths that only existed on the author's dev
    box - the public server rejected them with 400 the moment the user hit
    "Merge". Pin this never regresses."""
    presets_path = ROOT / "server" / "presets.json"
    data = json.loads(presets_path.read_text())
    bad = []
    for p in data["presets"]:
        body = p.get("body", {})
        refs = list(body.get("models") or [])
        if body.get("base"):
            refs.append(body["base"])
        for ref in refs:
            # Disallow relative or absolute fs paths - the server will not
            # resolve them without MERGESE_ALLOW_LOCAL_PATHS=1, which the
            # public deployment never enables.
            if ref.startswith(("./", "../", "/")) or "\\" in ref:
                bad.append((p["id"], ref))
    assert not bad, f"presets reference non-resolvable paths: {bad}"


# ---- security headers --------------------------------------------------------

def test_security_headers_on_api_response(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    client = s.app.app.test_client()
    r = client.get("/api/health")
    assert r.status_code == 200
    assert "Content-Security-Policy" in r.headers
    assert "challenges.cloudflare.com" in r.headers["Content-Security-Policy"]
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    assert r.headers.get("X-Frame-Options") == "DENY"
    assert "frame-ancestors" in r.headers["Content-Security-Policy"]


# ---- library scoping ---------------------------------------------------------

def test_library_scopes_uploads_to_caller(monkeypatch, tmp_path):
    """With auth on, /api/library only lists uploads owned by the caller.
    Also covers the earlier regression where it listed every anonymous
    visitor's uploads to every anonymous visitor."""
    s = load_server(monkeypatch, tmp_path,
                    MERGESE_REQUIRE_AUTH="1",
                    MERGESE_AUTH_DB=str(tmp_path / "auth.db"),
                    MERGESE_AUTH_SECRET="test-secret")

    store = s.web.store()
    alice_cid, alice_key = store.mint_key(email="alice@example.com")
    bob_cid, _bob_key = store.mint_key(email="bob@example.com")

    for cid, token in [(alice_cid, "aaaaaaaaaaaa"), (bob_cid, "bbbbbbbbbbbb")]:
        d = s.config.UPLOADS_ROOT / token
        _make_hf_dir(d)
        s.storage._write_owner(d, cid)

    client = s.app.app.test_client()
    r = client.get("/api/library", headers={"Authorization": f"Bearer {alice_key}"})
    assert r.status_code == 200
    refs = {u["ref"] for u in r.get_json()["uploads"]}
    assert refs == {"upload://aaaaaaaaaaaa"}
    assert "upload://bbbbbbbbbbbb" not in refs


def test_upload_delete_rejects_cross_tenant(monkeypatch, tmp_path):
    """One caller must not be able to delete another caller's upload by
    guessing / scraping the token."""
    s = load_server(monkeypatch, tmp_path,
                    MERGESE_REQUIRE_AUTH="1",
                    MERGESE_AUTH_DB=str(tmp_path / "auth.db"),
                    MERGESE_AUTH_SECRET="test-secret")

    store = s.web.store()
    alice_cid, _alice_key = store.mint_key(email="alice@example.com")
    _bob_cid, bob_key = store.mint_key(email="bob@example.com")

    token = "aaaaaaaaaaaa"
    d = s.config.UPLOADS_ROOT / token
    _make_hf_dir(d)
    s.storage._write_owner(d, alice_cid)

    client = s.app.app.test_client()
    r = client.delete(f"/api/uploads/{token}",
                      headers={"Authorization": f"Bearer {bob_key}"})
    # 404 (not 403) so bob can't probe for alice's tokens.
    assert r.status_code == 404
    # Alice's dir is still intact.
    assert d.exists()


# ---- hf:// prefix must not accept absolute-path smuggling -------------------

def test_hf_prefix_rejects_absolute_path(monkeypatch, tmp_path):
    """`hf:///tmp/evil` previously returned `/tmp/evil` verbatim, bypassing
    ALLOW_LOCAL_PATHS=0. The resolver must verify the remainder is a valid
    HuggingFace org/name id."""
    s = load_server(monkeypatch, tmp_path)  # ALLOW_LOCAL_PATHS default off
    for bad in ("hf:///tmp/evil", "hf:////etc/passwd", "hf://../../etc"):
        with pytest.raises(ValueError, match="HuggingFace Hub id"):
            s.refs.model_source(bad, None)
    # Well-formed hf:// still works.
    assert s.refs.model_source("hf://microsoft/codebert-base", None).hub_model == "microsoft/codebert-base"


# ---- path containment must be component-aware -------------------------------

def test_server_prefix_rejects_sibling_dir(monkeypatch, tmp_path):
    """`server://../checkpoints_private` previously resolved outside the
    allowed root because str.startswith on `/root/checkpoints` matched
    `/root/checkpoints_private`. Switch to Path.relative_to catches it."""
    allowed = tmp_path / "checkpoints"; allowed.mkdir()
    sibling = tmp_path / "checkpoints_private"; sibling.mkdir()
    (sibling / "config.json").write_text("{}")
    s = load_server(monkeypatch, tmp_path, MERGESE_CHECKPOINTS=str(allowed))
    with pytest.raises(ValueError, match="escapes checkpoints root"):
        s.refs.model_source("server://../checkpoints_private", None)


def test_server_dataset_prefix_rejects_sibling_dir(monkeypatch, tmp_path):
    allowed = tmp_path / "datasets"; allowed.mkdir()
    sibling = tmp_path / "datasets_private"; sibling.mkdir()
    (sibling / "secret.csv").write_text("code,label\nx,1")
    s = load_server(monkeypatch, tmp_path, MERGESE_DATASETS=str(allowed))
    with pytest.raises(ValueError, match="escapes datasets root"):
        s.refs.dataset_source("server-dataset://../datasets_private/secret.csv", None)


def test_what_the_operator_linked_can_be_used(monkeypatch, tmp_path):
    """Large models often live on another disk, with a link in MERGESE_CHECKPOINTS. The library showed them, but
    every job with one was refused."""
    make_model(tmp_path / "disk/big", num_labels=2)
    (tmp_path / "disk/rows.csv").write_text("code,label\nx,1\n")
    for folder, link, target in (("checkpoints", "linked", "disk/big"), ("datasets", "linked.csv", "disk/rows.csv")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / link).symlink_to(tmp_path / target)
    s = load_server(monkeypatch, tmp_path, MERGESE_CHECKPOINTS=tmp_path / "checkpoints", MERGESE_DATASETS=tmp_path / "datasets")
    client = s.app.app.test_client()
    library = client.get("/api/library").get_json()
    model, data = library["server"][0]["ref"], library["datasets"]["server"][0]["ref"]
    assert (model, data) == ("server://linked", "server-dataset://linked.csv")
    job = client.post("/api/evaluate", json={"model": model, "dataset_ref": data}).get_json()["job_id"]
    assert finished(client, job)["status"] == "done"
    result = client.get(f"/api/jobs/{job}/result").get_json()["result"]
    assert (result["model"], result["dataset"]) == (model, data)
    # That is up to the operator. A visitor still gets nowhere by way of a name.
    for name in ("linked/../../disk/big", "../disk/big", str(tmp_path / "disk/big"), "/", "", "."):
        with pytest.raises(ValueError):
            s.refs.model_source(f"server://{name}", None)
    for name in ("../disk/rows.csv", "linked.csv/../../disk/rows.csv", str(tmp_path / "disk/rows.csv")):
        with pytest.raises(ValueError):
            s.refs.dataset_source(f"server-dataset://{name}", None)


# ---- malformed JSON body (list, string, number) must 400 --------------------

def test_json_body_rejects_non_object(monkeypatch, tmp_path):
    s = load_server(monkeypatch, tmp_path)
    client = s.app.app.test_client()
    for payload in (["bad"], "bad", 42, True, None):
        import json as _json
        body = _json.dumps(payload) if payload is not None else "null"
        for ep in ("/api/inspect", "/api/merge", "/api/evaluate", "/api/export"):
            r = client.post(ep, data=body, content_type="application/json")
            # Expect 400 with a JSON error - never 500 and never HTML.
            assert r.status_code in (400,), f"{ep} with {body!r} gave {r.status_code}"
            assert r.content_type.startswith("application/json"), f"{ep} not JSON"


# ---- cancel of a pending job must mark it cancelled -------------------------

def test_cancel_pending_job(monkeypatch, tmp_path):
    """Previously `cancel` on a pending job returned {ok:false,status:pending}
    because no process existed yet. The new handler marks the job cancelled
    and takes it out of the queue."""
    s = load_server(monkeypatch, tmp_path)
    # Hand-build a pending Job in JOBS and attempt to cancel it.
    jid = "abc123def456"
    (s.config.ARTIFACTS_ROOT / jid).mkdir(parents=True, exist_ok=True)
    job = s.jobs.Job(id=jid, kind="merge")
    with s.jobs.JOBS_LOCK:
        s.jobs.JOBS[jid] = job
    client = s.app.app.test_client()
    r = client.post(f"/api/jobs/{jid}/cancel")
    assert r.status_code == 200
    body = r.get_json()
    assert body["ok"] is True and body["status"] == "cancelled"
    assert s.jobs.JOBS[jid].status == "cancelled"
    assert s.jobs.JOBS[jid].finished_at is not None


# ---- hf:// must reject dot-component path smuggling -------------------------

def test_hf_prefix_rejects_relative_path_components(monkeypatch, tmp_path):
    """Regex that let `.` / `..` through as namespace components allowed
    hf://../secret -> ../secret to leak out of the resolver. Tighten to a
    strict HF-component regex that requires each component start with an
    alphanumeric / underscore / hyphen (not a dot)."""
    s = load_server(monkeypatch, tmp_path)
    for bad in ("hf://../secret", "hf://./secret", "hf://.", "hf://..",
                "hf://../../etc/passwd", "hf://foo/./bar", "hf://foo/../bar"):
        with pytest.raises(ValueError, match="HuggingFace Hub id"):
            s.refs.model_source(bad, None)
    # Legit ids with dots inside a component are still fine (model-y.1 etc).
    assert s.refs.model_source("hf://microsoft/codebert-base", None).hub_model == "microsoft/codebert-base"
    assert s.refs.model_source("hf://org_x/model-y.1", None).hub_model == "org_x/model-y.1"


# ---- invalid field types inside a dict body must 400 ------------------------

def test_json_body_rejects_bad_field_types(monkeypatch, tmp_path):
    """`{"models": 42}` previously 500'd because the handler did `len(42)` on
    an int. Per-field validators now return structured 400 responses."""
    s = load_server(monkeypatch, tmp_path)
    client = s.app.app.test_client()
    bad_payloads = {
        "/api/inspect": [
            {"models": 42},
            {"models": [1, 2]},             # list of non-strings
            {"models": ["a", "b"], "base": 7},
        ],
        "/api/merge": [
            {"models": 42, "base": "org/x"},
            {"models": ["a", "b"], "base": "org/x", "method": "nonsense"},
            {"models": ["a", "b"], "base": "org/x", "trim_percentile": "high"},
        ],
        "/api/evaluate": [
            {"model": 42},
            {"model": "org/x", "batch_size": "one"},
            {"model": "org/x", "metric": "oops"},
        ],
        "/api/export": [
            {"model": 42},
            {"model": "org/x", "format": "parquet"},  # unknown enum
        ],
    }
    for ep, payloads in bad_payloads.items():
        for body in payloads:
            r = client.post(ep, json=body, content_type="application/json")
            assert r.status_code == 400, f"{ep} with {body!r} returned {r.status_code}"
            assert r.content_type.startswith("application/json")
            msg = r.get_json()["error"]
            # Message should mention the bad field, not just "bad request".
            assert any(k in msg for k in body.keys()) or "format" in msg or "metric" in msg


# ---- dataset_ref type + NaN numerics ----------------------------------------

def test_evaluate_rejects_non_string_dataset_ref(monkeypatch, tmp_path):
    """`{"model": "org/x", "dataset_ref": 42}` previously 500'd because
    api_evaluate read dataset_ref via raw body.get and passed an int into
    resolve_dataset_ref's string ops. Validate as a string first."""
    s = load_server(monkeypatch, tmp_path)
    client = s.app.app.test_client()
    for bad in (42, ["bundled://bigclonebench"], {"ref": "x"}, 3.14):
        r = client.post("/api/evaluate",
                        json={"model": "org/x", "dataset_ref": bad},
                        content_type="application/json")
        assert r.status_code == 400, f"dataset_ref={bad!r} -> {r.status_code}"
        assert "dataset_ref" in r.get_json()["error"]


def test_number_fields_reject_nan_and_inf(monkeypatch, tmp_path):
    """`batch_size: NaN` previously reached `int(NaN)` and 500'd. NaN/Inf
    pass the type check AND skate past range comparisons (all comparisons
    with NaN are False), so the finiteness check has to be explicit."""
    s = load_server(monkeypatch, tmp_path)
    client = s.app.app.test_client()
    import math as _m
    for bad in (_m.nan, _m.inf, -_m.inf):
        r = client.post("/api/evaluate",
                        json={"model": "org/x", "batch_size": bad},
                        content_type="application/json")
        assert r.status_code == 400, f"batch_size={bad!r} -> {r.status_code}"
        err = r.get_json()["error"].lower()
        assert "batch_size" in err and ("finite" in err or "nan" in err.lower() or "inf" in err.lower())
    # Fractional values for int fields are also rejected (3.14 -> int(3.14)=3
    # would silently truncate).
    r = client.post("/api/evaluate",
                    json={"model": "org/x", "batch_size": 3.14},
                    content_type="application/json")
    assert r.status_code == 400
    assert "integer" in r.get_json()["error"].lower()


# ---- many requests at the same moment --------------------------------------

def test_atomic_admission_respects_queue_cap(monkeypatch, tmp_path):
    """_capacity_response + _reserve + _new_job wasn't atomic, so N
    concurrent requests all passed the capacity check before any inserted.
    `_admit_job` folds those into one critical section; the queue cap must
    now hold under racing admissions."""
    import threading
    s = load_server(monkeypatch, tmp_path,
                    MERGESE_MAX_CONCURRENT="2",
                    MERGESE_MAX_QUEUE="4")
    admitted, rejected = [], []
    errors = []

    def _one():
        try:
            admitted.append(s.jobs._admit_job(None, None, "inspect"))
        except s.jobs._CapacityError:
            rejected.append(1)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=_one) for _ in range(20)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert not errors, f"unexpected exceptions: {errors}"
    assert len(admitted) == 4, f"queue cap=4; got {len(admitted)} admitted"
    assert len(admitted) + len(rejected) == 20


def test_atomic_admission_respects_per_user_cap(monkeypatch, tmp_path):
    """Per-user active-slot limit raced the JOBS insert, so one key could
    overshoot its tier.max_active (observed 7/3 under pressure). Atomic
    admission must hold the cap per owner."""
    import threading
    s = load_server(monkeypatch, tmp_path,
                    MERGESE_REQUIRE_AUTH="1",
                    MERGESE_AUTH_DB=str(tmp_path / "auth.db"),
                    MERGESE_AUTH_SECRET="test-secret",
                    MERGESE_ANON_MAX_ACTIVE="3",
                    MERGESE_KEY_MAX_ACTIVE="3",
                    MERGESE_KEY_DAILY_JOBS="1000",
                    MERGESE_MAX_QUEUE="100")

    store = s.web.store()
    _cid, key = store.mint_key(email="alice@local")

    admitted, rejected = [], []
    errors = []

    def _one():
        try:
            alice = store.authenticate(api_key=key, anon_token=None)
            admitted.append(s.jobs._admit_job(alice, store, "inspect"))
        except s.jobs._CapacityError:
            rejected.append(1)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=_one) for _ in range(16)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert not errors, f"unexpected exceptions: {errors}"
    assert len(admitted) == 3, (
        f"KEY_MAX_ACTIVE=3; one key got {len(admitted)} slots")
    # Refused jobs do not count against the budget of the day.
    assert store.usage(store.authenticate(key, None))["jobs_used_today"] == 3


def test_auth_store_sqlite_access_is_serialised(monkeypatch, tmp_path):
    """Concurrent reads on the shared sqlite3 connection surfaced as
    intermittent 401 + sqlite3.InterfaceError. Hammer _client_from_key from
    many threads with a known-good key; every call must succeed."""
    import threading
    s = load_server(monkeypatch, tmp_path,
                    MERGESE_REQUIRE_AUTH="1",
                    MERGESE_AUTH_DB=str(tmp_path / "auth.db"),
                    MERGESE_AUTH_SECRET="test-secret")
    _authmod = s.auth
    store = s.web.store()
    _cid, key = store.mint_key(email="alice@local")

    bad, errs = [], []
    def _hit():
        try:
            c = store.authenticate(api_key=key, anon_token=None)
            if c.client_id != _cid: bad.append(c.client_id)
        except _authmod.AuthError:
            bad.append("autherror")
        except Exception as e:
            errs.append(e)

    threads = [threading.Thread(target=_hit) for _ in range(64)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert not errs, f"sqlite3 raised under concurrency: {errs}"
    assert not bad, f"{len(bad)} valid-key calls failed under concurrency"


def test_download_zip_build_is_atomic(monkeypatch, tmp_path):
    """The download handler built _download.zip at the final path, so
    concurrent requests could stream a half-written file. Build to .part
    + os.replace means every reader sees either absent or complete."""
    import threading, zipfile
    # Every download holds a thread while it lasts, so give each of the 16 below one.
    s = load_server(monkeypatch, tmp_path, MERGESE_THREADS="18")
    # Fake a merge job with a 'merged' dir containing a few files.
    jid = "concur123abc"
    jroot = s.config.ARTIFACTS_ROOT / jid
    merged = jroot / "merged"
    merged.mkdir(parents=True)
    for i in range(4):
        (merged / f"part{i}.bin").write_bytes(b"X" * 1024)
    (merged / "config.json").write_text("{}")

    # Simulate a merge job in JOBS so the handler finds the artifact.
    job = s.jobs.Job(id=jid, kind="merge", status="done")
    with s.jobs.JOBS_LOCK:
        s.jobs.JOBS[jid] = job

    client = s.app.app.test_client()
    sizes = []
    errs = []

    def _grab():
        try:
            r = client.get(f"/api/jobs/{jid}/download")
            # Load entire body (test client allows this safely).
            data = r.get_data()
            sizes.append(len(data))
            with zipfile.ZipFile(__import__("io").BytesIO(data)) as zf:
                assert len(zf.namelist()) == 5, zf.namelist()
        except Exception as e:
            errs.append(e)

    threads = [threading.Thread(target=_grab) for _ in range(16)]
    for t in threads: t.start()
    for t in threads: t.join()
    assert not errs, f"download thread errors: {errs}"
    # Every zip opened cleanly with 5 entries; by that point the sizes should
    # all match too (one atomic build, 16 reads of the same file).
    assert len(set(sizes)) == 1, f"zip sizes diverge: {set(sizes)}"
