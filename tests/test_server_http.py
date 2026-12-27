"""How the server answers: errors, identity, tickets, live logs, and the files of the page."""
import errno
import io
import json
import logging
import os
import socket
import sys
import time
import zipfile
from pathlib import Path

import pytest

from test_server_support import finished, later, load_server, make_model, model_files, upload, visitor, wait_until, zipped

pytest.importorskip("flask")

ADMIN = {"Authorization": "Bearer adm1n"}


@pytest.fixture
def public(monkeypatch, tmp_path):
    """public(MERGESE_X=...) runs a server that asks visitors who they are."""
    for name in ("a", "b", "slow"):
        make_model(tmp_path / "ckpts" / name, num_labels=2)

    def start(**settings):
        return load_server(monkeypatch, tmp_path, **{"MERGESE_REQUIRE_AUTH": 1, "MERGESE_ADMIN_TOKEN": "adm1n",
                                                     "MERGESE_CHECKPOINTS": tmp_path / "ckpts", **settings})
    return start


@pytest.fixture
def local(monkeypatch, tmp_path):
    """The same without sign-in."""
    make_model(tmp_path / "ckpts" / "a", num_labels=2)
    return lambda **settings: load_server(monkeypatch, tmp_path, **{"MERGESE_CHECKPOINTS": tmp_path / "ckpts", **settings})


def is_plain_sentence(text):
    return " " in text and not any(sign in text for sign in ("Traceback", "Error(", "Errno", "Exception", "<", "/home", "None"))


# ---- errors ------------------------------------------------------------------

ADDRESSES = [
    ("GET", "/api", 404), ("GET", "/api/", 404), ("GET", "/api/nope", 404), ("POST", "/api/nope", 404), ("GET", "/api/jobs/x/y", 404),
    ("GET", "/api/merge", 405), ("DELETE", "/api/merge", 405), ("PUT", "/api/uploads", 405), ("DELETE", "/api/library", 405),
    ("POST", "/api/health", 405), ("GET", "/api/jobs/x/cancel", 405), ("GET", "/api/v1/anon-token", 405),
    ("GET", "/api/jobs/000000000000", 404), ("GET", "/api/jobs/000000000000/result", 404),
    ("GET", "/api/jobs/000000000000/log", 404), ("GET", "/api/jobs/000000000000/stream", 404),
    ("GET", "/api/jobs/000000000000/download", 404), ("POST", "/api/jobs/000000000000/cancel", 404),
    ("POST", "/api/jobs/000000000000/download-ticket", 404), ("DELETE", "/api/jobs/000000000000", 404),
    ("DELETE", "/api/uploads/0000000000000000", 404), ("DELETE", "/api/datasets/0000000000000000", 404),
    ("DELETE", "/api/uploads/_datasets", 404), ("DELETE", "/api/uploads/..", 404), ("DELETE", "/api/uploads/.owner", 404),
    ("POST", "/api/merge", 400), ("POST", "/api/uploads", 400), ("POST", "/api/datasets", 400), ("POST", "/api/v1/anon-token", 400),
    ("POST", "/api/v1/keys", 404), ("DELETE", "/api/v1/keys/x", 404),
]


def test_small_requests_are_small(public):
    """Two addresses read up to 3 GB into memory before they looked at them, also from people without a token."""
    client = public().app.app.test_client()
    for path, headers in (("/api/v1/anon-token", None), ("/api/v1/keys", ADMIN), ("/api/merge", None)):
        answer = client.post(path, data=b" " * 2 * 10 ** 6, headers=headers)
        assert answer.status_code == (413 if path != "/api/merge" else 401), path
    assert client.post("/api/v1/anon-token").status_code == 200, "nothing at all is fine"
    assert client.post("/api/v1/keys", headers=ADMIN).status_code == 201


@pytest.mark.parametrize("method, path, status", ADDRESSES)
def test_every_error_under_api_is_json(local, method, path, status):
    answer = local().app.app.test_client().open(path, method=method)
    assert answer.status_code == status, answer.get_data(as_text=True)
    assert answer.content_type == "application/json" and is_plain_sentence(answer.get_json()["error"])
    assert set(answer.get_json()) <= {"error", "hint", "field", "index"}
    assert answer.headers["Cache-Control"] == "no-store"
    if status == 405:
        assert answer.headers["Allow"] in answer.get_json()["hint"]


def test_an_unexpected_problem_is_a_number_not_a_stack_trace(local, monkeypatch, caplog):
    s = local()
    client = s.app.app.test_client()

    def fail(*args):
        raise RuntimeError("/srv/private and other internals")
    monkeypatch.setattr(s.jobs, "visible_to", fail)
    with caplog.at_level(logging.ERROR, logger="mergese"):
        answer = client.get("/api/jobs?token=abc")
    assert answer.status_code == 500 and is_plain_sentence(answer.get_json()["error"])
    assert "private" not in answer.get_data(as_text=True)
    number = answer.get_json()["hint"].rstrip(".").split()[-1]
    assert number in caplog.text and "/srv/private" in caplog.text and "token" not in caplog.text


def test_a_full_disk_is_explained(local, monkeypatch):
    s = local()
    client = s.app.app.test_client()

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(s.uploads, "_unzip", full)
    answer = upload(client, "/api/uploads", zipped(model_files()), "m.zip")
    assert answer.status_code == 507 and "disk" in answer.get_json()["error"]
    assert not list(s.config.INCOMING_ROOT.iterdir())


def test_uploads_need_free_space(local, caplog):
    s = local(MERGESE_MIN_FREE_BYTES=10 ** 18)
    client = s.app.app.test_client()
    answer = upload(client, "/api/uploads", zipped(model_files()), "m.zip")
    assert answer.status_code == 507 and "disk space" in answer.get_json()["error"]
    assert client.post("/api/inspect", json={"models": ["server://a", "server://a"]}).status_code == 507
    assert client.post("/api/inspect", json={"models": 5}).status_code == 400
    refused = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and "refused" in r.getMessage()]
    assert refused == [f"POST {path!r} was refused: {answer.get_json()['error']}"
                       for path in ("/api/uploads", "/api/inspect")], "only the operator can make room"


def test_the_answer_comes_before_the_server_stops_reading(local):
    """On a Unix socket, nginx notices at once that nobody reads any more. Instead of passing on why an upload was refused,
    it said that the server was not running."""
    ours, nginx = socket.socketpair()
    with ours, nginx, ours.makefile("rb") as body:
        answer = local().app.app.test_client().post("/api/nope", environ_overrides={"gunicorn.socket": ours, "wsgi.input": body})
        assert answer.status_code == 404
        nginx.sendall(b"more of the upload")
        answer.close()
        with pytest.raises(BrokenPipeError):        # or gunicorn would wait for the rest
            nginx.sendall(b"even more")


def test_bodies_that_are_too_large(local):
    s = local(MERGESE_MAX_UPLOAD_BYTES=2 * 1024 ** 2)
    client = s.app.app.test_client()
    answer = upload(client, "/api/uploads", b"x" * 3 * 1024 ** 2, "m.zip")
    assert answer.status_code == 413 and "The limit is 2 MB" in answer.get_json()["error"]
    assert "This is too large: 3 MB." in answer.get_json()["error"]
    # Requests without files never need that much.
    answer = client.post("/api/merge", data=b'{"base": "' + b"x" * 1100 * 1024 + b'"}')
    assert answer.status_code == 413 and "The limit is 1 MB" in answer.get_json()["error"]
    answer = client.post("/api/uploads", data={"files": [(io.BytesIO(b"x"), f"{n}.json") for n in range(300)]})
    assert answer.status_code == 413 and "too many parts" in answer.get_json()["error"]


@pytest.mark.parametrize("body", [b"", b"{", b"[]", b'"text"', b"null", b"\xff\xfe", b"[" * 100_000])
def test_bodies_that_are_no_object(local, body):
    client = local().app.app.test_client()
    for path in ("/api/inspect", "/api/merge", "/api/evaluate", "/api/export"):
        answer = client.post(path, data=body, content_type="application/json")
        assert answer.status_code == 400 and is_plain_sentence(answer.get_json()["error"].replace("{\"model\": \"...\"}", ""))


# ---- who is asking -----------------------------------------------------------

PRIVATE = [("GET", "/api/jobs"), ("GET", "/api/v1/limits"), ("GET", "/api/uploads"), ("GET", "/api/datasets"),
           ("GET", "/api/checkpoints"), ("POST", "/api/merge"), ("POST", "/api/uploads"), ("POST", "/api/datasets"),
           ("DELETE", "/api/uploads/0000000000000000"), ("DELETE", "/api/datasets/0000000000000000"),
           ("GET", "/api/jobs/000000000000"), ("GET", "/api/jobs/000000000000/result"), ("GET", "/api/jobs/000000000000/log"),
           ("GET", "/api/jobs/000000000000/stream"), ("GET", "/api/jobs/000000000000/download"),
           ("POST", "/api/jobs/000000000000/cancel"), ("POST", "/api/jobs/000000000000/download-ticket"),
           ("DELETE", "/api/jobs/000000000000")]


def test_expired_and_bad_tokens_are_401_everywhere(public, monkeypatch):
    """Never an empty list: the page would tell people that their work is gone."""
    s = public(MERGESE_ANON_TTL_SEC=100)
    client, me = visitor(s)
    assert client.get("/api/library", headers=me).get_json()["authenticated"] is True
    later(monkeypatch, s, 102)
    for headers in (me, {"Authorization": "Bearer nonsense"}, {"Authorization": "Bearer mse_live_nonsense"},
                    {"Authorization": "Bearer "}, {"Authorization": "Bearer \udc80".encode("utf-8", "replace").decode()}):
        for method, path in [*PRIVATE, ("GET", "/api/library")]:
            if path == "/api/library" and headers["Authorization"] == "Bearer ":
                continue        # no token at all, see the next test
            answer = client.open(path, method=method, headers=headers)
            assert answer.status_code == 401 and is_plain_sentence(answer.get_json()["error"]), (method, path, headers)
    for method, path in PRIVATE:
        assert client.open(path, method=method).status_code == 401, (method, path)


def test_library_without_a_token(public):
    answer = public().app.app.test_client().get("/api/library")
    library = answer.get_json()
    assert answer.status_code == 200 and library["authenticated"] is False
    assert library["datasets"]["bundled"] and library["suggestions"]
    assert library["uploads"] == library["server"] == library["jobs"] == []
    assert library["datasets"]["uploads"] == library["datasets"]["server"] == []


def test_renewal_keeps_the_visitor(public, monkeypatch):
    s = public(MERGESE_ANON_TTL_SEC=100)
    client, me = visitor(s)
    ref = upload(client, "/api/uploads", zipped(model_files()), "mine.zip", headers=me).get_json()["ref"]
    old = me["Authorization"].split()[1]
    later(monkeypatch, s, 102)
    assert client.get("/api/library", headers=me).status_code == 401
    answer = client.post("/api/v1/anon-token", json={"renew": old}).get_json()
    assert answer["renewed"] is True and answer["expires_at"] > time.time() + 102
    library = client.get("/api/library", headers={"Authorization": f"Bearer {answer['token']}"}).get_json()
    assert [u["ref"] for u in library["uploads"]] == [ref]
    # Anything we did not sign, or that is too old, starts a new and empty workspace. It says so.
    long_ago, _ = s.auth.AuthStore(s.config.AUTH_DB, s.web.store()._secret, -49 * 3600).issue_anon_token("anon_x")
    for unknown in ("nonsense", old[:-6] + "AAAAAA", old[4:], "", "ä", long_ago, None):
        fresh = client.post("/api/v1/anon-token", json={"renew": unknown}).get_json()
        assert fresh["renewed"] is False and fresh["token"]
        library = client.get("/api/library", headers={"Authorization": f"Bearer {fresh['token']}"}).get_json()
        assert library["uploads"] == []
    for wrong in (5, ["x"], {"a": 1}):
        assert client.post("/api/v1/anon-token", json={"renew": wrong}).get_json()["field"] == "renew"


def test_visitors_without_a_check_stay_out(public, monkeypatch):
    s = public(MERGESE_TURNSTILE_SECRET="s", MERGESE_TURNSTILE_SITE_KEY="k", MERGESE_ANON_TTL_SEC=100)
    client, asked = s.app.app.test_client(), []

    def verify(secret, response, address):
        asked.append((response, address))
        return {"good": True, "bad": False, "down": None}[response]
    monkeypatch.setattr(s.auth, "verify_turnstile", verify)

    def ask(body, **environ):
        return client.post("/api/v1/anon-token", json=body, environ_base=environ)
    assert client.get("/api/v1/config").get_json()["turnstile_site_key"] == "k"
    assert ask({}).status_code == ask({"cf_turnstile_response": "bad"}).status_code == 403
    assert ask({"cf_turnstile_response": "down"}).status_code == 503
    first = ask({"cf_turnstile_response": "good"}).get_json()
    assert first["renewed"] is False
    asked.clear()
    # Coming back needs no second check, a forged token does.
    later(monkeypatch, s, 102)
    assert ask({"renew": first["token"]}).get_json()["renewed"] is True and not asked
    assert ask({"renew": "forged"}).status_code == 403


def test_address_of_the_visitor(public, monkeypatch):
    """The proxy in front of us tells where a request comes from. Strangers may claim what they like."""
    s = public(MERGESE_TURNSTILE_SECRET="s", MERGESE_TURNSTILE_SITE_KEY="k", MERGESE_TRUSTED_PROXIES="127.0.0.1, 10.0.0.0/8")
    client, seen = s.app.app.test_client(), []
    monkeypatch.setattr(s.auth, "verify_turnstile", lambda secret, response, address: seen.append(address) or True)
    for caller, forwarded, visitor_ in [
        ("127.0.0.1", "203.0.113.5", "203.0.113.5"),
        ("127.0.0.1", "6.6.6.6, 203.0.113.5", "203.0.113.5"),              # the visitor made up the first one
        ("127.0.0.1", "6.6.6.6, 203.0.113.5, 10.1.2.3", "203.0.113.5"),    # two proxies of ours
        ("::ffff:127.0.0.1", "203.0.113.5", "203.0.113.5"),
        ("203.0.113.9", "6.6.6.6", "203.0.113.9"),                         # no proxy of ours
        ("127.0.0.1", "nonsense", "127.0.0.1"),
        ("127.0.0.1", "2001:db8::1", "2001:db8::1"),
        ("", "203.0.113.5", "203.0.113.5"),                                 # nginx, through a unix socket
    ]:
        client.post("/api/v1/anon-token", json={"cf_turnstile_response": "x"}, headers={"X-Forwarded-For": forwarded},
                    environ_base={"REMOTE_ADDR": caller})
        assert seen.pop() == visitor_, (caller, forwarded)
    secure = {"X-Forwarded-Proto": "https"}
    assert "Strict-Transport-Security" in client.get("/api/health", headers=secure, environ_base={"REMOTE_ADDR": "10.1.1.1"}).headers
    assert "Strict-Transport-Security" not in client.get("/api/health", headers=secure, environ_base={"REMOTE_ADDR": "8.8.8.8"}).headers


def test_others_cannot_reach_my_work(public):
    s = public()
    client, me = visitor(s)
    _, other = visitor(s)
    model = upload(client, "/api/uploads", zipped(model_files(num_labels=2)), "m.zip", headers=me).get_json()["ref"]
    data = upload(client, "/api/datasets", b"code,label\nx,1\n", "d.csv", headers=me).get_json()["ref"]
    job = finished(client, client.post("/api/merge", headers=me, json={"models": [model, model], "base": model}).get_json()["job_id"], me)
    for method, path in [("GET", ""), ("GET", "/result"), ("GET", "/log"), ("GET", "/stream"), ("GET", "/download"),
                         ("POST", "/download-ticket"), ("POST", "/cancel"), ("DELETE", "")]:
        assert client.open(f"/api/jobs/{job['id']}{path}", method=method, headers=other).status_code == 404, (method, path)
    assert client.get("/api/jobs", headers=other).get_json()["jobs"] == []
    for ref in (model, job["output"]["ref"]):
        answer = client.post("/api/export", headers=other, json={"model": ref, "format": "huggingface"})
        assert answer.status_code == 400 and "not found" in answer.get_json()["error"]
    answer = client.post("/api/evaluate", headers=other, json={"model": "server://a", "dataset_ref": data})
    assert answer.status_code == 400 and "not found" in answer.get_json()["error"]
    for ref, path in ((model, "uploads"), (data, "datasets")):
        assert client.delete(f"/api/{path}/{ref.partition('://')[2]}", headers=other).status_code == 404
    assert client.get("/api/library", headers=other).get_json()["uploads"] == []
    assert len(client.get("/api/library", headers=me).get_json()["uploads"]) == 1


def test_keys(public):
    s = public()
    client = s.app.app.test_client()
    for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Bearer ädm1n"}):
        assert client.post("/api/v1/keys", headers=headers).status_code == 404
    for wrong in ({"daily_limit": "many"}, {"daily_limit": True}, {"daily_limit": -1}, {"daily_limit": 10 ** 30},
                  {"tier": "king"}, {"tier": 5}, {"email": 5}, []):
        assert client.post("/api/v1/keys", headers=ADMIN, json=wrong).status_code == 400, wrong
    key = client.post("/api/v1/keys", headers=ADMIN, json={"email": "a@b.c", "tier": "approved", "daily_limit": 7})
    assert key.status_code == 201
    mine = {"Authorization": f"Bearer {key.get_json()['api_key']}"}
    assert client.get("/api/v1/limits", headers=mine).get_json()["daily_limit"] == 7
    assert client.delete(f"/api/v1/keys/{key.get_json()['client_id']}", headers=ADMIN).get_json() == {"revoked": True}
    assert client.get("/api/v1/limits", headers=mine).status_code == 403
    assert client.delete("/api/v1/keys/cli_unknown", headers=ADMIN).status_code == 404


def test_no_admin_token_means_no_administrator(public):
    client = public(MERGESE_ADMIN_TOKEN="").app.app.test_client()
    for token in ("", "None", "adm1n"):
        assert client.post("/api/v1/keys", headers={"Authorization": f"Bearer {token}"}).status_code == 404


def test_only_keys(public):
    s = public()
    client, me = visitor(s)
    key = client.post("/api/v1/keys", headers=ADMIN).get_json()["api_key"]
    s = public(MERGESE_DISABLE_ANON=1)
    client = s.app.app.test_client()
    assert client.get("/api/v1/config").get_json()["anon_enabled"] is False
    assert client.post("/api/v1/anon-token", json={}).status_code == 403
    assert client.get("/api/jobs", headers=me).status_code == 403
    assert client.get("/api/jobs", headers={"Authorization": f"Bearer {key}"}).status_code == 200


def test_without_sign_in(local):
    client = local().app.app.test_client()
    assert client.get("/api/v1/limits").get_json()["auth"] == "disabled"
    assert client.get("/api/library").get_json()["authenticated"] is True
    # The page may still send a token from before.
    assert client.get("/api/jobs", headers={"Authorization": "Bearer old"}).status_code == 200


def test_config_and_health(public):
    client = public(MERGESE_UPLOAD_TTL_HOURS=24, MERGESE_ANON_DAILY_JOBS=5, HF_HUB_OFFLINE=1).app.app.test_client()
    config = client.get("/api/v1/config").get_json()
    assert set(config) == {"version", "require_auth", "anon_enabled", "turnstile_required", "turnstile_site_key", "limits", "features"}
    assert config["limits"] == {"max_upload_bytes": 3 * 1024 ** 3, "anon_daily_jobs": 5, "anon_max_active": 2,
                                "job_timeout_sec": 3600, "retention_hours": 24, "hub_dataset_max_rows": 5000}
    assert set(config["features"]) == {"hub_models", "hub_datasets", "torchscript", "onnx"}
    assert config["features"]["hub_models"] is config["features"]["hub_datasets"] is False
    assert client.get("/api/health").get_json() == {"ok": True, "version": "9.8.7"} and config["version"] == "9.8.7"


def test_the_tool_is_asked_only_once(local, monkeypatch):
    """Every question starts a Python process. Docker asks for the health every 30 seconds, visitors all the time."""
    s = local()
    client = s.app.app.test_client()
    client.get("/api/health"), client.get("/api/tasks"), client.get("/api/v1/config")
    monkeypatch.setattr(s.library.subprocess, "run", lambda *a, **k: pytest.fail("a process for every request"))
    for _ in range(3):
        assert client.get("/api/health").get_json()["version"] == "9.8.7"
        assert [t["name"] for t in client.get("/api/tasks").get_json()] == ["clone_detection", "vulnerability_detection"]


@pytest.mark.parametrize("command, words", [
    ("/does/not/exist", "No such file"), (f"{sys.executable} -c 'exit(\"torch is missing\")'", "torch is missing"),
], ids=["not there", "broken"])
def test_a_tool_that_does_not_work(local, caplog, command, words):
    s = local(MERGESE_BIN=command)
    client = s.app.app.test_client()
    assert client.get("/api/health").get_json() == {"ok": True, "version": "unknown"}
    answer = client.get("/api/tasks")
    assert answer.status_code == 503 and "operator" in answer.get_json()["hint"] and answer.headers["Retry-After"]
    assert client.get("/api/v1/config").status_code == client.get("/api/library").status_code == 200
    assert "command line tool does not work, so no job will run" in caplog.text and words in caplog.text


@pytest.mark.skipif(os.geteuid() == 0, reason="nothing is closed to root")
def test_a_folder_that_is_closed_to_the_server(monkeypatch, tmp_path, caplog):
    """Such as lost+found, where MERGESE_CHECKPOINTS is a whole disk. It took the library away from everybody."""
    models, data, shut = tmp_path / "models", tmp_path / "data", tmp_path / "shut"
    make_model(models / "a")
    (data / "sub").mkdir(parents=True)
    shut.mkdir(mode=0)
    for file in (data / "a.csv", data / "sub" / "b.csv"):
        file.write_text("code,label\nx,1\n")
    closed = make_model(models / "lost+found"), data / "sub", make_model(tmp_path / "hf/hub/models--microsoft--codebert-base")
    try:
        for folder, mode in zip(closed, (0, 0o400, 0)):
            folder.chmod(mode)
        client = load_server(monkeypatch, tmp_path, MERGESE_CHECKPOINTS=models, MERGESE_DATASETS=data).app.app.test_client()
        answer = client.get("/api/library")
        assert answer.status_code == 200, answer.get_data(as_text=True)
        assert [m["label"] for m in answer.get_json()["server"]] == ["a"]
        assert [d["label"] for d in answer.get_json()["datasets"]["server"]] == ["a.csv"]
        for body in ({"model": "server://lost+found", "dataset_ref": "server-dataset://a.csv"},
                     {"model": "server://a", "dataset_ref": "server-dataset://sub/b.csv"}):
            answer = client.post("/api/evaluate", json=body)
            assert answer.status_code == 400 and "on this server" in answer.get_json()["error"], answer.get_data(as_text=True)
        for place in (shut, tmp_path / "nowhere"):
            client = load_server(monkeypatch, tmp_path, MERGESE_CHECKPOINTS=place, MERGESE_DATASETS=place).app.app.test_client()
            for _ in range(3):
                answer = client.get("/api/library")
                assert answer.status_code == 200 and answer.get_json()["server"] == [], answer.get_data(as_text=True)
            for name in ("MERGESE_CHECKPOINTS", "MERGESE_DATASETS"):
                assert caplog.text.count(f"{name} is set to {place}, but") == 1, "once is enough"
    finally:
        for folder in (shut, *closed):
            folder.chmod(0o700)


@pytest.mark.skipif(os.geteuid() == 0, reason="nothing is closed to root")
@pytest.mark.parametrize("sign_in", [0, 1])
def test_a_folder_of_a_visitor_that_is_closed_to_the_server(monkeypatch, tmp_path, sign_in):
    """After somebody had worked in there as root. One such folder took the library away from everybody, and with sign-in
    nobody could upload anything any more."""
    make_model(tmp_path / "ckpts" / "a")
    s = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=sign_in, MERGESE_CHECKPOINTS=tmp_path / "ckpts")
    client = s.app.app.test_client()
    (_, owner), (_, other) = [visitor(s) if sign_in else (client, None) for _ in range(2)]

    def send(headers):
        return [upload(client, "/api/uploads", zipped(model_files()), "m.zip", headers=headers),
                upload(client, "/api/datasets", b"code,label\nx,1\n", "d.csv", headers=headers)]
    model, data = (answer.get_json()["token"] for answer in send(owner))
    answer = client.post("/api/merge", headers=owner, json={"models": ["server://a"] * 2, "base": "server://a"})
    job = finished(client, answer.get_json()["job_id"], owner)["id"]
    shut = s.config.UPLOADS_ROOT / model, s.config.DATASET_UPLOADS_ROOT / data, s.config.ARTIFACTS_ROOT / job
    try:
        for folder in shut:
            folder.chmod(0)
        for who in (owner, other):
            assert [answer.status_code for answer in send(who)] == [200, 200]
            assert [client.get(f"/api/{what}", headers=who).status_code
                    for what in ("library", "jobs", "uploads", "datasets", "checkpoints")] == [200] * 5
    finally:
        for folder in shut:
            folder.chmod(0o700)


# ---- examples ----------------------------------------------------------------

EXAMPLE_MODELS = ("codebert_bcb", "codebert_clcdsa", "graphcodebert_bcb", "unixcoder_bcb", "unixcoder_clcdsa",
                  "unixcoder_crosslang")


def test_only_examples_that_work_here_are_offered(monkeypatch, tmp_path):
    """They used to name models that only one server had, and failed everywhere else."""
    def offered(**settings):
        s = load_server(monkeypatch, tmp_path, **settings)
        return {p["id"] for p in s.app.app.test_client().get("/api/presets").get_json()["presets"]}

    public_only = {"inspect-public-models", "merge-public-detectors", "evaluate-public-detector"}
    monkeypatch.setattr("importlib.metadata.version", lambda package: {"datasets": "4.8.0"}.get(package, "2.6.0"))
    assert offered() == public_only
    assert offered(HF_HUB_OFFLINE=1) == set()
    make_model(tmp_path / "ckpts" / "codebert_bcb")
    make_model(tmp_path / "ckpts" / "codebert_clcdsa")
    assert offered(MERGESE_CHECKPOINTS=tmp_path / "ckpts") == public_only | {
        "inspect-two-codebert", "merge-ties", "evaluate-same-data"}
    (tmp_path / "index.json").write_text('{"benchmarks": []}')
    assert offered(MERGESE_CHECKPOINTS=tmp_path / "ckpts", MERGESE_BENCHMARKS=tmp_path) == public_only | {
        "inspect-two-codebert", "merge-ties"}
    monkeypatch.setattr("importlib.metadata.version", lambda package: "3.6.0")
    assert offered() == public_only - {"evaluate-public-detector"}, "this version of datasets is too old for its test data"


def test_every_example_can_be_sent_as_it_is(monkeypatch, tmp_path):
    for name in EXAMPLE_MODELS:
        make_model(tmp_path / "ckpts" / name, num_labels=2)
    for name in ("microsoft/codebert-base", "microsoft/graphcodebert-base", "microsoft/unixcoder-base",
                 "mahdin70/codebert-devign-code-vulnerability-detector", "mrm8488/codebert-base-finetuned-detect-insecure-code"):
        make_model(tmp_path / "hf" / "hub" / f"models--{name.replace('/', '--')}" / "snapshots" / "abc")
    s = load_server(monkeypatch, tmp_path, MERGESE_CHECKPOINTS=tmp_path / "ckpts", MERGESE_MAX_QUEUE=50)
    client = s.app.app.test_client()
    presets = client.get("/api/presets").get_json()["presets"]
    everything = json.loads((s.config.HERE / "presets.json").read_text())["presets"]
    assert [p["id"] for p in presets] == [p["id"] for p in everything] and len({p["id"] for p in presets}) == len(presets)
    started = []
    for preset in presets:
        assert set(preset) == {"id", "kind", "title", "summary", "body"}
        assert not any(sign in preset["title"] + preset["summary"] for sign in ("F1", "server://", "\u2014"))
        if str(preset["body"].get("dataset_ref")).startswith("hf-dataset://"):
            # As if an earlier job had downloaded the rows: no test reaches the real Hub.
            rows = Path(f"{s.hub.rows_place(s.refs.dataset_source(preset['body']['dataset_ref'], None).hub_dataset)}-1.csv")
            rows.write_text("code,label\nx,1\n")
            rows.with_suffix(".json").write_text(json.dumps({"path": str(rows), "version": "1", "public": True, "notes": []}))
        answer = client.post(f"/api/{preset['kind']}", json=preset["body"])
        assert answer.status_code == 202, (preset["id"], answer.get_json())
        started.append(answer.get_json()["job_id"])
    assert [finished(client, job)["status"] for job in started] == ["done"] * len(started)
    # PCB compares each model with the one it was fine-tuned from, so it has to be told which that is.
    pcb = next(p["body"] for p in presets if p["body"].get("method") == "pcb")
    assert pcb["source_bases"] == [None, "microsoft/graphcodebert-base", "microsoft/unixcoder-base"]


# ---- live logs ---------------------------------------------------------------

def test_log_streams_give_their_place_back(public):
    """A place that is taken before the stream starts was never given back after a HEAD request or a visitor
    who left early. After 14 of those, nobody could follow a log until the next restart."""
    s = public(MERGESE_MAX_SSE_STREAMS=2)
    client, me = visitor(s)
    job = client.post("/api/inspect", headers=me, json={"models": ["server://slow", "server://a"]}).get_json()["job_id"]
    for _ in range(5):
        assert client.head(f"/api/jobs/{job}/stream", headers=me).status_code == 200
    for _ in range(5):
        client.get(f"/api/jobs/{job}/stream", headers=me).close()                       # left before the first line
    for _ in range(5):
        stream = client.get(f"/api/jobs/{job}/stream", headers=me)
        pieces = iter(stream.response)
        assert next(pieces).startswith(b":") and b"data:" in next(pieces)               # left while reading
        stream.close()
    open_ = [client.get(f"/api/jobs/{job}/stream", headers=me) for _ in range(2)]
    assert [r.status_code for r in open_] == [200, 200]
    refused = client.get(f"/api/jobs/{job}/stream", headers=me)
    assert refused.status_code == 429 and int(refused.headers["Retry-After"]) > 0
    for stream in open_:
        stream.close()
    assert client.get(f"/api/jobs/{job}/stream", headers=me).status_code == 200
    client.post(f"/api/jobs/{job}/cancel", headers=me)


def test_live_log(public, monkeypatch):
    s = public()
    monkeypatch.setattr(s.serve, "_HEARTBEAT_SEC", 0.3)
    client, me = visitor(s)
    job = client.post("/api/inspect", headers=me, json={"models": ["server://slow", "server://a"]}).get_json()["job_id"]
    wait_until(lambda: b"Working" in client.get(f"/api/jobs/{job}/log", headers=me).get_data())
    # A browser's EventSource cannot send headers, so here the token may be part of the address. Nowhere else.
    token = me["Authorization"].split()[1]
    assert client.get(f"/api/jobs/{job}?token={token}").status_code == 401
    stream = client.get(f"/api/jobs/{job}/stream?token={token}")
    assert stream.status_code == 200 and stream.mimetype == "text/event-stream" and stream.headers["X-Accel-Buffering"] == "no"
    events = iter(stream.response)
    seen = [next(events) for _ in range(4)]
    assert 'data: {"line": "Working"}\n\n'.encode() in seen
    log = s.jobs.JOBS[job].log_path
    with open(log, "ab", buffering=0) as f:
        f.write(b"half a ")             # the disk was asked just between two writes
        assert next(events) == b": still here\n\n"
        f.write(b"line\n")
    assert next(events) == b'data: {"line": "half a line"}\n\n'
    assert next(events) == b": still here\n\n", "without a sign of life nobody notices that a visitor has left"
    client.post(f"/api/jobs/{job}/cancel", headers=me)
    last = [e for e in events if not e.startswith(b":")]
    assert last == [b'event: end\ndata: {"status": "cancelled", "exit_code": null}\n\n']


# ---- downloads ---------------------------------------------------------------

def test_download_ticket(public, monkeypatch):
    s = public()
    client, me = visitor(s)

    def merged():
        body = {"models": ["server://a", "server://b"], "base": "server://a", "name": "Tuesday's größe"}
        return finished(client, client.post("/api/merge", headers=me, json=body).get_json()["job_id"], me)["id"]
    job, another = merged(), merged()
    ticket = client.post(f"/api/jobs/{job}/download-ticket", headers=me).get_json()
    hours = (ticket["expires_at"] - time.time()) / 3600
    assert 5.9 < hours <= 6, "a large download that broke off can be continued, and nobody can use the link next week"
    assert me["Authorization"].split()[1] not in ticket["url"], "the ticket opens one download, not the whole workspace"

    answer = client.get(ticket["url"])
    assert answer.status_code == 200 and answer.mimetype == "application/zip" and answer.headers["Cache-Control"] == "no-store"
    assert f"Tuesday-s-groe-{job}.zip" in answer.headers["Content-Disposition"]
    with zipfile.ZipFile(io.BytesIO(answer.get_data())) as z:
        assert z.testzip() is None and not [n for n in z.namelist() if n.startswith(".") or "/." in n]
        assert {"config.json", "model.safetensors", "README.md"} <= set(z.namelist())
    # Browsers continue an interrupted download, if it is still the same file. It never was: each request changed its date.
    for same in ("ETag", "Last-Modified"):
        time.sleep(1.1 if same == "Last-Modified" else 0)       # that one counts whole seconds
        part = client.get(ticket["url"], headers={"Range": "bytes=10-19", "If-Range": answer.headers[same]})
        assert part.status_code == 206 and part.get_data() == answer.get_data()[10:20], same
    assert client.get(ticket["url"], headers={"Range": "bytes=10-19", "If-Range": '"another"'}).status_code == 200
    assert client.get(f"/api/jobs/{job}/download", headers=me).status_code == 200

    value = ticket["url"].split("ticket=")[1]
    for url in (f"/api/jobs/{another}/download?ticket={value}", ticket["url"][:-1] + ("0" if value[-1] != "0" else "1"),
                f"/api/jobs/{job}/download?ticket=", f"/api/jobs/{job}/download?ticket={'9' * 5000}.x",
                f"/api/jobs/{job}/download?ticket={int(time.time()) + 10 ** 6}.{value.split('.')[1]}",
                f"/api/jobs/{job}/result?ticket={value}", f"/api/jobs/{job}/download?token={me['Authorization'].split()[1]}"):
        assert client.get(url).status_code in (401, 403), url
    now = time.time()
    monkeypatch.setattr(s.serve.time, "time", lambda: now + 6 * 3600 + 1)
    answer = client.get(ticket["url"])
    assert answer.status_code == 403 and "expired" in answer.get_json()["error"]


def test_packing_a_download_takes_a_place(public, monkeypatch):
    """It takes a while for a large model, and nobody counted it. A few clicks, and the page was gone for everybody."""
    s = public(MERGESE_MAX_SSE_STREAMS=1)
    client, me = visitor(s)
    job = finished(client, client.post("/api/export", headers=me, json={"model": "server://a"}).get_json()["job_id"], me)["id"]
    places, pack = [], s.serve._pack
    monkeypatch.setattr(s.serve, "_pack", lambda *a: places.append(s.web._LONG.acquire(blocking=False)) or pack(*a))
    assert client.post(f"/api/jobs/{job}/download-ticket", headers=me).status_code == 200
    assert places == [False], "somebody else could take the only place while it was being packed"
    assert s.web._LONG.acquire(blocking=False), "it was not given back"


def test_downloads_give_their_place_back(public):
    s = public(MERGESE_MAX_SSE_STREAMS=1)
    client, me = visitor(s)
    job = finished(client, client.post("/api/inspect", headers=me, json={"models": ["server://a", "server://b"]}).get_json()["job_id"], me)
    url = client.post(f"/api/jobs/{job['id']}/download-ticket", headers=me).get_json()["url"]
    first = client.get(url)
    etag = first.headers["ETag"]
    first.close()       # as gunicorn does when a visitor has everything, or leaves
    for _ in range(3):
        client.head(url).close()
        client.get(url, headers={"If-None-Match": etag}).close()
        client.get(url, headers={"Range": "bytes=0-3"}).close()
        client.get(url, headers={"Range": "bytes=99999999-"}).close()
        client.get(url).close()
    with zipfile.ZipFile(io.BytesIO(client.get(url).get_data())) as z:
        assert sorted(z.namelist()) == ["log.txt", "report.json"]


def test_a_place_is_given_back_only_once(public):
    """What is closed twice would give away the place of somebody else."""
    s = public(MERGESE_MAX_SSE_STREAMS=2)
    s.web.take_slot("downloads")                # somebody else
    release = s.web.take_slot("downloads")
    release()
    release()
    s.web.take_slot("downloads")
    with pytest.raises(s.web.UserError, match="too many open downloads"):
        s.web.take_slot("downloads")


def test_deleting_a_job_deletes_its_download(local):
    s = local()
    client = s.app.app.test_client()
    job = finished(client, client.post("/api/inspect", json={"models": ["server://a", "server://a"]}).get_json()["job_id"])["id"]
    url = client.post(f"/api/jobs/{job}/download-ticket").get_json()["url"]
    assert client.delete(f"/api/jobs/{job}").get_json() == {"ok": True}
    assert client.get(url).status_code == 404
    assert not [p for p in s.config.ARTIFACTS_ROOT.rglob("*") if job in p.name]


def test_deleting_a_job_just_before_its_download_starts(public, monkeypatch):
    s = public(MERGESE_MAX_SSE_STREAMS=1)
    client, me = visitor(s)
    job = finished(client, client.post("/api/inspect", headers=me, json={"models": ["server://a", "server://a"]})
                   .get_json()["job_id"], me)["id"]
    archive = s.serve.archive

    def and_delete(which):
        path = archive(which)
        path.unlink()
        return path
    for _ in range(2):          # its place is free again
        with monkeypatch.context() as patch:
            patch.setattr(s.serve, "archive", and_delete)
            answer = client.get(f"/api/jobs/{job}/download", headers=me)
        assert answer.status_code == 404 and answer.get_json()["error"] == "There is no such job."
    assert client.get(f"/api/jobs/{job}/download", headers=me).status_code == 200


@pytest.mark.parametrize("when", ["before the files are read", "just after"])
def test_deleting_a_job_while_its_download_is_prepared(local, monkeypatch, when):
    """That was a problem of the server, with a number to tell the operator."""
    s = local()
    client = s.app.app.test_client()
    body = {"models": ["server://a", "server://a"], "base": "server://a"}
    job = finished(client, client.post("/api/merge", json=body).get_json()["job_id"])["id"]
    module, name = (s.serve.hub, "require_space") if when == "before the files are read" else (s.serve.os, "replace")
    step = getattr(module, name)

    def and_delete(*args):
        step(*args)
        monkeypatch.setattr(module, name, step)
        s.jobs.delete(s.jobs.JOBS[job])
    monkeypatch.setattr(module, name, and_delete)
    answer = client.post(f"/api/jobs/{job}/download-ticket")
    assert answer.status_code == 404 and answer.get_json()["error"] == "There is no such job."
    assert not [p for p in s.config.ARTIFACTS_ROOT.rglob("*") if job in p.name]


def test_a_result_that_another_job_needs_cannot_be_deleted(local, tmp_path):
    make_model(tmp_path / "ckpts" / "slow")
    s = local()
    client = s.app.app.test_client()
    body = {"models": ["server://a", "server://a"], "base": "server://a"}
    merge = finished(client, client.post("/api/merge", json=body).get_json()["job_id"])
    body = {"models": ["server://slow", merge["output"]["ref"]], "name": "Long one"}
    user = client.post("/api/inspect", json=body).get_json()["job_id"]
    answer = client.delete(f"/api/jobs/{merge['id']}")
    assert answer.status_code == 409 and "has not finished: Long one." in answer.get_json()["error"]
    client.post(f"/api/jobs/{user}/cancel")
    assert client.delete(f"/api/jobs/{merge['id']}").status_code == 200


def test_a_model_that_is_deleted_while_a_job_is_accepted(local, monkeypatch):
    s = local()
    client = s.app.app.test_client()
    model = upload(client, "/api/uploads", zipped(model_files()), "m.zip").get_json()["token"]
    admit = s.jobs._admit_job

    def delete_first(*args, **facts):
        assert client.delete(f"/api/uploads/{model}").status_code == 200
        return admit(*args, **facts)
    monkeypatch.setattr(s.jobs, "_admit_job", delete_first)
    answer = client.post("/api/inspect", json={"models": ["server://a", f"upload://{model}"]})
    assert answer.status_code == 400 and "has just been deleted" in answer.get_json()["error"]
    assert client.get("/api/jobs").get_json() == {"jobs": []}


def test_what_a_job_needs_cannot_be_deleted(public):
    s = public()
    client, me = visitor(s)
    model = upload(client, "/api/uploads", zipped(model_files()), "m.zip", headers=me).get_json()["token"]
    job = client.post("/api/inspect", headers=me, json={"models": ["server://slow", f"upload://{model}"], "name": "Long one"})
    job = job.get_json()["job_id"]
    answer = client.delete(f"/api/uploads/{model}", headers=me)
    assert answer.status_code == 409 and "Long one" in answer.get_json()["error"]
    assert client.delete(f"/api/jobs/{job}", headers=me).status_code == 409
    client.post(f"/api/jobs/{job}/cancel", headers=me)
    assert client.delete(f"/api/uploads/{model}", headers=me).get_json() == {"ok": True}
    assert client.delete(f"/api/uploads/{model}", headers=me).status_code == 404
    assert client.delete(f"/api/jobs/{job}", headers=me).status_code == 200


# ---- the page ----------------------------------------------------------------

@pytest.fixture
def page(local, tmp_path, monkeypatch):
    s = local()
    root = tmp_path / "frontend"
    for name in ("index.html", "mergese.css", "favicon.svg", "js/main.js", "fonts/some.woff2", "fonts/OFL.txt"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(f"content of {name}")
    monkeypatch.setattr(s.config, "FRONTEND", root)
    return s.app.app.test_client()


@pytest.mark.parametrize("path, type_, caching", [
    ("/", "text/html", "no-cache"), ("/index.html", "text/html", "no-cache"), ("/js/main.js", "text/javascript", "no-cache"),
    ("/mergese.css", "text/css", "no-cache"), ("/favicon.svg", "image/svg+xml", "no-cache"),
    ("/fonts/some.woff2", "font/woff2", "public, max-age=2592000"),
])
def test_files_of_the_page(page, path, type_, caching):
    answer = page.get(path)
    assert answer.status_code == 200 and answer.mimetype == type_ and answer.headers["Cache-Control"] == caching
    assert answer.headers["X-Content-Type-Options"] == "nosniff"
    again = page.get(path, headers={"If-None-Match": answer.headers["ETag"]})
    assert again.status_code == 304 and not again.get_data()


def test_nothing_but_the_page_is_served(page):
    for path in ("/js", "/js/", "/nope.js", "/../server/app.py", "/js/../../server/app.py", "/%2e%2e/server/app.py",
                 "//etc/passwd", "/.git/config", "/js/%2e%2e/%2e%2e/artifacts/_auth/auth.db"):
        assert page.get(path).status_code == 404, path


def test_content_security_policy(page):
    policy = dict(part.split(" ", 1) for part in page.get("/").headers["Content-Security-Policy"].split("; "))
    assert "unsafe" not in json.dumps(policy)
    assert policy["object-src"] == policy["frame-ancestors"] == "'none'" and policy["default-src"] == "'self'"
    assert policy["script-src"] == "'self' https://challenges.cloudflare.com"
