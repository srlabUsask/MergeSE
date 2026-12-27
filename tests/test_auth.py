"""Tests for the auth store: API keys, anonymous tokens, quotas, and ownership.

These exercise server/auth.py directly - no Flask, no network.
"""
import importlib.util
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_auth():
    spec = importlib.util.spec_from_file_location("mergese_auth", ROOT / "server" / "auth.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["mergese_auth"] = mod
    spec.loader.exec_module(mod)
    return mod


auth = _load_auth()


@pytest.fixture
def store(tmp_path):
    return auth.AuthStore(tmp_path / "auth.db", b"test-secret-key", anon_ttl_sec=3600)


# ---- Cloudflare's check ------------------------------------------------------

def test_what_cloudflare_is_asked_and_what_its_answer_means(monkeypatch):
    """All other tests replace this function. A slip in it would lock everybody out of a public server, or let anybody in."""
    asked, answers = [], []

    class Cloudflare(BaseHTTPRequestHandler):
        def do_POST(self):
            asked.append((self.path, parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())))
            status, body = answers.pop()
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with HTTPServer(("127.0.0.1", 0), Cloudflare) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        monkeypatch.setattr(auth, "_SITEVERIFY", f"http://127.0.0.1:{server.server_port}/siteverify")
        for status, body, wanted in [
            (200, b'{"success": true}', True), (200, b'{"success": false, "error-codes": ["timeout-or-duplicate"]}', False),
            (200, b'{"success": "true"}', False), (200, b"{}", False),
            (200, b"<html>", None), (200, b"[]", None), (500, b'{"success": true}', None),
        ]:
            answers.append((status, body))
            assert auth.verify_turnstile("secret&", "answer +/=", "203.0.113.5") is wanted, body
            assert asked.pop() == ("/siteverify", {"secret": ["secret&"], "response": ["answer +/="],
                                                   "remoteip": ["203.0.113.5"]})
        answers.append((200, b'{"success": true}'))
        assert auth.verify_turnstile("s", "a") is True and "remoteip" not in asked.pop()[1]
        server.shutdown()
    assert auth.verify_turnstile("s", "a", timeout=2) is None, "nobody listens there any more"


# ---- the signing secret ------------------------------------------------------

def test_the_secret_that_signs_tokens(tmp_path, monkeypatch, caplog):
    path = tmp_path / "new folder" / "secret"
    first = auth.load_secret(None, path)
    assert len(first) == 32 and path.stat().st_mode & 0o777 == 0o600 and auth.load_secret(None, path) == first
    assert auth.load_secret("from the settings", path) == b"from the settings"
    path.write_bytes(first[:10])
    second = auth.load_secret(None, path)
    assert len(second) == 32 and second[:10] != first[:10] and path.read_bytes() == second and "is damaged" in caplog.text
    # The server starts even if there is no way to keep one.
    assert len(auth.load_secret(None, tmp_path)) == 32 and "cannot be read" in caplog.text

    def full(*args):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(auth, "_write_secret", full)
    assert len(auth.load_secret(None, tmp_path / "another")) == 32 and "cannot be saved" in caplog.text


# ---- API keys ----------------------------------------------------------------

def test_mint_and_authenticate_key(store):
    cid, key = store.mint_key(email="a@b.c")
    assert key.startswith(auth.KEY_PREFIX)
    client = store.authenticate(api_key=key, anon_token=None)
    assert client.client_id == cid
    assert client.kind == "key"


def test_only_hash_is_stored(store):
    _, key = store.mint_key()
    row = store._conn.execute("SELECT key_hash FROM api_clients").fetchone()
    assert row["key_hash"] == auth.hash_key(key)
    assert key not in row["key_hash"]


def test_invalid_key_rejected(store):
    with pytest.raises(auth.AuthError) as ei:
        store.authenticate(api_key="mse_live_nope", anon_token=None)
    assert ei.value.status == 401


def test_revoked_key_rejected(store):
    cid, key = store.mint_key()
    assert store.revoke_key(cid) is True
    with pytest.raises(auth.AuthError) as ei:
        store.authenticate(api_key=key, anon_token=None)
    assert ei.value.status == 403


def test_custom_daily_limit_overrides_tier(store):
    _, key = store.mint_key(tier="key", daily_limit=3)
    client = store.authenticate(api_key=key, anon_token=None)
    assert client.daily_limit == 3


# ---- anonymous tokens --------------------------------------------------------

def test_anon_token_roundtrip(store):
    token, exp = store.issue_anon_token()
    assert exp > time.time()
    client = store.authenticate(api_key=None, anon_token=token)
    assert client.kind == "anonymous"


@pytest.mark.parametrize("place", [0, 40, -2])
def test_tampered_anon_token_rejected(store, place):
    """Not in the last character: four of its bits stand for nothing, so another one can mean the same token."""
    token, _ = store.issue_anon_token()
    bad = token[:place] + ("a" if token[place] != "a" else "b") + token[place:][1:]
    assert len(bad) == len(token)
    with pytest.raises(auth.AuthError):
        store.authenticate(api_key=None, anon_token=bad)


def test_expired_anon_token_rejected(tmp_path):
    st = auth.AuthStore(tmp_path / "a.db", b"s", anon_ttl_sec=-1)  # already expired
    token, _ = st.issue_anon_token()
    with pytest.raises(auth.AuthError) as ei:
        st.authenticate(api_key=None, anon_token=token)
    assert ei.value.status == 401


def test_missing_credentials_rejected(store):
    with pytest.raises(auth.AuthError) as ei:
        store.authenticate(api_key=None, anon_token=None)
    assert ei.value.status == 401


# ---- quotas ------------------------------------------------------------------

def test_daily_job_limit_enforced(store):
    _, key = store.mint_key(daily_limit=2)
    client = store.authenticate(api_key=key, anon_token=None)
    store.check_and_reserve(client)  # 1
    store.check_and_reserve(client)  # 2
    with pytest.raises(auth.AuthError) as ei:
        store.check_and_reserve(client)  # 3 -> over
    assert ei.value.status == 429
    assert "daily" in ei.value.message.lower()


def test_usage_report(store):
    _, key = store.mint_key(daily_limit=5)
    client = store.authenticate(api_key=key, anon_token=None)
    store.check_and_reserve(client)
    u = store.usage(client)
    assert u["jobs_used_today"] == 1
    assert u["jobs_remaining_today"] == 4
    assert u["tier"] == "key"


def test_quota_independent_per_client(store):
    _, k1 = store.mint_key(daily_limit=1)
    _, k2 = store.mint_key(daily_limit=1)
    c1 = store.authenticate(api_key=k1, anon_token=None)
    c2 = store.authenticate(api_key=k2, anon_token=None)
    store.check_and_reserve(c1)
    # c1 is now exhausted, but c2 is untouched.
    store.check_and_reserve(c2)
    with pytest.raises(auth.AuthError, match=r"your daily limit of 1 job\."):
        store.check_and_reserve(c1)
