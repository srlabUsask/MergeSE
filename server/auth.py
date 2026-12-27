"""Authentication and per-caller quotas for the MergeSE server.

Design goals (see docs/SECURITY.md):

  * No user profiles, no passwords. Every caller carries an identity - either a
    long-lived **API key** (CLI / programmatic use) or a signed **anonymous
    token** (website use, gated by a bot challenge) that can be renewed for as
    long as the visitor's files are kept.
  * Keys are stored only as SHA-256 hashes; the plaintext is shown once.
  * Quotas are enforced per identity: a daily job budget and a cap on
    concurrently active jobs. Job ownership is recorded so one caller can never
    read, cancel, or download another's job.
  * Everything is OFF by default (`MERGESE_REQUIRE_AUTH=0`) so a trusted
    single-tenant deployment keeps working unchanged. Flip it on for public
    exposure.

This module is intentionally free of Flask and of the other server modules so it
can be unit-tested, and used by manage_keys.py, in isolation.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import os
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

log = logging.getLogger("mergese")

# ---- tiers -------------------------------------------------------------------

# Each tier caps the daily job budget and the number of simultaneously active
# (pending/running) jobs. Deliberately conservative defaults; an operator can
# widen the "approved" tier per collaborator by minting a key with a custom
# daily limit.
@dataclass(frozen=True)
class Tier:
    name: str
    daily_jobs: int
    max_active: int


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    if not raw.isdigit():
        raise ValueError(f"{name} must be a whole number, but it is set to {raw!r}.")
    return int(raw)


# Per-tier caps. Defaults comfortably fit several full inspect -> merge ->
# evaluate -> export workflows a day; every value is overridable by env so an
# operator can tune quotas without a code change.
TIERS: Dict[str, Tier] = {
    "anonymous": Tier("anonymous",
                      daily_jobs=_int_env("MERGESE_ANON_DAILY_JOBS", 30),
                      max_active=_int_env("MERGESE_ANON_MAX_ACTIVE", 2)),
    "key": Tier("key",
                daily_jobs=_int_env("MERGESE_KEY_DAILY_JOBS", 100),
                max_active=_int_env("MERGESE_KEY_MAX_ACTIVE", 3)),
    "approved": Tier("approved",
                     daily_jobs=_int_env("MERGESE_APPROVED_DAILY_JOBS", 1000),
                     max_active=_int_env("MERGESE_APPROVED_MAX_ACTIVE", 5)),
}

KEY_PREFIX = "mse_live_"
_DAY = 86400


def _now() -> float:
    return time.time()


def _day_stamp(ts: Optional[float] = None) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ts if ts is not None else _now()))


def _next_midnight() -> int:
    """When today's budget starts again (UTC)."""
    return (int(_now()) // _DAY + 1) * _DAY


def hash_key(plaintext: str) -> str:
    """SHA-256 of an API key. Only the hash is ever persisted."""
    return hashlib.sha256(plaintext.encode()).hexdigest()


def same_secret(given: Optional[str], expected: str) -> bool:
    """Compare without revealing, through timing, how much of a guess was right."""
    return bool(given and expected) and hmac.compare_digest(given.encode(), expected.encode())


# ---- identity resolved for a request -----------------------------------------

@dataclass
class Client:
    client_id: str
    kind: str           # "key" | "anonymous"
    tier: Tier
    daily_limit: int    # effective per-day budget (tier default or per-key override)


class AuthError(Exception):
    """Raised with an HTTP-ish status for the web layer to translate."""
    def __init__(self, status: int, message: str, hint: Optional[str] = None,
                 retry_after: Optional[int] = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.hint = hint
        self.retry_after = retry_after


class AuthStore:
    """SQLite-backed API-key registry, anon-token signer, and quota ledger."""

    def __init__(self, db_path: Path, secret: bytes, anon_ttl_sec: int = 3600,
                 secret_path: Optional[Path] = None):
        self.db_path = Path(db_path)
        self._secret = secret
        self._secret_path = secret_path
        self.anon_ttl_sec = anon_ttl_sec
        # ALL use of self._conn must hold self._lock: the connection is shared
        # between threads, and concurrent uses surface as sqlite3.InterfaceError
        # or as a 401 for a perfectly valid key. `_db()` takes care of it.
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection
        if not self.db_path.exists():
            self.db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            log.info("Creating a new account database: %s", self.db_path)
        self._connect()

    # ---- database -----------------------------------------------------------

    def _connect(self) -> None:
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS api_clients (
                    client_id   TEXT PRIMARY KEY,
                    key_hash    TEXT UNIQUE NOT NULL,
                    email       TEXT,
                    tier        TEXT NOT NULL DEFAULT 'key',
                    daily_limit INTEGER,
                    created_at  REAL NOT NULL,
                    last_used_at REAL,
                    disabled    INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS usage_ledger (
                    client_id TEXT NOT NULL,
                    day       TEXT NOT NULL,
                    jobs_used INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (client_id, day)
                );
                """
            )
        self._file = self._file_id()

    def _file_id(self) -> Optional[Tuple[int, int]]:
        try:
            st = os.stat(self.db_path)
            return st.st_dev, st.st_ino
        except FileNotFoundError:
            return None

    def _check_files(self) -> None:
        """Survive somebody deleting or replacing our files while the server runs.

        SQLite keeps reading a deleted file but refuses to write to it, so without this every
        request that needs an account fails until a restart, and the restart loses all keys.
        """
        current = self._file_id()
        if current == self._file:
            return
        if current is not None:
            log.warning("The account database %s was replaced. Using the new file.", self.db_path)
            self._conn.close()
            self._connect()
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        part = self.db_path.with_name(self.db_path.name + ".restore")
        part.unlink(missing_ok=True)
        copy = sqlite3.connect(str(part))
        try:
            self._conn.backup(copy)
        finally:
            copy.close()
        os.replace(part, self.db_path)
        if self._secret_path is not None and not self._secret_path.exists():
            _write_secret(self._secret_path, self._secret)
        self._conn.close()
        self._connect()
        log.error("The account database %s was deleted while the server was running. All keys were "
                  "restored from memory. Find out what deletes files in that folder.", self.db_path)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        """The connection, for one caller at a time. Commits on success, rolls back on error."""
        with self._lock:
            try:
                self._check_files()
                with self._conn:
                    yield self._conn
            except (sqlite3.Error, OSError) as e:
                log.error("The account database %s cannot be used: %s. Check that the file and its folder "
                          "belong to the user that runs the server, and that the disk is not full.",
                          self.db_path, e)
                raise AuthError(503, "The server cannot check accounts right now.",
                                "Try again in a minute. If it keeps happening, tell the operator.",
                                retry_after=60)

    def prune(self, keep_days: int = 7) -> None:
        """Forget job counts of past days."""
        with self._db() as db:
            db.execute("DELETE FROM usage_ledger WHERE day < ?", (_day_stamp(_now() - keep_days * _DAY),))

    # ---- API keys -----------------------------------------------------------

    def mint_key(self, email: Optional[str] = None, tier: str = "key",
                 daily_limit: Optional[int] = None) -> Tuple[str, str]:
        """Create a key. Returns (client_id, plaintext_key). Store only the hash."""
        if tier not in TIERS:
            raise AuthError(400, f"Unknown tier {tier!r}. Choose one of: {', '.join(TIERS)}.")
        if daily_limit is not None and (type(daily_limit) is not int or not 0 <= daily_limit <= 10 ** 9):
            raise AuthError(400, "The daily limit must be a whole number from 0 to 1,000,000,000.")
        if email is not None and (not isinstance(email, str) or len(email) > 254):
            raise AuthError(400, "The email must be text of at most 254 characters.")
        client_id = "cli_" + secrets.token_hex(8)
        plaintext = KEY_PREFIX + secrets.token_urlsafe(32)
        with self._db() as db:
            db.execute(
                "INSERT INTO api_clients "
                "(client_id, key_hash, email, tier, daily_limit, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (client_id, hash_key(plaintext), email, tier, daily_limit, _now()),
            )
        return client_id, plaintext

    def revoke_key(self, client_id: str) -> bool:
        with self._db() as db:
            cur = db.execute("UPDATE api_clients SET disabled=1 WHERE client_id=?", (client_id,))
            return cur.rowcount > 0

    def list_keys(self) -> List[sqlite3.Row]:
        with self._db() as db:
            return db.execute("SELECT client_id, email, tier, daily_limit, created_at, last_used_at, disabled "
                              "FROM api_clients ORDER BY created_at DESC").fetchall()

    def _client_from_key(self, plaintext: str) -> Client:
        with self._db() as db:
            row = db.execute("SELECT * FROM api_clients WHERE key_hash=?",
                             (hash_key(plaintext),)).fetchone()
            if row is None:
                raise AuthError(401, "This API key is not known here.",
                                "Check that you copied all of it, or ask the operator for a new one.")
            if row["disabled"]:
                raise AuthError(403, "This API key has been switched off.", "Ask the operator for a new one.")
            # The page asks for job states every few seconds; one write a minute is enough.
            if _now() - (row["last_used_at"] or 0) > 60:
                db.execute("UPDATE api_clients SET last_used_at=? WHERE client_id=?",
                           (_now(), row["client_id"]))
        tier = TIERS.get(row["tier"], TIERS["key"])
        limit = row["daily_limit"] if row["daily_limit"] is not None else tier.daily_jobs
        return Client(row["client_id"], "key", tier, int(limit))

    # ---- anonymous tokens (stateless, HMAC-signed) --------------------------

    def issue_anon_token(self, client_id: Optional[str] = None) -> Tuple[str, int]:
        """Return (token, expiry_epoch), for a new identity unless `client_id` is given.

        Stateless: the token embeds its own client id and expiry, signed with
        the server secret, so no storage is needed to validate it. The daily
        quota is still enforced through the usage ledger keyed by that id.
        """
        exp = int(_now()) + self.anon_ttl_sec
        cid = client_id or "anon_" + secrets.token_hex(8)
        payload = f"{cid}.{exp}".encode()
        sig = hmac.new(self._secret, payload, hashlib.sha256).digest()
        # payload is appended to a fixed-length (32-byte) signature with no
        # delimiter. A delimiter byte can also occur inside the raw HMAC digest,
        # which made an earlier rsplit-based parser fail ~12% of the time.
        token = base64.urlsafe_b64encode(payload + sig).decode().rstrip("=")
        return token, exp

    def _read_anon(self, token: str) -> Tuple[str, int]:
        """(client id, expiry) of a token we signed ourselves; the expiry may have passed."""
        try:
            raw = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))
            # SHA-256 HMAC is always exactly 32 bytes: slice it off the end
            # rather than splitting on a delimiter that can appear in the digest.
            payload, sig = raw[:-32], raw[-32:]
            expected = hmac.new(self._secret, payload, hashlib.sha256).digest()
            if payload and hmac.compare_digest(sig, expected):
                cid, exp = payload.split(b".", 1)
                return cid.decode(), int(exp)
        except ValueError:
            pass
        raise AuthError(401, "This visitor token is not valid here.", "Reload the page to get a new one.")

    def _client_from_anon(self, token: str) -> Client:
        cid, exp = self._read_anon(token)
        if _now() > exp:
            raise AuthError(401, "This visitor token has expired.",
                            "Reload the page. Your files are still there if you come back soon enough.")
        tier = TIERS["anonymous"]
        return Client(cid, "anonymous", tier, tier.daily_jobs)

    def renew_anon_token(self, token: str, grace_sec: float) -> Optional[Tuple[str, int]]:
        """A fresh token for the same visitor, or None when the old one is not ours or expired more
        than `grace_sec` ago. The identity stays, and with it today's job count and all files."""
        try:
            cid, exp = self._read_anon(token)
        except AuthError:
            return None
        if _now() > exp + grace_sec:
            return None
        return self.issue_anon_token(cid)

    # ---- request-time resolution -------------------------------------------

    def authenticate(self, api_key: Optional[str],
                     anon_token: Optional[str]) -> Client:
        """Resolve a caller from an API key or an anonymous token."""
        if api_key:
            return self._client_from_key(api_key)
        if anon_token:
            return self._client_from_anon(anon_token)
        raise AuthError(401, "This server needs to know who is asking.",
                        "Open the web page once, or send an API key as `Authorization: Bearer <key>`.")

    # ---- quota ledger -------------------------------------------------------

    @staticmethod
    def _jobs_used_today(db: sqlite3.Connection, client_id: str) -> int:
        row = db.execute("SELECT jobs_used FROM usage_ledger WHERE client_id=? AND day=?",
                         (client_id, _day_stamp())).fetchone()
        return int(row["jobs_used"]) if row else 0

    def check_and_reserve(self, client: Client) -> None:
        """Count one more job of today. Raises AuthError(429) when the daily limit is reached.

        How many jobs somebody may have at the same time is for jobs.py to check: it knows them all."""
        with self._db() as db:
            used = self._jobs_used_today(db, client.client_id)
            if used >= client.daily_limit:
                wait = _next_midnight() - int(_now())
                hours = max(1, round(wait / 3600))
                raise AuthError(429, "You have reached your daily limit of "
                                f"{client.daily_limit} job{'s' * (client.daily_limit != 1)}.",
                                f"The count starts again at midnight UTC, in about {hours} hour{'s' * (hours > 1)}.",
                                retry_after=wait)
            db.execute(
                "INSERT INTO usage_ledger (client_id, day, jobs_used) VALUES (?,?,1) "
                "ON CONFLICT(client_id, day) DO UPDATE SET jobs_used = jobs_used + 1",
                (client.client_id, _day_stamp()))

    def release_reservation(self, client: Client) -> None:
        """Give back one slot of today's budget. Called when an admitted job
        is rejected downstream (e.g. per-user active-slot check fires AFTER
        the daily-quota reservation). Idempotent: never drops below zero."""
        with self._db() as db:
            db.execute(
                "UPDATE usage_ledger SET jobs_used = max(0, jobs_used - 1) "
                "WHERE client_id=? AND day=?",
                (client.client_id, _day_stamp()))

    def usage(self, client: Client) -> Dict[str, object]:
        with self._db() as db:
            used = self._jobs_used_today(db, client.client_id)
        return {
            "client_id": client.client_id,
            "kind": client.kind,
            "tier": client.tier.name,
            "daily_limit": client.daily_limit,
            "jobs_used_today": used,
            "jobs_remaining_today": max(0, client.daily_limit - used),
            "max_active_jobs": client.tier.max_active,
            "resets_at": _next_midnight(),
        }


# ---- Cloudflare Turnstile verification (optional) ----------------------------

_SITEVERIFY = "https://challenges.cloudflare.com/turnstile/v0/siteverify"


def verify_turnstile(secret: str, response_token: str,
                     remote_ip: Optional[str] = None, timeout: float = 5.0) -> Optional[bool]:
    """Server-side validation of a Turnstile challenge response.

    True or False is Cloudflare's answer; None means Cloudflare could not be asked. Only True may
    let anybody in. Dependency-free (urllib), and never raises.
    """
    import json
    import urllib.parse
    import urllib.request

    data = {"secret": secret, "response": response_token}
    if remote_ip:
        data["remoteip"] = remote_ip
    try:
        req = urllib.request.Request(_SITEVERIFY, data=urllib.parse.urlencode(data).encode(), method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read().decode())
        return body.get("success") is True
    except Exception as e:
        log.error("Cloudflare could not be asked about a visitor's check: %s", e)
        return None


# ---- signing secret ----------------------------------------------------------

def _write_secret(path: Path, secret: bytes) -> None:
    """Readable by us only, and never half written: a short secret would be easy to forge."""
    part = path.with_name(f"{path.name}.{secrets.token_hex(4)}.part")
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(secret)
    os.replace(part, path)


def load_secret(explicit: Optional[str], path: Path) -> bytes:
    """Return a stable signing secret.

    Precedence: an explicit env secret, then a persisted random secret, then a
    freshly generated one written to `path` (mode 0600). Persisting it means
    anonymous tokens survive a restart.
    """
    if explicit:
        return explicit.encode()
    try:
        saved = path.read_bytes()
        if len(saved) >= 32:
            return saved
        log.warning("The signing secret in %s is damaged. Making a new one: visitors start with an empty "
                    "workspace.", path)
    except FileNotFoundError:
        pass
    except OSError as e:
        log.error("The signing secret in %s cannot be read (%s). Using a temporary one: visitors lose their "
                  "workspace at the next restart.", path, e)
        return secrets.token_bytes(32)
    secret = secrets.token_bytes(32)
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        _write_secret(path, secret)
    except OSError as e:
        log.error("The signing secret cannot be saved to %s (%s). Visitors lose their workspace at the next "
                  "restart.", path, e)
    return secret
