"""What all routes share: who is asking, what a request may contain, how errors look, and safe headers."""
from __future__ import annotations

import errno
import ipaddress
import json
import logging
import mimetypes
import re
import secrets
import socket
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from typing import Any, Callable, Dict, Iterator, Optional

from flask import Flask, Request, Response, g, jsonify, request
from flask_cors import CORS
from werkzeug.exceptions import ClientDisconnected, HTTPException
from werkzeug.routing import PathConverter

from mergese_tasks import UserError
from server import auth, config, jobs, storage

log = logging.getLogger("mergese")

MAX_JSON_BYTES = 1024 ** 2
MAX_FILES = 200         # in one upload: a model is a zip file, or one folder with a few dozen files

# Browsers refuse scripts that are served as anything else, whatever this machine's tables say.
for _type, _ending in (("text/javascript", ".js"), ("text/css", ".css"), ("image/svg+xml", ".svg"),
                       ("font/woff2", ".woff2")):
    mimetypes.add_type(_type, _ending)


class _Request(Request):
    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        """Receive uploads in our own folder, not in /tmp, which is often small. The file has no name, so it
        is gone when the request ends, whatever happens."""
        return tempfile.TemporaryFile("rb+", dir=config.INCOMING_ROOT)


class _File(PathConverter):
    """A file of the page. Never an address under /api: those have routes of their own, or do not exist."""
    regex = r"(?!api(?:/|$))[^/].*?"


class _FromProxy:
    """Learns the visitor's address, and whether they use https, from the proxy in front of this server.

    Anybody can send these headers, so only the proxies in MERGESE_TRUSTED_PROXIES are believed. Each
    proxy adds the address it was called from at the end, so the last one that is not ours is the visitor.
    """

    def __init__(self, app: Callable):
        self._app = app

    def __call__(self, environ: Dict[str, Any], start_response: Callable) -> Any:
        if _is_our_proxy(environ.get("REMOTE_ADDR", "")):
            for address in reversed(environ.get("HTTP_X_FORWARDED_FOR", "").split(",")):
                try:
                    environ["REMOTE_ADDR"] = str(ipaddress.ip_address(address.strip()))
                except ValueError:
                    break
                if not _is_our_proxy(environ["REMOTE_ADDR"]):
                    break
            if environ.get("HTTP_X_FORWARDED_PROTO") == "https":
                environ["wsgi.url_scheme"] = "https"
        return self._app(environ, start_response)


def _is_our_proxy(address: str) -> bool:
    if not address:
        return True         # a unix socket: only processes on this machine can reach it
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return any(ip in network for network in config.TRUSTED_PROXIES)


# The page has no inline scripts or styles. The only thing it loads from elsewhere is Cloudflare's
# check for visitors.
_CSP = "; ".join((
    "default-src 'self'", "img-src 'self' data:", "script-src 'self' https://challenges.cloudflare.com",
    "frame-src https://challenges.cloudflare.com", "object-src 'none'", "frame-ancestors 'none'",
    "base-uri 'self'", "form-action 'self'"))


def create_app() -> Flask:
    app = Flask("server.app", static_folder=None)
    app.request_class = _Request
    app.wsgi_app = _FromProxy(app.wsgi_app)     # type: ignore[method-assign]
    app.config.update(MAX_CONTENT_LENGTH=config.MAX_UPLOAD_BYTES, MAX_FORM_PARTS=MAX_FILES + 1)     # and the label
    app.json.sort_keys = False                  # type: ignore[attr-defined]
    # People type addresses with and without a slash at the end.
    app.url_map.strict_slashes = False
    app.url_map.converters["file"] = _File
    # With sign-in, other sites cannot act for a visitor, because tokens travel in a header and not in a cookie. Without
    # it, nobody needs a token. So only the known addresses get answers they can read, and may change something.
    CORS(app, resources={r"/api/*": {"origins": config.CORS_ORIGINS}}, expose_headers=["Retry-After"])
    app.before_request(_refuse_in_copy)
    app.before_request(_refuse_other_pages)
    app.after_request(_add_headers)
    app.register_error_handler(UserError, _tell)
    app.register_error_handler(auth.AuthError, _tell)
    app.register_error_handler(HTTPException, _tell_http)
    app.register_error_handler(ClientDisconnected, _tell_incomplete)
    app.register_error_handler(Exception, _tell_unexpected)
    return app


def _refuse_in_copy() -> None:
    """A process that was copied after start-up (gunicorn --preload) has no threads that run jobs."""
    if not jobs.is_started():
        raise UserError("This server was started in a way that cannot run jobs.",
                        "Operator: start gunicorn without --preload.", status=503)


def _refuse_other_pages() -> None:
    """Any page that is open in a browser can send requests here. It cannot read the answers, but its jobs would run.
    Browsers say where a request comes from, at least over https and to their own computer. Programs do not."""
    changes = request.method not in ("GET", "HEAD", "OPTIONS")
    from_elsewhere = request.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site")
    if changes and from_elsewhere and {request.headers.get("Origin"), "*"}.isdisjoint(config.CORS_ORIGINS):
        raise UserError("This request comes from a web page at another address, which cannot change anything here.",
                        "The operator can allow it with MERGESE_CORS_ORIGINS.", status=403)


_NAMES_OF_THIS_COMPUTER = re.compile(r"(localhost|.+\.localhost|127\.0\.0\.1|\[::1\])(:[0-9]+)?", re.I)


def refuse_other_names() -> Optional[Response]:
    """For a server that asks nobody who they are, because only its own computer can reach it. A page can let its name
    lead here, too. The browser then takes us for a part of that page, and lets it read everything (DNS rebinding)."""
    if _NAMES_OF_THIS_COMPUTER.fullmatch(request.host):
        return None
    message = "This MergeSE is only for the computer that it runs on."
    hint = (f"Open http://localhost:{request.environ['SERVER_PORT']}/ there. MERGESE_HOST in docs/WEB.md says how to "
            "let others in.")
    if _is_api():
        raise UserError(message, hint, status=403)
    return Response(f"{message} {hint}\n", 403, mimetype="text/plain")


def _add_headers(response: Response) -> Response:
    headers = response.headers
    headers.setdefault("Content-Security-Policy", _CSP)
    headers.setdefault("X-Content-Type-Options", "nosniff")
    headers.setdefault("X-Frame-Options", "DENY")
    headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if request.is_secure:
        headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    if _is_api():
        headers["Cache-Control"] = "no-store"       # answers belong to one visitor and one moment
    return response


def _is_api() -> bool:
    return request.path.startswith("/api/") or request.path == "/api"


# ---- errors ------------------------------------------------------------------

def _answer(status: int, message: str, hint: Optional[str] = None, field: Optional[str] = None,
            retry_after: Optional[int] = None, index: Optional[int] = None) -> Response:
    body = {"error": message, "hint": hint or None, "field": field, "index": index}
    response = jsonify({k: v for k, v in body.items() if v is not None})
    response.status_code = status
    if status == 429 or retry_after:
        response.headers["Retry-After"] = str(max(1, int(retry_after or 30)))
    _swallow_body(response)
    return response


def _tell(e: Any) -> Response:
    """UserError and AuthError already hold the words for the visitor."""
    if e.status == 507:         # only the operator can make room
        log.warning("%s %r was refused: %s", request.method, request.path, e.message)
    return _answer(e.status, e.message, e.hint, getattr(e, "field", None), e.retry_after, getattr(e, "index", None))


def _tell_http(e: HTTPException) -> Any:
    """What Flask itself refuses: unknown addresses, wrong methods, bodies that are too large."""
    if e.code is None or e.code < 400 or (not _is_api() and e.code != 413):
        return e
    if e.code == 404:
        return _answer(404, "There is nothing at this address.", "Check the address. docs/WEB.md lists all of them.")
    if e.code == 405:
        allowed = ", ".join(sorted(set(getattr(e, "valid_methods", None) or ()) - {"HEAD", "OPTIONS"}))
        response = _answer(405, f"This address does not accept {request.method} requests.",
                           f"Use {allowed}." if allowed else None)
        response.headers["Allow"] = allowed
        return response
    if e.code == 413:
        limit, length = request.max_content_length or 0, request.content_length     # which not every program sends
        if length is not None and length <= limit:
            return _answer(413, "This upload has too many parts, or a text that is too long. The limit is "
                           f"{MAX_FILES} files.", "Put the files into one zip file.")
        return _answer(413, f"This is too large{f': {storage.in_words(length)}' if length else ''}. "
                       f"The limit is {storage.in_words(limit)}.",
                       None if limit <= MAX_JSON_BYTES else "Leave out files that are not part of the model, or ask "
                       "the operator for a higher limit (MERGESE_MAX_UPLOAD_BYTES).")
    return _answer(e.code, "The request could not be understood.", e.description)


def _tell_incomplete(e: Exception) -> Response:
    return _answer(400, "This request arrived damaged or incomplete.", "Send it again.")


def _tell_unexpected(e: Exception) -> Any:
    if isinstance(e, OSError) and e.errno in (errno.ENOSPC, errno.EDQUOT):
        log.error("The disk is full: %s", e)
        return _answer(507, "The disk of this server is full.", "Try again later, or tell the operator.")
    if type(e).__module__ == "gunicorn.http.errors":
        return _tell_incomplete(e)
    number = secrets.token_hex(4)
    log.exception("Problem %s with %s %r", number, request.method, request.path)
    return _answer(500, "The server had a problem with this request.",
                   f"Try again. If it keeps happening, tell the operator the number {number}.")


def _swallow_body(response: Response, seconds: float = 5) -> None:
    """Read what is still coming, for a while: a browser that cannot finish sending never sees our answer."""
    connection = request.environ.get("gunicorn.socket")
    if connection is None:
        return              # other servers do not tell where a body ends, so reading on could wait for ever
    may_wait = _PATIENT.acquire(blocking=False)
    before, end = connection.gettimeout(), time.monotonic() + seconds
    try:
        connection.settimeout(1 if may_wait else 0)         # who sends nothing gets no more time
        while time.monotonic() < end:
            if not request.environ["wsgi.input"].read(65536):
                return
    except OSError:
        pass
    finally:
        if may_wait:
            _PATIENT.release()
        connection.settimeout(before)

    def stop_reading() -> None:
        with suppress(OSError):
            connection.shutdown(socket.SHUT_RD)
    # Or gunicorn would wait for the rest itself. Not before the answer is out: nginx notices it at once on a Unix
    # socket, and would tell people that the server is not running.
    response.call_on_close(stop_reading)


# ---- requests ----------------------------------------------------------------

def json_body(optional: bool = False) -> Dict[str, Any]:
    request.max_content_length = MAX_JSON_BYTES
    data = request.get_data()
    if optional and not data:
        return {}
    try:
        body = json.loads(data)
    except (ValueError, RecursionError):
        raise UserError("The body of this request is not valid JSON.") from None
    if not isinstance(body, dict):
        raise UserError("The body of this request must be a JSON object, such as {\"model\": \"...\"}.")
    return body


# Log streams, uploads and downloads can take minutes. They never get the last two threads, so that
# everybody else is still served.
_LONG = threading.BoundedSemaphore(config.MAX_SSE_STREAMS)
_PATIENT = threading.BoundedSemaphore(config.WAITING)


def take_slot(what: str, wait: float = 0) -> Callable[[], None]:
    """Reserve room for a long request. Call the returned function when it ends; more than once is fine."""
    got = _LONG.acquire(blocking=False)
    if not got and wait and _PATIENT.acquire(blocking=False):
        try:
            got = _LONG.acquire(timeout=wait)
        finally:
            _PATIENT.release()
    if not got:
        raise UserError(f"There are too many open {what} on this server.", "Try again in a moment.",
                        status=429, retry_after=5)
    released = threading.Lock()

    def release() -> None:
        if released.acquire(blocking=False):
            _LONG.release()
    return release


@contextmanager
def slot(what: str, wait: float) -> Iterator[None]:
    release = take_slot(what, wait)
    try:
        yield
    finally:
        release()


# ---- who is asking -----------------------------------------------------------

_store: Optional[auth.AuthStore] = None


def open_store() -> None:
    """Prepare the accounts, if this server asks visitors who they are."""
    global _store
    if config.REQUIRE_AUTH:
        secret_file = config.AUTH_DB.parent / "signing.secret"
        _store = auth.AuthStore(config.AUTH_DB, auth.load_secret(config.AUTH_SECRET, secret_file), config.ANON_TTL_SEC,
                                secret_path=None if config.AUTH_SECRET else secret_file)


def store() -> Optional[auth.AuthStore]:
    return _store


def bearer() -> Optional[str]:
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else None


def caller(token_in_address: bool = False) -> Optional[auth.Client]:
    """The visitor, or None when sign-in is off. Raises AuthError 401 for a missing or bad token.

    Only for the live log may the token be part of the address: EventSource cannot send headers, and
    addresses end up in the logs of proxies.
    """
    if _store is None:
        return None
    if "caller" not in g:
        token = bearer() or request.headers.get("X-Anon-Token")
        if not token and token_in_address:
            token = request.args.get("token")
        is_key = (token or "").startswith(auth.KEY_PREFIX)
        if token and not is_key and config.DISABLE_ANON:
            raise auth.AuthError(403, "This server only accepts API keys at the moment.", "Ask the operator for a key.")
        g.caller = _store.authenticate(token if is_key else None, None if is_key else token)
    return g.caller


def owner(token_in_address: bool = False) -> Optional[str]:
    """The id under which the visitor's files are kept; None when sign-in is off."""
    client = caller(token_in_address)
    return client.client_id if client else None


def own_job(job_id: str, token_in_address: bool = False) -> jobs.Job:
    """The caller's job. Somebody else's gets the same answer as one that does not exist."""
    who = owner(token_in_address)       # first: without a token nobody learns which jobs exist
    job = jobs.JOBS.get(job_id)
    if job is None or (who is not None and job.owner != who):
        raise no_such_job()
    return job


def no_such_job() -> UserError:
    hours = config.ARTIFACT_TTL_HOURS
    kept = f"Results are deleted after {hours:g} hour{'s' * (hours != 1)}." if config.JANITOR_ENABLED else None
    return UserError("There is no such job.", kept, status=404)
