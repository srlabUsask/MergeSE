"""What people read or take home from a job: its log, live or in pieces, and its files."""
from __future__ import annotations

import codecs
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import socket
import time
import zipfile
from pathlib import Path
from typing import IO, Any, Iterator, Optional, Tuple

from flask import Response, request, send_file

from mergese_tasks import UserError
from server import config, hub, jobs, storage, web
from server.jobs import Job
from server.worker import OUTPUT

LOG_PIECE = 64 * 1024
DOWNLOADS_ROOT = config.ARTIFACTS_ROOT / "_downloads"       # zip files, deleted an hour after their last use
TICKET_SEC = 6 * 3600       # long enough to continue a large download that broke off, also over a slow connection
_TICKET_KEY = secrets.token_bytes(32)
_HEARTBEAT_SEC = 10


# ---- logs --------------------------------------------------------------------

def open_log(job: Job) -> IO[bytes]:
    """The log of a job, or an empty one if somebody deletes the job at this moment."""
    try:
        return open(job.log_path, "rb")
    except FileNotFoundError:
        return io.BytesIO()


def log_piece(job: Job, offset: int) -> dict:
    """What was added to the log after `offset`, at most 64 KB. Offsets count bytes."""
    with open_log(job) as f:
        offset = min(offset, f.seek(0, os.SEEK_END))
        f.seek(offset)
        data = f.read(LOG_PIECE)
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    text = decoder.decode(data)
    # A character that is cut in half belongs to the next piece.
    return {"text": text, "offset": offset + len(data) - len(decoder.getstate()[0])}


def live_log(job: Job) -> Response:
    """The log as server-sent events: every line so far, then new ones as they come, then `end`."""
    release = web.take_slot("log streams") if request.method == "GET" else lambda: None
    connection = request.environ.get("gunicorn.socket") or request.environ.get("werkzeug.socket")
    response = Response(_events(job, connection), mimetype="text/event-stream", headers={"X-Accel-Buffering": "no"})
    response.call_on_close(release)
    return response


def _events(job: Job, connection: Optional[socket.socket]) -> Iterator[str]:
    yield ": connected\n\n"                         # else not even the status is sent before the first line
    silent_since = time.monotonic()
    with open_log(job) as log:
        while True:
            ended = job.status not in jobs.ACTIVE       # before reading, or the last lines could be missed
            while line := log.readline():
                if not line.endswith(b"\n") and not ended:
                    log.seek(-len(line), os.SEEK_CUR)   # the rest of it is just being written
                    break
                yield f"data: {json.dumps({'line': line.decode('utf-8', 'replace').rstrip()})}\n\n"
                silent_since = time.monotonic()
            if ended:
                yield f"event: end\ndata: {json.dumps({'status': job.status, 'exit_code': job.exit_code})}\n\n"
                return
            if jobs.is_stopping() or _has_left(connection):
                return
            if time.monotonic() - silent_since > _HEARTBEAT_SEC:
                yield ": still here\n\n"                # fails when a visitor vanished without a word
                silent_since = time.monotonic()
            time.sleep(0.25)


def _has_left(connection: Optional[socket.socket]) -> bool:
    """Has the visitor closed the page? Heartbeats alone show that 10 to 20 seconds late, and the place is needed."""
    if connection is None:
        return False
    try:
        return connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except (BlockingIOError, ValueError):               # silent, but there; ValueError: https cannot be asked
        return False
    except OSError:
        return True


# ---- downloads ---------------------------------------------------------------

def ticket(job: Job) -> Tuple[str, int]:
    """(value, expiry) of a ticket that opens the download of this job for some hours, for anybody."""
    expires = int(time.time()) + TICKET_SEC
    return f"{expires}.{_sign(job.id, expires)}", expires


def is_valid_ticket(job_id: str, given: str) -> bool:
    parts = re.fullmatch(r"([0-9]{1,12})\.([0-9a-f]{64})", given)
    return parts is not None and hmac.compare_digest(parts[2], _sign(job_id, int(parts[1]))) \
        and int(parts[1]) > time.time()


def _sign(job_id: str, expires: int) -> str:
    return hmac.new(_TICKET_KEY, f"{job_id}.{expires}".encode(), hashlib.sha256).hexdigest()


def state_of(job: Job) -> str:
    return {"done": "has finished, but it wrote no report", "error": "failed",
            "cancelled": "was cancelled"}.get(job.status, "has not finished yet")


def archive(job: Job) -> Path:
    """The zip file with everything a finished job made. Built when it is first asked for."""
    if job.status != "done":
        raise UserError(f"Downloads are only available for completed jobs. This one {state_of(job)}.", status=409)
    target = DOWNLOADS_ROOT / f"{job.id}.zip"
    with job.zip_lock:
        if target.exists():
            storage.touch(target)
        else:
            try:
                _pack(job, target)
            except FileNotFoundError:
                if not _is_gone(job):
                    raise
        if _is_gone(job):           # somebody deleted it in the meantime
            forget_archive(job)
            raise web.no_such_job()
    return target


def _is_gone(job: Job) -> bool:
    return jobs.JOBS.get(job.id) is not job


def _pack(job: Job, target: Path) -> None:
    folder = job.folder / OUTPUT.get(job.kind, "")
    # An inspection or evaluation made no files of its own: its report and its log are the result.
    files = [p for p in storage.files_in(folder) if job.kind in OUTPUT or p in (job.result_path, job.log_path)]
    DOWNLOADS_ROOT.mkdir(exist_ok=True)
    hub.require_space(DOWNLOADS_ROOT, sum(p.stat().st_size for p in files))
    part = target.with_suffix(".part")
    try:
        # Not compressed: weights do not get smaller, and it would take minutes.
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED, strict_timestamps=False) as z:
            for path in files:
                z.write(path, path.relative_to(folder).as_posix())
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def forget_archive(job: Job) -> None:
    (DOWNLOADS_ROOT / f"{job.id}.zip").unlink(missing_ok=True)


def download(job: Job) -> Response:
    release = web.take_slot("downloads", wait=3)
    try:
        path = archive(job)
        name = f"{storage.slug(job.name or '', f'mergese-{job.kind}')}-{job.id}.zip"
        # The file is always the same, even if it had to be packed again. Browsers want to know that before they
        # continue a download that broke off.
        response = send_file(path, mimetype="application/zip", as_attachment=True, download_name=name, etag=job.id,
                             last_modified=job.finished_at)
    except FileNotFoundError:       # deleted just now
        release()
        raise web.no_such_job() from None
    except BaseException:
        release()
        raise
    # Flask hands the open file to gunicorn, which closes it when the visitor has everything or leaves.
    body: Any = response.response
    close = body.close
    body.close = lambda: (close(), release())
    return response
