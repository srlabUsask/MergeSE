"""Deletes what is past its time, and nothing else.

Only folders with the names that this server gives to uploads, datasets and jobs are touched, so whatever
else lives next to them (accounts, an operator's own files) is safe. What a waiting or running job needs
stays, however old it is.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Iterator

from server import config, hub, jobs, serve, storage, web

log = logging.getLogger("mergese")

_UPLOAD = re.compile(r"[0-9a-f]{16}")
_ZIP_KEPT_SEC = 3600


def start() -> None:
    """Clear up what an earlier run left half done, then look after the folders for as long as we run."""
    for leftover in storage._safe_iterdir(config.INCOMING_ROOT):
        storage.purge(leftover)         # uploads that were cut off by a restart
    if config.JANITOR_ENABLED:
        threading.Thread(target=_loop, daemon=True, name="mergese-cleanup").start()


def _loop() -> None:
    while not jobs.is_stopping():
        with _part():
            sweep()
        time.sleep(config.JANITOR_INTERVAL_SEC)


@contextmanager
def _part() -> Iterator[None]:
    """A problem with one part, such as the model cache or a single folder, must not keep the files in the others."""
    try:
        yield
    except Exception:
        log.exception("A part of the clean-up failed. The next try is in %s seconds.", config.JANITOR_INTERVAL_SEC)


def sweep() -> None:
    now = time.time()
    uploads, artifacts = now - config.UPLOAD_TTL_HOURS * 3600, now - config.ARTIFACT_TTL_HOURS * 3600
    for root in (config.UPLOADS_ROOT, config.DATASET_UPLOADS_ROOT, config.ARTIFACTS_ROOT, config.HUB_DATASETS_ROOT,
                 serve.DOWNLOADS_ROOT, config.HUB_CACHE):
        with _part():
            storage.empty_trash(root)
    for root in (config.UPLOADS_ROOT, config.DATASET_UPLOADS_ROOT):
        with _part():
            _expire((f for f in storage._safe_iterdir(root) if _UPLOAD.fullmatch(f.name)), uploads)
    with _part():
        _expire((f for f in storage._safe_iterdir(config.ARTIFACTS_ROOT) if jobs.JOB_ID.fullmatch(f.name)), artifacts,
                forget=_forget_job)
    with _part():
        rows = storage._safe_iterdir(config.HUB_DATASETS_ROOT)
        _expire((f for f in rows if f.suffix in (".csv", ".part")), uploads)
        left = storage._safe_iterdir(config.HUB_DATASETS_ROOT)
        # The notes about rows that are gone.
        _expire((f for f in left if f.suffix == ".json" and f.with_suffix(".csv") not in left), uploads)
    with _part():
        packed = storage._safe_iterdir(serve.DOWNLOADS_ROOT)
        _expire((f for f in packed if f.suffix in (".zip", ".part")), now - _ZIP_KEPT_SEC)
    with _part():
        hub.evict()
    with _part():
        if web.store() is not None:
            web.store().prune()


def _expire(paths: Iterable[Path], before: float, forget: Callable[[Path], bool] = lambda path: True) -> None:
    """Delete those that were last used before this time and that no job needs."""
    for path in paths:
        with _part():
            with jobs.JOBS_LOCK:        # new jobs register their files under this lock
                # 0 means that nobody can tell when it was used, so it stays.
                if not 0 < storage.last_used(path) < before or jobs.users_of(path) or not forget(path):
                    continue
                gone = storage.retire(path)
            log.info("Deleting %s: its time is up.", path.name)
            storage.purge(gone)


def _forget_job(folder: Path) -> bool:
    """Take the job out of the list. False when it has not ended yet."""
    job = jobs.JOBS.get(folder.name)
    if job is None:
        return True
    if job.status in jobs.ACTIVE:
        return False
    del jobs.JOBS[job.id]
    serve.forget_archive(job)
    return True
