"""Room on the disk, and each visitor's share of it.

What is still on its way counts as well: uploads that arrive at this moment, and the results that waiting and running
jobs will write. Otherwise a visitor could exceed every limit by doing many things at the same time.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional, Set

from mergese_tasks import UserError
from server import config, hub, jobs, storage

_LOCK = threading.Lock()        # nobody else may be promised the same space between counting and promising
_uploads: Set["Upload"] = set()


class Upload:
    """An upload on its way, with the space that is promised to it."""

    def __init__(self, owner: Optional[str]):
        self.owner = owner
        self.size = self.on_disk = 0

    def needs(self, size: int, copies: int = 1) -> None:
        """What will be kept of it has this size. For a while there will be several copies of it."""
        with _LOCK:
            self.size = self.on_disk = 0        # or it would count twice
            _require(self.owner, config.INCOMING_ROOT, size, size * copies,
                     f"With this upload, {storage.in_words(size)},")
            self.size, self.on_disk = size, size * copies

    def arrive(self, folder: Path, place: Path) -> None:
        """Move it to its place. From now on it counts as files, and no longer as a promise."""
        with _LOCK:
            folder.rename(place)
            self.size = self.on_disk = 0


@contextmanager
def for_an_upload(owner: Optional[str], size: int) -> Iterator[Upload]:
    """Promise space to an upload while it is received. `size` is what it says itself, or 0."""
    upload = Upload(owner)
    try:
        _uploads.add(upload)
        upload.needs(size, copies=2)            # as it arrives, and unpacked or checked
        yield upload
    finally:
        _uploads.discard(upload)


@contextmanager
def for_a_job(owner: Optional[str], size: int) -> Iterator[None]:
    """Inside of this block, register a job that will write about `size` bytes: 0 if it is only a report, 1 if nobody
    knows. From then on they count (jobs.Job.promised)."""
    about = f", about {storage.in_words(size)}," if size > 1 else ""
    with _LOCK:
        _require(owner, config.ARTIFACTS_ROOT, size, size, f"With the result of this job{about}")
        yield


def _require(owner: Optional[str], where: Path, size: int, on_disk: int, words: str) -> None:
    hub.require_space(where, on_disk and on_disk + _on_the_way(where))
    if owner is None or not config.MAX_VISITOR_BYTES or not size:
        return
    active = {j.folder: j.promised for j in jobs.visible_to(owner) if j.status in jobs.ACTIVE}
    promised = sum(active.values()) + sum(u.size for u in list(_uploads) if u.owner == owner)
    folders = (f for root in (config.UPLOADS_ROOT, config.DATASET_UPLOADS_ROOT, config.ARTIFACTS_ROOT)
               for f in storage._safe_iterdir(root))
    kept = sum(storage.size_of(f) for f in folders if f not in active and storage._read_owner(f) == owner)
    if kept + promised + size > config.MAX_VISITOR_BYTES:
        raise UserError(f"Your files on this server take up {storage.in_words(kept + promised)}"
                        f"{', including uploads and jobs that have not finished' if promised else ''}. {words} they "
                        f"would exceed the limit of {storage.in_words(config.MAX_VISITOR_BYTES)}.",
                        "Delete uploads or results you no longer need.", status=413)


def _on_the_way(where: Path) -> int:
    """Bytes that uploads and jobs will still write to the disk that holds this folder."""
    disk = where.stat().st_dev
    uploads = sum(u.on_disk for u in list(_uploads)) if config.INCOMING_ROOT.stat().st_dev == disk else 0
    results = sum(j.promised for j in jobs.visible_to(None) if j.status in jobs.ACTIVE) \
        if config.ARTIFACTS_ROOT.stat().st_dev == disk else 0
    return uploads + results
