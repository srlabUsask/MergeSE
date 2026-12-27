"""Jobs: the record of each one, the queue, and what survives a restart.

A job is a folder under MERGESE_ARTIFACTS named after its id. job.json inside is the record, log.txt the
output, report.json the result, and merged/ or exported/ the files it made. The record is written when
the job is accepted, when it starts and when it ends, so finished jobs are still there after a restart.
"""
from __future__ import annotations

import fcntl
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, TextIO

from mergese_tasks import UserError
from server import config, storage

if TYPE_CHECKING:
    from server.auth import AuthStore, Client
    from server.refs import Source

log = logging.getLogger("mergese")

ACTIVE = ("pending", "running")
ENDED = ("done", "error", "cancelled")
JOB_ID = re.compile(r"[0-9a-f]{12}")
_RECORD = "job.json"
_SAVED = ("id", "kind", "name", "title", "status", "created_at", "started_at", "finished_at", "params", "cli",
          "error", "exit_code", "output", "summary", "has_result")


@dataclass(eq=False)
class Job:
    id: str
    kind: str                                   # inspect / merge / evaluate / export
    owner: Optional[str] = None                 # who submitted it; None while sign-in is off
    name: Optional[str] = None                  # what the visitor called it
    title: str = ""                             # the name, or a description when there is none
    status: str = "pending"                     # pending / running / done / error / cancelled
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    params: Dict[str, Any] = field(default_factory=dict)    # as submitted
    cli: str = ""                               # the same job as a command, with references for paths
    error: Optional[str] = None
    exit_code: Optional[int] = None
    output: Optional[dict] = None               # {ref, size, can_evaluate}
    summary: Optional[dict] = None              # the few facts that a list of jobs shows
    has_result: bool = False

    # Only while it waits or runs; not part of the record.
    stage: Optional[str] = None                 # downloading / running
    progress: Optional[dict] = None
    args: list = field(default_factory=list)    # (option or None, value or Source or None), in order
    sources: List["Source"] = field(default_factory=list)
    # What comes from the Hub: where it is, once it is here.
    places: Dict["Source", Optional[Path]] = field(default_factory=dict)
    first_rows_only: bool = False               # does the dataset on the Hub have more rows than were read?
    cli_for_first_rows: str = ""                # the command that scores the same rows in that case
    promised: int = 0                           # bytes that its result will take up, about (quota.py)
    for_operator: bool = False                  # its error goes into the server's log, so it repeats no input
    settled: threading.Event = field(default_factory=threading.Event)       # nothing of it computes any more
    zip_lock: Any = field(default_factory=threading.Lock)

    @property
    def folder(self) -> Path:
        return config.ARTIFACTS_ROOT / self.id

    @property
    def log_path(self) -> Path:
        return self.folder / "log.txt"

    @property
    def result_path(self) -> Path:
        return self.folder / "report.json"


JOBS: Dict[str, Job] = {}
JOBS_LOCK = threading.RLock()
_QUEUE: List[Job] = []                          # waiting jobs, first come, first served
_WAKE = threading.Condition(JOBS_LOCK)


# ---- accepting a job ---------------------------------------------------------

class _CapacityError(UserError):
    """The queue or the caller's share of it is full."""


def _admit_job(client: Optional["Client"], store: Optional["AuthStore"], kind: str,
               sources: Optional[List["Source"]] = None, **facts: Any) -> Job:
    """Check all limits and register the job, in one step. `facts` are more fields of the job.

    Checking and registering share one critical section: done separately, requests that arrive
    together all pass the check before any of them counts.
    """
    owner = client.client_id if client else None
    if client is not None:
        store.check_and_reserve(client)                     # today's budget; the rest is checked below
    try:
        with JOBS_LOCK:
            active = [j for j in JOBS.values() if j.status in ACTIVE]
            if len(active) >= config.MAX_QUEUE:
                raise _CapacityError("The server is busy: it has "
                                     f"{len(active)} waiting or running job{'s' * (len(active) != 1)}.",
                                     "Try again in a minute.", status=429, retry_after=30)
            mine = sum(1 for j in active if j.owner == owner)
            if client is not None and mine >= client.tier.max_active:
                raise _CapacityError(f"You already have {mine} active job{'s' * (mine != 1)}, "
                                     "which is the most you can have at a time.",
                                     "Wait until one finishes, or cancel one.", status=429, retry_after=30)
            # Cleaning up holds the same lock, so from here on the files are safe.
            for source in sources or []:
                if source.folder is not None and not source.folder.is_dir():
                    raise UserError(f"{source.ref} has just been deleted.", "Pick another one.")
            if kind == "merge" and not facts.get("name"):
                # Its result is a model that people compare with others, so two of them need two names.
                facts["title"] = storage.numbered(facts.get("title", ""),
                                                  {j.title for j in JOBS.values() if j.owner == owner})
            job = Job(id=uuid.uuid4().hex[:12], kind=kind, owner=owner, sources=sources or [], **facts)
            JOBS[job.id] = job
    except BaseException:
        if client is not None:
            store.release_reservation(client)               # refused, so it does not count
        raise
    return job


def launch(job: Job) -> None:
    """Hand an admitted job to the queue."""
    try:
        job.folder.mkdir(parents=True, exist_ok=True)
        storage._write_owner(job.folder, job.owner)
        job.log_path.touch()
        save(job)
    except BaseException:       # it will never run, so it must not take up a place
        with JOBS_LOCK:
            JOBS.pop(job.id, None)
        storage.purge(job.folder)
        raise
    with _WAKE:
        if job.status == "pending":     # its owner may already have cancelled it
            _QUEUE.append(job)
            _WAKE.notify()


def save(job: Job) -> None:
    storage.write_json(job.folder / _RECORD, {k: getattr(job, k) for k in _SAVED})


def _try_to_save(job: Job) -> None:
    try:
        save(job)
    except OSError as e:
        log.error("The record of job %s could not be written: %s", job.id, e)


# ---- questions about jobs ----------------------------------------------------

def public(job: Job) -> dict:
    """The job object of the API. `finish` holds the same lock, so nobody sees a job that has half ended."""
    with JOBS_LOCK:
        data = {k: getattr(job, k) for k in _SAVED}
        data["queue_position"] = _QUEUE.index(job) + 1 if job in _QUEUE else None
        data["stage"] = "queued" if job.status == "pending" else job.stage
        data["progress"] = job.progress
        data["expires_at"] = None if job.status in ACTIVE else expires_at(job)
    return data


def expires_at(job: Job) -> Optional[float]:
    return storage.expires_at(storage.last_used(job.folder) or job.created_at, config.ARTIFACT_TTL_HOURS)


def visible_to(owner: Optional[str]) -> List[Job]:
    """The caller's jobs, newest first."""
    with JOBS_LOCK:
        found = [j for j in JOBS.values() if owner is None or j.owner == owner]
    return sorted(found, key=lambda j: j.created_at, reverse=True)


def users_of(path: Path) -> List[Job]:
    """Waiting or running jobs that read this folder or file."""
    with JOBS_LOCK:
        return [j for j in JOBS.values() if j.status in ACTIVE
                and (path in j.places.values() or any(path in (s.folder, s.path) for s in j.sources))]


def hub_models_in_use() -> Set[str]:
    with JOBS_LOCK:
        return {s.hub_model for j in JOBS.values() if j.status in ACTIVE
                for s in (*j.sources, *j.places) if s.hub_model}


# ---- while a job runs --------------------------------------------------------

def show(job: Job, stage: str, progress: Optional[dict] = None) -> None:
    """Let people see what a running job is doing."""
    with JOBS_LOCK:
        if job.status == "running":
            job.stage, job.progress = stage, progress


def expect(job: Job, sources: List["Source"]) -> None:
    """The job gets these from the Hub. From now on nobody may delete them, until it has ended."""
    with JOBS_LOCK:
        job.places.update({s: None for s in sources if s not in job.places})


# ---- ending a job ------------------------------------------------------------

def finish(job: Job, status: str, error: Optional[str] = None, **facts: Any) -> None:
    """Record how a job ended, with everything it produced (`facts`: exit_code, output, summary, has_result).

    All in one step: whoever sees that a job is done also sees its result. A job that was cancelled in
    the meantime stays cancelled.
    """
    with JOBS_LOCK:
        if job.status in ACTIVE:
            job.status, job.error, job.finished_at = status, error, time.time()
            for name, value in facts.items():
                setattr(job, name, value)
        job.stage = job.progress = None
        for source in job.sources:
            if source.folder is not None:
                storage.touch(source.folder)        # just used, so they are kept as long as new ones
        job.sources, job.places, job.args = [], {}, []
        if JOBS.get(job.id) is job:     # else it was deleted right after it was cancelled
            _try_to_save(job)


def cancel(job: Job) -> bool:
    """Stop a job in any state. False when it had already ended."""
    with JOBS_LOCK:
        if job.status not in ACTIVE:
            return False
        if job.status == "pending":
            job.settled.set()
            if job in _QUEUE:
                _QUEUE.remove(job)
        finish(job, "cancelled")        # the thread that runs it notices and stops its process
    return True


def delete(job: Job) -> None:
    """Remove a job that has ended, with all its files."""
    with JOBS_LOCK:
        if job.status in ACTIVE:
            raise UserError("This job has not finished yet.", "Cancel it first.", status=409)
        busy = users_of(job.folder)
        if busy:
            raise UserError(f"This result is needed by a job that has not finished: {busy[0].title}.",
                            "Wait until it has finished, or cancel it.", status=409)
        JOBS.pop(job.id, None)
        gone = storage.retire(job.folder)
    storage.purge(gone)


def tidy(job: Job) -> None:
    """Delete what a job no longer needs: scratch files always, its output unless it succeeded."""
    for name in ["home", "tmp", "in"] + (["merged", "exported"] if job.status != "done" else []):
        storage.purge(job.folder / name)


# ---- running the queue -------------------------------------------------------

_threads: List[threading.Thread] = []
_started_in: Optional[int] = None               # the process that has these threads
_stopping = threading.Event()


def _work_through_queue(run: Callable[[Job], None]) -> None:
    while True:
        with _WAKE:
            while not _QUEUE and not _stopping.is_set():
                _WAKE.wait(timeout=1)
            if _stopping.is_set():
                return
            job = _QUEUE.pop(0)
            job.status, job.stage, job.started_at = "running", "running", time.time()
            _try_to_save(job)
        try:
            _work_on(job, run)
        except Exception:       # whatever it was, the next job still has to run
            log.exception("Job %s could not be put away.", job.id)


def _work_on(job: Job, run: Callable[[Job], None]) -> None:
    log.info("Job %s (%s) started.", job.id, job.kind)
    try:
        run(job)
    except Exception:
        log.exception("Job %s failed inside the server.", job.id)
        finish(job, "error", "The server had a problem with this job. Try it again. If that does not help, "
                             "tell the operator the number of the job.", for_operator=True)
    job.settled.set()
    if not _stopping.is_set():
        if job.for_operator:
            log.warning("Job %s ended: %s. %s", job.id, job.status, job.error)
        else:
            # The reason may repeat what a visitor typed, and this log is kept for longer than their files.
            log.info("Job %s ended: %s.%s", job.id, job.status, f" See {job.log_path}." * bool(job.error))
        tidy(job)


def start(run: Callable[[Job], None]) -> None:
    """Load the jobs of earlier runs, then start working. `run` executes one job from start to end."""
    global _started_in
    _load()
    _started_in = os.getpid()
    for n in range(config.MAX_CONCURRENT):
        thread = threading.Thread(target=_work_through_queue, args=(run,), daemon=True, name=f"mergese-job-{n + 1}")
        thread.start()
        _threads.append(thread)


def is_started() -> bool:
    """False in a copy of the process that called `start`: threads are not copied."""
    return _started_in == os.getpid()


def is_stopping() -> bool:
    return _stopping.is_set()


def announce_stop() -> None:
    """The server is about to end: stop running jobs and end log streams. Safe to call from a signal handler."""
    if not _stopping.is_set():      # the signal may have come in the middle of the line below
        _stopping.set()


def stop() -> None:
    """End all work and give up the folders. Running jobs count as interrupted at the next start."""
    announce_stop()
    with _WAKE:
        _WAKE.notify_all()
    for thread in _threads:
        thread.join(timeout=15)
    release_folders()


def _load() -> None:
    for folder in storage._safe_iterdir(config.ARTIFACTS_ROOT):
        if not JOB_ID.fullmatch(folder.name):
            continue
        record = storage.read_json(folder / _RECORD)
        try:
            job = Job(owner=storage._read_owner(folder), **{k: record[k] for k in _SAVED if k in record})
            usable = job.id == folder.name and job.status in ACTIVE + ENDED and isinstance(job.created_at, float)
        except TypeError:
            usable = False
        if not usable:
            continue        # from a version without records, or damaged; it goes when its time is up
        if job.status in ACTIVE:
            waited = job.status == "pending"
            job.status, job.finished_at = "error", time.time()
            job.error = ("The server restarted before this job could start. Please start it again." if waited else
                         "The server restarted while this job was running. Please start it again.")
            tidy(job)
            _try_to_save(job)
        JOBS[job.id] = job


# ---- one server per folder ---------------------------------------------------

_locks: List[TextIO] = []


def claim_folders(wait: bool) -> Optional[Path]:
    """Make sure that no other process works with our jobs or our uploads. Held until this process ends. Returns the
    folder that another one has, None if all are ours.

    Jobs live in memory. A second process would not know them: it would answer 404 for them, call
    them interrupted, and clean up files they still need. It would also delete uploads by its own rules, and show
    them to everybody if its sign-in is off. With `wait`, a surplus process stands by
    until the first one is gone; that also makes restarts without a gap safe.
    """
    for folder in sorted({config.ARTIFACTS_ROOT, config.UPLOADS_ROOT}):     # in one order, so that no two wait in turn
        if not _claim(folder, wait):
            release_folders()
            return folder
    return None


def _claim(folder: Path, wait: bool) -> bool:
    lock = open(folder / ".lock", "a")
    _locks.append(lock)
    warned = False
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if not wait:
                return False
            if not warned:
                log.warning("Another MergeSE process is using %s. This one waits and serves nobody until the other "
                            "ends. If you did not just restart the server, start gunicorn with one worker: "
                            "gunicorn -c python:server.gunicorn_conf server.app:app. A second server needs its own "
                            "MERGESE_ARTIFACTS and MERGESE_UPLOADS.", folder)
                warned = True
            time.sleep(0.5)
        except OSError as e:
            log.warning("%s does not support locks (%s). Make sure only one server uses it.", folder, e)
            return True


def release_folders() -> None:
    while _locks:
        _locks.pop().close()
