"""Runs one job from start to end, in a thread of the queue.

First a process with network access fetches what is missing from the Hugging Face Hub. Then the command line
tool runs: in a process of its own, in the job's folder, with limits, and without the server's environment.
"""
from __future__ import annotations

import errno
import json
import logging
import math
import os
import select
import shutil
import signal
import site
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from mergese_data import SAMPLED_FROM, HubDataset
from mergese_models import has_vocabulary
from mergese_tasks import lacking
from server import config, facts, hub, jobs, scrub, storage
from server.jobs import Job
from server.refs import Source, file_names

log = logging.getLogger("mergese")

_TICK = 0.25                # seconds between two looks at whether the job was cancelled
_MAX_LINE = 64 * 1024
_PROGRESS = "[progress] "
OUTPUT = {"merge": "merged", "export": "exported"}      # the folder that a job of this kind fills
_DISK_FULL = "The disk of this server is full. Try again later, or tell the operator."
# If a job lacks one of these, the tool gives advice to the owner of the computer. Visitors read this instead. It is
# about the download if that is what failed, because a job can go on with an earlier copy.
_LACKS = {
    "job": {
        errno.ENOMEM: "The server has too little memory for this job. Use fewer or smaller models, or a smaller batch "
                      "size.",
        errno.EAGAIN: "The server cannot run this job right now, because too much else is running on it. Try again "
                      "later.",
        errno.EFBIG: "The job was stopped because it wrote a file that is larger than this server allows.",
    },
    "download": {
        errno.ENOMEM: "The server has too little memory for this download right now. Try again later.",
        errno.EAGAIN: "The server cannot download anything right now, because too much else is running on it. "
                      "Try again later.",
        errno.EFBIG: "The download was stopped because one of its files is larger than this server allows.",
    }}
_FOR_VISITORS = {what: {lacking(OSError(number, os.strerror(number))): words for number, words in {
    **table, errno.ENOSPC: _DISK_FULL, errno.EDQUOT: _DISK_FULL}.items()} for what, table in _LACKS.items()}


class _Failed(Exception):
    """The job ends with this message. What is `for_operator` also goes into the server's log: a limit of the server or
    a problem that it has, but nothing that a visitor typed."""

    def __init__(self, message: str, exit_code: Optional[int] = None, for_operator: bool = False):
        super().__init__(message)
        self.exit_code = exit_code
        self.for_operator = for_operator


class _Stopped(Exception):
    """The job was cancelled, or the server is shutting down."""


def run(job: Job) -> None:
    out = _Output(job)
    try:
        notes, versions = _fetch(job, out)
        jobs.show(job, "running")
        process = _build_worker(job, _command(job, _arguments(job, out)))
        code = _follow(job, process, out, config.WORKER_TIMEOUT_SEC,
                       f"The job was stopped after {_duration(config.WORKER_TIMEOUT_SEC)}, the time limit of this "
                       "server. Use fewer or smaller models, or fewer rows of data.")
        if code:
            said = out.error()
            of_the_server = _FOR_VISITORS["job"].get(said) if said else _how_it_ended(code, out)
            raise _Failed(of_the_server or str(said), code, for_operator=bool(of_the_server))
        _store(job, out, notes, versions)
    except _Stopped:
        pass
    except _Failed as e:
        if out.error() != str(e):
            out.write(f"Error: {e}\n")
        jobs.finish(job, "error", str(e), exit_code=e.exit_code, for_operator=e.for_operator)
    except OSError as e:
        if e.errno not in (errno.ENOSPC, errno.EDQUOT):
            raise
        jobs.finish(job, "error", _DISK_FULL, for_operator=True)
    finally:
        out.close()


# ---- what a job prints -------------------------------------------------------

class _Output:
    """Takes in what the processes of a job print. Progress goes to the job object, the rest to its log."""

    def __init__(self, job: Job):
        self._job = job
        self._file = open(job.log_path, "ab", buffering=0)
        self._space = config.MAX_LOG_BYTES
        self._rest = b""
        self._last: deque = deque(maxlen=300)
        self.names = scrub.Names(job.folder, {})
        self.stage = "running"      # what progress is about: this, or "downloading"

    def read(self, data: bytes) -> None:
        *lines, self._rest = (self._rest + data).split(b"\n")
        if len(self._rest) > _MAX_LINE:
            lines.append(self._rest)
            self._rest = b""
        self.write("".join(self._line(line) for line in lines))

    def end_line(self) -> None:
        """A process may end without a line break after its last words."""
        if self._rest:
            self.read(b"\n")

    def close(self) -> None:
        self._file.close()

    def _line(self, raw: bytes) -> str:
        # Where a line was drawn over and over, only its last state counts.
        text = raw.decode("utf-8", "replace").rstrip("\r").rsplit("\r", 1)[-1]
        if text.startswith(_PROGRESS):
            self._show(text[len(_PROGRESS):])
            return ""
        text = self.names.clean(text)
        self._last.append(text)
        return text + "\n"

    def _show(self, text: str) -> None:
        try:
            told = json.loads(text)
            done, total, label = told["done"], told["total"], self.names.clean(str(told["label"]))[:200]
            if not all(type(n) in (int, float) and math.isfinite(n) and n >= 0 for n in (done, total)):
                return
        except (ValueError, KeyError, TypeError):
            return
        jobs.show(self._job, self.stage, {"done": done, "total": total, "label": label})

    def write(self, text: str) -> None:
        data = text.encode("utf-8", "replace")
        if len(data) > self._space:
            data = data[:self._space].rpartition(b"\n")[0] + b"\n[The rest of this log was left out: it is too long.]\n"
            data, self._space = data if self._space else b"", 0
        else:
            self._space -= len(data)
        self._file.write(data)

    def last_words(self) -> str:
        return "\n".join(self._last)

    def error(self) -> Optional[str]:
        """The message that a failed command ends with: `Error: ...`, which may span several lines."""
        lines = list(self._last)
        for i in reversed(range(len(lines))):
            if lines[i].startswith("Error: "):
                return "\n".join(lines[i:])[len("Error: "):].strip()[:2000] or None
        return None


def _how_it_ended(code: int, out: _Output, what: str = "job") -> str:
    """What an exit code means, for a process that did not say itself what went wrong. `what` is "job" or "download"."""
    number = -code if code < 0 else code - 128      # shells report a signal as 128 + its number
    if number == signal.SIGKILL:
        return (f"The system stopped this {what}, most likely because the server ran out of memory. "
                + ("Try fewer or smaller models, or a smaller batch size." if what == "job" else "Try again later."))
    if number == signal.SIGXCPU:
        return (f"The {what} was stopped after {_duration(config.WORKER_CPU_SEC)} of computing time, the limit of this "
                "server. Use fewer or smaller models, or fewer rows of data.")
    if number == signal.SIGXFSZ:
        return _LACKS[what][errno.EFBIG]
    # Libraries in C++ and Rust abort if they cannot go on, and Python ends with 1. Their last words may say why.
    if code == 1 or number == signal.SIGABRT:
        missing = _FOR_VISITORS[what].get(lacking(RuntimeError(out.last_words())))
        if missing:
            return missing
    if number > 0:
        try:
            name = signal.Signals(number).name
        except ValueError:
            name = str(number)
        return (f"The {what} crashed (signal {name}). Try it again. If that does not help, tell the operator the "
                "number of this job.")
    return f"The {what} stopped with an unexpected error (exit code {code}). The log of this job shows more."


def _duration(seconds: float) -> str:
    size, name = next((unit for unit in ((3600, "hour"), (60, "minute")) if seconds >= unit[0]), (1, "second"))
    return f"{seconds / size:.3g} {name}{'s' * (seconds != size)}"


# ---- processes ---------------------------------------------------------------

_UNSHARE_BIN = shutil.which("unshare")


def _probe_netns() -> bool:
    """Can we start processes without any network? Docker's default sandbox, for one, does not allow it."""
    if not _UNSHARE_BIN:
        return False
    try:
        return subprocess.run([_UNSHARE_BIN, "-rn", "--", "true"], capture_output=True, timeout=5).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


NETNS_OK = _probe_netns()


def is_offline() -> bool:
    """Do jobs run without a network? Then they cannot reach this server, a database or a cloud's metadata
    service either."""
    return config.WORKER_OFFLINE and NETNS_OK


def _build_worker(job: Job, command: List[str], network: bool = False) -> subprocess.Popen:
    """Start `command` in the job's folder, in a process group of its own, with limits."""
    limits = (config.WORKER_CPU_SEC, config.WORKER_MAX_FILE_BYTES, config.WORKER_MAX_NPROC, config.WORKER_AS_BYTES)
    command = [sys.executable, "-I", "-S", str(config.HERE / "sandbox.py"), str(os.getpid()), *map(str, limits),
               *command]
    if not network and is_offline():
        command = [_UNSHARE_BIN, "-rn", "--", *command]
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            cwd=str(job.folder), env=_environment(job, network), start_new_session=True)


def _environment(job: Job, network: bool) -> Dict[str, str]:
    """Only what a job needs. The server's own environment holds secrets and is never passed on."""
    home, tmp = job.folder / "home", job.folder / "tmp"
    home.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(exist_ok=True)
    threads = str(config.WORKER_THREADS)
    env = {
        "PATH": "/usr/bin:/bin", "HOME": str(home), "TMPDIR": str(tmp),
        "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1",
        # Plain text for the log. (Do not set FORCE_COLOR: any value, even 0, makes `rich` act as in a terminal.)
        "NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "110",
        "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads,
        "RAYON_NUM_THREADS": threads,
        "HF_HUB_CACHE": str(tmp / "hub"), "HF_HUB_DISABLE_TELEMETRY": "1",      # see _offer_tokenizer
    }
    if site.ENABLE_USER_SITE:
        env["PYTHONUSERBASE"] = site.getuserbase()      # packages from `pip install --user`; HOME has changed
    else:
        env["PYTHONNOUSERSITE"] = "1"
    for name in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"):
        if name in os.environ:
            env[name] = os.environ[name]
    if network:
        env.update(_for_downloads(tmp))
    elif config.WORKER_OFFLINE:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return env


def _for_downloads(tmp: Path) -> Dict[str, str]:
    """The operator's settings for the Hub and for reaching the internet."""
    wanted = {"SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE", "MERGESE_MIN_FREE_BYTES"}
    env = {name: value for name, value in os.environ.items() if name in wanted
           or name.startswith(("HF_", "MERGESE_HF_"))
           or name.lower() in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")}
    env.update(PYTHONPATH=str(config.ROOT), HF_HUB_CACHE=str(config.HUB_CACHE), HF_DATASETS_CACHE=str(tmp / "datasets"),
               HF_MODULES_CACHE=str(tmp / "modules"), HF_HUB_DISABLE_PROGRESS_BARS="1",
               # config.py looks at the usual folder if there is none, and that may be one that it refuses.
               MERGESE_ARTIFACTS=str(config.ARTIFACTS_ROOT),
               # Every model keeps its own files, so that deleting its folder (hub.evict) really frees the space.
               HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_SHARED_BLOBS="1",
               HF_DATASETS_DISABLE_PROGRESS_BARS="1", HF_HUB_VERBOSITY="error", DATASETS_VERBOSITY="error",
               PYTHONWARNINGS="ignore", MERGESE_HF_USE_TOKEN=str(int(config.HUB_USE_TOKEN)))
    if config.HUB_USE_TOKEN:
        env["HF_HOME"] = str(config.HUB_HOME)           # where `hf auth login` keeps the token
    else:
        for name in ("HF_TOKEN", "HF_TOKEN_PATH", "HF_HOME"):
            env.pop(name, None)
        env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    return env


def _follow(job: Job, process: subprocess.Popen, out: _Output, seconds: float, too_long: str) -> int:
    """Take in what the process prints until it ends, and return its exit code."""
    deadline = time.monotonic() + seconds
    pipe = process.stdout
    try:
        while pipe or process.poll() is None:
            if job.status != "running" or jobs.is_stopping():
                raise _Stopped
            if time.monotonic() > deadline:
                raise _Failed(too_long, for_operator=True)
            if pipe is None:
                time.sleep(_TICK / 5)
            elif select.select([pipe], [], [], _TICK)[0]:
                data = os.read(pipe.fileno(), _MAX_LINE)
                out.read(data)
                pipe = pipe if data else None
            elif process.poll() is not None:
                pipe = None         # it ended, but something it started still holds the other end
        return process.returncode
    finally:
        _end(process)
        out.end_line()


def _end(process: subprocess.Popen) -> None:
    """Stop a process and everything it started, politely first."""
    if process.poll() is None:
        _signal_group(process, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    _signal_group(process, signal.SIGKILL)      # also reaches what an ended process left behind
    process.wait()
    process.stdout.close()


def _signal_group(process: subprocess.Popen, number: int) -> None:
    try:
        os.killpg(process.pid, number)
    except (ProcessLookupError, PermissionError):
        pass


# ---- before the job ----------------------------------------------------------

def _local(job: Job, source: Source) -> Path:
    path = job.places.get(source) or source.path
    if path is None or not path.exists():
        raise _Failed(f"{source.ref} is not on this server any more.")
    return path


def _fetch(job: Job, out: _Output) -> Tuple[List[str], Dict[str, str]]:
    """Get what the job reads from the Hub: (what to know about it, which version of each)."""
    sources = list(dict.fromkeys(job.sources))
    from_hub = [s for s in sources if s.hub_model or s.hub_dataset]
    for source in sources:
        if source not in from_hub:
            _local(job, source)         # before anybody waits for a download
    jobs.expect(job, from_hub)
    notes, versions = _get(job, out, from_hub, "model")

    # A model may have been saved without its tokenizer. The tool then takes the one of the model it was made
    # from, and says so. If that cannot be had, the tool explains what is missing.
    have = {s.hub_model: s for s in from_hub}
    bases = [have.get(base) or Source(base, base, storage.slug(base.split("/")[-1], "model"), hub_model=base)
             for base in sorted(_bases_to_read_with(job))]
    jobs.expect(job, bases)
    more_notes, more_versions = _get(job, out, [s for s in bases if not job.places.get(s)], "tokenizer")
    for source in bases:
        if job.places.get(source):
            _offer_tokenizer(job, source.hub_model, job.places[source])
    notes += more_notes
    out.write("".join(f"Warning: {note}\n" for note in notes))
    return notes, {**versions, **more_versions}


def _get(job: Job, out: _Output, sources: List[Source], what: str) -> Tuple[List[str], Dict[str, str]]:
    """The current version of these models, or of their tokenizers, or datasets. If the Hub cannot be asked, the version
    that is here will do, with a note that says so."""
    names = [f"hf-dataset://{s.hub_dataset.id}" if s.hub_dataset else s.hub_model for s in sources]
    kept = [_kept(s, what) for s in sources]
    if config.HUB_DOWNLOADS and sources:
        if what == "model" and any(s.hub_model and not k for s, k in zip(sources, kept)):
            hub.evict(config.HUB_MODEL_MAX_BYTES)       # nobody knows yet how large it is
        answers = _ask_hub(job, out, [
            {**({"dataset": asdict(s.hub_dataset), "place": str(hub.rows_place(s.hub_dataset))}
                if s.hub_dataset else {what: s.hub_model}), "kept": bool(k)} for s, k in zip(sources, kept)])
    else:
        answers = [k or {"problem": f"{name} is not on this server.", "use_kept": False, "for_operator": False}
                   for name, k in zip(names, kept)]
    hopeless = [a for a in answers if a and "problem" in a and not a["use_kept"]]
    if hopeless and what == "model":
        raise _Failed(hopeless[0]["problem"], for_operator=hopeless[0]["for_operator"])
    for problem in sorted({a["problem"] for a in answers if a.get("for_operator")}):
        log.warning("Job %s goes on, but could not download all that it wanted. %s", job.id, problem)

    notes, versions = [], {}
    for source, name, answer, copy in zip(sources, names, answers, kept):
        if "problem" in answer and not answer["use_kept"]:
            out.write(answer["problem"] + "\n")
            continue
        if "problem" in answer:
            answer = {**copy, "notes": [*copy["notes"], f"{answer['problem']} This job used the copy of {name} that "
                                                        "was here already. There may be a newer version."]}
        elif source.hub_model and config.HUB_DOWNLOADS:
            hub.remember(name, what, answer["version"], answer["public"])
        job.places[source] = Path(answer["path"])
        if answer.get("first_rows_only"):
            job.first_rows_only, job.cli = True, job.cli_for_first_rows
            notes.append(_only_the_first(source.hub_dataset))
        notes += answer["notes"]
        versions[name] = answer["version"]
        out.write(f"{name} is version {answer['version'][:7]}\n")
    return notes, versions


def _only_the_first(data: HubDataset) -> str:
    """What to know if a dataset has more rows than were read."""
    most = config.HUB_DATASET_MAX_ROWS
    return (f"Only the first {data.rows:,} rows of {data.id} were read. "
            + (f"Without a limit, this server reads {most:,}." if data.rows < most else
               "This server does not read more than that from Hugging Face.")
            + " On your own computer, MergeSE picks from more rows, so its scores differ." * (data.rows < SAMPLED_FROM))


def _kept(source: Source, what: str) -> Optional[dict]:
    """What is here already, in the form of an answer of fetch.py."""
    if source.hub_dataset:
        return hub.kept_rows(source.hub_dataset)
    path = hub.cached(source.hub_model, what)
    return {"path": str(path), "version": path.name, "notes": []} if path else None


def _ask_hub(job: Job, out: _Output, wanted: List[dict]) -> List[dict]:
    """Run fetch.py, and return its answers."""
    out.stage = "downloading"
    answers = job.folder / "tmp" / "hub.json"
    process = _build_worker(job, [sys.executable, "-m", "server.fetch", json.dumps(wanted), str(answers)], network=True)
    try:
        code = _follow(job, process, out, config.DOWNLOAD_TIMEOUT_SEC,
                       f"The download from Hugging Face was stopped after {_duration(config.DOWNLOAD_TIMEOUT_SEC)}. "
                       "Try again later. If the model is large or the connection slow, the operator can allow more "
                       "time (MERGESE_DOWNLOAD_TIMEOUT_SEC).")
        problem = (_how_it_ended(code, out, "download") if code
                   else "The download from Hugging Face ended without a result. Try again.")
    except _Failed as e:
        problem = str(e)
    finally:
        out.stage = "running"
        hub.evict()
    found = storage.read_json(answers) or [{"problem": problem, "use_kept": item["kept"], "for_operator": True}
                                           for item in wanted]
    for answer in found:
        if answer and "problem" in answer:
            answer["problem"] = _FOR_VISITORS["download"].get(answer["problem"], answer["problem"])
        elif answer:
            answer["path"] = storage.from_utf8(answer["path"])
    return found


def _bases_to_read_with(job: Job) -> Set[str]:
    """Hub models whose tokenizer this job needs, because a model that it runs has none."""
    if job.kind not in ("evaluate", "export") and ("--method", "architecture") not in job.args:
        return set()
    folders = [path for path in (_local(job, s) for s in job.sources) if path.is_dir()]
    found = {(facts.model_facts(f) or {}).get("recorded_base") for f in folders if not has_vocabulary(f)}
    return found - {None}


def _offer_tokenizer(job: Job, hub_id: str, path: Path) -> None:
    """Let the tool find this one by its name, in a cache of the job's own. It must not see the real one: an uploaded
    model can name any other as its base, also a private model of the operator."""
    place = job.folder / "tmp" / "hub" / hub._folder(hub_id).name
    (place / "refs").mkdir(parents=True)
    (place / "refs" / "main").write_text(path.name)
    (place / "snapshots").mkdir()
    (place / "snapshots" / path.name).symlink_to(path)


def _arguments(job: Job, out: _Output) -> Dict[Source, str]:
    """What the command line tool gets for each source.

    For a Hub model that is its folder in the cache, where the tool recognizes it. Everything else appears
    in the job's folder: then messages speak of in/my-model, not of a folder with a random name.
    """
    arguments: Dict[Source, str] = {}
    (job.folder / "in").mkdir(exist_ok=True)
    for source, name in file_names(job.sources).items():
        path = _local(job, source)
        if source.hub_model:
            hub.mark_used(source.hub_model)
            arguments[source] = str(path)
            continue
        place = job.folder / "in" / storage.from_utf8(name)
        if path.is_dir():
            # A folder of links, not a link to the folder: the tool looks up where links lead to find a name.
            place.mkdir()
            for entry in path.iterdir():
                if not entry.name.startswith("."):
                    (place / entry.name).symlink_to(entry)
        else:
            place.symlink_to(path)
        arguments[source] = f"in/{place.name}"
        out.write(f"{name} is {source.ref}\n")
    out.names = scrub.Names(job.folder, {**{s: str(path) for s, path in job.places.items() if path}, **arguments})
    return arguments


def _command(job: Job, arguments: Dict[Source, str]) -> List[str]:
    """The command line. Values are glued to their option and the rest follows after "--", so that nothing a
    visitor typed can be taken for an option."""
    if job.kind == "export":
        (job.folder / OUTPUT["export"]).mkdir(exist_ok=True)
    options, positionals = [], []
    for option, value in job.args:
        text = arguments[value] if isinstance(value, Source) else value
        if option is None:
            positionals.append(text)
        else:
            options.append(option if text is None else f"{option}={text}")
    return [*config.MERGESE_BIN, job.kind, *options, f"--json-out={job.result_path}", "--", *positionals]


# ---- after the job -----------------------------------------------------------

def _store(job: Job, out: _Output, notes: List[str], versions: Dict[str, str]) -> None:
    """Keep what a successful job made, and tell the world about it."""
    report = storage.read_json(job.result_path, storage.MAX_REPORT)
    if isinstance(report, dict):
        report = out.names.clean_json(report)
        report["warnings"] = notes + (report.get("warnings") or [])
        report["hub_versions"] = {**(report.get("hub_versions") or {}), **versions}     # datasets and tokenizers, too
        if job.kind == "evaluate":
            report["first_rows_only"] = job.first_rows_only         # the tool only saw a file with these rows
    elif job.kind in OUTPUT:
        report = None       # there is a model all the same
    else:
        raise _Failed("The job ended without an error, but its report cannot be read. Tell the operator its number.", 0,
                      for_operator=True)
    output = None
    if job.kind in OUTPUT:
        folder = job.folder / OUTPUT[job.kind]
        try:
            out.names.clean_files(folder)
        except scrub.TooLarge as e:
            raise _Failed(f"The result was thrown away, because its file {e} is too large. Look at that file in the "
                          "models you picked.", 0)
        files: List[Dict[str, Any]] = [{"name": str(p.relative_to(folder)), "size": p.stat().st_size}
                                       for p in storage.files_in(folder)]
        if not files or (job.kind == "merge" and not (folder / "config.json").is_file()):
            raise _Failed("The job ended without an error, but it did not write a model. Tell the operator its number.",
                          0, for_operator=True)
        size = sum(f["size"] for f in files)
        if report is not None:
            report.update(files=files, size=size)
        output = {"ref": f"job://{job.id}/{folder.name}", "size": size,
                  "can_evaluate": _can_evaluate(folder, report or {})}
    if report is not None:
        storage.write_json(job.result_path, report)
    jobs.finish(job, "done", exit_code=0, output=output, has_result=report is not None,
                summary=report and _summary(job.kind, report))


def _can_evaluate(folder: Path, report: dict) -> bool:
    """Is there a model with a classifier in this folder, in a format that this server can run?"""
    if not facts.is_model(folder):
        return False
    said = report.get("can_evaluate")
    return bool(said if said is not None else (facts.model_facts(folder) or {}).get("has_head"))


def _summary(kind: str, report: dict) -> dict:
    """The few facts that a table of jobs shows."""
    if kind == "merge":
        return {"can_evaluate": report.get("can_evaluate"), "warnings": len(report["warnings"]),
                "head": (report.get("head") or {}).get("status")}
    if kind == "evaluate":
        # What a table of scores has to tell next to the number, and in what people copy from it.
        return {**{key: report.get(key) for key in (
            "accuracy", "precision", "recall", "f1", "mode", "positive_class", "num_classes", "n_examples",
            "n_available", "first_rows_only", "max_length", "head", "doubt", "layers_chosen_on_this_data")},
            "warnings": len(report["warnings"]), "notes": report["warnings"]}
    return {key: report.get(key) for key in {"inspect": ("verdict",), "export": ("format", "output_kind")}[kind]}
