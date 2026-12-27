"""A real MergeSE server in a folder of its own, and a small client that talks to it over HTTP."""
from __future__ import annotations

import ctypes
import http.client
import io
import json
import os
import random
import re
import shutil
import signal
import subprocess
import time
import urllib.parse
import zipfile
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from .contract import ERROR, JOB, STARTED, decode, departures
from .harness import PYTHON, ROOT, user_env

FINISHED = ("done", "error", "cancelled")
LONG = {"method": "wudi", "wudi_steps": 100_000}             # settings of a merge that runs until it is cancelled
NOBODY = "http://127.0.0.1:9"                # an address where nothing listens: no test reaches the real Hub


# ---- the server --------------------------------------------------------------------------------------

_LIBC = ctypes.CDLL(None)


def _end_with_the_tests():
    """Runs in the new process. If somebody kills the test run, its servers must not stay behind."""
    if hasattr(_LIBC, "prctl"):                                      # Linux only
        _LIBC.prctl(1, signal.SIGTERM)                               # 1: PR_SET_PDEATHSIG


def _surroundings(pid: str) -> str:
    """The folder and the environment of a process, where the system tells (Linux, own processes)."""
    try:
        variables = Path(f"/proc/{pid}/environ").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        return f"  (in {os.readlink(f'/proc/{pid}/cwd')} with {variables})"
    except OSError:
        return ""


def install(folder: Path) -> Path:
    """Copy the code under test, without what tests or earlier runs left in it."""
    leave_out = shutil.ignore_patterns(".*", "__pycache__", "uploads", "artifacts", "node_modules", "tests", "venv*")
    return shutil.copytree(ROOT, folder, ignore=leave_out, dirs_exist_ok=True)


class Server:
    """gunicorn with the project's own configuration. Settings are MERGESE_ variables without the prefix;
    other variables go in `env`, and None there removes one."""

    def __init__(self, home: Path, code: Path = ROOT, flags=("-c", "deploy/gunicorn.conf.py"), env=None, **settings):
        self.home, self.code, self.flags = Path(home), Path(code), list(flags)
        folders = {"HOME": "user", "TMPDIR": "tmp", "HF_HOME": "hf", "MERGESE_ARTIFACTS": "artifacts",
                   "MERGESE_UPLOADS": "uploads", "MERGESE_CHECKPOINTS": "checkpoints"}
        for folder in folders.values():
            (self.home / folder).mkdir(parents=True, exist_ok=True)
        # Room for everything a test does. Tests about limits set their own.
        settings = {"MAX_CONCURRENT": 2, "MAX_QUEUE": 100, "ANON_DAILY_JOBS": 1000, "ANON_MAX_ACTIVE": 100,
                    "BIND": "127.0.0.1:0", **settings}
        self.env = user_env(**{"HF_ENDPOINT": NOBODY, **{k: str(self.home / v) for k, v in folders.items()},
                               **{f"MERGESE_{k}": str(v) for k, v in settings.items()}, **(env or {})})
        self.env = {k: v for k, v in self.env.items() if v is not None}               # None: not set at all
        self.process, self.port, self.leaks = None, None, {}
        self._log = self.home / "server.log"

    def start(self) -> "Server":
        begin = self._log.stat().st_size if self._log.exists() else 0
        with open(self._log, "ab") as log:
            self.process = subprocess.Popen(
                [PYTHON, "-m", "gunicorn", *self.flags, "server.app:app"], cwd=self.code, env=self.env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                preexec_fn=_end_with_the_tests)
        if hasattr(os, "sched_setaffinity"):          # jobs would otherwise use every core of a shared machine
            cores = sorted(os.sched_getaffinity(0))
            os.sched_setaffinity(self.process.pid, random.sample(cores, min(4, len(cores))))
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and self.process.poll() is None:
            found = re.search(r"Listening at: http://127\.0\.0\.1:(\d+)", self.log()[begin:])
            if found:
                self.port = int(found.group(1))
                try:
                    if Client(self).get("/api/tasks").status == 200:
                        return self
                except OSError:
                    pass
            time.sleep(0.05)
        raise AssertionError("The server does not start:\n" + self.log()[begin:][-3000:])

    def stop(self, sig=signal.SIGTERM, patience: float = 40):
        """Stop the server like `systemctl stop` (SIGTERM) or like a crash (SIGKILL). Jobs it had started
        are its own business, and `leftovers()` tells whether it took care of them."""
        if self.process and self.process.poll() is None:
            if sig == signal.SIGKILL:
                os.killpg(self.process.pid, sig)
            else:
                self.process.send_signal(sig)
            try:
                self.process.wait(patience)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(10)
                raise AssertionError(f"The server did not stop within {patience:.0f} seconds.") from None

    def leftovers(self) -> dict:
        """Processes of this server's jobs that are running now: {pid: command line, folder and variables}."""
        listing = subprocess.run(["ps", "-ww", "-eo", "pid=,args="], capture_output=True, text=True, errors="replace").stdout
        found = {}
        for line in listing.splitlines():
            pid, _, command = line.strip().partition(" ")
            facts = command + _surroundings(pid)
            if str(self.home) in facts and "gunicorn" not in command:
                found[int(pid)] = facts
        return found

    def computing(self, job: str) -> list:
        """The processes that work on this job."""
        return [facts for facts in self.leftovers().values() if job in facts]

    def clear(self, job: str = ""):
        """Kill what is left of a job (or of all jobs), so that one failed test does not hold up the others."""
        for pid, facts in self.leftovers().items():
            if job in facts:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

    def close(self):
        """The end of a test: leave nothing running, whatever happened."""
        try:
            self.stop(signal.SIGKILL)
        finally:
            self.clear()

    def log(self) -> str:
        return self._log.read_text(errors="replace") if self._log.exists() else ""

    def private_paths(self) -> set:
        """How folders on the server begin, for example /home/somebody/data. No visitor should ever read
        that. Only the beginning, because tables in a log cut long paths short."""
        folders = (Path(folder).parts[:4] for folder in (self.home, self.code, Path(PYTHON).parents[1]))
        return {str(Path(*parts)) for parts in folders if len(parts) > 2}


def server_paths_in(server: Server, content: bytes) -> list:
    """Where `content` mentions a private folder, with a little context. Looks into zip files, which is
    what downloads and TorchScript models are."""
    found = []
    if content[:4] == b"PK\3\4":
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            return [f"{name}: {leak}" for name in z.namelist() for leak in server_paths_in(server, z.read(name))]
    for path in server.private_paths():
        at = content.find(path.encode())
        if at >= 0:
            found.append(content[max(0, at - 60):at + len(path) + 60].decode("utf-8", "replace"))
    return found


# ---- the client --------------------------------------------------------------------------------------

@dataclass
class Answer:
    request: str
    status: int
    headers: dict
    body: bytes

    def __str__(self):
        return f"{self.request} answered {self.status}: {self.body[:1500].decode('utf-8', 'replace')}"

    def json(self):
        try:
            return decode(self.body)
        except ValueError:
            raise AssertionError(f"Not JSON. {self}") from None

    def ok(self) -> dict:
        assert self.status in (200, 201), f"This should have worked. {self}"
        return self.json()

    def expect(self, status: int, shape=None):
        """The decoded answer, after checking its status and its shape."""
        assert self.status == status, f"Expected {status}. {self}"
        data = self.json()
        wrong = departures(data, shape) if shape is not None else []
        assert not wrong, f"{self.request} does not answer as agreed: {'; '.join(wrong)}"
        return data

    def refused(self, *statuses: int, about=()) -> str:
        """An error as the contract wants it: the right status, and JSON with a sentence for people.
        `about` lists words of which one must be in the sentence or be the `field`."""
        assert self.status in statuses, f"Expected {' or '.join(map(str, statuses))}. {self}"
        data = self.expect(self.status, ERROR)
        sentence, field = data["error"], str(data.get("field") or "")
        problems = []
        if " " not in sentence.strip():
            problems.append("the error is not a sentence")
        if re.search(r"Traceback|\b[A-Z]\w+Error\b|\[Errno|<[a-z]\w*[ >]|0x[0-9a-f]{6}", sentence):
            problems.append("the error shows internals")
        if about and not any(word.lower() in f"{sentence} {field}".lower() for word in about):
            problems.append(f"it does not say what is wrong (no word of {list(about)})")
        if self.status == 429 and not (self.headers.get("retry-after", "").isdigit() and int(self.headers["retry-after"])):
            problems.append(f"Retry-After is {self.headers.get('retry-after')!r}, not a number of seconds")
        assert not problems, f"{'; '.join(problems)}. {self}"
        return sentence


class Client:
    """A visitor. The token travels in the Authorization header and nowhere else."""

    def __init__(self, server: Server, token: str | None = None):
        self.server, self.token = server, token

    def open(self, method: str, path: str, body=None, headers=None, timeout: float = 30):
        """Send a request; return the connection and the response with its body still unread."""
        headers = {**({"Authorization": f"Bearer {self.token}"} if self.token else {}), **(headers or {})}
        connection = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=timeout)
        connection.request(method, path, body, headers)
        return connection, connection.getresponse()

    def request(self, method: str, path: str, body=None, headers=None, timeout: float = 30) -> Answer:
        connection, response = self.open(method, path, body, headers, timeout)
        with closing(connection):
            answer = Answer(f"{method} {path}", response.status,
                            {k.lower(): v for k, v in response.getheaders()}, response.read())
        if not server_paths_in(self.server, (path.encode() + (body if isinstance(body, bytes) else (body or "").encode()))):
            for leak in server_paths_in(self.server, answer.body):   # an answer may repeat what the visitor sent
                pattern = re.sub(r"[0-9a-f]{8,}", "<id>", path.partition("?")[0])
                self.server.leaks.setdefault(f"{method} {pattern}", leak)
        return answer

    def get(self, path: str, **query) -> Answer:
        return self.request("GET", path + ("?" + urllib.parse.urlencode(query) if query else ""))

    def delete(self, path: str) -> Answer:
        return self.request("DELETE", path)

    def post(self, path: str, data=None) -> Answer:
        return self.request("POST", path, json.dumps({} if data is None else data),
                            {"Content-Type": "application/json"})

    def upload(self, path: str, files: dict, label: str | None = None, field: str = "file") -> Answer:
        """Send files ({name: content}) the way a browser's form does."""
        mark, body = "e2e-form-boundary-7d8a", io.BytesIO()
        for name, content in files.items():
            body.write(f'--{mark}\r\nContent-Disposition: form-data; name="{field}"; filename="{name}"\r\n'
                       "Content-Type: application/octet-stream\r\n\r\n".encode() + content + b"\r\n")
        if label is not None:
            body.write(f'--{mark}\r\nContent-Disposition: form-data; name="label"\r\n\r\n{label}\r\n'.encode())
        body.write(f"--{mark}--\r\n".encode())
        return self.request("POST", path, body.getvalue(), {"Content-Type": f"multipart/form-data; boundary={mark}"},
                            timeout=60)

    def add_model(self, folder: Path, label: str | None = None) -> str:
        """Upload a model folder as a zip file; return its ref."""
        name = Path(folder).name
        answer = self.upload("/api/uploads", {f"{name}.zip": zipped(folder)}, label)
        return f"upload://{answer.ok()['token']}"

    def add_models(self, folder: Path, *names: str) -> list:
        return [self.add_model(folder / name) for name in names]

    def add_dataset(self, content: bytes, name: str = "rows.csv", label: str | None = None) -> str:
        return f"dataset://{self.upload('/api/datasets', {name: content}, label).ok()['token']}"

    # ---- jobs

    def start(self, kind: str, **body) -> str:
        """Submit a job; return its id."""
        return self.post(f"/api/{kind}", body).expect(202)["job_id"]

    def job(self, job_id: str) -> dict:
        return self.get(f"/api/jobs/{job_id}").expect(200)

    def wait(self, job_id: str, until=lambda job: job["status"] in FINISHED, timeout: float = 90) -> dict:
        """Ask about the job until `until(job)` is true. A failure shows the job and its log."""
        deadline = time.monotonic() + timeout
        while True:
            job = self.job(job_id)
            if until(job):
                return job
            if job["status"] in FINISHED or time.monotonic() > deadline:
                raise AssertionError(self.explain(job, f"Waited for something that did not happen in {timeout:.0f} seconds."))
            time.sleep(0.1)

    def finish(self, job_id: str) -> dict:
        """Wait for the job and insist that it worked."""
        job = self.wait(job_id)
        assert job["status"] == "done", self.explain(job, "This job should have worked.")
        return job

    def explain(self, job: dict, problem: str) -> str:
        log = self.get(f"/api/jobs/{job['id']}/log").body.decode("utf-8", "replace")
        facts = {k: job.get(k) for k in ("kind", "status", "stage", "error", "exit_code", "params", "progress")}
        return f"{problem}\n  job: {facts}\n  log:\n    " + "\n    ".join(log.rstrip().splitlines()[-40:])

    def result(self, job_id: str) -> dict:
        answer = self.get(f"/api/jobs/{job_id}/result")
        result = answer.expect(200)["result"]
        assert result, f"The job is finished, but there is no result. {answer}"
        return result

    def download(self, job_id: str) -> bytes:
        """The zip file with what the job made."""
        answer = self.get(f"/api/jobs/{job_id}/download")
        assert answer.status == 200 and answer.body[:4] == b"PK\3\4", f"This should be a zip file. {answer}"
        return answer.body

    def listen(self, job_id: str, query: str = "", timeout: float = 30):
        """Read the job's live log: yields (event, data) as the server sends them."""
        connection, response = self.open("GET", f"/api/jobs/{job_id}/stream{query}", timeout=timeout)
        with closing(connection):
            assert response.status == 200, f"no live log: {response.status} {response.read(500)!r}"
            event, data = "message", []
            for line in response:
                line = line.decode("utf-8", "replace").rstrip("\r\n")
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data.append(line[5:].strip())
                elif not line and data:
                    yield event, "\n".join(data)
                    event, data = "message", []


def visitor(server: Server) -> Client:
    """Somebody who opens the page for the first time, and so gets a token if the server wants one."""
    client = Client(server)
    if server.env.get("MERGESE_REQUIRE_AUTH") == "1":
        client.token = client.post("/api/v1/anon-token").expect(200)["token"]
    return client


def well_formed_job(job: dict) -> dict:
    wrong = departures(job, JOB)
    assert not wrong, f"the job object is not as agreed: {'; '.join(wrong)}"
    return job


def started(answer: Answer) -> dict:
    """The job in the answer to a submission, whose shape is checked."""
    return answer.expect(202, STARTED)["job"]


# ---- zip files ---------------------------------------------------------------------------------------

def zip_of(files: dict) -> bytes:
    """A zip file with the given {name or ZipInfo: content}."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, content in files.items():
            z.writestr(name, content)
    return buffer.getvalue()


def files_of(folder, inside: str = "") -> dict:
    """{name: content} of every file below `folder`, with `inside` put before each name."""
    return {inside + p.relative_to(folder).as_posix(): p.read_bytes()
            for p in sorted(Path(folder).rglob("*")) if p.is_file()}


def zipped(folder) -> bytes:
    """What people get from "compress this folder": a zip with the folder in it."""
    return zip_of(files_of(folder, f"{Path(folder).name}/"))


def unzip(content: bytes, target: Path) -> Path:
    """Unpack a download and return the folder that holds the files."""
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        assert z.testzip() is None, "the zip file is damaged"
        assert all(not n.startswith("/") and ".." not in n.split("/") for n in z.namelist()), z.namelist()
        z.extractall(target)
    entries = list(target.iterdir())
    return entries[0] if len(entries) == 1 and entries[0].is_dir() else target
