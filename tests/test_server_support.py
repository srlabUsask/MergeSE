"""What the tests of the web server share. There are no tests in here.

`load_server(monkeypatch, tmp_path, MERGESE_X="...")` imports the server into this process, with settings and
folders of its own, and returns its modules: s.app, s.jobs, s.config and so on.

Run as a program, this file stands in for mergese.py: it speaks the same language, but needs no models and
almost no time. What it does depends on the names of the models it is given, see `_play`.
"""
from __future__ import annotations

import csv
import errno
import http.client
import importlib
import io
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


# ---- the server --------------------------------------------------------------

_running = None


def settings_for(tmp_path, **settings) -> dict:
    """Environment variables that give a server its own folders and keep it away from the real Hub."""
    defaults = {
        "MERGESE_UPLOADS": tmp_path / "uploads", "MERGESE_ARTIFACTS": tmp_path / "artifacts",
        "MERGESE_BIN": f"{sys.executable} -I -S {Path(__file__).resolve()}",
        "MERGESE_MIN_FREE_BYTES": 0, "MERGESE_WORKER_THREADS": 1, "MERGESE_JANITOR": 0,
        # An empty cache, and an address where nobody listens.
        "HF_HOME": tmp_path / "hf", "HF_ENDPOINT": "http://127.0.0.1:9",
    }
    return {name: str(value) for name, value in {**defaults, **settings}.items()}


def is_setting(name: str) -> bool:
    """Is this environment variable one that the server reads? The machine's own must not change a test."""
    return name.startswith(("MERGESE_", "HF_", "TRANSFORMERS_", "GUNICORN_"))


def load_server(monkeypatch, tmp_path, **settings):
    """A fresh server. Loading another one stops it."""
    global _running
    if _running is not None:
        _running.jobs.stop()
    for name in filter(is_setting, list(os.environ)):
        monkeypatch.delenv(name)
    for name, value in settings_for(tmp_path, **settings).items():
        monkeypatch.setenv(name, value)
    for name in [n for n in sys.modules if n == "server" or n.startswith("server.")]:
        del sys.modules[name]
    monkeypatch.syspath_prepend(str(ROOT))
    importlib.import_module("server.app")
    if "MERGESE_JANITOR" not in settings:
        sys.modules["server.config"].JANITOR_ENABLED = True     # everything has an end, but no thread sees to it
    _running = SimpleNamespace(**{name[len("server."):]: module for name, module in sys.modules.items()
                                  if name.startswith("server.")})
    return _running


def later(monkeypatch, s, seconds):
    """Let the accounts think that it is later."""
    monkeypatch.setattr(s.auth, "_now", lambda: time.time() + seconds)


def visitor(s):
    """(client, headers) of a new visitor of a server with sign-in."""
    client = s.app.app.test_client()
    answer = client.post("/api/v1/anon-token", json={})
    assert answer.status_code == 200, answer.get_data(as_text=True)
    return client, {"Authorization": f"Bearer {answer.get_json()['token']}"}


def wait_until(condition, seconds=20.0):
    """The first true answer of `condition`, which is asked again and again."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        answer = condition()
        if answer:
            return answer
        time.sleep(0.02)
    raise AssertionError("waited too long")


def finished(client, job_id, headers=None):
    """The job object once the job has ended and its scratch files are gone, and what it wrote if it failed. Those go a
    moment later, and a test that walks through the folders just then would stumble over them."""
    def look():
        job = client.get(f"/api/jobs/{job_id}", headers=headers).get_json()
        return job if job["status"] not in ("pending", "running") else None
    job = wait_until(look)
    folder = sys.modules["server.config"].ARTIFACTS_ROOT / job_id
    temporary = ("home", "tmp", "in") + (() if job["status"] == "done" else ("merged", "exported"))
    wait_until(lambda: not any((folder / name).exists() for name in temporary))
    return job


def told_to_the_operator(caplog, job):
    """What the server's log says about the end of a job: [(level, text)]. It is written a moment after the end."""
    return wait_until(lambda: [(r.levelname, r.getMessage()) for r in caplog.records
                               if f"Job {job['id']} ended" in r.getMessage()])


@contextmanager
def closed(folder: Path, rights: int = 0):
    """For a while, nobody can open this folder or file. With `rights`, some things are still allowed."""
    if not folder.exists():
        folder.mkdir(parents=True)
    folder.chmod(rights)
    try:
        yield
    finally:
        folder.chmod(0o755)


@contextmanager
def no_answer(module, function: str, *paths):
    """For a while, `function` fails for these files and folders, like on a network drive that does not answer."""
    real = getattr(module, function)

    def fails(path, *args, **kwargs):
        if str(path) in map(str, paths):
            raise OSError(errno.ESTALE, "Stale file handle", str(path))
        return real(path, *args, **kwargs)
    setattr(module, function, fails)
    try:
        yield
    finally:
        setattr(module, function, real)


def watch(s, monkeypatch) -> list:
    """What the page can show after every step of a job: (stage, progress). A test that only asks now and then misses
    steps if the computer is busy."""
    seen, show = [], s.jobs.show

    def and_look(job, *what):
        show(job, *what)
        answer = s.app.app.test_client().get(f"/api/jobs/{job.id}").get_json()
        seen.append((answer["stage"], answer["progress"]))
    monkeypatch.setattr(s.jobs, "show", and_look)
    return seen


# ---- the server as a process -------------------------------------------------

GUNICORN = [sys.executable, "-m", "gunicorn", "-c", "python:server.gunicorn_conf", "server.app:app"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """A server in a process of its own, which is asked over the network."""

    def __init__(self, folder, command=GUNICORN, flags=(), port=None, **settings):
        self.folder, self.port = folder, port or free_port()
        self.host = settings.get("MERGESE_HOST", "127.0.0.1")
        env = {k: v for k, v in os.environ.items() if not is_setting(k)}
        env.update(settings_for(folder, MERGESE_PORT=self.port, PYTHONUNBUFFERED=1, **settings))
        self._log = folder / f"server-{self.port}.log"
        with open(self._log, "wb") as out:
            self.process = subprocess.Popen([*command, *flags], cwd=ROOT, env=env, stdout=out, stderr=out)

    @property
    def log(self):
        return self._log.read_text()

    def connect(self, timeout=20):
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def ask(self, method, path, body=None, token=None, timeout=20):
        """(status, headers, answer) of one request."""
        connection = self.connect(timeout)
        try:
            return ask(connection, method, path, body, token)
        finally:
            connection.close()

    def is_up(self):
        assert self.process.poll() is None, self.log
        try:
            return self.ask("GET", "/api/health", timeout=2)[0] == 200
        except OSError:
            return False

    def job(self, job_id, token=None):
        return self.ask("GET", f"/api/jobs/{job_id}", token=token)[2]

    def worker(self):
        """The process that does the work, a child of the one we started."""
        with open(f"/proc/{self.process.pid}/task/{self.process.pid}/children") as f:
            children = f.read().split()
        assert len(children) == 1, children
        return int(children[0])

    def stop(self, number=signal.SIGTERM):
        """How many seconds it took to end."""
        started = time.monotonic()
        self.process.send_signal(number)
        self.process.wait(timeout=40)
        return time.monotonic() - started


def ask(connection, method, path, body=None, token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    if isinstance(body, dict):
        body, headers["Content-Type"] = json.dumps(body), "application/json"
    elif body:
        headers["Content-Type"] = "multipart/form-data; boundary=xyz"
    connection.request(method, path, body, headers)
    answer = connection.getresponse()
    content = answer.read()
    is_json = answer.headers.get("Content-Type") == "application/json"
    return answer.status, answer.headers, json.loads(content) if is_json and content else content


def form(name, content):
    """The body of an upload."""
    return (f'--xyz\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n\r\n'.encode()
            + content + b"\r\n--xyz--\r\n")


# ---- models and data ---------------------------------------------------------

def safetensors(shapes=(("encoder.weight", [2, 3]),), metadata=None) -> bytes:
    """A small, valid safetensors file."""
    header, end = {"__metadata__": metadata} if metadata else {}, 0
    for name, shape in shapes:
        size = 4
        for n in shape:
            size *= n
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [end, end + size]}
        end += size
    text = json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + bytes(end)


CONFIG = {"model_type": "roberta", "hidden_size": 3, "num_hidden_layers": 1, "vocab_size": 9}


def model_files(**config) -> dict:
    """{name: content} of a model folder. With num_labels=2 it has a classifier."""
    shapes = [("roberta.encoder.weight", [2, 3])]
    if "num_labels" in config:
        shapes.append(("classifier.out_proj.weight", [config.pop("num_labels"), 3]))
    return {"config.json": json.dumps({**CONFIG, **config}).encode(), "model.safetensors": safetensors(shapes),
            "tokenizer.json": b"{}"}


def make_model(folder: Path, **config) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in model_files(**config).items():
        (folder / name).write_bytes(content)
    return folder


def zipped(files: dict, inside: str = "") -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, content in files.items():
            z.writestr(inside + name, content)
    return out.getvalue()


def upload(client, path: str, content: bytes, name: str, headers=None, **form):
    return client.post(path, data={"file": (io.BytesIO(content), name), **form}, headers=headers,
                       content_type="multipart/form-data")


# ---- a stand-in for the command line tool ------------------------------------

TASKS = [{"name": "clone_detection", "input_kind": "pair"}, {"name": "vulnerability_detection", "input_kind": "single"}]


def _play(argv) -> int:
    if argv == ["--version"]:
        print("mergese, version 9.8.7")
        return 0
    if argv == ["tasks", "--json"]:
        print(json.dumps(TASKS))
        return 0
    kind, words = argv[0], argv[1:]
    options, models, only_models = {}, [], False
    while words:
        word = words.pop(0)
        if word == "--" and not only_models:
            only_models = True
        elif only_models or not word.startswith("--"):
            models.append(word)
        elif "=" in word:
            options.setdefault(word.split("=")[0], []).append(word.split("=", 1)[1])
        else:
            takes_value = word not in ("--encoder-only", "--include-heads", "--help")
            options.setdefault(word, []).append(words.pop(0) if takes_value and words else "")
    if "--help" in options:
        print("Usage: mergese [OPTIONS]")
        return 0
    cache = Path(os.environ.get("HF_HUB_CACHE", "nowhere"))
    Path("call.json").write_text(json.dumps({
        "argv": argv, "env": dict(os.environ), "cwd": os.getcwd(), "pid": os.getpid(),
        "real": [os.path.realpath(m) for m in models],
        "missing": [w for w in (*models, *sum(options.values(), [])) if w.startswith("in/") and not os.path.exists(w)],
        "hub": sorted(str(p.relative_to(cache)) for p in cache.glob("models--*/snapshots/*/*") if p.is_file())}))

    for name in (Path(m).name for m in models):
        if name == "slow":
            print("Working", flush=True)
            time.sleep(60)
        elif name == "misfit":
            print("Warning: Only a warning.\nError: These models do not fit together.\nUse models of one family.")
            return 2
        elif name == "buggy":
            print("Traceback (most recent call last):\n  File \"x.py\", line 1\nZeroDivisionError\n"
                  "Error: Something unexpected happened: division by zero", end="")
            return 1
        elif name == "silent":
            return 3
        elif name == "killed":
            os.kill(os.getpid(), signal.SIGKILL)
        elif name == "crash":
            os.kill(os.getpid(), signal.SIGSEGV)
        elif name.startswith("abort"):
            print("memory allocation of 120128 bytes failed" if "memory" in name else "panicked at src/lib.rs:1", flush=True)
            os.abort()
        elif name == "full":
            print("Traceback (most recent call last):\n  File \"x.py\", line 1\nOSError: [Errno 28] No space left on device")
            return 1
        elif name == "hungry":
            print("Traceback (most recent call last):\n  File \"x.py\", line 1\nMemoryError")
            return 1
        elif name == "greedy":
            signal.signal(signal.SIGXFSZ, signal.SIG_DFL)       # Python ignores it, but not all programs do
            os.kill(os.getpid(), signal.SIGXFSZ)
        elif name == "busy":
            while True:
                pass
        elif name == "chatty":
            for n in range(3000):
                print(f"line {n} " + "x" * 80)
        elif name == "stubborn":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            print("Working", flush=True)
            time.sleep(60)
        elif name == "parent":      # it ends, but what it started goes on and keeps its output open
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            print("Child", child.pid, flush=True)
        elif name == "steps":
            for n in range(1, 4):
                print("[progress] " + json.dumps({"done": n, "total": 3, "label": "Trying layer swaps"}), flush=True)
        elif name == "garbled":
            for told in ("nonsense", "[]", '{"done": 1}', '{"done": "1", "total": 2, "label": "x"}',
                         '{"done": NaN, "total": 2, "label": "x"}', '{"done": -1, "total": 2, "label": "x"}'):
                print("[progress]", told)
            print("x" * 3_000_000 + "\nThe line before was long.", flush=True)
        elif name.startswith("nosy"):
            print(f"Reading {os.path.realpath(models[0])}/config.json and {models[0]} in {os.getcwd()}/tmp")
            print("\x1b[31mred\x1b[0m half drawn\rdone")
    report = {"schema": 1, "kind": kind, "mergese_version": "9.8.7", "elapsed_sec": 0.1,
              "warnings": ["Something to know."] if "warner" in map(os.path.basename, models) else []}
    if kind == "inspect":
        report.update(verdict="COMPATIBLE", reasons=["They match."], models=[{"path": m} for m in models],
                      pairs=[{"a": models[0], "b": models[1], "cosine": float("nan")}],
                      base=options.get("--base", [None])[0])
    elif kind == "evaluate":
        with open(options["--test-file"][0], encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        classes = sorted({row["label"] for row in rows})
        report.update(model=models[0], dataset=options["--test-file"][0], accuracy=0.5, precision=0.25, recall=1.0,
                      f1=0.4, mode="binary", num_classes=2, n_examples=120, n_available=120, first_rows_only=False,
                      head="own", max_length=512, doubt="one_label", layers_chosen_on_this_data=False,
                      confusion={"labels": classes, "matrix": [[len(rows)] * len(classes)] * len(classes)},
                      rows=len(rows))
    else:
        out = Path(options["--output"][0])
        if "idle" in map(os.path.basename, models):
            pass                # it says that all is well, but there is no result
        elif options.get("--format", ["huggingface"]) != ["huggingface"]:
            assert options["--output"][0].endswith("/"), "a file alone comes without its tokenizer"
            for name, content in (("model.onnx", "model"), ("config.json", "{}"), ("README.md", "How to run it\n")):
                (out / name).write_text(content)
        else:
            make_model(out, num_labels=2)
            (out / "README.md").write_text(f"Merged from {' and '.join(models)}, base {options.get('--base')}.\n")
            if "--eval-data" in options:
                (out / "README.md").write_text(f"mergese merge --eval-data {options['--eval-data'][0]}\n")
                (out / "merge_report.json").write_text(json.dumps({"parameters": {"eval_data": options["--eval-data"][0]}}))
            (out / "best_metrics.json").write_text(json.dumps({"dataset_dir": "/home/somebody/data/bcb", "f1": 1}))
            # Copied from an upload as it was, and not quite UTF-8.
            (out / "tokenizer_config.json").write_bytes(b'{"note": "caf\xe9", "name_or_path": "/home/somebody/base"}')
        if kind == "merge":
            report.update(method=options["--method"][0], base=options["--base"][0], can_evaluate=True,
                          models=[{"model": m, "source_base": None, "weight": 1.0} for m in models],
                          head={"status": "merged", "num_labels": 2, "reason": "Same kind."})
        else:
            report.update(model=models[0], format=options["--format"][0], output_kind="logits", includes_head=True)
    if "--json-out" in options and "mute" not in map(os.path.basename, models):
        Path(options["--json-out"][0]).write_text(json.dumps(report, indent=2))
    print("Finished")
    return 0


if __name__ == "__main__":
    sys.exit(_play(sys.argv[1:]))
