"""A stand-in for the Hugging Face Hub on this machine, so that downloads can be tested offline.

It speaks the part of the Hub's HTTP interface that `huggingface_hub` uses to download a model. Files can be
sent slowly, and the stand-in remembers what it sent."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Hub:
    """repos: {"org/name": folder}. `slow` says how many seconds the weights of a repo take to arrive, and
    `sizes` gives a repo a size in the listing that its files do not have.

    More can happen while it runs. Another folder for a repo is a new version of it. Files whose names are in `broken`
    cannot be sent. While it is `away`, nothing works. Repos in `private` seem not to exist, and those in `gated` show
    everybody what they hold, but not the files."""

    def __init__(self, repos: dict, slow=None, sizes=None):
        self.repos = {name: Path(folder) for name, folder in repos.items()}
        self.slow, self.sizes = slow or {}, sizes or {}
        self.broken, self.private, self.gated, self.away = set(), set(), set(), False
        self.requests, self.sending = [], 0          # what was asked for; downloads under way now
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), type("Handler", (_Handler,), {"hub": self}))
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> "Hub":
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_):
        self._server.shutdown()
        self._server.server_close()

    def downloads(self, repo: str) -> list:
        """The files of this repo that somebody downloaded."""
        return [path.rpartition("/")[2] for method, path in self.requests
                if method == "GET" and path.startswith(f"/{repo}/resolve/")]

    def commit(self, repo: str) -> str:
        return hashlib.sha1(f"{repo} {self.repos[repo]}".encode()).hexdigest()

    def count(self, step: int):
        with self._lock:
            self.sending += step


class _Handler(BaseHTTPRequestHandler):
    hub: Hub
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def answer(self, status: int, data, headers=()):
        body = json.dumps(data).encode()
        self.send_response(status)
        for name, value in (("Content-Type", "application/json"), ("Content-Length", str(len(body))), *headers):
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def missing(self, code: str):
        self.answer(404, {"error": code}, [("X-Error-Code", code), ("X-Error-Message", code)])

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        self.hub.requests.append((self.command, path))
        parts = path.strip("/").split("/")
        is_api = parts[:2] == ["api", "models"]
        repo, rest = "/".join(parts[2:4] if is_api else parts[:2]), parts[4:] if is_api else parts[2:]
        folder = self.hub.repos.get(repo)
        if self.hub.away:
            return self.answer(503, {"error": "Service Unavailable"})
        if folder is None or repo in self.hub.private:
            return self.missing("RepoNotFound")
        commit = self.hub.commit(repo)
        files = {f.relative_to(folder).as_posix(): f for f in sorted(folder.rglob("*")) if f.is_file()}
        if is_api and rest[:1] in ([], ["revision"]):
            size = self.hub.sizes.get(repo)
            return self.answer(200, {
                "_id": commit[:24], "id": repo, "modelId": repo, "sha": commit, "private": False,
                "gated": "manual" if repo in self.hub.gated else False,
                "disabled": False, "tags": [], "downloads": 0, "likes": 0, "usedStorage": size or 0,
                "siblings": [{"rfilename": n, "size": size or f.stat().st_size, "blobId": _oid(f)} for n, f in files.items()]})
        if is_api and rest[:1] == ["tree"]:
            size = self.hub.sizes.get(repo)
            return self.answer(200, [{"type": "file", "oid": _oid(f), "size": size or f.stat().st_size, "path": n}
                                     for n, f in files.items()])
        if not is_api and rest[:1] == ["resolve"]:
            file = files.get("/".join(rest[2:]))
            if repo in self.hub.gated:
                return self.answer(403, {"error": "Ask for access"}, [("X-Error-Code", "GatedRepo")])
            if file and file.name in self.hub.broken and self.command == "GET":
                return self.answer(500, {"error": "Internal Server Error"})
            return self.send_file(repo, file, commit) if file else self.missing("EntryNotFound")
        return self.missing("NotFound")

    def send_file(self, repo: str, file: Path, commit: str):
        content, start = file.read_bytes(), 0
        wanted = self.headers.get("Range", "")
        if wanted.startswith("bytes=") and self.command == "GET":
            start = int(wanted[6:].split("-")[0] or 0)
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(content) - 1}/{len(content)}")
        for name, value in (("ETag", f'"{_oid(file)}"'), ("X-Repo-Commit", commit), ("Accept-Ranges", "bytes"),
                            ("Content-Type", "application/octet-stream"), ("Content-Length", str(len(content) - start))):
            self.send_header(name, value)
        self.end_headers()
        if self.command == "HEAD":
            return
        seconds = self.hub.slow.get(repo, 0) if file.suffix in (".bin", ".safetensors") else 0
        pieces = 1 + int(20 * seconds)
        step = len(content) // pieces + 1
        self.hub.count(+1)
        try:
            for at in range(start, len(content), step):
                self.wfile.write(content[at:at + step])
                time.sleep(seconds / pieces)
        except OSError:                              # the other side hung up
            self.close_connection = True
        finally:
            self.hub.count(-1)


def _oid(file: Path) -> str:
    return hashlib.sha1(str(file).encode()).hexdigest()
