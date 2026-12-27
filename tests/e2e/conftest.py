"""Fixtures: tiny models, merges whose results several tests (and workers) look at, and servers."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import pytest

from . import models
from .harness import Run, mergese
from .web import Server, install

HERE = Path(__file__).resolve().parent


def pytest_collection_modifyitems(items):
    for item in items:
        if HERE in item.path.parents:
            item.add_marker("e2e")


def once(folder: Path, make):
    """Return make(folder), worked out by the first pytest worker that asks. The others wait and share
    the answer, which must be JSON. `folder` is new and empty when `make` is called."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    answer = Path(f"{folder}.json")
    with open(f"{folder}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not answer.exists():
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir()
            answer.write_text(json.dumps(make(folder)))
    return json.loads(answer.read_text())


def _digest(*parts) -> str:
    return hashlib.sha256(json.dumps([str(p) for p in parts]).encode()).hexdigest()[:16]


@pytest.fixture(scope="session")
def tiny(request) -> Path:
    """The models of tests/tiny_models.py, plus wide/<name>: the same models with room for 512 tokens.
    Training them takes about ten seconds, so they are kept in pytest's cache folder."""
    recipe = [(HERE.parent / "tiny_models.py").read_text(), (HERE / "models.py").read_text(),
              version("torch"), version("transformers")]
    folder = Path(request.config.cache.mkdir("mergese-tiny-models")) / _digest(*recipe)
    once(folder, lambda new: str(models.build(new)))
    return folder


@pytest.fixture(scope="session")
def shared(tmp_path_factory) -> Path:
    """A folder that all workers of this test run have in common."""
    mine = tmp_path_factory.getbasetemp()
    folder = (mine.parent if os.environ.get("PYTEST_XDIST_WORKER") else mine) / "shared"
    folder.mkdir(exist_ok=True)
    return folder


@dataclass
class Merged:
    run: Run
    folder: Path        # where the merged model should be

    def ok(self) -> "Merged":
        self.run.ok()
        return self


@pytest.fixture(scope="session")
def merge(tiny, shared):
    """merge("clone_a", "clone_b", "--method", "ties"): run the command line on models of the tiny set.
    The same request is run only once per test run."""
    def do(first, second, *options, base="base") -> Merged:
        command = ["merge", tiny / first, tiny / second, "--base", tiny / base, *options]
        folder = shared / f"merge-{_digest(*command)}"
        run = once(folder, lambda new: asdict(mergese(*command, "-o", new / "out")))
        return Merged(Run(**run), folder / "out")
    return do


@pytest.fixture(scope="session")
def code(shared) -> Path:
    """A copy of the code under test. Servers run from it, so that no test can write into a checkout."""
    folder = shared / "code"
    once(folder, lambda new: str(install(new)))
    return folder


@pytest.fixture(scope="class")
def serve(code, tmp_path_factory):
    """serve(REQUIRE_AUTH=1) starts a server for the tests of one class, and stops it after the last one."""
    running = []

    def start(**settings) -> Server:
        running.append(Server(tmp_path_factory.mktemp("server"), **{"code": code, **settings}))
        return running[-1].start()

    yield start
    for server in running:
        server.close()
