"""Pytest setup shared by the unit tests and the end-to-end suite in tests/e2e. The fixtures import what they need when
a test asks for them, so that the tests of the server do not wait for torch."""
import os
import signal
from pathlib import Path

import pytest

# All tests run on the CPU, as in CI: a graphics card gives other last digits, and may be busy with somebody's work.
# The programs that the tests start inherit this.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# With `-n N`, they run side by side already. Several threads in each of them take more than twice as long.
if "PYTEST_XDIST_WORKER" in os.environ:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
# Nobody hears about the tests, neither Microsoft (from ONNX Runtime) nor Hugging Face.
os.environ.update(ORT_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_TELEMETRY="1")
# `pytest &` ignores Ctrl+C, and the servers that the tests start would do so, too.
if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
    signal.signal(signal.SIGINT, signal.default_int_handler)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "e2e: runs the real command line and a real server (tests/e2e, offline, no GPU)")


def _in_utf_8(value):
    if isinstance(value, dict):
        return {_in_utf_8(k): _in_utf_8(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(map(_in_utf_8, value))
    return value.encode("utf-8", "backslashreplace").decode() if isinstance(value, str) else value


@pytest.hookimpl(hookwrapper=True)
def pytest_report_to_serializable():
    """With `-n N`, a report that names a file whose name is not UTF-8 would end all tests: pytest-xdist cannot send it."""
    answer = yield
    answer.force_result(_in_utf_8(answer.get_result()))


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_make_scheduler(config, log):
    """With `-n N`, keep each class of HTTP and browser tests on one worker, because its tests share a server.

    Everything else is handed out test by test, as `--dist load` does. Any other explicit
    `--dist` choice is respected.
    """
    if config.getvalue("dist") != "load":
        return None
    from xdist.scheduler import LoadScopeScheduling

    class OneServerOneWorker(LoadScopeScheduling):
        def _split_scope(self, nodeid):
            path, _, rest = nodeid.partition("::")
            return f"{path}::{rest.split('::')[0]}" if "test_http_" in path or "test_browser" in path else nodeid

    return OneServerOneWorker(config, log)


@pytest.fixture(scope="session")
def models(tmp_path_factory) -> Path:
    """The folder of tiny models that tiny_models.py describes, built once per test run. Read only."""
    import tiny_models
    from filelock import FileLock
    root = tmp_path_factory.getbasetemp()
    if "PYTEST_XDIST_WORKER" in os.environ:         # parallel test processes share one copy
        root = root.parent
    root = root / "tiny-models"
    with FileLock(f"{root}.lock"):
        if not (root / "multi.csv").exists():       # the last file that build() writes
            tiny_models.build(root)
    return root


@pytest.fixture
def hub_base(models, monkeypatch) -> str:
    """The name of a model on the Hub that somebody downloaded: the tiny base."""
    import mergese_models
    name, find = "somebody/tiny-base", mergese_models.find_folder
    monkeypatch.setattr(mergese_models, "find_folder",
                        lambda ref, **options: models / "base" if ref == name else find(ref, **options))
    return name


@pytest.fixture
def start(tmp_path):
    """start(...) runs a real server and waits until it answers."""
    from test_server_support import Server, make_model, wait_until
    started = []
    for name in ("a", "b", "slow"):
        make_model(tmp_path / "ckpts" / name, num_labels=2)

    def start(wait=True, **settings):
        server = Server(tmp_path, **{"MERGESE_CHECKPOINTS": tmp_path / "ckpts", **settings})
        started.append(server)
        if wait:
            wait_until(server.is_up)
        return server

    yield start
    for server in started:
        if server.process.poll() is None:
            server.stop()
