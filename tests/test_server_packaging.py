"""What goes to other computers: the package, the locked versions, and the files that set up a server."""
import json
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from fnmatch import fnmatch
from pathlib import Path

import pytest
from test_server_support import load_server

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ---- the package -------------------------------------------------------------

def files_below(folder):
    found = {p.relative_to(ROOT) for p in (ROOT / folder).rglob("*") if p.is_file()}
    return {p.as_posix() for p in found if not any(part.startswith((".", "__pycache__")) for part in p.parts)}


def test_package_contains_every_file(tmp_path):
    """Built twice over: the source package from this folder, and the wheel from the source package."""
    setuptools = pytest.importorskip("setuptools")
    if int(setuptools.__version__.split(".")[0]) < 77:
        pytest.skip("needs setuptools 77 or newer")
    source = tmp_path / "source"
    shutil.copytree(ROOT, source, ignore=shutil.ignore_patterns(".git", ".venv", "artifacts", "uploads", "build", "dist",
                                                                "*.egg-info", "__pycache__", ".*_cache"))

    def build(what, folder):
        program = f"import setuptools.build_meta as b; b.build_{what}({str(tmp_path)!r})"
        done = subprocess.run([sys.executable, "-c", program], cwd=folder, capture_output=True, text=True, timeout=100)
        assert done.returncode == 0, done.stdout + done.stderr

    build("sdist", source)
    with tarfile.open(next(tmp_path.glob("*.tar.gz"))) as t:
        in_sdist = {name.partition("/")[2] for name in t.getnames()}
        t.extractall(tmp_path / "unpacked", filter="data")
    build("wheel", next((tmp_path / "unpacked").iterdir()))
    with zipfile.ZipFile(next(tmp_path.glob("*.whl"))) as z:
        names = set(z.namelist())
    in_wheel = {re.sub(r"^mergese-[^/]+\.data/data/share/mergese/", "", name) for name in names}

    modules = {p.name for p in ROOT.glob("mergese*.py")}
    needed = modules | files_below("server") | files_below("frontend") | files_below("data/benchmarks")
    assert "server/presets.json" in needed and "frontend/index.html" in needed and "mergese.py" in needed
    assert needed - in_wheel == set()
    assert (needed | files_below("deploy") | files_below("tests") | {"Dockerfile", "requirements.lock"}) - in_sdist == set()
    # Nothing else: a module called `tests` or `deploy` would get in the way of other packages.
    assert {name.split("/")[0] for name in names if ".d" not in name.split("/")[0]} == modules | {"server"}


def project():
    tomllib = pytest.importorskip("tomllib" if sys.version_info >= (3, 11) else "tomli")
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]


def test_the_licence_is_complete_and_goes_with_every_copy():
    """The file held the short notice for source files, and not the licence itself."""
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    for part in ("Version 2.0, January 2004", "9. Accepting Warranty or Additional Liability", "END OF TERMS AND CONDITIONS"):
        assert part in text
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert not any(fnmatch("LICENSE", pattern) for pattern in ignored), "the Docker image comes without it"


def test_extras_that_are_mentioned_exist():
    """pip only warns about an extra that it does not know, and installs nothing for it."""
    texts = [p.read_text() for pattern in ("*.md", "docs/*.md", "Dockerfile", ".github/workflows/*.yml") for p in ROOT.glob(pattern)]
    mentioned = {name for text in texts for names in re.findall(r"pip install [^\n]*?(?:mergese|\.)\[([\w,]+)\]", text)
                 for name in names.split(",")}
    assert "server" in mentioned and mentioned <= set(project()["optional-dependencies"])


def requirements_in(lines):
    from packaging.requirements import Requirement
    found = [Requirement(line.partition("#")[0].strip()) for line in lines if line.partition("#")[0].strip()]
    return {r.name.lower(): r.specifier for r in found}


def test_requirements_say_the_same_everywhere():
    pytest.importorskip("packaging")
    features = project()["optional-dependencies"]
    declared = requirements_in(project()["dependencies"] + features["server"] + features["datasets"] + features["export"])
    assert requirements_in((ROOT / "requirements.txt").read_text().splitlines()) == declared

    lock = (ROOT / "requirements.lock").read_text()
    pinned = dict(re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)", lock, re.M))
    for name, allowed in declared.items():
        assert allowed.contains(pinned[name]), f"{name}: refresh requirements.lock, CONTRIBUTING.md says how"
    assert all("--hash=sha256:" in entry for entry in re.split(r"^(?=[A-Za-z0-9])", lock, flags=re.M)[1:])


# ---- setting up a server -----------------------------------------------------

def test_gunicorn_is_described_in_one_place():
    """The systemd unit once started two workers, so that half of all requests did not find their job."""
    service = re.search(r"^ExecStart=(.*)$", (ROOT / "deploy/mergese.service").read_text(), re.M)[1].split()
    docker = json.loads(re.search(r"^CMD (\[.*\])$", (ROOT / "Dockerfile").read_text(), re.M)[1])
    for command in (service, docker):
        assert Path(command[0]).name == "gunicorn"
        assert command[1:] == ["-c", "python:server.gunicorn_conf", "server.app:app"]


def service_lines():
    return [line for line in (ROOT / "deploy/mergese.service").read_text().splitlines() if not line.startswith("#")]


def test_the_service_does_not_start_without_its_settings():
    """An update once opened servers: their settings had been in the old service file, the new one read them from a
    file that was not there, and without settings, sign-in was off."""
    assert "EnvironmentFile=/etc/mergese.env" in service_lines()        # with a minus sign, the file may be missing
    assert "Environment=MERGESE_REQUIRE_AUTH=1" in service_lines()


def test_the_service_survives_a_job_that_runs_out_of_memory():
    """Linux ends the job. By default, systemd then stops the server and all other jobs as well."""
    assert "OOMPolicy=continue" in service_lines()


def test_without_nginx_the_page_is_only_for_this_computer(monkeypatch, tmp_path):
    """The task for VS Code started a server without sign-in for everybody on the network, and did not say so."""
    ports = re.findall(r'^ +- "(\S+):8765"$', (ROOT / "docker-compose.yml").read_text(), re.M)
    assert ports == ["127.0.0.1:8765"]
    tasks = ROOT / ".vscode/tasks.json"
    if not tasks.exists():
        pytest.skip("needs the repository")
    task, = (t for t in json.loads(tasks.read_text())["tasks"] if "server/app.py" in t["command"])
    config = load_server(monkeypatch, tmp_path, **task.get("options", {}).get("env", {})).config
    assert "MERGESE_" not in task["command"] and config.HOST == "127.0.0.1"


def test_nginx_is_described_in_one_place():
    assert not re.search(r"proxy_pass|limit_req|listen 80", (ROOT / "deploy/provision.sh").read_text())
    nginx = (ROOT / "deploy/nginx/server.conf").read_text()
    locations = re.findall(r"^location .*?^}", nginx, re.M | re.S)
    # Inside a location, one of these would switch off all those above it.
    assert len(locations) > 5 and not any("proxy_set_header" in location for location in locations)
    assert "Cache-Control" not in nginx, "the server says what browsers may keep"
