"""The server as the project's own deployment files start it."""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from .harness import PYTHON, ROOT, user_env
from .web import install, visitor


def documented_flags(file: str) -> list:
    """What the systemd unit or the container image passes to gunicorn, without the address and the app."""
    text = (ROOT / "deploy" / file if file.endswith(".service") else ROOT / file).read_text().replace("\\\n", " ")
    if file.endswith(".service"):
        words = shlex.split(re.search(r"^ExecStart=(.*)$", text, re.M).group(1))
    else:
        words = json.loads(re.findall(r"^CMD\s+(\[.*\])\s*$", text, re.M)[-1])
    at = [i for i, word in enumerate(words) if word.endswith("gunicorn")]
    assert at, f"{file} starts {words[:3]}, not gunicorn; this test has to learn how"
    home = re.findall(r"^(?:WorkingDirectory=|WORKDIR )(.*)$", text, re.M)[-1].rstrip("/") + "/"
    flags, skip = [], False
    for word in (word.removeprefix(home) for word in words[at[0] + 1:]):
        if skip or word == "server.app:app":
            skip = False
        elif word in ("-b", "--bind"):
            skip = True
        elif not word.startswith("--bind="):
            flags.append(word)
    return flags


class TestDeployment:
    @pytest.mark.parametrize("file", ["mergese.service", "Dockerfile"])
    def test_job_is_found_by_every_request(self, serve, tiny, file):
        """With two worker processes that do not share their jobs, every other request answers "no such job"."""
        web = visitor(serve(flags=[*documented_flags(file), "-b", "127.0.0.1:0"]))
        model = web.add_model(tiny / "vuln_hf")
        job = web.start("inspect", models=[model, model])
        with ThreadPoolExecutor(8) as people:                        # one after the other would often meet one process
            answers = list(people.map(lambda _: web.get(f"/api/jobs/{job}").status, range(80)))
        assert set(answers) == {200}, f"{answers.count(404)} of 80 requests did not find the job"

    def test_installed_package_has_the_whole_page_and_the_datasets(self, tmp_path):
        """A new file is easily forgotten in pyproject.toml. Then the page works in a checkout, but not for
        people who used pip."""
        if subprocess.run([PYTHON, "-c", "import setuptools, wheel"], capture_output=True).returncode:
            pytest.skip("building a package needs setuptools and wheel")
        source, build = install(tmp_path / "source"), "import sys, setuptools.build_meta as b; b.build_wheel(sys.argv[1])"
        done = subprocess.run([PYTHON, "-c", build, str(tmp_path)], cwd=source, env=user_env(), capture_output=True,
                              text=True, timeout=120)
        assert done.returncode == 0, f"the package cannot be built: {done.stderr[-2000:]}"
        with zipfile.ZipFile(next(tmp_path.glob("*.whl"))) as wheel:
            packed = {Path(name).name for name in wheel.namelist()}
        needed = {p.name for part in ("frontend", "data") for p in (source / part).rglob("*") if p.is_file()}
        forgotten = sorted(name for name in needed - packed if not name.endswith(".md"))
        assert not forgotten, f"people who use pip do not get {forgotten}"

    def test_code_folder_can_be_read_only(self, serve, tiny, tmp_path):
        """As in a container or below /opt, where only the data folders belong to the service."""
        installed = install(tmp_path / "opt")
        everything = [installed, *installed.rglob("*")]
        try:
            for path in everything:
                path.chmod(0o555 if path.is_dir() else 0o444)
            web = visitor(serve(code=installed))
            model = web.add_model(tiny / "wide" / "vuln_hf")
            web.finish(web.start("evaluate", model=model, dataset_ref="bundled://clcdsa", task="clone_detection", limit=8))
        finally:
            for path in everything:
                path.chmod(0o755)
