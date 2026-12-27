"""The complete example in docs/WEB.md, run as it stands there. It used to hide what the server answered, went on
without the models, and left a web page called merged.zip."""
from __future__ import annotations

import re
import shutil
import subprocess
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from . import models
from .harness import ROOT, mergese, user_env
from .web import NOBODY, unzip, visitor

pytestmark = pytest.mark.skipif(not all(map(shutil.which, ("bash", "curl", "jq", "zip"))), reason="needs curl, jq and zip")

GUIDE = (ROOT / "docs" / "WEB.md").read_text(encoding="utf-8")
SCRIPT, = (block for block in re.findall(r"^```bash\n(.*?)^```", GUIDE, re.S | re.M) if "/api/uploads" in block)
CONVERT, = re.findall(r"`mergese (export my_model --output model_a)` makes such a folder", GUIDE)   # above the example


@pytest.fixture(scope="class")
def me(serve):
    return visitor(serve(REQUIRE_AUTH=1))


@pytest.fixture(scope="class")
def base(me, tiny):
    return me.add_model(tiny / "wide" / "base")


@pytest.fixture
def example(me, base, tmp_path):
    """Run the script on tmp_path/model_a and model_b, with a server and a base that are there during the tests."""
    def run(server=f"http://127.0.0.1:{me.server.port}"):
        text = SCRIPT
        for old, new in ("http://localhost:8765", server), ("microsoft/codebert-base", base):
            assert old in text
            text = text.replace(old, new)
        (tmp_path / "merge.sh").write_text(text)
        return subprocess.run(["bash", "merge.sh"], cwd=tmp_path, env=user_env(MERGESE_KEY=me.token), timeout=120,
                              capture_output=True, text=True)
    return run


class HttpsOnly(BaseHTTPRequestHandler):
    """What nginx answers to http:// if a server has https://."""
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(301)
        self.send_header("Location", "https://localhost" + self.path)
        self.end_headers()
        self.wfile.write(b"<html>\r\n<head><title>301 Moved Permanently</title></head>\r\n</html>\r\n")


class TestTheExample:
    def test_says_why_a_model_is_refused_and_works_after_the_conversion(self, me, example, tiny, tmp_path):
        shutil.copytree(tiny / "wide" / "clone_a", tmp_path / "model_a")
        models.with_safe_head(tiny / "wide" / "clone_b", tmp_path / "model_b")
        refused = example()
        assert refused.returncode != 0 and refused.stdout == ""
        assert "does not accept classifier_head.bin" in refused.stderr and "\nmergese export " in refused.stderr
        assert me.get("/api/jobs").json() == {"jobs": []}

        (tmp_path / "model_a").rename(tmp_path / "my_model")
        mergese(*CONVERT.split(), cwd=tmp_path).ok()
        done = example()
        assert (done.returncode, done.stderr) == (0, "") and 0 <= float(done.stdout) <= 1
        with zipfile.ZipFile(tmp_path / "a.zip") as sent:
            assert "model_a/classifier_head.bin" not in sent.namelist(), "left over from the first time"
        merged = models.read(unzip((tmp_path / "merged.zip").read_bytes(), tmp_path / "merged"))
        assert merged.head and set(merged.encoder) == set(models.read(tiny / "wide" / "clone_a").encoder)

    def test_says_why_a_job_failed(self, example, tiny, tmp_path):
        """These two models have different classes, so the merged one gets no classifier and cannot be scored."""
        models.with_safe_head(tiny / "wide" / "clone_a", tmp_path / "model_a")
        shutil.copytree(tiny / "wide" / "commit_hf", tmp_path / "model_b")
        failed = example()
        assert failed.returncode != 0 and failed.stdout == "" and not (tmp_path / "merged.zip").exists()
        assert "has no trained classifier" in failed.stderr

    def test_does_not_merge_the_models_of_the_last_time_if_a_folder_is_gone(self, me, example, tiny, tmp_path):
        """It took the old a.zip, and its score looked like that of the new model."""
        for name in "model_a", "model_b":
            models.with_safe_head(tiny / "wide" / "clone_a", tmp_path / name)
        subprocess.run(["zip", "-qr", "a.zip", "model_a"], cwd=tmp_path, check=True)
        (tmp_path / "model_a").rename(tmp_path / "my_model")
        jobs = me.get("/api/jobs").json()
        failed = example()
        assert failed.returncode != 0 and "model_a" in failed.stdout + failed.stderr
        assert me.get("/api/jobs").json() == jobs and not (tmp_path / "merged.zip").exists()

    def test_an_address_without_https_gives_the_error_that_the_guide_names(self, example, tmp_path):
        for name in "model_a", "model_b":
            (tmp_path / name).mkdir()
        with HTTPServer(("127.0.0.1", 0), HttpsOnly) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            lost = example(server=f"http://localhost:{server.server_port}")
            server.shutdown()
        sign, = re.findall(r"with `http://`, you may only get a\s+`([^`]+)`", GUIDE)
        assert lost.returncode != 0 and lost.stdout == "" and sign in lost.stderr and lost.stderr.count("\n") == 1

    def test_stops_at_the_first_request_that_nobody_answers(self, example, tmp_path):
        for name in "model_a", "model_b":
            (tmp_path / name).mkdir()
        lost = example(server=NOBODY)
        assert lost.returncode != 0 and lost.stdout == "" and lost.stderr.count("curl: ") == 1
