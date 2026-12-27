"""A restart of the server, planned or not, costs people the jobs that were not finished and nothing else."""
from __future__ import annotations

import io
import signal
import time
import zipfile
from types import SimpleNamespace

import pytest

from .web import LONG, visitor, well_formed_job


def _checksums(content: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        return {file.filename: file.CRC for file in z.infolist()}


def alike(a, b) -> bool:
    """Equal, but a time may differ by a moment: a job's last scratch files go right after it is done, and that counts
    as the last change of its folder."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(alike(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(alike, a, b))
    return a == b or (isinstance(a, float) and isinstance(b, float) and min(a, b) > 1e9 and abs(a - b) < 2)


# What a visitor looks at after coming back, and how: (their client, their finished job) -> what they see.
LOOKS = {
    "finished job": lambda web, job: web.job(job),
    "result": lambda web, job: web.get(f"/api/jobs/{job}/result").expect(200),
    "log": lambda web, job: web.get(f"/api/jobs/{job}/log").body.decode(),
    "download": lambda web, job: _checksums(web.download(job)),
    "uploads": lambda web, job: web.get("/api/library").expect(200)["uploads"],
    "datasets": lambda web, job: web.get("/api/library").expect(200)["datasets"]["uploads"],
    "models of finished jobs": lambda web, job: web.get("/api/library").expect(200)["jobs"],
}


@pytest.fixture(scope="class")
def life(request, serve, tiny):
    """A visitor has a finished, a running and a waiting job. Then the server goes down and comes back."""
    web = visitor(serve(REQUIRE_AUTH=1, MAX_CONCURRENT=1))
    a, b, base = web.add_models(tiny, "vuln_hf", "vuln_hf_b", "base")
    data = web.add_dataset((tiny / "single.csv").read_bytes())
    pair = {"models": [a, b], "base": base}
    finished = web.start("merge", method="average", name="Tuesday's merge", **pair)
    web.finish(finished)
    before = {name: look(web, finished) for name, look in LOOKS.items()}
    running, waiting = web.start("merge", **LONG, **pair), web.start("inspect", **pair)
    web.wait(running, lambda job: job["status"] == "running")

    web.server.stop(request.cls.signal)
    web.server.start()
    return SimpleNamespace(web=web, data=data, pair=pair, before=before,
                           finished=finished, running=running, waiting=waiting)


class Restart:
    signal: int

    @pytest.mark.parametrize("what", LOOKS)
    def test_what_was_there_is_still_there(self, life, what):
        now, before = LOOKS[what](life.web, life.finished), life.before[what]
        assert alike(now, before), f"before the restart: {str(before)[:600]}\nafter it: {str(now)[:600]}"

    def test_interrupted_job_says_what_happened(self, life):
        job = well_formed_job(life.web.job(life.running))
        assert job["status"] == "error", f"a job that nobody works on is called {job['status']}"
        words = ("restart", "interrupt", "stopped", "shut", "server")
        assert any(word in job["error"].lower() for word in words), job["error"]
        assert job["finished_at"] and job["output"] is None and job["queue_position"] is None

    def test_interrupted_job_is_really_over(self, life):
        """Otherwise it takes the place and the memory of jobs that people wait for."""
        deadline = time.monotonic() + 10
        while left := life.web.server.computing(life.running):
            assert time.monotonic() < deadline, f"still computing after the restart: {left[0][:300]}"
            time.sleep(0.2)

    def test_waiting_job_runs_or_says_why_not(self, life):
        job = life.web.wait(life.waiting, timeout=30)
        assert job["status"] == "done" or (job["status"] == "error" and " " in job["error"]), job

    def test_finished_merge_can_be_used(self, life):
        job = life.web.start("evaluate", model=f"job://{life.finished}/merged", dataset_ref=life.data,
                             task="vulnerability_detection")
        life.web.finish(job)
        report = life.web.result(job)
        assert report["head"] == "own" and report["accuracy"] > 0.9, report

    def test_restart_does_not_give_everybody_new_jobs_for_the_day(self, life):
        assert life.web.get("/api/v1/limits").expect(200)["jobs_used_today"] > 0

    def test_old_jobs_can_be_deleted(self, life):
        for job in (life.finished, life.running):
            answer = life.web.delete(f"/api/jobs/{job}")
            assert answer.status in (200, 204), answer
            life.web.get(f"/api/jobs/{job}").refused(404)


class TestPlannedRestart(Restart):
    signal = signal.SIGTERM


class TestCrash(Restart):
    signal = signal.SIGKILL
