"""Uploads and results are removed after a while, as the page promises. Nothing that is still needed is."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from .web import LONG, Client, visitor

KEEP = 5                                                     # seconds; 48 hours on a normal server
ADMIN = "an-administrator-token-for-this-test"


def listed(web: Client) -> dict:
    """{ref: when it expires} of everything the visitor can see now."""
    library, jobs = web.get("/api/library").expect(200), web.get("/api/jobs").expect(200)["jobs"]
    return {**{entry["ref"]: entry.get("expires_at") for entry in [*library["uploads"], *library["datasets"]["uploads"]]},
            **{f"job://{job['id']}": job.get("expires_at") for job in jobs}}


@pytest.fixture(scope="class")
def week(serve, tiny):
    """A visitor uploads things, uses some of them, and we watch for a while."""
    server = serve(REQUIRE_AUTH=1, MAX_CONCURRENT=1, ADMIN_TOKEN=ADMIN, JANITOR_INTERVAL=1,
                   UPLOAD_TTL_HOURS=KEEP / 3600, ARTIFACT_TTL_HOURS=KEEP / 3600)
    key = Client(server, ADMIN).post("/api/v1/keys", {"label": "a colleague"}).expect(201)["api_key"]
    web, rows = visitor(server), (tiny / "single.csv").read_bytes()
    early = web.add_model(tiny / "vuln_hf")
    finished = web.start("inspect", models=[early, early])
    web.finish(finished)

    a, b, base = web.add_models(tiny, "vuln_hf", "vuln_hf_b", "base")
    running = web.start("merge", models=[a, b], base=base, **LONG)
    model, data = web.add_model(tiny / "vuln_hf"), web.add_dataset(rows)
    waiting = web.start("evaluate", model=model, dataset_ref=data, task="vulnerability_detection")
    unused = {"model": web.add_model(tiny / "vuln_hf"), "dataset": web.add_dataset(rows)}
    uploaded = time.time()

    old = {**unused, "finished job": f"job://{finished}"}
    seen, expires = {}, {}
    while time.time() < uploaded + 2 * KEEP + 3:
        now = time.time()
        for ref, when in listed(web).items():
            seen[ref], expires[ref] = now, when
        time.sleep(0.2)
    return SimpleNamespace(web=web, server=server, key=key, old=old, seen=seen, expires=expires, uploaded=uploaded,
                           running=running, waiting=waiting)


class TestCleanup:
    @pytest.mark.parametrize("what", ["model", "dataset", "finished job"])
    def test_old_things_go_at_the_announced_time(self, week, what):
        ref = week.old[what]
        last_seen, expires = week.seen[ref], week.expires[ref]
        assert expires, f"nobody tells the visitor when the {what} will be removed"
        assert last_seen > expires - 1, f"the {what} disappeared {expires - last_seen:.1f} seconds too early"
        assert last_seen < expires + 3, f"the {what} was still listed {last_seen - expires:.1f} seconds after its time"
        assert abs(expires - week.uploaded) < KEEP + 2

    def test_their_files_are_removed_too(self, week):
        names = [ref.partition("://")[2] for ref in week.old.values()]
        left = [str(p.relative_to(week.server.home)) for p in week.server.home.rglob("*") if any(n in p.name for n in names)]
        assert not left, f"still on the disk: {left}"

    def test_running_job_goes_on(self, week):
        assert week.web.job(week.running)["status"] == "running"
        assert week.web.get(f"/api/jobs/{week.running}/log").body, "the log of the running job is gone"

    def test_waiting_job_still_finds_its_files(self, week):
        """They were uploaded long ago and their time is over, but a job that has not started needs them."""
        assert week.web.job(week.waiting)["status"] == "pending"
        week.web.post(f"/api/jobs/{week.running}/cancel").expect(200)
        week.web.finish(week.waiting)

    def test_tokens_and_keys_stay_valid(self, week):
        """Before and after a restart, when the server has to read them from the disk again."""
        for _ in range(2):
            for token in (week.web.token, week.key):
                Client(week.server, token).get("/api/v1/limits").expect(200)
            week.server.stop()
            week.server.start()
