"""Following work on the server: the queue, the log as it grows, stopping a job, and many people at once."""
from __future__ import annotations

import json
import random
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from .contract import JOB_WITH_LOG
from .web import FINISHED, LONG, Client, visitor, well_formed_job, zipped

PAIR = ("vuln_hf", "vuln_hf_b", "base")


def start_long(web, refs, **more) -> str:
    """Start a merge that runs until somebody cancels it."""
    return web.start("merge", models=refs[:2], base=refs[2], **LONG, **more)


# ---- one job at a time -------------------------------------------------------------------------------

@pytest.fixture(scope="class")
def queue(serve, tiny):
    """One job runs, two wait. Each test takes the queue a step further, so their order matters."""
    web = visitor(serve(REQUIRE_AUTH=1, MAX_CONCURRENT=1))
    refs = web.add_models(tiny, *PAIR)
    running = start_long(web, refs)
    web.wait(running, lambda job: job["status"] == "running")
    first, second = (web.start("inspect", models=refs[:2], base=refs[2], name=name) for name in ("first", "second"))
    return SimpleNamespace(web=web, refs=refs, wide=tiny / "wide" / "vuln_hf", running=running, first=first, second=second)


class TestQueue:
    def test_running_job_shows_progress(self, queue):
        job = queue.web.wait(queue.running, lambda job: job.get("progress") or "progress" not in job, timeout=30)
        well_formed_job(job)
        assert (job["status"], job["stage"], job["queue_position"], job["finished_at"]) == ("running", "running", None, None)
        assert 0 <= job["progress"]["done"] <= job["progress"]["total"] and job["progress"]["label"]

    def test_waiting_jobs_know_their_place(self, queue):
        jobs = [well_formed_job(queue.web.job(job)) for job in (queue.first, queue.second)]
        assert [(job["status"], job["stage"], job["queue_position"], job["started_at"]) for job in jobs] == [
            ("pending", "queued", 1, None), ("pending", "queued", 2, None)]

    def test_unfinished_job_has_no_result_yet(self, queue):
        for job in (queue.running, queue.first):
            queue.web.get(f"/api/jobs/{job}/download").refused(400, 404, 409)
            result = queue.web.get(f"/api/jobs/{job}/result")
            assert result.status == 200 and result.json()["result"] is None or result.refused(400, 404, 409)

    @pytest.mark.parametrize("offset", ["-5", "abc", "", "1e3", str(10 ** 12)])
    def test_strange_log_offset(self, queue, offset):
        answer = queue.web.get(f"/api/jobs/{queue.running}", log_offset=offset)
        if answer.status != 200:
            answer.refused(400, about=["log_offset"])
        elif offset == str(10 ** 12):
            assert answer.json()["log"]["text"] == ""

    def test_cancel_while_waiting(self, queue):
        queue.web.post(f"/api/jobs/{queue.first}/cancel").expect(200)
        cancelled = queue.web.job(queue.first)
        assert (cancelled["status"], cancelled.get("queue_position")) == ("cancelled", None)
        assert queue.web.job(queue.second).get("queue_position") == 1, "the next job did not move up"

    def test_cancel_while_running(self, queue):
        before = time.monotonic()
        try:
            queue.web.post(f"/api/jobs/{queue.running}/cancel").expect(200)
            ended = queue.web.wait(queue.running, timeout=15)
            assert ended["status"] == "cancelled" and ended["finished_at"]
            assert time.monotonic() - before < 10, "it took too long to stop the job"
            assert not queue.web.server.computing(queue.running), "the job is called cancelled but still computes"
        finally:
            queue.web.server.clear(queue.running)                    # the next tests need the only place

    def test_next_job_runs_and_the_cancelled_one_stays_cancelled(self, queue):
        queue.web.finish(queue.second)
        assert queue.web.job(queue.first)["status"] == "cancelled"
        assert queue.web.job(queue.first)["started_at"] is None

    def test_cancel_after_the_end_changes_nothing(self, queue):
        answer = queue.web.post(f"/api/jobs/{queue.second}/cancel")
        if answer.status != 200:
            answer.refused(400, 409)
        assert queue.web.job(queue.second)["status"] == "done"

    def test_deleting_a_running_job_stops_it_or_is_refused(self, queue):
        job = start_long(queue.web, queue.refs)
        try:
            queue.web.wait(job, lambda j: j["status"] == "running")
            answer = queue.web.delete(f"/api/jobs/{job}")
            if answer.status >= 300:
                answer.refused(400, 409)
                assert queue.web.job(job)["status"] == "running"
                return
            deadline = time.monotonic() + 15
            while queue.web.server.computing(job):
                assert time.monotonic() < deadline, "the deleted job still computes"
                time.sleep(0.1)
        finally:
            queue.web.post(f"/api/jobs/{job}/cancel")
            queue.web.server.clear(job)

    def test_failed_job_says_why(self, queue, tiny):
        """In a sentence of the job object, without a look into the log."""
        rows = queue.web.add_dataset((tiny / "single.csv").read_bytes())
        job = queue.web.start("evaluate", model=queue.refs[2], dataset_ref=rows, task="vulnerability_detection")
        ended = queue.web.wait(job)
        assert ended["status"] == "error", "an encoder without a classifier cannot be evaluated"
        assert "classifier" in str(ended["error"]).lower(), f"the reason is not given: {ended['error']!r}"
        assert ended["exit_code"] == 2 and ended["summary"] is None
        queue.web.get(f"/api/jobs/{job}/download").refused(400, 404, 409)

    def test_deleting_an_upload_that_a_waiting_job_needs(self, queue, tiny):
        """Either the server says that a job needs the file, or the job ends with a reason."""
        long, model = start_long(queue.web, queue.refs), queue.web.add_model(tiny / "vuln_hf")
        try:
            job = queue.web.start("inspect", models=[model, model])
            answer = queue.web.delete(f"/api/uploads/{model.partition('://')[2]}")
        finally:
            queue.web.post(f"/api/jobs/{long}/cancel")
            queue.web.server.clear(long)
        ended = queue.web.wait(job)
        if answer.status >= 300:
            answer.refused(400, 409)
            assert ended["status"] == "done"
        elif ended["status"] != "done":
            assert ended["status"] == "error" and " " in ended["error"], ended
            assert "exited with code" not in ended["error"], "the visitor is not told what happened"

    def test_log_can_be_followed_piece_by_piece(self, queue):
        """As the page does: ask again and again for what is new, and put the pieces together."""
        job = queue.web.start("evaluate", model=queue.web.add_model(queue.wide), dataset_ref="bundled://clcdsa",
                              task="clone_detection", batch_size=1)
        pieces, offset, deadline = [], 0, time.monotonic() + 90
        while True:
            now = queue.web.get(f"/api/jobs/{job}", log_offset=offset).expect(200, JOB_WITH_LOG)
            assert len(now["log"]["text"].encode()) <= 64 * 1024, "more than 64 KB in one answer"
            assert now["log"]["offset"] >= offset
            pieces, offset = [*pieces, now["log"]["text"]], now["log"]["offset"]
            if now["status"] in FINISHED and not pieces[-1]:
                break
            assert time.monotonic() < deadline, queue.web.explain(now, "This takes too long.")
            time.sleep(0.05)
        pieces = [piece for piece in pieces if piece]
        assert len(pieces) > 1, "the whole log came at once, at the end; nobody can follow the job"
        assert "".join(pieces) == queue.web.get(f"/api/jobs/{job}/log").body.decode(), "lines were lost or repeated"

    def test_weights_may_be_a_list(self, queue):
        job = queue.web.start("merge", models=queue.refs[:2], base=queue.refs[2], method="average", weights=[3, 1])
        queue.web.finish(job)
        report = queue.web.result(job)
        assert report["models"][0]["weight"] == pytest.approx(3 * report["models"][1]["weight"])


class TestTimeLimit:
    def test_job_that_takes_too_long_is_stopped(self, serve, tiny):
        web = visitor(serve(MAX_CONCURRENT=1, WORKER_TIMEOUT_SEC=4))
        refs = web.add_models(tiny, *PAIR)
        long, short = start_long(web, refs), web.start("inspect", models=refs[:2])
        ended = web.wait(long, timeout=20)
        assert ended["status"] == "error" and any(w in ended["error"].lower() for w in ("time", "long", "limit")), ended
        assert not web.server.computing(long), "the job is over, but its process still computes"
        assert web.wait(short)["started_at"], "the next job never got its turn"


# ---- live logs ---------------------------------------------------------------------------------------

@pytest.fixture(scope="class")
def live(serve, tiny):
    web = visitor(serve(REQUIRE_AUTH=1, MAX_CONCURRENT=1))
    refs = web.add_models(tiny, *PAIR)
    job = start_long(web, refs)
    web.wait(job, lambda j: j["status"] == "running")
    return SimpleNamespace(web=web, job=job)


def hang_up(client: Client, path: str):
    """Open a live log and disappear without a goodbye, like a closed laptop."""
    with socket.create_connection(("127.0.0.1", client.server.port), timeout=10) as s:
        s.sendall(f"GET {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {client.token}\r\n\r\n".encode())
        s.recv(200)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\1\0\0\0\0\0\0\0")      # reset, not a clean close


class TestLiveLog:
    def test_visitors_who_leave_do_not_block_the_next_one(self, live):
        """The server has 16 threads, and a live log keeps one busy. Links checked with HEAD and closed tabs
        must give theirs back."""
        path = f"/api/jobs/{live.job}/stream"
        for _ in range(20):
            assert live.web.request("HEAD", path).status in (200, 204, 405, 429)
        for _ in range(20):
            hang_up(live.web, path)
            slowest = time.monotonic()
            live.web.get("/api/health").expect(200)
            assert time.monotonic() - slowest < 3, "other pages wait while live logs are open"
        deadline = time.monotonic() + 20
        while (answer := self.first_line(live)) is None:
            assert time.monotonic() < deadline, "20 seconds after everybody left, the live log is still refused"
            time.sleep(0.5)
        assert answer[0] == "message"

    @staticmethod
    def first_line(live):
        try:
            return next(live.web.listen(live.job, timeout=15))
        except AssertionError:                                       # refused: too many are open
            return None

    def test_live_log_ends_when_the_job_does(self, live):
        events = []

        def listen():
            while not events:
                try:
                    for event in live.web.listen(live.job):
                        events.append(event)
                except AssertionError:                               # refused: those who have just left still have their places
                    time.sleep(0.5)

        reader = threading.Thread(target=listen, daemon=True)
        reader.start()
        deadline = time.monotonic() + 20
        while not events:
            assert time.monotonic() < deadline, "20 seconds after everybody left, there is still no line"
            time.sleep(0.1)
        live.web.post(f"/api/jobs/{live.job}/cancel").expect(200)
        reader.join(15)
        assert events and events[-1][0] == "end", f"no end after the job was cancelled: {events[-3:]}"
        assert json.loads(events[-1][1])["status"] == "cancelled"


# ---- a workshop with thirty people -------------------------------------------------------------------

class TestCrowd:
    PEOPLE, SECONDS = 30, 10

    def test_thirty_people_for_ten_seconds(self, serve, tiny):
        """Everybody looks at lists, uploads and deletes at the same time. Nobody sees an error page or
        somebody else's files."""
        server = serve(REQUIRE_AUTH=1, ANON_MAX_ACTIVE=2)
        rows, model = (tiny / "single.csv").read_bytes(), zipped(tiny / "vuln_hf")
        busy = visitor(server)
        start_long(busy, busy.add_models(tiny, *PAIR))
        trouble, requests = [], []
        stop = time.monotonic() + self.SECONDS

        def person(number):
            dice, count = random.Random(number), 0
            try:
                me, mine = visitor(server), set()
                while time.monotonic() < stop and not trouble:
                    action = dice.choice(["library", "library", "jobs", "limits", "add data", "add model", "delete", "delete"])
                    if action == "library":
                        answer = me.get("/api/library")
                        seen = answer.json()
                        listed = {e["ref"] for e in [*seen.get("uploads", []), *seen.get("datasets", {}).get("uploads", [])]}
                        if answer.status == 200 and listed != mine:
                            trouble.append(f"person {number} has {sorted(mine)} but the library lists {sorted(listed)}")
                    elif action in ("add data", "add model"):
                        kind, files = ("datasets", {"rows.csv": rows}) if action == "add data" else ("uploads", {"m.zip": model})
                        answer = me.upload(f"/api/{kind}", files)
                        if answer.status < 300:
                            mine.add(f"{'dataset' if kind == 'datasets' else 'upload'}://{answer.json()['token']}")
                    elif action == "delete" and mine:
                        ref = dice.choice(sorted(mine))
                        mine.discard(ref)
                        kind, _, token = ref.partition("://")
                        answer = me.delete(f"/api/{'uploads' if kind == 'upload' else 'datasets'}/{token}")
                    else:
                        answer = me.get("/api/v1/limits" if action == "limits" else "/api/jobs")
                    count += 1
                    if answer.status >= 400:
                        trouble.append(f"{action}: {str(answer)[:400]}")
            except Exception as e:                                   # noqa: BLE001 - shown in the failure below
                trouble.append(f"person {number}: {type(e).__name__}: {str(e)[:400]}")
            requests.append(count)

        people = [threading.Thread(target=person, args=(n,), daemon=True) for n in range(self.PEOPLE)]
        for thread in people:
            thread.start()
        for thread in people:
            thread.join(self.SECONDS + 60)
        assert not trouble, "\n".join(trouble[:5])
        assert len(requests) == self.PEOPLE and min(requests) >= 3, f"requests answered per person: {sorted(requests)}"
        assert busy.job(busy.get("/api/jobs").json()["jobs"][0]["id"])["status"] == "running"
