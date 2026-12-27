"""Strangers share a public server. What is mine stays mine, I can come back to it, and nobody can take
more than a fair share."""
from __future__ import annotations

import re
import subprocess
import time
from types import SimpleNamespace

import pytest

from . import contract
from .harness import PYTHON
from .web import LONG, Client, visitor


# ---- two visitors ------------------------------------------------------------------------------------

@pytest.fixture(scope="class")
def ann(serve, tiny):
    """Has uploads, a finished merge, a merge that is running and an evaluation that waits for its turn."""
    me = visitor(serve(REQUIRE_AUTH=1, MAX_CONCURRENT=1))
    a, b, base = me.add_models(tiny, "vuln_hf", "vuln_hf_b", "base")
    data = me.add_dataset((tiny / "single.csv").read_bytes())
    merge = {"models": [a, b], "base": base}
    finished = me.start("merge", method="average", **merge)
    me.finish(finished)
    running = me.start("merge", **LONG, **merge)
    waiting = me.start("evaluate", model=a, dataset_ref=data, task="vulnerability_detection")
    me.wait(running, lambda job: job["status"] == "running")
    return SimpleNamespace(web=me, a=a, b=b, base=base, data=data, merged=f"job://{finished}/merged",
                           finished=finished, running=running, waiting=waiting)


@pytest.fixture(scope="class")
def bob(ann):
    """Knows the ids of all of Ann's things, for example from a screenshot."""
    return visitor(ann.web.server)


def _touch(ann) -> list:
    """Every request that looks at or changes one of Ann's jobs or uploads."""
    done, running, waiting = (f"/api/jobs/{i}" for i in (ann.finished, ann.running, ann.waiting))
    return [("GET", done), ("GET", f"{done}/result"), ("GET", f"{done}/log"), ("GET", f"{done}/stream"),
            ("GET", f"{done}/download"), ("POST", f"{done}/download-ticket"), ("DELETE", done),
            ("GET", running), ("POST", f"{running}/cancel"), ("DELETE", running),
            ("POST", f"{waiting}/cancel"), ("DELETE", waiting),
            ("DELETE", f"/api/uploads/{ann.a[9:]}"), ("DELETE", f"/api/datasets/{ann.data[10:]}")]


def _use(ann, mine) -> list:
    """Every way to name one of Ann's things in a job. `mine` is a model of the person who tries."""
    merge = {"models": [mine, mine], "base": mine, "method": "average"}
    return [("inspect", {"models": [mine, ann.a]}), ("inspect", {"models": [mine, mine], "base": ann.base}),
            ("inspect", {"models": [mine, mine], "base": mine, "source_bases": [None, ann.base]}),
            ("merge", {**merge, "models": [ann.a, mine]}), ("merge", {**merge, "base": ann.base}),
            ("merge", {**merge, "models": [mine, ann.merged]}), ("merge", {**merge, "source_bases": [None, ann.base]}),
            ("merge", {**merge, "method": "architecture", "eval_data": ann.data}),
            ("evaluate", {"model": ann.a, "dataset_ref": "bundled://clcdsa", "task": "clone_detection"}),
            ("evaluate", {"model": mine, "dataset_ref": ann.data, "task": "clone_detection"}),
            ("evaluate", {"model": mine, "dataset_ref": "bundled://clcdsa", "task": "clone_detection", "head_from": ann.a}),
            ("export", {"model": ann.merged, "format": "huggingface"})]


class TestTwoVisitors:
    def test_lists_show_only_my_own_things(self, ann, bob):
        assert bob.get("/api/jobs").expect(200) == {"jobs": []}
        library = bob.get("/api/library").expect(200)
        assert not (library["uploads"] or library["jobs"] or library["datasets"]["uploads"]), library
        assert len(ann.web.get("/api/library").json()["uploads"]) == 3

    def test_nobody_else_can_look_at_or_change_my_things(self, ann, bob):
        answers = [bob.request(*request) for request in _touch(ann)]
        open_doors = [str(a)[:200] for a in answers if a.status < 300]
        assert not open_doors, "Bob reached Ann's things:\n" + "\n".join(open_doors)
        for answer in answers:
            answer.refused(403, 404)

    def test_nobody_else_can_use_my_things_in_a_job(self, ann, bob, tiny):
        mine = bob.add_model(tiny / "base")
        answers = [bob.post(f"/api/{kind}", body) for kind, body in _use(ann, mine)]
        open_doors = [f"{kind} {body}" for (kind, body), a in zip(_use(ann, mine), answers) if a.status == 202]
        assert not open_doors, "These jobs were started although they name Ann's things:\n" + "\n".join(open_doors)
        for answer in answers:
            answer.refused(400, 403, 404)

    def test_without_a_token_nothing_is_reachable(self, ann):
        stranger = Client(ann.web.server)
        for request in [*_touch(ann), ("GET", "/api/jobs"), ("GET", "/api/v1/limits")]:
            stranger.request(*request).refused(401)
        for kind, body in _use(ann, "microsoft/codebert-base"):
            stranger.post(f"/api/{kind}", body).refused(401)
        stranger.upload("/api/uploads", {"x.zip": b"PK"}).refused(401)
        stranger.upload("/api/datasets", {"x.csv": b"code,label\n"}).refused(401)

    def test_after_all_that_my_things_are_untouched(self, ann):
        assert ann.web.job(ann.running)["status"] == "running"
        assert ann.web.job(ann.waiting)["status"] == "pending"
        assert ann.web.get(f"/api/jobs/{ann.finished}/download").status == 200
        library = ann.web.get("/api/library").json()
        assert {u["ref"] for u in library["uploads"]} == {ann.a, ann.b, ann.base}
        assert [d["ref"] for d in library["datasets"]["uploads"]] == [ann.data]


# ---- tokens ------------------------------------------------------------------------------------------

@pytest.fixture(scope="class")
def me(serve, tiny):
    """A visitor with one dataset, on a server whose tokens are good for five seconds."""
    client = visitor(serve(REQUIRE_AUTH=1, ANON_TTL_SEC=5))
    client.data = client.add_dataset((tiny / "single.csv").read_bytes())
    client.id = client.get("/api/v1/limits").expect(200)["client_id"]
    return client


def renew(client: Client, token: str) -> tuple:
    """Exchange an old token; return the answer and the visitor it belongs to."""
    data = Client(client.server).post("/api/v1/anon-token", {"renew": token}).expect(200, contract.TOKEN)
    renewed = Client(client.server, data["token"])
    return data, renewed, renewed.get("/api/v1/limits").expect(200)["client_id"]


def still_mine(client: Client, data: str) -> bool:
    return data in [d["ref"] for d in client.get("/api/library").expect(200)["datasets"]["uploads"]]


class TestTokens:
    def test_first_token(self, me):
        data = Client(me.server).post("/api/v1/anon-token").expect(200, contract.TOKEN)
        assert data["renewed"] is False
        assert 0 < data["expires_at"] - time.time() <= 6

    def test_valid_token_is_renewed_for_the_same_visitor(self, me):
        data, renewed, client_id = renew(me, me.token)
        assert (data["renewed"], client_id) == (True, me.id)
        assert still_mine(renewed, me.data)

    def test_expired_token_is_refused_but_can_still_be_renewed(self, me):
        deadline = time.monotonic() + 15
        while (answer := me.get("/api/jobs")).status == 200 and time.monotonic() < deadline:
            time.sleep(0.2)
        answer.refused(401)
        me.get("/api/library").refused(401)
        data, renewed, client_id = renew(me, me.token)
        assert (data["renewed"], client_id) == (True, me.id), "the visitor lost everything with the old token"
        assert still_mine(renewed, me.data)

    @pytest.mark.parametrize("where", ["at the start", "in the middle", "near the end"])
    def test_forged_token_does_not_open_somebody_elses_account(self, me, where):
        at = {"at the start": 5, "in the middle": len(me.token) // 2, "near the end": len(me.token) - 8}[where]
        forged = me.token[:at] + ("A" if me.token[at] != "A" else "B") + me.token[at + 1:]
        Client(me.server, forged).get("/api/jobs").refused(401)
        answer = Client(me.server).post("/api/v1/anon-token", {"renew": forged})
        if answer.status == 200:
            assert answer.json().get("renewed") is not True, "a forged token was accepted for renewal"
            newcomer = Client(me.server, answer.json()["token"])
            assert newcomer.get("/api/v1/limits").json()["client_id"] != me.id
        else:
            answer.refused(400, 401, 403)


# ---- fair shares -------------------------------------------------------------------------------------

@pytest.fixture(scope="class")
def small_server(serve):
    return serve(REQUIRE_AUTH=1, ANON_DAILY_JOBS=2, ANON_MAX_ACTIVE=1, MAX_CONCURRENT=1, MAX_QUEUE=2,
                 MAX_UPLOAD_BYTES=600_000)


@pytest.fixture
def somebody(small_server, tiny):
    """A new visitor with two uploads."""
    client = visitor(small_server)
    client.models = client.add_models(tiny, "vuln_hf", "base")
    client.used = lambda: client.get("/api/v1/limits").expect(200)["jobs_used_today"]
    return client


class TestFairShares:
    def test_one_job_at_a_time_and_two_a_day(self, somebody):
        a, base = somebody.models
        first = somebody.start("merge", models=[a, a], base=base, **LONG)
        sentence = somebody.post("/api/inspect", {"models": [a, a]}).refused(429)
        assert "1" in sentence or "one" in sentence, f"the limit is not named: {sentence}"
        assert somebody.used() == 1, "a refused job was counted"
        somebody.post(f"/api/jobs/{first}/cancel").expect(200)
        somebody.wait(first)

        before = somebody.used()                                     # a cancelled job may or may not count
        somebody.post("/api/inspect", {"models": [a, "upload://no-such-upload"]}).refused(400, 404)
        assert somebody.used() == before, "a job that never started was counted"
        for number in range(before + 1, 3):
            somebody.finish(somebody.start("inspect", models=[a, a]))
            assert somebody.used() == number
        answer = somebody.post("/api/inspect", {"models": [a, a]})
        answer.refused(429, about=["day", "daily", "today", "tomorrow"])
        assert int(answer.headers["retry-after"]) <= 24 * 3600

    def test_full_queue(self, small_server, tiny):
        """Each visitor is within their own limit, but together they are more than the server can take."""
        waiting = []
        for _ in range(5):
            client = visitor(small_server)
            a, base = client.add_models(tiny, "vuln_hf", "base")
            answer = client.post("/api/merge", {"models": [a, a], "base": base, **LONG})
            if answer.status != 202:
                break
            waiting.append((client, answer.json()["job_id"]))
        answer.refused(429)
        assert client.get("/api/v1/limits").json()["jobs_used_today"] == 0, "the refused job was counted"
        for client, job in waiting:
            client.post(f"/api/jobs/{job}/cancel").expect(200)
            client.wait(job)

    def test_upload_that_is_too_large(self, small_server):
        client = visitor(small_server)
        client.upload("/api/uploads", {"big.zip": b"x" * 700_000}).refused(413, about=["large", "big", "limit", "size"])
        client.upload("/api/datasets", {"big.csv": b"x" * 700_000}).refused(413, about=["large", "big", "limit", "size"])


# ---- other doors -------------------------------------------------------------------------------------

class TestWhoGetsIn:
    def test_token_in_the_address_works_for_the_live_log_only(self, serve, tiny):
        """Addresses end up in logs and browser histories. Only the live log needs it: a browser's
        EventSource cannot send headers."""
        me = visitor(serve(REQUIRE_AUTH=1))
        model = me.add_model(tiny / "vuln_hf")
        job = me.start("inspect", models=[model, model])
        nameless = Client(me.server)
        assert next(nameless.listen(job, f"?token={me.token}")), "the live log does not accept ?token="
        for path in ("/api/jobs", f"/api/jobs/{job}", f"/api/jobs/{job}/log", "/api/v1/limits"):
            nameless.get(path, token=me.token).refused(401)

    def test_server_for_invited_people_only(self, serve):
        """The operator's emergency switch: no more anonymous visitors, but keys go on working."""
        admin = "an-administrator-token-for-this-test"
        server = serve(REQUIRE_AUTH=1, DISABLE_ANON=1, ADMIN_TOKEN=admin)
        nobody = Client(server)
        assert nobody.get("/api/v1/config").expect(200, contract.CONFIG)["anon_enabled"] is False
        nobody.post("/api/v1/anon-token").refused(401, 403)
        nobody.post("/api/v1/keys").refused(401, 403, 404)
        key = Client(server, admin).post("/api/v1/keys").expect(201)["api_key"]
        assert Client(server, key).get("/api/library").expect(200)["authenticated"] is True

    def test_keys_made_and_revoked_in_a_terminal(self, serve):
        """docs/SECURITY.md describes this tool for administrators. It must talk about the server's own keys."""
        server = serve(REQUIRE_AUTH=1)

        def tool(*words: str) -> str:
            done = subprocess.run([PYTHON, "server/manage_keys.py", *words], cwd=server.code, env=server.env,
                                  capture_output=True, text=True, timeout=60)
            assert done.returncode == 0, f"manage_keys.py {' '.join(words)}: {done.stdout[-500:]}{done.stderr[-1500:]}"
            return done.stdout

        minted = dict(re.findall(r"^(client_id|api_key)\s*:\s*(\S+)", tool("mint", "--email", "ann@example.org"), re.M))
        ann = Client(server, minted["api_key"])
        ann.get("/api/v1/limits").expect(200)
        tool("revoke", minted["client_id"])
        ann.get("/api/v1/limits").refused(401, 403)

    def test_server_that_asks_for_a_captcha(self, serve):
        """Without the answer to the puzzle there is no token. (With one, the server would ask Cloudflare.)"""
        server = serve(REQUIRE_AUTH=1, TURNSTILE_SECRET="not-a-real-secret", TURNSTILE_SITE_KEY="site-key-1")
        config = Client(server).get("/api/v1/config").expect(200, contract.CONFIG)
        assert (config["turnstile_required"], config["turnstile_site_key"]) == (True, "site-key-1")
        Client(server).post("/api/v1/anon-token").refused(400, 401, 403)
