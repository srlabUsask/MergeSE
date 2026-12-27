"""The server as it really runs: a gunicorn process that is asked over the network, stopped and killed."""
import errno
import json
import os
import signal
import shutil
import socket
import struct
import sys
import time
from contextlib import suppress

import pytest

from test_server_support import GUNICORN, ask, form, free_port, load_server, model_files, wait_until, zipped

pytest.importorskip("gunicorn")
pytest.importorskip("flask")


SLOW = {"models": ["server://slow", "server://a"]}


def slow_job(server, token=None):
    """A job that is computing when this returns: (its id, the process that computes)."""
    status, _, answer = server.ask("POST", "/api/inspect", SLOW, token)
    assert status == 202, answer
    call = server.folder / "artifacts" / answer["job_id"] / "call.json"
    return answer["job_id"], wait_until(lambda: call.exists() and call.read_text() and json.loads(call.read_text()))["pid"]


def is_alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rpartition(")")[2].split()[0] != "Z"
    except FileNotFoundError:
        return False


# ---- everyday use ------------------------------------------------------------

def test_a_visit(start):
    server = start(MERGESE_REQUIRE_AUTH=1)
    token = server.ask("POST", "/api/v1/anon-token", {})[2]["token"]
    model = server.ask("POST", "/api/uploads", form("mine.zip", zipped(model_files(num_labels=2))), token)[2]["ref"]
    data = server.ask("POST", "/api/datasets", form("t.csv", b"code,label\nx,1\n"), token)[2]["ref"]
    evaluation = server.ask("POST", "/api/evaluate", {"model": model, "dataset_ref": data,
                                                      "task": "vulnerability_detection"}, token)[2]["job_id"]
    merge = server.ask("POST", "/api/merge", {"models": [model, "server://a"], "base": "server://b"}, token)[2]["job_id"]
    for job in (evaluation, merge):
        wait_until(lambda job=job: server.job(job, token)["status"] == "done")
    assert server.ask("GET", f"/api/jobs/{evaluation}/result", token=token)[2]["result"]["dataset"] == data

    link = server.ask("POST", f"/api/jobs/{merge}/download-ticket", token=token)[2]["url"]
    status, headers, content = server.ask("GET", link)
    assert status == 200 and content[:4] == b"PK\x03\x04" and int(headers["Content-Length"]) == len(content)
    status, _, content = server.ask("GET", f"/api/jobs/{merge}/stream?token={token}")
    assert status == 200 and b"event: end" in content

    # Everything was logged, a moment after the answer, but neither the token nor the ticket.
    for asked in (f"/api/jobs/{merge}/download?ticket=...", f"GET /api/jobs/{merge}/stream?token=..."):
        wait_until(lambda asked=asked: f"{asked} HTTP/1.1" in server.log)
    assert token not in server.log and link.partition("ticket=")[2] not in server.log


def test_files_of_the_page_are_checked_again_but_not_sent_again(start):
    connection = start().connect()
    connection.request("GET", "/")
    first = connection.getresponse()
    first.read()
    assert first.status == 200 and first.headers["Cache-Control"] == "no-cache"
    connection.request("GET", "/", headers={"If-None-Match": first.headers["ETag"]})
    again = connection.getresponse()
    assert again.status == 304 and again.read() == b""


def test_a_connection_lives_on_after_an_error(start):
    server = start(MERGESE_REQUIRE_AUTH=1, MERGESE_MAX_UPLOAD_BYTES=10 ** 6)
    connection = server.connect()
    for method, path, body, status in (
            ("POST", "/api/datasets", form("t.csv", b"x" * 300_000), 401), ("GET", "/api/health", None, 200),
            ("POST", "/api/merge", {"models": 3}, 401), ("POST", "/api/nothing", form("t.csv", b"x" * 10 ** 5), 404),
            ("DELETE", "/api/health", None, 405), ("GET", "/api/jobs", None, 401), ("GET", "/api/health", None, 200)):
        assert ask(connection, method, path, body)[0] == status, path
    # A browser that sends too much gets to read why, although it is still sending.
    status, _, answer = ask(connection, "POST", "/api/uploads", form("m.zip", bytes(100 * 10 ** 6)))
    assert status in (401, 413) and answer["error"]


def test_uploads_without_a_length(start):
    """Some programs send a file in pieces, without saying first how long it is."""
    server = start(MERGESE_MAX_UPLOAD_BYTES=100_000)

    def send(content):
        return server.ask("POST", "/api/uploads", iter([content[i:i + 5000] for i in range(0, len(content), 5000)]))
    assert send(form("m.zip", zipped(model_files())))[0] == 200
    status, _, answer = send(form("m.zip", bytes(300_000)))
    assert status == 413 and answer["error"] == "This is too large. The limit is 0.1 MB."
    # What is left of such an upload when something on the way breaks it.
    with socket.create_connection(("127.0.0.1", server.port), timeout=20) as s:
        s.sendall(b"POST /api/uploads HTTP/1.1\r\nHost: x\r\nContent-Type: multipart/form-data; boundary=xyz\r\n"
                  b"Transfer-Encoding: chunked\r\n\r\nzz\r\nabc\r\n")
        assert s.recv(100).startswith(b"HTTP/1.1 400")
    assert "Traceback" not in server.log


def test_uploads_without_a_place_do_not_hold_up_others(start):
    """Each of them waited for a place, and then for the rest of its file, in one of the two threads that are meant for others.
    A handful was enough, and nobody got an answer for 20 seconds."""
    server = start(MERGESE_THREADS=4)           # two uploads at a time
    body = form("m.zip", bytes(5 * 10 ** 6))

    def begin():
        connection = socket.create_connection(("127.0.0.1", server.port), timeout=30)
        connection.sendall(b"POST /api/uploads HTTP/1.1\r\nHost: x\r\nContent-Type: multipart/form-data; boundary=xyz\r\n"
                           b"Content-Length: %d\r\n\r\n" % len(body) + body[:100_000])
        return connection
    first = [begin() for _ in range(2)]
    time.sleep(0.5)
    more = [begin() for _ in range(12)]         # more than may wait at the same time
    slowest = 0
    for _ in range(10):
        before = time.monotonic()
        assert server.ask("GET", "/api/health")[0] == 200
        slowest = max(slowest, time.monotonic() - before)
        time.sleep(0.2)
    assert slowest < 2, f"{slowest:.0f} s"
    assert [connection.recv(100)[:12] for connection in more] == [b"HTTP/1.1 429"] * 12
    # When a place gets free in time, somebody who waits gets it.
    late = begin()
    time.sleep(0.5)
    for connection in (first[0], late):
        connection.sendall(body[100_000:])
        assert connection.recv(100).startswith(b"HTTP/1.1 400"), "a zip file full of zeros is damaged"
    for connection in (*first, *more, late):
        connection.close()


# ---- visitors who do not behave ----------------------------------------------

def test_a_live_log_answers_at_once(start):
    """For a job that waits for its turn nothing came for ten seconds, not even the status. Scripts gave up."""
    server = start(MERGESE_MAX_CONCURRENT=1)
    slow_job(server)
    waiting = server.ask("POST", "/api/inspect", SLOW)[2]["job_id"]
    connection = server.connect(timeout=5)
    connection.request("GET", f"/api/jobs/{waiting}/stream")
    assert connection.getresponse().status == 200
    connection.close()


def test_visitors_who_leave_make_room(start):
    """14 HEAD requests, or 14 people who closed the page, once ended live logs for everybody."""
    server = start(MERGESE_THREADS=4)
    job, _ = slow_job(server)
    for _ in range(5):
        assert server.ask("HEAD", f"/api/jobs/{job}/stream")[0] == 200
    held = [server.connect() for _ in range(2)]
    for connection in held:
        connection.request("GET", f"/api/jobs/{job}/stream")
        assert connection.getresponse().status == 200
    status, headers, answer = server.ask("GET", f"/api/jobs/{job}/stream")
    assert (status, int(headers["Retry-After"]) > 0) == (429, True) and "too many open log streams" in answer["error"]
    assert server.is_up()           # everything else goes on
    for connection in held:
        connection.sock.close()
        connection.close()

    def one_more():
        connection = server.connect()
        connection.request("GET", f"/api/jobs/{job}/stream")
        status = connection.getresponse().status
        connection.close()
        return status == 200
    wait_until(one_more, 5)          # a job can be silent for much longer


def test_a_body_that_never_comes_does_not_hold_the_server(start):
    server = start(MERGESE_REQUIRE_AUTH=1, MERGESE_THREADS=3)
    lazy = [socket.create_connection(("127.0.0.1", server.port), timeout=20) for _ in range(3)]
    for s in lazy:
        s.sendall(b"POST /api/uploads HTTP/1.1\r\nHost: x\r\nContent-Type: multipart/form-data; boundary=x\r\n"
                  b"Content-Length: 1000000\r\n\r\n")
    started = time.monotonic()
    for s in lazy:
        assert s.recv(100).startswith(b"HTTP/1.1 401")
    assert time.monotonic() - started < 4
    assert server.is_up()


@pytest.fixture(params=["gunicorn", "server/app.py"])
def impatient(request, start, tmp_path):
    """Starts a server that waits for silent visitors for some seconds, not for two minutes."""
    def run(seconds, **settings):
        code = ("import struct; from server import config as ours; "
                f"ours.SILENCE = (*ours.SILENCE[:2], struct.pack('ll', {seconds}, 0))\n")
        if request.param == "gunicorn":
            (tmp_path / "conf.py").write_text(code + "from server.gunicorn_conf import *\n")
            command = [*GUNICORN[:4], str(tmp_path / "conf.py"), "server.app:app"]
        else:
            command = [sys.executable, "-c", code + "import runpy; runpy.run_path('server/app.py', run_name='__main__')"]
        return start(command=command, **settings)
    return run


UPLOAD = (b"POST /api/uploads HTTP/1.1\r\nHost: localhost\r\nContent-Type: multipart/form-data; boundary=xyz\r\n"
          b"Content-Length: %d\r\n\r\n")


def test_senders_who_vanish_make_room(impatient):
    """Without nginx, an upload that stopped arriving kept its place until the server was restarted."""
    server = impatient(1, MERGESE_THREADS=3)        # one upload at a time
    body, vanished = form("m.zip", zipped(model_files())), []
    for sent in (UPLOAD % len(body) + body[:-1], b"GET /api/health HTTP/1.1\r\nHost: localhost\r\nAcc",
                 b"POST /api/merge HTTP/1.1\r\nHost: localhost\r\nContent-Length: 9\r\n\r\n{"):
        vanished.append(socket.create_connection(("127.0.0.1", server.port), timeout=20))
        vanished[-1].sendall(sent)
    answers = [connection.makefile("rb").read() for connection in vanished]         # until the server closes them
    assert [b"damaged or incomplete" in answer for answer in answers] == [True, False, True]
    assert server.ask("POST", "/api/uploads", body)[0] == 200
    assert "Traceback" not in server.log and not list((server.folder / "uploads/_incoming").iterdir())


def test_how_long_a_sender_may_be_silent(monkeypatch, tmp_path):
    """Others wait for their place meanwhile. But a phone that changes its network needs a moment."""
    seconds, _ = struct.unpack("ll", load_server(monkeypatch, tmp_path).config.SILENCE[2])
    assert 60 <= seconds <= 300


def test_only_silence_ends_a_request(impatient):
    """Not an upload that takes long, not a live log, and not a connection that a browser keeps for its next request."""
    server = impatient(3)
    job, _ = slow_job(server)
    kept, live = server.connect(), server.connect()
    assert ask(kept, "GET", "/api/health")[0] == 200
    live.request("GET", f"/api/jobs/{job}/stream")
    events = live.getresponse()
    body = form("m.zip", zipped(model_files()))
    with socket.create_connection(("127.0.0.1", server.port), timeout=20) as slow:
        slow.sendall(UPLOAD % len(body))
        for n in range(10):
            slow.sendall(body[n:n + 1])
            time.sleep(0.5)
        slow.sendall(body[10:])
        assert slow.recv(100).startswith(b"HTTP/1.1 200")
    assert ask(kept, "GET", "/api/health")[0] == 200
    server.ask("POST", f"/api/jobs/{job}/cancel")
    assert b"event: end" in events.read()


@pytest.mark.parametrize("number, is_told", [(errno.EAGAIN, False), (errno.ETIMEDOUT, False), (errno.EHOSTUNREACH, False),
                                             (errno.EIO, True)])
def test_visitors_who_vanish_are_no_problem_of_the_server(monkeypatch, tmp_path, capsys, number, is_told):
    load_server(monkeypatch, tmp_path)
    from gunicorn.config import Config
    from server import gunicorn_conf
    log = gunicorn_conf.logger_class(Config())
    try:
        raise OSError(number, os.strerror(number))
    except OSError:
        log.exception("Socket error processing request.")
    assert ("Traceback" in capsys.readouterr().err) == is_told


# ---- stopping and starting ---------------------------------------------------

def test_stopping_is_quick_and_nothing_is_lost(start):
    server = start()
    done = server.ask("POST", "/api/inspect", {"models": ["server://a", "server://b"]})[2]["job_id"]
    wait_until(lambda: server.job(done)["status"] == "done")
    job, pid = slow_job(server)
    watching = server.connect()
    watching.request("GET", f"/api/jobs/{job}/stream")
    watching.getresponse().readline()
    assert server.stop() < 10, server.log
    assert server.process.returncode == 0 and not is_alive(pid)

    server = start()
    assert server.job(done)["status"] == "done" and server.job(done)["summary"]["verdict"]
    interrupted = server.job(job)
    assert interrupted["status"] == "error" and "server restarted while this job was running" in interrupted["error"]


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_connections_that_nobody_uses(start, number):
    """The server closed them after 5 seconds. In a browser that sends its next request at that moment, it failed."""
    server = start()
    used = server.connect()
    with socket.create_connection(("127.0.0.1", server.port)) as opened_ahead:
        assert ask(used, "GET", "/api/health")[0] == 200
        time.sleep(7)
        assert ask(used, "GET", "/api/health")[0] == 200
        opened_ahead.sendall(b"GET /api/health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        assert opened_ahead.recv(100).startswith(b"HTTP/1.1 200")
        with socket.create_connection(("127.0.0.1", server.port)):
            time.sleep(7)
            assert server.stop(number) < 10, "it waited for the one that was never used"


# A computer on which it takes a second to start a thread for a new connection.
BUSY = """
import time
from pathlib import Path
from server import gunicorn_conf
from server.gunicorn_conf import *

def post_worker_init(worker):
    gunicorn_conf.post_worker_init(worker)
    add_thread = worker.tpool._adjust_thread_count
    def slowly():
        Path(__file__).with_name("busy").touch()
        time.sleep(1)
        add_thread()
    worker.tpool._adjust_thread_count = slowly
"""


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_stopping_while_somebody_connects(start, tmp_path, number):
    """After Ctrl+C, gunicorn waited for a lock that it held itself, until it was killed 30 seconds later."""
    (tmp_path / "conf.py").write_text(BUSY)
    server = start(wait=False, command=[*GUNICORN[:4], str(tmp_path / "conf.py"), "server.app:app"])

    def connect():
        with suppress(ConnectionRefusedError):
            return socket.create_connection(("127.0.0.1", server.port))

    with wait_until(connect) as visitor:
        visitor.sendall(b"GET /api/health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        wait_until((tmp_path / "busy").exists)
        assert server.stop(number) < 15
    assert "SIGKILL" not in server.log


def test_jobs_end_with_a_server_that_is_killed(start):
    server = start()
    job, pid = slow_job(server)
    os.kill(server.worker(), signal.SIGKILL)        # as the system does when memory runs out
    wait_until(lambda: not is_alive(pid), 5)
    wait_until(server.is_up)                        # gunicorn starts a new one
    assert server.job(job)["status"] == "error"


def test_two_servers_do_not_share_a_folder(start):
    """A second worker did not know the jobs of the first and answered 404 for them."""
    first = start(flags=["-w", "2"])
    assert "runs with one worker process, not 2" in first.log
    first.worker()          # there is only one
    job = first.ask("POST", "/api/inspect", {"models": ["server://a", "server://b"]})[2]["job_id"]
    wait_until(lambda: first.job(job)["status"] == "done")

    second = start(wait=False)
    wait_until(lambda: "Another MergeSE process is using" in second.log)
    with pytest.raises(OSError):
        second.ask("GET", "/api/health", timeout=1)
    first.stop()
    wait_until(second.is_up)
    assert second.job(job)["status"] == "done"


def test_a_copied_server_says_what_is_wrong(start):
    server = start(wait=False, flags=["--preload"])

    def answer():
        try:
            return server.ask("GET", "/api/health")
        except OSError:
            return None
    status, _, body = wait_until(answer)
    assert status == 503 and "--preload" in body["hint"]


@pytest.mark.parametrize("command", [GUNICORN, [*GUNICORN[:4], "deploy/gunicorn.conf.py", "server.app:app"],
                                     [sys.executable, "server/app.py"]])
@pytest.mark.parametrize("name, value", [("MERGESE_MAX_CONCURRENT", "two"), ("MERGESE_BENCHMARKS", "/nowhere")])
def test_wrong_settings_end_in_one_line(start, command, name, value):
    server = start(wait=False, command=command, **{name: value})
    assert server.process.wait(timeout=20) == 1
    assert server.log.strip().splitlines()[-1].startswith(f"Error: {name} must be a ")
    assert "Traceback" not in server.log


@pytest.mark.parametrize("module, words", [
    ("fcntl", "Error: The server does not run on Windows."),
    ("flask", """Error: The package flask is missing. Install what the server needs with: pip install ".[server]\""""),
    ("flask_cors", """Error: The package flask_cors is missing. Install what the server needs with: pip install ".[server]\""""),
])
def test_what_the_computer_lacks_is_named(start, module, words):
    """Who had only installed the command line tool saw where in the code that was noticed."""
    script = (f"import runpy, sys; sys.modules[{module!r}] = None; sys.argv = ['server/app.py']; "
              "runpy.run_path('server/app.py', run_name='__main__')")
    server = start(wait=False, command=[sys.executable, "-c", script])
    assert server.process.wait(timeout=20) == 1
    assert server.log.startswith(words) and len(server.log.splitlines()) == 1, server.log


@pytest.mark.parametrize("command", [
    [*GUNICORN[:4], "deploy/gunicorn.conf.py", "server.app:app"],
    [sys.executable, "server/app.py"],
    [sys.executable, "-m", "server.app"],
    # How version 2.0.0 was started in Docker.
    [*GUNICORN[:3], "-w", "1", "-k", "gthread", "--threads", "16", "-t", "0", "-b", "127.0.0.1:{port}", "server.app:app"],
])
def test_other_ways_to_start(start, monkeypatch, command):
    if "{port}" in " ".join(command):
        port = free_port()
        server = start(wait=False, command=[word.replace("{port}", str(port)) for word in command])
        server.port = port
        wait_until(server.is_up)
    else:
        server = start(command=command)
    job = server.ask("POST", "/api/inspect", {"models": ["server://a", "server://b"]})[2]["job_id"]
    wait_until(lambda: server.job(job)["status"] == "done")
    assert server.ask("GET", "/")[0] == 200
    assert server.ask("POST", "/api/merge", {"models": 3}, timeout=5)[0] == 400
    if "app.py" in command[-1] or command[-1] == "server.app":
        assert f"Open http://127.0.0.1:{server.port}/ in your browser" in server.log
    # Docker sends SIGTERM, and in a terminal it is Ctrl+C.
    assert server.stop(signal.SIGTERM if "-w" in command else signal.SIGINT) < 10


def test_names_in_any_script_where_the_system_does_not_write_utf_8(start, tmp_path):
    """With LANG=en_US, as on some older computers, the server wrote the names of its files in another way than the job read
    them. The visitor was told that the model is damaged."""
    server = start(LC_ALL="C", PYTHONUTF8=0, PYTHONCOERCECLOCALE=0, MERGESE_ARTIFACTS=tmp_path / "Für alle")
    model = server.ask("POST", "/api/uploads", form("nosy Größe 模型.zip", zipped(model_files(num_labels=2))))[2]["ref"]
    data = server.ask("POST", "/api/datasets", form("δοκιμή.csv", b"code,label\nx,1\n"))[2]["ref"]
    job = server.ask("POST", "/api/evaluate", {"model": model, "dataset_ref": data, "task": "vulnerability_detection"})[2]["job_id"]
    ended = wait_until(lambda: (now := server.job(job))["status"] in ("done", "error") and now)
    assert ended["status"] == "done", ended["error"]
    call = json.loads((tmp_path / "Für alle" / job / "call.json").read_text())
    assert "in/nosy-Größe-模型" in call["argv"] and "--test-file=in/δοκιμή.csv" in call["argv"] and not call["missing"]
    # What the job says about its files is still understood, and does not show where they are.
    log = server.ask("GET", f"/api/jobs/{job}/log")[2].decode()
    assert f"nosy-Größe-模型 is {model}\n" in log
    assert "Reading nosy-Größe-模型/config.json and nosy-Größe-模型 in tmp\n" in log


def test_files_of_the_operator_where_the_system_does_not_write_utf_8(start, tmp_path):
    """The page showed half characters in the place of their names, and called them "mod-le" and "donn-es" in a command."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "données 数据.csv").write_text("code,label\nx,1\n")
    server = start(LC_ALL="C", PYTHONUTF8=0, PYTHONCOERCECLOCALE=0, MERGESE_DATASETS=tmp_path / "data")
    shutil.copytree(tmp_path / "ckpts" / "a", tmp_path / "ckpts" / "modèle 模型")
    library = server.ask("GET", "/api/library")[2]
    [model] = (m for m in library["server"] if m["label"] == "modèle 模型")
    [data] = library["datasets"]["server"]
    assert (model["ref"], data["ref"], data["label"]) == ("server://modèle 模型", "server-dataset://données 数据.csv", "données 数据.csv")
    job = server.ask("POST", "/api/evaluate", {"model": model["ref"], "dataset_ref": data["ref"], "task": "vulnerability_detection"})[2]
    ended = wait_until(lambda: (now := server.job(job["job_id"]))["status"] in ("done", "error") and now)
    assert ended["status"] == "done", ended["error"]
    assert ended["title"] == "modèle 模型 on données 数据.csv" and "'./modèle-模型' --test-file './données-数据.csv'" in ended["cli"]
    call = json.loads((tmp_path / "artifacts" / ended["id"] / "call.json").read_text())
    assert "in/modèle-模型" in call["argv"] and "--test-file=in/données-数据.csv" in call["argv"] and not call["missing"]
    # Half a character is in no name.
    status, _, answer = server.ask("POST", "/api/inspect", {"models": ["server://\ud800", "server://a"]})
    assert status == 400 and "There is no model called" in answer["error"]


def test_what_the_person_sees_who_starts_it(start):
    """A red warning about "a development server" and a line for each request hid the address of the page."""
    server = start(command=[sys.executable, "server/app.py"])
    for path in ("/", "/api/jobs", "/nothing"):
        server.ask("GET", path)
    assert server.log.rstrip().splitlines()[-1] == (
        f"MergeSE is running. Open http://127.0.0.1:{server.port}/ in your browser. Only this computer can open it (see "
        "MERGESE_HOST in docs/WEB.md). Press Ctrl+C to stop it.")
    server.stop()
    server = start(command=[sys.executable, "server/app.py"], MERGESE_LOGLEVEL="debug")
    wait_until(lambda: "GET /api/health" in server.log)         # for who looks for a problem


def _called(server, name, path="/"):
    """(status, type, text) of an answer to somebody who calls the server by this name."""
    connection = server.connect()
    connection.request("GET", path, headers={"Host": name})
    answer = connection.getresponse()
    text = answer.read().decode()
    connection.close()
    return answer.status, answer.headers["Content-Type"], text


def test_only_the_names_of_this_computer(start):
    """A web page can let its own name lead to this computer. The browser then takes MergeSE for a part of that page, which
    could read everything."""
    server = start(command=[sys.executable, "server/app.py"])
    for name in ("localhost", f"LOCALHOST:{server.port}", f"mergese.localhost:{server.port}", "127.0.0.1", f"[::1]:{server.port}"):
        assert _called(server, name)[0] == _called(server, name, "/api/jobs")[0] == 200, name
    for name in (f"some-page.example:{server.port}", "localhost.some-page.example", "127.0.0.1.some-page.example", "some-localhost", ""):
        status, kind, text = _called(server, name)
        assert status == 403 and kind.startswith("text/plain") and f"Open http://localhost:{server.port}/ there" in text, name
        status, _, text = _called(server, name, "/api/jobs")
        assert status == 403 and set(json.loads(text)) == {"error", "hint"}, name


@pytest.mark.parametrize("command, settings", [
    (GUNICORN, {}),
    ([sys.executable, "server/app.py"], {"MERGESE_REQUIRE_AUTH": 1}),
    ([sys.executable, "server/app.py"], {"MERGESE_HOST": "127.0.0.2"}),
], ids=["gunicorn", "with sign-in", "open to others"])
def test_others_call_a_server_by_its_own_name(start, command, settings):
    assert _called(start(command=command, **settings), "mergese.example.edu")[0] == 200


def test_a_port_that_is_taken(start):
    """It said that MergeSE is running, and one line later that it is not."""
    with socket.create_server(("127.0.0.1", 0)) as other:
        port = other.getsockname()[1]
        server = start(wait=False, command=[sys.executable, "server/app.py"], port=port)
        assert server.process.wait(timeout=20) == 1
    assert "is running" not in server.log and "Traceback" not in server.log
    assert f"Port {port} is in use" in server.log and f"MERGESE_PORT={port + 1} python server/app.py" in server.log
