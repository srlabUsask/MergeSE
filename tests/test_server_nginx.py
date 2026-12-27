"""The files in deploy/nginx, as they are, in a real nginx in front of a real server. Only ports and folders differ."""
import collections
import gzip
import http.client
import os
import re
import shutil
import socket
import ssl
import subprocess
import threading
import time

import pytest

from test_server_gunicorn import slow_job
from test_server_support import ROOT, ask, form, free_port, model_files, wait_until, zipped

NGINX = shutil.which("nginx", path=f"{os.environ.get('PATH', '')}:/usr/sbin:/usr/local/sbin")
if NGINX is None:
    pytest.skip("needs nginx", allow_module_level=True)
FILES = {name: (ROOT / "deploy/nginx" / name).read_text() for name in ("limits.conf", "server.conf", "site.conf")}


class Site:
    """What visitors reach: nginx, with `server` behind it. `settings` are those of the operator, and `more` is for
    other files that nginx reads."""

    def __init__(self, folder, server, settings=FILES["site.conf"], more=""):
        self.folder, self.server, self.port = folder, server, free_port()
        folder.mkdir()
        for name, text in {**FILES, "site.conf": settings}.items():
            for old, new in (("listen 80;", f"listen 127.0.0.1:{self.port};"), ("/etc/nginx/mergese", str(folder)),
                             ("127.0.0.1:8765", f"127.0.0.1:{server.port}"), ("/var/log/nginx", str(folder))):
                text = text.replace(old, new)
            (folder / name).write_text(text)
        temp = "".join(f"{kind}_temp_path {folder}/{kind};" for kind in ("client_body", "proxy", "fastcgi", "uwsgi", "scgi"))
        (folder / "nginx.conf").write_text(
            f"daemon off; pid {folder}/pid; error_log {folder}/error.log;\nevents {{ worker_connections 768; }}\n"
            f"http {{ access_log off; {temp}\n{more}\ninclude {folder}/site.conf;\n}}\n")
        with open(folder / "out", "wb") as out:
            self.process = subprocess.Popen([NGINX, "-c", str(folder / "nginx.conf"), "-e", str(folder / "error.log")],
                                            stdout=out, stderr=out)

    def connect(self, timeout=20):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)

    def ask(self, method, path, body=None, token=None):
        connection = self.connect()
        try:
            return ask(connection, method, path, body, token)
        finally:
            connection.close()

    def is_up(self):
        assert self.process.poll() is None, (self.folder / "out").read_text()
        try:
            return self.ask("GET", "/api/health")[0] < 500
        except OSError:
            return False


@pytest.fixture
def site(start, tmp_path):
    sites = []

    def run(nginx=None, **settings):
        sites.append(Site(tmp_path / f"nginx{len(sites)}", start(**settings), **nginx or {}))
        wait_until(sites[-1].is_up)
        return sites[-1]
    yield run
    for one in sites:
        one.process.terminate()
        one.process.wait(timeout=20)


def at_the_same_time(jobs):
    threads = [threading.Thread(target=job) for job in jobs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def test_a_class_behind_one_address(site):
    """Thirty people open the page at the same moment, then watch their jobs. With the old limits, most of them got
    a page without scripts, and a page with an open job soon ran into the limit too."""
    site = site(MERGESE_REQUIRE_AUTH=1)
    files = [f"/{p.relative_to(ROOT / 'frontend').as_posix()}" for p in (ROOT / "frontend").rglob("*") if p.is_file()]
    page = ["/"] + [files[n % len(files)] for n in range(24)]
    answers = collections.Counter()

    def visit():
        status, _, body = site.ask("POST", "/api/v1/anon-token", {})
        answers[status] += 1
        token = body["token"]
        api = ["/api/v1/config", "/api/tasks", "/api/presets", "/api/library", "/api/jobs", "/api/v1/limits", "/api/health"]
        todo = collections.deque(page + api)

        def one_connection():       # a browser opens six of them
            connection = site.connect()
            while todo:
                try:
                    path = todo.popleft()
                except IndexError:
                    break
                answers[ask(connection, "GET", path, token=token)[0]] += 1
            connection.close()
        at_the_same_time([one_connection] * 6)
        for _ in range(4):          # the page asks for news every 2.5 seconds
            time.sleep(2.5)
            answers[site.ask("GET", "/api/jobs", token=token)[0]] += 1

    at_the_same_time([visit] * 30)
    assert answers == {200: 30 * (1 + 25 + 7 + 4)}


def test_too_many_requests(site):
    site = site()
    answers = []

    def many():
        connection = site.connect()
        for _ in range(60):
            answers.append(ask(connection, "GET", "/api/health"))
        connection.close()
    at_the_same_time([many] * 8)
    refused = [a for a in answers if a[0] != 200]
    assert 100 < len(refused) < 200
    status, headers, body = refused[0]
    assert status == 429 and int(headers["Retry-After"]) > 0 and "Too many requests" in body["error"]
    # The page itself is still served, and starting jobs has a limit of its own.
    assert site.ask("GET", "/")[0] == 200
    started = [site.ask("POST", "/api/merge", {"models": 3})[0] for _ in range(30)]
    assert started[:20] == [400] * 20 and started[-1] == 429


def test_files_and_requests_of_all_sizes(site):
    site = site(MERGESE_MAX_UPLOAD_BYTES=5 * 10 ** 6)
    # Larger than the 1 MB that nginx accepts by default.
    big = zipped({**model_files(num_labels=2), "tokenizer.json": b'{"x": "' + os.urandom(1_500_000).hex().encode() + b'"}'})
    status, _, answer = site.ask("POST", "/api/uploads", form("big.zip", big))
    assert status == 200 and answer["size"] > 3 * 10 ** 6
    model = answer["ref"]
    # Too large: one answer comes from the server, the other from nginx. Both can be read by the page.
    status, headers, answer = site.ask("POST", "/api/uploads", form("huge.zip", bytes(30 * 10 ** 6)))
    assert status == 413 and "The limit is" in answer["error"], answer
    status, headers, answer = site.ask("POST", "/api/merge", {"name": "x" * 2 * 10 ** 6})
    assert status == 413 and "too large" in answer["error"]
    job = site.ask("POST", "/api/export", {"model": model})[2]["job_id"]
    wait_until(lambda: site.server.job(job)["status"] == "done")
    url = site.ask("POST", f"/api/jobs/{job}/download-ticket")[2]["url"]
    status, headers, content = site.ask("GET", url)
    assert status == 200 and content[:2] == b"PK" and len(content) == int(headers["Content-Length"])
    log = site.folder / "mergese.log"
    wait_until(lambda: f'"GET /api/jobs/{job}/download HTTP/1.1" 200' in log.read_text())       # written after the answer
    assert url.partition("ticket=")[2] not in log.read_text()


def test_live_log_arrives_line_by_line(site):
    site = site()
    job, _ = slow_job(site.server)
    connection = site.connect()
    started = time.monotonic()
    connection.request("GET", f"/api/jobs/{job}/stream")
    answer = connection.getresponse()
    assert answer.status == 200
    seen = b""
    while b"Working" not in seen:       # the job goes on for a minute after this line
        seen += answer.readline()
    assert time.monotonic() - started < 5
    connection.close()


def test_caching_and_compression(site):
    site = site()
    connection = site.connect()

    def get(path, **headers):
        connection.request("GET", path, headers={k.replace("_", "-"): v for k, v in headers.items()})
        answer = connection.getresponse()
        return answer, answer.read()
    style = next(p for p in (ROOT / "frontend").rglob("*.css"))
    path = f"/{style.relative_to(ROOT / 'frontend').as_posix()}"
    answer, content = get(path, Accept_Encoding="gzip")
    assert answer.headers["Content-Encoding"] == "gzip" and gzip.decompress(content) == style.read_bytes()
    assert answer.headers["Cache-Control"] == "no-cache" and len(answer.headers.get_all("Cache-Control")) == 1
    assert "default-src 'self'" in answer.headers["Content-Security-Policy"]
    again, content = get(path, Accept_Encoding="gzip", If_None_Match=answer.headers["ETag"])
    assert again.status == 304 and content == b""
    answer, content = get("/api/tasks", Accept_Encoding="gzip")
    assert answer.headers["Cache-Control"] == "no-store" and answer.headers["Content-Type"] == "application/json"


def test_while_the_server_is_away(site):
    site = site()
    site.server.stop()
    status, headers, answer = site.ask("GET", "/api/jobs")
    assert status == 503 and int(headers["Retry-After"]) > 0 and "not running" in answer["error"]
    status, headers, answer = site.ask("GET", "/")
    assert status == 503 and headers["Content-Type"] == "text/html" and b"Reload this page" in answer


def test_tokens_and_download_tickets_stay_out_of_the_logs(site):
    """nginx writes whole addresses into its error log, when it refuses a request and while the server restarts."""
    site, secret = site(), "a-long-secret"
    live_log, download = f"/api/jobs/x/stream?token={secret}", f"/api/jobs/x/download?ticket={secret}"
    answers = []

    def many():
        connection = site.connect()
        answers.extend(ask(connection, "GET", path)[0] for path in [live_log, download] * 30)
        connection.close()
    at_the_same_time([many] * 8)
    site.server.stop()
    assert 429 in answers and [site.ask("GET", path)[0] for path in (live_log, download, "/api/jobs?x=1")] == [503] * 3
    logs = {path.name: path.read_text() for path in site.folder.glob("*.log")}
    assert '"GET /api/jobs/x/stream HTTP/1.1" 503' in logs["mergese.log"] and "/api/jobs?x=1" in logs["error.log"]
    assert [name for name, text in logs.items() if secret in text] == []


# ---- what docs/DEPLOY.md tells people to do ----------------------------------

def recipe(words):
    """The settings for nginx in the guide that contain these words."""
    found = re.findall(r"^```nginx\n(.*?)^```", (ROOT / "docs/DEPLOY.md").read_text(), re.M | re.S)
    return next(text for text in found if words in text)


@pytest.mark.parametrize("header", ["X-Forwarded-For", "CF-Connecting-IP"])
def test_visitors_behind_another_proxy_have_limits_of_their_own(site, header):
    settings = recipe("set_real_ip_from").replace("10.0.0.5", "127.0.0.1").replace("X-Forwarded-For", header)
    site = site(nginx={"more": settings})

    def ask_from(address, times):
        connection, answers = site.connect(), []
        for _ in range(times):
            connection.request("GET", "/api/health", headers={header: address})
            answer = connection.getresponse()
            answers.append((answer.read(), answer.status)[1])
        connection.close()
        return answers
    many = []
    at_the_same_time([lambda: many.extend(ask_from("203.0.113.1", 60))] * 8)
    assert 429 in many
    assert ask_from("203.0.113.2", 5) == [200] * 5


def with_https(site, folder, settings, name, *changes):
    """Run these settings with a certificate that is made for this test, and see that visitors get to https."""
    if shutil.which("openssl") is None:
        pytest.skip("needs openssl")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", f"/CN={name}",
                    "-addext", f"subjectAltName=DNS:{name}", "-keyout", folder / "mergese.key",
                    "-out", folder / "mergese.pem"], check=True, capture_output=True)
    port = free_port()
    for old, new in (("listen 443 ssl", f"listen 127.0.0.1:{port} ssl"), *changes):
        assert old in settings
        settings = settings.replace(old, new)
    site = site(nginx={"settings": settings})
    connection = site.connect()
    connection.request("GET", "/x?y=1", headers={"Host": name})
    answer = connection.getresponse()
    assert (answer.status, answer.headers["Location"]) == (301, f"https://{name}/x?y=1")
    connection.close()

    trust = ssl.create_default_context(cafile=str(folder / "mergese.pem"))
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    connection.sock = trust.wrap_socket(socket.create_connection(("127.0.0.1", port), 20), server_hostname=name)
    status, headers, answer = ask(connection, "GET", "/api/health")
    assert status == 200 and answer["ok"]
    connection.close()


def test_a_certificate_of_ones_own(site, tmp_path):
    settings, address = FILES["site.conf"], "    listen 80;\n    server_name _;\n"
    assert address in settings
    with_https(site, tmp_path, settings.replace(address, recipe("ssl_certificate_key")) + recipe("return 301"),
               "mergese.example.edu", ("/etc/ssl/certs", str(tmp_path)), ("/etc/ssl/private", str(tmp_path)))


@pytest.mark.parametrize("network, status", [("192.0.2.0/24", 403), ("127.0.0.0/8", 200)])
def test_only_one_network_gets_in(site, network, status):
    rules, include = recipe("deny  all;"), "    include /etc/nginx/mergese/server.conf;\n"
    assert "allow 192.0.2.0/24;" in rules and rules.endswith(include) and include in FILES["site.conf"]
    site = site(nginx={"settings": FILES["site.conf"].replace(include, rules.replace("192.0.2.0/24", network))})
    assert [site.ask("GET", path)[0] for path in ("/", "/api/health", "/api/v1/config")] == [status] * 3
