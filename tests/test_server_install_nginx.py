"""deploy/install_nginx.py puts MergeSE behind a real nginx, and leaves alone what an operator has written."""
import http.client
import http.server
import importlib.util
import os
import random
import re
import shutil
import signal
import socket
import ssl
import stat
import subprocess
import sys
import threading

import pytest
from test_server_provision import COMMAND
from test_server_support import ROOT, wait_until

FOLDERS = f"{os.environ.get('PATH', '')}:/usr/sbin:/usr/local/sbin"
NGINX, CERTBOT, OPENSSL = (shutil.which(name, path=FOLDERS) for name in ("nginx", "certbot", "openssl"))
if NGINX is None or OPENSSL is None or sys.platform != "linux":
    pytest.skip("needs Linux, nginx and openssl", allow_module_level=True)
NAME, OTHER = "merge.example.edu", "new.example.edu"
TO_HTTPS = (301, f"https://{NAME}/")
# What deploy/provision.sh of versions 0.2.0 and 2.0.0 wrote, before certbot added https.
OLD = r"""# Per-client-IP rate limiting to blunt request floods.
limit_req_zone  $binary_remote_addr zone=mergese_general:10m rate=10r/s;
limit_req_zone  $binary_remote_addr zone=mergese_jobs:10m    rate=1r/s;
limit_conn_zone $binary_remote_addr zone=mergese_conn:10m;

server {
    listen 80;
    server_name merge.example.edu;

    client_max_body_size 3g;
    proxy_read_timeout   3600s;
    proxy_request_buffering off;

    limit_conn mergese_conn 20;

    # Server-Sent-Events log stream: buffering must be off.
    location ~ ^/api/jobs/[^/]+/stream$ {
        proxy_pass http://127.0.0.1:8765;
        proxy_http_version 1.1;
        proxy_set_header Connection '';
        proxy_buffering off;
        chunked_transfer_encoding on;
        proxy_read_timeout 24h;
        add_header X-Accel-Buffering no;
    }

    # Job-starting and upload endpoints: tighter rate limit.
    location ~ ^/api/(inspect|merge|evaluate|export|uploads|datasets)$ {
        limit_req zone=mergese_jobs burst=5 nodelay;
        proxy_pass http://127.0.0.1:8765;
        proxy_set_header Host              $host;
        proxy_set_header X-Real-IP         $remote_addr;
        proxy_set_header X-Forwarded-For   $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    location / {
        limit_req zone=mergese_general burst=20 nodelay;
        proxy_pass http://127.0.0.1:8765;
        proxy_set_header Host              $host;
        proxy_set_header X-Real-IP         $remote_addr;
        proxy_set_header X-Forwarded-For   $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
"""
PROGRAMS = {
    "nginx": 'exec {nginx} -c "$T/etc/nginx/nginx.conf" -e "$T/log/error.log" "$@"',
    "systemctl": '[ "${!#}" = nginx ] || exit 0\n[ "$1" != show ] || exec cat "$T/nginx.pid"\n'
                 '[ -s "$T/nginx.pid" ] && set -- -s reload || set --\nexec "$T/bin/nginx" "$@"',
    "dpkg-query": 'echo " /etc/nginx/sites-available/default $(md5sum < "$T/example")"',
    # What certbot 2.9.0 does to a file, see test_the_stand_in_does_what_certbot_does
    "certbot": r"""
[ "$CERTBOT" != killed ] || kill -9 $PPID
[ -z "$CERTBOT" ] || exit 1
site="$(readlink -f "$(grep -l "server_name $3;" "$T"/etc/nginx/*/* | head -n 1)")"
if grep -q ssl_certificate "$site"; then sed -i "s,/live/[^/]*/,/live/$3/," "$site"; exit; fi
sed -i '/^    listen 127.*;$/d; $d' "$site"
sed "s/NAME/$3/; s,/etc/,$T/etc/," >> "$site" <<'END'

    listen {https} ssl; # managed by Certbot
    ssl_certificate /etc/letsencrypt/live/NAME/fullchain.pem; # managed by Certbot
    ssl_certificate_key /etc/letsencrypt/live/NAME/privkey.pem; # managed by Certbot
    include /etc/letsencrypt/options-ssl-nginx.conf; # managed by Certbot
    ssl_dhparam /etc/letsencrypt/ssl-dhparams.pem; # managed by Certbot

}


server {
    if ($host = NAME) {
        return 301 https://$host$request_uri;
    } # managed by Certbot


    listen {http};
    server_name NAME;
    return 404; # managed by Certbot


}
END
""",
}


class MergeSE(http.server.BaseHTTPRequestHandler):
    """Stands for the server: whoever gets here gets something."""

    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass


class Machine:
    """A machine made of folders, on which install_nginx.py finds its /etc and a real nginx with ports of its own."""

    def __init__(self, folder):
        self.folder, self.etc = folder, folder / "etc"
        address = "127.{}.{}.{}".format(*random.choices(range(1, 255), k=3))    # for itself, so all ports are free
        self.http, self.https, self.app = (f"{address}:{port}" for port in (8080, 8443, 8765))
        self.site = self.etc / "nginx/sites-available/mergese"
        for name in ("bin", "log", "etc/nginx/conf.d", "etc/nginx/sites-available", "etc/nginx/sites-enabled",
                     f"etc/letsencrypt/live/{NAME}"):
            (folder / name).mkdir(parents=True)
        shutil.copytree(ROOT / "deploy", folder / "deploy", ignore=shutil.ignore_patterns("__pycache__"))
        for path in (folder / "deploy").rglob("*"):
            if path.is_file():
                path.write_text(self.here(path.read_text()))
        for name, text in PROGRAMS.items():
            for word in "nginx", "http", "https":
                text = text.replace(f"{{{word}}}", NGINX if word == "nginx" else getattr(self, word))
            (folder / "bin" / name).write_text(f'#!/bin/bash\necho "{name} $*" >> "$T/calls"\n{text}\n')
            (folder / "bin" / name).chmod(0o755)
        temp = "".join(f"{kind}_temp_path {folder}/{kind}; "
                       for kind in ("client_body", "proxy", "fastcgi", "uwsgi", "scgi"))
        (self.etc / "nginx/nginx.conf").write_text(
            f"pid {folder}/nginx.pid;\nevents {{ worker_connections 100; }}\nhttp {{\n    access_log off; {temp}\n"
            f"    include {self.etc}/nginx/conf.d/*.conf;\n    include {self.etc}/nginx/sites-enabled/*;\n}}\n")
        (folder / "example").write_text(f"server {{ listen {self.http} default_server; return 200 example; }}\n")
        self.env = {"PATH": f"{folder}/bin:/usr/bin:/bin", "T": str(folder)}
        host, port = self.app.split(":")
        self.server = http.server.ThreadingHTTPServer((host, int(port)), MergeSE)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def usual(self, text):
        """Something from this machine with the folders and the ports of a real one."""
        for here, there in ((f"{self.etc}/", "/etc/"), (f"{self.folder}/log", "/var/log/nginx"),
                            (self.app, "127.0.0.1:8765"), (self.http, "80"), (self.https, "443"),
                            (":8080/", "/"), (":8443/", "/")):
            text = text.replace(here, there)
        return text

    def here(self, text):
        """A file or a program for the folders and the ports of this machine."""
        text = self.usual(text)
        for there, here in (("/etc/", f"{self.etc}/"), ("/var/log/nginx", f"{self.folder}/log"),
                            ("127.0.0.1:8765", self.app), ("listen 80;", f"listen {self.http};"),
                            ("listen 443 ", f"listen {self.https} ")):
            text = text.replace(there, here)
        return text

    def certificate(self, *names):
        """What certbot has after it got a certificate for these names."""
        own = self.etc / "letsencrypt"
        (own / "options-ssl-nginx.conf").write_text("ssl_protocols TLSv1.2 TLSv1.3;\n")
        subprocess.run([OPENSSL, "genpkey", "-genparam", "-algorithm", "DH", "-pkeyopt", "group:ffdhe2048", "-out",
                        own / "ssl-dhparams.pem"], check=True, capture_output=True)
        for name in names:
            (own / "live" / name).mkdir(exist_ok=True)
            subprocess.run([OPENSSL, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-subj", f"/CN={name}", "-keyout",
                            own / "live" / name / "privkey.pem", "-out", own / "live" / name / "fullchain.pem"],
                           check=True, capture_output=True)

    def run(self, *options, **more):
        """Run the script. `said` is what people read."""
        (self.folder / "calls").write_text("")
        done = subprocess.run([sys.executable, self.folder / "deploy/install_nginx.py", *options], capture_output=True,
                              text=True, timeout=60, env={**self.env, **more})
        done.said = self.usual(done.stdout + done.stderr)
        done.calls = (self.folder / "calls").read_text().splitlines()
        return done

    def use(self, text, place="sites-available/mergese"):
        """An operator has written this file, and nginx uses it."""
        path = self.etc / "nginx" / place
        path.write_text(self.here(text))
        if path == self.site and not (self.etc / "nginx/sites-enabled/mergese").exists():
            (self.etc / "nginx/sites-enabled/mergese").symlink_to(path)
        subprocess.run([self.folder / "bin/systemctl", "reload-or-restart", "nginx"], env=self.env, check=True)

    def ask(self, path="/", https=False, name=NAME):
        """(status, where nginx sends people) for a visitor."""
        host, port = (self.https if https else self.http).split(":")
        connection = http.client.HTTPConnection(name)
        try:
            connection.sock = socket.create_connection((host, int(port)), 10)
            if https:
                context = ssl.create_default_context()
                context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
                connection.sock = context.wrap_socket(connection.sock, server_hostname=name)
            connection.request("GET", path)
            answer = connection.getresponse()
            return answer.status, answer.getheader("Location")
        except OSError:
            return None
        finally:
            connection.close()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        pid = self.folder / "nginx.pid"
        if pid.exists() and pid.read_text():
            os.kill(int(pid.read_text()), signal.SIGTERM)
            wait_until(lambda: not pid.exists())


@pytest.fixture
def machine(tmp_path):
    machine = Machine(tmp_path)
    yield machine
    machine.stop()


@pytest.fixture
def server(machine):
    """A machine on which this script has set up MergeSE with https."""
    machine.certificate(NAME, OTHER)
    done = machine.run("--domain", NAME)
    assert done.returncode == 0, done.said
    return machine


@pytest.fixture
def old_server(machine):
    """A machine on which deploy/provision.sh of 2.0.0 has set up MergeSE with https."""
    machine.certificate(NAME)
    machine.use(OLD)
    subprocess.run([machine.folder / "bin/certbot", "--nginx", "-d", NAME], env=machine.env, check=True)
    machine.use(machine.site.read_text())
    wait_until(lambda: machine.ask(https=True) == (200, None) and machine.ask() == TO_HTTPS)
    return machine


@pytest.fixture
def script(monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    spec = importlib.util.spec_from_file_location("install_nginx", ROOT / "deploy/install_nginx.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SITE = (ROOT / "deploy/nginx/site.conf").read_text()
SIZE, PAGE = "    client_max_body_size 3g;\n", "    location / {\n"         # two lines of OLD
RULES = "    allow 192.0.2.0/24;\n    deny all;\n"


def replaced(text, old, new):
    assert old in text
    return text.replace(old, new, 1)


def change(path, old, new):
    path.write_text(replaced(path.read_text(), old, new))


def lines(text):
    """The lines of a text without their order and empty ones."""
    return sorted(line.strip() for line in text.splitlines() if line.strip())


def state(machine):
    """All files and links that nginx may read."""
    folder = machine.etc / "nginx"
    return {str(path.relative_to(folder)): os.readlink(path) if path.is_symlink() else path.read_text()
            for path in folder.rglob("*") if path.is_symlink() or path.is_file()}


@pytest.mark.skipif(CERTBOT is None, reason="needs certbot")
@pytest.mark.parametrize("settings, name", [(OLD, NAME), (SITE, NAME), (SITE, OTHER)],
                         ids=["old", "new", "another name"])
def test_the_stand_in_does_what_certbot_does(machine, script, settings, name):
    machine.certificate(NAME, OTHER)
    machine.run()
    control = machine.folder / "nginx-ctl"      # certbot asks for the version, a check of the settings, and a reload
    control.write_text(f'#!/bin/sh\ncase "$*" in *-V*) exec {NGINX} -V ;; esac\n')
    control.chmod(0o755)

    def certbot(name):
        subprocess.run([machine.folder / "bin/certbot", "--nginx", "-d", name], env=machine.env, check=True)
        return machine.site.read_text()
    machine.site.write_text(machine.here(settings.replace("server_name _;", f"server_name {NAME};")))
    if name == OTHER:
        machine.site.write_text(certbot(NAME).replace(f"server_name {NAME}", f"server_name {OTHER}").replace(
            f"$host = {NAME}", f"$host = {OTHER}"))
    before = machine.site.read_text()
    after = certbot(name)
    machine.site.write_text(before.replace(machine.http, "80").replace(machine.https, "443"))
    live = machine.etc / "letsencrypt/live" / name
    done = subprocess.run([
        CERTBOT, "install", "--nginx", "--nginx-server-root", machine.etc / "nginx", "--nginx-ctl", control,
        "--config-dir", machine.etc / "letsencrypt", "--work-dir", machine.folder / "work", "--logs-dir",
        machine.folder / "log", "--cert-path", live / "fullchain.pem", "--fullchain-path", live / "fullchain.pem",
        "--key-path", live / "privkey.pem", "-d", name, "--redirect", "--non-interactive"],
        capture_output=True, text=True)
    if "not appear to be installed" in done.stderr:
        pytest.skip("needs the nginx plugin of certbot")
    assert done.returncode == 0, done.stderr
    assert lines(machine.usual(machine.site.read_text())) == lines(machine.usual(after))
    assert f"live/{name}/fullchain.pem; # managed by Certbot" in after


# ---- a new server ------------------------------------------------------------

def test_a_new_server(machine):
    example = machine.etc / "nginx/sites-enabled/default"
    example.write_text((machine.folder / "example").read_text())
    done = machine.run()
    assert done.returncode == 0 and machine.ask() == (200, None), done.said
    assert machine.site.read_text() == machine.here(SITE) and not example.exists()
    assert os.readlink(machine.etc / "nginx/sites-enabled/mergese") == str(machine.site)
    assert "The address of the page: http://<the address of this machine>/\n" in done.said
    assert "--domain <name> --email" in done.said and "But" not in done.said

    before = state(machine)
    done = machine.run()
    assert done.returncode == 0 and state(machine) == before and done.calls == [], "there is nothing to do"


def test_https(machine):
    done = machine.run("--domain", OTHER)
    assert done.returncode == 2 and "--domain needs --email" in done.said and done.calls == []
    machine.certificate(OTHER)
    done = machine.run("--domain", OTHER.title(), "--email", "me@example.edu")
    assert done.returncode == 0 and f"The address of the page: https://{OTHER}/\n" in done.said, done.said
    assert [line for line in done.calls if "certbot" in line] == [
        f"certbot --nginx -d {OTHER} --non-interactive --agree-tos --redirect --keep-until-expiring -m me@example.edu"]
    wait_until(lambda: machine.ask(https=True, name=OTHER) == (200, None)
               and machine.ask(name=OTHER) == (301, f"https://{OTHER}/"))
    assert " ssl http2; # managed by Certbot\n" in machine.site.read_text()


def test_another_page_on_the_same_machine_stays(machine):
    """Only the example that comes with nginx makes room."""
    other = f"server {{ listen {machine.http} default_server; return 404; }}\n"
    (machine.etc / "nginx/sites-enabled/default").write_text(other)
    done = machine.run()
    assert done.returncode == 0 and "But another page answers there." in done.said and "with --domain" in done.said
    assert (machine.etc / "nginx/sites-enabled/default").read_text() == other
    machine.certificate(NAME)
    done = machine.run("--domain", NAME)
    assert machine.ask(https=True) == (200, None) and "But" not in done.said


def test_a_server_that_does_not_answer_yet(machine):
    machine.server.shutdown()
    machine.server.server_close()
    done = machine.run()
    assert done.returncode == 0 and "But MergeSE does not answer yet." in done.said and machine.ask() == (503, None)


@pytest.mark.parametrize("written", ["https://merge.example.edu", "https://Merge.example.edu/", "merge.example.edu.",
                                     "http://merge.example.edu:80/?x=1", "merge.example.edu/#jobs"])
def test_an_address_copied_from_the_browser(machine, written):
    done = machine.run("--domain", written)
    assert done.returncode == 2 and done.said.endswith(f"Try: --domain {NAME}\n") and done.calls == []


@pytest.mark.parametrize("written", ["localhost", "192.0.2.1", "my server", "https://", "-x.example.edu", "x;y.org"])
def test_not_an_address(machine, written):
    done = machine.run(f"--domain={written}")
    assert done.returncode == 2 and "such as mergese.example.edu" in done.said and done.calls == []


def test_provision(machine):
    """The way from a new machine to https and to a closed server, as docs/DEPLOY.md describes it. Only what installs
    packages, starts containers and sets up the firewall is a stand-in."""
    for name in "id", "nproc", "apt-get", "docker", "ufw", "git", "curl", "sleep":
        (machine.folder / "bin" / name).write_text(COMMAND)
        (machine.folder / "bin" / name).chmod(0o755)
    env = {**machine.env, "ETC": str(machine.etc), "SOURCE": str(machine.folder / "deploy"), "CPUS": "4", "LOCKED": "0",
           "FIREWALL": "inactive", "CONFIG": '{"require_auth":true}'}

    def provision(*options):
        done = subprocess.run(["bash", machine.folder / "deploy/provision.sh", "--dir", machine.folder / "mergese",
                               *options], capture_output=True, text=True, timeout=60, env=env)
        done.said = machine.usual(done.stdout + done.stderr)
        return done
    done = provision()
    assert done.returncode == 0 and "The address of the page: http://" in done.said and machine.ask() == (200, None)
    machine.certificate(NAME)
    done = provision("--domain", NAME)
    assert done.returncode == 0 and f"The address of the page: https://{NAME}/" in done.said, done.said
    assert "server is not new" in done.said and machine.ask(https=True) == (200, None) and machine.ask() == TO_HTTPS
    machine.use(replaced(machine.site.read_text(), "    include /", RULES + "    include /"))
    wait_until(lambda: machine.ask(https=True) == (403, None))
    for options in [], ["--replace-nginx"]:
        done = provision(*options)
        assert done.returncode == 0 and machine.ask(https=True) == (403, None), done.said


# ---- updates -----------------------------------------------------------------

def test_an_update_brings_new_settings_and_leaves_the_operators_file_alone(server):
    """Updates once opened servers that were meant for one network only."""
    change(server.site, "    include", RULES.replace("192.0.2.0/24", "127.0.0.2") + "    include")
    own = server.site.read_text()
    installed, new = server.etc / "nginx/mergese/server.conf", server.folder / "deploy/nginx/server.conf"
    old = installed.read_text()
    new.write_text(new.read_text() + "location = /news { proxy_pass http://mergese; error_page 403 =410 /; }\n")
    done = server.run()
    assert done.returncode == 0 and installed.read_text() == new.read_text(), done.said
    assert server.site.read_text() == own
    assert server.ask(https=True) == (403, None) and server.ask() == TO_HTTPS
    assert "server.conf.before" in done.said and installed.with_name("server.conf.before").read_text() == old
    assert server.run().calls == [], "a second run has nothing to do"


def test_a_file_from_2_0_0_stays_until_the_operator_wants_the_new_one(old_server):
    own = old_server.site.read_text()
    done = old_server.run()
    assert done.returncode == 0 and old_server.site.read_text() == own and old_server.ask(https=True) == (200, None)
    assert "stay as they are: /etc/nginx/sites-available/mergese\n" in done.said and "page stays empty" in done.said
    assert "--replace-nginx" in done.said


def test_from_2_0_0(old_server):
    own = old_server.site.read_text()
    done = old_server.run("--replace-nginx")
    assert done.returncode == 0, done.said
    assert old_server.ask(https=True) == (200, None) and old_server.ask() == TO_HTTPS
    copy = re.search(r"Your old nginx settings are in /etc/nginx/sites-available/(mergese\.\d{4}(-\d\d){2}-\d{6})\.",
                     done.said)
    assert old_server.site.with_name(copy[1]).read_text() == own and "stay as they are" not in done.said
    # It is the same file as on a new server.
    converted = old_server.site.read_text()
    for path in old_server.site, old_server.etc / "nginx/sites-enabled/mergese":
        path.unlink()
    assert old_server.run("--domain", NAME).returncode == 0 and lines(converted) == lines(old_server.site.read_text())


BY_HAND = r"""
upstream mergese_upstream {
    server 127.0.0.1:8765 fail_timeout=0;
}

limit_req_zone  $binary_remote_addr zone=mergese_anon:10m    rate=2r/s;
limit_req_status 429;

server {
    listen 80;
    server_name merge.example.edu;
    return 301 https://$host$request_uri;
}

server {
    listen 443 ssl http2;
    server_name merge.example.edu;

    # certbot manages these
    ssl_certificate     /etc/letsencrypt/live/merge.example.edu/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/merge.example.edu/privkey.pem;

    proxy_read_timeout   3600s;  # long-running merges/evaluations

    location = /api/v1/anon-token {
        client_max_body_size 8k;
        limit_req zone=mergese_anon burst=5 nodelay;
        proxy_pass http://mergese_upstream;
    }

    # Static frontend assets are served from the same upstream; nginx caches them briefly.
    location ~* \.(css|js|svg|ico|woff2?)$ {
        proxy_pass http://mergese_upstream;
        proxy_cache_valid 200 1h;
        add_header Cache-Control "public, max-age=3600";
    }

    location / {
        proxy_pass http://mergese_upstream;
    }
}
"""


def test_a_file_that_was_installed_by_hand(machine):
    """A part of deploy/nginx.conf from 2.0.0, which had other names and a redirect of its own."""
    machine.certificate(NAME)
    machine.use(BY_HAND)
    done = machine.run("--replace-nginx")
    assert done.returncode == 0 and machine.ask(https=True) == (200, None) and machine.ask() == TO_HTTPS, done.said
    text = machine.usual(machine.site.read_text())
    assert "upstream mergese {\n    server 127.0.0.1:8765 fail_timeout=0;\n}" in text
    assert not re.search("mergese_upstream|mergese_anon|proxy_|location", text)
    assert "    # certbot manages these\n    ssl_certificate " in text


# ---- what operators have written ---------------------------------------------

@pytest.mark.parametrize("old, new, status", [
    (SIZE, SIZE + RULES, 403),
    (SIZE, "    include /etc/nginx/campus.conf;\n" + SIZE, 403),
    (SIZE, SIZE[:-1] + RULES.replace("\n", " ") + "\n", 403),
    (SIZE, RULES.replace("\n", " ") + SIZE, 403),
    (SIZE, SIZE + '    auth_basic "For our lab"; auth_basic_user_file /etc/nginx/users;\n', 401),
    (SIZE, SIZE + "    if ($remote_addr != 192.0.2.1) {\n        return 403;\n    }\n", 403),
    (SIZE, SIZE + "    satisfy any;\n    # our network\n" + RULES, 403),
], ids=["rules", "included", "behind", "in front", "password", "if", "satisfy"])
def test_a_closed_server_stays_closed(old_server, old, new, status):
    """With --replace-nginx, everybody could open servers that were meant for some people only."""
    (old_server.etc / "nginx/campus.conf").write_text(RULES)
    old_server.use(replaced(old_server.site.read_text(), old, old_server.here(new)))
    wait_until(lambda: old_server.ask(https=True) == (status, None))
    done = old_server.run("--replace-nginx")
    assert done.returncode == 0 and "Your old nginx settings are in" in done.said, done.said
    assert old_server.ask(https=True) == (status, None) == old_server.ask("/api/jobs/x/download", https=True)
    assert old_server.ask() == TO_HTTPS and "limit_req" not in old_server.site.read_text()


def test_rules_for_a_part_of_the_page_stay(old_server):
    keys = "    location /api/v1/keys {\n" + RULES + "        proxy_pass http://127.0.0.1:8765;\n    }\n\n"
    old_server.use(replaced(old_server.site.read_text(), PAGE, keys + PAGE))
    done = old_server.run("--replace-nginx")
    assert done.returncode == 0 and old_server.ask(https=True) == (200, None), done.said
    assert old_server.ask("/api/v1/keys", https=True) == (403, None)
    assert old_server.here(keys) in old_server.site.read_text()


def test_rules_inside_the_part_that_is_replaced(old_server):
    """The advice was once to put them elsewhere, where they closed the whole server or did nothing."""
    old_server.use(replaced(old_server.site.read_text(), PAGE, PAGE + RULES))
    before = state(old_server)
    done = old_server.run("--replace-nginx")
    assert done.returncode == 1 and "`location /`:\n\n    allow 192.0.2.0/24;\n    deny all;\n\n" in done.said
    assert "directly into the `server` block" in done.said and state(old_server) == before and done.calls == []
    # Now as the message says. Nobody has told nginx about the change.
    change(old_server.site, PAGE + RULES, PAGE)
    change(old_server.site, PAGE, RULES + PAGE)
    done = old_server.run("--replace-nginx")
    assert done.returncode == 0 and old_server.ask(https=True) == (403, None), done.said


@pytest.mark.parametrize("way, status", [
    ("return 301 https://$host$request_uri;", 301), ("return 308 https://$host$request_uri;", 308),
    ("return 302 https://merge.example.edu$request_uri;", 302),
    ("rewrite ^ https://$host$request_uri? permanent;", 301),
    ("location /.well-known/acme-challenge/ { root /var/www/html; }\n"
     "    location / { return 301 https://$host$request_uri; }", 301)], ids=["301", "308", "302", "rewrite", "acme"])
def test_the_way_from_http_to_https_stays(old_server, way, status):
    """Only one form of it was known. With all others, the page could be opened without https after the update."""
    https = old_server.site.read_text().rpartition("server {")[0]
    old_server.use(f"{https}server {{\n    listen 80;\n    server_name {NAME};\n    {way}\n}}\n")
    wait_until(lambda: old_server.ask() == (status, f"https://{NAME}/"))
    done = old_server.run("--replace-nginx")
    assert done.returncode == 0 and old_server.ask(https=True) == (200, None), done.said
    assert old_server.ask() == (status, f"https://{NAME}/") and old_server.here(way) in old_server.site.read_text()


def test_one_block_for_http_and_https(old_server):
    text = old_server.site.read_text()
    text = replaced(text[:text.rindex("server {")], f"    server_name {NAME};\n", f"""    server_name {NAME};
    listen 80;
    if ($scheme = http) {{
        return 301 https://$host$request_uri;
    }}
""")
    old_server.use(text)
    wait_until(lambda: old_server.ask(https=True) == (200, None))
    done = old_server.run("--replace-nginx")
    assert done.returncode == 0, done.said
    assert old_server.ask(https=True) == (200, None) and old_server.ask() == TO_HTTPS


def test_everything_else_in_the_file_stays(old_server):
    own = """    # shown to people who write to us
    location = /imprint { return 200 "MergeSE\\n"; }
    add_header X-Robots-Tag "noindex; nofollow" always;     # not yet
    error_page 404 /imprint;
    access_log /var/log/nginx/lab.log;
    limit_conn lab 500;
    proxy_set_header X-Lab "a # b";
"""
    second = """
server {
    listen 80;
    server_name second.example.edu;
    location / {
        return 204;
    }
}
"""
    zone = "limit_conn_zone $server_name zone=lab:1m;\n"
    old_server.use(zone + replaced(old_server.site.read_text(), PAGE, own + PAGE) + second)
    done = old_server.run("--replace-nginx")
    assert done.returncode == 0, done.said
    assert old_server.ask(https=True) == (200, None) and old_server.ask() == TO_HTTPS
    assert old_server.ask("/imprint", https=True) == (200, None)
    assert old_server.ask(name="second.example.edu") == (204, None)
    text = old_server.site.read_text()
    assert all(line in text for line in old_server.here(zone + own + second).splitlines())


@pytest.mark.parametrize("place", ["sites-enabled/00-merge", "conf.d/merge.conf"])
def test_a_file_with_another_name(machine, place):
    """The advice for these was to copy new settings over them. Then the rules were gone, and there was no old file."""
    machine.use(replaced(OLD, SIZE, SIZE + RULES), place)
    other, own = machine.etc / "nginx" / place, (machine.etc / "nginx" / place).read_text()
    done = machine.run()
    assert done.returncode == 0 and other.read_text() == own and f"stay as they are: /etc/nginx/{place}\n" in done.said
    done = machine.run("--replace-nginx")
    assert done.returncode == 0 and machine.ask() == (403, None) and "limit_req" not in other.read_text(), done.said
    assert not machine.site.exists() and not (machine.etc / "nginx/sites-enabled/mergese").exists()
    copies = machine.site.parent.iterdir()
    assert [path.read_text() for path in copies] == [own], "the copy is where nginx does not read it"


def test_a_link_with_another_name(old_server):
    """A second link to the same file stopped nginx: every limit and every address was there twice."""
    enabled = old_server.etc / "nginx/sites-enabled"
    (enabled / "mergese").rename(enabled / "00-mergese")
    done = old_server.run("--replace-nginx")
    assert done.returncode == 0 and [path.name for path in enabled.iterdir()] == ["00-mergese"], done.said


@pytest.mark.parametrize("name", ["mergese", "lab"])
def test_own_name_for_the_address_of_mergese(machine, name):
    own = f"upstream {name} {{\n    server 127.0.0.1:8765 max_fails=0;\n}}\n"
    machine.use(own + f"server {{\n    listen 80;\n    server_name {NAME};\n"
                f"    location / {{ proxy_pass http://{name}; }}\n}}\n")
    done = machine.run("--replace-nginx")
    assert done.returncode == 0 and machine.ask() == (200, None), done.said
    assert machine.here(own) in machine.site.read_text()


@pytest.mark.parametrize("files, said", [
    ({"sites-available/mergese": replaced(OLD, "    location / {", "    location ^~ / {")},
     "has no `location /` that passes"),
    ({"conf.d/a.conf": OLD, "conf.d/b.conf": "upstream b { server 127.0.0.1:8765; }"},
     "in more than one file: /etc/nginx/conf.d/a.conf, /etc/nginx/conf.d/b.conf."),
], ids=["no page", "two files"])
def test_it_says_when_somebody_has_to_do_it_by_hand(machine, files, said):
    for place, text in files.items():
        machine.use(text, place)
    before = state(machine)
    assert machine.run().returncode == 0
    done = machine.run("--replace-nginx")
    assert done.returncode == 1 and said in done.said and 'under "The settings of nginx"' in done.said
    assert "Nothing has been changed so far." in done.said and machine.ask() == (200, None) and done.calls == []
    assert {name: text for name, text in state(machine).items() if "mergese/" not in name} == before
    assert "\n### By hand\n" in (ROOT / "docs/DEPLOY.md").read_text().partition("\n## The settings of nginx\n")[2]


def test_by_hand(machine):
    """What docs/DEPLOY.md says about files that the script cannot change, step by step."""
    machine.use(replaced(OLD, PAGE, PAGE.replace("/", "^~ /")))
    assert machine.run("--replace-nginx").returncode == 1 and machine.run().returncode == 0
    guide = (ROOT / "docs/DEPLOY.md").read_text().partition("\n### By hand\n")[2]
    text = re.sub(r"^    location .*?^    }\n", "", OLD, flags=re.M | re.S)
    text = re.sub(r"^ *(limit_|gzip|proxy_|client_max_body_size).*\n", "", text, flags=re.M)
    text = replaced(text, "}\n", "    include /etc/nginx/mergese/server.conf;\n}\n")
    top = re.search(r"^   ```nginx\n(.*?)^   ```", guide, re.M | re.S)[1]
    machine.use(replaced(text, "server {", top + "server {"))
    done = machine.run("--replace-nginx")
    assert done.returncode == 0 and done.calls == [] and "stay as they are" not in done.said
    assert machine.ask() == (200, None) and "proxy_pass" not in machine.site.read_text()


def test_new_settings_that_let_in_other_people_are_taken_back(old_server):
    """These rules lose against a part of the new settings that has a `~`. Whatever the reason: a change that opens
    something must not stay."""
    rules = "    location /api/jobs/ {\n" + RULES + "    }\n"
    old_server.use(replaced(old_server.site.read_text(), PAGE, rules + PAGE))
    wait_until(lambda: old_server.ask("/api/jobs/x/download", https=True) == (403, None))
    before = state(old_server)
    done = old_server.run("--replace-nginx")
    assert done.returncode == 1 and "/api/jobs/x/download answers with 200, and before with 403." in done.said
    assert "nginx uses the settings from before again." in done.said and state(old_server) == before
    wait_until(lambda: old_server.ask("/api/jobs/x/download", https=True) == (403, None))


# ---- https for a server that is running --------------------------------------

def test_https_for_own_settings(machine):
    machine.run()
    change(machine.site, "    include", RULES + "    include")
    assert "server_name _;" in machine.site.read_text()
    machine.certificate(NAME)
    done = machine.run("--domain", NAME)
    assert done.returncode == 0 and machine.ask(https=True) == (403, None) and machine.ask() == TO_HTTPS, done.said
    assert RULES in machine.site.read_text() and "server_name _;" not in machine.site.read_text()


def test_another_address(server):
    server.use(f"""{server.site.read_text()}
server {{
    listen 80;
    server_name lab.example.edu;
    return 301 https://{NAME}$request_uri;
}}
""")
    done = server.run("--domain", OTHER)
    assert done.returncode == 0 and NAME not in server.site.read_text(), done.said
    assert server.ask(https=True, name=OTHER) == (200, None)
    assert [server.ask(name=name) for name in (OTHER, "lab.example.edu")] == [(301, f"https://{OTHER}/")] * 2


def test_several_names(server):
    change(server.site, f"server_name {NAME};", f"server_name {NAME} www.{NAME};")
    before = state(server)
    done = server.run("--domain", OTHER)
    assert done.returncode == 1 and f"has these names: {NAME}, www.{NAME}. Write {OTHER} there yourself" in done.said
    assert state(server) == before and done.calls == []
    assert server.run("--domain", f"www.{NAME}", "--email", "me@example.edu", "--check").returncode == 0


# ---- when something goes wrong -----------------------------------------------

SLOW_START = '''
import subprocess, time
start = subprocess.Popen.__init__
def slowly(self, command, *more, **options):
    start(self, command, *more, **options)
    time.sleep(command[0] == "certbot")
subprocess.Popen.__init__ = slowly
'''


@pytest.mark.parametrize("trouble, said", [
    ("certbot", f"no certificate for {OTHER}, see above. Does its DNS record point to this machine?"),
    ("nginx", "nginx does not accept the new settings"), ("stopped", "This script was stopped."),
    ("stopped at once", "This script was stopped."),
    ("port", "nginx goes on with its old settings")])
def test_the_old_settings_come_back(server, trouble, said):
    before = state(server)
    program = server.folder / "bin/certbot"
    if trouble == "nginx":
        change(server.folder / "deploy/nginx/server.conf", "gzip on;", "gzip perhaps;")
    elif "stopped" in trouble:          # the connection breaks off. Both programs hear it, and certbot ends a bit later
        change(program, "[ -z", """trap 'sleep 1; echo "certbot ends" >> "$T/calls"; exit 1' HUP; kill -HUP $PPID $$\n[ -z""")
    elif trouble == "port":             # another program has it, and systemctl does not say that nginx cannot get it
        change(program, "[ -z", f'exec sed -i s/{server.https}/{server.app}/ "$T/etc/nginx/sites-available/mergese"\n'
                                "[ -z")
    if trouble == "stopped at once":    # even before the script knows that certbot has started, as on a busy computer
        (server.folder / "sitecustomize.py").write_text(SLOW_START)
    done = server.run("--domain", OTHER, "--email", "me@example.edu", CERTBOT="fails" * (trouble == "certbot"),
                      PYTHONPATH=str(server.folder))
    assert done.returncode == 1 and said in done.said and "uses the settings from before again" in done.said, done.said
    assert state(server) == before
    if "stopped" in trouble:
        assert done.calls.index("certbot ends") < max(n for n, line in enumerate(done.calls) if line == "nginx -t")
    wait_until(lambda: server.ask(https=True) == (200, None) and server.ask() == TO_HTTPS)


def test_a_run_that_was_cut_off(server):
    """The machine went down in the middle. The next run starts from the good settings."""
    before = state(server)
    done = server.run("--domain", OTHER, "--email", "me@example.edu", CERTBOT="killed")
    assert done.returncode == -9 and state(server) != before
    done = server.run()
    assert done.returncode == 0 and "uses the settings from before again" in done.said and state(server) == before
    wait_until(lambda: server.ask(https=True) == (200, None) and server.ask() == TO_HTTPS)


def test_a_new_server_without_a_certificate(machine):
    done = machine.run("--domain", NAME, "--email", "me@example.edu", CERTBOT="fails")
    assert done.returncode == 1 and "Does its DNS record point to this machine?" in done.said
    wait_until(lambda: machine.ask() == (200, None))


def test_a_new_server_with_an_nginx_that_refuses(machine):
    """The file must not stay: nginx could not start any more, also not for other pages."""
    example = machine.etc / "nginx/sites-enabled/default"
    example.symlink_to(machine.folder / "example")
    before = state(machine)
    change(machine.folder / "deploy/nginx/limits.conf", "rate=30r/s", "rate=perhaps")
    done = machine.run()
    assert done.returncode == 1 and "nginx does not accept the new settings" in done.said and "perhaps" in done.said
    assert state(machine) == before


def test_a_mistake_that_was_there_before(server):
    """Whose fault it is has to be clear. And a mistake elsewhere is no reason to stop if nothing has to change."""
    (server.etc / "nginx/conf.d/other.conf").write_text("nonsense;\n")
    before = state(server)
    assert server.run().returncode == 0
    change(server.folder / "deploy/nginx/server.conf", "gzip_min_length 1000;", "gzip_min_length 500;")
    done = server.run()
    assert done.returncode == 1 and 'unknown directive "nonsense"' in done.said and state(server) == before
    assert "nginx does not work with the settings that it has now" in done.said


def test_check_changes_nothing(old_server):
    before = state(old_server)
    for options in [], ["--replace-nginx"], ["--domain", OTHER, "--email", "me@example.edu"]:
        done = old_server.run("--check", *options)
        assert done.returncode == 0 and done.said == "" and done.calls == [] and state(old_server) == before


@pytest.mark.parametrize("missing, options", [("nginx", []), ("certbot", ["--domain", NAME])])
def test_it_says_which_program_is_missing(machine, missing, options):
    (machine.folder / "bin" / missing).unlink()
    programs = machine.folder / "programs"
    programs.mkdir()
    for name in "bash", "sed", "md5sum":
        (programs / name).symlink_to(shutil.which(name))
    done = machine.run(*options, PATH=f"{machine.folder}/bin:{programs}")
    assert done.returncode == 1 and not machine.site.exists()
    assert f"{missing} is not installed. Run this first: sudo apt-get install -y {missing}" in done.said


def test_another_kind_of_nginx(machine):
    """The packages from nginx.org have no such folder."""
    shutil.rmtree(machine.etc / "nginx/sites-enabled")
    done = machine.run()
    assert done.returncode == 1 and "nginx as Ubuntu and Debian install it" in done.said and not machine.site.exists()


def test_the_file_keeps_its_owner_and_who_may_read_it(old_server):
    old_server.site.chmod(0o640)
    assert old_server.run("--replace-nginx").returncode == 0
    assert {path.name[:8]: stat.S_IMODE(path.stat().st_mode) for path in old_server.site.parent.iterdir()} == {
        "mergese": 0o640, "mergese.": 0o640}


# ---- how the script reads settings -------------------------------------------

def test_the_language_of_nginx(script):
    found = script.statements(r"""
        # a; { comment }
        a  1 "x; y {" ' # ' ;b{c ${d}e;}   # f;
        location ~ ^/x[0-9]\{2\}/(a|b#c)$ { g h#i; }
    """)
    assert [(one.text, one.inner is None) for one in found] == [
        ("a 1 \"x; y {\" ' # '", True), ("b", False), ("c ${d}e", True), (r"location ~ ^/x[0-9]\{2\}/(a|b#c)$", False),
        ("g h#i", True)]


@pytest.mark.parametrize("listen, door", [
    ("80", ("127.0.0.1", 80)), ("443 ssl http2", ("127.0.0.1", 443)), ("[::]:443 ssl ipv6only=on", ("::1", 443)),
    ("192.0.2.1", ("192.0.2.1", 80)), ("*:8080 default_server", ("127.0.0.1", 8080)),
    ("[2001:db8::1]:80", ("2001:db8::1", 80)), ("0.0.0.0:81", ("127.0.0.1", 81)), ("localhost:82", ("localhost", 82))])
def test_where_visitors_come_in(script, listen, door):
    blocks = script.statements(f"server {{ listen {listen}; server_name *.example.edu {NAME}; }}")[:1]
    assert script.doors(blocks) == [("ssl" in listen, NAME, *door)]


def test_every_part_of_the_settings_is_compared(script):
    """Otherwise, a part of the server could be open after an update without anybody noticing."""
    kinds = [one.text for one in script.statements((ROOT / "deploy/nginx/server.conf").read_text())
             if one.text.startswith("location ") and "@" not in one.text]
    met = set()
    for place in script.PLACES:
        exact = [kind for kind in kinds if kind == f"location = {place}"]
        pattern = [kind for kind in kinds if "~" in kind and re.search(kind.split()[2], place)]
        prefix = sorted((kind for kind in kinds if "~" not in kind and place.startswith(kind.split()[1])), key=len)
        met.add((exact + pattern + prefix[::-1])[0])
    assert met == set(kinds) and len(kinds) > 5


def test_what_older_versions_set_is_not_there_twice(script):
    """nginx refuses most settings that are there twice in one block."""
    own = [one.text for one in script.block(script.TOKEN.finditer((ROOT / "deploy/nginx/server.conf").read_text()))[0]
           if one.inner is None]
    assert len(own) > 10
    assert {text.split()[0] for text in own if not script.REPLACED.fullmatch(text)} == {"access_log", "error_page"}
