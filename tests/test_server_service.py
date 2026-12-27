"""deploy/install_service.py: MergeSE as a service without Docker, and the way to it from version 2.0.0."""
import getpass
import http.server
import importlib.util
import itertools
import os
import re
import shutil
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path

import pytest
from test_server_support import load_server

ROOT = Path(__file__).resolve().parents[1]
# deploy/mergese.service of versions 0.2.0 and 2.0.0. Operators were told to write their settings into it.
OLD_SERVICE = r"""# /etc/systemd/system/mergese.service
[Unit]
Description=MergeSE web service
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=mergese
Group=mergese
WorkingDirectory=/opt/mergese

Environment="PYTHONUNBUFFERED=1"
Environment="MERGESE_HOST=127.0.0.1"
Environment="MERGESE_PORT=8765"
Environment="MERGESE_MAX_CONCURRENT=2"
Environment="MERGESE_CHECKPOINTS=/opt/mergese/checkpoints"
Environment="HF_HOME=/opt/mergese/.cache/huggingface"
# Security (see docs/SECURITY.md). Uncomment for a public deployment:
# Environment="MERGESE_REQUIRE_AUTH=1"
# Environment="MERGESE_ADMIN_TOKEN=change-me-to-a-long-random-secret"

ExecStart=/opt/mergese/.venv/bin/gunicorn \
    -w 2 -k gthread --threads 8 -t 0 \
    -b 127.0.0.1:8765 server.app:app

Restart=on-failure
RestartSec=4

# Hardening
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=full
ProtectHome=read-only
ReadWritePaths=/opt/mergese/artifacts /opt/mergese/uploads

[Install]
WantedBy=multi-user.target
"""
SIGN_IN = '# Environment="MERGESE_REQUIRE_AUTH=1"\n'
COMMAND = r"""#!/bin/bash
echo "$(basename "$0") $*" >> "$ETC/calls"
count() { cat "$ETC/restarts" 2>/dev/null || echo 0; }
case "$(basename "$0") $*" in
    *FragmentPath*) [ ! -f "$ETC/mergese.service" ] || echo "$ETC/mergese.service" ;;
    *DropInPaths*) [ ! -f "$ETC/override.conf" ] || echo "$ETC/override.conf" ;;
    *EnvironmentFiles*) cat "$ETC"/{mergese.service,override.conf} 2>/dev/null \
        | sed -nE 's/^EnvironmentFile=-?(.*)/\1 (ignore_errors=no)/p' ;;
    # If a server is stopped while systemd waits to start it again, systemd still knows later how often it did that.
    "systemctl restart mergese") [ -z "$FAILS" ] || echo $(($(count) + 1)) > "$ETC/restarts" ;;
    *NRestarts*) printf 'ActiveState=active\nNRestarts=%d\n' "$(count)" ;;
    *SubState*) [ -z "$FAILS" ] && echo running || echo auto-restart ;;
    *MainPID*) echo 4711 ;;
    "ss "*) echo "u_str LISTEN 0 4096 /run/other.sock 4711 * 0 users:((\"other\",pid=1,fd=4))"
        echo "tcp LISTEN 0 2048 $ADDRESS 0.0.0.0:* users:((\"gunicorn\",pid=4712,fd=5),(\"gunicorn\",pid=4711,fd=5))" ;;
    *--unit=mergese*) echo "$LOG" ;;
esac
"""


class MergeSE(http.server.BaseHTTPRequestHandler):
    """Stands for the server, which says whether sign-in is on."""

    def do_GET(self):
        self.send_response(200 if self.path == "/api/v1/config" else 404)
        self.end_headers()
        self.wfile.write(self.server.says)

    def address_string(self):
        return "somebody"           # a Unix socket has no address

    def log_message(self, *args):
        pass


@pytest.fixture
def web():
    """A server that runs. `says` is its answer."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MergeSE)
    server.says = b'{"require_auth": true}'
    server.address = f"127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def machine(tmp_path, monkeypatch, web):
    """A machine with MergeSE in a folder of its own, and a systemd that only writes down what it is asked."""
    umask = os.umask(0o022)         # as root has it on most machines: others may read new files
    folder, etc, programs = tmp_path / "opt/mergese", tmp_path / "etc", tmp_path / "bin"
    shutil.copytree(ROOT / "deploy", folder / "deploy")
    for path in folder / ".venv/bin", etc, programs:
        path.mkdir(parents=True)
    (folder / ".venv/bin/gunicorn").touch()
    for name in "systemctl", "journalctl", "ss":
        (programs / name).write_text(COMMAND)
        (programs / name).chmod(0o755)
    for name, value in {"PATH": f"{programs}:/usr/bin:/bin", "ETC": str(etc), "LOG": "Starting", "FAILS": "",
                        "ADDRESS": web.address}.items():
        monkeypatch.setenv(name, value)
    spec = importlib.util.spec_from_file_location("install_service", folder / "deploy/install_service.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    unit, env = etc / "mergese.service", etc / "mergese.env"
    monkeypatch.setattr(script, "UNIT", unit)
    monkeypatch.setattr(script, "SETTINGS", env)
    clock = itertools.count(1700000000, 10)
    monkeypatch.setattr(script, "time", types.SimpleNamespace(time=lambda: next(clock), sleep=lambda seconds: None))
    group = {"mergese": "mergese", "anna": "lab"}
    monkeypatch.setattr(script.pwd, "getpwnam", lambda name: types.SimpleNamespace(pw_gid=group[name]))
    monkeypatch.setattr(script.grp, "getgrgid", lambda gid: types.SimpleNamespace(gr_name=gid))
    monkeypatch.setattr(script.sys, "argv", ["install_service.py"])

    def run(old=None):
        """Install over this service file and return the one that is there afterwards."""
        if old is not None:
            unit.write_text(old.replace("/opt/mergese", str(folder)))
        (etc / "calls").write_text("")
        script.main()
        return unit.read_text()

    def set_by_the_operator():
        return [line for line in env.read_text().splitlines() if not line.startswith("#")]

    new = (ROOT / "deploy/mergese.service").read_text().replace("/opt/mergese", str(folder))
    yield types.SimpleNamespace(run=run, folder=folder, etc=etc, unit=unit, env=env, new=new, script=script, web=web,
                                settings=set_by_the_operator, calls=lambda: (etc / "calls").read_text())
    os.umask(umask)


def test_a_new_server(machine, capsys):
    assert machine.run() == machine.new and "Environment=MERGESE_REQUIRE_AUTH=1" in machine.new
    assert machine.settings() == [] and stat.S_IMODE(machine.env.stat().st_mode) == 0o600
    assert "docs/WEB.md" in machine.env.read_text(), "the file says what belongs in it"
    calls = [line for line in machine.calls().splitlines() if line.startswith("systemctl") and "show" not in line]
    assert calls == ["systemctl daemon-reload", "systemctl enable mergese", "systemctl restart mergese"]
    out = capsys.readouterr().out
    assert f"MergeSE is running on {machine.web.address}. Sign-in is on.\n" in out
    assert "was off" not in out and "past nginx" not in out


@pytest.mark.parametrize("written, moved", [
    ('Environment="MERGESE_REQUIRE_AUTH=1"\nEnvironment="MERGESE_ADMIN_TOKEN=a-long-secret"\n',
     ["MERGESE_ADMIN_TOKEN=a-long-secret"]),
    ("Environment=MERGESE_REQUIRE_AUTH=1\n Environment = MERGESE_ADMIN_TOKEN=a-long-secret\n",
     ["MERGESE_ADMIN_TOKEN=a-long-secret"]),
    ("Environment=MERGESE_REQUIRE_AUTH=1 'MERGESE_TRUSTED_PROXIES=10.0.0.1 10.0.0.2' HF_TOKEN=\"a-long-secret=y$z\"\n",
     ["MERGESE_TRUSTED_PROXIES=10.0.0.1 10.0.0.2", "HF_TOKEN=a-long-secret=y$z"]),
    ('Environment="MERGESE_REQUIRE_AUTH=1" \\\n# few\n    "MERGESE_MAX_QUEUE=4"\n; Environment=MERGESE_THREADS=6\n',
     ["MERGESE_MAX_QUEUE=4"]),
    ("Environment=MERGESE_MAX_QUEUE=1\nEnvironment=\nEnvironment=MERGESE_REQUIRE_AUTH=1\n", []),
    ("Environment=MERGESE_REQUIRE_AUTH=0\n", ["MERGESE_REQUIRE_AUTH=0"]),       # their decision
], ids=["quotes", "no quotes", "one line", "two lines", "taken back", "off on purpose"])
def test_settings_move_out_of_the_old_service_file(machine, capsys, written, moved):
    """An update put the new file in its place, and nobody missed the settings: sign-in was off, and everybody could
    see and delete everybody's files."""
    assert machine.run(OLD_SERVICE.replace(SIGN_IN, written)) == machine.new
    assert "\nEnvironment=MERGESE_REQUIRE_AUTH=1\n" in machine.new and machine.settings() == moved
    assert "enable" not in machine.calls(), "whether it starts with the machine is up to the operator"
    out = capsys.readouterr().out
    assert "a-long-secret" not in out and "was off" not in out
    kept = machine.etc / "mergese.service.before"
    assert written in kept.read_text() and stat.S_IMODE(kept.stat().st_mode) == 0o600

    assert machine.run() == machine.new and machine.settings() == moved, "a second run changes nothing"
    assert written in kept.read_text()


def test_settings_made_with_systemctl_edit_stay_there(machine, capsys):
    """/etc/mergese.env wins over them. If they were copied there, later changes with `systemctl edit` did nothing."""
    edit = machine.etc / "override.conf"
    edit.write_text('[Service]\nEnvironment="MERGESE_REQUIRE_AUTH=1" MERGESE_MAX_QUEUE=9\nEnvironment=HF_HOME=/hf/%N\n')
    machine.run(OLD_SERVICE.replace(SIGN_IN, "Environment=MERGESE_MAX_QUEUE=4 MERGESE_THREADS=6\n"))
    assert machine.settings() == ["MERGESE_THREADS=6"] and "was off" not in capsys.readouterr().out


def test_settings_in_a_file_that_systemctl_edit_names(machine, capsys):
    """The script said that sign-in was off before, although it was on."""
    (machine.etc / "mine.env").write_text("MERGESE_REQUIRE_AUTH=1\n")
    (machine.etc / "secret.env").write_text("MERGESE_ADMIN_TOKEN=a-long-secret\n")
    (machine.etc / "override.conf").write_text("[Service]\n" + "".join(
        f"EnvironmentFile={machine.etc}/{name}\n" for name in ("mine.env", "missing.env", "sec*.env")))
    machine.run(OLD_SERVICE.replace(SIGN_IN, "Environment=MERGESE_ADMIN_TOKEN=old MERGESE_THREADS=6\n"))
    assert machine.settings() == ["MERGESE_THREADS=6"] and "was off" not in capsys.readouterr().out


def test_a_server_that_was_open_gets_sign_in(machine, capsys):
    assert machine.run(OLD_SERVICE) == machine.new
    assert machine.settings() == []
    out = capsys.readouterr().out
    assert "Sign-in was off before" in out and "MERGESE_REQUIRE_AUTH=0" in out


def test_what_is_in_the_settings_file_stays(machine):
    machine.env.write_text("MERGESE_REQUIRE_AUTH=1\n# mine\nMERGESE_MAX_QUEUE = 3")
    machine.env.chmod(0o644)
    machine.run(OLD_SERVICE.replace(SIGN_IN, "Environment=MERGESE_MAX_QUEUE=4 MERGESE_THREADS=6\n"))
    assert machine.env.read_text() == "MERGESE_REQUIRE_AUTH=1\n# mine\nMERGESE_MAX_QUEUE = 3\nMERGESE_THREADS=6\n"
    assert stat.S_IMODE(machine.env.stat().st_mode) == 0o600


@pytest.mark.parametrize("command, settings", [
    ("gunicorn -c deploy/gunicorn.conf.py server.app:app", []),
    ("gunicorn -w 1 -k gthread --threads 16 -t 0 -b 0.0.0.0:9000 server.app:app", ["MERGESE_BIND=0.0.0.0:9000"]),
])
def test_the_address_stays(machine, command, settings):
    """MERGESE_HOST in the old file did nothing: gunicorn had its address in its command. Now the setting counts, and
    what somebody once wrote there would open a server that only nginx could reach."""
    old = OLD_SERVICE.replace("MERGESE_HOST=127.0.0.1", "MERGESE_HOST=0.0.0.0")
    before, _, after = old.partition("ExecStart=/opt/mergese/.venv/bin/")
    machine.run(f"{before}ExecStart=/opt/mergese/.venv/bin/{command}\n{after[after.index('Restart='):]}")
    assert machine.settings() == settings


@pytest.mark.parametrize("line, settings", [
    ("MERGESE_HOST=0.0.0.0", ["MERGESE_BIND=127.0.0.1:8765"]), ("MERGESE_PORT=80", ["MERGESE_BIND=127.0.0.1:8765"]),
    ("MERGESE_THREADS=6", [])])
@pytest.mark.parametrize("named", [False, True], ids=["edit", "file"])
def test_the_address_stays_with_settings_from_systemctl_edit(machine, line, settings, named):
    """There, too, MERGESE_HOST did nothing before the update, and opened the port afterwards."""
    (machine.etc / "mine.env").write_text(f"{line}\n")
    edit = f"EnvironmentFile={machine.etc}/mine.env" if named else f"Environment={line}"
    (machine.etc / "override.conf").write_text(f"[Service]\n{edit}\n")
    machine.run(OLD_SERVICE)
    assert machine.settings() == settings


def test_an_address_that_did_nothing_does_not_come_to_life(machine):
    machine.run(OLD_SERVICE.replace(SIGN_IN, "Environment=MERGESE_BIND=0.0.0.0:8765\n"))
    assert machine.settings() == []


def test_the_address_of_a_new_server_is_up_to_its_operator(machine):
    machine.env.write_text("MERGESE_HOST=0.0.0.0\n")
    machine.run()
    assert machine.settings() == ["MERGESE_HOST=0.0.0.0"]


@pytest.mark.parametrize("address, reachable", [("0.0.0.0", True), ("*", True), ("127.0.0.1", False)])
def test_it_says_when_others_can_get_past_nginx(machine, monkeypatch, capsys, address, reachable):
    address = f"{address}:{machine.web.server_port}"
    monkeypatch.setenv("ADDRESS", address)
    machine.run()
    out = capsys.readouterr().out
    assert f"MergeSE is running on {address}." in out and ("others can get there past nginx" in out) == reachable


def test_own_folder_and_own_user(machine, monkeypatch):
    old = OLD_SERVICE.replace("User=mergese", "User=anna")
    assert machine.run(old.replace("Group=mergese\n", "")) == machine.new.replace("User=mergese", "User=anna").replace(
        "Group=mergese", "Group=lab")
    # The service cannot write below /home, unless this line lets it write into its own folder.
    assert f"\nReadWritePaths={machine.folder}\n" in machine.new
    assert "User=anna\nGroup=anna\n" in machine.run(old.replace("Group=mergese", "Group=anna"))
    # Whoever has MergeSE in another folder may have left this line as it was.
    lines = "ReadWritePaths=/opt/mergese/artifacts /opt/mergese/uploads"
    machine.unit.write_text(old.replace("/opt/mergese", str(machine.folder)).replace(
        lines.replace("/opt/mergese", str(machine.folder)), lines))
    assert lines in machine.unit.read_text() and lines not in machine.run()
    with pytest.raises(SystemExit, match="does not run the copy of MergeSE in .* but the one in /srv/mergese"):
        machine.unit.write_text(OLD_SERVICE.replace("/opt/", "/srv/"))
        machine.run()
    machine.unit.unlink()
    monkeypatch.setattr(machine.script.pwd, "getpwnam", {}.__getitem__)
    with pytest.raises(SystemExit, match="no user mergese"):
        machine.run()


@pytest.mark.parametrize("old, line", [
    (OLD_SERVICE.replace("RestartSec=4", "RestartSec=4\nIPAddressAllow=10.0.0.0/8\nIPAddressDeny=any"),
     "[Service]\nIPAddressAllow=10.0.0.0/8\nIPAddressDeny=any"),
    (OLD_SERVICE.replace("After=network-online.target", "After=network-online.target data.mount"),
     "[Unit]\nAfter=network-online.target data.mount"),
    (OLD_SERVICE.replace(" -w 2", " --certfile mine.pem"), "ExecStart="),
    (OLD_SERVICE.replace(SIGN_IN, "Environment=HF_TOKEN=a\\x20b\n"), "Environment=HF_TOKEN=a\\x20b"),
    (OLD_SERVICE.replace(SIGN_IN, "Environment=HF_HOME=%h/hf\n"), "Environment=HF_HOME=%h/hf"),
    (OLD_SERVICE.replace(SIGN_IN, 'Environment="MERGESE_REQUIRE_AUTH=1\n'), 'Environment="MERGESE_REQUIRE_AUTH=1'),
    (OLD_SERVICE.replace(SIGN_IN, "Environment=MERGESE_BIN='a \"b c\"'\n"), "MERGESE_BIN='a \"b c\"'"),
    (OLD_SERVICE.replace("/opt/mergese/artifacts /opt/mergese/uploads", "/home/m/artifacts /home/m/uploads"),
     "[Service]\nReadWritePaths=/home/m/artifacts /home/m/uploads"),
], ids=["firewall", "unit", "command", "backslash", "percent sign", "open quote", "quote in quotes", "other folders"])
def test_it_stops_before_it_loses_something(machine, old, line):
    """Whatever it cannot move by itself. A server that only one network could reach would be open without it."""
    with pytest.raises(SystemExit) as stop:
        machine.run(old)
    assert line in str(stop.value) and "Nothing has been changed so far." in str(stop.value)
    assert machine.unit.read_text() == old.replace("/opt/mergese", str(machine.folder)) and not machine.env.exists()
    assert "restart" not in machine.calls() and "reload" not in machine.calls()


def test_later_updates(machine):
    """A line that a newer version no longer has is not a change of the operator."""
    machine.run()
    template = machine.folder / "deploy/mergese.service"
    template.write_text(template.read_text().replace("TimeoutStopSec=45", "TimeoutStopSec=60"))
    assert "TimeoutStopSec=60" in machine.run()

    machine.unit.write_text(machine.unit.read_text().replace("TimeoutStopSec=60", "TimeoutStopSec=90"))
    with pytest.raises(SystemExit, match="lines of your own:\n\n\\[Service\\]\nTimeoutStopSec=90\n\n"):
        machine.run()
    machine.unit.write_text(machine.unit.read_text().replace("TimeoutStopSec=90\n", ""))
    assert "TimeoutStopSec=60" in machine.run()


def test_a_server_that_does_not_start(machine, monkeypatch, capsys):
    """The script stops it. When the setting was corrected, it did the same again with the server that worked now."""
    monkeypatch.setenv("LOG", "Error: MERGESE_THREADS must be a whole number, 1 or higher")
    monkeypatch.setenv("FAILS", "1")
    with pytest.raises(SystemExit, match="does not start.*\n\nError: MERGESE_THREADS must be a whole number"):
        machine.run()
    assert "systemctl stop mergese\n" in machine.calls() and (machine.etc / "restarts").read_text() == "1\n"
    monkeypatch.setenv("FAILS", "")
    machine.run()
    assert "Sign-in is on." in capsys.readouterr().out and "stop" not in machine.calls()


@pytest.mark.parametrize("setting", ["1", "0"])
def test_an_open_server_says_so_in_every_log(monkeypatch, tmp_path, caplog, setting):
    """Also with MERGESE_LOGLEVEL=warning."""
    with caplog.at_level("INFO"):
        load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=setting)
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("Sign-in is off" in text for text in warnings) == (setting == "0")


def test_a_server_that_does_not_answer(machine, monkeypatch):
    """It may only be slow, so it goes on."""
    machine.web.says = b'{"error": "Something went wrong"}'
    for address in machine.web.address, "127.0.0.1:1":
        monkeypatch.setenv("ADDRESS", address)
        with pytest.raises(SystemExit, match="does not answer.*\n\nStarting\n\n"):
            machine.run()
        assert "stop" not in machine.calls()


def test_a_server_without_sign_in(machine, capsys):
    """Nobody heard of it if MERGESE_LOGLEVEL kept it out of the log."""
    machine.web.says = b'{"require_auth": false}'
    machine.run(OLD_SERVICE)
    out = capsys.readouterr().out
    assert "Sign-in is off: everybody who can reach this server can see and delete all files." in out
    assert "was off before" not in out


def test_a_unix_socket(machine):
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:         # the address of a socket must be short
        with socketserver.ThreadingUnixStreamServer(f"{folder}/socket", MergeSE) as server:
            server.says = b'{"require_auth": false}'
            threading.Thread(target=server.serve_forever, daemon=True).start()
            assert machine.script.is_sign_in_on(f"{folder}/socket") is False
            server.shutdown()
    assert machine.script.is_sign_in_on(f"{folder}/socket") is None


@pytest.mark.parametrize("setting", [True, False])
def test_the_script_understands_what_the_server_says(machine, monkeypatch, tmp_path, setting):
    app = load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=int(setting)).app.app
    machine.web.says = app.test_client().get("/api/v1/config").data
    assert machine.script.is_sign_in_on(machine.web.address) is setting


def test_it_needs_root_and_the_packages(machine, monkeypatch):
    (machine.folder / ".venv/bin/gunicorn").unlink()
    with pytest.raises(SystemExit, match="gunicorn is missing"):
        machine.run()
    monkeypatch.setattr(machine.script, "UNIT", Path("/proc/mergese.service"))
    with pytest.raises(SystemExit, match="must run as root"):
        machine.script.main()


# ---- what docs/DEPLOY.md says ------------------------------------------------

DEPLOY = (ROOT / "docs/DEPLOY.md").read_text(encoding="utf-8")
SUDO = """#!/bin/bash
while [[ "$1" == -* ]]; do [ "$1" != -u ] || shift; shift; done
exec "$@"
"""


def commands_in(title):
    """All commands below a heading, up to the next one."""
    text = re.search(rf"^### {title}\n(.*?)(?=^##|\Z)", DEPLOY, re.S | re.M)[1]
    return "\n".join(re.findall(r"^```bash\n(.*?)^```", text, re.S | re.M))


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("linked", [False, True], ids=["copy", "link"])
def test_the_documented_update_from_2_0_0_and_the_way_back(tmp_path, web, linked):
    """Runs the commands of the guide on a machine made of folders. The guide for 2.0.0 said to write the settings into
    deploy/mergese.service, and some have linked that file. `git pull` refuses to work then."""
    def here(text):
        for folder in "/etc/", "/root/", "/opt/":
            text = text.replace(folder, f"{tmp_path}{folder}")
        return text

    programs, etc, folder = tmp_path / "bin", tmp_path / "etc", tmp_path / "opt/mergese"
    env = {"PATH": f"{programs}:/usr/bin:/bin", "HOME": str(tmp_path), "ETC": str(etc / "systemd/system"),
           "ADDRESS": web.address, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "x",
           "GIT_AUTHOR_EMAIL": "x@localhost", "GIT_COMMITTER_NAME": "x", "GIT_COMMITTER_EMAIL": "x@localhost"}

    def run(commands, cwd=tmp_path):
        done = subprocess.run(["bash", "-ec", commands], cwd=cwd, env=env, capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stdout + done.stderr
        return done.stdout

    for path in programs, etc / "systemd/system", tmp_path / "root", tmp_path / "source/deploy":
        path.mkdir(parents=True)
    for name, text in {"sudo": SUDO, "curl": COMMAND, "systemctl": COMMAND, "ss": COMMAND}.items():
        (programs / name).write_text(text)
        (programs / name).chmod(0o755)
    (programs / "python3").symlink_to(sys.executable)

    # What the operator has, and what comes with the update
    me = f"User={getpass.getuser()}"
    old = here(OLD_SERVICE).replace("User=mergese", me)
    template, service = tmp_path / "source/deploy/mergese.service", etc / "systemd/system/mergese.service"
    template.write_text(old)
    run("git init -q -b main && git add . && git commit -q -m old && git tag v2.0.0", tmp_path / "source")
    run(f"git clone -q source {folder}")
    (folder / ".venv/bin").mkdir(parents=True)
    for name in "gunicorn", "pip", "python":
        (folder / ".venv/bin" / name).write_text(f'#!/bin/bash\necho "{name} $*" >> "$ETC/calls"\n')
        (folder / ".venv/bin" / name).chmod(0o755)
    (folder / "artifacts/_auth").mkdir(parents=True)
    (folder / "artifacts/_auth/accounts.db").write_text("keys")
    mine = old.replace(SIGN_IN, 'Environment="MERGESE_REQUIRE_AUTH=1"\nEnvironment="MERGESE_ADMIN_TOKEN=a-secret"\n')
    (folder / "deploy/mergese.service").write_text(mine)
    if linked:
        service.symlink_to(folder / "deploy/mergese.service")
    else:
        service.write_text(mine)
    template.write_text((ROOT / "deploy/mergese.service").read_text())
    script = tmp_path / "source/deploy/install_service.py"
    script.write_text((ROOT / "deploy/install_service.py").read_text().replace("/etc/", f"{etc}/"))
    script.chmod(0o755)
    nginx = tmp_path / "source/deploy/install_nginx.py"         # has tests of its own
    nginx.write_text('#!/bin/bash\necho "install_nginx.py $*" >> "$ETC/calls"\n')
    nginx.chmod(0o755)
    run("git add . && git commit -q -m new", tmp_path / "source")

    said = run(here(commands_in("Update from 0.2.0 or 2.0.0 without Docker")))
    assert "v2.0.0" in said and f"MergeSE is running on {web.address}. Sign-in is on." in said
    assert me in service.read_text() and "\nEnvironment=MERGESE_REQUIRE_AUTH=1\n" in service.read_text()
    assert "MERGESE_ADMIN_TOKEN=a-secret\n" in (etc / "mergese.env").read_text() and not service.is_symlink()
    calls = (etc / "systemd/system/calls").read_text().splitlines()
    assert calls[:2] == ["systemctl stop mergese", "pip install --extra-index-url https://download.pytorch.org/whl/cpu "
                         "-r requirements.txt"] and "pip uninstall -y mergese" in calls
    assert "install_nginx.py --replace-nginx" in calls
    assert (tmp_path / "root/mergese-backup/_auth/accounts.db").read_text() == "keys"

    run(here(commands_in("The way back without Docker")))
    assert service.read_text() == mine and (folder / "deploy/mergese.service").read_text() == old
    run(f"cd {folder} && git checkout -q main && ./deploy/install_service.py")
    run(here(commands_in("Update without Docker")))
    assert (etc / "mergese.env").read_text().count("MERGESE_ADMIN_TOKEN") == 1
    assert (etc / "systemd/system/calls").read_text().endswith("\ninstall_nginx.py \n")


def test_no_document_overwrites_the_settings():
    """The guide once told people to write a new /etc/mergese.env. Whoever had one lost it."""
    for path in (*ROOT.glob("*.md"), *ROOT.glob("docs/*.md"), *ROOT.glob("deploy/*")):
        if path.is_file():
            assert not re.search(r"(>|\btee(?! -a)) */etc/mergese\.env", path.read_text(encoding="utf-8")), path.name
