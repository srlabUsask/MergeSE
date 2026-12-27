#!/usr/bin/env python3
"""Run MergeSE as a service without Docker, or bring this service up to date.

    sudo ./deploy/install_service.py

Installs deploy/mergese.service, starts it, and says where it listens and whether sign-in is on. docs/DEPLOY.md has all
the steps.

Your settings are in /etc/mergese.env. MergeSE 2.0.0 had them in the service file itself. From there, they move to
/etc/mergese.env. What is in that file already stays as it is.
"""
import glob
import grp
import http.client
import json
import os
import pwd
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNIT = Path("/etc/systemd/system/mergese.service")
SETTINGS = Path("/etc/mergese.env")
FIRST_LINES = """\
# The settings of MergeSE, one per line, for example MERGESE_MAX_CONCURRENT=1. docs/WEB.md lists all of them.
# After a change, run: sudo systemctl restart mergese
"""
# Lines of older versions that this one does not have any more. All others that it does not have are the operator's.
OUTDATED = re.compile(
    rf"Type=simple|EnvironmentFile=-/etc/mergese\.env|ReadWritePaths=(?P<ours>/opt/mergese|{re.escape(str(ROOT))})"
    r"/artifacts (?P=ours)/uploads|ExecStart=\S+/gunicorn( -[wt] \d+| --threads \d+| -k gthread| -b \S+"
    r"| -c \S*gunicorn\.conf\.py)* server\.app:app")


def fail(message):
    sys.exit(f"Error: {message}")


def ask(*command):
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


def service(what):
    """What systemd says about the service."""
    return ask("systemctl", "show", "mergese", f"--property={what}", "--value")


def systemctl(*words):
    if subprocess.run(["systemctl", *words]).returncode:
        fail(f"`systemctl {' '.join(words)}` did not work, see above.")


def write(path, text, mode):
    """The whole text or nothing, and at no time readable for more people than `mode` says."""
    part = path.with_name(path.name + ".part")
    part.unlink(missing_ok=True)
    with open(os.open(part, os.O_CREAT | os.O_EXCL | os.O_WRONLY, mode), "w", encoding="utf-8") as f:
        f.write(text)
    part.replace(path)


def entries(text):
    """[(section, key, value)] of a service file, without comments. After a backslash, a line goes on in the next."""
    lines = "\n".join(line for line in text.splitlines() if line.strip()[:1] not in ("#", ";"))
    found, section = [], ""
    for line in lines.replace("\\\n", " ").splitlines():
        key, sign, value = line.partition("=")
        if line.strip()[:1] == "[":
            section = line.strip()
        elif sign:
            found.append((section, key.strip(), value.strip()))
    return found


def settings(text):
    """{name: value} of the Environment= lines of a service file."""
    found = {}
    for section, key, value in entries(text):
        if (section, key) != ("[Service]", "Environment"):
            continue
        if not value:
            found = {}          # an empty line takes back all lines above it
        try:
            words = shlex.split(value)
        except ValueError:      # a quote that does not end
            words = [value]
        # systemd reads more into some signs: \x41 is a letter, %h a folder. And quotes mean something else in SETTINGS.
        if re.search(r"[\\%]", value) or re.search(r"[\"']", "".join(words)):
            fail(f"This line of the old service file has to be moved by hand:\n\n    {key}={value}\n\nWrite the "
                 f"setting into {SETTINGS} as NAME=value, delete the line from the service file, and run this script "
                 "again. Nothing has been changed so far.")
        found.update(word.split("=", 1) for word in words if re.match(r"[A-Za-z_]\w*=", word))
    return found


def names_in(text):
    """The names of the settings in a file like SETTINGS."""
    return set(re.findall(r"^\s*(\w+)\s*=", text, re.M))


def made_with_systemctl_edit():
    """The names of the settings that the operator has made there, also in files that are only named there."""
    edits = " ".join(value for path in service("DropInPaths").split()
                     for _, key, value in entries(Path(path).read_text(encoding="utf-8")) if key == "Environment")
    files = re.findall(r"^(.+) \(ignore_errors=", service("EnvironmentFiles"), re.M)       # may have a * in the name
    return set(re.findall(r"(?:^|[\s\"'])(\w+)=", edits)).union(
        *(names_in(Path(path).read_text(encoding="utf-8")) for name in files for path in glob.glob(name)))


def new_service(old):
    """deploy/mergese.service, for this folder and for the user of the old service."""
    user = old.get("User", "root") if old else "mergese"
    try:
        group = grp.getgrgid(pwd.getpwnam(user).pw_gid).gr_name
    except KeyError:
        fail(f"This machine has no user {user}. docs/DEPLOY.md shows under \"Without Docker\" how to create one.")
    group = old.get("Group", group)
    text = (ROOT / "deploy/mergese.service").read_text(encoding="utf-8").replace("/opt/mergese", str(ROOT))
    return text.replace("\nUser=mergese\n", f"\nUser={user}\n").replace("\nGroup=mergese\n", f"\nGroup={group}\n")


def own_lines(old, *known):
    """What the operator wrote into the old service file, apart from what this script takes over, as text."""
    known, found = {entry for text in known for entry in entries(text)}, {}
    for section, key, value in entries(old):
        line = f"{key}={' '.join(value.split())}"
        if (section, key, value) not in known and not OUTDATED.fullmatch(line) and \
                key not in ("Environment", "User", "Group", "WorkingDirectory"):
            found.setdefault(section, [section]).append(line)
    return "\n".join(line for lines in found.values() for line in lines)


def settings_to_move(old, new, present, edited):
    """The operator's settings in the old service file, unless SETTINGS or a `systemctl edit` file has them, too."""
    found, ours = settings(old), settings(new)
    command = "".join(value for _, key, value in entries(old) if key == "ExecStart")
    if old and "server.gunicorn_conf" not in command:           # 2.0.0 or older
        # The address was in this command, and settings for it did nothing. Now they work, and could open the server.
        did_nothing = {"MERGESE_HOST", "MERGESE_PORT"}
        found = {name: value for name, value in found.items() if name not in did_nothing}
        address = re.search(r" -b\s+(\S+)", command)
        found["MERGESE_BIND"] = address[1] if address else found.get("MERGESE_BIND", "127.0.0.1:8765")
        if not did_nothing & edited:
            ours["MERGESE_BIND"] = "127.0.0.1:8765"     # this and the next one are what the server does by itself
        ours["MERGESE_MAX_CONCURRENT"] = "2"
    return {name: value for name, value in found.items()
            if value and value != ours.get(name) and name not in present | edited}


def is_sign_in_on(address):
    """What the server says, or None as long as nobody answers at this address."""
    try:
        if address.startswith("/"):
            connection = socket.socket(socket.AF_UNIX)
            connection.settimeout(10)
            connection.connect(address)
        else:
            host, _, port = address.rpartition(":")
            host = {"0.0.0.0": "127.0.0.1", "*": "127.0.0.1", "[::]": "::1"}.get(host, host.strip("[]"))
            connection = socket.create_connection((host, int(port)), timeout=10)
        with connection:
            client = http.client.HTTPConnection("localhost")
            client.sock = connection
            client.request("GET", "/api/v1/config")
            return json.load(client.getresponse())["require_auth"]
    except (OSError, ValueError, KeyError, http.client.HTTPException):
        return None


def wait_until_ready(since):
    """Where the server listens and whether sign-in is on, as soon as it answers."""
    while time.time() < since + 120:
        if service("SubState").startswith(("auto-restart", "failed", "dead")):
            systemctl("stop", "mergese")
            problem = "does not start"
            break
        server = f"pid={service('MainPID')},"
        addresses = [line.split()[4] for line in ask("ss", "-ltxnpH").splitlines() if server in line]
        sign_in = is_sign_in_on(addresses[0]) if addresses else None
        if sign_in is not None:
            return addresses, sign_in
        time.sleep(1)
    else:
        problem = "does not answer"
    log = ask("journalctl", "--unit=mergese", f"--since=@{since}", "--output=cat", "--no-pager")
    end = "\n".join(log.splitlines()[-15:])
    fail(f"MergeSE {problem}. This is the end of its log:\n\n{end}\n\nIf it names a setting, correct it in {SETTINGS}. "
         "Then run this script again.")


def main():
    if sys.argv[1:]:
        print(__doc__.strip())
        return
    if not os.access(UNIT.parent, os.W_OK):
        fail("This script changes the system, so it must run as root. Put sudo in front of it.")
    if not (ROOT / ".venv/bin/gunicorn").exists():
        fail(f"{ROOT}/.venv/bin/gunicorn is missing. Install the Python packages first, as docs/DEPLOY.md shows under "
             "\"Without Docker\".")

    # First find out everything, and only then change something.
    place = Path(service("FragmentPath") or UNIT)
    old = place.read_text(encoding="utf-8") if place.is_file() else ""
    says = {key: value for _, key, value in entries(old)}
    if old and Path(says.get("WorkingDirectory", "/")).resolve() != ROOT:
        fail(f"The service mergese does not run the copy of MergeSE in {ROOT}, but the one in "
             f"{says.get('WorkingDirectory', '/')}. Run the script in that folder.")
    new, reference = new_service(says), UNIT.with_name("mergese.service.original")
    own = own_lines(old, new, reference.read_text(encoding="utf-8") if reference.is_file() else "")
    if own:
        fail(f"In {place}, there are lines of your own:\n\n{own}\n\nPut those that you still need into a file that "
             "updates leave alone: run `sudo systemctl edit mergese` and copy them there, with the heading in "
             f"brackets. Then delete them all from {place} and run this script again. Nothing has been changed so far.")
    # Settings that were made with `systemctl edit` stay there. In SETTINGS, they would win over later changes.
    edited = made_with_systemctl_edit()
    present = SETTINGS.read_text(encoding="utf-8") if SETTINGS.exists() else FIRST_LINES
    moved = settings_to_move(old, new, names_in(present), edited)
    was_open = old and "MERGESE_REQUIRE_AUTH" not in {*settings(old), *names_in(present), *edited}

    if not SETTINGS.exists():
        write(SETTINGS, FIRST_LINES, 0o600)
    SETTINGS.chmod(0o600)
    if moved:
        with open(SETTINGS, "a", encoding="utf-8") as f:
            f.write("\n" * (not present.endswith("\n")) + "".join(f"{name}={value}\n" for name, value in moved.items()))
        print(f"Moved from the service file to {SETTINGS}: {', '.join(moved)}")
    if old and old != new:
        write(UNIT.with_name("mergese.service.before"), old, 0o600)     # may hold passwords
        print(f"The old service file is kept as {UNIT}.before")
    write(UNIT, new, 0o644)
    write(reference, new, 0o644)        # shows the next update whether somebody has changed the file

    systemctl("daemon-reload")
    if not old:
        systemctl("enable", "mergese")
    since = int(time.time())
    systemctl("restart", "mergese")
    print("Waiting for MergeSE to start", flush=True)
    addresses, sign_in = wait_until_ready(since)
    print(f"MergeSE is running on {' and '.join(addresses)}. Sign-in is "
          f"{'on' if sign_in else 'off: everybody who can reach this server can see and delete all files'}.")
    if not all(address.startswith(("127.", "[::1]:", "/")) for address in addresses):
        print("If no firewall is in the way, others can get there past nginx: without https, and also if nginx does "
              f"not let them in. If you do not want that, remove MERGESE_BIND and MERGESE_HOST from {SETTINGS} and "
              "from what `sudo systemctl edit mergese` shows. Then run: sudo systemctl restart mergese")
    if was_open and sign_in:
        print("Sign-in was off before. Everybody sees only their own files now, and may miss older ones. If everybody "
              f"should see and delete everything, write MERGESE_REQUIRE_AUTH=0 into {SETTINGS} and run: "
              "sudo systemctl restart mergese")


if __name__ == "__main__":
    main()
