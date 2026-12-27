"""Which code is under test, how to run its command line, and how to judge what came back."""
from __future__ import annotations

import fcntl
import json
import os
import pty
import re
import shlex
import struct
import subprocess
import sys
import termios
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .contract import decode

ROOT = Path(os.environ.get("MERGESE_E2E_ROOT") or Path(__file__).resolve().parents[2]).resolve()
PYTHON = os.environ.get("MERGESE_E2E_PYTHON") or sys.executable

# Left-overs from a developer's shell that would change what the tool prints or where it looks.
_PERSONAL = ("HF_", "TRANSFORMERS_", "MERGESE_", "ORT_", "PYTEST_", "COLUMNS", "LINES", "FORCE_COLOR",
             "NO_COLOR", "PYTHONUNBUFFERED", "PYTHONWARNINGS")


def user_env(**extra: str) -> dict:
    """The environment of an ordinary user: offline, few threads, nothing personal."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(_PERSONAL)}
    env.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="2", PYTHONDONTWRITEBYTECODE="1")
    env.update(extra)
    return env


@dataclass
class Run:
    """One finished command. `output` is what a terminal or `> log 2>&1` would show, in order."""
    args: list
    code: int
    output: str
    seconds: float

    @property
    def command(self) -> str:
        return "mergese " + " ".join(shlex.quote(a) for a in self.args)

    def report(self, problem: str) -> str:
        tail = "\n    ".join(self.output.rstrip().splitlines()[-40:]) or "(no output)"
        return f"{problem}\n  command: {self.command}\n  exit code: {self.code}\n  output:\n    {tail}"

    def ok(self) -> "Run":
        assert self.code == 0, self.report("This command should have worked.")
        return self

    def warnings(self) -> list:
        return [line[len("Warning: "):] for line in self.output.splitlines()
                if line.startswith("Warning: ")]

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def mergese(*args, cwd=None, timeout: float = 120, **env: str) -> Run:
    """Run the command line under test, the way a shell would with output sent to a file."""
    args = [str(a) for a in args]
    start = time.monotonic()
    try:
        done = subprocess.run(
            [PYTHON, str(ROOT / "mergese.py"), *args], cwd=cwd, env=user_env(**env), timeout=timeout,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.TimeoutExpired as e:
        partial = Run(args, -1, (e.output or b"").decode("utf-8", "replace"), timeout)
        raise AssertionError(partial.report(f"Still running after {timeout:.0f} seconds.")) from None
    return Run(args, done.returncode, done.stdout.decode("utf-8", "replace"), time.monotonic() - start)


def mergese_in_a_terminal(*args, timeout: float = 120) -> Run:
    """Run the command line under test the way a person does, in a window of 100 columns."""
    args = [str(a) for a in args]
    ours, theirs = pty.openpty()
    fcntl.ioctl(theirs, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 100, 0, 0))
    start, output = time.monotonic(), b""
    with subprocess.Popen([PYTHON, str(ROOT / "mergese.py"), *args], stdin=theirs, stdout=theirs, stderr=theirs,
                          env=user_env(TERM="xterm-256color"), start_new_session=True) as process:
        os.close(theirs)
        alarm = threading.Timer(timeout, process.kill)
        alarm.start()
        while True:
            try:
                piece = os.read(ours, 65536)
            except OSError:                                          # how Linux says that the program is gone
                break
            if not piece:
                break
            output += piece
        code = process.wait()
        alarm.cancel()
    os.close(ours)
    return Run(args, code, output.decode("utf-8", "replace"), time.monotonic() - start)


# Things a person should never have to read. "Error: " lines are for people.
_INTERNALS = re.compile(r"Traceback \(most recent call last\)|\[Errno \d+\]|site-packages|\.py\", line \d+"
                        r"|\b(?:Key|Value|Index|Type|Attribute|Runtime|OS|Unicode\w+|Permission|"
                        r"FileNotFound|IsADirectory|NotADirectory|JSONDecode|Safetensor|Unpickling)Error\b")
# A line of output that is clearly not a continuation of the error message.
_OTHER_OUTPUT = re.compile(r"^(?:\[\w+\]|Warning: |Usage: |Traceback|[┏┡├└│╭╰])")


def error_message(output: str) -> str | None:
    """The text after the last `Error: `, or None when the output does not end with one."""
    lines = output.rstrip().splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("Error: ")]
    if not starts or any(_OTHER_OUTPUT.match(line) for line in lines[starts[-1] + 1:]):
        return None
    return "\n".join(lines[starts[-1]:])[len("Error: "):].strip()


def assert_refused(run: Run, *mentions) -> str:
    """The contract for mistakes a user can fix: exit code 2, no traceback, and the output ends with
    `Error: <plain message>`. Each of `mentions` (a string, or a tuple of alternatives) must be in it."""
    problems = []
    if run.code != 2:
        problems.append(f"the exit code is {run.code}; a mistake the user can fix must give 2")
    if "Traceback (most recent call last)" in run.output:
        problems.append("the user is shown a Python traceback")
    message = error_message(run.output)
    if message is None:
        problems.append("the output does not end with a line `Error: <what is wrong>`")
    else:
        internals = _INTERNALS.search(message)
        if internals:
            problems.append(f"the message shows internals ({internals.group(0)!r})")
        for wanted in mentions:
            options = wanted if isinstance(wanted, tuple) else (wanted,)
            if not any(o.lower() in message.lower() for o in options):
                problems.append(f"the message does not mention {' or '.join(map(repr, options))}")
    assert not problems, run.report("This mistake is not explained properly: " + "; ".join(problems) + ".")
    return message


def read_json(path) -> dict:
    path = Path(path)
    assert path.is_file(), f"no report was written to {path.name}"
    return decode(path.read_text(encoding="utf-8"))
