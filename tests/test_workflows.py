"""The scripts in .github/workflows do what their comments promise. They run here the way GitHub runs them."""
import os
import re
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / ".github").is_dir():
    pytest.skip("needs the repository", allow_module_level=True)


@pytest.fixture
def step(tmp_path):
    """Runs the script of one step in an empty folder. Programs in `commands` take the place of real ones."""
    here, commands = tmp_path / "checkout", tmp_path / "bin"
    here.mkdir()
    commands.mkdir()
    (commands / "python").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    (commands / "python").chmod(0o755)

    def run(workflow, name, **env):
        jobs = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text())["jobs"]
        script, = (s["run"] for job in jobs.values() for s in job["steps"] if s.get("name") == name)
        env = {"PATH": f"{commands}:{os.environ['PATH']}", "HOME": str(tmp_path),
               "GITHUB_OUTPUT": str(tmp_path / "output"), "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"), **env}
        return subprocess.run(["bash", "-e", "-c", script], cwd=here, env=env, capture_output=True, text=True,
                              timeout=60)

    run.here, run.commands = here, commands
    run.wrote = lambda file: (tmp_path / file).read_text() if (tmp_path / file).exists() else ""
    return run


def test_contributors_use_the_version_of_node_that_is_tested():
    """The Node 18 of Ubuntu 24.04 stops with a message about CommonJS, and nothing said that it is too old."""
    row, = (line for line in (ROOT / "CONTRIBUTING.md").read_text().splitlines() if "`node --test " in line)
    tested = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]["frontend-syntax"]["steps"]
    versions = [step["with"]["node-version"] for step in tested if "node-version" in step.get("with", {})]
    assert versions == [re.search(r"Node (\d+)\.\d+ or newer", row)[1]]


def test_the_versions_of_python_that_are_named_are_tested():
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
    tested = jobs["test"]["strategy"]["matrix"]["python-version"]
    package = (ROOT / "pyproject.toml").read_text()
    assert re.findall(r'"Programming Language :: Python :: (3\.\d+)"', package) == tested
    assert re.findall(r'requires-python = ">=(.+)"', package) == tested[:1]
    for guide in ("README.md", "docs/CLI.md", "CONTRIBUTING.md", ".github/PULL_REQUEST_TEMPLATE.md"):
        assert re.findall(r"Python (3\.\d+)\s+to\s+(3\.\d+)", (ROOT / guide).read_text()) == [(tested[0], tested[-1])]


def test_the_oldest_versions_that_are_allowed_are_tested():
    jobs = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]
    rows, package = jobs["older-versions"]["strategy"]["matrix"]["include"], (ROOT / "pyproject.toml").read_text()
    named = re.search(r"also with transformers ([\d.]+) and ([\d.]+),", (ROOT / "CONTRIBUTING.md").read_text()).groups()
    assert named == tuple(row["transformers"].rpartition(".")[0] for row in rows)
    for name, version in rows[0].items():
        limit = re.search(rf'"{name}>=([\d.]+)' if name != "python-version" else r'requires-python = ">=(.+)"', package)[1]
        assert version.removesuffix(".0") == limit


def test_contributors_use_the_linters_that_ci_uses():
    steps = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())["jobs"]["lint"]["steps"]
    tools = [tool for step in steps for tool in re.findall(r"\w+==\S+", step.get("run", ""))]
    installed = (ROOT / "pyproject.toml").read_text()
    assert len(tools) == 2 and all(f'"{tool}"' in installed for tool in tools)
    command, = (step["run"].replace(" --output-format=github", "") for step in steps if "ruff check" in step.get("run", ""))
    assert f"`{command}`" in installed and f"`{command} && " in (ROOT / "CONTRIBUTING.md").read_text()
    ruff, mypy = (tool.partition("==")[0] for tool in tools)
    assert f"  * {ruff} and {mypy}\n" in (ROOT / ".github/PULL_REQUEST_TEMPLATE.md").read_text()


@pytest.mark.parametrize("workflow, files", [
    ("docker.yml", ["Dockerfile", ".dockerignore", "docker-compose.yml", "requirements.lock"]),
    ("wheel.yml", ["pyproject.toml", "setup.py", "MANIFEST.in"])])
def test_a_pull_request_builds_what_it_changes(workflow, files):
    """One that broke the sample data in the Docker image, or left a file out of it, was merged without a try."""
    events = yaml.safe_load((ROOT / ".github/workflows" / workflow).read_text())[True]      # how YAML reads "on"
    for file in ("mergese.py", "server/presets.json", "frontend/js/main.js", "data/benchmarks/index.json", *files):
        assert (ROOT / file).is_file() and any(fnmatch(file, path) for path in events["pull_request"]["paths"]), file


# ---- security.yml ------------------------------------------------------------

# The real pip-audit asks a server on the internet. This one takes the package that begins with $WEAK for a weak one.
# Like the real one, it does not know versions such as 2.15.0+cpu, and only calls that an error with --strict.
AUDIT = r"""#!/bin/bash
[ "$(basename "$0")" = pip-audit ] || exit 0
strict=0
while [ $# -gt 0 ]; do case "$1" in --requirement) file=$2 ;; --strict) strict=1 ;; esac; shift; done
if grep "+" "$file"; then echo "could not be audited"; [ $strict = 0 ] || exit 1; fi
if grep "^$WEAK[^+]*$" "$file"; then echo "Found 1 known vulnerability in 1 package"; exit 1; fi
echo "No known vulnerabilities found"
"""


@pytest.fixture
def audit(step):
    for name in "pip", "pip-audit":
        (step.commands / name).write_text(AUDIT)
        (step.commands / name).chmod(0o755)
    lock = step.here / "requirements.lock"
    lock.write_text((ROOT / "requirements.lock").read_text())

    def run(event, weak="nothing", more=""):
        with lock.open("a") as f:
            f.write(more)
        return step("security.yml", "Look up every version in requirements.lock", GITHUB_EVENT_NAME=event, WEAK=weak)
    return run


@pytest.mark.parametrize("package", ["torch==", "flask=="])
def test_a_known_weakness_stops_the_weekly_run_but_no_pull_request(audit, step, package):
    """The step could never fail, and it left out PyTorch, whose version ends in +cpu here."""
    for event, code in ("schedule", 1), ("workflow_dispatch", 1), ("pull_request", 0), ("push", 0):
        done = audit(event, package)
        assert done.returncode == code and "Found 1 known" in done.stdout, done.stdout + done.stderr
        assert "CONTRIBUTING.md" in done.stdout and "Found 1 known" in step.wrote("summary")


def test_the_weekly_run_is_green_without_a_known_weakness(audit):
    done = audit("schedule")
    assert done.returncode == 0 and "::" not in done.stdout, done.stdout + done.stderr


def test_a_package_that_cannot_be_looked_up_stops_the_weekly_run(audit):
    done = audit("schedule", more="mine==1.0+here\n")
    assert done.returncode == 1 and "could not be audited" in done.stdout, done.stdout + done.stderr


@pytest.mark.parametrize("line", [
    "mse_live_{}", "MERGESE_KEY=mse_live_{}", 'curl -H "Authorization: Bearer mse_live_{}"',
    "id: AKIA{:.16}", "token: ghp_{}", "-----BEGIN RSA PRIVATE {:.0}KEY-----", 'password = "{}"'])
def test_secrets_are_found_anywhere_in_a_line(step, line):
    subprocess.run(["git", "init", "-q"], cwd=step.here, check=True)
    for text, code in ("MERGESE_KEY=mse_live_...", 0), (line.format("ABCDEFGH" * 5), 1):
        (step.here / "notes.md").write_text(f"# Notes\n{text}\n")
        subprocess.run(["git", "add", "."], cwd=step.here, check=True)
        done = step("security.yml", "Grep for the common patterns")
        assert done.returncode == code, done.stdout + done.stderr
    assert done.stdout.count("::error::") == 1 and "notes.md:2:" in done.stdout


# ---- release.yml -------------------------------------------------------------

@pytest.mark.parametrize("tag, built, before", [
    ("v2.1.0", "2.1.0", "false"), ("v2.2.0-rc1", "2.2.0rc1", "true"), ("v2.2.0rc1", "2.2.0rc1", "true"),
    ("v2.2.0-beta.2", "2.2.0b2", "true"), ("v2.2.0a1", "2.2.0a1", "true"), ("v2.2.0.post1", "2.2.0.post1", "false")])
def test_a_release_and_its_tag_have_the_same_version(step, tag, built, before):
    """Python writes 2.2.0-rc1 as 2.2.0rc1. Such a tag was refused. Without the hyphen, it became a normal release."""
    (step.here / "dist").mkdir()
    (step.here / f"dist/mergese-{built}-py3-none-any.whl").touch()
    done = step("release.yml", "Resolve version", GITHUB_REF_TYPE="tag", GITHUB_REF_NAME=tag)
    assert done.returncode == 0, done.stdout + done.stderr
    assert step.wrote("output").splitlines() == [f"version={built}", f"prerelease={before}"]


def test_versions_before_a_release_are_marked_on_github():
    jobs = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())["jobs"]
    assert jobs["build"]["outputs"]["prerelease"] == "${{ steps.version.outputs.prerelease }}"
    given = [step.get("with", {}) for step in jobs["github-release"]["steps"]]
    assert [w["prerelease"] for w in given if "prerelease" in w] == ["${{ needs.build.outputs.prerelease }}"]


@pytest.mark.parametrize("tag", ["v2.2.0", "v2.1.0rc1", "v2.1.0-final"])
def test_a_tag_with_another_version_is_refused(step, tag):
    (step.here / "dist").mkdir()
    (step.here / "dist/mergese-2.1.0-py3-none-any.whl").touch()
    done = step("release.yml", "Resolve version", GITHUB_REF_TYPE="tag", GITHUB_REF_NAME=tag)
    assert done.returncode == 1 and f"::error::The tag is {tag}, but mergese.py says 2.1.0" in done.stdout
    assert step("release.yml", "Resolve version", GITHUB_REF_TYPE="branch", GITHUB_REF_NAME="main").returncode == 0
