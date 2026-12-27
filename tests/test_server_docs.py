"""docs/WEB.md, DEPLOY.md and SECURITY.md say what the server really does, and all documents how to install MergeSE."""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

import pytest
import yaml
from test_server_support import ROOT, closed, load_server, make_model, model_files, safetensors, wait_until

DOCS = {name: (ROOT / "docs" / name).read_text(encoding="utf-8") for name in ("WEB.md", "DEPLOY.md", "SECURITY.md")}
WEB = DOCS["WEB.md"]
PAGES = {path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8")
         for path in (*ROOT.glob("*.md"), *ROOT.glob("docs/*.md"))}
NO_CODE = {name: re.sub(r"^ *```.*?^ *```$", "", text, flags=re.S | re.M) for name, text in PAGES.items()}


@pytest.fixture
def s(monkeypatch, tmp_path):
    return load_server(monkeypatch, tmp_path)


def rows(text):
    """{first cell: the other cells} of all tables in a text."""
    found = {}
    for line in text.splitlines():
        if line.startswith("| `"):
            first, *others = (cell.strip() for cell in line.strip("|").split(" | "))
            assert first not in found, f"{first} is described twice"
            found[first.strip("` ")] = others
    return found


def section(title):
    """What stands below a heading, or below a line in bold print, up to the next one."""
    start = WEB.index(f"\n{title}\n") + len(title) + 2
    end = re.compile(r"^(#+ |\*\*`)", re.M).search(WEB, start)
    return WEB[start:end.start() if end else len(WEB)]


def test_all_addresses(s):
    known = set()
    for rule in s.app.app.url_map.iter_rules():
        if rule.rule.startswith("/api/"):
            path = re.sub(r"<(?:[^:<>]*:)?(\w+)>", r"<\1>", rule.rule).replace("<job_id>", "<id>")
            kinds = ("inspect", "merge", "evaluate", "export") if "<kind>" in path else ("",)
            known |= {f"{method} {path.replace('<kind>', kind)}" for kind in kinds
                      for method in rule.methods - {"HEAD", "OPTIONS"}}
    assert known == set(rows(section("### All addresses")))


@pytest.mark.parametrize("kind", ["inspect", "merge", "evaluate", "export"])
def test_all_fields_and_their_ranges(s, kind):
    described = rows(section(f"**`POST /api/{kind}`**"))
    older_names = {"dataset", "test_file"}
    assert set(described) == set(s.submit._FIELDS[kind]) - {"name"} - older_names, "the table of fields in docs/WEB.md"
    for name, (meaning,) in described.items():
        if name in s.submit._NUMBERS:
            low, high, _ = s.submit._NUMBERS[name]
            assert meaning.startswith(f"{low:,} to {high:,}. "), name


def test_the_example_of_a_job(monkeypatch, tmp_path):
    """The command in it was one that the server never writes."""
    example = json.loads(re.search(r"### The job object\n\n```json\n(.*?)```", WEB, re.S)[1])
    for name in ("codebert_bcb", "codebert_clcdsa"):
        make_model(tmp_path / "ckpts" / name)
    s = load_server(monkeypatch, tmp_path, MERGESE_CHECKPOINTS=tmp_path / "ckpts")
    job = s.app.app.test_client().post("/api/merge", json=example["params"]).get_json()["job"]
    assert set(job) == set(example)
    for key in ("kind", "name", "title", "params", "cli"):
        assert job[key] == example[key], key


@pytest.fixture
def example(start, tmp_path):
    """example((old, new), ..., MERGESE_X=...) runs the complete example word for word, except for these changes, the
    address, and a base that is here."""
    if not all(map(shutil.which, ("bash", "curl", "jq", "zip"))):
        pytest.skip("the example needs bash, curl, jq and zip")
    folder = tmp_path / "work"
    for name in ("model_a", "model_b"):
        make_model(folder / name, num_labels=2)

    def run(*changes, key=None, **settings):
        server = start(MERGESE_ADMIN_TOKEN="only-for-this-test", **settings)
        if key == "a new one":
            key = server.ask("POST", "/api/v1/keys", {"label": "me"}, token="only-for-this-test")[2]["api_key"]
        code = re.search(r"### A complete example\n.*?```bash\n(.*?)```", WEB, re.S)[1]
        for old, new in ("8765", str(server.port)), ("microsoft/codebert-base", "server://a"), ("sleep 2", "sleep 0.1"), *changes:
            assert old in code
            code = code.replace(old, new)
        env = {"PATH": os.environ["PATH"], "HOME": str(folder), **({"MERGESE_KEY": key} if key else {})}
        return subprocess.run(["bash", "-c", code], cwd=folder, env=env, capture_output=True, text=True, timeout=60)

    run.folder = folder
    return run


@pytest.mark.parametrize("settings", [{}, {"MERGESE_REQUIRE_AUTH": 1, "key": "a new one"}], ids=["no sign-in", "sign-in"])
def test_the_complete_example_works(example, settings):
    done = example(**settings)
    assert (done.returncode, done.stdout, done.stderr) == (0, "0.4\n", "")
    assert "model.safetensors" in zipfile.ZipFile(example.folder / "merged.zip").namelist()


@pytest.mark.parametrize("problem, sentence, advice", [
    ("no key", "This server needs to know who is asking.", "send an API key"),
    ("a refused model", "This server does not accept classifier_head.bin", "mergese export <folder>"),
    ("a failed job", "These models do not fit together.", "Use models of one family."),
])
def test_the_complete_example_stops_at_the_first_problem(example, problem, sentence, advice):
    """It kept the server's reason to itself, went on, and left an error page with the name merged.zip."""
    if problem == "a refused model":
        (example.folder / "model_b/classifier_head.bin").write_bytes(b"x")
    changes = [("a.zip", "misfit.zip")] if problem == "a failed job" else []
    done = example(*changes, MERGESE_REQUIRE_AUTH=int(problem == "no key"))
    assert done.returncode != 0 and done.stdout == ""
    assert done.stderr.count(sentence) == 1 and advice in done.stderr
    assert "null" not in done.stderr and not (example.folder / "merged.zip").exists()


def test_the_complete_example_can_be_run_again(example):
    """zip adds to a file that is already there. A classifier that the new model does not have then came from the old one,
    and nobody was told."""
    with zipfile.ZipFile(example.folder / "a.zip", "w") as earlier:
        earlier.writestr("model_a/classifier_head.safetensors", safetensors([("weight", [2, 3])]))
    done = example()
    assert done.returncode == 0, done.stderr
    assert "model_a/classifier_head.safetensors" not in zipfile.ZipFile(example.folder / "a.zip").namelist()


def settings_in_the_code():
    """{name: default} of all MERGESE_ variables that the server reads; None where the default is not a plain value."""
    found = {}
    for path in (ROOT / "server").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("_text", "_number", "_flag", "_networks", "_origins", "_int_env"):
                name, *more = node.args
                if isinstance(name, ast.Constant) and name.value.startswith("MERGESE_"):
                    try:
                        found[name.value] = eval(compile(ast.Expression(more[0]), "<default>", "eval"), {"__builtins__": {}})
                    except (IndexError, NameError, TypeError):
                        found[name.value] = None
    return found


def test_all_settings_and_their_defaults():
    known = settings_in_the_code()
    known.pop("MERGESE_WORKERS")            # only there to say that it has no effect
    described = {name: cells[0] for name, cells in rows(WEB[WEB.index("\n## Settings\n"):]).items() if name != "HF_HOME"}
    assert set(known) == set(described)
    for name, default in known.items():
        if default is not None:
            assert described[name] == f"`{int(default) if isinstance(default, (bool, float)) else default}`", name


@pytest.mark.parametrize("file", ["docs/DEPLOY.md", "docs/SECURITY.md", "docs/WEB.md", "docker-compose.yml", "Dockerfile",
                                  "deploy/provision.sh", "deploy/mergese.service", "deploy/install_service.py",
                                  "deploy/install_nginx.py", "deploy/nginx/server.conf"])
def test_only_settings_that_exist_are_mentioned(file):
    mentioned = set(re.findall(r"\bMERGESE_[A-Z_]+[A-Z]\b", (ROOT / file).read_text(encoding="utf-8")))
    others = {"MERGESE_KEY", "MERGESE_CPUS", "MERGESE_MEMORY"}      # a variable of an example, and two for Docker
    assert mentioned - set(settings_in_the_code()) - others == set()


def test_the_page_can_be_started_on_a_small_computer():
    """Docker built the image for minutes and then refused to start it, because it may use more CPUs than there are."""
    limits = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["mergese"]
    answer, = next(cells for message, cells in rows(section("### If it does not start")).items()
                   if message.startswith("range of CPUs is from 0.01 to 2.00"))
    name = re.search(r"`(\w+)=2 docker compose up -d --build`", answer)[1]
    assert (limits["cpus"], limits["mem_limit"]) == (f"${{{name}:-3.0}}", "${MERGESE_MEMORY:-6g}")


@pytest.mark.skipif(os.geteuid() == 0, reason="nothing is closed to root")
def test_the_reason_of_a_problem_can_be_found(start, tmp_path):
    """The command showed the line with the number, but not what went wrong: that stands in the lines below."""
    command, = re.findall(r'^\| "The server had a problem", with a number \| `(.*?)` ', DOCS["DEPLOY.md"], re.M)
    server = start(MERGESE_MAX_CONCURRENT=1)
    slow, job = (server.ask("POST", "/api/inspect", {"models": [f"server://{name}"] * 2})[2]["job_id"] for name in ("slow", "a"))
    with closed(tmp_path / "artifacts" / job):
        server.ask("POST", f"/api/jobs/{slow}/cancel")
        wait_until(lambda: server.job(job)["status"] == "error")
        answer = server.ask("GET", f"/api/jobs/{job}/log")[2]
    for number in job, re.search(r"the number (\w+)", answer["hint"])[1]:
        search = command.replace("sudo docker compose logs \\| ", "").replace("<number>", number)
        shown = subprocess.run(["bash", "-c", search], input=server.log, capture_output=True, text=True).stdout
        assert f"PermissionError: [Errno 13] Permission denied: '{tmp_path}/artifacts/{job}/log.txt'" in shown, search


def test_a_signing_secret_that_may_be_known(start, tmp_path):
    """The guide wanted it deleted while the server is stopped. With Docker, nobody can get at the file then."""
    in_docker, without = re.findall(r"^  sudo (?:docker compose exec mergese )?rm (\S+) && sudo ", DOCS["SECURITY.md"], re.M)
    container = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["mergese"]
    assert "artifacts:/app/artifacts" in container["volumes"] and "\nWORKDIR /app\n" in (ROOT / "Dockerfile").read_text()
    home = re.search(r"^WorkingDirectory=(.*)$", (ROOT / "deploy/mergese.service").read_text(), re.M)[1]
    assert without == f"{home}/{in_docker}"

    settings = {"MERGESE_REQUIRE_AUTH": 1, "MERGESE_ADMIN_TOKEN": "only-for-this-test"}
    server = start(**settings)
    visitor = server.ask("POST", "/api/v1/anon-token", {})[2]["token"]
    key = server.ask("POST", "/api/v1/keys", {}, token="only-for-this-test")[2]["api_key"]
    (tmp_path / in_docker).unlink()
    assert [server.ask("GET", "/api/jobs", token=token)[0] for token in (visitor, key)] == [200, 200]
    server.stop()
    server = start(**settings)
    assert [server.ask("GET", "/api/jobs", token=token)[0] for token in (visitor, key)] == [401, 200]


def test_the_readme_says_how_to_put_models_on_the_page(monkeypatch, tmp_path):
    """It once said that models in checkpoints/ appear on the page. They do not, unless a setting names the folder."""
    (name, folder), = re.findall(r"^(MERGESE_\w+)=(\S+) python server/app\.py$", PAGES["README.md"], re.M)
    model = tmp_path / "checkpoints/my_detector"
    model.mkdir(parents=True)
    for file, content in model_files(num_labels=2).items():
        (model / file).write_bytes(content)
    monkeypatch.chdir(tmp_path)
    for settings, models in ({}, []), ({name: folder}, ["server://my_detector"]):
        library = load_server(monkeypatch, tmp_path, **settings).app.app.test_client().get("/api/library").get_json()
        assert [m["ref"] for m in library["server"]] == models
    assert "(docs/DEPLOY.md#offer-your-own-models)" in PAGES["README.md"]


def test_the_guide_finds_the_models_of_earlier_versions(s):
    """MergeSE uses them, but only deletes models with its mark. The guide looked for them in a place where no version
    had put them. Their weights can be links into a folder that all models share."""
    command, = re.findall(r"^ *sudo docker compose exec mergese (find .*?[^\\])$", DOCS["DEPLOY.md"], re.M | re.S)
    cache = s.config.HUB_CACHE
    for folder in "blobs", "models--a--old/blobs", "datasets--a--data/blobs":
        (cache / folder).mkdir(parents=True)
    (cache / "blobs/weights").write_bytes(bytes(3 << 20))
    (cache / "models--a--old/blobs/1").symlink_to("../../blobs/weights")
    s.hub.claim("a/new")
    done = subprocess.run(["bash", "-c", command.replace("/data/hf/hub", str(cache))], capture_output=True, text=True,
                          timeout=60)
    assert re.fullmatch(rf"3\.\dM\t{cache}/models--a--old/blobs\n", done.stdout) and done.stderr == ""


def test_only_the_name_is_taken_from_an_address(monkeypatch, tmp_path):
    """The guide said that addresses are never accepted. Those of pages on Hugging Face are."""
    client = load_server(monkeypatch, tmp_path, MERGESE_HF_AUTO_PREFETCH=0).app.app.test_client()

    def answer(address):
        return client.post("/api/inspect", json={"models": [address] * 2}).get_json()["error"]
    assert answer("https://huggingface.co/owner/name") == answer("owner/name")
    for address in "https://example.com/owner/name", "http://127.0.0.1/owner/name", "https://huggingface.co.example/a/b":
        assert answer(address) == f"'{address}' is not a model name."
    assert "From the address of a page on huggingface.co, it only takes the name" in " ".join(DOCS["SECURITY.md"].split())


def test_the_guide_says_that_messages_can_name_versions():
    """It said that they hold none. But who brings a newer model has to know which Transformers the server has."""
    messages = (ROOT / "mergese_models.py").read_text(encoding="utf-8")
    assert "{transformers.__version__} knows" in messages
    assert "Some name the version of PyTorch or Transformers on the server" in " ".join(DOCS["SECURITY.md"].split())


def test_the_key_tool_finds_the_accounts_in_another_folder(tmp_path):
    """Without Docker, it does not see the settings of the server. It then made a list of keys of its own, and the
    server knew none of them."""
    command, = re.findall(r"`sudo -u mergese (env [^`]* server/manage_keys\.py list)`", DOCS["SECURITY.md"])
    command = command.replace(".venv/bin/python", sys.executable).replace("/srv/mergese", str(tmp_path))
    done = subprocess.run(command.split(), cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and f"Account database: {tmp_path}/" in done.stderr


def test_the_change_log_says_who_can_reach_the_server_now(s):
    """Up to 2.0.0, `python server/app.py` let everybody in. A group that used it this way was locked out."""
    assert s.config.HOST == "127.0.0.1"
    line, = re.findall(r"^- .*`python server/app\.py`.*(?:\n  .*)*", PAGES["CHANGELOG.md"], re.M)
    assert "MERGESE_HOST=0.0.0.0" in line and "docs/SECURITY.md" in line


def test_links_between_the_documents_lead_somewhere():
    def anchors(text):
        titles = re.findall(r"^#+ (.+)$", text, re.M)
        return {re.sub(r"[^\w\- ]", "", t.lower()).replace(" ", "-") for t in titles}

    checked = 0
    for name, text in NO_CODE.items():
        for file, anchor in re.findall(r"\]\(([\w./-]*)(?:#([\w-]+))?\)", text):
            target = ((ROOT / name).parent / file).resolve() if file else ROOT / name
            assert target.exists(), f"{name}: {file}"
            if anchor:
                assert anchor in anchors(NO_CODE[target.relative_to(ROOT).as_posix()]), f"{name}: {file}#{anchor}"
                checked += 1
    assert checked > 20


def test_every_installation_gets_the_small_pytorch():
    """The pip that comes with Python 3.10 cannot use PyTorch's own index. The line after it then quietly installed
    the build for NVIDIA cards, which takes 4 GB more. With the guide for running from source, every pip did that."""
    found = []
    for name, text in PAGES.items():
        for block in re.findall(r"^```bash\n(.*?)^```", text, re.S | re.M):
            before, line, _ = block.partition(" --index-url https://download.pytorch.org")
            if line:
                assert "pip install --upgrade pip\n" in before, name
                found.append(name)
            if "git clone" in block and "pip install" in block:
                assert "python3 -m venv .venv\n" in block and "https://download.pytorch.org/whl/cpu" in block, name
    assert {"README.md", "CONTRIBUTING.md", "docs/CLI.md", "docs/WEB.md"} == set(found)


def test_the_locked_versions_are_refreshed_as_they_were_made():
    """Without the option for PyTorch, the Docker image would get 4 GB of libraries for NVIDIA cards."""
    command, = re.findall(r"^uv pip compile (.*)$", PAGES["CONTRIBUTING.md"].replace("\\\n", ""), re.M)
    made, = re.findall(r"^# +uv pip compile (.*)$", (ROOT / "requirements.lock").read_text(), re.M)
    assert set(command.split()) - {"--upgrade"} == set(made.split()) and "--torch-backend" in made


def test_contributors_know_who_learns_of_a_new_task():
    """The guide said that the page does, too. But the page never asks the server for its list of tasks."""
    text = " ".join(PAGES["CONTRIBUTING.md"].split())
    page_asks = any("/api/tasks" in path.read_text(encoding="utf-8") for path in (ROOT / "frontend").rglob("*.js"))
    assert ("the page pick it up" in text) == page_asks


def test_an_update_installs_mergese_again():
    """`pip install .` makes a copy of the program. After `git pull` alone, `mergese` was still the old version, and
    people who repeated their merges with it got the same wrong scores once more."""
    first, update = (re.search(rf"^### {title}\n.*?^```bash\n(.*?)^```", PAGES["docs/CLI.md"], re.S | re.M).group(1)
                     for title in ("Option A[^\n]*", "Update"))
    steps = [line.split("  #")[0].strip() for line in update.splitlines()]
    installs = [line for line in first.splitlines() if line.startswith("pip install")]
    assert [s for s in steps if s in installs] == installs and steps.index("git pull") < steps.index(installs[0])
    for name in "README.md", "CHANGELOG.md":
        assert "docs/CLI.md#update" in PAGES[name], name
