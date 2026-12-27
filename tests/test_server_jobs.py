"""Jobs from the request to the result, with a stand-in for the command line tool (test_server_support.py).

The names of the models tell the stand-in what to do: "slow" waits, "misfit" fails politely, and so on.
"""
import errno
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import click
import pytest

from test_server_support import (
    ROOT,
    closed,
    finished,
    load_server,
    make_model,
    model_files,
    no_answer,
    told_to_the_operator,
    upload,
    visitor,
    wait_until,
    watch,
    zipped,
)

pytest.importorskip("flask")

MODELS = ("a", "b", "base", "slow", "misfit", "buggy", "silent", "killed", "crash", "abort", "abort for memory", "greedy", "busy", "chatty", "steps",
          "garbled", "nosy", "warner", "stubborn", "parent", "idle", "mute", "full", "hungry")
PAIRS = b"code1,code2,label\nx,y,0\nx,x,1\n"


@pytest.fixture
def start(monkeypatch, tmp_path):
    """start(MERGESE_X=...) runs a server whose operator provides the models above."""
    for name in MODELS:
        make_model(tmp_path / "ckpts" / name, num_labels=2)

    def start(**settings):
        s = load_server(monkeypatch, tmp_path, **{"MERGESE_CHECKPOINTS": tmp_path / "ckpts",
                                                  "MERGESE_MAX_CONCURRENT": 1, **settings})
        client = s.app.app.test_client()

        def submit(kind, *models, **fields):
            refs = [f"server://{m}" if "://" not in m else m for m in models]
            body = {"models": refs} if kind in ("inspect", "merge") else {"model": refs[0]}
            answer = client.post(f"/api/{kind}", json={**body, **fields})
            assert answer.status_code == 202, answer.get_data(as_text=True)
            return answer.get_json()["job_id"]

        def run(kind, *models, **fields):
            return finished(client, submit(kind, *models, **fields))

        def called(job):
            """How the tool was called for this job."""
            return json.loads((s.config.ARTIFACTS_ROOT / job["id"] / "call.json").read_text())

        return SimpleNamespace(s=s, client=client, submit=submit, run=run, called=called,
                               get=lambda path: client.get(path).get_json(),
                               log=lambda job: client.get(f"/api/jobs/{job['id']}/log").get_data(as_text=True))
    return start


# ---- what reaches the command line -------------------------------------------

EVALUATE = {"model": "server://a", "dataset_ref": "bundled://bigclonebench", "task": "clone_detection"}
MERGE = {"models": ["server://a", "server://b"], "base": "server://base"}


@pytest.mark.parametrize("kind, body, field", [
    ("inspect", {"models": ["--help", "server://a"]}, "models"),
    ("inspect", {**MERGE, "base": "--help"}, "base"),
    ("inspect", {**MERGE, "source_bases": ["--help", None]}, "source_bases"),
    ("inspect", {"models": MERGE["models"], "source_bases": [None, "server://base"]}, "base"),
    ("merge", {**MERGE, "base": "--help"}, "base"),
    ("merge", {**MERGE, "weights": "--help"}, "weights"),
    ("merge", {**MERGE, "task": "--help"}, "task"),
    ("merge", {**MERGE, "source_bases": ["--help", None]}, "source_bases"),
    ("merge", {**MERGE, "method": "architecture", "eval_data": "--help"}, "eval_data"),
    ("evaluate", {**EVALUATE, "model": "--help"}, "model"),
    ("evaluate", {**EVALUATE, "task": "--help"}, "task"),
    ("evaluate", {**EVALUATE, "task": "no such task"}, "task"),
    ("evaluate", {**EVALUATE, "dataset_ref": "--help"}, "dataset_ref"),
    ("evaluate", {**EVALUATE, "dataset_ref": "bundled://--help"}, "dataset_ref"),
    ("evaluate", {**EVALUATE, "dataset_ref": "/etc/passwd"}, "dataset_ref"),
    ("evaluate", {"model": "server://a", "task": "clone_detection", "test_file": "/etc/passwd"}, "test_file"),
    ("evaluate", {**EVALUATE, "head_from": "--help"}, "head_from"),
    ("export", {"model": "--help", "format": "huggingface"}, "model"),
    ("export", {"model": "server://a", "format": "--help"}, "format"),
])
def test_nothing_a_visitor_types_becomes_an_option(start, kind, body, field):
    lab = start()
    answer = lab.client.post(f"/api/{kind}", json=body)
    assert answer.status_code == 400, answer.get_data(as_text=True)
    assert answer.get_json()["field"] == field
    assert lab.get("/api/jobs")["jobs"] == []


def test_folders_of_the_server_are_no_uploads(start):
    """They sit next to the uploads, and without sign-in every folder there may be used."""
    client = start().client
    for name in ("_datasets", "_incoming", "_hf_datasets", "../artifacts", "-lsomething", "0123456789abcdef"):
        for path, body in (("/api/export", {"model": f"upload://{name}"}), ("/api/inspect", {
                "models": ["server://a", f"upload://{name}"]}), ("/api/evaluate", {
                "model": "server://a", "dataset_ref": f"dataset://{name}", "task": "clone_detection"})):
            answer = client.post(path, json=body)
            assert answer.status_code == 400, (name, answer.get_json())
        for what in ("uploads", "datasets"):
            assert client.delete(f"/api/{what}/{name}").status_code == 404
    assert client.get("/api/library").status_code == 200


@pytest.mark.parametrize("odd", ["\0", "\ud800"], ids=["zero byte", "half a character"])
def test_text_that_no_file_can_hold(start, tmp_path, odd):
    """JSON can carry both. They must neither end in a 500 nor leave a job behind that waits for ever."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data/rows.csv").write_bytes(PAIRS)
    client = start(MERGESE_MAX_QUEUE=100, MERGESE_DATASETS=tmp_path / "data").client
    data, accepted = "server-dataset://rows.csv", []
    for kind, body in {"inspect": {**MERGE, "name": "n"},
                       "merge": {**MERGE, "name": "n", "method": "architecture", "eval_data": data, "task": "clone_detection",
                                 "weights": "1,1", "pcb_scope": "global"},
                       "evaluate": {**EVALUATE, "dataset_ref": data, "head_from": "server://b", "metric": "auto", "name": "n"},
                       "export": {"model": "server://a", "format": "huggingface", "name": "n"}}.items():
        for field, value in body.items():
            strange = [v + odd for v in value] if isinstance(value, list) else value + odd
            answer = client.post(f"/api/{kind}", data=json.dumps({**body, field: strange}), content_type="application/json")
            assert answer.status_code == (202 if field == "name" else 400), (kind, field, answer.get_data(as_text=True))
            accepted += [answer.get_json()["job_id"]] if field == "name" else []
    assert [finished(client, job)["status"] for job in accepted] == ["done"] * 4


def test_the_name_of_a_job_has_a_limit(start):
    lab = start()
    assert lab.run("inspect", "a", "b", name="x" * 200)["title"] == "x" * 200
    answer = lab.client.post("/api/inspect", json={"models": ["server://a", "server://b"], "name": "x" * 201})
    assert answer.status_code == 400 and answer.get_json()["field"] == "name" and "at most 200 characters" in answer.get_json()["error"]


def test_what_is_not_installed_is_refused_at_once(start, monkeypatch):
    lab = start()
    monkeypatch.setattr(lab.s.library, "features", lambda: {"onnx": False, "torchscript": False, "hub_datasets": False})
    for kind, body, field, words in (
            ("export", {"model": "server://a", "format": "onnx"}, "format", "cannot write ONNX files"),
            ("export", {"model": "server://a", "format": "torchscript"}, "format", "cannot write TorchScript files"),
            ("evaluate", {**EVALUATE, "dataset_ref": "hf-dataset://a/b"}, "dataset_ref", "cannot read datasets from Hugging Face")):
        answer = lab.client.post(f"/api/{kind}", json=body)
        assert answer.status_code == 400 and answer.get_json()["field"] == field and words in answer.get_json()["error"]
    assert lab.run("export", "a", format="huggingface")["status"] == "done"
    answer = lab.client.post("/api/evaluate", json={**EVALUATE, "dataset_ref": "server-dataset://rows"})
    assert "offers no datasets of its own" in answer.get_json()["error"]


def test_errors_say_which_model_of_a_list(start):
    """The page showed every such problem under the first model."""
    client = start().client
    for kind, field, refs, index in (("inspect", "models", ["server://a", "server://gone"], 1), ("merge", "models", ["gone:", "server://b"], 0),
                                     ("merge", "source_bases", [None, "upload://0123456789abcdef"], 1),
                                     ("inspect", "source_bases", [None, "upload://0123456789abcdef"], 1)):
        answer = client.post(f"/api/{kind}", json={**MERGE, field: refs})
        assert answer.status_code == 400 and (answer.get_json()["field"], answer.get_json()["index"]) == (field, index), answer.get_json()
    answer = client.post("/api/merge", json={**MERGE, "base": "server://gone"})
    assert answer.get_json()["field"] == "base" and "index" not in answer.get_json()


@pytest.mark.parametrize("name", ["x" * 300, "x/" * 3000], ids=["too long for a file", "too long for a path"])
def test_names_that_no_file_can_have(start, tmp_path, name):
    client = start(MERGESE_DATASETS=tmp_path).client
    for body, field in (({**EVALUATE, "model": f"server://{name}"}, "model"),
                        ({**EVALUATE, "dataset_ref": f"server-dataset://{name}"}, "dataset_ref")):
        answer = client.post("/api/evaluate", json=body)
        assert answer.status_code == 400 and answer.get_json()["field"] == field, answer.get_data(as_text=True)
        assert len(answer.get_json()["error"]) < 200, "the whole name does not help anybody"


@pytest.mark.parametrize("number", ["1" + "0" * 400, "-1" + "0" * 400, "1e999", "-1e999", "NaN", "true", "[]", '"5"'])
def test_numbers_that_no_job_can_use(start, number):
    client = start().client
    for kind, body, fields in (("merge", {**MERGE, "eval_data": "bundled://bigclonebench"}, (
            "trim_percentile", "drop_rate", "seed", "wudi_steps", "wudi_lr", "pcb_ratio", "pcb_lambda", "eval_limit",
            "eval_batch_size", "eval_max_length")),
            ("evaluate", EVALUATE, ("batch_size", "max_length", "limit")), ("export", {"model": "server://a"}, ("max_length",))):
        for field in fields:
            answer = client.post(f"/api/{kind}", data=f'{json.dumps(body)[:-1]}, "{field}": {number}}}', content_type="application/json")
            assert answer.status_code == 400 and answer.get_json()["field"] == field, (kind, field, answer.get_data(as_text=True))
    if number != '"5"':         # which is as good as 5 here
        answer = client.post("/api/merge", data=f'{json.dumps(MERGE)[:-1]}, "weights": [{number}, 1]}}', content_type="application/json")
        assert answer.status_code == 400 and answer.get_json()["field"] == "weights", answer.get_data(as_text=True)


def test_command_line_of_a_merge(start):
    lab = start()
    job = lab.run("merge", "a", "b", base="server://base", method="dare-ties", drop_rate=0.3, trim_percentile=20,
                  seed=7, weights=[1, 0.5], source_bases=[None, "server://b"], encoder_only=False,
                  wudi_steps=300, pcb_ratio=0.1)
    assert job["status"] == "done", job
    argv = lab.called(job)["argv"]
    assert argv == ["merge", "--base=in/base", "--method=dare-ties", "--source-base=-", "--source-base=in/b",
                    "--weights=1,0.5", "--include-heads", "--trim-percentile=20", "--drop-rate=0.3", "--seed=7",
                    "--output=merged", f"--json-out={lab.s.config.ARTIFACTS_ROOT}/{job['id']}/report.json",
                    "--", "in/a", "in/b"], "settings of other methods must not appear"
    assert job["cli"] == ("mergese merge ./a ./b --base ./base --method dare-ties --source-base - "
                          "--source-base ./b --weights 1,0.5 --include-heads --trim-percentile 20 --drop-rate 0.3 "
                          "--seed 7 --output merged")


SWAP = {"method": "architecture", "eval_data": "bundled://clcdsa"}


@pytest.mark.parametrize("fields, words", [
    ({"drop_rate": 0.9}, "drop_rate belongs to the method dare-ties, and this is a ties merge."),
    ({"method": "average", "trim_percentile": 50}, "trim_percentile belongs to the methods ties and dare-ties, and this is an average merge."),
    ({"method": "pcb", "wudi_steps": 5}, "wudi_steps belongs to the method wudi, and this is a pcb merge."),
    ({"method": "wudi", "pcb_scope": "tensor"}, "pcb_scope belongs to the method pcb, and this is a wudi merge."),
    ({"eval_data": "bundled://clcdsa"}, "eval_data belongs to the method architecture, and this is a ties merge."),
    ({"eval_batch_size": 1}, "eval_batch_size belongs to the method architecture, and this is a ties merge."),
    ({**SWAP, "weights": [1, 3]}, "weights has no effect in an architecture merge (Layer swap on the page): it takes whole layers"),
    ({**SWAP, "source_bases": [None, "server://a"]}, "source_bases has no effect in an architecture merge"),
    ({**SWAP, "encoder_only": True}, "encoder_only has no effect in an architecture merge"),
])
def test_a_setting_that_the_method_does_not_use(start, fields, words):
    """It was dropped without a word. Three drop rates, no method: three times the same model, and params said otherwise."""
    answer = start().client.post("/api/merge", json={**MERGE, **fields})
    assert answer.status_code == 400 and answer.get_json()["field"] == words.split()[0], answer.get_json()
    assert answer.get_json()["error"].startswith(words) and "leave" in answer.get_json()["hint"]


def test_what_older_clients_send_does_no_harm(start):
    """The page of 2.0.0 sent a task, a seed and weights with every merge. Scripts were written after its example."""
    lab = start(MERGESE_MAX_QUEUE=100)
    usual = {"drop_rate": 0.3, "pcb_scope": "global", "wudi_lr": 0.00001, "eval_batch_size": 16, "trim_percentile": 20.0}
    for method, own in (("ties", {"trim_percentile": 20.0}), ("average", {}), ("pcb", {"pcb_scope": "global"})):
        more = {"weights": "1,1", "encoder_only": None}
        job = lab.run("merge", "a", "b", base="server://base", method=method, task="clone_detection", seed=7, **usual, **more)
        assert job["params"] == {"models": ["server://a", "server://b"], "base": "server://base", "method": method, **more, **own}, \
            "it shows what the server understood"
    job = lab.run("merge", "a", "b", base="server://base", **SWAP, weights="2,2", source_bases=[None, None], encoder_only=False, seed=7)
    assert set(job["params"]) == {"models", "base", "method", "eval_data"}
    assert "max_length" not in lab.run("export", "a", format="huggingface", max_length=64)["params"]
    assert lab.run("export", "a", format="onnx", max_length=64)["params"]["max_length"] == 64
    job = lab.run("evaluate", "a", dataset_ref="bundled://clcdsa", dataset="https://huggingface.co/clcdsa", test_file="/data/clcdsa.csv")
    assert job["params"] == {"model": "server://a", "dataset_ref": "bundled://clcdsa"}, "three names of the dataset, and one counts"
    # The page and other programs look for one name only. With the older two, all evaluations of a model had one score there.
    for older in ("test_file", "dataset"):
        job = lab.run("evaluate", "a", **{older: "bundled://clcdsa"})
        assert job["params"] == {"model": "server://a", "dataset_ref": "bundled://clcdsa"}, older


def test_addresses_copied_from_the_browser(start):
    """The page understood them, the API said that they were no names."""
    lab = start(HF_HUB_OFFLINE=0)
    page = "https://huggingface.co/"
    body = {"models": [f"{page}lab/one", f"{page}lab/two/tree/main"], "base": f"{page}lab/base/", "name": f"{page}lab/one",
            "source_bases": [None, "https://hf.co/lab/other"]}
    job = lab.client.post("/api/merge", json=body).get_json()["job"]
    assert job["params"] == {"models": ["lab/one", "lab/two"], "base": "lab/base", "name": f"{page}lab/one", "source_bases": [None, "lab/other"]}
    assert "mergese merge lab/one lab/two --base lab/base " in job["cli"]
    job = lab.client.post("/api/evaluate", json={"model": f"{page}lab/one", "dataset_ref": f"{page}datasets/lab/rows/viewer/java/train"}).get_json()["job"]
    assert (job["title"], job["params"]["dataset_ref"]) == ("lab/one on lab/rows (java, train)", "hf-dataset://lab/rows#config=java#split=train")
    # A table of scores would take a model with two names for two models.
    job = lab.client.post("/api/inspect", json={"models": ["hf://lab/one", " lab/two "], "base": "hf://lab/base"}).get_json()["job"]
    assert (job["title"], job["params"]) == ("lab/one + lab/two", {"models": ["lab/one", "lab/two"], "base": "lab/base"})
    for fields, index in (({"models": ["server://a", f"{page}lab/one/tree/v2"]}, 1), ({"base": f"{page}spaces/lab/demo"}, None)):
        answer = lab.client.post("/api/merge", json={**MERGE, **fields})
        assert answer.status_code == 400 and answer.get_json().get("index") == index, answer.get_json()
        assert answer.get_json()["field"] in fields and answer.get_json()["hint"]


def test_the_name_of_a_merge_says_what_is_special_about_it(start):
    """Merges with different settings all had one name, even in the table that people copy into a paper."""
    lab = start(MERGESE_MAX_QUEUE=100)

    def title(**fields):
        return lab.run("merge", "a", "b", **{"base": "server://base", **fields})["title"]

    assert title() == title(trim_percentile=20, weights=[2, 2]).removesuffix(" 2") == "a + b (TIES)", "nothing special"
    assert title(trim_percentile=90) == "a + b (TIES, trim 90%)"
    assert title(weights="1,0.5") == "a + b (TIES, weights 1:0.5)"
    assert title(method="dare-ties", drop_rate=0.5, seed=7) == "a + b (DARE-TIES, drop rate 0.5, seed 7)"
    assert title(method="pcb", pcb_ratio=0.2, pcb_lambda=1.5, pcb_scope="tensor") == "a + b (PCB, ratio 0.2, lambda 1.5, per tensor)"
    assert title(method="wudi", wudi_steps=100, wudi_lr=1e-4) == "a + b (WUDI, 100 steps, learning rate 0.0001)"
    assert title(encoder_only=True) == "a + b (TIES, encoder only)"
    assert title(source_bases=[None, "server://b"]) == "a + b (TIES, several bases)"
    assert title(method="architecture", eval_data="bundled://clcdsa", eval_limit=50) == \
        "a + b (Layer swap, chosen on CLCDSA (sample), 50 rows)"
    assert lab.run("inspect", "a", "b", base="server://base", source_bases=[None, "server://b"])["title"] == "a + b (several bases)"
    # The same settings with another base, or simply once more. A name that somebody typed stays as it is.
    assert [title(base="server://a"), title()] == ["a + b (TIES) 3", "a + b (TIES) 4"]
    assert [title(name="Mine"), title(name="Mine")] == ["Mine", "Mine"]


def test_the_name_of_an_evaluation_says_how_it_was_scored(start):
    """Two evaluations of one model on the same data had the same name, whatever their settings were."""
    lab = start(MERGESE_MAX_QUEUE=100, HF_HUB_OFFLINE=0)

    def title(**fields):
        body = {"model": "server://a", "dataset_ref": "bundled://clcdsa", **fields}
        return lab.client.post("/api/evaluate", json=body).get_json()["job"]["title"]

    assert title() == title(limit=0, max_length=512, metric="auto", batch_size=8) == "a on CLCDSA (sample)", "as usual"
    assert title(limit=30) == "a on CLCDSA (sample), 30 rows"
    assert title(limit=30, max_length=1024, metric="macro") == "a on CLCDSA (sample), 30 rows, 1,024 tokens, average over all classes"
    assert title(metric="binary") == "a on CLCDSA (sample), class 1 only"
    assert title(limit=200) == "a on CLCDSA (sample)", "it has 200 rows, so these are all"
    assert title(dataset_ref="hf-dataset://lab/rows", limit=30) == "a on lab/rows (test), at most 30 rows", "or fewer"
    known = lab.client.get("/api/library").get_json()["datasets"]["suggestions"]
    assert [title(dataset_ref=d["ref"]) for d in known] == [f"a on {d['label']}" for d in known] != [], "as on the page"


def test_the_name_of_a_job_never_speaks_of_more_rows_than_it_uses(start, tmp_path):
    """Names go into the table of scores and from there into papers. A layer swap that read the first 5,000 rows of a
    dataset said "all rows", and one with 120 rows said "2,000 rows"."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "lab.csv").write_bytes(PAIRS)
    lab = start(MERGESE_MAX_QUEUE=100, MERGESE_DATASETS=tmp_path / "data", MERGESE_HF_DATASET_MAX_ROWS=8000, HF_HUB_OFFLINE=0)
    own = upload(lab.client, "/api/datasets", b"code1,code2,label\n" + b"x,y,1\nx,z,0\n" * 150, "own.csv").get_json()["ref"]

    def names(data, limit):
        """What the name of an evaluation and that of a layer swap say about the rows."""
        for kind, body in (("evaluate", {"model": "server://a", "dataset_ref": data, "limit": limit}),
                           ("merge", {**MERGE, "method": "architecture", "eval_data": data, "eval_limit": limit})):
            title = lab.client.post(f"/api/{kind}", json=body).get_json()["job"]["title"]
            said = re.search(r", (at most [\d,]+ rows?|[\d,]+ rows?|all rows)", title)
            yield said and said[1]

    for data, limit, evaluation, swap in (
            (own, 1, "1 row", "1 row"), (own, 100, "100 rows", "100 rows"), (own, 0, None, "all rows"), (own, 300, None, "all rows"), (own, 2000, None, "all rows"),
            (own, 200, "200 rows", None),       # a layer swap uses 200 rows if nobody says otherwise
            ("bundled://clcdsa", 0, None, None), ("bundled://clcdsa", 2000, None, None),        # it has just these 200
            ("server-dataset://lab.csv", 5000, "at most 5,000 rows", "at most 5,000 rows"),     # nobody has counted them
            ("server-dataset://lab.csv", 0, None, "all rows"),
            ("hf-dataset://lab/rows", 0, None, "at most 8,000 rows"), ("hf-dataset://lab/rows", 9000, None, "at most 8,000 rows"),
            ("hf-dataset://lab/rows", 5500, "at most 5,500 rows", "at most 5,500 rows"),
            ("hf-dataset://lab/rows", 300, "at most 300 rows", "at most 300 rows")):
        assert (*names(data, limit),) == (evaluation, swap), (data, limit)


def test_the_tables_of_methods_agree():
    """Whoever adds a method or a setting learns here which table does not have it yet. The guide names all of them."""
    import mergese
    from server import submit
    page = (ROOT / "frontend" / "js" / "rules.js").read_text(encoding="utf-8")
    on_the_page = re.findall(r'^    id: "([\w-]+)", name: .*?settings: \[(.*?)\]', page, re.M)
    methods = {name: {*method.settings} - {"device", "task"} for name, method in mergese._METHODS.items()}
    assert {name: {*own} - {"task"} for name, (_, own) in submit.METHODS.items()} == methods, "METHODS in submit.py"
    assert {name: {*re.findall(r"\w+", own)} for name, own in on_the_page} == methods, "METHODS in rules.js"

    settings, defaults = set().union(*methods.values()), mergese._DEFAULTS
    numbers = {name for name in settings if isinstance(mergese._LIMITS[name], (click.IntRange, click.FloatRange))}
    tables = {"_FIELDS": (settings, submit._FIELDS["merge"]), "_NUMBERS": (numbers, submit._NUMBERS),
              "_DEFAULTS": (defaults, submit._DEFAULTS),
              "_IN_TITLE": (defaults.keys() - {"eval_batch_size"}, submit._IN_TITLE),   # it does not change the result
              "SETTINGS": (settings, re.findall(r"^  (\w+): \{ kind", page, re.M))}
    lacking = {table: names for table, (wanted, known) in tables.items() if (names := set(wanted) - set(known))}
    assert not lacking, f"these tables lack a setting: {lacking}"
    assert submit._DEFAULTS == defaults and submit._IN_TITLE.keys() < defaults.keys()
    step = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8").split("\n4. ")[1].split("\n5. ")[0]
    assert [table for table in ("METHODS", *tables) if f"`{table}`" not in step] == []


def test_every_setting_of_a_method_reaches_the_command(start):
    """One that is not a number needs a line of its own in _merge. Without it, the setting had no effect, and nobody
    was told."""
    import mergese
    lab = start()
    for name, method in mergese._METHODS.items():
        for setting in mergese._DEFAULTS.keys() & method.settings:
            allowed = getattr(mergese._LIMITS[setting], "choices", lab.s.submit._NUMBERS.get(setting, (0, 1))[:2])
            value = next(value for value in allowed if value != mergese._DEFAULTS[setting])
            data = {"eval_data": "bundled://clcdsa"} if name == "architecture" else {}
            job = lab.run("merge", "a", "b", base="server://base", method=name, **data, **{setting: value})
            assert f" --{setting.replace('_', '-')} " in job["cli"], f"server/submit.py ignores {setting}"


def test_command_line_of_the_other_kinds(start):
    lab = start()

    def argv(kind, *models, **fields):
        job = lab.run(kind, *models, **fields)
        assert job["status"] == "done", job
        return [a for a in lab.called(job)["argv"] if not a.startswith("--json-out=")]

    assert argv("inspect", "a", "b") == ["inspect", "--", "in/a", "in/b"]
    assert argv("inspect", "a", "a", base="server://a") == ["inspect", "--base=in/a", "--", "in/a", "in/a"]
    assert argv("inspect", "a", "b", base="server://base", source_bases=[None, "server://a"]) == [
        "inspect", "--base=in/base", "--source-base=-", "--source-base=in/a", "--", "in/a", "in/b"]
    assert argv("inspect", "a", "b", source_bases=[None, None]) == ["inspect", "--", "in/a", "in/b"]
    assert argv("evaluate", "a", task="clone_detection", dataset_ref="bundled://clcdsa", head_from="server://b",
                batch_size=4, max_length=64, limit=10, metric="macro") == [
        "evaluate", "--test-file=in/clcdsa.csv", "--task=clone_detection", "--head-from=in/b", "--metric=macro",
        "--batch-size=4", "--max-length=64", "--limit=10", "--", "in/a"]
    assert argv("export", "a", format="onnx") == ["export", "--format=onnx", "--output=exported/", "--", "in/a"]
    assert argv("export", "a", format="huggingface", max_length=64) == ["export", "--format=huggingface", "--output=exported", "--", "in/a"]
    assert argv("merge", "a", "b", base="server://a", method="architecture", eval_data="bundled://clcdsa", eval_limit=50,
                weights="1,1", seed=3) == [
        "merge", "--base=in/a", "--method=architecture", "--eval-data=in/clcdsa.csv", "--eval-limit=50",
        "--output=merged", "--", "in/a", "in/b"]


def test_work_that_cannot_end_in_time_is_refused_at_once(start, tmp_path, monkeypatch):
    """It used to run into the time limit, and blocked a place in the queue until then."""
    for name in ("a", "b", "base"):
        make_model(tmp_path / "ckpts" / name, num_labels=2, hidden_size=768, num_hidden_layers=12)      # like CodeBERT
    lab = start(MERGESE_WORKER_THREADS=2, MERGESE_MAX_QUEUE=100)
    monkeypatch.setattr(lab.s.submit, "_GRAPHICS_CARD", False)
    uploads = []

    def ask(kind, rows=None, row=b"x" * 520, **fields):
        if rows:
            content = b"code1,code2,label\n" + b"%s,y,0\n%s,x,1\n" % (row, row) * (rows // 2)
            uploads.append(upload(lab.client, "/api/datasets", content, "x.csv").get_json()["ref"])
            fields["dataset_ref" if kind == "evaluate" else "eval_data"] = uploads[-1]
        answer = lab.client.post(f"/api/{kind}", json=fields)
        return answer.status_code, answer.get_json()

    search = {**MERGE, "method": "architecture"}
    assert ask("merge", **search, eval_data="bundled://bigclonebench")[0] == 202
    # 24 swaps, each scored on 5,000 rows, in one hour?
    status, answer = ask("merge", rows=5000, **search, eval_limit=0)
    assert status == 400 and answer["field"] == "eval_limit"
    assert answer["error"] == "This would take about 6 hours, but a job may run for 1 hour on this server."
    assert answer["hint"] == "Use fewer rows, 830 at most, a smaller eval_max_length, or smaller models."
    assert ask("merge", rows=5000, **search, eval_limit=800)[0] == 202
    assert ask("merge", rows=5000, **search)[0] == 202, "the tool itself takes 200 rows if nothing is said"
    # An estimate can be wrong, so what might just work is left to the time limit.
    assert ask("merge", rows=2000, **search, eval_limit=0)[0] == 202
    assert ask("merge", rows=5000, **{**search, "base": "server://a"}, eval_limit=0)[0] == 202, "only the layers of b are tried"

    status, answer = ask("evaluate", rows=50_000, model="server://a")
    assert status == 400 and answer["field"] == "limit" and "about 5 hours" in answer["error"]
    assert answer["hint"] == "Use fewer rows, 10,000 at most, a smaller max_length, or a smaller model."
    # Not simply the first one: a job that ends at this moment brings the rows that it has used to the top.
    data = {"model": "server://a", "dataset_ref": next(
        d["ref"] for d in lab.get("/api/library")["datasets"]["uploads"] if d["rows"] == 50_000)}
    assert ask("evaluate", **data)[0] == 400
    assert ask("evaluate", **data, limit=5000, max_length=16_000)[0] == 202
    assert ask("evaluate", **data, max_length=64)[0] == 202
    assert ask("evaluate", **{**data, "model": "server://slow"})[0] == 202, "a tiny model"
    assert ask("evaluate", **{**data, "model": "org/unknown"})[0] == 202
    monkeypatch.setattr(lab.s.submit, "_GRAPHICS_CARD", True)
    assert ask("evaluate", **data)[0] == 202
    monkeypatch.setattr(lab.s.submit, "_GRAPHICS_CARD", False)
    # Every row counted as if it were as long as max_length. Commit messages, for one, are not.
    assert ask("evaluate", rows=100_000, row=b"Fix a crash when the list is empty", model="server://a")[0] == 202


@pytest.mark.parametrize("size", [0, -5, 10 ** 30, 10 ** 400], ids=["none", "negative", "absurd", "more than a float can hold"])
def test_sizes_that_no_model_has(start, tmp_path, monkeypatch, size):
    """The numbers in an uploaded config.json are what somebody wrote there."""
    make_model(tmp_path / "ckpts/odd", num_labels=2, hidden_size=size, num_hidden_layers=size)
    lab = start()
    monkeypatch.setattr(lab.s.submit, "_GRAPHICS_CARD", False)
    facts = next(m["model"] for m in lab.get("/api/library")["server"] if m["label"] == "odd")
    assert (facts["hidden_size"], facts["num_hidden_layers"], facts["vocab_size"]) == (None, None, 9)
    assert lab.run("evaluate", "odd", dataset_ref="bundled://bigclonebench")["status"] == "done"


@pytest.mark.parametrize("name, file", json.loads((ROOT / "tests/frontend/file_names.json").read_text(encoding="utf-8")).items())
def test_files_get_the_names_that_the_page_shows(name, file):
    """The page writes the command before there is a job, see slug() in frontend/js/rules.js. It has the same list."""
    from server.storage import slug
    assert slug(name, "none") == (file or "none")


def test_the_tool_sees_uploads_under_their_own_names(start):
    """Messages of the tool should speak of "My model", not of a folder with a random name."""
    lab = start()
    refs = [upload(lab.client, "/api/uploads", zipped(model_files(num_labels=2)), "x.zip", label=label).get_json()["ref"]
            for label in ("My model", "My model", "--help", "../../etc", "größe", "漏洞检测", "漏洞检测", 90 * "名")]
    job = lab.run("inspect", *refs)
    assert job["status"] == "done", job
    call = lab.called(job)
    long = 60 * "名"
    assert call["argv"][-8:] == ["in/My-model", "in/My-model-2", "in/help", "in/etc", "in/größe", "in/漏洞检测",
                                 "in/漏洞检测-2", f"in/{long}"]
    # Links to the files, not to the folder: following those would lead back to the random name.
    assert [os.path.basename(p) for p in call["real"][:2]] == ["My-model", "My-model-2"]
    assert job["cli"] == ("mergese inspect ./My-model ./My-model-2 ./help ./etc './größe' './漏洞检测' './漏洞检测-2' "
                          f"'./{long}'")


def test_models_with_the_same_name_from_two_owners(start, tmp_path):
    for owner in ("one", "two"):
        make_model(tmp_path / "ckpts" / owner / "detector", num_labels=2)
    lab = start()
    job = lab.run("merge", "one/detector", "two/detector", base="server://base")
    assert lab.called(job)["argv"][-2:] == ["in/detector", "in/detector-2"]
    assert job["cli"].startswith("mergese merge ./detector ./detector-2 --base ./base ")


def test_paths_on_a_server_for_one_person(start, tmp_path):
    model, data = make_model(tmp_path / "elsewhere" / "mine", num_labels=2), tmp_path / "elsewhere" / "my rows.csv"
    data.write_bytes(PAIRS)
    lab = start(MERGESE_ALLOW_LOCAL_PATHS=1)

    def send(model, data):
        return lab.client.post("/api/evaluate", json={"model": str(model), "dataset_ref": str(data), "task": "clone_detection"})
    job = finished(lab.client, send(model, data).get_json()["job_id"])
    assert job["status"] == "done" and job["title"] == "mine on my rows.csv"
    assert lab.get(f"/api/jobs/{job['id']}/result")["result"]["rows"] == 2
    for wrong, field, words in ((send(tmp_path / "nowhere", data), "model", "There is no model folder at"),
                                (send(data, data), "model", "There is no model folder at"),
                                (send(model, model), "dataset_ref", "There is no file at")):
        assert wrong.status_code == 400 and wrong.get_json()["field"] == field and words in wrong.get_json()["error"]


def test_jobs_get_neither_secrets_nor_a_terminal(start, monkeypatch):
    monkeypatch.setenv("FORCE_COLOR", "1")
    lab = start(MERGESE_ADMIN_TOKEN="xyzzy1", HF_TOKEN="xyzzy2", AWS_SECRET_ACCESS_KEY="xyzzy3",
                MERGESE_WORKER_THREADS=3)
    env = lab.called(lab.run("inspect", "a", "b"))["env"]
    assert "xyzzy" not in json.dumps(env)
    # `rich` takes any value of FORCE_COLOR, also "0", for a terminal and fills the log with half-drawn bars.
    assert "FORCE_COLOR" not in env and env["NO_COLOR"] == "1"
    assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "3"
    assert env["HF_HUB_OFFLINE"] == "1"


def test_jobs_run_without_a_network(start, monkeypatch, tmp_path):
    """Where the system allows that. Many do not, so here a program stands in for `unshare`."""
    lab, used = start(), tmp_path / "used"
    unshare = tmp_path / "unshare"
    # Another process writes it. A file that this one has open is inherited by every program that the server starts at
    # that moment, and the system does not run a file that somebody can still write to.
    subprocess.run(["sh", "-c", 'cat > "$0" && chmod 755 "$0"', unshare], text=True, check=True, input=(
        f'#!/bin/sh\n[ "$1 $2" = "-rn --" ] || exit 9\necho yes >> {used}\nshift 2\nexec "$@"\n'))
    monkeypatch.setattr(lab.s.worker, "_UNSHARE_BIN", str(unshare))
    assert lab.s.worker._probe_netns() is True
    used.unlink()
    monkeypatch.setattr(lab.s.worker, "NETNS_OK", True)
    assert lab.run("inspect", "a", "b")["status"] == "done" and used.read_text() == "yes\n"
    for broken in (None, "/does/not/exist", "/bin/false"):
        monkeypatch.setattr(lab.s.worker, "_UNSHARE_BIN", broken)
        assert lab.s.worker._probe_netns() is False


def test_packages_that_the_user_installed(start, monkeypatch, tmp_path):
    """`pip install --user` puts them below the home folder, and jobs have another one."""
    lab = start()
    monkeypatch.setattr(lab.s.worker.site, "ENABLE_USER_SITE", True)
    monkeypatch.setattr(lab.s.worker.site, "getuserbase", lambda: str(tmp_path / "mine"))
    env = lab.called(lab.run("inspect", "a", "b"))["env"]
    assert env["PYTHONUSERBASE"] == str(tmp_path / "mine") and "PYTHONNOUSERSITE" not in env


# ---- what comes back ---------------------------------------------------------

def test_job_object_has_the_fields_of_the_contract(start):
    lab = start()
    fields = {"models": ["server://a", "server://b"], "name": " My\ncomparison "}
    answer = lab.client.post("/api/inspect", json={**fields, "something_else": 1})
    first = answer.get_json()
    assert set(first) == {"job_id", "status", "job"} and first["job"]["id"] == first["job_id"]
    job = finished(lab.client, first["job_id"])
    for shown in (first["job"], job, lab.get("/api/jobs")["jobs"][0]):
        assert {"id", "kind", "name", "status", "created_at", "started_at", "finished_at", "expires_at", "queue_position",
                "params", "progress", "stage", "error", "exit_code", "cli", "output", "has_result", "summary"} <= set(shown)
    assert job["params"] == fields and job["name"] == "My comparison" and job["kind"] == "inspect"
    assert job["created_at"] <= job["started_at"] <= job["finished_at"] < job["expires_at"]
    assert (job["queue_position"], job["stage"], job["progress"], job["error"], job["exit_code"]) == (None,) * 4 + (0,)


def test_summaries_and_results(start):
    lab = start()
    data = upload(lab.client, "/api/datasets", PAIRS, "pairs.csv").get_json()["ref"]
    inspect = lab.run("inspect", "a", "b", base="server://base")
    merge = lab.run("merge", "a", "warner", base="server://base", name="First try")
    merged = merge["output"]["ref"]
    evaluate = lab.run("evaluate", merged, dataset_ref=data, task="clone_detection")
    export = lab.run("export", merged, format="onnx")

    assert inspect["summary"] == {"verdict": "COMPATIBLE"}
    assert merge["summary"] == {"can_evaluate": True, "warnings": 1, "head": "merged"}
    assert evaluate["summary"] == {
        "accuracy": 0.5, "precision": 0.25, "recall": 1.0, "f1": 0.4, "mode": "binary", "positive_class": None,
        "num_classes": 2, "n_examples": 120, "n_available": 120, "first_rows_only": False, "max_length": 512, "head": "own",
        "doubt": "one_label", "layers_chosen_on_this_data": False, "warnings": 0,
        "notes": []}, "all that a table of scores has to say about a number"
    assert export["summary"] == {"format": "onnx", "output_kind": "logits"}
    assert merge["output"] == {"ref": f"job://{merge['id']}/merged", "size": merge["output"]["size"], "can_evaluate": True}
    assert inspect["output"] is None and export["output"]["can_evaluate"] is False
    # An ONNX file comes with its config and tokenizer, but nothing here can open it again.
    assert [m["ref"] for m in lab.get("/api/library")["jobs"]] == [merged]
    refused = lab.client.post("/api/evaluate", json={"model": export["output"]["ref"], "dataset_ref": data})
    assert refused.status_code == 400 and "did not produce a model that can be used here" in refused.get_json()["error"]

    def result(job):
        answer = lab.get(f"/api/jobs/{job['id']}/result")
        assert answer["status"] == "done"
        return answer["result"]

    # References where the tool wrote paths, and nothing that is not JSON (NaN).
    assert result(inspect)["base"] == "server://base" and result(inspect)["models"] == [{"path": "server://a"}, {"path": "server://b"}]
    assert result(inspect)["pairs"] == [{"a": "server://a", "b": "server://b", "cosine": None}]
    assert result(merge)["warnings"] == ["Something to know."]
    assert result(evaluate)["model"] == merged and result(evaluate)["dataset"] == data and result(evaluate)["rows"] == 2
    assert {f["name"] for f in result(merge)["files"]} >= {"config.json", "model.safetensors", "README.md"}
    # The result can be picked for the next job, under the name the visitor gave it.
    library = lab.get("/api/library")["jobs"]
    assert [(j["ref"], j["label"], j["model"]["num_labels"]) for j in library] == [(merged, "First try", 2)]


def test_messages_of_the_tool_reach_the_visitor(start):
    lab = start()
    job = lab.run("inspect", "misfit", "a")
    assert (job["status"], job["exit_code"]) == ("error", 2)
    assert job["error"] == "These models do not fit together.\nUse models of one family."
    assert job["output"] is None and job["summary"] is None and job["has_result"] is False

    # The last line may come without a line break.
    job = lab.run("inspect", "buggy", "a")
    assert (job["error"], job["exit_code"]) == ("Something unexpected happened: division by zero", 1)
    assert lab.log(job).endswith("Error: Something unexpected happened: division by zero\n")
    answer = lab.client.get(f"/api/jobs/{job['id']}/result")
    assert answer.status_code == 409 and "failed" in answer.get_json()["error"]


@pytest.mark.parametrize("model, settings, words", [
    ("killed", {}, "memory"),
    ("busy", {"MERGESE_WORKER_CPU_SEC": 1}, "1 second of computing time"),
    ("slow", {"MERGESE_WORKER_TIMEOUT_SEC": 1}, "the time limit"),
    ("silent", {}, "exit code 3"),
    ("crash", {}, "The job crashed (signal SIGSEGV)"),
    ("abort", {}, "The job crashed (signal SIGABRT)"),
    ("abort for memory", {}, "The server has too little memory for this job"),
    ("hungry", {}, "The server has too little memory for this job"),
    ("full", {}, "The disk of this server is full. Try again later, or tell the operator."),
    ("greedy", {}, "wrote a file that is larger than this server allows"),
])
def test_other_ends_are_explained(start, caplog, model, settings, words):
    """Also to the operator, whose log only said that a job had ended."""
    caplog.set_level("INFO")
    job = (lab := start(**settings)).run("inspect", model, "a")
    assert job["status"] == "error" and words in job["error"]
    assert "exited with code" not in job["error"]
    assert lab.log(job).rstrip().endswith(f"Error: {job['error']}")
    assert told_to_the_operator(caplog, job) == [("WARNING", f"Job {job['id']} ended: error. {job['error']}")]


@pytest.mark.parametrize("number, words", [
    (errno.ENOMEM, "The server has too little memory for this job. Use fewer or smaller models, or a smaller batch size."),
    (errno.EAGAIN, "The server cannot run this job right now, because too much else is running on it. Try again later."),
    (errno.ENOSPC, "The disk of this server is full. Try again later, or tell the operator."),
    (errno.EDQUOT, "The disk of this server is full. Try again later, or tell the operator."),
    (errno.EFBIG, "The job was stopped because it wrote a file that is larger than this server allows.")],
    ids=lambda x: errno.errorcode.get(x, ""))
def test_the_operator_hears_what_the_machine_lacks(start, caplog, tmp_path, number, words):
    """The real tool explains these itself, and ends as it does after a mistake of the visitor. But visitors read that
    they should free some memory, or use a machine that has more."""
    caplog.set_level("INFO")
    (tmp_path / "tool.py").write_text(f"""if True:
        import os, sys
        sys.path.insert(0, {str(ROOT)!r})
        import mergese

        def inspect_models(*args):
            raise OSError({number}, os.strerror({number}))
        mergese.inspect_models = inspect_models
        mergese.main()""")
    job = start(MERGESE_BIN=f"{sys.executable} {tmp_path / 'tool.py'}").run("inspect", "a", "b")
    assert job["exit_code"] == 2 and job["error"] == words, job
    assert told_to_the_operator(caplog, job) == [("WARNING", f"Job {job['id']} ended: error. {words}")]


def test_what_visitors_type_stays_out_of_the_log(start, caplog):
    """A message about a mistake names files and repeats what is in them. The log is kept for longer than these files."""
    caplog.set_level("INFO")
    lab = start()
    job = lab.run("inspect", "misfit", "a", name="Study of Alice")
    [(level, text)] = told_to_the_operator(caplog, job)
    assert level == "INFO" and Path(text.split(" See ")[1][:-1]).read_text().endswith(f"Error: {job['error']}\n")
    assert job["error"].splitlines()[0] not in caplog.text and "Alice" not in caplog.text
    assert told_to_the_operator(caplog, lab.run("inspect", "a", "b"))[0][1].endswith("ended: done.")


def test_a_job_that_made_no_model(start, caplog):
    lab = start()
    job = lab.run("merge", "idle", "a", base="server://base")
    assert job["status"] == "error" and "without an error, but it did not write a model" in job["error"]
    assert told_to_the_operator(caplog, job) == [("WARNING", f"Job {job['id']} ended: error. {job['error']}")]
    assert job["output"] is None
    failed, checked = lab.run("merge", "misfit", "a", base="server://base")["id"], lab.run("inspect", "a", "b")["id"]
    for ref, words in ((failed, "has not produced a model"), (f"{failed}/merged", "has not produced a model"),
                       (checked, "did not produce a model that can be used here"),
                       (f"{checked}/exported", "did not produce a model that can be used here")):
        answer = lab.client.post("/api/export", json={"model": f"job://{ref}"})
        assert answer.status_code == 400 and words in answer.get_json()["error"] and answer.get_json()["field"] == "model"


def test_a_job_without_a_report(start):
    lab = start()
    job = lab.run("merge", "mute", "a", base="server://base")
    assert job["status"] == "done" and job["has_result"] is False and job["output"]["size"] > 0
    answer = lab.client.get(f"/api/jobs/{job['id']}/result")
    assert answer.status_code == 409 and "wrote no report" in answer.get_json()["error"]


@pytest.mark.parametrize("kind, models, fields", [
    ("inspect", ["mute", "a"], {}),
    ("evaluate", ["mute"], {"dataset_ref": "bundled://bigclonebench", "task": "clone_detection"}),
], ids=["inspect", "evaluate"])
def test_a_job_whose_report_is_all_it_makes(start, caplog, kind, models, fields):
    """It ended as "done", and the page showed neither a score nor a reason."""
    lab = start()
    job = lab.run(kind, *models, **fields)
    assert job["status"] == "error" and "its report cannot be read" in job["error"], job
    assert job["has_result"] is False and lab.log(job).rstrip().endswith(f"Error: {job['error']}")
    assert told_to_the_operator(caplog, job) == [("WARNING", f"Job {job['id']} ended: error. {job['error']}")]


def test_a_report_on_as_many_classes_as_test_data_can_have(start):
    """The scores were lost, because the server reads no large JSON file."""
    lab = start()
    count = lab.s.csvdata.MAX_CLASSES
    rows = b"code,label\n" + b"".join(b"x,%d\n" % n for n in range(count))
    data = upload(lab.client, "/api/datasets", rows, "rows.csv").get_json()["ref"]
    job = lab.run("evaluate", "a", dataset_ref=data)
    assert job["status"] == "done" and job["has_result"] and job["summary"]["f1"] == 0.4, job
    assert (lab.s.config.ARTIFACTS_ROOT / job["id"] / "report.json").stat().st_size > lab.s.storage._MAX_JSON
    matrix = lab.get(f"/api/jobs/{job['id']}/result")["result"]["confusion"]["matrix"]
    assert len(matrix) == len(matrix[0]) == count


def test_a_model_that_goes_before_its_job_starts(start, tmp_path):
    lab = start()
    slow, waiting = lab.submit("inspect", "slow", "a"), lab.submit("inspect", "steps", "a")
    for file in (tmp_path / "ckpts" / "steps").iterdir():
        file.unlink()
    (tmp_path / "ckpts" / "steps").rmdir()
    lab.client.post(f"/api/jobs/{slow}/cancel")
    job = finished(lab.client, waiting)
    assert job["status"] == "error" and job["error"] == "server://steps is not on this server any more."


@pytest.mark.parametrize("problem, words", [
    (RuntimeError("a mistake of ours"), "The server had a problem with this job. Try it again"),
    (OSError(5, "Input/output error"), "The server had a problem with this job. Try it again"),
    (OSError(28, "No space left on device"), "The disk of this server is full. Try again later"),
], ids=["a mistake", "a broken disk", "a full disk"])
def test_a_problem_of_the_server_ends_one_job(start, monkeypatch, caplog, problem, words):
    lab = start()
    with monkeypatch.context() as patch:
        def store(*args):
            raise problem
        patch.setattr(lab.s.worker, "_store", store)
        job = lab.run("inspect", "a", "b")
    assert job["status"] == "error" and words in job["error"]
    assert told_to_the_operator(caplog, job) == [("WARNING", f"Job {job['id']} ended: error. {job['error']}")]
    assert lab.run("inspect", "a", "b")["status"] == "done"


@pytest.mark.skipif(os.geteuid() == 0, reason="nothing is closed to root")
@pytest.mark.parametrize("kind, part, file", [("merge", "merged", "model.safetensors"), ("inspect", "", "report.json"),
                                              ("inspect", "", "log.txt")])
def test_a_download_is_complete_or_fails(start, kind, part, file):
    """If the server could not read a folder, people got an empty zip file, and for an hour always the same one."""
    lab = start()
    job = lab.run(kind, "a", "b", base="server://base")
    folder, address = lab.s.config.ARTIFACTS_ROOT / job["id"] / part, f"/api/jobs/{job['id']}/download"
    for trouble in closed(folder), no_answer(os, "scandir", folder), no_answer(Path, "lstat", folder / file):
        with trouble:
            assert lab.client.get(address).status_code == 500
    with zipfile.ZipFile(io.BytesIO(lab.client.get(address).get_data())) as z:
        assert file in z.namelist() and {"job.json", "call.json"}.isdisjoint(z.namelist())


def test_nothing_shows_where_the_server_keeps_things(start, tmp_path):
    lab = start()
    job = lab.run("merge", "nosy", "a", base="server://base")
    assert job["status"] == "done"
    ticket = lab.client.post(f"/api/jobs/{job['id']}/download-ticket").get_json()["url"]
    with zipfile.ZipFile(io.BytesIO(lab.client.get(ticket).get_data())) as z:
        files = {name: z.read(name).decode("latin-1") for name in z.namelist()}
    everything = {"log": lab.log(job), "job": json.dumps(job), "result": json.dumps(lab.get(f"/api/jobs/{job['id']}/result")),
                  "library": json.dumps(lab.get("/api/library")), "checkpoints": json.dumps(lab.get("/api/checkpoints")),
                  "errors": json.dumps(lab.client.post("/api/export", json={"model": "server://nope"}).get_json()), **files}
    for what, text in everything.items():
        assert str(tmp_path) not in text and str(lab.s.config.ROOT) not in text and "/home/somebody" not in text, what
    # What remains can still be understood.
    assert "Reading nosy/config.json and nosy in tmp" in lab.log(job)
    assert "nosy is server://nosy" in lab.log(job)
    assert files["README.md"] == "Merged from nosy and a, base ['base'].\n"
    assert json.loads(files["best_metrics.json"]) == {"dataset_dir": "bcb", "f1": 1}
    assert files["tokenizer_config.json"] == '{"note": "caf\u00e9", "name_or_path": "base"}'


def test_public_data_has_its_address_in_what_people_take_home(start, tmp_path):
    """The command in a model card named a file that only existed on the server, and not the dataset, its split or columns."""
    s = start().s
    public, mine = 'hf-dataset://org/data#split=test#columns=my "code",label', "dataset://0123456789abcdef"
    sources = {s.refs.Source(public, "org/data (test)", "data"): "in/data.csv", s.refs.Source(mine, "My rows", "rows"): "in/rows.csv"}
    for name, text in (("README.md", "mergese merge a b --eval-data in/data.csv --seed 1, not in/rows.csv\n"),
                       ("merge_report.json", '{"parameters": {"eval_data": "in/data.csv"}, "other": "in/rows.csv"}')):
        (tmp_path / "made").mkdir(exist_ok=True)
        (tmp_path / "made" / name).write_text(text)
    s.scrub.Names(tmp_path, sources).clean_files(tmp_path / "made")
    assert (tmp_path / "made/README.md").read_text() == f"mergese merge a b --eval-data '{public}' --seed 1, not rows.csv\n"
    assert json.loads((tmp_path / "made/merge_report.json").read_text()) == {"parameters": {"eval_data": public}, "other": "rows.csv"}


def test_names_with_letters_that_json_writes_in_two_ways(start, tmp_path):
    """merge_report.json called such a model in/D\u00e9tecteur, and a folder of whoever had uploaded it stayed."""
    s, folder = start().s, tmp_path / 'job "\u00e9"'
    made = folder / "made"
    made.mkdir(parents=True)
    sources = {s.refs.Source("upload://0123456789ab", "D\u00e9tecteur \u6a21\u578b", "x"): "in/D\u00e9tecteur-\u6a21\u578b"}
    about = {"models": ["in/D\u00e9tecteur-\u6a21\u578b"], "_name_or_path": "/home/Zo\u00e9/mod\u00e8les/\u00e9t\u00e9", "data_dir": "/home/Zo\u00e9//rows/",
             "cache_dir": "/", "note": "\u00e9 \\ \"/\" \U0001f600", "odd_path": '/a/b"c', "windows_path": "/a\\u0041/b",
             "code": f"load('in/D\u00e9tecteur-\u6a21\u578b')\nin/D\u00e9tecteur-\u6a21\u578b\t{made}/x"}
    for name, ascii in (("escaped.json", True), ("as they are.json", False)):
        (made / name).write_text(json.dumps(about, ensure_ascii=ascii))
    (made / "README.md").write_text(f"{made}/x, in/D\u00e9tecteur-\u6a21\u578b and main/D\u00e9tecteur-\u6a21\u578b")
    s.scrub.Names(folder, sources).clean_files(made)
    assert (made / "README.md").read_text() == "made/x, D\u00e9tecteur-\u6a21\u578b and main/D\u00e9tecteur-\u6a21\u578b"
    for name in "escaped.json", "as they are.json":
        assert json.loads((made / name).read_text()) == {
            "models": ["D\u00e9tecteur-\u6a21\u578b"], "_name_or_path": "\u00e9t\u00e9", "data_dir": "rows", "cache_dir": "",
            "code": "load('D\u00e9tecteur-\u6a21\u578b')\nD\u00e9tecteur-\u6a21\u578b\tmade/x",
            **{as_it_was: about[as_it_was] for as_it_was in ("note", "odd_path", "windows_path")}}


def test_checksums_after_the_folders_of_the_server_are_out(start, tmp_path):
    """The report lists them, and MergeSE took the downloaded model for one that somebody had worked on."""
    s, made = start().s, tmp_path / "made"
    made.mkdir()

    def listed(**files):
        return [{"name": name, "size": len(text), "sha256": hashlib.sha256(text).hexdigest()} for name, text in files.items()]
    old = {"README.md": b"Merged from in/a and in/b\n", "config.json": b'{"_name_or_path": "/home/me/base"}',
           "model.safetensors": b"\0" * 100, "tokenizer_config.json": b'{"name_or_path": "/home/me/tokenizer"}'}
    for name, text in old.items():
        (made / name).write_bytes(text)
    files = listed(**old)
    # Of a file that was changed before, nobody may think that it is as it was made.
    changed = listed(**{"best_metrics.json": b'{"model_path": "/home/me/before"}'})
    (made / "best_metrics.json").write_bytes(b'{"model_path": "/home/me/after"}')
    report = {"models": ["in/a", "in/b"], "files": files + changed, "size": sum(f["size"] for f in files + changed)}
    (made / "merge_report.json").write_text(json.dumps(report))
    sources = {s.refs.Source(f"server://{name}", name, name): f"in/{name}" for name in "ab"}
    s.scrub.Names(tmp_path, sources).clean_files(made)
    new = {**old, "README.md": b"Merged from a and b\n", "config.json": b'{"_name_or_path": "base"}',
           "tokenizer_config.json": b'{"name_or_path": "tokenizer"}'}
    assert {name: (made / name).read_bytes() for name in new} == new
    assert json.loads((made / "best_metrics.json").read_text()) == {"model_path": "after"}
    assert json.loads((made / "merge_report.json").read_text()) == {
        "models": ["a", "b"], "files": listed(**new) + changed, "size": sum(map(len, new.values())) + changed[0]["size"]}


def test_large_files_are_searched_in_pieces(start, monkeypatch, tmp_path):
    """Python does nothing else while it searches a text. With a file of 20 MB, nobody got an answer for seconds."""
    s, made = start().s, tmp_path / 'my "good" models'
    made.mkdir()
    searched, build = [], s.scrub._replacer

    def watched(*args):
        replace = build(*args)
        return lambda text: searched.append(len(text)) or replace(text)
    monkeypatch.setattr(s.scrub, "_replacer", watched)
    path, short = "in/D\u00e9tecteur-\u6a21\u578b", "D\u00e9tecteur-\u6a21\u578b"
    lines = [{"models": [path, f"{path} or {n}"], "text": f"{path}\n" * (n % 7), "path": f"/home/me/{n}"} for n in range(4000)]
    for name, text in (("a.json", json.dumps(lines)), ("b.json", json.dumps(lines, ensure_ascii=False)), ("README.md", f"From {path}\n" * 9000),
                       ("one line.md", f"{path} " + "x" * 100_000), ("quotes.json", json.dumps([f"{made}/{n}{'x' * (n % 97)}" for n in range(9000)], indent=2))):
        (made / name).write_text(text)
    s.scrub.Names(made, {s.refs.Source("upload://0123456789ab", "x", "x"): path}).clean_files(made)
    clean = [{"models": [short, f"{short} or {n}"], "text": f"{short}\n" * (n % 7), "path": str(n)} for n in range(4000)]
    assert json.loads((made / "a.json").read_text()) == json.loads((made / "b.json").read_text()) == clean
    assert (made / "README.md").read_text() == f"From {short}\n" * 9000
    assert (made / "one line.md").read_text() == f"{short} " + "x" * 100_000
    assert json.loads((made / "quotes.json").read_text()) == [f"{n}{'x' * (n % 97)}" for n in range(9000)]
    assert max(searched) <= 32 * 1024 and len(searched) > 50


@pytest.mark.parametrize("report", ["[]", "3", "{", '{"files": 3}', '{"files": [3]}', '{"files": []}', '{"files": [{"sha256": []}]}', "[" * 100_000,
                                    '{"files": [{"sha256": "SUM", "size": "9"}], "size": 9}', '{"files": [{"sha256": "SUM"}]}'],
                         ids=lambda x: x[:40])
def test_a_report_that_is_something_else(start, tmp_path, report):
    """A file with this name may come with an upload."""
    s, made = start().s, tmp_path / "made"
    made.mkdir()
    (made / "README.md").write_text("Merged from in/a\n")
    report = report.replace("SUM", hashlib.sha256(b"Merged from in/a\n").hexdigest())
    (made / "merge_report.json").write_text(report)
    s.scrub.Names(tmp_path, {s.refs.Source("server://a", "a", "a"): "in/a"}).clean_files(made)
    assert (made / "README.md").read_text() == "Merged from a\n" and (made / "merge_report.json").read_text() == report


def test_a_result_that_is_too_large_to_be_searched(start, monkeypatch):
    """The settings of a tokenizer go from an upload into the result, and the server looks through them in memory."""
    lab = start()
    monkeypatch.setattr(lab.s.scrub, "MAX_TEXT", 20)
    job = lab.run("merge", "a", "b", base="server://base")
    assert job["status"] == "error" and "README.md" in job["error"] and "too large" in job["error"]
    # Deleted right after the job has ended, so not at once on a busy machine.
    wait_until(lambda: not (lab.s.config.ARTIFACTS_ROOT / job["id"] / "merged").exists())


def test_log_is_plain_text(start):
    """Colour codes and lines that were drawn over could also hide or forge something."""
    lab = start()
    assert lab.log(lab.run("inspect", "nosy", "a")).splitlines()[-2:] == ["done", "Finished"]


def test_a_tool_that_prints_nonsense(start):
    lab = start()
    job = lab.run("inspect", "garbled", "a")
    log = lab.log(job)
    assert job["status"] == "done" and "[progress]" not in log and "nonsense" not in log
    assert log.count("x" * 60_000) and log.count("x") >= 3_000_000 and "\nThe line before was long.\nFinished\n" in log


def test_log_has_a_limit(start):
    lab = start(MERGESE_MAX_LOG_BYTES=20_000)
    job = lab.run("inspect", "chatty", "a")
    log = lab.log(job)
    assert job["status"] == "done" and "line 100 " in log and "line 2999 " not in log
    assert len(log) < 20_200 and log.endswith("too long.]\n")


def test_log_in_pieces(start):
    lab = start()
    job = lab.run("inspect", "chatty", "a")
    path = lab.s.config.ARTIFACTS_ROOT / job["id"] / "log.txt"
    path.write_text(path.read_text() + "ä" * 50_000 + "\n", encoding="utf-8")
    text, offset = "", 0
    while True:
        piece = lab.get(f"/api/jobs/{job['id']}?log_offset={offset}")["log"]
        if piece["offset"] == offset:
            break
        assert len(piece["text"].encode()) <= 64 * 1024
        text, offset = text + piece["text"], piece["offset"]
    assert text == path.read_text(encoding="utf-8") and offset == path.stat().st_size
    assert "log" not in lab.get(f"/api/jobs/{job['id']}")
    path.unlink()
    assert lab.get(f"/api/jobs/{job['id']}?log_offset=5")["log"] == {"text": "", "offset": 0}
    for wrong in ("-1", "x", "1.5", ""):
        answer = lab.client.get(f"/api/jobs/{job['id']}?log_offset={wrong}")
        assert answer.status_code == 400 and answer.get_json()["field"] == "log_offset"


def test_progress(start, monkeypatch):
    lab = start()
    seen = watch(lab.s, monkeypatch)
    job = lab.run("inspect", "steps", "a")
    assert seen == [("running", None)] + [
        ("running", {"done": n, "total": 3, "label": "Trying layer swaps"}) for n in (1, 2, 3)]
    assert job["progress"] is None and "[progress]" not in lab.log(job)


# ---- the queue ---------------------------------------------------------------

def test_queue_and_cancel(start):
    lab = start()
    running, first, second = lab.submit("inspect", "slow", "a"), lab.submit("inspect", "a", "b"), lab.submit("inspect", "b", "a")
    wait_until(lambda: "Working" in lab.log({"id": running}))
    listed = lab.get("/api/jobs")["jobs"]
    assert [j["id"] for j in listed] == [second, first, running], "newest first, waiting ones too"
    assert [(j["status"], j["stage"], j["queue_position"]) for j in listed] == \
        [("pending", "queued", 2), ("pending", "queued", 1), ("running", "running", None)]

    before = time.monotonic()
    answer = lab.client.post(f"/api/jobs/{first}/cancel").get_json()
    assert answer["ok"] is True and answer["status"] == "cancelled" and time.monotonic() - before < 5
    assert lab.get(f"/api/jobs/{first}")["started_at"] is None
    assert lab.get(f"/api/jobs/{second}")["queue_position"] == 1

    before = time.monotonic()
    answer = lab.client.post(f"/api/jobs/{running}/cancel").get_json()
    assert answer["ok"] is True and answer["job"]["status"] == "cancelled" and time.monotonic() - before < 5
    left = [p for p in os.listdir("/proc") if p.isdigit() and running in _command_line(p)]
    assert not left, "the job is called cancelled but still computes"
    assert finished(lab.client, second)["status"] == "done", "the next job takes its place"
    # Too late to cancel.
    answer = lab.client.post(f"/api/jobs/{second}/cancel").get_json()
    assert answer["ok"] is False and answer["status"] == "done"


def test_a_job_that_is_cancelled_while_its_result_is_stored(start, monkeypatch):
    """Its owner was told that it is cancelled, so it must not turn up as done."""
    lab = start()
    store = lab.s.worker._store

    def cancelled_just_then(job, *more):
        assert lab.s.jobs.cancel(job)
        store(job, *more)
    monkeypatch.setattr(lab.s.worker, "_store", cancelled_just_then)
    job = lab.run("merge", "a", "b", base="server://base")
    assert (job["status"], job["output"], job["summary"], job["has_result"]) == ("cancelled", None, None, False)


def test_nothing_of_a_job_goes_on(start):
    """Neither a process that does not listen when it is asked to end, nor one that the job left behind."""
    lab = start()
    job = lab.submit("inspect", "stubborn", "a")
    wait_until(lambda: "Working" in lab.log({"id": job}))
    pid = json.loads((lab.s.config.ARTIFACTS_ROOT / job / "call.json").read_text())["pid"]
    assert _command_line(pid)
    assert lab.client.post(f"/api/jobs/{job}/cancel").get_json()["status"] == "cancelled"
    assert not _command_line(pid)
    job = lab.run("inspect", "parent", "a")
    assert job["status"] == "done", job["error"]
    child = lab.log(job).split("Child ")[1].split()[0]
    wait_until(lambda: not _command_line(child), seconds=5)


def _command_line(pid):
    try:
        with open(f"/proc/{pid}/cmdline", errors="replace") as f:            # others run with any file names
            return f.read()
    except OSError:
        return ""


@pytest.mark.parametrize("held, said", [(1, "1 waiting or running job."), (2, "2 waiting or running jobs.")])
def test_full_queue(start, held, said):
    lab = start(MERGESE_MAX_QUEUE=held)
    jobs = [lab.submit("inspect", *models) for models in (("slow", "a"), ("a", "b"))[:held]]
    answer = lab.client.post("/api/inspect", json={"models": ["server://a", "server://b"]})
    assert answer.status_code == 429 and int(answer.headers["Retry-After"]) > 0
    assert answer.get_json()["error"] == f"The server is busy: it has {said}" and answer.get_json()["hint"]
    for job in jobs:
        lab.client.post(f"/api/jobs/{job}/cancel")


def test_a_job_that_cannot_be_recorded_does_not_stay(start, monkeypatch):
    s = start(MERGESE_REQUIRE_AUTH=1).s
    client, me = visitor(s)

    def broken(path, data):
        raise RuntimeError("a mistake of ours")
    monkeypatch.setattr(s.storage, "write_json", broken)
    assert client.post("/api/inspect", json=MERGE, headers=me).status_code == 500
    limits = client.get("/api/v1/limits", headers=me).get_json()
    assert (limits["jobs_used_today"], limits["active_jobs"]) == (0, 0)
    assert not [f for f in s.config.ARTIFACTS_ROOT.iterdir() if s.jobs.JOB_ID.fullmatch(f.name)]


def test_the_queue_goes_on_whatever_happens(start, monkeypatch):
    t = start()
    tidy, problems = t.s.jobs.tidy, [RuntimeError("a mistake of ours")]

    def tidy_with_a_problem(job):
        tidy(job)
        if problems:
            raise problems.pop()
    monkeypatch.setattr(t.s.jobs, "tidy", tidy_with_a_problem)
    assert [t.run("inspect", "a", "b")["status"] for _ in range(2)] == ["done"] * 2 and not problems


def test_a_job_ends_in_one_step(start, monkeypatch):
    """Whoever sees "done" also sees the scores. Writing the record is slowed down here, so that any gap shows."""
    lab = start(MERGESE_MAX_CONCURRENT=2)
    save = lab.s.jobs.save
    monkeypatch.setattr(lab.s.jobs, "save", lambda job: (time.sleep(0.05), save(job), time.sleep(0.05)))
    wrong, ended = [], set()

    def watch():
        client = lab.s.app.app.test_client()
        while len(ended) < 6:
            for job in client.get("/api/jobs").get_json()["jobs"]:
                set_ = {k for k in ("finished_at", "expires_at", "summary", "output", "exit_code") if job[k] is not None}
                complete = {"finished_at", "expires_at", "summary", "output", "exit_code"} if job["status"] == "done" else set()
                if set_ != complete or job["has_result"] != (job["status"] == "done"):
                    wrong.append(job)
                if job["status"] == "done":
                    ended.add(job["id"])

    watchers = [threading.Thread(target=watch) for _ in range(4)]
    for _ in range(6):
        lab.submit("merge", "a", "b", base="server://base")
    for thread in watchers:
        thread.start()
    for thread in watchers:
        thread.join(timeout=30)
    assert len(ended) == 6 and not wrong, wrong[:1]


# ---- a restart ---------------------------------------------------------------

def test_jobs_survive_a_restart(start):
    lab = start()
    done, failed = lab.run("merge", "a", "b", base="server://base", name="Keep me"), lab.run("inspect", "misfit", "a")
    before = {path: lab.client.get(path).get_data() for job in (done["id"], failed["id"]) for path in
              (f"/api/jobs/{job}", f"/api/jobs/{job}/log")}
    before[f"/api/jobs/{done['id']}/result"] = lab.client.get(f"/api/jobs/{done['id']}/result").get_data()
    before["/api/library"] = lab.client.get("/api/library").get_data()
    running, waiting = lab.submit("merge", "slow", "a", base="server://base"), lab.submit("inspect", "a", "b")
    wait_until(lambda: "Working" in lab.log({"id": running}))

    lab = start()       # stops the first server
    assert {path: lab.client.get(path).get_data() for path in before} == before
    for job in (running, waiting):
        job = lab.get(f"/api/jobs/{job}")
        assert job["status"] == "error" and "restarted" in job["error"] and job["finished_at"] and job["expires_at"]
    assert sorted(p.name for p in (lab.s.config.ARTIFACTS_ROOT / running).iterdir() if p.name[0] != ".") == \
        ["call.json", "job.json", "log.txt"], "an interrupted job leaves no half-written model and no scratch files"
    assert lab.run("export", done["output"]["ref"], format="huggingface")["status"] == "done"
    for job in (done["id"], running):
        assert lab.client.delete(f"/api/jobs/{job}").status_code == 200
        assert lab.client.get(f"/api/jobs/{job}").status_code == 404
        assert not (lab.s.config.ARTIFACTS_ROOT / job).exists()
    assert lab.get("/api/library")["jobs"] and all(done["id"] not in j["ref"] for j in lab.get("/api/library")["jobs"])


def test_damaged_or_old_records_do_not_stop_the_server(start, tmp_path):
    root = tmp_path / "artifacts"
    for name, record in {"0" * 12: None, "1" * 12: "{", "2" * 12: "[]", "3" * 12: '{"id": "444444444444"}',
                         "5" * 12: '{"id": "555555555555", "kind": "merge", "status": "odd"}'}.items():
        (root / name).mkdir(parents=True)
        if record is not None:
            (root / name / "job.json").write_text(record)
    lab = start()
    assert lab.get("/api/jobs")["jobs"] == []


# ---- the limits of a visitor --------------------------------------------------

def test_limits_of_a_visitor(start):
    lab = start(MERGESE_REQUIRE_AUTH=1, MERGESE_ANON_MAX_ACTIVE=1, MERGESE_ANON_DAILY_JOBS=2)
    client, me = visitor(lab.s)
    slow, quick = {"models": ["server://slow", "server://a"]}, {"models": ["server://b", "server://a"]}

    def post(body):
        return client.post("/api/inspect", json=body, headers=me)

    job = post(slow).get_json()["job_id"]
    answer = post(quick)
    assert answer.status_code == 429 and int(answer.headers["Retry-After"]) > 0
    assert "1 active job," in answer.get_json()["error"]
    limits = client.get("/api/v1/limits", headers=me).get_json()
    assert (limits["jobs_used_today"], limits["active_jobs"]) == (1, 1), "a refused job does not count"
    client.post(f"/api/jobs/{job}/cancel", headers=me)
    # A request that is wrong does not count either.
    assert post({"models": ["server://a"]}).status_code == 400
    assert post(quick).status_code == 202
    answer = wait_until(lambda: (a := post(quick)).get_json()["error"].startswith("You have reached") and a)
    assert answer.status_code == 429 and 0 < int(answer.headers["Retry-After"]) <= 86400
    assert "daily limit of 2 jobs" in answer.get_json()["error"]
    assert re.fullmatch(r"The count starts again at midnight UTC, in about (1 hour|\d+ hours)\.", answer.get_json()["hint"])
