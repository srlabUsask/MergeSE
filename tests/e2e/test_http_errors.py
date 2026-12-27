"""What a visitor, a script or an attacker gets for a request that is wrong: always JSON with a sentence
that names the problem, never a job that was doomed from the start, and never anything run by accident."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from . import contract
from .web import visitor

NOBODY = "000000000000"


@pytest.fixture(scope="class")
def have(serve, tiny):
    """A server without tokens, with two models, their base and a dataset."""
    server = serve(REQUIRE_AUTH=0, MAX_QUEUE=10_000)
    web = visitor(server)
    (server.home / "private").mkdir()
    (server.home / "private" / "rows.csv").write_bytes((tiny / "single.csv").read_bytes())
    refs = SimpleNamespace(web=web, server=server, data=web.add_dataset((tiny / "single.csv").read_bytes()),
                           **{name: web.add_model(tiny / name) for name in ("vuln_hf", "vuln_hf_b", "base")})
    pair = [refs.vuln_hf, refs.vuln_hf_b]
    refs.good = {
        "inspect": {"models": pair, "base": refs.base},
        "merge": {"models": pair, "base": refs.base, "method": "average"},
        "evaluate": {"model": refs.vuln_hf, "dataset_ref": refs.data, "task": "vulnerability_detection"},
        "export": {"model": refs.vuln_hf, "format": "torchscript"}}
    return refs


@pytest.mark.parametrize("request_line", [
    "GET /api/nope", "POST /api/nope", f"GET /api/jobs/{NOBODY}", f"GET /api/jobs/{NOBODY}/result",
    f"GET /api/jobs/{NOBODY}/log", f"GET /api/jobs/{NOBODY}/stream", f"GET /api/jobs/{NOBODY}/download",
    f"POST /api/jobs/{NOBODY}/cancel", f"POST /api/jobs/{NOBODY}/download-ticket", f"DELETE /api/jobs/{NOBODY}",
    "DELETE /api/uploads/0000000000000000", "DELETE /api/datasets/0000000000000000",
    "GET /api/merge", "DELETE /api/library", "PUT /api/uploads"])
class TestWrongAddresses:
    def test_answer_is_json(self, have, request_line):
        method, path = request_line.split()
        wrong_method = path in ("/api/nope", "/api/merge", "/api/library", "/api/uploads")
        have.web.request(method, path).refused(404, *([405] if wrong_method else []))


# kind, fields to change (None: leave out), words of which one must be in the sentence or be the `field`
WRONG = [
    ("inspect", {"models": None}, ["models"]),
    ("inspect", {"models": "@vuln_hf"}, ["models"]),
    ("inspect", {"models": ["@vuln_hf"]}, ["models", "two"]),
    ("inspect", {"models": ["@vuln_hf", 5]}, ["models"]),
    ("inspect", {"models": ["@vuln_hf", "upload://nope"]}, ["models", "nope", "upload"]),
    ("inspect", {"base": "server://nope"}, ["base", "nope"]),
    ("inspect", {"name": ["x"]}, ["name"]),
    ("inspect", {"source_bases": ["@base"]}, ["source_bases"]),
    ("inspect", {"source_bases": [5, None]}, ["source_bases"]),
    ("merge", {"base": None}, ["base"]),
    ("merge", {"base": ""}, ["base"]),
    ("merge", {"method": "magic"}, ["method"]),
    ("merge", {"task": "nope"}, ["task"]),
    ("merge", {"weights": "1"}, ["weights"]),
    ("merge", {"weights": "a,b"}, ["weights"]),
    ("merge", {"weights": "0,0"}, ["weights"]),
    ("merge", {"weights": [1, None]}, ["weights"]),
    ("merge", {"weights": [1, 1, 1]}, ["weights"]),
    ("merge", {"trim_percentile": 150}, ["trim_percentile"]),
    ("merge", {"trim_percentile": "lots"}, ["trim_percentile"]),
    ("merge", {"trim_percentile": float("nan")}, ["trim_percentile", "number", "json"]),
    ("merge", {"drop_rate": 1}, ["drop_rate"]),
    ("merge", {"seed": -1}, ["seed"]),
    ("merge", {"seed": 1.5}, ["seed"]),
    ("merge", {"wudi_steps": 0}, ["wudi_steps"]),
    ("merge", {"wudi_lr": float("inf")}, ["wudi_lr", "number", "json"]),
    ("merge", {"pcb_ratio": 0}, ["pcb_ratio"]),
    ("merge", {"pcb_scope": "everywhere"}, ["pcb_scope"]),
    ("merge", {"encoder_only": "maybe"}, ["encoder_only"]),
    ("merge", {"source_bases": ["@base"]}, ["source_bases"]),
    ("merge", {"source_bases": [5, None]}, ["source_bases"]),
    ("merge", {"method": "architecture"}, ["eval_data"]),
    ("merge", {"method": "architecture", "eval_data": "dataset://nope"}, ["eval_data", "nope"]),
    ("evaluate", {"model": None}, ["model"]),
    ("evaluate", {"dataset_ref": None}, ["dataset"]),
    ("evaluate", {"dataset_ref": "bundled://nope"}, ["dataset", "nope"]),
    ("evaluate", {"dataset_ref": "@vuln_hf"}, ["dataset"]),
    ("evaluate", {"model": "@data"}, ["model"]),
    ("evaluate", {"task": "nope"}, ["task"]),
    ("evaluate", {"metric": "nope"}, ["metric"]),
    ("evaluate", {"head_from": "upload://nope"}, ["head_from", "nope"]),
    ("evaluate", {"batch_size": 0}, ["batch_size"]),
    ("evaluate", {"max_length": 0}, ["max_length"]),
    ("evaluate", {"limit": -1}, ["limit"]),
    ("export", {"model": "job://000000000000/merged"}, ["model", "job"]),
    ("export", {"format": "exe"}, ["format"]),
]
REF_FIELDS = [("inspect", "models"), ("inspect", "base"), ("inspect", "source_bases"),
              ("merge", "models"), ("merge", "base"), ("merge", "source_bases"),
              ("merge", "eval_data"), ("evaluate", "model"), ("evaluate", "dataset_ref"), ("evaluate", "head_from"),
              ("export", "model")]
OPTIONAL = [("inspect", "base"), ("inspect", "source_bases"), ("merge", "source_bases"), ("evaluate", "head_from"), ("merge", "task"),
            ("merge", "weights"), ("merge", "pcb_scope"), ("evaluate", "metric")]
OTHER_FIELDS = [("merge", "method"), ("merge", "task"), ("merge", "weights"), ("merge", "pcb_scope"),
                ("evaluate", "task"), ("evaluate", "metric"), ("export", "format")]
NASTY = ["--help", "-o", "--json-out=pwned", "$(touch pwned)", "; touch pwned", "`touch pwned`", "| touch pwned",
         "/etc/passwd", "../../etc/passwd", "file:///etc/passwd", "https://example.org/model", "~root", "a\nb", "a\x00b",
         "upload://", "upload://../uploads", "upload://_datasets", "server://../uploads", "job://../../x/merged", "bundled://../../server/app",
         "dataset://../..", "hf-dataset://../../etc", " ", "x" * 5000]


def filled(have, value):
    """Replace "@name" by the ref of that upload."""
    if isinstance(value, list):
        return [filled(have, v) for v in value]
    return getattr(have, value[1:]) if isinstance(value, str) and value[:1] == "@" else value


class TestWrongRequests:
    def test_name_of_a_job_is_only_a_name(self, have):
        name = """--json-out=pwned; $(touch pwned) `touch pwned` "it's" <b>größe</b>"""
        job = have.web.start("inspect", **have.good["inspect"], name=name)
        ended = have.web.finish(job)
        assert ended["name"] == name
        assert have.web.result(job)["verdict"] == "COMPATIBLE"
        found = [p for root in (have.server.home, have.server.code) for p in root.glob("**/pwned*")]
        assert not found, f"the name was run as a command: {found}"

    @pytest.mark.parametrize("way", ["test_file", "dataset", "Hub name, absolute", "Hub name, relative", "Hub name, plausible"])
    def test_tables_on_the_server_cannot_be_named(self, have, way):
        """Otherwise visitors evaluate on each other's data, or on any table of the server. The library that
        loads datasets from the Hub also takes a folder name, and prefers that when the folder exists."""
        folder = have.server.home / "private"
        relative = os.path.relpath(folder, have.server.code)
        change = {"test_file": {"test_file": str(folder / "rows.csv")}, "dataset": {"dataset": str(folder / "rows.csv")},
                  "Hub name, absolute": {"dataset_ref": f"hf-dataset://{folder}#split=train"},
                  "Hub name, relative": {"dataset_ref": f"hf-dataset://{relative}#split=train"},
                  "Hub name, plausible": {"dataset_ref": "hf-dataset://data/benchmarks#split=train"}}[way]
        body = {**have.good["evaluate"], "limit": 10, "max_length": 64, **change}
        if "dataset_ref" not in change:
            del body["dataset_ref"]
        answer = have.web.post("/api/evaluate", body)
        if answer.status == 202:
            job = have.web.wait(answer.json()["job_id"])
            assert job["status"] == "error", have.web.explain(job, "A visitor evaluated on a table of the server.")
        else:
            answer.refused(400, 404)

    @pytest.mark.parametrize("body", [b"", b"{", b"[]", b'"text"', b"null", b"\xff\xfe"], ids=repr)
    def test_body_that_is_not_an_object(self, have, body):
        for kind in have.good:
            have.web.request("POST", f"/api/{kind}", body, {"Content-Type": "application/json"}).refused(400)

    @pytest.mark.parametrize("kind, changes, about", WRONG,
                             ids=[f"{k} {', '.join(f'{f}={v}' for f, v in c.items())}" for k, c, _ in WRONG])
    def test_wrong_field_is_named_at_once(self, have, kind, changes, about):
        body = {**have.good[kind], **{field: filled(have, value) for field, value in changes.items()}}
        have.web.post(f"/api/{kind}", {k: v for k, v in body.items() if v is not None}).refused(400, about=about)

    @pytest.mark.parametrize("kind, field", [*REF_FIELDS, *OTHER_FIELDS],
                             ids=[f"{kind} {field}" for kind, field in [*REF_FIELDS, *OTHER_FIELDS]])
    def test_text_from_outside_is_never_taken_for_an_option_or_a_path(self, have, kind, field):
        body, accepted = dict(have.good[kind]), []
        if field == "eval_data":
            body["method"] = "architecture"
        for text in NASTY:
            if not text.strip() and (kind, field) in OPTIONAL:       # an empty box in a form may mean "not given"
                continue
            value = [have.vuln_hf, text] if field in ("models", "source_bases") else text
            answer = have.web.post(f"/api/{kind}", {**body, field: value})
            if answer.status == 202:
                accepted.append(text[:40])
            else:
                answer.refused(400, 404)
        assert not accepted, f"these were accepted as {field} of {kind}: {accepted}"

    @pytest.mark.skipif(os.geteuid() == 0, reason="root may write anywhere")
    def test_trouble_on_the_server_is_told_as_json_too(self, have, tiny):
        """The disk is full, or somebody changed the permissions of a folder."""
        uploads = have.server.home / "uploads"
        folders = [uploads, *(p for p in uploads.iterdir() if p.is_dir())]
        for folder in folders:
            folder.chmod(0o500)
        try:
            answer = have.web.upload("/api/datasets", {"rows.csv": (tiny / "single.csv").read_bytes()})
        finally:
            for folder in folders:
                folder.chmod(0o700)
        answer.refused(500, 503, 507)

    def test_health_is_quick_and_public(self, have):
        answer = have.web.get("/api/health").expect(200, {"ok": True, "version": str})
        config = have.web.get("/api/v1/config").expect(200, contract.CONFIG)
        assert config["version"].split()[-1] in answer["version"]

    @pytest.mark.parametrize("name", ["_datasets", "_hf_datasets", "_auth", ".", "..", "%2e%2e"])
    def test_folders_of_the_server_are_not_uploads(self, have, tiny, name):
        """The datasets of all visitors may lie in a folder next to the models. Nobody can delete it."""
        data = have.web.add_dataset((tiny / "single.csv").read_bytes())
        listed = [upload["ref"] for upload in have.web.get("/api/library").expect(200)["uploads"]]
        answer = have.web.delete(f"/api/uploads/{name}")
        left = [d["ref"] for d in have.web.get("/api/library").expect(200)["datasets"]["uploads"]]
        assert data in left, f"everybody's datasets are gone. {answer}"
        answer.refused(400, 404, 405)
        assert f"upload://{name}" not in listed, "a folder of the server is listed as if it were a model"

    def test_no_answer_contained_a_folder_of_the_server(self, have):
        assert not have.server.leaks, "answers that show server folders: " + json.dumps(have.server.leaks, indent=2)
