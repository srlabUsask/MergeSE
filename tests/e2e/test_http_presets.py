"""The examples on the page work, on a server that has the models they talk about."""
from __future__ import annotations

import json
import shutil

import pytest

from .harness import ROOT
from .web import FINISHED, visitor

# The fine-tuned clone detectors that the project's server offers, and tiny ones that take their places.
CHECKPOINTS = {"codebert_bcb": "clone_a", "codebert_clcdsa": "clone_b", "graphcodebert_bcb": "clone_b",
               "unixcoder_bcb": "clone_a", "unixcoder_clcdsa": "clone_b", "unixcoder_crosslang": "clone_a"}
HUB = {"microsoft/codebert-base": "base", "microsoft/graphcodebert-base": "base", "microsoft/unixcoder-base": "base",
       "mahdin70/codebert-devign-code-vulnerability-detector": "vuln_hf",
       "mrm8488/codebert-base-finetuned-detect-insecure-code": "vuln_hf_b"}


@pytest.fixture(scope="class")
def web(serve, tiny, tmp_path_factory):
    folder = tmp_path_factory.mktemp("installed")
    for name, model in CHECKPOINTS.items():
        shutil.copytree(tiny / "wide" / model, folder / "checkpoints" / name)
    for name, model in HUB.items():                          # as if they had been downloaded from the Hub
        stored = folder / "hf" / "hub" / f"models--{name.replace('/', '--')}"
        shutil.copytree(tiny / "wide" / model, stored / "snapshots" / ("0" * 40))
        (stored / "refs").mkdir()
        (stored / "refs" / "main").write_text("0" * 40)
    return visitor(serve(CHECKPOINTS=folder / "checkpoints", env={"HF_HOME": str(folder / "hf"), "HF_HUB_OFFLINE": None}))


class TestPresets:
    def test_installed_models_are_in_the_library(self, web):
        listed = {entry["ref"]: entry for entry in web.get("/api/library").expect(200)["server"]}
        assert set(listed) == {f"server://{name}" for name in CHECKPOINTS}
        for entry in listed.values():
            model = entry.get("model") or {}
            assert (model.get("has_head"), model.get("num_labels"), model.get("hidden_size")) == (True, 2, 48), entry

    def test_every_preset_runs(self, web, tiny):
        presets = web.get("/api/presets").expect(200)["presets"]
        written = json.loads((ROOT / "server" / "presets.json").read_text(encoding="utf-8"))["presets"]
        assert [preset["id"] for preset in presets] == [preset["id"] for preset in written], "examples are missing"
        rows = web.upload("/api/datasets", {"rows.csv": (tiny / "single.csv").read_bytes()}).ok()["ref"]
        started, problems = [], []
        for preset in presets:
            if str(preset["body"].get("dataset_ref")).startswith("hf-dataset://"):
                preset["body"]["dataset_ref"] = rows         # no test reaches the real Hub
            answer = web.post(f"/api/{preset['kind']}", preset["body"])
            if answer.status == 202:
                started.append((preset, answer.json()["job_id"]))
            else:
                problems.append(f"{preset['kind']} {preset['body']}: {answer}")
        for preset, job_id in started:
            job = web.wait(job_id, lambda job: job["status"] in FINISHED)
            if job["status"] != "done":
                problems.append(web.explain(job, f"This example does not work: {preset['body']}"))
        assert not problems, "\n".join(problems)
