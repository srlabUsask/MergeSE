"""The less usual requests, each run to its end: an encoder with a borrowed classifier, other base models,
a search on one's own rows, a part of a dataset."""
from __future__ import annotations

import shlex
from types import SimpleNamespace

import pytest

from . import models
from .harness import mergese
from .web import unzip, visitor


@pytest.fixture(scope="class")
def work(serve, tiny, tmp_path_factory):
    """Submit everything at once. The two jobs that need the encoder follow when it is there."""
    web = visitor(serve(REQUIRE_AUTH=1))
    a, b, base = web.add_models(tiny, "vuln_hf", "vuln_hf_b", "base")
    folders = tmp_path_factory.mktemp("models")
    broken = web.add_model(models.damaged(tiny / "vuln_hf", folders / "damaged"))
    worse = models.damaged(tiny / "clone_b", folders / "damaged_b")
    clones = [web.add_model(models.with_safe_head(folder, folders / name))
              for folder, name in ((tiny / "clone_a", "clone_a"), (worse, "worse"))]
    data = web.add_dataset((tiny / "single.csv").read_bytes())
    pair, rows = {"models": [a, b], "base": base}, {"dataset_ref": data, "task": "vulnerability_detection"}
    jobs = {
        "encoder": web.start("merge", **pair, method="average", encoder_only=True),
        "other base": web.start("merge", **pair, method="ties", trim_percentile=0, source_bases=[None, base]),
        "search": web.start("merge", models=[a, b], base=broken, method="architecture", eval_data=data, eval_limit=40),
        "search on a sample": web.start("merge", models=clones, base=clones[1], method="architecture", eval_limit=20,
                                        eval_data="bundled://bigclonebench", eval_max_length=64),
        "part": web.start("evaluate", model=a, **rows, limit=40, batch_size=8, max_length=64, metric="macro"),
        "no base": web.start("inspect", models=[a, b]),
        "own bases": web.start("inspect", **pair, source_bases=[None, a])}
    web.finish(jobs["encoder"])
    encoder = f"job://{jobs['encoder']}/merged"
    jobs["borrowed"] = web.start("evaluate", model=encoder, head_from=a, **rows)
    web.finish(jobs["search"])
    jobs["same rows"] = web.start("evaluate", model=f"job://{jobs['search']}/merged", **rows)
    refused = web.post("/api/evaluate", {"model": encoder, **rows})
    if refused.status == 202:
        jobs["no classifier"] = refused.json()["job_id"]
    return SimpleNamespace(web=web, a=a, base=base, data=data, jobs=jobs, encoder=encoder, refused=refused,
                           folder=tmp_path_factory.mktemp("encoder"), checkpoints=folders)


def result(work, name) -> dict:
    work.web.finish(work.jobs[name])
    return work.web.result(work.jobs[name])


class TestOptions:
    def test_encoder_without_classifier_says_so(self, work):
        assert work.web.job(work.jobs["encoder"])["output"]["can_evaluate"] is False
        assert result(work, "encoder")["head"]["status"] == "none"

    def test_encoder_alone_cannot_be_evaluated(self, work):
        if work.refused.status != 202:
            work.refused.refused(400, about=["classifier", "head_from"])
            return
        job = work.web.wait(work.jobs["no classifier"])
        assert job["status"] == "error", "an encoder without a classifier got a score; its answers are random"
        assert "classifier" in job["error"].lower(), job["error"]

    def test_borrowed_classifier(self, work, tiny):
        report = result(work, "borrowed")
        encoder = unzip(work.web.download(work.jobs["encoder"]), work.folder / "download")
        assert report["accuracy"] == pytest.approx(models.accuracy(encoder, tiny / "single.csv", head_from=tiny / "vuln_hf"))
        assert report["accuracy"] > 0.9 and report["head"] == f"from:{work.a}"

    def test_bases_that_differ_are_named_in_the_report(self, work):
        report = result(work, "other base")
        assert work.base in str(report["models"][1]["source_base"])
        assert report["parameters"]["trim_percentile"] == 0

    def test_a_check_compares_each_model_with_its_own_base(self, work):
        report = result(work, "own bases")
        assert [m["source_base"] for m in report["models"]] == [work.base, work.a] and len(report["pairs"]) == 1

    def test_search_uses_my_own_rows(self, work):
        report = result(work, "search")
        assert (report["parameters"]["eval_data"], report["parameters"]["eval_limit"]) == (work.data, 40)
        assert report["can_evaluate"] is True

    def test_the_model_card_says_how_to_make_a_layer_swap_again(self, work):
        """It named the file bigclonebench.csv, which nobody but this server has."""
        assert result(work, "search on a sample")["parameters"]["eval_data"] == "bundled://bigclonebench"
        made = unzip(work.web.download(work.jobs["search on a sample"]), work.folder / "swap")
        command, = (line for line in (made / "README.md").read_text().splitlines() if line.startswith("    mergese merge "))
        here = work.folder / "elsewhere"
        here.mkdir()
        for name in "clone_a", "worse":
            (here / name).symlink_to(work.checkpoints / name)
        again = mergese(*shlex.split(command)[1:], cwd=here)
        assert again.code == 0, again.out
        assert (here / "merged/model.safetensors").read_bytes() == (made / "model.safetensors").read_bytes()

    def test_rows_that_chose_the_layers_are_no_test(self, work):
        report = result(work, "same rows")
        assert report["layers_chosen_on_this_data"] is True
        assert any("too good" in w and "were chosen because they scored well" in w for w in report["warnings"]), report
        assert result(work, "borrowed")["layers_chosen_on_this_data"] is False

    def test_part_of_a_dataset(self, work):
        report = result(work, "part")
        assert (report["n_examples"], report["mode"], report["accuracy"]) == (40, "macro", 1.0)

    def test_comparison_without_a_base(self, work):
        report = result(work, "no base")
        assert report["base"] is None and len(report["models"]) == 2 and report["reasons"]
