"""Models from the Hugging Face Hub: people type a name, and the server fetches the model for them."""
from __future__ import annotations

import os
import shutil
import time

import pytest

from . import models
from .hub import Hub
from .web import install, visitor

CLONES = ["tiny-org/clone-a", "tiny-org/clone-b"]


@pytest.fixture(scope="class")
def hub(tiny, tmp_path_factory):
    """The encoder is stored like the real microsoft/codebert-base, which has no safetensors file."""
    encoder = models.as_bin(tiny / "base", tmp_path_factory.mktemp("hub") / "encoder", old_format=True)
    repos = {"tiny-org/encoder": encoder, CLONES[0]: tiny / "clone_a", CLONES[1]: tiny / "clone_b",
             "tiny-org/endless": tiny / "clone_a", "tiny-org/enormous": tiny / "clone_a"}
    with Hub(repos, slow={CLONES[0]: 1.5, "tiny-org/endless": 300}, sizes={"tiny-org/enormous": 80 * 1024 ** 3}) as hub:
        yield hub


@pytest.fixture(scope="class")
def web(serve, hub):
    return visitor(serve(MAX_CONCURRENT=1, env={"HF_ENDPOINT": hub.url, "HF_HUB_OFFLINE": None}))


class TestHubModels:
    def test_the_page_knows_that_names_work(self, web):
        assert web.get("/api/v1/config").expect(200)["features"]["hub_models"] is True

    def test_models_are_downloaded_and_merged(self, web, hub):
        job, stages = web.start("merge", models=CLONES, base="tiny-org/encoder", method="average"), []
        web.wait(job, lambda now: stages.append(now.get("stage")) or now["status"] in ("done", "error", "cancelled"))
        web.finish(job)
        assert "downloading" in stages, f"nobody tells the visitor why it takes so long: {sorted(set(map(str, stages)))}"
        result = web.result(job)
        assert (result["base"], [m["model"] for m in result["models"]]) == ("tiny-org/encoder", CLONES)
        assert result["can_evaluate"] is True

    def test_second_time_nothing_is_downloaded(self, web, hub):
        before = [len(hub.downloads(name)) for name in CLONES]
        assert all(before), f"the models were never downloaded from {hub.url}: {hub.requests[-5:]}"
        web.finish(web.start("inspect", models=CLONES, base="tiny-org/encoder"))
        assert [len(hub.downloads(name)) for name in CLONES] == before

    def test_cancel_while_downloading(self, web, hub):
        job = web.start("inspect", models=["tiny-org/endless", CLONES[0]])
        web.wait(job, lambda now: (hub.sending and now["stage"] == "downloading") or now["status"] == "error", timeout=30)
        assert hub.sending, web.explain(web.job(job), "The download did not start.")
        web.post(f"/api/jobs/{job}/cancel").expect(200)
        assert web.wait(job, timeout=10)["status"] == "cancelled"
        deadline = time.monotonic() + 10
        while hub.sending:
            assert time.monotonic() < deadline, "the server goes on downloading for a cancelled job"
            time.sleep(0.1)

    @pytest.mark.parametrize("name, about", [("tiny-org/no-such-model", ["no-such-model"]),
                                             ("tiny-org/enormous", ["large", "big", "limit", "GB"])])
    def test_model_that_cannot_be_used(self, web, hub, name, about):
        answer = web.post("/api/inspect", {"models": [name, CLONES[0]]})
        if answer.status == 202:
            job = web.wait(answer.json()["job_id"], timeout=30)
            assert job["status"] == "error"
            sentence = job["error"]
            assert any(word.lower() in sentence.lower() for word in about), sentence
            assert "Traceback" not in sentence and hub.url not in sentence, sentence
        else:
            answer.refused(400, 404, 413, about=about)
        assert not [file for file in hub.downloads(name) if file.endswith(("bin", "safetensors"))]


class TestVersions:
    """What the Hub holds changes, and it is not always there."""

    @pytest.fixture(scope="class")
    @classmethod
    def hub(cls, tiny):
        repos = {name: tiny / "vuln_hf" for name in ("lab/detector", "lab/broken", "lab/secret", "lab/gated")}
        with Hub(repos) as hub:
            yield hub

    @pytest.fixture(scope="class")
    @classmethod
    def server(cls, serve, hub):
        return serve(REQUIRE_AUTH=1, env={"HF_ENDPOINT": hub.url, "HF_HUB_OFFLINE": None})

    @pytest.fixture(scope="class")
    @classmethod
    def web(cls, server):
        return visitor(server)

    @pytest.fixture(scope="class")
    @classmethod
    def rows(cls, web, tiny):
        return web.add_dataset((tiny / "single.csv").read_bytes())

    def evaluate(self, web, rows, model="lab/detector"):
        job = web.start("evaluate", model=model, dataset_ref=rows, task="vulnerability_detection")
        web.finish(job)
        return web.result(job), web.get(f"/api/jobs/{job}/log").body.decode()

    def test_a_new_version_is_noticed(self, web, hub, rows, tiny, tmp_path):
        """The first download was used for good. Nobody was told that the Hub had something newer."""
        for folder in (tiny / "vuln_hf", models.undecided(tiny / "vuln_hf", tmp_path / "new")):
            hub.repos["lab/detector"] = folder
            result, log = self.evaluate(web, rows)
            assert result["accuracy"] == pytest.approx(models.accuracy(folder, tiny / "single.csv"))
            version = hub.commit("lab/detector")
            assert result["hub_versions"] == {"lab/detector": version} and f"lab/detector is version {version[:7]}" in log

    def test_without_the_hub_the_last_version_is_used(self, web, hub, rows):
        before, _ = self.evaluate(web, rows)
        hub.away = True
        try:
            result, log = self.evaluate(web, rows)
        finally:
            hub.away = False
        assert result["accuracy"] == before["accuracy"]
        assert [w for w in result["warnings"] if "lab/detector" in w and "newer version" in w], result["warnings"]

    def test_a_download_with_a_missing_file_does_not_count(self, web, hub, rows, tiny):
        """The weights were there, so the model counted as complete. Without some of its small files it read code in
        another way, and all later jobs gave wrong scores without a word."""
        hub.broken = {"tokenizer_config.json"}
        try:
            job = web.wait(web.start("evaluate", model="lab/broken", dataset_ref=rows, task="vulnerability_detection"), timeout=90)
        finally:
            hub.broken = set()
        assert job["status"] == "error" and "Hugging Face" in job["error"], job
        result, _ = self.evaluate(web, rows, "lab/broken")
        assert result["accuracy"] == pytest.approx(models.accuracy(tiny / "vuln_hf", tiny / "single.csv"))
        assert result["warnings"] == [] and "tokenizer_config.json" in hub.downloads("lab/broken")

    @pytest.mark.parametrize("name, words", [("lab/secret", "not found"), ("lab/gated", "not open to everybody")])
    def test_what_only_the_operator_may_read_stays_closed(self, web, server, hub, rows, tiny, tmp_path, name, words):
        """Models in the operator's own cache could be used, and taken home, by everybody who typed their names."""
        {"lab/secret": hub.private, "lab/gated": hub.gated}[name].add(name)
        folder = server.home / "hf" / "hub" / f"models--{name.replace('/', '--')}"
        (folder / "refs").mkdir(parents=True)
        (folder / "refs" / "main").write_text(hub.commit(name))
        shutil.copytree(tiny / "vuln_hf", folder / "snapshots" / hub.commit(name))
        job = web.wait(web.start("export", model=name, format="huggingface"), timeout=60)
        assert job["status"] == "error" and words in job["error"], job
        # An uploaded model without a tokenizer can name it as its base, and an export brings the tokenizer of the base along.
        model = web.add_model(self.without_tokenizer(tiny, tmp_path, name))
        job = web.wait(web.start("export", model=model, format="huggingface"), timeout=60)
        assert job["status"] == "error" and "tokenizer" in job["error"], job

    @staticmethod
    def without_tokenizer(tiny, folder, base):
        model = models.with_config(tiny / "vuln_hf", folder / "bare", _name_or_path=base)
        (model / "tokenizer.json").unlink()
        return model

    def test_the_tokenizer_of_the_base_is_fetched(self, web, hub, rows, tiny, tmp_path):
        """Many training scripts save a model without its tokenizer. Then the one of its base does it."""
        hub.repos["lab/base"] = tiny / "vuln_hf"
        model = web.add_model(self.without_tokenizer(tiny, tmp_path, "lab/base"))
        result, log = self.evaluate(web, rows, model)
        assert result["accuracy"] == pytest.approx(models.accuracy(tiny / "vuln_hf", tiny / "single.csv"))
        assert result["hub_versions"] == {"lab/base": hub.commit("lab/base")}
        assert "model.safetensors" not in hub.downloads("lab/base") and "tokenizer.json" in hub.downloads("lab/base")


def test_a_folder_in_any_script_where_the_system_does_not_write_utf_8(serve, tiny, tmp_path):
    """The server has its names in another form there than the program that downloads. It did not find what that had brought."""
    with Hub({"lab/detector": tiny / "vuln_hf"}) as hub:
        server = serve(env={"HF_ENDPOINT": hub.url, "HF_HUB_OFFLINE": None, "HF_HOME": str(tmp_path / "F\u00fcr alle \u6a21\u578b"),
                            "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"})
        web = visitor(server)
        rows = web.add_dataset((tiny / "single.csv").read_bytes())
        for _ in "a new model", "one that is here already":
            job = web.start("evaluate", model="lab/detector", dataset_ref=rows, task="vulnerability_detection")
            web.finish(job)
            assert web.result(job)["accuracy"] == pytest.approx(models.accuracy(tiny / "vuln_hf", tiny / "single.csv"))
        assert hub.downloads("lab/detector").count("model.safetensors") == 1


def test_the_code_in_a_folder_whose_name_is_not_utf_8(serve, tiny, tmp_path):
    """The server starts there if its data is somewhere else. Then the program that downloads did not start."""
    folder = tmp_path / os.fsdecode(b"Mod\xe8les")
    try:
        folder.mkdir()
    except OSError:
        pytest.skip("this system has no such names")
    with Hub({"lab/detector": tiny / "vuln_hf"}) as hub:
        web = visitor(serve(code=install(folder / "MergeSE"), env={"HF_ENDPOINT": hub.url, "HF_HUB_OFFLINE": None}))
        rows = web.add_dataset((tiny / "single.csv").read_bytes())
        job = web.start("evaluate", model="lab/detector", dataset_ref=rows, task="vulnerability_detection")
        web.finish(job)
        assert web.result(job)["accuracy"] == pytest.approx(models.accuracy(tiny / "vuln_hf", tiny / "single.csv"))


def test_a_model_that_a_script_loaded_before(serve, tiny):
    """On your own computer the server shares the cache with your scripts. from_pretrained() leaves config.json and the weights
    there, which counted as the whole model: "has no tokenizer", although it has one on the Hub."""
    with Hub({"lab/detector": tiny / "vuln_hf"}) as hub:
        server = serve(env={"HF_ENDPOINT": hub.url, "HF_HUB_OFFLINE": None})
        web, folder = visitor(server), server.home / "hf" / "hub" / "models--lab--detector"
        for part in ("refs", f"snapshots/{hub.commit('lab/detector')}"):
            (folder / part).mkdir(parents=True)
        (folder / "refs" / "main").write_text(hub.commit("lab/detector"))
        for name in ("config.json", "model.safetensors"):
            shutil.copy(tiny / "vuln_hf" / name, folder / "snapshots" / hub.commit("lab/detector"))
        rows = web.add_dataset((tiny / "single.csv").read_bytes())
        job = web.start("evaluate", model="lab/detector", dataset_ref=rows, task="vulnerability_detection")
        web.finish(job)
        assert web.result(job)["accuracy"] == pytest.approx(models.accuracy(tiny / "vuln_hf", tiny / "single.csv"))
        assert "tokenizer.json" in hub.downloads("lab/detector") and "model.safetensors" not in hub.downloads("lab/detector")
