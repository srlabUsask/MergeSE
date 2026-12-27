"""What a researcher does on the website, from the first upload to the clean-up, step by step over HTTP.

The journey runs twice: on a public server, where each visitor has a token, and on an open one for a group
that trusts each other. The steps are fixtures, so each test looks at one thing that should be true."""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import time
from types import SimpleNamespace

import pytest
import torch

from . import contract, models
from .test_cli_export import ask
from .web import Client, server_paths_in, started, unzip, visitor, well_formed_job, zipped

KINDS = ["inspect", "merge", "evaluate", "export"]
REPORTS = {"inspect": contract.INSPECT_REPORT, "merge": contract.MERGE_REPORT, "evaluate": contract.EVALUATE_REPORT,
           "export": contract.EXPORT_REPORT}


@pytest.fixture(scope="class")
def plan(request):
    """The class of the running tests, which says how this journey goes."""
    return request.cls


@pytest.fixture(scope="class")
def server(plan, serve):
    return serve(REQUIRE_AUTH=plan.auth)


@pytest.fixture(scope="class")
def me(server):
    return visitor(server)


@pytest.fixture(scope="class")
def folders(plan, tiny, tmp_path_factory):
    """The checkpoints on the researcher's own disk."""
    found = {name: tiny / "wide" / name for name in ("base", *plan.models)}
    if plan.head == "classifier_head.safetensors":
        mine = tmp_path_factory.mktemp("mine")
        found.update({name: models.with_safe_head(found[name], mine / name) for name in plan.models})
    return found


@pytest.fixture(scope="class")
def uploads(me, folders):
    return {name: me.upload("/api/uploads", {f"{name}.zip": zipped(folder)}, label=f"My {name} (v1.0) \u2013 größe")
            for name, folder in folders.items()}


@pytest.fixture(scope="class")
def dataset(plan, me, tiny):
    return me.upload("/api/datasets", {plan.rows: (tiny / plan.rows).read_bytes()}, label="Held-out rows")


@pytest.fixture(scope="class")
def refs(plan, uploads, dataset):
    return SimpleNamespace(models=[f"upload://{uploads[name].ok()['token']}" for name in plan.models],
                           base=f"upload://{uploads['base'].ok()['token']}",
                           dataset=f"dataset://{dataset.ok()['token']}")


@pytest.fixture(scope="class")
def jobs(plan, me, refs):
    """Run one job of each kind on the uploads and wait until they end, well or badly."""
    run = SimpleNamespace(bodies={}, answers={}, ids={}, ended={})

    def submit(kind, **body):
        run.bodies[kind] = {"name": f"my {kind}", **body}
        run.answers[kind] = me.post(f"/api/{kind}", run.bodies[kind])
        run.ids[kind] = run.answers[kind].expect(202)["job_id"]

    def wait(kind):
        run.ended[kind] = me.wait(run.ids[kind])

    submit("inspect", models=refs.models, base=refs.base)
    submit("merge", models=refs.models, base=refs.base, **plan.settings)
    wait("merge")
    merged = f"job://{run.ids['merge']}/merged"
    submit("evaluate", model=merged, dataset_ref=refs.dataset, task=plan.task)
    submit("export", model=merged, format=plan.format)
    for kind in ("inspect", "evaluate", "export"):
        wait(kind)
    return run


@pytest.fixture(scope="class")
def downloads(me, jobs, tmp_path_factory):
    """The merged and the exported model, downloaded and unpacked."""
    target, found = tmp_path_factory.mktemp("downloads"), {}
    for kind in ("merge", "export"):
        found[kind] = unzip(me.download(jobs.ids[kind]), target / kind)
    return found


@pytest.fixture(scope="class")
def deleted(me, jobs, uploads, refs, downloads):
    paths = [f"/api/jobs/{i}" for i in jobs.ids.values()]
    paths += [f"/api/uploads/{a.json()['token']}" for a in uploads.values()]
    paths += [f"/api/datasets/{refs.dataset[len('dataset://'):]}"]
    return {path: me.delete(path) for path in paths}


class Journey:
    auth: int
    models: tuple                       # two fine-tunes
    head: str                           # how these keep their classifier
    rows: str
    task: str
    settings: dict                      # of the merge
    format: str                         # of the export
    file: str                           # the exported file

    # ---- before the work

    def test_page_reads_its_settings_without_a_token(self, server):
        settings = Client(server).get("/api/v1/config").expect(200, contract.CONFIG)
        assert settings["require_auth"] == bool(self.auth)
        assert settings["limits"]["retention_hours"] == 48

    def test_library_offers_the_bundled_datasets_and_ideas(self, server):
        """On a public server this is what somebody sees who has no token yet."""
        library = Client(server).get("/api/library").expect(200, contract.LIBRARY)
        assert library["authenticated"] is not bool(self.auth)
        bundled = {d["ref"]: d for d in library["datasets"]["bundled"]}
        for name in ("bigclonebench", "clcdsa", "gptclonebench"):
            data = bundled[f"bundled://{name}"]
            assert (data["name"], data["rows"], data["kind"], data["task"]) == (name, 200, "pair", "clone_detection")
        assert library["suggestions"] == []             # this server has none of them, and downloads nothing

    def test_tasks_and_presets_are_public(self, server):
        assert Client(server).get("/api/tasks").status == 200
        presets = Client(server).get("/api/presets").json()["presets"]
        for preset in presets:
            assert not contract.departures(preset, contract.PRESET), preset
            assert "server://" not in json.dumps(preset["body"]), "a preset needs a model this server does not have"

    # ---- uploads

    def test_upload_tells_what_kind_of_model_it_is(self, uploads):
        for name, answer in uploads.items():
            data = answer.expect(answer.status, contract.UPLOAD)
            assert (data["ref"], data["label"]) == (f"upload://{data['token']}", f"My {name} (v1.0) \u2013 größe")
            model = data["model"]
            assert (model["model_type"], model["hidden_size"], model["num_hidden_layers"], model["vocab_size"]) == (
                "roberta", 48, 2, 42)
            assert model["has_head"] is (name != "base"), f"{name}: {model}"
            assert name == "base" or model["num_labels"] == 2, f"{name}: {model}"
            assert not [f for f in map(str, data["files"]) if "/." in f or f.startswith(".")], "internal files are listed"

    def test_dataset_upload_tells_what_is_in_it(self, dataset, tiny):
        data = dataset.expect(dataset.status, contract.DATASET)
        columns, _ = models.rows_of(tiny / self.rows)
        assert (data["ref"], data["label"], data["rows"]) == (f"dataset://{data['token']}", "Held-out rows", 120)
        assert data["columns"] == (["code1", "code2", "label"] if len(columns) == 2 else ["code", "label"])
        assert (data["kind"], data["label_counts"]) == ("pair" if len(columns) == 2 else "single", {"0": 60, "1": 60})
        assert columns[0][0][:30] in json.dumps(data["rows_preview"]), "the preview does not show the first row"

    def test_library_lists_my_things(self, me, uploads, dataset, jobs, refs):
        library = me.get("/api/library").expect(200, contract.LIBRARY)
        assert library["authenticated"] is True
        listed = {entry["ref"]: entry for entry in library["uploads"]}
        assert set(listed) == {*refs.models, refs.base}, "not exactly the three models that I uploaded"
        for answer in uploads.values():
            mine = answer.json()
            entry = listed[f"upload://{mine['token']}"]
            assert (entry["label"], entry["model"]) == (mine["label"], mine["model"])
            assert 47 * 3600 < entry["expires_at"] - time.time() < 49 * 3600
        [entry] = library["datasets"]["uploads"]
        assert (entry["ref"], entry["label"], entry["rows"], entry["label_counts"]) == (
            refs.dataset, "Held-out rows", 120, {"0": 60, "1": 60})
        merged = [e for e in library["jobs"] if e["ref"] == f"job://{jobs.ids['merge']}/merged"]
        assert merged and merged[0]["model"]["has_head"] is True, library["jobs"]
        assert "my merge" in merged[0]["label"], f"the label does not say which merge this is: {merged[0]['label']}"

    # ---- jobs

    @pytest.mark.parametrize("kind", KINDS)
    def test_job_tells_the_whole_story(self, me, jobs, kind):
        submitted, job = started(jobs.answers[kind]), jobs.ended[kind]
        assert job["status"] == "done", me.explain(job, "This job should have worked.")
        assert submitted["id"] == job["id"] and submitted["status"] in ("pending", "running")
        well_formed_job(job)
        assert (job["kind"], job["name"]) == (kind, f"my {kind}")
        assert (job["queue_position"], job["stage"], job["error"], job["exit_code"], job["has_result"]) == (
            None, None, None, 0, True)
        assert time.time() - 600 < job["created_at"] <= job["started_at"] <= job["finished_at"] <= time.time()
        for setting, value in jobs.bodies[kind].items():
            assert setting == "name" or job["params"].get(setting) == value, f"{setting}: {job['params']}"
        assert not contract.departures(job["summary"], contract.SUMMARY[kind], "summary")

    def test_merge_offers_its_output_for_the_next_step(self, jobs):
        output = jobs.ended["merge"].get("output")
        assert output, "the finished merge does not say where its output is"
        assert output["ref"] == f"job://{jobs.ids['merge']}/merged"
        assert output["can_evaluate"] is True and output["size"] > 100_000

    @pytest.mark.parametrize("kind", KINDS)
    def test_command_can_be_pasted_into_a_terminal(self, jobs, refs, kind):
        command = jobs.ended[kind].get("cli") or "(the job does not tell its command)"
        settings = {"inspect": [], "merge": [self.settings["method"]], "evaluate": [self.task], "export": [self.format]}[kind]
        assert command.startswith(f"mergese {kind} ") and "\n" not in command, command
        assert not [setting for setting in settings if setting not in command], command
        # Names that only this server knows would mean nothing there. A file or folder appears as ./name.
        files = {"inspect": len(refs.models) + 1, "merge": len(refs.models) + 1, "evaluate": 2, "export": 1}[kind]
        assert "://" not in command and len({word for word in shlex.split(command) if word.startswith("./")}) == files, command

    def test_job_list_starts_with_the_newest(self, me, jobs):
        listed = me.get("/api/jobs").expect(200, {"jobs": [contract.JOB]})["jobs"]
        assert [job["id"] for job in listed] == [jobs.ids[kind] for kind in ("export", "evaluate", "merge", "inspect")]

    @pytest.mark.parametrize("kind", KINDS)
    def test_result_is_the_report_with_refs_for_names(self, me, jobs, refs, kind):
        answer = me.get(f"/api/jobs/{jobs.ids[kind]}/result").expect(200, contract.RESULT)
        assert not contract.departures(answer["result"], REPORTS[kind])
        wanted = {"inspect": [*refs.models, refs.base], "merge": [*refs.models, refs.base],
                  "evaluate": [refs.dataset], "export": []}[kind]
        text = json.dumps(answer["result"])
        assert not [ref for ref in wanted if ref not in text], text

    def test_log_and_live_log_say_the_same(self, me, jobs):
        job_id = jobs.ids["merge"]
        log = me.get(f"/api/jobs/{job_id}/log")
        assert log.status == 200 and log.headers["content-type"].startswith("text/plain")
        *lines, (event, end) = me.listen(job_id)
        assert (event, json.loads(end)["status"]) == ("end", "done")
        assert [json.loads(data)["line"].rstrip() for _, data in lines] == [
            line.rstrip() for line in log.body.decode().split("\n")[:len(lines)]]
        assert lines

    # ---- results

    def test_merged_model_is_the_right_one(self, folders, downloads):
        base, *pair = (models.read(folders[name]) for name in ("base", *self.models))
        result = models.read(downloads["merge"])
        wrong = models.differences(result.encoder, models.expected_encoder(base, pair, models.weighted_mean, [3, 1]))
        assert not wrong, f"the encoder is not the weighted mean: {wrong[:3]}"
        wrong = models.differences(result.head or {}, models.expected_head(pair, models.weighted_mean, [3, 1]))
        assert not wrong, f"the classifier is not the weighted mean: {wrong[:3]}"

    def test_the_report_fits_the_files_next_to_it(self, downloads):
        """The server takes its own folders out of them after the merge. The report still had the checksums of before, and so
        MergeSE took a downloaded model for one that somebody had worked on."""
        folder, own = downloads["merge"], "merge_report.json"
        about = json.loads((folder / own).read_text())
        files = {f.name: (f.stat().st_size, hashlib.sha256(f.read_bytes()).hexdigest()) for f in folder.iterdir() if f.name != own}
        assert {f["name"]: (f["size"], f["sha256"]) for f in about["files"]} == files
        assert about["size"] == sum(size for size, _ in files.values())
        # Both call the models by the names that they have for people.
        for text in (json.dumps(about, ensure_ascii=False), (folder / "README.md").read_text(encoding="utf-8")):
            assert "-gr\u00f6\u00dfe" in text and not re.search(r"(?<![\w/])in/", text)

    def test_evaluation_is_right(self, me, jobs, downloads, tiny):
        result, summary = me.result(jobs.ids["evaluate"]), jobs.ended["evaluate"].get("summary")
        assert result["accuracy"] == pytest.approx(models.accuracy(downloads["merge"], tiny / self.rows))
        assert result["accuracy"] > 0.95 and result["n_examples"] == 120
        numbers = {k: v for k, v in summary.items() if k not in ("warnings", "notes", "positive_class")}
        assert numbers and {k: result[k] for k in numbers} == numbers
        assert (summary["notes"], summary["warnings"]) == (result["warnings"], len(result["warnings"]))

    def test_exported_model_answers_like_the_merged_one(self, downloads, tiny):
        texts = [column[:5] for column in models.rows_of(tiny / self.rows)[0]]
        answer = ask(downloads["export"] / self.file, self.format, models.tokenise(downloads["merge"], texts, 512))
        torch.testing.assert_close(answer, models.logits(downloads["merge"], texts), atol=1e-3, rtol=0)

    def test_download_link_works_without_a_header(self, server, me, jobs):
        """A browser cannot add a header to a download, so it asks for a ticket first."""
        path = f"/api/jobs/{jobs.ids['merge']}/download"
        ticket = me.post(f"{path}-ticket").expect(200, contract.TICKET)
        assert 5 < (ticket["expires_at"] - time.time()) / 3600 < 7, "a ticket is good for six hours"
        assert ticket["url"].startswith("/api/jobs/"), ticket["url"]
        answer = Client(server).get(ticket["url"])
        assert answer.status == 200 and answer.body[:2] == b"PK", answer
        if self.auth:
            assert me.token not in ticket["url"], "the link reveals the visitor's token"
            Client(server).get(path).refused(401)
            Client(server).get(path, ticket="wrong").refused(401, 403)
            other_job = f"/api/jobs/{jobs.ids['export']}/download?{ticket['url'].partition('?')[2]}"
            Client(server).get(other_job).refused(401, 403, 404)

    def test_downloads_do_not_reveal_folders_of_the_server(self, me, server, jobs, downloads):
        found = {}
        for kind, folder in downloads.items():
            for file in (f for f in sorted(folder.rglob("*")) if f.is_file()):
                for leak in server_paths_in(server, file.read_bytes()):
                    found.setdefault(f"{kind}: {file.relative_to(folder)}", leak)
        assert not found, "files made for the user contain folder names of the server: " + json.dumps(found, indent=2)

    @pytest.mark.parametrize("kind", ["inspect", "evaluate"])
    def test_job_without_files_has_a_clean_download_or_none(self, server, me, jobs, tmp_path, kind):
        answer = me.get(f"/api/jobs/{jobs.ids[kind]}/download")
        if answer.status != 200:
            answer.refused(400, 404, 409)
            return
        folder = unzip(answer.body, tmp_path)
        internal = [str(f.relative_to(tmp_path)) for f in tmp_path.rglob("*") if f.name.startswith(".")]
        leaks = [leak for f in folder.rglob("*") if f.is_file() for leak in server_paths_in(server, f.read_bytes())]
        assert not internal and not leaks, f"internal files: {internal}; server folders: {leaks[:2]}"

    # ---- the clean-up comes last

    def test_everything_can_be_deleted(self, server, me, jobs, refs, deleted):
        for answer in deleted.values():
            assert answer.status in (200, 204), answer
        for path in deleted:
            me.delete(path).refused(404)
        library = me.get("/api/library").json()
        assert not (library["uploads"] or library["jobs"] or library["datasets"]["uploads"]), library
        assert me.get("/api/jobs").json() == {"jobs": []}
        me.get(f"/api/jobs/{jobs.ids['merge']}/result").refused(404)
        names = [path.rpartition("/")[2] for path in deleted]
        left = [p for p in server.home.rglob("*") if any(name in p.name for name in names)]
        assert not left, f"deleted things are still on the disk: {left}"

    def test_no_answer_contained_a_folder_of_the_server(self, server):
        assert not server.leaks, "answers that show server folders: " + json.dumps(server.leaks, indent=2)


class TestSignedInVisitor(Journey):
    auth, models, head = 1, ("clone_a", "clone_b"), "classifier_head.safetensors"
    rows, task, format, file = "pairs.csv", "clone_detection", "onnx", "model.onnx"
    settings = {"method": "average", "weights": "3,1"}


class TestOpenServer(Journey):
    auth, models, head = 0, ("vuln_hf", "vuln_hf_b"), "inside the model"
    rows, task, format, file = "single.csv", "vulnerability_detection", "torchscript", "model.pt"
    settings = {"method": "average", "weights": "3,1"}
