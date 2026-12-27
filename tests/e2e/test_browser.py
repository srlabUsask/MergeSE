"""The page in a real browser, on a real server: what people do, and what can go wrong meanwhile."""
from __future__ import annotations

import csv
import io
import itertools
import json
import os
import re
import shlex
import shutil
import subprocess
import time
import zipfile
from functools import partial

import pytest

from . import models
from .browser import JOB_DONE, VIEWS, Tab, expect, hold, launch, middle_of, pick, playwright, save, wait_for
from .harness import PYTHON, user_env
from .models import damaged, smaller_model, with_config
from .web import Client, visitor

MODELS = ("base", "vuln_hf", "vuln_hf_b", "clone_a", "commit_hf")
LONG = {"method": "wudi", "wudi_steps": 100_000}         # runs until somebody cancels it
ANSWER_WHEN_TOLD = """
const send = XMLHttpRequest.prototype.send;
XMLHttpRequest.prototype.send = function (body) {
  const { onload } = this;
  this.onload = () => { window.answer = () => onload.call(this); };
  send.call(this, body);
};"""                                                      # everything is sent, and the server is still looking at it
WORDS_ON_TWO_LINES = """(place) => {
  const texts = document.createTreeWalker(place, NodeFilter.SHOW_TEXT), broken = [];
  while (texts.nextNode()) {
    const text = texts.currentNode, range = document.createRange();
    if (!text.parentNode.closest("pre")) for (const word of text.data.matchAll(/[a-z0-9]+/gi)) {
      range.setStart(text, word.index);
      range.setEnd(text, word.index + word[0].length);
      if ([...range.getClientRects()].filter((line) => line.width).length > 1) broken.push(word[0]);
    }
  }
  return broken;
}"""
SEEN_AND_SPOKEN = """() => {
  const seen = (e) => ((e.labels || []).length
    ? [...e.labels[0].childNodes].filter((part) => !part.contains(e)).map((part) => part.textContent).join(" ")
    : e.innerText);
  return [...document.querySelectorAll(":is(a, button, input, select)[aria-label]")]
    .filter((e) => e.checkVisibility()).map((e) => [seen(e), e.getAttribute("aria-label")]);
}"""
ADMIN = "an-administrator-token-for-these-tests"
EXPIRED = "Files are deleted 48 hours after they were last used, so it may have expired."
DROP_A_FOLDER = """zone => {
const file = (path) => ({ isFile: true, fullPath: path, file: (ok) => ok(new File(["x"], path.split("/").pop())) });
const closed = new DOMException("closed", "NotReadableError");
const folder = (path, ...parts) => ({ fullPath: path, createReader: () => ({
  readEntries: (ok, no) => (parts[0] === "closed" ? no(closed) : ok(parts.shift() || [])) }) });
const run = folder("/run", [file("/run/config.json"), file("/run/model.safetensors")],
  [folder("/run/private", "closed"), file("/run/tokenizer.json"),
    folder("/run/checkpoint-500", [file("/run/checkpoint-500/config.json")])]);
const drop = new Event("drop", { cancelable: true });
Object.defineProperty(drop, "dataTransfer", { value: { files: [], items: [{ webkitGetAsEntry: () => run }] } });
zone.dispatchEvent(drop);
}"""                                                        # tests cannot drop a real one, so this only looks like it
READ_WHEN_TOLD = """(() => {
  const told = new Promise((go) => { window.readNow = go; });
  const read = Blob.prototype.stream;
  Blob.prototype.stream = function () {
    const real = read.call(this).getReader();
    return { getReader: () => ({ read: async () => { await told; return real.read(); } }) };
  };
})()"""                                                     # a slow drive
LET_THE_VISIT_EXPIRE = """() => [['mergese.visitor', 'expires_at'], ['mergese_token', 'exp']].forEach(([name, until]) => {
    localStorage[name] = JSON.stringify({ ...JSON.parse(localStorage[name]), [until]: 1 }); })"""
NO_CLIPBOARD_FUNCTION = "Object.defineProperty(Navigator.prototype, 'clipboard', { get: () => undefined });"


# ---- fixtures ----------------------------------------------------------------------------------------

@pytest.fixture(scope="session")
def browser():
    with playwright.sync_playwright() as p:
        running = launch(p)
        yield running
        running.close()


@pytest.fixture(scope="class")
def server(request, serve, tiny):
    """One server for the tests of a class, with some models of its own. `settings` says how it is set up."""
    server = serve(**getattr(request.cls, "settings", {}))
    for name in MODELS:
        shutil.copytree(tiny / "wide" / name, server.home / "checkpoints" / name)
    return server


@pytest.fixture
def new_tab(browser, server):
    """Opens tabs, and fails the test when one of them had an error that the test did not announce."""
    tabs, together = [], server.env.get("MERGESE_REQUIRE_AUTH") != "1"      # where nobody signs in, all have one workspace
    before = in_the_workspace(server) if together else []

    def open_tab(**options) -> Tab:
        tabs.append(Tab(browser, server.port, **options))
        return tabs[-1]
    yield open_tab
    surprises = [s for tab in tabs for s in tab.surprises()]
    for tab in tabs:
        tab.close()
    # The next test must not find what this one made. The last request of a page may arrive while this looks for it.
    while made := [address for address in in_the_workspace(server) if address not in before] if together else []:
        for address in made:
            me = visitor(server)
            if address.startswith("jobs/"):
                me.post(f"/api/{address}/cancel")
                while (answer := me.get(f"/api/{address}")).status == 200 and answer.json()["status"] in ("pending", "running"):
                    time.sleep(0.05)
            answer = me.delete(f"/api/{address}")
            assert answer.status in (200, 404, 409), answer     # 409: a job that came meanwhile needs it
    assert not surprises, "The browser reported:\n" + "\n".join(surprises)


def in_the_workspace(server) -> list:
    """The addresses of all jobs and uploads. The jobs come first, because they need the uploads."""
    jobs, files = visitor(server).get("/api/jobs").ok()["jobs"], visitor(server).get("/api/library").ok()
    uploads = {"uploads": files["uploads"], "datasets": files["datasets"]["uploads"]}
    return [*(f"jobs/{job['id']}" for job in jobs),
            *(f"{kind}/{upload['ref'].partition('://')[2]}" for kind, those in uploads.items() for upload in those)]


@pytest.fixture
def tab(new_tab):
    return new_tab()


def as_visitor(server, tab):
    """The same person outside the browser, to prepare things quickly."""
    client = visitor(server)
    if client.token:
        tab.remember("mergese.visitor", {"token": client.token, "expires_at": 9_999_999_999})
    return client


def with_class_names(csv_path, names) -> bytes:
    """The rows of a file with the labels 0, 1, ... The keys of `names` take their place, and a new column says what
    each of them stands for."""
    (code,), labels = models.rows_of(csv_path)
    out, called = io.StringIO(), list(names.items())
    csv.writer(out).writerows([("code", "label", "label_name"), *((text, *called[i]) for text, i in zip(code, labels))])
    return out.getvalue().encode()


def with_settings(tab, **parts):
    """The page hears about other settings than its server has."""
    def config(route):
        answer = route.fetch()
        told = answer.json()
        for part, settings in parts.items():
            told[part].update(settings)
        route.fulfill(response=answer, json=told)
    tab.page.route("**/api/v1/config", config)
    return tab


def with_downloads(tab):
    """The servers of these tests never ask Hugging Face, and the page knows that from them. Here it hears otherwise."""
    return with_settings(tab, features={"hub_models": True, "hub_datasets": True})


def with_ideas(tab):
    """A server that asks Hugging Face suggests these models to everybody. Those of these tests have none of them."""
    names = ("microsoft/codebert-base", "microsoft/graphcodebert-base", "microsoft/unixcoder-base", "Salesforce/codet5-base")

    def library(route):
        answer = route.fetch()
        route.fulfill(response=answer, json={**answer.json(), "suggestions": [{"ref": n, "label": n, "model": None} for n in names]})
    tab.page.route("**/api/library", library)
    return tab


def choose_model(page, folder, field=None):
    """In the dialog that opens from the button, or from the end of the list of a `field`. Returns the dialog."""
    if field:
        page.get_by_role("combobox", name=field, exact=True).click()
    page.get_by_role("option" if field else "button", name="Upload a model").click()
    page.locator("dialog input[webkitdirectory]").set_input_files(folder)
    return page.get_by_role("dialog", name="Upload a model")


def upload_model(page, folder, field=None):
    """Start the upload of a model folder. Returns the dialog with its progress."""
    window = choose_model(page, folder, field)
    window.get_by_role("button", name="Upload", exact=True).click()
    return window


def upload_and_go_on(tab, folder, field=None):
    """Upload a model and close the dialog while the server looks at the files. Returns what ends the wait."""
    page = tab.page
    expect(upload_model(page, folder, field)).to_contain_text("Checking the files")
    page.keyboard.press("Escape")
    expect(page.get_by_role("dialog")).to_have_count(0)

    def end():
        wait_for(page, lambda: page.evaluate("Boolean(window.answer)"), "the server answers")
        page.evaluate("() => { const { answer } = window; window.answer = null; answer(); }")
        expect(page.locator("#notices")).to_contain_text(f"{folder.name} is in your library.")
    return end


@pytest.fixture(scope="class")
def families(server, tiny):
    """More models, which say what they were fine-tuned from: one_a and one_b from lab/one-base, two_a and two_b from
    lab/two-base, old_a and old_b from roberta-base. The library has the bases, too, so the page knows what they are."""
    for family, base in (("one", "lab/one-base"), ("two", "lab/two-base"), ("old", "roberta-base")):
        stored = server.home / "hf" / "hub" / f"models--{base.replace('/', '--')}" / "snapshots" / "1"
        shutil.copytree(tiny / "wide" / "base", stored)              # as if it had been downloaded from Hugging Face
        shutil.copytree(tiny / "wide" / "base", server.home / "checkpoints" / base.rpartition("/")[2])
        for model, name in (("vuln_hf", "a"), ("vuln_hf_b", "b")):
            with_config(tiny / "wide" / model, server.home / "checkpoints" / f"{family}_{name}", _name_or_path=base)


@pytest.fixture
def key(server):
    """An API key. Its number of jobs a day tells it from a visitor."""
    return Client(server, ADMIN).post("/api/v1/keys", {"daily_limit": 77}).expect(201)["api_key"]


def switch_off(server, key):
    """What an operator does to a key."""
    me = Client(server, key).get("/api/v1/limits").ok()["client_id"]
    Client(server, ADMIN).delete(f"/api/v1/keys/{me}").ok()


def double_click(place, steady: bool = True) -> tuple:
    """Like a hand on a mouse: the page has some time to change between the two clicks. By its clock, these are 150 ms, also
    if the computer is busy. If the hand is not steady, browsers count two single clicks. Returns where that was."""
    place.scroll_into_view_if_needed()
    (x, y), page = middle_of(place), place.page
    page.clock.install()
    page.clock.pause_at(page.evaluate("Date.now() / 1000") + 1)
    page.mouse.click(x, y)
    page.wait_for_timeout(150)
    page.clock.run_for(150)
    page.mouse.down(click_count=1 + steady)
    page.mouse.up(click_count=1 + steady)
    page.clock.resume()
    return x, y


def change_scores(page, change):
    """Let `change` rewrite what the server says about every evaluation, in the list of jobs and in the report."""
    def answer(route):
        reply = route.fetch()
        body = reply.json()
        for facts in [job["summary"] for job in body.get("jobs", [])] + [body.get("result")]:
            if facts:
                change(facts)
        route.fulfill(response=reply, json=body)
    page.route(re.compile("/api/jobs(/[0-9a-f]+/result)?$"), answer)


# ---- the whole way -----------------------------------------------------------------------------------

class TestResearcher:
    settings = {"REQUIRE_AUTH": 1}

    def test_from_two_models_to_a_scored_and_downloaded_merge(self, tab, tiny, tmp_path):
        page = tab.open()
        expect(page.get_by_role("button", name=re.compile(r"jobs left today$"))).to_be_visible()

        pick(page, "Model 1", "vuln_hf")
        pick(page, "Model 2", "vuln_hf_b")
        pick(page, "Base model", "base")
        page.get_by_role("button", name="Check compatibility").click()
        expect(page.locator(".verdict")).to_contain_text("These models fit together", timeout=JOB_DONE)

        page.get_by_role("radio", name="Average", exact=True).check()
        page.get_by_label("Name of the merged model").fill("Both detectors")
        page.get_by_role("button", name="Merge models").click()
        expect(page.get_by_role("heading", name="Both detectors")).to_be_visible()
        compare = page.get_by_role("button", name="Evaluate next to its source models")
        expect(compare).to_be_visible(timeout=JOB_DONE)

        # score it next to the models it was made from, on data of one's own
        compare.click()
        page.get_by_role("combobox", name="Add test data").click()
        page.get_by_role("option", name="Upload a CSV", exact=True).click()          # this server loads no datasets
        page.locator("dialog input[type=file]").set_input_files(tiny / "single.csv")
        page.get_by_label("Name", exact=True).fill("Java clones")
        page.get_by_role("button", name="Upload", exact=True).click()
        expect(page.get_by_role("columnheader", name=re.compile("^Java clones"))).to_be_visible()
        page.get_by_role("button", name="Run 3 evaluations").click()
        scores = page.locator("a.score")
        expect(scores).to_have_count(3, timeout=JOB_DONE)
        assert all(float(s) > 0.9 for s in scores.all_inner_texts()), scores.all_inner_texts()

        page.get_by_role("button", name="Copy as CSV").click()
        expect(page.get_by_role("button", name="Copied")).to_be_visible()
        table = tab.pasted().splitlines()
        assert table[0].startswith("model,test_data,f1,precision,recall,accuracy")
        assert [line.split(",")[0] for line in table[1:]] == ["Both detectors", "vuln_hf", "vuln_hf_b"]

        scores.first.click()
        confusion = page.locator("table.confusion")
        expect(confusion).to_be_visible()
        cells = confusion.locator("tbody td").all_inner_texts()
        rows = len((tiny / "single.csv").read_text().splitlines()) - 1
        assert sum(int(c.replace(",", "")) for c in cells) == rows, cells

        # take it home
        page.get_by_role("link", name="Results").click()
        page.locator(".job-list a", has_text="Both detectors").last.click()
        page.get_by_role("button", name="Export", exact=True).click()
        page.get_by_role("radio", name="Hugging Face folder").check()
        page.locator("dialog").get_by_role("button", name="Export").click()
        download = page.get_by_role("button", name=re.compile("^Download"))
        expect(download).to_be_visible(timeout=JOB_DONE)
        with page.expect_download() as got:
            download.click()
        with zipfile.ZipFile(save(got.value, tmp_path)) as z:
            assert {"config.json", "model.safetensors"} <= {n.split("/")[-1] for n in z.namelist()}

    def test_nobody_notices_the_sign_in(self, tab):
        page = tab.open()
        expect(page.get_by_role("button", name=re.compile(r"jobs left today$"))).to_be_visible()
        expect(page.locator("#check")).to_be_hidden()
        assert [a for a in tab.answers if a[2] >= 400] == []

    def test_work_goes_on_after_leaving_and_coming_back(self, tab, server):
        me = as_visitor(server, tab)
        models = ["server://vuln_hf", "server://vuln_hf_b"]
        job = me.start("merge", models=models, base="server://base", name="Long merge", weights=[1, 3], **LONG)
        page = tab.open(f"results/{job}")
        expect(page.locator(".graph-model, .graph-models .help")).to_have_text(["weight 1, 25%", "weight 3, 75%"])
        expect(page.get_by_role("progressbar")).to_be_visible()
        expect(page.get_by_role("link", name="1 job running")).to_be_visible()
        page.reload()
        page.get_by_role("button", name="Cancel").click()
        expect(page.get_by_text("You cancelled this job.")).to_be_visible(timeout=JOB_DONE)
        expect(page.get_by_role("link", name="1 job running")).to_have_count(0)
        # "Edit and run again" puts everything back into the form. The name was missing.
        page.get_by_role("button", name="Edit and run again").click()
        expect(page.get_by_label("Name of the merged model")).to_have_value("Long merge")
        expect(page.get_by_label("Weight of model 2")).to_have_value("3")
        expect(page.get_by_role("combobox", name="Model 2")).to_have_value("vuln_hf_b")
        expect(page.get_by_role("combobox", name="Base model")).to_have_value("base")
        expect(page.get_by_role("radio", name="WUDI")).to_be_checked()
        expect(page.get_by_label("Steps per layer")).to_have_value("100000")

    def test_expired_session_keeps_the_same_workspace(self, tab, server, tiny):
        me = as_visitor(server, tab)
        me.add_dataset((tiny / "single.csv").read_bytes(), label="My rows")
        page = tab.open("library")
        expect(page.get_by_text("My rows")).to_be_visible()
        page.evaluate(LET_THE_VISIT_EXPIRE)
        page.reload()
        expect(page.get_by_text("My rows")).to_be_visible()
        assert tab.count("POST", "v1/anon-token") == 1

    def test_merges_of_the_same_models_can_be_told_apart(self, tab, server):
        """Names that leave out the settings were the same for all of them, in every list and in the table of scores."""
        me = as_visitor(server, tab)
        for percent in (50, 90):
            job = me.start("merge", models=["server://vuln_hf", "server://vuln_hf_b"], base="server://base", trim_percentile=percent)
            me.finish(job)
        names = [f"vuln_hf + vuln_hf_b (TIES, trim {percent}%)" for percent in (50, 90)]
        page = tab.open(f"results/{job}")
        expect(page.get_by_role("heading", name=names[1], level=2)).to_be_visible()
        expect(page.locator(".job-title")).to_have_text(names[::-1])
        tab.go("evaluate")
        for name in names:
            pick(page, "Add a model", name)
        pick(page, "Add test data", "BigCloneBench (sample)")
        for name in names:
            expect(page.get_by_role("rowheader").filter(has_text=name)).to_be_visible()

    @pytest.mark.parametrize("opener, leave, heading", [
        ("Upload a model", "Back", "Merge fine-tuned"), ("Upload a model", "More about files", "Files you can upload"),
        ("jobs left today", "Back", "Merge fine-tuned"), ("jobs left today", "Ask for a key", "Get in touch")])
    def test_leaving_the_page_closes_its_dialog(self, tab, opener, leave, heading):
        page = tab.open()
        tab.go("library")
        page.get_by_role("button", name=opener).click()
        expect(page.get_by_role("dialog")).to_be_visible()
        if leave == "Back":
            page.go_back()
        else:
            page.get_by_role("link", name=leave).click()
        expect(page.get_by_role("dialog")).to_have_count(0)
        expect(page.get_by_role("heading", name=heading)).to_be_focused()

    def test_two_people_do_not_see_each_other(self, new_tab, server, tiny):
        ann, bob = new_tab(), new_tab()
        as_visitor(server, ann).add_dataset((tiny / "single.csv").read_bytes(), label="Rows of Ann")
        expect(ann.open("library").get_by_text("Rows of Ann")).to_be_visible()
        page = bob.open("library")
        expect(page.get_by_text("Models on this server")).to_be_visible()
        expect(page.get_by_text("Rows of Ann")).to_have_count(0)

    def test_a_merge_from_the_library(self, tab, server, tmp_path):
        """Everything in the row of a merged model. Somebody else can have deleted it since the page was drawn."""
        me = as_visitor(server, tab)
        job = me.start("merge", models=["server://vuln_hf", "server://vuln_hf_b"], base="server://base", name="Both detectors")
        me.finish(job)
        page = tab.open("library")
        with page.expect_download() as got:
            page.get_by_role("button", name="Download Both detectors").click()
        with zipfile.ZipFile(save(got.value, tmp_path)) as z:
            assert {"config.json", "model.safetensors", "README.md"} <= {n.split("/")[-1] for n in z.namelist()}
        page.get_by_role("button", name="Merge Both detectors").click()
        expect(page.get_by_role("combobox", name="Model 1")).to_have_value("Both detectors")
        tab.go("library")
        page.get_by_role("button", name="Evaluate Both detectors").click()
        expect(page.get_by_role("button", name="Remove Both detectors")).to_be_visible()
        tab.go("library")
        me.delete(f"/api/jobs/{job}").ok()
        tab.allow("status of 404")
        page.get_by_role("button", name="Download Both detectors").click()
        expect(page.locator("#notices")).to_contain_text("There is no such job")

    def test_a_detector_made_from_codet5(self, tab, server, tiny):
        """The page did not know the name of its classifier. It said that there is none, and wanted to borrow another one."""
        for name in ("codet5_a", "codet5_b"):
            models.t5_classifier(tiny / "base", server.home / "checkpoints" / name)
        page = tab.open()
        pick(page, "Model 1", "codet5_a")
        pick(page, "Model 2", "codet5_b")
        expect(page.locator(".graph-model").first).to_contain_text("2 classes")
        expect(page.get_by_text("Its classifier knows 2 classes, so you can score it right away.")).to_be_visible()
        tab.go("library")
        page.get_by_role("button", name="Export codet5_a").click()
        expect(page.get_by_role("dialog")).to_contain_text("The classifier is part of the export in every format.")
        page.keyboard.press("Escape")
        page.get_by_role("button", name="Evaluate codet5_a").click()
        pick(page, "Add test data", "BigCloneBench (sample)")
        page.get_by_role("button", name="Run 1 evaluation").click()
        expect(page.locator("a.score")).to_have_count(1, timeout=JOB_DONE)


# ---- mistakes ----------------------------------------------------------------------------------------

class TestMistakes:
    def test_empty_form_says_what_is_missing(self, tab):
        page = tab.open()
        page.get_by_role("button", name="Merge models").click()
        expect(page.get_by_text("Pick model 1.")).to_be_visible()
        expect(page.get_by_text("Pick model 2.")).to_be_visible()
        expect(page.get_by_role("combobox", name="Model 1")).to_be_focused()
        assert tab.count("POST", "merge") == 0

    def test_examples_fill_the_form_and_do_not_fill_the_page(self, tab):
        body = {"models": ["server://vuln_hf", "server://vuln_hf_b"], "base": "server://base", "method": "dare-ties", "drop_rate": 0.5}
        presets = [{"id": str(i), "kind": "merge", "title": f"Example {i}", "summary": "", "body": body} for i in range(1, 7)]
        page = tab.page
        page.route("**/api/presets", lambda r: r.fulfill(json={"presets": presets}))
        tab.open()
        examples = page.get_by_role("button", name=re.compile(r"^Example \d$"))
        expect(examples).to_have_count(3)
        page.get_by_role("button", name="3 more").click()
        expect(examples).to_have_count(6)
        expect(page.get_by_role("button", name="Example 4")).to_be_focused()
        page.get_by_role("button", name="Example 6").click()
        expect(page.get_by_role("combobox", name="Model 2")).to_have_value("vuln_hf_b")
        expect(page.get_by_role("radio", name="DARE-TIES")).to_be_checked()
        expect(page.get_by_label("Share dropped at random")).to_have_value("0.5")

    def test_wrong_setting_is_explained_next_to_it(self, tab):
        page = tab.open()
        page.get_by_role("radio", name="DARE-TIES").check()
        rate = page.get_by_label("Share dropped at random")
        rate.fill("2")
        rate.blur()
        error = page.get_by_text("Use a number from 0 to 0.99.")
        expect(error).to_be_visible()
        page.get_by_role("button", name="Merge models").click()
        color = "e => getComputedStyle(e).color"                # the panel says: "They are marked in red."
        assert error.evaluate(color) == page.get_by_text("Pick model 1.").evaluate(color)
        rate.fill("0.4")
        expect(error).to_have_count(0)

    def test_numbers_are_sent_the_way_they_were_meant(self, tab, server):
        """In much of the world 0,5 is a half. A field for numbers dropped the comma, and 5 was sent without a word."""
        me = as_visitor(server, tab)
        page = tab.open()
        pick(page, "Model 1", "vuln_hf")
        pick(page, "Model 2", "vuln_hf_b")
        pick(page, "Base model", "base")

        def write(label, text):
            field = page.get_by_label(label)
            field.click()
            page.keyboard.press("ControlOrMeta+A")
            page.keyboard.type(text)
            field.blur()
            return field

        def merge():
            with page.expect_response("**/api/merge") as sent:
                page.get_by_role("button", name="Merge models").click()
            me.post(f"/api/jobs/{sent.value.json()['job_id']}/cancel")
            tab.go("merge")
            return sent.value.request.post_data_json
        same = {"models": ["server://vuln_hf", "server://vuln_hf_b"], "base": "server://base", "weights": [0.5, 1]}
        expect(write("Weight of model 1", "0,5")).to_have_value("0.5")          # shows how it was read
        page.get_by_role("radio", name="PCB").check()
        write("Share of parameters kept", "0,1")
        write("Strength of the change", "1,5")
        assert merge() == {**same, "method": "pcb", "pcb_ratio": 0.1, "pcb_lambda": 1.5, "pcb_scope": "global"}

        page.get_by_role("radio", name="WUDI").check()
        write("Learning rate", "1e-5")
        steps = write("Steps per layer", "1,000")               # not 1, and who knows whether it is a thousand
        expect(page.get_by_text("Use a whole number from 1 to 100000.")).to_be_visible()
        page.get_by_role("button", name="Merge models").click()
        expect(steps).to_be_focused()
        page.reload()
        expect(steps).to_have_value("1,000")
        write("Steps per layer", "1000")
        assert merge() == {**same, "method": "wudi", "wudi_steps": 1000, "wudi_lr": 0.00001}
        assert tab.count("POST", "merge") == 2

    def test_only_the_settings_of_the_method_are_sent(self, tab, server):
        """An earlier merge may hold others, too. A program can have sent them when the server still took everything."""
        me, page = as_visitor(server, tab), tab.page
        models = {"models": ["server://vuln_hf", "server://vuln_hf_b"], "base": "server://base"}
        earlier = me.start("merge", **models, method="average")
        me.finish(earlier)

        def with_others(route):
            answer = route.fetch()
            job = answer.json()
            job["params"].update(trim_percentile=90, seed=7, wudi_steps=5, eval_data="bundled://bigclonebench")
            route.fulfill(response=answer, json=job)
        page.route(f"**/api/jobs/{earlier}?*", with_others)
        tab.open(f"results/{earlier}")
        page.get_by_role("button", name="Change and merge again").click()
        for method, settings in (("Average", {"method": "average"}), ("TIES", {"method": "ties", "trim_percentile": 90})):
            page.get_by_role("radio", name=method, exact=True).check()
            with page.expect_response("**/api/merge") as sent:
                page.get_by_role("button", name="Merge models").click()
            assert sent.value.request.post_data_json == {**models, **settings}
            me.finish(sent.value.json()["job_id"])
            tab.go("merge")

    def test_a_click_anywhere_in_a_row_chooses_it(self, tab):
        """The description, too, which is most of the row. A screen reader still reads out the short name first."""
        page = tab.open()
        page.get_by_text("Takes the weighted average of the changes.").click()
        average = page.get_by_role("radio", name="Average", exact=True)
        expect(average).to_be_checked()
        expect(average).to_be_focused()
        expect(average).to_have_accessible_description(re.compile("^Takes the weighted average"))
        row = page.locator(".method", has=page.get_by_role("radio", name="PCB")).bounding_box()
        page.mouse.click(row["x"] + row["width"] - 3, row["y"] + row["height"] - 3)
        expect(page.get_by_role("radio", name="PCB")).to_be_checked()
        tab.go("library")
        page.get_by_role("button", name="Export clone_a").click()
        page.get_by_text("Runs without PyTorch").click()
        expect(page.get_by_role("radio", name="ONNX", exact=True)).to_be_checked()

    def test_every_choice_of_a_merge_counts(self, tab, server):
        """The result names it, the command has it, and it is still chosen when somebody changes the merge."""
        me, page = as_visitor(server, tab), tab.open()
        for field, name in (("Model 1", "vuln_hf"), ("Model 2", "vuln_hf_b"), ("Base model", "base")):
            pick(page, field, name)
        page.get_by_role("radio", name="PCB", exact=True).check()
        page.get_by_label("Rank parameters").select_option("Within each tensor")
        page.get_by_label("Leave the classifiers out and merge only the encoder").check()
        expect(page.locator(".side")).to_contain_text("Only the shared encoder is merged.")

        def copied(title):
            box = page.locator("details", has=page.get_by_text(title, exact=True))
            box.locator("summary").click()
            box.get_by_role("button", name="Copy").click()
            expect(box.get_by_role("button", name="Copied")).to_be_visible()
            return tab.pasted()

        def words(command):
            return shlex.split(command.replace("\\\n", " "))
        typed = words(copied("Run it on your own computer"))
        assert "--encoder-only" in typed and typed[typed.index("--pcb-scope") + 1] == "tensor"
        page.get_by_role("button", name="Merge models").click()
        expect(page.get_by_role("button", name="Evaluate next to its source models")).to_be_visible(timeout=JOB_DONE)
        assert me.job(page.url.rpartition("/")[2])["params"].items() >= {"method": "pcb", "pcb_scope": "tensor", "encoder_only": True}.items()
        expect(page.locator("dl.facts")).to_contain_text("Within each tensor")
        assert words(copied("Run this on your own computer")) == typed
        assert "pcb" in copied("Log").lower()
        page.get_by_role("button", name="Change and merge again").click()
        expect(page.get_by_role("radio", name="PCB", exact=True)).to_be_checked()
        expect(page.get_by_label("Rank parameters")).to_have_value("tensor")
        expect(page.get_by_label("Leave the classifiers out and merge only the encoder")).to_be_checked()

    def test_a_layer_swap_with_rows_of_ones_own(self, tab, tiny):
        """They are added from the list of the field that needs them, and go right into it."""
        page = tab.open()
        pick(page, "Model 1", "vuln_hf")
        pick(page, "Model 2", "vuln_hf_b")
        page.get_by_role("radio", name="Layer swap").check()
        data = page.get_by_role("combobox", name="Labelled data for scoring")
        data.click()
        page.get_by_role("option", name="Add test data").click()
        page.locator("dialog input[type=file]").set_input_files(tiny / "single.csv")
        page.get_by_label("Name", exact=True).fill("To choose with")
        page.get_by_role("button", name="Upload", exact=True).click()
        expect(data).to_have_value("To choose with")
        page.get_by_label("Rows to score with").fill("12")
        page.get_by_role("button", name="Merge models").click()
        expect(page.get_by_role("button", name="Evaluate next to its source models")).to_be_visible(timeout=JOB_DONE)
        facts = page.locator("dl.facts")
        for text in ("Layer swap", "To choose with", "12"):
            expect(facts).to_contain_text(text)

    def test_layer_swap_says_not_to_test_on_the_same_data(self, tab):
        """The data that chose the layers gives the result better scores than it deserves. A screen reader reads this
        out with the field, like any other help."""
        page = tab.open()
        expect(page.get_by_role("combobox", name="Base model")).to_have_accessible_description("The model that yours were fine-tuned from.")
        page.get_by_role("radio", name="Layer swap").check()
        data = page.get_by_role("combobox", name="Labelled data for scoring")
        expect(data).to_have_accessible_description(re.compile("Test the merged model on other data"))
        expect(data).not_to_have_attribute("placeholder", re.compile("test"))

    def test_number_that_cannot_be_used_for_scoring(self, tab):
        """A field for numbers drops what it does not like: 3,5 was read as 35, and 1,000 as nothing, without a word.
        What cannot be used stays in the field, to be corrected."""
        page = tab.open("evaluate")
        pick(page, "Add a model", "vuln_hf")
        pick(page, "Add test data", "BigCloneBench (sample)")
        page.get_by_text("Settings", exact=True).click()
        message = page.locator(".field-error")
        for label, rule, bad, good in (
                ("Longest input, in tokens", "from 16 to 16384.", ["8", "1,000", "1.000", "many", ""], "128"),
                ("Rows per batch", "from 1 to 4096.", ["0", "3,5"], "35"),
                ("Rows to score", "from 1 to 1000000000.", ["0", "1,000", "1.000"], "1000")):
            field = page.get_by_label(label)
            for text in [*bad, good]:
                field.click()
                page.keyboard.press("ControlOrMeta+A")
                page.keyboard.press("Delete")
                page.keyboard.type(text)
                field.blur()
                expect(message).to_have_text([] if text == good else [f"Use a whole number {rule}"])
                expect(field).to_have_value(text)
        expect(page.locator(".eval-settings summary")).to_contain_text("at most 1,000 random rows, up to 128 tokens")

    def test_the_table_says_what_its_scores_are_based_on(self, tab):
        """An example scores 200 rows only, and models that are added to its table are scored like that too."""
        body = {"model": "server://vuln_hf", "dataset_ref": "bundled://bigclonebench", "task": "clone_detection", "limit": 9, "max_length": 64}
        page = tab.page
        page.route("**/api/presets", lambda r: r.fulfill(json={"presets": [{"id": "few", "kind": "evaluate", "title": "A few rows", "summary": "", "body": body}]}))
        tab.open("evaluate")
        page.get_by_role("button", name="A few rows").click()
        settings = page.locator(".eval-settings summary")
        expect(settings).to_contain_text("at most 9 random rows, up to 64 tokens")
        page.get_by_role("button", name="Run 1 evaluation").click()
        expect(page.locator("a.score")).to_have_count(1, timeout=JOB_DONE)
        page.get_by_role("button", name="Copy as LaTeX").click()
        expect(page.get_by_role("button", name="Copied")).to_be_visible()
        about = "% F1, up to 64 tokens\n% BigCloneBench (sample): F1 of class 1 (clone), 9 random rows of 200\n"
        assert about in tab.pasted()
        expect(page.get_by_role("columnheader").last).to_contain_text("9 random rows of 200, pairs of code")
        settings.click()
        rows = page.get_by_label("Rows to score")
        rows.fill("")
        rows.blur()
        expect(settings).to_contain_text("no row limit, up to 64 tokens")
        rows.fill("9,0")
        page.get_by_role("button", name="A few rows").click()                  # its settings take the place of that
        expect(rows).to_have_value("9")

    def test_another_way_to_measure(self, tab):
        """Each way has scores of its own, and going back to the first one does not cost another job."""
        page = tab.open("evaluate")
        pick(page, "Add a model", "vuln_hf")
        pick(page, "Add test data", "BigCloneBench (sample)")
        page.get_by_text("Settings", exact=True).click()
        page.get_by_label("Rows to score").fill("12")
        measure, score = page.get_by_label("Precision, recall and F1"), page.locator("a.score")
        for way, about in (("Automatic", "F1 of class 1"), ("Average over all classes", "F1, average over 2 classes")):
            measure.select_option(way)
            expect(score).to_have_count(0)
            page.get_by_role("button", name="Run 1 evaluation").click()
            expect(score).to_have_count(1, timeout=JOB_DONE)
            expect(page.get_by_role("columnheader").last).to_contain_text(about)
        page.reload()
        expect(score).to_have_count(1)
        page.get_by_text("Settings", exact=True).click()
        expect(measure).to_have_value("macro")
        measure.select_option("Automatic")
        expect(page.get_by_role("columnheader").last).to_contain_text("F1 of class 1")
        expect(score).to_have_count(1)
        assert tab.count("POST", "evaluate") == 2

    def test_what_is_added_can_go_again_before_there_is_a_table(self, tab):
        page = tab.open("evaluate")
        for field, name, then in (("Add a model", "vuln_hf", "Now add test data"), ("Add test data", "BigCloneBench (sample)", "Now add a model")):
            pick(page, field, name)
            expect(page.get_by_text(then, exact=True)).to_be_visible()
            page.get_by_role("button", name=f"Remove {name}").click()
            expect(page.get_by_text("No scores yet", exact=True)).to_be_visible()
            expect(page.get_by_role("combobox", name=field)).to_be_focused()

    def test_classifiers_that_cannot_be_merged(self, tab):
        """Three classes and two, or one classifier inside the model and one in a separate file: the page says that only
        the encoder is merged. Layer swap merges no classifiers."""
        page = tab.open()
        panel = page.get_by_role("complementary", name="Your merge")
        pick(page, "Model 1", "vuln_hf")
        pick(page, "Model 2", "commit_hf")
        expect(panel).to_contain_text("These models sort code into different numbers of classes, so only the shared encoder is merged.")
        pick(page, "Model 2", "clone_a")
        expect(panel).to_contain_text("vuln_hf has its classifier inside the model, clone_a in a separate file, so only the shared encoder is merged.")
        page.get_by_role("radio", name="Layer swap").check()
        expect(panel).to_contain_text("It keeps the classifier of model 1 (2 classes), so you can score it right away.")
        expect(panel).not_to_contain_text("encoder")

    def test_nothing_in_the_panel_contradicts_the_check(self, tab, server):
        """The check reads the files. What the panel says by itself goes by the library, which here takes all classifiers
        for the same kind."""
        def library(route):
            answer = route.fetch()
            data = answer.json()
            for model in data["server"]:
                model["model"]["head_kind"] = "separate"
            route.fulfill(response=answer, json=data)
        me, page = as_visitor(server, tab), tab.page
        page.route("**/api/library", library)
        tab.open()
        panel = page.get_by_role("complementary", name="Your merge")
        promise = panel.get_by_text("Its classifier knows 2 classes, so you can score it right away.")
        pick(page, "Model 1", "clone_a")
        pick(page, "Model 2", "vuln_hf")
        pick(page, "Base model", "base")
        expect(promise).to_be_visible()
        page.get_by_role("button", name="Check compatibility").click()
        expect(panel).to_contain_text("The classifiers cannot be merged", timeout=JOB_DONE)
        expect(promise).to_have_count(0)

        # also if somebody comes back later, or names the models in another order
        page.reload()
        expect(panel).to_contain_text("The classifiers cannot be merged")
        expect(promise).to_have_count(0)
        pick(page, "Model 1", "vuln_hf_b")
        expect(promise).to_be_visible()
        expect(panel).not_to_contain_text("The classifiers cannot be merged")
        pick(page, "Model 2", "clone_a")
        pick(page, "Model 1", "vuln_hf")
        expect(panel).to_contain_text("The classifiers cannot be merged")
        expect(promise).to_have_count(0)

        # a check without a base is also about Layer swap, for which only a part of it counts
        me.finish(me.start("inspect", models=["server://vuln_hf", "server://clone_a"]))
        page.reload()
        page.get_by_role("radio", name="Layer swap").check()
        expect(panel).to_contain_text("The classifiers cannot be merged")
        expect(panel).to_contain_text("It keeps the classifier of model 1 (2 classes), so you can score it right away.")
        expect(panel).to_contain_text("What the check says about bases and classifiers is for the other methods.")

    def test_a_model_with_the_weight_0(self, tab):
        """A merge leaves it out. The page still said that its classifier does not fit those of the others."""
        page = tab.open()
        panel = page.get_by_role("complementary", name="Your merge")
        page.get_by_role("button", name="Add a model").click()
        for field, name in (("Model 1", "commit_hf"), ("Model 2", "vuln_hf"), ("Model 3", "vuln_hf_b"), ("Base model", "base")):
            pick(page, field, name)
        expect(panel).to_contain_text("These models sort code into different numbers of classes, so only the shared encoder is merged.")
        page.get_by_label("Weight of model 1").fill("0")
        expect(panel).to_contain_text("TIES merge of 2 models.")
        expect(panel).to_contain_text("Its classifier knows 2 classes, so you can score it right away.")
        expect(panel).not_to_contain_text("only the shared encoder")

        # A check leaves it out, too. If only one model is left, there is nothing to compare.
        page.get_by_label("Weight of model 2").fill("0")
        page.get_by_role("button", name="Check compatibility").click()
        expect(page.locator("[data-field=weight-0] .field-error")).to_have_text(
            "With the weight 0, this model is left out, so there is nothing to compare. Give it a higher weight.")
        expect(page.get_by_label("Weight of model 1")).to_be_focused()
        page.get_by_label("Weight of model 1").fill("1")
        expect(page.locator(".field-error")).to_have_count(0)
        for number in (1, 3):
            page.get_by_label(f"Weight of model {number}").fill("0")
        expect(panel).to_contain_text("TIES merge of 3 models.")            # nobody means none

    def test_a_check_measures_each_model_from_its_own_base(self, tab, server, families):
        """As the merge does. It compared all of them with the base above, and asked for what the merge does anyway."""
        page = tab.open()
        panel = page.get_by_role("complementary", name="Your merge")
        pick(page, "Model 1", "one_a")
        pick(page, "Model 2", "two_b")

        def check():
            with page.expect_response("**/api/inspect") as sent:
                page.get_by_role("button", name="Check compatibility").click()
            return sent.value.request.post_data_json
        models = {"models": ["server://one_a", "server://two_b"], "base": "lab/one-base"}
        fits = panel.get_by_text("Each model was compared with its own base, as in a merge of these models.")
        advice = panel.get_by_text("choose on the Merge page what these models were fine-tuned from")
        assert check() == {**models, "source_bases": [None, "lab/two-base"]}
        expect(fits).to_be_visible(timeout=JOB_DONE)

        # The answer is about these bases and no others.
        page.get_by_role("button", name="Change this").click()
        page.get_by_role("button", name="Use the base above").click()
        expect(fits).to_have_count(0)
        assert check() == models
        expect(advice).to_be_visible(timeout=JOB_DONE)
        page.get_by_role("button", name="Change this").click()
        pick(page, "Model 2 was fine-tuned from", "lab/two-base")
        expect(advice).to_have_count(0)
        expect(fits).to_be_visible()

        # A look at the whole comparison and back changes nothing in the form.
        page.get_by_role("radio", name="PCB").check()
        page.get_by_role("link", name="See the full comparison").click()
        page.get_by_role("button", name="Merge these models").click()
        expect(fits).to_be_visible()
        expect(page.get_by_role("radio", name="PCB")).to_be_checked()

        # Other models that were compared come into the form with their own bases.
        me = as_visitor(server, tab)
        other = {"models": ["server://vuln_hf", "server://vuln_hf_b"], "base": "server://base",
                 "source_bases": ["lab/two-base", None]}
        tab.go(f"results/{me.finish(me.start('inspect', **other))['id']}")
        page.reload()
        page.get_by_role("button", name="Merge these models").click()
        expect(page.locator(".graph-model").first).to_contain_text("Its changes are measured from lab/two-base.")
        expect(page.locator(".graph-model").last).not_to_contain_text("measured from")
        expect(fits).to_be_visible()

    def test_a_check_that_came_to_nothing(self, tab, server):
        """It is told to those who asked for it, and to nobody who comes back later."""
        me = as_visitor(server, tab)
        page = tab.open()
        pick(page, "Model 1", "vuln_hf")
        pick(page, "Model 2", "commit_hf")
        pick(page, "Base model", "base")
        with page.expect_response("**/api/inspect") as sent:
            page.get_by_role("button", name="Check compatibility").click()
        me.post(f"/api/jobs/{sent.value.json()['job_id']}/cancel")
        expect(page.get_by_role("alert")).to_have_text("The check was cancelled.")
        page.reload()
        expect(page.get_by_text("These models sort code into different numbers of classes")).to_be_visible()
        expect(page.get_by_role("alert")).to_have_count(0)

    def test_jobs_of_programs_that_send_null_for_what_they_do_not_give(self, tab, server):
        """One such check, and the Merge page was dead for everybody who saw it."""
        me = as_visitor(server, tab)
        models = {"models": ["server://vuln_hf", "server://vuln_hf_b"], "base": "server://base", "source_bases": None}
        check = me.finish(me.start("inspect", **models, name=None))["id"]
        merge = me.start("merge", **models, name=None, weights="", encoder_only=None, trim_percentile=None, task=None)
        page = tab.open(f"results/{check}")
        page.get_by_role("button", name="Merge these models").click()
        expect(page.get_by_role("combobox", name="Model 2")).to_have_value("vuln_hf_b")
        expect(page.get_by_role("complementary", name="Your merge")).to_contain_text("These models fit together.")
        tab.go(f"results/{merge}")
        expect(page.locator(".graph-model, .graph-models .help")).to_have_text(["weight 1, 50%"] * 2)
        page.get_by_role("button", name=re.compile("again$")).click(timeout=JOB_DONE)
        expect(page.get_by_label("Weight of model 1")).to_have_value("1")
        with page.expect_response("**/api/inspect") as sent:
            page.get_by_role("button", name="Check compatibility").click()
        assert sent.value.status == 202

    def test_a_model_with_the_weight_0_is_not_compared(self, tab, server, tiny):
        """The merge leaves it out. The check doubted the others for its sake."""
        tab.allow("status of 400")
        me = as_visitor(server, tab)
        upload = me.add_model(tiny / "wide" / "vuln_hf_b", label="soon deleted")
        page = tab.open()
        page.get_by_role("button", name="Add a model").click()
        for field, name in (("Model 1", "vuln_hf"), ("Model 2", "commit_hf"), ("Model 3", "soon deleted"), ("Base model", "base")):
            pick(page, field, name)
        page.get_by_label("Weight of model 2").fill("0")
        check = page.get_by_role("button", name="Check compatibility")
        with page.expect_request("**/api/inspect") as sent:
            check.click()
        assert sent.value.post_data_json == {"models": ["server://vuln_hf", upload], "base": "server://base"}
        expect(page.get_by_role("complementary", name="Your merge")).to_contain_text("These models fit together.")

        # The server counts only the models that it got.
        me.delete(f"/api/uploads/{upload.partition('://')[2]}").ok()
        page.get_by_label("Weight of model 1").fill("2")
        check.click()
        expect(page.locator("[data-field=model-2] > .field-error")).to_contain_text("soon deleted is no longer on the server.")
        expect(page.locator(".field-error")).to_have_count(1)

        pick(page, "Model 3", "vuln_hf_b")
        page.get_by_label("Weight of model 3").fill("0")
        check.click()
        says = "With the weight 0, this model is left out, so there is nothing to compare. Give it a higher weight."
        expect(page.locator("[data-field=weight-1] > .field-error")).to_have_text(says)
        expect(page.get_by_label("Weight of model 2")).to_be_focused()
        assert tab.count("POST", "inspect") == 2
        page.get_by_label("Weight of model 2").fill("1")
        expect(page.locator(".field-error")).to_have_count(0)

    def test_models_that_the_check_refuses(self, tab, server, tiny, tmp_path):
        """The page knows nothing about a model from Hugging Face before, and says that the result has its size."""
        smaller_model(tiny / "wide" / "vuln_hf", server.home / "hf" / "hub" / "models--lab--small" / "snapshots" / "1")
        me = as_visitor(server, tab)
        merge = {"models": ["lab/small", "server://vuln_hf"], "base": "server://base"}
        page = tab.open(f"results/{me.finish(me.start('inspect', **merge))['id']}")
        page.get_by_role("button", name="Change the models").click()                    # "Merge these" is what it says of others
        panel = page.get_by_role("complementary", name="Your merge")
        expect(panel).to_contain_text("These models cannot be merged into a working model.")
        expect(panel).to_contain_text("TIES merge of 2 models.")
        expect(panel).not_to_contain_text("The result is one model")
        pick(page, "Model 1", "vuln_hf_b")
        expect(panel).to_contain_text("The result is one model with 2 layers, width 48.")

        # Of an uploaded one it knows the size at once.
        me.add_model(smaller_model(tiny / "wide" / "vuln_hf", tmp_path / "small"), label="small")
        page.reload()
        expect(panel).to_contain_text("The result is one model with 2 layers, width 48.")
        pick(page, "Model 1", "small")
        expect(page.locator(".field-error")).to_have_text([
            "This base has a different shape than small, so it cannot be its starting point.",
            "vuln_hf has width 48, small has 32. Only models of the same shape can be merged."])
        expect(panel).to_contain_text("TIES merge of 2 models.")
        expect(panel).not_to_contain_text("The result is one model")

    @pytest.mark.parametrize("method", ["TIES", "Layer swap"])
    def test_the_command_is_the_one_of_the_job(self, tab, server, tiny, method):
        """The form writes it before there is a job, and the server afterwards. The form named files that nobody has."""
        me = as_visitor(server, tab)
        name = "D\u00e9tecteur Java (v2)"
        me.add_model(tiny / "wide" / "vuln_hf_b", label=name)
        page = tab.open()
        pick(page, "Model 1", "vuln_hf")
        pick(page, "Model 2", name)
        page.get_by_role("radio", name=method, exact=True).check()
        if method == "TIES":
            pick(page, "Base model", "base")
            page.get_by_label("Weight of model 1").fill("0.5")
        else:
            pick(page, "Labelled data for scoring", "BigCloneBench (sample)")
        page.get_by_label("Name of the merged model").fill("Both of them")
        page.get_by_text("Run it on your own computer").click()
        command = page.get_by_label("Command", exact=True).inner_text()
        with page.expect_response("**/api/merge") as sent:
            page.get_by_role("button", name="Merge models").click()
        job = sent.value.json()["job"]
        me.post(f"/api/jobs/{job['id']}/cancel")
        assert shlex.split(command.replace("\\\n", "")) == shlex.split(job["cli"])
        assert "./D\u00e9tecteur-Java-v2" in job["cli"] and ("--weights 0.5,1" in job["cli"] or "bundled://bigclonebench" in job["cli"])

    def test_a_sample_that_only_this_server_has(self, tab):
        """The operator had given a file of their own the name of a sample that comes with MergeSE."""
        def library(route):
            answer = route.fetch()
            found = answer.json()
            for sample in found["datasets"]["bundled"]:
                assert sample["only_here"] is False
                sample["only_here"] = True
            route.fulfill(response=answer, json=found)
        tab.page.route("**/api/library", library)
        page = tab.open()
        page.get_by_role("radio", name="Layer swap", exact=True).check()
        page.get_by_role("combobox", name="Labelled data for scoring").click()
        expect(page.get_by_role("group", name="Samples", exact=True)).to_be_visible()      # not "of published benchmarks"
        page.keyboard.press("Escape")
        pick(page, "Labelled data for scoring", "BigCloneBench (sample)")
        page.get_by_text("Run it on your own computer").click()
        expect(page.get_by_label("Command", exact=True)).to_contain_text("--eval-data ./bigclonebench.csv")
        page.unroute_all(behavior="wait")
        page.reload()
        page.get_by_role("combobox", name="Labelled data for scoring").click()
        expect(page.get_by_role("group", name="Samples of published benchmarks", exact=True)).to_be_visible()

    def test_what_a_command_needs_on_another_computer(self, tab):
        """The form named files that only the server has, and nothing led from a command to the installation."""
        page = tab.open()
        page.get_by_text("Run it on your own computer").click()
        about = page.locator(".command .help")
        expect(about).to_have_text("How to install MergeSE")
        for field, name in (("Model 1", "vuln_hf"), ("Model 2", "vuln_hf_b"), ("Base model", "base")):
            pick(page, field, name)
        files = ("Names that start with ./ stand for files that are only on this server or in your uploads. "
                 "Put the path of your own copy there. ")
        expect(about).to_have_text(files + "How to install MergeSE")
        page.get_by_role("button", name="Merge models").click()
        page.get_by_text("Run this on your own computer").click()
        expect(page.locator(".record .help", has_text="How to install")).to_have_text(files + "How to install MergeSE")
        page.get_by_role("link", name="How to install MergeSE").click()
        expect(page.locator("#help-cli pre")).to_contain_text("pip install")
        expect(page.locator("#help-cli pre")).to_be_in_viewport()

    def test_a_base_without_an_owner_in_its_name(self, tab, server, families):
        """The oldest models on Hugging Face are called roberta-base or gpt2. The page took them for removed files, and
        wrote a command for a folder that nobody has."""
        me = as_visitor(server, tab)
        page = tab.open()
        pick(page, "Model 1", "old_a")
        pick(page, "Model 2", "old_b")
        base = page.get_by_role("combobox", name="Base model")
        expect(base).to_have_value("roberta-base")
        pick(page, "Base model", "base")
        expect(page.locator("[data-field=base] .note")).to_contain_text("Your models say they were fine-tuned from roberta-base.")
        page.get_by_role("button", name="Use roberta-base").click()
        expect(base).to_have_value("roberta-base")
        page.get_by_text("Run it on your own computer").click()
        command = page.get_by_label("Command", exact=True).inner_text()
        with page.expect_response("**/api/merge") as sent:
            page.get_by_role("button", name="Merge models").click()
        job = sent.value.json()["job"]
        me.post(f"/api/jobs/{job['id']}/cancel")
        assert "--base roberta-base" in job["cli"]
        assert shlex.split(command.replace("\\\n", "")) == shlex.split(job["cli"])
        expect(page.locator(".record")).to_contain_text("roberta-base")

    @pytest.mark.parametrize("swap", [False, True])
    @pytest.mark.parametrize("way", ["an example", "an earlier merge", "a check"])
    def test_the_base_follows_the_models(self, tab, server, families, way, swap):
        """The changes of a model only fit the base they were made to. The base of an example stayed when other models
        were picked, and the merge of these was worthless. A layer swap brings no base along, and none was filled in."""
        me, page = as_visitor(server, tab), tab.page
        models = {"models": ["server://one_a", "server://one_b"]}
        merge = {**models, "base": "lab/one-base"} if not swap else {
            **models, "base": "server://one_a", "method": "architecture",
            "eval_data": "bundled://bigclonebench", "eval_limit": 4}
        if way == "an example":
            page.route("**/api/presets", lambda r: r.fulfill(json={"presets": [
                {"id": "x", "kind": "merge", "title": "An example", "summary": "", "body": merge}]}))
            tab.open()
            pick(page, "Model 1", "two_a")                              # by now the page knows all models
            page.get_by_role("button", name="An example").click()
        elif way == "an earlier merge":
            tab.open(f"results/{me.finish(me.start('merge', **merge))['id']}")
            page.get_by_role("button", name="Change and merge again").click()
        else:
            tab.open(f"results/{me.finish(me.start('inspect', **(models if swap else merge)))['id']}")
            page.get_by_role("button", name="Merge these models").click()
        page.get_by_role("radio", name="TIES", exact=True).check()
        base = page.get_by_role("combobox", name="Base model")
        expect(base).to_have_value("lab/one-base")
        page.reload()
        expect(page.get_by_role("combobox", name="Model 2")).to_have_value("one_b")
        expect(base).to_have_value("lab/one-base")
        pick(page, "Model 1", "two_a")
        pick(page, "Model 2", "two_b")
        expect(base).to_have_value("lab/two-base")

    def test_a_base_chosen_by_hand_stays_with_a_warning(self, tab, families):
        page = tab.open()
        base = page.get_by_role("combobox", name="Base model")
        warnings = [page.locator("[data-field=base] .note"), page.get_by_role("complementary", name="Your merge").locator(".note-warn")]
        pick(page, "Model 1", "two_a")
        pick(page, "Model 2", "one_b")
        expect(base).to_have_value("lab/two-base")                      # one of the two models names it
        expect(page.get_by_text("Its changes are measured from lab/one-base.")).to_be_visible()
        expect(warnings[0]).to_have_count(0)
        pick(page, "Base model", "base")
        for warning in warnings:
            expect(warning).to_contain_text("Your models say they were fine-tuned from lab/two-base and lab/one-base.")
        pick(page, "Model 1", "one_a")
        page.reload()
        for warning in warnings:
            expect(warning).to_contain_text("Your models say they were fine-tuned from lab/one-base.")
        expect(base).to_have_value("base")
        page.get_by_role("button", name="Use lab/one-base").click()
        expect(base).to_have_value("lab/one-base")
        expect(base).to_be_focused()
        for warning in warnings:
            expect(warning).to_have_count(0)
        pick(page, "Model 1", "two_a")
        pick(page, "Model 2", "two_b")
        expect(base).to_have_value("lab/two-base")                      # and follows the models again

    def test_a_check_knows_the_base_better_than_its_name(self, tab, families):
        """It compares the weights. What it says replaces the page's own warning, so that the panel says it once."""
        page = tab.open()
        at_the_base = page.locator("[data-field=base] .note")
        panel = page.get_by_role("complementary", name="Your merge")
        pick(page, "Model 1", "one_a")
        pick(page, "Model 2", "two_b")
        own = "Your models say they were fine-tuned from lab/one-base and lab/two-base."
        for base, found, warnings in (("commit_hf", "but none of the models was fine-tuned from it", 1),
                                      ("base", "These models fit together", 0)):
            pick(page, "Base model", base)
            for place in (at_the_base, panel):
                expect(place).to_contain_text(own)
            page.get_by_role("button", name="Check compatibility").click()
            expect(panel).to_contain_text(found, timeout=JOB_DONE)
            expect(panel).not_to_contain_text("Your models say")
            expect(at_the_base).to_have_count(warnings)

    def test_an_earlier_merge_keeps_the_base_that_somebody_chose(self, tab, server, families):
        """It is not the one that the page would have filled in for its models."""
        me = as_visitor(server, tab)
        job = me.start("merge", models=["server://one_a", "server://one_b"], base="server://base", **LONG)
        me.post(f"/api/jobs/{job}/cancel")
        page = tab.open(f"results/{job}")
        page.get_by_role("button", name="Edit and run again").click()
        base = page.get_by_role("combobox", name="Base model")
        expect(page.locator("[data-field=base] .note")).to_contain_text("fine-tuned from lab/one-base.")
        expect(base).to_have_value("base")
        pick(page, "Model 1", "two_a")
        expect(base).to_have_value("base")
        with page.expect_response("**/api/merge") as sent:              # a warning, not a ban
            page.get_by_role("button", name="Merge models").click()
        assert (sent.value.status, sent.value.request.post_data_json["base"]) == (202, "server://base")
        me.post(f"/api/jobs/{sent.value.json()['job_id']}/cancel")

    def test_a_recorded_base_that_may_be_a_fine_tuned_model(self, tab, server, tiny, tmp_path):
        """A detector that was trained further names the detector before it. The page measured its changes from that one
        without a question, which leaves out all that the first one had learned, and the check found nothing wrong."""
        shutil.copytree(tiny / "wide" / "vuln_hf_b", server.home / "hf" / "hub" / "models--lab--detector" / "snapshots" / "1")
        further = with_config(tiny / "wide" / "vuln_hf", tmp_path / "further", _name_or_path="lab/detector")
        as_visitor(server, tab).add_model(further, label="trained_further")
        page = tab.open()
        pick(page, "Model 1", "trained_further")
        pick(page, "Model 2", "vuln_hf_b")
        pick(page, "Base model", "base")
        model, panel = page.locator(".graph-model").first, page.get_by_role("complementary", name="Your merge")

        def check():
            with page.expect_response("**/api/inspect") as sent:
                page.get_by_role("button", name="Check compatibility").click()
            return sent.value.request.post_data_json.get("source_bases")
        expect(model).to_contain_text("It says it was fine-tuned from lab/detector, but its changes are measured from the base above.")
        assert check() is None
        expect(panel).to_contain_text("If lab/detector is a pre-trained model, choose on the Merge page", timeout=JOB_DONE)
        use, warning = model.get_by_role("button", name="Use it for this model"), page.locator("[data-field=base] .note")
        for answer in (["Use base for all models"], ["Change this", "Use the base above"]):
            expect(warning).to_contain_text("Model 1 says it was fine-tuned from lab/detector.")
            for button in answer:
                page.get_by_role("button", name=button).click()
            expect(warning).to_have_count(0)
            expect(use).to_have_count(0)
            pick(page, "Model 1", "vuln_hf")                                # and another time
            pick(page, "Model 1", "trained_further")
        use.click()
        expect(model).to_contain_text("Its changes are measured from lab/detector.")
        expect(model.get_by_role("button", name="Change this")).to_be_focused()
        assert check() == ["lab/detector", None]
        expect(panel).to_contain_text("lab/detector, from which the changes of trained_further are measured, has a "
                                      "classifier, so it is a fine-tuned model itself.", timeout=JOB_DONE)

    def test_a_base_that_is_not_here_has_a_way_out(self, tab, server, tiny, tmp_path):
        """The models name a base that only their owner has, who uploads it under a name of its own. The page kept asking
        for the one that the models name."""
        tab.allow("status of 400")
        me = as_visitor(server, tab)
        for name, source in (("java_defects", "vuln_hf"), ("java_clones", "vuln_hf_b")):
            me.add_model(with_config(tiny / "wide" / source, tmp_path / name, _name_or_path="my-lab/java-base"), label=name)
        me.add_model(tiny / "wide" / "base", label="our own base")
        page = tab.open()
        pick(page, "Model 1", "java_defects")
        pick(page, "Model 2", "java_clones")
        base = page.get_by_role("combobox", name="Base model")
        expect(base).to_have_value("my-lab/java-base")

        def merge():
            with page.expect_response("**/api/merge") as sent:
                page.get_by_role("button", name="Merge models").click()
            return sent.value.request.post_data_json.get("source_bases"), sent.value
        missing = re.compile(r"my-lab/java-base is not stored on this server, .* Upload the model instead, or ask the operator to add it\.")
        merge()
        expect(page.locator("[data-field=base] > .field-error")).to_have_text(missing)
        expect(base).to_be_focused()
        base.click()
        expect(page.get_by_role("option", name="Upload a model")).to_be_visible()       # what the hint says to do
        page.keyboard.press("Escape")
        pick(page, "Base model", "our own base")
        named = "my-lab/java-base"
        for _ in range(2):                                                              # it is one, but not here
            page.get_by_role("button", name="Use it for this model").first.click()
        for i, asked_for in enumerate([[named, named], [None, named]]):
            assert merge()[0] == asked_for
            model = page.locator(".graph-model").nth(i)
            expect(model.locator(".field-error")).to_have_text(missing)
            expect(page.get_by_role("combobox", name=f"Model {i + 1} was fine-tuned from")).to_be_focused()
            model.get_by_role("button", name="Use the base above").click()
            expect(model).to_contain_text("It says it was fine-tuned from my-lab/java-base, but its changes are measured from the base above.")
            expect(model.get_by_role("button", name="Change this")).to_be_focused()
        expect(page.locator(".field-error")).to_have_count(0)
        source_bases, answer = merge()
        assert (source_bases, answer.status) == (None, 202)

        # Once more with the same models: that they are measured from the base above is a part of the merge.
        me.post(f"/api/jobs/{answer.json()['job_id']}/cancel")
        page.get_by_role("button", name=re.compile("again$")).click()
        expect(page.get_by_text("but its changes are measured from the base above.")).to_have_count(2)
        expect(page.get_by_role("button", name="Use it for this model")).to_have_count(0)
        source_bases, answer = merge()
        assert (source_bases, answer.status) == (None, 202)
        me.post(f"/api/jobs/{answer.json()['job_id']}/cancel")

    def test_the_base_under_a_name_of_its_own(self, tab, server, families):
        """A server with downloads finds out in the job that nobody can have the base, so no field of the form is marked.
        Those who then uploaded it got the same error once more, unless their name for it was the right one."""
        me = as_visitor(server, tab)
        page = tab.open()
        pick(page, "Model 1", "one_a")
        pick(page, "Model 2", "one_b")
        pick(page, "Base model", "base")
        warning = page.locator("[data-field=base] .note")
        expect(warning).to_contain_text("Is base a copy of lab/one-base?")
        page.get_by_role("button", name="Use base for all models").click()
        expect(warning).to_have_count(0)
        expect(page.get_by_role("combobox", name="Base model")).to_be_focused()
        expect(page.get_by_text("It says it was fine-tuned from lab/one-base, but its changes are measured from the base above.")).to_have_count(2)
        with page.expect_response("**/api/merge") as sent:
            page.get_by_role("button", name="Merge models").click()
        assert "source_bases" not in sent.value.request.post_data_json
        me.post(f"/api/jobs/{sent.value.json()['job_id']}/cancel").expect(200)

    def test_a_model_that_uses_the_base_above(self, tab, families):
        """Whichever that is. After another one was chosen, the model went back to the base from before."""
        page = tab.open()
        pick(page, "Model 1", "one_a")
        pick(page, "Model 2", "two_a")
        second = page.locator(".graph-model").nth(1)
        second.get_by_role("button", name="Change this").click()
        second.get_by_role("button", name="Use the base above").click()
        pick(page, "Base model", "base")
        for _ in ("now", "after a reload"):
            expect(second).to_contain_text("It says it was fine-tuned from lab/two-base, but its changes are measured from the base above.")
            expect(page.locator("[data-field=base] .note")).to_contain_text("Model 1 says it was fine-tuned from lab/one-base.")
            assert "--source-base lab/one-base --source-base - " in page.locator(".command pre").text_content().replace("\\\n    ", "")
            page.reload()

    def test_another_model_ends_the_question_about_its_base(self, tab, server, tiny, tmp_path, families):
        """The field stayed open with the base of the model from before, although the merge used the right one."""
        tab.allow("status of 400")
        me = as_visitor(server, tab)
        for name in ("lonely", "lonely too"):
            me.add_model(with_config(tiny / "wide" / "vuln_hf", tmp_path / name, _name_or_path="my-lab/no-such-base"), label=name)
        page = tab.open()
        second = page.locator(".graph-model").nth(1)
        for name, says in (("two_a", "Its changes are measured from lab/two-base."),
                           ("lonely too", "It says it was fine-tuned from my-lab/no-such-base, but its changes are measured from the base above.")):
            pick(page, "Model 1", "one_a")
            pick(page, "Model 2", "lonely")
            page.get_by_role("button", name="Use it for this model").click()
            page.get_by_role("button", name="Merge models").click()
            expect(second.locator(".field-error")).to_contain_text("my-lab/no-such-base is not stored on this server")
            pick(page, "Model 2", name)
            expect(second).to_contain_text(says)
            expect(page.get_by_role("combobox", name="Model 2 was fine-tuned from")).to_have_count(0)
            expect(page.get_by_text("needs your attention")).to_have_count(0)

    @pytest.mark.parametrize("action", ["Merge models", "Check compatibility"])
    def test_an_error_stands_at_the_model_that_it_is_about(self, tab, server, tiny, action):
        """Somebody deletes model 2 in another tab. Model 1 got the blame, or no model at all."""
        tab.allow("status of 400")
        me = as_visitor(server, tab)
        upload = me.add_model(tiny / "wide" / "vuln_hf_b", label="soon deleted")
        page = tab.open()
        page.get_by_role("button", name="Add a model").click()
        for field, name in (("Model 1", "vuln_hf"), ("Model 2", "soon deleted"), ("Model 3", "commit_hf"), ("Base model", "base")):
            pick(page, field, name)
        page.get_by_label("Weight of model 1").fill("0")                    # so the check counts without it
        me.delete(f"/api/uploads/{upload.partition('://')[2]}").ok()
        page.get_by_role("button", name=action).click()
        gone = f"soon deleted is no longer on the server. {EXPIRED}"
        expect(page.locator("[data-field=model-1] > .field-error")).to_have_text(gone)
        expect(page.get_by_role("combobox", name="Model 2")).to_be_focused()
        expect(page.get_by_role("combobox", name="Model 2")).to_have_accessible_description(gone)
        expect(page.locator(".field-error")).to_have_count(1)
        page.get_by_role("combobox", name="Model 1").click()
        expect(page.get_by_role("option", name="vuln_hf_b").last).to_be_visible()
        expect(page.get_by_role("option", name="soon deleted")).to_have_count(0)            # nobody can pick it again
        page.keyboard.press("Escape")
        expect(page.get_by_role("complementary", name="Your merge")).to_contain_text("1 field needs your attention. It is marked in red.")
        page.get_by_label("Name of the merged model").fill("Another matter")
        expect(page.locator(".field-error")).to_have_count(1)
        pick(page, "Model 2", "vuln_hf_b")
        expect(page.locator(".field-error")).to_have_count(0)

    def test_messages_call_deleted_things_by_their_names(self, tab, server, tiny):
        """They named what only programs know: Uploaded model not found: 8401230c6f564a88."""
        tab.allow("status of 400", "status of 409")
        me = as_visitor(server, tab)
        base = me.add_model(tiny / "wide" / "base", label="our base")
        model = me.add_model(tiny / "wide" / "vuln_hf", label="our detector")
        data = me.add_dataset((tiny / "single.csv").read_bytes())
        merged = me.finish(me.start("merge", models=[model, "server://vuln_hf_b"], base="server://base"))
        user = me.start("merge", models=[merged["output"]["ref"], model], base="server://base",
                        name="a long merge", **LONG)
        page = tab.open()
        pick(page, "Model 1", "vuln_hf")
        pick(page, "Model 2", "vuln_hf_b")
        pick(page, "Base model", "base")
        second = page.locator(".graph-model").nth(1)
        second.get_by_role("button", name="Fine-tuned from a different base").click()
        pick(page, "Model 2 was fine-tuned from", "our base")
        me.delete(f"/api/uploads/{base.partition('://')[2]}").ok()
        page.get_by_role("button", name="Merge models").click()
        expect(second.locator(".field-error")).to_have_text(f"our base is no longer on the server. {EXPIRED}")
        expect(page.get_by_role("combobox", name="Model 2 was fine-tuned from")).to_be_focused()

        tab.go(f"results/{merged['id']}")
        page.get_by_role("button", name="Delete", exact=True).click()
        page.locator("dialog").get_by_role("button", name="Delete").click()
        notice = page.locator(".notice")
        expect(notice).to_contain_text("This result is needed by a job that has not finished: a long merge. Wait until")
        notice.get_by_role("button", name="Dismiss").click()
        me.post(f"/api/jobs/{user}/cancel").ok()

        score = me.finish(me.start("evaluate", model=model, dataset_ref=data))["id"]
        me.delete(f"/api/uploads/{model.partition('://')[2]}").ok()
        tab.go(f"results/{score}")
        page.get_by_role("button", name="Run again").click()
        expect(notice).to_contain_text(f"our detector is no longer on the server. {EXPIRED}")

    def test_what_somebody_else_deleted_leaves_the_library(self, tab, server, tiny):
        """The page said that there is no such upload, and kept it in the list."""
        tab.allow("status of 404")
        me = as_visitor(server, tab)
        added = {"nobody's model": me.add_model(tiny / "wide" / "vuln_hf", label="nobody's model"),
                 "nobody's rows": me.add_dataset((tiny / "single.csv").read_bytes(), label="nobody's rows")}
        page = tab.open("library")
        for name, ref in added.items():
            page.get_by_role("button", name=f"Delete {name}").click()
            kind, _, token = ref.partition("://")
            me.delete(f"/api/{'uploads' if kind == 'upload' else 'datasets'}/{token}").ok()
            page.locator("dialog").get_by_role("button", name="Delete").click()
            expect(page.locator("dialog")).to_have_count(0)
            expect(page.get_by_text(name, exact=True)).to_have_count(0)
        expect(page.locator(".notice")).to_have_count(0)

    def test_an_evaluation_that_is_refused(self, tab, server, tiny):
        """The page left out what to do about it, and still offered the model that the server did not have any more."""
        tab.allow("status of 400")
        me = as_visitor(server, tab)
        model = me.add_model(tiny / "wide" / "vuln_hf", label="our detector")
        tab.remember("mergese.table", {"models": [{"ref": model}, {"ref": "server://vuln_hf_b"}],
                                       "data": ["bundled://bigclonebench"], "limit": 11})
        page = tab.open("evaluate")
        page.route("**/api/evaluate", lambda r: r.fulfill(status=400, json={"error": "This is too much.", "hint": "Use fewer rows."})
                   if "vuln_hf_b" in r.request.post_data else r.fallback())
        run = page.get_by_role("button", name="Run 2 evaluations")
        expect(run).to_be_visible()
        me.delete(f"/api/uploads/{model.partition('://')[2]}").ok()
        run.click()
        expect(page.locator(".problems li")).to_have_text([
            "our detector on BigCloneBench (sample): This model is no longer on the server.",
            "vuln_hf_b on BigCloneBench (sample): This is too much. Use fewer rows."])
        expect(page.locator(".notice")).to_have_count(0)                    # it is here already

        # The next try gets further, and fails for another reason.
        def full(route):
            reply = route.fetch()
            jobs = [{**job, **({"status": "error", "error": "The disk is full."} if job["params"].get("limit") == 11 else {})}
                    for job in reply.json()["jobs"]]
            route.fulfill(response=reply, json={"jobs": jobs})
        page.unroute("**/api/evaluate")
        page.route("**/api/jobs", full)
        page.get_by_role("button", name="Run 1 evaluation").click()
        expect(page.locator(".problems li").last).to_have_text("vuln_hf_b on BigCloneBench (sample): The disk is full.")

    def test_the_same_reason_for_many_scores(self, tab):
        """It stood there 35 times. What had several lines ran together, and the backticks of the server were left in."""
        tab.allow("status of 400")
        tab.remember("mergese.table", {"models": [{"ref": f"server://{name}"} for name in ("vuln_hf", "vuln_hf_b", "clone_a")],
                                       "data": ["bundled://bigclonebench", "bundled://clcdsa"], "limit": 173})
        page = tab.open("evaluate")
        page.route("**/api/evaluate", lambda r: r.fulfill(status=400, json={"error": "Some rows are wrong:\nrow 2: `label` is empty"}))
        page.get_by_role("button", name="Run 6 evaluations").click()
        wait_for(page, lambda: tab.count("POST", "evaluate") == 6, "all are refused")
        problem = page.locator(".problems li")
        expect(problem).to_have_text("vuln_hf on BigCloneBench (sample), vuln_hf on CLCDSA (sample) and 4 more: Some rows are "
                                     "wrong: row 2: label is empty")
        assert problem.inner_text().endswith("Some rows are wrong:\nrow 2: label is empty")
        expect(problem.locator("code")).to_have_text("label")

    def test_what_was_deleted_is_marked_at_once(self, tab, server, tiny):
        """Of a base and of test data, the page said so only after it had sent the merge."""
        me = as_visitor(server, tab)
        models = {"models": ["server://vuln_hf", "server://vuln_hf_b"], "base": "server://base"}
        made = me.finish(me.start("merge", **models, name="earlier merge"))["id"]
        base = me.add_model(tiny / "wide" / "base", label="our base")
        data = me.add_dataset((tiny / "single.csv").read_bytes(), label="our rows")
        page = tab.open()
        pick(page, "Model 1", "earlier merge")
        pick(page, "Model 2", "vuln_hf")
        pick(page, "Base model", "our base")
        page.get_by_role("radio", name="Layer swap").check()
        pick(page, "Labelled data for scoring", "our rows")
        for path in (f"jobs/{made}", f"uploads/{base.partition('://')[2]}", f"datasets/{data.partition('://')[2]}"):
            me.delete(f"/api/{path}").ok()
        jobs = hold(page, "**/api/jobs", "GET")
        page.reload()
        errors, panel = page.locator(".field-error"), page.get_by_role("complementary", name="Your merge")
        gone = "This test data is no longer on the server. Pick other test data or upload it again."
        expect(errors).to_have_text([gone])
        jobs[0].continue_()                                                 # whatever arrives last
        expect(errors).to_have_count(2)
        expect(panel).to_contain_text("2 fields need your attention. They are marked in red.")
        assert errors.evaluate_all("all => new Set(all.map((e) => getComputedStyle(e).color)).size") == 1
        page.get_by_role("radio", name="TIES", exact=True).check()
        expect(errors).to_have_text(["This model is no longer on the server. Pick another one or upload it again."] * 2)
        for field, name in (("Base model", "our base"), ("Model 1", "earlier merge")):
            expect(page.get_by_role("combobox", name=field)).to_have_value(name)
        page.get_by_role("button", name="Merge models").click()
        expect(page.get_by_role("combobox", name="Model 1")).to_be_focused()
        assert tab.count("POST", "merge") == 0
        pick(page, "Model 1", "vuln_hf_b")
        pick(page, "Base model", "base")
        expect(errors).to_have_count(0)

    def test_typing_replaces_the_name_in_a_field(self, tab):
        """Also after its list was open and closed again, or after the Tab key. It was then typed into the old name."""
        page = tab.open()
        model = pick(page, "Model 1", "vuln_hf")
        model.click()
        page.keyboard.press("Escape")
        pick(page, "Model 1", "clone_a")
        expect(model).to_have_value("clone_a")
        model.select_text()                                                 # as Tab does
        pick(page, "Model 1", "vuln_hf")
        expect(model).to_have_value("vuln_hf")

    def test_the_menu_of_the_mouse_is_about_the_whole_name(self, tab):
        """Nothing was selected when the menu opened: it had nothing to copy, and Paste added to the old name."""
        model = pick(tab.open(), "Model 1", "clone_a")
        selected = "(input) => input.value.slice(input.selectionStart, input.selectionEnd)"
        model.select_text()                                                 # as Tab does
        model.click(button="right")
        assert model.evaluate(selected) == "clone_a"
        model.dispatch_event("mousedown", {"button": 0, "ctrlKey": True})   # opens the menu on a Mac
        assert model.evaluate(selected) == "clone_a"

    def test_typing_replaces_the_text_where_the_page_leads_to(self, tab):
        """The cursor stood behind the old name, and what somebody typed was added to it: baseclone_a."""
        page = with_downloads(tab).open()
        for field, name in (("Model 1", "clone_a"), ("Model 2", "commit_hf"), ("Base model", "base")):
            pick(page, field, name)
        page.get_by_role("button", name="Fine-tuned from a different base").first.click()
        page.keyboard.type("vuln_hf")
        page.keyboard.press("Enter")
        expect(page.get_by_text("Its changes are measured from vuln_hf.")).to_be_visible()
        weight = page.get_by_label("Weight of model 2")
        weight.fill("-1")
        weight.press("Tab")
        page.get_by_role("button", name="Merge models").click()
        expect(weight).to_be_focused()                                      # the error is here
        page.keyboard.type("2")
        expect(weight).to_have_value("2")
        page.get_by_role("button", name="Add a model").click()
        page.get_by_role("button", name="Remove model 3").click()
        page.keyboard.type("base")
        expect(page.get_by_role("combobox", name="Model 2")).to_have_value("base")
        tab.go("library")
        page.get_by_role("button", name="Add test data").click()
        name = page.get_by_role("textbox", name="Dataset name")
        name.fill("glue")
        page.get_by_role("button", name="Use this dataset").click()
        page.keyboard.type("nyu-mll/glue")
        expect(name).to_have_value("nyu-mll/glue")

    def test_a_server_without_downloads_does_not_ask_for_names_from_hugging_face(self, tab, tiny):
        """The page knows it only when the settings of the server have arrived, and the form is drawn before."""
        page = tab.page
        settings = hold(page, "**/api/v1/config", "GET")
        tab.open()
        model = page.get_by_role("combobox", name="Model 1")
        expect(model).to_be_visible()
        answer = settings[0].fetch()
        told = answer.json()
        told["limits"]["max_upload_bytes"] = 100_000
        settings[0].fulfill(response=answer, json=told)
        expect(model).to_have_attribute("placeholder", "Search")
        model.click()
        model.press_sequentially("someone/some-model")
        expect(page.locator(".pick-empty:visible")).to_have_text("Nothing here matches.")
        expect(page.locator(".pick", has=model)).not_to_contain_text("Hugging Face")
        expect(model).to_have_accessible_description("")
        tab.go("library")
        too_large = choose_model(page, tiny / "wide" / "vuln_hf")
        expect(too_large.get_by_role("alert")).to_contain_text(re.compile(r"The server accepts up to 100.KB"))
        expect(too_large.get_by_role("alert")).not_to_contain_text("Hugging Face")
        page.keyboard.press("Escape")
        page.get_by_role("button", name="Add test data").click()            # was sent, and the answer spoke of a model
        rows = {"name": "all.csv", "mimeType": "text/csv", "buffer": b"code,label\n" + b"x,1\n" * 30_000}
        page.locator("dialog input[type=file]").set_input_files(rows)
        expect(page.locator("dialog").get_by_role("alert")).to_contain_text(
            re.compile(r"This file is 120.KB\. The server accepts up to 100.KB\.\s*Use fewer rows\."))

    def test_an_address_is_taken_for_exactly_what_it_shows(self, tab, families):
        """All that follows the name was cut off without a word, and the merge ran with another version of the model."""
        page, address = with_downloads(tab).open(), "https://huggingface.co/org/x/tree/"
        reason = ("This address is about version v1.0 of org/x, and MergeSE only reads the current version from "
                  "Hugging Face. Download version v1.0 and upload its folder.")
        pick(page, "Model 1", "one_a")
        base = page.get_by_role("combobox", name="Base model")
        expect(base).to_have_value("lab/one-base")
        for field, name in (("Base model", "base"), ("Model 2", "model-1")):
            box, error = page.get_by_role("combobox", name=field), page.locator(f"[data-field={name}] > .field-error")
            box.fill(address + "v1.0")
            expect(page.locator(".pick-empty:visible")).to_have_text(reason)
            box.press("Enter")
            expect(error).to_have_text(reason)
            expect(box).to_have_value(address + "v1.0")                     # for the person to correct
        page.reload()                                                       # or another method, or one more model
        expect(base).to_have_value(address + "v1.0")
        page.get_by_role("button", name="Merge models").click()
        expect(page.get_by_role("combobox", name="Model 2")).to_be_focused()
        expect(page.locator(".field-error")).to_have_text([reason, reason])
        assert tab.count("POST", "merge") == 0
        pick(page, "Model 2", "one_b")
        expect(page.locator(".field-error")).to_have_text([reason])         # and not another base in its place
        base.fill(address + "main")
        base.press("Enter")
        expect(base).to_have_value("org/x")
        expect(page.locator(".field-error")).to_have_count(0)

        base.fill("https://huggingface.co/datasets/org/x")
        base.press("Enter")
        expect(page.locator(".field-error")).to_have_text(["This is the address of a dataset, not of a model."])
        base.fill("")
        base.press("Enter")
        expect(base).to_have_value("lab/one-base")                          # an empty one is filled in from the models
        expect(page.locator(".field-error")).to_have_count(0)
        page.get_by_role("button", name="Fine-tuned from a different base").first.click()
        own = page.get_by_role("combobox", name="Model 1 was fine-tuned from")
        own.fill(address + "v1.0")
        own.press("Enter")
        expect(page.locator(".field-error")).to_have_text([reason])
        expect(own).to_have_value(address + "v1.0")

    @pytest.mark.parametrize("action", ["Merge models", "Check compatibility", "Done"])
    def test_a_base_that_names_no_model_stops_the_merge(self, tab, action):
        """With the click right after it, the merge went on with the base above, and nobody saw the message."""
        page = tab.open()
        for name, value in (("Model 1", "vuln_hf"), ("Model 2", "vuln_hf_b"), ("Base model", "base")):
            pick(page, name, value)
        second = page.locator(".graph-model").nth(1)
        second.get_by_role("button", name="Fine-tuned from a different base").click()
        own = page.get_by_role("combobox", name="Model 2 was fine-tuned from")
        own.fill("codebrt")
        if action == "Done":
            own.press("Tab")                                                # the open list covers this button
        for _ in ("a click", "another one"):
            page.get_by_role("button", name=action).click()
            expect(second.locator(".field-error")).to_have_text("No model here is called codebrt.")
            expect(own).to_be_focused()
            expect(own).to_have_value("codebrt")
        tab.go("library")                                                   # to look for its name
        tab.go("merge")
        expect(own).to_have_value("codebrt")
        expect(page.locator(".field-error")).to_have_text(["No model here is called codebrt."])
        assert not tab.count("POST", "merge") and not tab.count("POST", "inspect")
        second.get_by_role("button", name="Use the base above").click()
        expect(own).to_have_count(0)
        expect(page.locator(".field-error")).to_have_count(0)
        with page.expect_request("**/api/inspect") as sent:
            page.get_by_role("button", name="Check compatibility").click()
        assert "source_bases" not in sent.value.post_data_json

    def test_a_text_that_names_nothing_says_so(self, new_tab):
        """The fields only kept asking for a model, and those of the Evaluate page said nothing at all."""
        hub = " On Hugging Face, a name starts with its owner, like microsoft/codebert-base."
        for tab, more in ((new_tab(), ""), (with_downloads(new_tab()), hub)):
            page, wrong = tab.open(), tab.page.locator(".field-error")
            for name, about in (("Model 1", more), ("Base model", more)):
                page.get_by_role("combobox", name=name).fill("codebrt-base")
                page.keyboard.press("Tab")
                expect(wrong.last).to_have_text(f"No model here is called codebrt-base.{about}")
            page.get_by_role("radio", name="Layer swap").check()
            page.get_by_role("combobox", name="Labelled data for scoring").fill("devign")
            page.keyboard.press("Tab")
            expect(wrong).to_have_text([f"No model here is called codebrt-base.{more}", "No test data here is called devign."])
            tab.go("evaluate")
            for name, text, answer in (("Add a model", "codebrt-base", f"No model here is called codebrt-base.{more}"),
                                       ("Add test data", "devign", "No test data here is called devign.")):
                adder = page.get_by_role("combobox", name=name)
                adder.fill(text)
                page.keyboard.press("Tab")
                expect(wrong).to_have_text([answer])
                expect(adder).to_have_accessible_description(re.compile(re.escape(answer)))
                adder.fill("")
                page.keyboard.press("Tab")
                expect(wrong).to_have_count(0)

    def test_a_hugging_face_name_without_its_owner(self, tab):
        """As people say it. The page refused codebert-base, because that is also a part of graphcodebert-base."""
        page = with_ideas(tab).open()
        base = page.get_by_role("combobox", name="Base model")
        base.fill("codebert-base")
        expect(page.get_by_role("option", name=re.compile("codebert-base"))).to_have_count(2)
        page.keyboard.press("Tab")
        expect(base).to_have_value("microsoft/codebert-base")
        base.fill("unixcoder")                                              # there is only one like this
        page.keyboard.press("Enter")
        expect(base).to_have_value("microsoft/unixcoder-base")
        expect(page.locator(".field-error")).to_have_count(0)

    def test_the_address_of_a_dataset_says_which_rows(self, tab):
        """The viewer of Hugging Face shows one subset and one split. Some datasets cannot be read without a subset."""
        page = with_downloads(tab).open("library")
        page.get_by_role("button", name="Add test data").click()
        window = page.get_by_role("dialog")
        name, subset, split, columns = (window.get_by_role("textbox", name=label) for label in (
            "Dataset name", "Subset, if there are several", "Split", "Columns, if they have other names"))
        columns.fill("https://huggingface.co/datasets/org/x/viewer/java/train?p=3")
        columns.press("ControlOrMeta+A")
        columns.press("ControlOrMeta+X")
        name.press("ControlOrMeta+V")
        for field, value in ((name, "org/x"), (subset, "java"), (split, "train"), (columns, "")):
            expect(field).to_have_value(value)

        use = window.get_by_role("button", name="Use this dataset")
        for field, wrong, why in (
                (name, "https://huggingface.co/datasets/org/x/tree/v1",
                 "Download version v1 and upload its rows as a CSV file."),
                (name, "glue", "Use the form owner/name, as in the dataset's web address."),
                (subset, "java, go", "Use the name of one subset, as it stands on the page of the dataset."),
                (split, "train[:100]", "Use the name of one split, such as test, validation or train."),
                (columns, "label", "Name two or three columns, with the label last.")):
            right = field.input_value()
            field.fill(wrong)
            use.click()
            expect(window.locator(".field-error")).to_have_count(1)
            expect(field).to_have_accessible_description(re.compile(re.escape(why)))
            expect(field).to_be_focused()
            field.fill(right)
        columns.fill("func, target")
        use.click()
        expect(window).to_have_count(0)
        expect(page.get_by_text("org/x (java, train)")).to_be_visible()
        kept = page.evaluate("JSON.parse(localStorage['mergese.datasets'])")
        assert [d["ref"] for d in kept] == ["hf-dataset://org/x#config=java#split=train#columns=func,target"]

    def test_an_address_changes_only_the_rows_that_it_names(self, tab):
        """An address without rows replaced the split that was typed by "test", and the scores were about other rows."""
        page, address = with_downloads(tab).open("library"), "https://huggingface.co/datasets/org/"

        def type_(text):
            name.press_sequentially(text)
            name.press("Tab")
            expect(name).to_have_value(re.compile("^org/.$"))

        def drag(text):
            columns.fill(text)
            columns.select_text()
            for box, x in ((columns, 40), (columns, 60), (name, 40)):
                at = box.bounding_box()
                page.mouse.move(at["x"] + x, at["y"] + at["height"] / 2, steps=5)
                if x == 40 and box is columns:
                    page.mouse.down()
            page.mouse.up()
            expect(name).to_have_value(re.compile("^org/.$"))

        def paste(text):
            columns.fill(text)
            columns.press("ControlOrMeta+A")
            columns.press("ControlOrMeta+X")
            name.press("ControlOrMeta+A")
            name.press("ControlOrMeta+V")
            expect(name).to_have_value(re.compile("^org/.$"))
        for steps, rows in (
                (lambda subset, split: (type_(address + "a"), subset.fill("java"), split.fill("train")), "a#config=java#split=train"),
                (lambda _, split: (split.fill("validation"), paste(address + "b")), "b#split=validation"),
                (lambda _, split: (drag(address + "c/viewer/java/train"), split.fill("dev")), "c#config=java#split=dev"),
                (lambda _, split: (type_(address + "d/viewer/java/train"), split.fill("dev")), "d#config=java#split=dev"),
                (lambda *_: (paste(address + "e/viewer/java/train"), paste(address + "f")), "f#split=test")):
            page.get_by_role("button", name="Add test data").click()
            window = page.get_by_role("dialog")
            page.wait_for_timeout(600)                                      # until now it could be a double click
            name, subset, split, columns = window.get_by_role("textbox").all()
            steps(subset, split)
            window.get_by_role("button", name="Use this dataset").click()
            expect(window).to_have_count(0)
            assert page.evaluate("JSON.parse(localStorage['mergese.datasets']).pop().ref") == "hf-dataset://org/" + rows

    def test_csv_without_the_right_columns(self, tab, tmp_path):
        tab.allow("status of 400")
        (tmp_path / "scores.csv").write_text("id,score\n1,0.5\n")
        page = tab.open("library")
        page.get_by_role("button", name="Add test data").click()
        window, name = page.get_by_role("dialog"), page.get_by_label("Name", exact=True)
        window.locator("input[type=file]").set_input_files(tmp_path / "scores.csv")
        name.fill("My scores")
        page.keyboard.press("Enter")
        expect(window.get_by_role("alert")).to_contain_text(re.compile("column", re.I))
        expect(window.get_by_role("button", name="Upload", exact=True)).to_be_hidden()     # this file will not do
        (tmp_path / "scores.csv").write_text("code,label\nint a;,1\nint b;,0\n")
        window.locator("input[type=file]").set_input_files(tmp_path / "scores.csv")
        expect(name).to_have_value("My scores")                                            # it is still the same data
        page.keyboard.press("Enter")
        expect(page.locator("#notices")).to_contain_text("Added My scores: 2 rows")

    def test_one_row_is_not_called_rows(self, tab, server):
        """1 rows, one piece of code per row. The same with 1 classes and 1 layers."""
        as_visitor(server, tab).add_dataset(b"code,label\nint a;,0\n", label="tiny")

        def smallest_models(route):
            answer = route.fetch()
            library = answer.json()
            for m in library["server"]:
                m["model"].update(num_labels=1, num_hidden_layers=1)
            route.fulfill(response=answer, json=library)
        tab.page.route("**/api/library", smallest_models)
        page = tab.open("library")
        expect(page.locator("main")).to_contain_text("1 row, one piece of code per row")
        expect(page.locator("main")).to_contain_text("1 class")
        seen = page.locator("main").inner_text()
        tab.go("merge")
        for field, name in (("Model 1", "vuln_hf"), ("Model 2", "vuln_hf_b"), ("Base model", "base")):
            pick(page, field, name)
        expect(page.locator(".side")).to_contain_text("The result is one model with 1 layer, width 48.")
        assert not re.findall(r"\b1 (?:rows|classes|layers)\b", seen + page.locator("main").inner_text())

    def test_the_classes_of_test_data_can_have_names(self, tab, tmp_path):
        """Nobody knew: the numbers of the classes differ between training scripts, and names settle what they mean."""
        (tmp_path / "defects.csv").write_text("code,label,label_name\nint a;,True,vulnerable\nint b;,False,safe\n")
        page = tab.open("library")
        page.get_by_role("button", name="Add test data").click()
        window = page.get_by_role("dialog")
        expect(window).to_contain_text("Labels are whole numbers from 0, or True and False. With a column label_name, "
                                       "classes are matched with those of a model by name.")
        window.locator("input[type=file]").set_input_files(tmp_path / "defects.csv")
        window.get_by_role("button", name="Upload", exact=True).click()
        expect(page.locator("#notices")).to_contain_text("Added defects: 2 rows, one piece of code per row, 2 classes.")
        tab.go("help/files")
        expect(page.locator("#help-files")).to_contain_text("a column label_name can hold their names")

    def test_old_weights_are_refused_before_anything_is_sent(self, tab, tiny):
        page = tab.open("library")
        page.get_by_role("button", name="Upload a model").click()
        page.locator("dialog input[webkitdirectory]").set_input_files(tiny / "clone_a")
        expect(page.get_by_text("The classifier is stored in classifier_head.bin")).to_be_visible()
        expect(page.get_by_role("link", name="How to convert it")).to_be_visible()
        assert tab.count("POST", "uploads") == 0

    @pytest.mark.parametrize("file", ["pytorch_model.bin", "classifier_head.bin"])
    def test_old_weights_in_a_zip_file(self, tab, tiny, tmp_path, file):
        """Only the server can look into it. It answers with code, and the page ran its lines together."""
        tab.allow("status of 400")
        with zipfile.ZipFile(tmp_path / "old.zip", "w") as old:
            for name in ("config.json", "model.safetensors")[:1 if file.startswith("pytorch") else 2]:
                old.write(tiny / "wide" / "vuln_hf" / name, name)
            old.writestr(file, b"x")
        page = tab.open("library")
        page.get_by_role("button", name="Upload a model").click()
        window = page.get_by_role("dialog")
        window.locator("input[multiple]:not([webkitdirectory])").set_input_files(tmp_path / "old.zip")
        window.get_by_role("button", name="Upload", exact=True).click()
        error = window.get_by_role("alert")
        words = rf"^This server does not accept {re.escape(file)}: .*\.How to convert it$"
        expect(error).to_have_text(re.compile(words))
        error.get_by_role("link").click()
        expect(page.locator("#help-files")).to_be_in_viewport()

    def test_model_folder_is_uploaded_and_deleted(self, tab, tiny):
        page = tab.open("library")
        upload_model(page, tiny / "wide" / "vuln_hf_b")
        expect(page.locator("#notices")).to_contain_text("vuln_hf_b is in your library")
        page.get_by_role("button", name="Delete vuln_hf_b").click()
        page.locator("dialog").get_by_role("button", name="Delete").click()
        expect(page.get_by_role("button", name="Delete vuln_hf_b")).to_have_count(0)

    def test_two_folders_of_the_same_name(self, tab, tiny, tmp_path):
        """Training writes to folders like checkpoint-best-f1, one for each run. In a table, nobody could tell them apart."""
        folder = tmp_path / "checkpoint-best-f1"
        shutil.copytree(tiny / "wide" / "vuln_hf", folder)
        page = tab.open("library")
        for typed, called, more in (("seed 1", "seed 1", ""), ("", "checkpoint-best-f1", ""),
                                    ("  seed \u200b 1 ", "seed 1 2", "The name seed 1 was taken.")):
            window = choose_model(page, folder)
            name = window.get_by_label("Name")
            expect(name).to_have_value("checkpoint-best-f1")
            expect(name).to_be_focused()                       # and selected, so that typing replaces it
            assert tab.count("POST", "uploads") == page.locator(".notice").count()
            page.keyboard.insert_text(typed) if typed else page.keyboard.press("Backspace")
            page.keyboard.press("Enter")
            expect(window.get_by_role("heading")).to_be_focused()
            expect(page.locator(".notice").last).to_have_text(re.compile(f"^{called} is in your library.\\s*{more}$"))
            expect(page.get_by_role("button", name=f"Delete {called}", exact=True)).to_be_visible()

    @pytest.mark.parametrize("dialog, button, chosen", [
        ("Upload a model", "Choose a folder", "vuln_hf"), ("Upload a model", "Choose a .zip or files", "vuln_hf/*"),
        ("Add test data", "Choose a CSV file", "single.csv")])
    def test_a_button_opens_the_files_of_the_computer(self, tab, tiny, dialog, button, chosen):
        page = tab.open("library")
        page.get_by_role("button", name=dialog).click()
        with page.expect_file_chooser() as window:
            page.get_by_role("button", name=button).click()
        found = sorted((tiny / "wide").glob(chosen)) or [tiny / chosen]
        window.value.set_files(found if window.value.is_multiple() and len(found) > 1 else found[0])
        page.get_by_label("Name", exact=True).fill(f"From my computer: {button}")
        page.get_by_role("button", name="Upload", exact=True).click()
        expect(page.locator("main").get_by_text(f"From my computer: {button}", exact=True)).to_be_visible()

    def test_the_dialog_says_what_it_will_send(self, tab, tiny, tmp_path):
        folder = tmp_path / "run 7"
        shutil.copytree(tiny / "wide" / "vuln_hf", folder)
        for leftover in ("optimizer.pt", "train.log.gz"):
            (folder / leftover).write_bytes(b"x")
        shutil.copytree(tiny / "wide" / "vuln_hf_b", folder / "checkpoint-500")
        window = choose_model(tab.open("library"), folder)
        expect(window).to_contain_text(re.compile(
            r"\d files, 278.KB\. Skipped: checkpoint-500/, optimizer\.pt and train\.log\.gz\."))
        expect(window).not_to_contain_text("No tokenizer files were found")
        for file in folder.glob("*tokenizer*"):
            file.unlink()
        window.locator("input[webkitdirectory]").set_input_files(folder)
        expect(window).to_contain_text("No tokenizer files were found")     # while the person can still add them
        assert tab.count("POST", "uploads") == 0

    def test_a_dropped_folder_with_a_part_that_nobody_may_read(self, tab):
        """Because of a folder that belongs to somebody else, nothing at all happened."""
        page = tab.open("library")
        page.get_by_role("button", name="Upload a model").click()
        page.locator("dialog .drop").evaluate(DROP_A_FOLDER)
        expect(page.locator(".drop-result")).to_have_text(re.compile(r"^3 files, 3.B\. Skipped: checkpoint-500/\.$"))
        expect(page.get_by_label("Name", exact=True)).to_have_value("run")

    @pytest.mark.parametrize("change", ["shorter", "longer", "moved"])
    def test_a_file_that_changes_after_it_was_chosen(self, tab, tmp_path, change):
        """Firefox and WebKit would send a shorter one for ever. Of a longer one, Firefox sends so much that the server
        finds no file at all, and the page told people to "send a CSV file as `file`"."""
        tab.allow("Failed to load resource", "status of 400")
        data = tmp_path / "pairs.csv"
        data.write_text("code,label\n" + "int a;,1\n" * 9)
        page = tab.open("library")
        page.get_by_role("button", name="Add test data").click()
        window = page.get_by_role("dialog")
        window.locator("input[type=file]").set_input_files(data)
        expect(window.get_by_label("Name")).to_have_value("pairs")
        if change == "moved":
            data.rename(tmp_path / "other.csv")
        else:
            data.write_text("code,label\n" + "int a;,1\n" * (1 if change == "shorter" else 99))
            os.utime(data, (2_000_000_000, 2_000_000_000))
        window.get_by_role("button", name="Upload", exact=True).click()
        expect(window.get_by_role("alert")).to_have_text(re.compile(
            r"^Your browser can no longer read pairs\.csv\. It was probably changed or moved after you chose it\."
            r"\s*Choose it again\.$"))
        expect(window.get_by_role("button", name="Upload", exact=True)).to_be_hidden()

    def test_a_model_that_changes_while_it_is_uploaded(self, tab, tiny, tmp_path):
        """Because the training still runs, for example. The browser ends the upload as if the connection were lost."""
        tab.allow("Failed to load resource", "NetworkError", "access control checks")
        folder = shutil.copytree(tiny / "wide" / "vuln_hf", tmp_path / "still training")
        page = tab.open("library")
        on_its_way = hold(page, "**/api/uploads", "POST")
        window = upload_model(page, folder)
        wait_for(page, lambda: on_its_way, "the upload starts")
        with open(folder / "config.json", "a") as config:
            config.write("\n" * 5000)
        os.utime(folder / "config.json", (2_000_000_000, 2_000_000_000))
        on_its_way[0].abort()
        expect(window.get_by_role("alert")).to_have_text(re.compile(
            r"^Your browser can no longer read config\.json\. It was probably changed or moved after you chose it\."
            r"\s*Choose the files again\.$"))
        expect(window.get_by_role("button", name="Upload", exact=True)).to_be_hidden()

    def test_an_interrupted_upload_can_be_tried_again(self, tab, tiny):
        tab.allow("Failed to load resource", "NetworkError", "access control checks")
        page = tab.open("library")
        on_its_way = hold(page, "**/api/uploads", "POST")
        window = upload_model(page, tiny / "wide" / "vuln_hf_b")
        wait_for(page, lambda: on_its_way, "the upload starts")
        on_its_way[0].abort()
        expect(window.get_by_role("alert")).to_contain_text("The upload was interrupted.")
        window.get_by_role("button", name="Upload", exact=True).click()     # the files are still chosen
        wait_for(page, lambda: len(on_its_way) == 2, "the upload starts again")
        on_its_way[1].continue_()
        expect(page.locator("#notices")).to_contain_text("is in your library")

    def test_an_upload_is_not_lost_by_accident(self, tab, tiny):
        """It may take an hour. Whatever would end it asks first, or does nothing."""
        page = tab.open()
        tab.go("library")
        on_its_way = hold(page, "**/api/uploads", "POST")
        window = upload_model(page, tiny / "wide" / "vuln_hf")
        question = page.get_by_role("dialog", name="Cancel the upload?")
        wait_for(page, lambda: on_its_way, "the upload starts")

        page.mouse.click(10, 10)                                           # beside the dialog
        page.wait_for_timeout(200)
        expect(question).to_have_count(0)
        expect(window).to_contain_text("Uploading vuln_hf")
        for leave in (lambda: page.keyboard.press("Escape"), window.get_by_role("button", name="Close").click,
                      window.get_by_role("button", name="Cancel").click):
            leave()
            question.get_by_role("button", name="Keep uploading").click()
            expect(question).to_have_count(0)
            expect(window).to_contain_text("Uploading vuln_hf")
        page.go_back()                                                     # changes only the page behind it
        for times in (3, 4):
            for _ in range(times):                                         # browsers let a page object to it only once,
                page.keyboard.press("Escape")                              # as long as nothing else is done in between
            page.wait_for_timeout(200)
            assert page.locator("dialog[open]").count() <= 2               # never two questions at a time
            expect(window).to_contain_text("Uploading vuln_hf")

        on_its_way[0].continue_()
        expect(page.locator("#notices")).to_contain_text("is in your library")
        expect(page.get_by_role("dialog")).to_have_count(0)                # the question went, too
        expect(page.get_by_role("heading", level=1)).to_be_focused()       # of the page that came in between
        assert len(on_its_way) == 1

    def test_an_upload_asks_from_the_first_moment(self, tab, tiny, tmp_path):
        """The page looks at every file before it sends them. The dialog could be closed meanwhile, for example with the
        second click of a double click, and the upload went on where nobody could see or cancel it."""
        folder = shutil.copytree(tiny / "wide" / "vuln_hf", tmp_path / "from_a_slow_drive")
        tab.context.add_init_script(READ_WHEN_TOLD)
        page = tab.open("library")
        notices, question = page.locator("#notices"), page.get_by_role("dialog", name="Cancel the upload?")
        for go_on in (False, True):
            window = choose_model(page, folder)
            window.get_by_role("button", name="Upload", exact=True).dblclick()
            page.keyboard.press("Escape")
            expect(question).to_be_visible()
            expect(window).to_contain_text("Uploading from_a_slow_drive")
            if go_on:
                page.evaluate("readNow()")
                expect(notices).to_contain_text("from_a_slow_drive is in your library")
            else:
                question.get_by_role("button", name="Cancel the upload").click()
                expect(notices).to_contain_text("You cancelled the upload of from_a_slow_drive. It is not in your library.")
            expect(page.get_by_role("dialog")).to_have_count(0)
            assert tab.count("POST", "uploads") == go_on

    def test_escape_during_an_upload(self, tab, tiny):
        """The question comes and goes in front of the upload, which stays where it is."""
        page = tab.open("library")
        on_its_way = hold(page, "**/api/uploads", "POST")
        window = upload_model(page, tiny / "wide" / "vuln_hf")
        wait_for(page, lambda: on_its_way, "the upload starts")
        window.evaluate("box => { window.timesGone = 0; box.addEventListener('close', () => { timesGone += 1; }); }")
        page.keyboard.press("Escape")
        expect(page.get_by_role("dialog", name="Cancel the upload?")).to_be_visible()
        page.keyboard.press("Escape")
        expect(page.get_by_role("dialog")).to_have_count(1)
        expect(window.get_by_role("heading")).to_be_focused()
        assert page.evaluate("timesGone") == 0
        on_its_way[0].continue_()
        expect(page.get_by_role("dialog")).to_have_count(0)

    def test_an_upload_while_the_lists_cannot_be_loaded(self, tab, tiny, tmp_path):
        """The upload went well, but the page said right after it that this model is no longer on the server."""
        tab.allow("status of 503")
        page = tab.open()
        pick(page, "Model 1", "clone_a")
        page.route("**/api/library", lambda r: r.fulfill(status=503, json={"error": "Too many people are here."}))
        upload_model(page, shutil.copytree(tiny / "wide" / "vuln_hf", tmp_path / "no_list"), "Model 2")
        expect(page.get_by_role("combobox", name="Model 2")).to_have_value("no_list")
        expect(page.locator(".notice")).to_contain_text("no_list is in your library")
        expect(page.locator(".field-error")).to_have_count(0)
        tab.go("library")
        expect(page.get_by_role("button", name="Delete no_list", exact=True)).to_have_count(1)
        page.get_by_role("button", name="Add test data").click()
        rows = shutil.copy(tiny / "single.csv", tmp_path / "no_list_either.csv")
        page.locator("dialog input[type=file]").set_input_files(rows)
        page.get_by_role("dialog").get_by_role("button", name="Upload", exact=True).click()
        expect(page.get_by_role("button", name="Delete no_list_either")).to_have_count(1)
        wait_for(page, lambda: tab.count("GET", "library") > 2, "the page has tried to load them")

    def test_a_cancelled_upload_is_reported(self, tab, tiny):
        page = tab.open("library")
        on_its_way = hold(page, "**/api/uploads", "POST")
        upload_model(page, tiny / "wide" / "base").get_by_role("button", name="Cancel").click()
        wait_for(page, lambda: on_its_way, "the upload starts")
        page.get_by_role("button", name="Cancel the upload").click()
        expect(page.locator("#notices")).to_contain_text("You cancelled the upload of base. It is not in your library.")
        expect(page.get_by_role("dialog")).to_have_count(0)
        expect(page.get_by_role("button", name="Upload a model")).to_be_focused()

    def test_a_broken_upload_from_a_slow_drive(self, tab, tiny):
        """The page then reads all of the files, to see whether they have changed. Nothing could end that."""
        tab.allow("Failed to load resource", "NetworkError", "access control checks")
        page = tab.open("library")
        on_its_way = hold(page, "**/api/uploads", "POST")
        window = upload_model(page, tiny / "wide" / "vuln_hf_b")
        wait_for(page, lambda: on_its_way, "the upload starts")
        page.evaluate(READ_WHEN_TOLD)
        on_its_way[0].abort()
        window.get_by_role("button", name="Cancel").click()
        page.get_by_role("button", name="Cancel the upload").click()
        expect(page.locator("#notices")).to_contain_text("You cancelled the upload of vuln_hf_b.")
        expect(page.get_by_role("dialog")).to_have_count(0)

    def test_an_upload_says_how_far_it_is(self, tab, tiny):
        page = tab.page
        page.add_init_script("""const send = XMLHttpRequest.prototype.send;
            XMLHttpRequest.prototype.send = function (body) { window.sending = this.upload; send.call(this, body); };""")
        tab.open("library")
        on_its_way = hold(page, "**/api/uploads", "POST")
        window = upload_model(page, tiny / "wide" / "vuln_hf")
        wait_for(page, lambda: on_its_way, "the upload starts")
        for loaded, text in ((3_000_000, "3.0 MB of 12 MB"), (9_000_000, "9.0 MB of 12 MB")):
            page.evaluate("loaded => sending.dispatchEvent(new ProgressEvent('progress', { lengthComputable: true, loaded, total: 12e6 }))", loaded)
            expect(window).to_contain_text(text)
            expect(window.get_by_role("progressbar")).to_have_js_property("position", loaded / 12_000_000)
        on_its_way[0].continue_()
        expect(page.locator("#notices")).to_contain_text("is in your library")

    def test_one_file_of_rows_at_a_time(self, tab, tiny):
        """A browser that hands over what was dropped as files, and not as folders that can be read."""
        page = tab.open("library")
        page.get_by_role("button", name="Add test data").click()
        window, zone = page.get_by_role("dialog"), page.locator(".drop")
        drop = """(zone, names) => {
            const files = names.map((name) => new File(["code,label\\nint a;,0\\nint b;,1\\n"], name));
            for (const type of ["dragover", "drop"]) {
                const event = new Event(type, { cancelable: true });
                Object.defineProperty(event, "dataTransfer", { value: { files, items: [] } });
                zone.dispatchEvent(event);
                if (type === "dragover" && !(event.defaultPrevented && zone.classList.contains("over"))) throw new Error("it takes no files");
            }
        }"""
        zone.evaluate(drop, ["one.csv", "two.csv"])
        expect(window).to_contain_text("Choose one file at a time.")
        zone.evaluate(drop, ["dropped.csv"])
        expect(window).not_to_contain_text("Choose one file at a time.")
        expect(zone).not_to_have_class(re.compile("over"))
        window.get_by_role("button", name="Upload", exact=True).click()
        expect(page.locator("main")).to_contain_text("1 row labelled 0, 1 row labelled 1")

    def test_a_reload_asks_as_long_as_an_upload_runs(self, tab, tiny):
        page = tab.open("library")
        asked = []
        page.on("dialog", lambda d: (asked.append(d.type), d.dismiss()))
        on_its_way = hold(page, "**/api/uploads", "POST")
        upload_model(page, tiny / "wide" / "vuln_hf")
        wait_for(page, lambda: on_its_way, "the upload starts")
        page.evaluate("setTimeout(() => location.reload())")
        wait_for(page, lambda: asked == ["beforeunload"], "the browser asks")
        on_its_way[0].continue_()
        expect(page.locator("#notices")).to_contain_text("is in your library")
        page.reload()
        assert asked == ["beforeunload"]                                   # and not when nothing would be lost

    @pytest.mark.parametrize("good", [True, False])
    def test_closing_the_dialog_after_everything_was_sent(self, tab, tiny, tmp_path, good):
        """From then on the server finishes the upload by itself, so there is nothing to cancel and nothing to lose."""
        folder = shutil.copytree(tiny / "wide" / "commit_hf", tmp_path / "commits")
        if not good:
            tab.allow("status of 400")
            (folder / "model.safetensors").write_text("this is something else")
        tab.context.add_init_script(ANSWER_WHEN_TOLD)
        page = tab.open("library")
        window = upload_model(page, folder)
        expect(window).to_contain_text("Checking the files")
        expect(window.get_by_role("button", name="Cancel")).to_have_count(0)
        page.keyboard.press("Escape")
        expect(page.get_by_role("dialog")).to_have_count(0)
        wait_for(page, lambda: page.evaluate("Boolean(window.answer)"), "the server answers")
        page.evaluate("answer()")
        expect(page.locator("#notices")).to_contain_text("commits is in your library" if good else "commits was not uploaded.")

    @pytest.mark.parametrize("field, name", [(None, "third"), ("Model 2", "other")])
    def test_an_upload_that_ends_after_somebody_left(self, tab, tiny, tmp_path, field, name):
        """It changed the form that was stored, but not the one on the screen. A merge was then sent with a model that
        nobody saw, or the page did nothing any more."""
        tab.context.add_init_script(ANSWER_WHEN_TOLD)
        page = tab.open()
        for place, model in (("Model 1", "clone_a"), ("Model 2", "commit_hf"), ("Base model", "base")):
            pick(page, place, model)
        end = upload_and_go_on(tab, shutil.copytree(tiny / "wide" / "vuln_hf", tmp_path / name), field)
        tab.go("library")
        tab.go("merge")
        expect(page.get_by_role("combobox", name="Model 2")).to_have_value("commit_hf")
        end()
        page.get_by_label("Name of the merged model").fill("What is on the screen")
        expect(page.locator(".graph-model")).to_have_count(2)
        with page.expect_request("**/api/merge") as sent:
            page.get_by_role("button", name="Merge models").click()
        assert sent.value.post_data_json["models"] == ["server://clone_a", "server://commit_hf"]

    def test_a_table_only_gets_what_somebody_sees(self, tab, tiny, tmp_path):
        tab.context.add_init_script(ANSWER_WHEN_TOLD)
        page = tab.open("evaluate")
        folder = shutil.copytree(tiny / "wide" / "vuln_hf", tmp_path / "not in the table")
        end = upload_and_go_on(tab, folder, "Add a model")
        tab.go("library")
        tab.go("evaluate")
        end()
        page.reload()
        expect(page.get_by_role("heading", name="No scores yet")).to_be_visible()

    def test_an_upload_that_ends_while_somebody_goes_on(self, tab, tiny, tmp_path):
        """All fields were drawn again: what somebody was typing was lost, and so was what they had picked meanwhile."""
        tab.context.add_init_script(ANSWER_WHEN_TOLD)
        page = tab.open()
        first, second, third = (shutil.copytree(tiny / "wide" / "vuln_hf", tmp_path / name)
                                for name in ("one", "two", "three"))
        fields = page.locator(".graph-model [role=combobox]")

        def expect_models(*names):
            expect(fields).to_have_count(len(names))
            for field, name in zip(fields.all(), names):
                expect(field).to_have_value(name)
        pick(page, "Model 1", "clone_a")
        end = upload_and_go_on(tab, first, "Model 2")
        page.get_by_role("button", name="Add a model").click()
        page.keyboard.type("comm")
        end()
        expect_models("clone_a", "one", "comm")                             # in the field that it was meant for
        page.keyboard.press("Escape")
        end = upload_and_go_on(tab, second)
        page.get_by_role("combobox", name="Model 3").click()
        page.keyboard.type("commit")
        end()
        expect_models("clone_a", "one", "commit", "two")
        page.keyboard.type("_hf")
        page.keyboard.press("Enter")
        end = upload_and_go_on(tab, third, "Model 4")
        pick(page, "Model 4", "base")
        end()
        expect_models("clone_a", "one", "commit_hf", "base")

    @pytest.mark.parametrize("place, field", [("merge", "Model 2"), ("merge", None), ("evaluate", "Add a model")])
    def test_an_upload_and_another_page(self, tab, tiny, tmp_path, place, field):
        """Back and Forward during an upload draw the page anew. The upload went into the one that was gone: nobody saw
        the model, but "Merge models" used it, and so did the table on Evaluate."""
        folder = shutil.copytree(tiny / "wide" / "vuln_hf_b", tmp_path / "back_and_forth")
        page = tab.open("library")
        tab.go(place)
        if place == "merge":
            pick(page, "Model 1", "clone_a")
        on_its_way = hold(page, "**/api/uploads", "POST")
        upload_model(page, folder, field)
        wait_for(page, lambda: on_its_way, "the upload starts")
        page.go_back()
        expect(page.get_by_role("button", name="Add test data", include_hidden=True)).to_be_attached()
        page.go_forward()
        expect(page.get_by_role("combobox", name=field or "Model 2", include_hidden=True)).to_be_attached()
        on_its_way[0].continue_()
        expect(page.locator("#notices")).to_contain_text("is in your library")
        if place == "evaluate":
            page.reload()
            expect(page.get_by_role("combobox", name=field)).to_be_visible()
            expect(page.locator("main").get_by_text(re.compile("^back_and_forth"))).to_have_count(0)
        else:
            expect(page.get_by_role("combobox", name="Model 2")).to_have_value("")
            page.get_by_role("button", name="Merge models").click()
            expect(page.get_by_text("Pick model 2.")).to_be_visible()
            assert tab.count("POST", "merge") == 0

    @pytest.mark.parametrize("touch", [False, True])
    def test_a_double_click_opens_a_dialog(self, new_tab, tiny, touch):
        """The second click falls beside the dialog, where it closed it again, or on a button inside: with a double click
        on "Cancel" an upload was gone without the question."""
        tab = new_tab(has_touch=touch)
        page = tab.open("library")

        def twice(button):
            button.scroll_into_view_if_needed()
            x, y = middle_of(button)
            if touch:
                page.touchscreen.tap(x, y)
                page.wait_for_timeout(150)
                page.touchscreen.tap(x, y)
            else:
                page.mouse.dblclick(x, y, delay=30)
            page.wait_for_timeout(300)

        for name in ("Add test data", "Upload a model"):
            twice(page.get_by_role("button", name=name))
            expect(page.get_by_role("dialog", name=name)).to_be_visible()
            page.wait_for_timeout(600)
            page.mouse.click(10, 10)                                       # one click beside it closes it, though
            expect(page.get_by_role("dialog")).to_have_count(0)

        on_its_way = hold(page, "**/api/uploads", "POST")
        window = upload_model(page, tiny / "wide" / "vuln_hf")
        wait_for(page, lambda: on_its_way, "the upload starts")
        twice(window.get_by_role("button", name="Cancel"))
        expect(page.get_by_role("dialog", name="Cancel the upload?")).to_be_visible()
        expect(window).to_contain_text("Uploading vuln_hf")
        expect(page.get_by_role("button", name="Keep uploading")).to_be_focused()
        assert page.evaluate("String(getSelection())") == ""               # a double click selects a word
        on_its_way[0].continue_()
        expect(page.locator("#notices")).to_contain_text("is in your library")

    def test_selecting_a_text_leaves_the_dialog_open(self, tab, tiny):
        """Whoever drags the mouse over a sentence and lets go beside the dialog has not clicked there. The files that
        were chosen were gone."""
        page = tab.open("library")
        window = choose_model(page, tiny / "wide" / "vuln_hf")
        page.wait_for_timeout(600)                                         # until now it could be a double click
        text = window.get_by_text("Training leftovers are skipped.").bounding_box()
        page.mouse.move(text["x"] + 200, text["y"] + 8)
        page.mouse.down()
        page.mouse.move(10, text["y"] + 8, steps=5)
        page.mouse.up()
        expect(window.get_by_role("textbox")).to_have_value("vuln_hf")

    def test_job_that_fails_says_why(self, tab, server, tiny):
        """Three classes in the data, two in the model."""
        me = as_visitor(server, tab)
        data = me.add_dataset((tiny / "multi.csv").read_bytes(), label="Commits")
        job = me.start("evaluate", model="server://vuln_hf", dataset_ref=data, task="custom")
        page = tab.open(f"results/{job}")
        expect(page.locator(".record").get_by_role("alert")).to_be_visible(timeout=JOB_DONE)
        expect(page.locator(".record")).to_contain_text("Failed")
        expect(page.locator(".record")).not_to_contain_text("Traceback")

    def test_the_engine_uses_the_words_of_the_page(self, tab, server):
        """It also speaks to people at a command line. Visitors were told to "add --head-from <that model>"."""
        me = as_visitor(server, tab)
        scored = me.start("evaluate", model="server://base", dataset_ref="bundled://bigclonebench")
        checked = me.start("inspect", models=["server://vuln_hf", "server://commit_hf"], base="server://base")
        page = tab.open(f"results/{scored}")
        expect(page.locator(".record").get_by_role("alert")).to_contain_text(
            "On the Evaluate page, choose it under “Classifier from”.", timeout=JOB_DONE)
        tab.go(f"results/{checked}")
        expect(page.locator(".record")).to_contain_text(
            "borrow the classifier of one of the models on the Evaluate page", timeout=JOB_DONE)

    @pytest.mark.parametrize("address", ["results/no-such-job", "results/%"])
    def test_result_that_does_not_exist(self, tab, address):
        tab.allow("status of 404")
        expect(tab.open(address).get_by_role("heading", name="This result is not here")).to_be_visible()

    def test_unknown_address_opens_the_first_page(self, tab):
        expect(tab.open("nonsense/%").get_by_role("heading", level=1)).to_contain_text("Merge fine-tuned code models")


# ---- bad connections and bad timing ------------------------------------------------------------------

class TestTrouble:
    @pytest.fixture
    def finished(self, server, tab):
        """A finished job of this visitor."""
        me = as_visitor(server, tab)
        job = me.start("inspect", models=["server://vuln_hf", "server://vuln_hf_b"], base="server://base")
        me.finish(job)
        return job

    @pytest.fixture
    def refused(self, tab, server, tiny):
        """A form that the server will refuse: somebody has just deleted model 1. Returns what it will say."""
        tab.allow("status of 400")
        me = as_visitor(server, tab)
        model = me.add_model(tiny / "wide" / "vuln_hf_b", label="soon deleted")
        page = tab.open()
        for field, name in (("Model 1", "soon deleted"), ("Model 2", "vuln_hf"), ("Base model", "base")):
            pick(page, field, name)
        me.delete(f"/api/uploads/{model.partition('://')[2]}").ok()
        return f"soon deleted is no longer on the server. {EXPIRED}"

    def test_a_refusal_does_not_wait_for_the_lists(self, tab, refused):
        """On a slow connection it came twice as late as the answer of the server. By then somebody had picked another
        model, which got the blame, and what they were typing went into the wrong field."""
        page, errors = tab.page, tab.page.locator(".field-error")
        lists = hold(page, re.compile("/api/(library|jobs)$"), "GET")
        page.get_by_role("button", name="Merge models").click()
        expect(errors).to_have_text([refused])
        expect(page.get_by_role("combobox", name="Model 1")).to_be_focused()
        pick(page, "Model 1", "clone_a")
        expect(errors).to_have_count(0)
        name = page.get_by_label("Name of the merged model")
        name.click()
        page.keyboard.type("my ")
        wait_for(page, lambda: len(lists) == 2, "the page asks for the lists")
        for route in lists:
            with page.expect_response(route.request.url):
                route.continue_()
        page.keyboard.type("merge")
        expect(name).to_have_value("my merge")
        expect(errors).to_have_count(0)

    @pytest.mark.parametrize("meanwhile", ["another model", "a name", "another page"])
    def test_a_refusal_when_somebody_has_gone_on(self, tab, refused, meanwhile):
        page, error = tab.page, tab.page.locator("[data-field=model-0] > .field-error")
        merge = hold(page, "**/api/merge", "POST")
        page.get_by_role("button", name="Merge models").click()
        wait_for(page, lambda: merge, "the merge is sent")
        name = page.get_by_label("Name of the merged model")
        if meanwhile == "another model":
            model = pick(page, "Model 1", "clone_a")
            merge[0].continue_()
            panel = page.get_by_role("complementary", name="Your merge")
            expect(panel.get_by_role("alert")).to_contain_text(refused.partition(". ")[0])
            expect(error).to_have_count(0)                              # clone_a is not to blame
            expect(model).to_be_focused()
        elif meanwhile == "a name":
            name.click()
            page.keyboard.type("my ")
            merge[0].continue_()
            expect(error).to_have_text(refused)
            page.keyboard.type("merge")
            expect(name).to_have_value("my merge")
            wait_for(page, lambda: refused in tab.said(), "a screen reader says it, because the focus stays")
        else:
            tab.go("library")
            listed = page.get_by_text("soon deleted", exact=True)
            expect(listed).to_be_visible()
            merge[0].continue_()
            expect(page.locator(".notice")).to_have_text(f"Your merge did not start. {refused}")
            expect(listed).to_have_count(0)                             # the library no longer offers it either

    def test_server_restarts_while_the_page_opens(self, tab):
        tab.allow("status of 502")
        page, down = tab.page, [True]
        page.route(re.compile(r"/api/(library|jobs)$"), lambda r: r.fulfill(status=502, body="<html>Bad gateway</html>")
                   if down[0] else r.fallback())
        tab.open("library")
        expect(page.locator("#banner")).to_contain_text("The server has a problem right now")
        down[0] = False
        expect(page.locator("#banner")).to_be_empty()
        expect(page.get_by_text("Models on this server")).to_be_visible()

    def test_a_script_that_does_not_arrive(self, tab):
        """All scripts need each other. When one was missing, there was only a header and a footer, and no hint."""
        tab.allow("status of 503", "Loading module from", "Loading failed for the module", "Failed to load", "graph.js was preloaded")
        script, hint = "**/js/graph.js", "If nothing else appears here, reload it."
        tab.page.route(script, lambda route: route.fulfill(status=503, body="busy"))
        page = tab.open()
        expect(page.get_by_text(hint)).to_be_visible()
        page.unroute(script)
        page.reload()
        expect(page.get_by_role("heading", level=1)).to_be_visible()
        for view in VIEWS:
            tab.go(view)
            expect(page.get_by_text(hint)).to_have_count(0)
    def test_a_list_that_is_not_there_yet_does_not_look_empty(self, tab):
        tab.allow("Failed to load resource", "ERR_FAILED")
        page, held, down = tab.page, [], {"library", "jobs"}

        def answer(route):
            path = route.request.url.rpartition("/")[2]
            if path not in down:
                route.fallback()
            elif held is None:
                route.abort()
            else:
                held.append(route)
        page.route(re.compile("/api/(library|jobs)$"), answer)
        tab.open("library")
        for words, address in (("Loading your models", "library"), ("Loading your test data", "library"),
                               ("Loading your results", "results"), ("Loading your scores", "evaluate")):
            if address == "evaluate":
                page.evaluate("import('/js/view-evaluate.js').then((v) => "
                              "v.addToTable({ models: ['server://vuln_hf'], data: ['bundled://bigclonebench'] }))")
            tab.go(address)
            expect(page.get_by_text(words, exact=True)).to_be_visible()
        expect(page.get_by_role("button", name=re.compile("^Run"))).to_have_count(0)      # nobody knows what has run
        page.get_by_role("combobox", name="Add a model").click()
        expect(page.get_by_role("listbox")).to_contain_text("Loading your models")
        waiting, held = held, None
        for route in waiting:
            route.abort()
        again = page.get_by_role("option", name="Your models could not be loaded. Try again")
        expect(again).to_be_visible()
        down.remove("library")
        again.click()
        expect(page.get_by_role("option", name=re.compile("^vuln_hf"))).to_have_count(2)
        page.keyboard.press("Escape")
        expect(page.get_by_text("Your scores could not be loaded.")).to_be_visible()
        tab.go("results")
        expect(page.get_by_text("Your results could not be loaded.")).to_be_visible()
        down.clear()
        page.get_by_role("button", name="Try again").click()
        expect(page.get_by_text("Nothing here yet")).to_be_visible()

    def test_a_name_that_is_typed_before_the_list_is_there(self, tab):
        """The page kept asking to pick a model, although the right name stood in the field, and took it no more."""
        page = tab.page
        library = hold(page, "**/api/library", "GET")
        tab.open()
        fields = [page.get_by_role("combobox", name=name) for name in ("Model 1", "Model 2", "Base model")]
        for field, typed, keys in zip(fields, ("VULN_hf", "clone_a", "comm"), (["Tab"], ["ArrowDown", "Enter"], ["Tab"])):
            field.click()
            page.keyboard.type(typed)
            for key in keys:                                                # there was nothing below the name but "Upload a model"
                page.keyboard.press(key)
        errors = page.locator(".field-error")
        expect(errors).to_have_text(["Pick model 1.", "Pick model 2."])
        wait_for(page, lambda: library, "the page asks for the library")
        library[0].continue_()
        expect(fields[0]).to_have_value("vuln_hf")
        expect(page.locator(".facts", has_text="2 classes")).to_have_count(2)
        expect(errors).to_have_text(["No model here is called comm."])          # a part of a name is a question
        fields[2].click()
        page.keyboard.press("End")
        page.keyboard.press("Enter")
        expect(fields[2]).to_have_value("commit_hf")
        expect(errors).to_have_count(0)

        page.get_by_role("radio", name="Layer swap").check()
        page.reload()
        page.get_by_role("combobox", name="Labelled data for scoring").click()
        page.keyboard.type("bigclonebench (sample)")
        page.keyboard.press("Tab")
        expect(errors).to_have_text(["Pick labelled data to score the layer swaps with."])
        wait_for(page, lambda: len(library) == 2, "the page asks for the library")
        library[1].continue_()
        expect(page.get_by_role("combobox", name="Labelled data for scoring")).to_have_value("BigCloneBench (sample)")
        expect(errors).to_have_count(0)

    def test_the_keyboard_is_at_upload_when_the_list_arrives(self, tab):
        """The mark was gone with the new list, and Enter did nothing."""
        page = tab.page
        library = hold(page, "**/api/library", "GET")
        tab.open()
        page.get_by_role("combobox", name="Model 1").click()
        page.keyboard.press("ArrowDown")
        upload = page.get_by_role("option", name="Upload a model")
        expect(upload).to_have_class(re.compile("active"))
        wait_for(page, lambda: library, "the page asks for the library")
        library[0].continue_()
        expect(page.get_by_role("option", name="clone_a")).to_be_visible()
        expect(upload).to_have_class(re.compile("active"))
        page.keyboard.press("Enter")
        expect(page.get_by_role("dialog", name="Upload a model")).to_be_visible()

    def test_an_upload_that_the_network_answers(self, tab, tiny):
        """The page said: The server refused this request (200)."""
        page = tab.open("library")
        page.route("**/api/datasets", lambda r: r.fulfill(content_type="text/html", body="<html>Sign in to this network"))
        page.get_by_role("button", name="Add test data").click()
        dialog = page.get_by_role("dialog")
        dialog.locator("input[type=file]").set_input_files(tiny / "single.csv")
        dialog.get_by_role("button", name="Upload", exact=True).click()
        expect(dialog.get_by_role("alert")).to_have_text(
            "The MergeSE server cannot be reached.Something else answered instead, such as the sign-in page of your network.")

    def test_the_page_opens_while_the_server_is_away(self, tab):
        tab.allow("Failed to load resource", "ERR_FAILED")
        page = tab.page
        page.route("**/api/**", lambda r: r.abort())
        tab.open("library")
        expect(page.get_by_text("Your models could not be loaded.")).to_be_visible()
        page.unroute("**/api/**")
        page.locator("main").get_by_role("button", name="Try again").first.click()
        expect(page.get_by_text("Models on this server")).to_be_visible()

    def test_a_result_is_opened_while_the_server_is_away(self, tab, server):
        """It said "Loading" for ever, although the page asked for nothing any more until somebody pressed the button."""
        tab.allow("Failed to load resource", "ERR_FAILED")
        me, page = as_visitor(server, tab), tab.page
        me.finish(job := me.start("inspect", models=["server://vuln_hf", "server://commit_hf"], base="server://base", name="Opened later"))
        page.route("**/api/**", lambda r: r.abort())
        tab.open(f"results/{job}")
        expect(page.get_by_text("Your results could not be loaded.")).to_be_visible()
        expect(page.locator(".record").get_by_role("heading")).to_have_text("Not loaded")
        page.unroute("**/api/**")
        page.locator("main").get_by_role("button", name="Try again").click()
        expect(page.get_by_role("heading", name="Opened later")).to_be_visible()

    def test_connection_is_lost_and_comes_back(self, tab, server):
        tab.allow("ERR_INTERNET_DISCONNECTED", "Failed to load resource")
        me = as_visitor(server, tab)
        job = me.start("merge", models=["server://vuln_hf", "server://vuln_hf_b"], base="server://base", **LONG)
        page = tab.open(f"results/{job}")
        expect(page.get_by_role("button", name="Cancel")).to_be_visible()
        tab.context.set_offline(True)
        # Not that running jobs go on: if the server was restarted, they do not.
        expect(page.locator("#banner")).to_have_text("The server cannot be reached. Trying again every few seconds.")
        expect(page.locator(".record").get_by_role("alert")).to_have_count(0)

        # The page keeps asking for a result that it does not know yet, but it says only once that this does not work.
        asked = []
        page.on("request", lambda r: asked.append(r.url))
        tab.go("results/0123456789ab")
        alert = page.locator(".record").get_by_role("alert")
        expect(alert).to_contain_text("The MergeSE server cannot be reached.")
        first = alert.element_handle()
        wait_for(page, lambda: sum("0123456789ab" in url for url in asked) > 2, "it asks again")
        assert first.evaluate("alert => alert.isConnected"), "a new one would be read out again"

        tab.context.set_offline(False)
        expect(page.locator("#banner")).to_be_empty(timeout=40_000)
        expect(page.get_by_role("heading", name="This result is not here")).to_be_visible()
        tab.go(f"results/{job}")
        page.get_by_role("button", name="Cancel").click()
        expect(page.get_by_text("You cancelled this job.")).to_be_visible(timeout=JOB_DONE)

    @pytest.mark.parametrize("answer", [None, 429, 502])
    def test_the_details_of_a_result_come_later(self, tab, finished, answer):
        """The page asked for them only once. Without an answer, a check had no verdict and a merge no warnings, and the
        message about that was soon gone."""
        tab.allow("ERR_", "Failed to load resource", "status of (429|502)", "NetworkError", "access control checks")
        page, record = tab.page, tab.page.locator(".record")
        page.clock.install()
        page.route(f"**/api/jobs/{finished}/result", lambda r: r.fulfill(status=answer, body="<html>") if answer else r.abort())
        tab.open(f"results/{finished}")
        expect(record.get_by_role("heading", level=2)).to_be_visible()
        said = record.get_by_role("alert")
        expect(said).to_contain_text("The details of this result are not loaded yet. It may have warnings.")
        expect(said).to_contain_text("Trying again every few seconds.")
        expect(record.get_by_role("button", name="Delete")).to_be_visible()        # everything else can be used
        with page.expect_response("**/api/library"):                        # everything else is loaded again
            page.evaluate("window.dispatchEvent(new Event('focus'))")
        page.wait_for_timeout(300)
        expect(said).to_have_count(1)
        asked = []
        page.on("request", lambda r: asked.append(r.url) if r.url.endswith("/result") else None)
        for _ in range(60):
            page.clock.run_for(2000)
            page.wait_for_timeout(20)
        assert 3 <= len(asked) <= 8, "less and less often"
        page.unroute(f"**/api/jobs/{finished}/result")
        wait_for(page, lambda: page.clock.run_for(30_000) or not said.count(), "the details are there")  # not always at the first try: one may be under way
        expect(record).to_contain_text("These models can be merged")

    def test_a_result_that_expires_while_it_is_opened(self, tab, finished):
        tab.allow("status of 404")
        tab.page.route(f"**/api/jobs/{finished}/result", lambda r: r.fulfill(status=404, json={"error": "Gone"}))
        page = tab.open(f"results/{finished}")
        expect(page.get_by_role("heading", name="This result is not here")).to_be_visible()
        expect(page.locator(".record").get_by_role("alert")).to_have_count(0)

    def test_examples_come_later(self, tab):
        """One request without an answer, and there were none until the page was loaded again."""
        tab.allow("ERR_", "Failed to load resource", "NetworkError", "access control checks")
        page = tab.page
        page.route("**/api/presets", lambda r: r.abort())
        tab.open("evaluate")
        expect(page.get_by_text("No scores yet")).to_be_visible()
        expect(page.locator("#banner")).to_be_empty()                       # nothing that anybody made is missing
        example = {"id": "x", "kind": "evaluate", "title": "An example", "summary": "", "body": {}}
        page.route("**/api/presets", lambda r: r.fulfill(json={"presets": [example]}))
        for _ in range(2):
            with page.expect_response("**/api/library"):
                page.evaluate("window.dispatchEvent(new Event('focus'))")
            expect(page.get_by_role("button", name="An example")).to_be_visible()
            page.wait_for_timeout(2100)                                     # coming back twice at once counts as one
        assert tab.count("GET", "presets") == 1, "they do not change"

    def test_waiting_evaluations_start_while_the_page_is_in_the_background(self, tab):
        """The page sends two at a time. In the background it never saw that they had finished, and sent no more."""
        page = tab.open("evaluate")
        for name in ("vuln_hf", "vuln_hf_b", "clone_a"):
            pick(page, "Add a model", name)
        pick(page, "Add test data", "BigCloneBench (sample)")
        page.get_by_role("button", name="Run 3 evaluations").click()
        page.evaluate("""() => { Object.defineProperty(document, 'hidden', { get: () => true });
                                 document.dispatchEvent(new Event('visibilitychange')); }""")
        expect(page.get_by_text("1 evaluation will start when the running ones finish")).to_be_visible()
        wait_for(page, lambda: tab.count("POST", "evaluate") == 3, "the third one is sent", seconds=60)

    # How many rows to score. Everybody sees the scores of all on this server, so with the number of another test, there
    # would be nothing left to run.
    unused = itertools.count(10)

    def score_other_rows(self, page, rows=None):
        page.get_by_text("Settings", exact=True).click()
        page.get_by_label("Rows to score").fill(str(rows or next(self.unused)))

    @staticmethod
    def evaluations(me) -> int:
        return sum(job["kind"] == "evaluate" for job in me.get("/api/jobs").ok()["jobs"])

    def test_a_full_server_gets_the_evaluation_later(self, tab):
        """So many people can be waiting that the server takes no more jobs for a moment. It says when to try again."""
        tab.allow("status of 429")
        page, refused = tab.page, []

        def answer(route):
            if len(refused) == 2:
                route.continue_()
            else:
                refused.append(route)
                route.fulfill(status=429, headers={"Retry-After": "1" if len(refused) == 2 else "60"},
                              json={"error": "Too many jobs are waiting right now.", "hint": "Try again in a minute."})
        page.route("**/api/evaluate", answer)
        tab.open("evaluate")
        pick(page, "Add a model", "vuln_hf")
        pick(page, "Add test data", "BigCloneBench (sample)")
        self.score_other_rows(page)
        run = page.get_by_role("button", name="Run 1 evaluation")
        run.click()
        wait_for(page, lambda: tab.count("POST", "evaluate") == 1, "it is refused")
        expect(page.locator("main .note", has_text="Keep this page open")).to_have_text(
            "1 evaluation will start when the server has room. Keep this page open until then.")
        page.get_by_role("button", name="Stop after the running ones").click()
        run.click()                                                         # this one has nothing to wait for
        wait_for(page, lambda: tab.count("POST", "evaluate") > 1, "it is sent")
        expect(page.locator("a.score")).to_have_count(1, timeout=JOB_DONE)
        assert tab.count("POST", "evaluate") == 3
        expect(page.locator("#notices")).to_be_empty()

    @pytest.mark.parametrize("answer", [None, 502, 503, 521])
    def test_what_waits_is_sent_when_the_server_is_back(self, tab, server, answer):
        """It was gone after one request without an answer, such as during a restart, and nobody saw that in the morning."""
        tab.allow("ERR_", "Failed to load resource", "status of 5", "NetworkError", "access control checks")
        me, rows = as_visitor(server, tab), next(self.unused)

        def another(model, limit):
            return me.start("evaluate", model=f"server://{model}", dataset_ref="bundled://bigclonebench", limit=limit)
        me.post(f"/api/jobs/{another('vuln_hf', rows)}/cancel").ok()        # the same as one of the three, but none of them
        before, page = self.evaluations(me), tab.open("evaluate")
        for name in ("vuln_hf", "vuln_hf_b", "clone_a"):
            pick(page, "Add a model", name)
        pick(page, "Add test data", "BigCloneBench (sample)")
        self.score_other_rows(page, rows)
        run = page.get_by_role("button", name="Run 3 evaluations")
        expect(run).to_be_visible()
        page.route("**/api/**", lambda r: r.fulfill(status=answer, body="<html>") if answer else r.abort())
        run.click()
        waiting = page.locator("main .note", has_text="Keep this page open")
        expect(waiting).to_have_text("3 evaluations will start when the server answers again. Keep this page open until then.")
        expect(page.locator("#banner")).to_contain_text("Trying again every few seconds.")
        another("clone_a", next(self.unused))                               # nor is one from another tab
        me.post(f"/api/jobs/{another('vuln_hf_b', rows)}/cancel").ok()      # or one that was cancelled there
        page.unroute("**/api/**")
        expect(page.locator("a.score")).to_have_count(3, timeout=2 * JOB_DONE)
        expect(page.locator("#banner")).to_be_empty()
        expect(page.locator("#notices")).to_be_empty()
        assert self.evaluations(me) == before + 5

    @staticmethod
    def until_it_asks_rarely(page):
        """Nobody answers until the page asks only every half minute. Ends just after it has done so, and stops its clock."""
        failed = []
        page.on("requestfailed", failed.append)
        page.clock.pause_at(page.evaluate("Date.now() / 1000") + 1)
        for _ in range(4):
            page.clock.run_for(20_000)
            page.wait_for_timeout(200)
        before = len(failed)
        wait_for(page, lambda: page.clock.run_for(1000) or len(failed) > before, "it asks again")
        page.clock.run_for(2000)
        page.wait_for_timeout(200)
        expect(page.locator("#banner")).to_contain_text("Trying again")

    @pytest.mark.parametrize("comes_back", [True, False], ids=["", "by somebody who was there all the time"])
    def test_stopped_and_started_again_while_the_server_is_away(self, tab, comes_back):
        """The new ones waited for the end of a pause that belonged to the old ones, although the server was back."""
        tab.allow("ERR_", "Failed to load resource", "NetworkError", "access control checks")
        tab.page.clock.install()                                            # before the page sets its first timer
        page = tab.open("evaluate")
        pick(page, "Add a model", "vuln_hf")
        pick(page, "Add test data", "BigCloneBench (sample)")
        self.score_other_rows(page)
        run, stop = (page.get_by_role("button", name=name) for name in ("Run 1 evaluation", "Stop after the running ones"))
        page.route("**/api/**", lambda r: r.abort())
        run.click()
        self.until_it_asks_rarely(page)
        stop.click()
        page.unroute("**/api/**")
        if comes_back:
            page.evaluate("window.dispatchEvent(new Event('focus'))")
            expect(page.locator("#banner")).to_be_empty()
        run.click()
        page.clock.run_for(1000)
        expect(page.locator("a.waiting")).to_have_count(1)
        expect(page.locator("#banner")).to_be_empty()

    def test_run_after_the_server_was_away_while_two_others_ran(self, tab, server):
        """They have ended meanwhile. The page believed that they still run, and looked again only after half a minute."""
        tab.allow("ERR_", "Failed to load resource", "NetworkError", "access control checks")
        me, page = as_visitor(server, tab), tab.page
        others = {me.start("evaluate", model=f"server://{name}", dataset_ref="bundled://bigclonebench", limit=next(self.unused))
                  for name in ("vuln_hf_b", "clone_a")}
        for job in others:
            me.finish(job)

        def running(route):
            reply = route.fetch()
            route.fulfill(response=reply, json={"jobs": [{**job, "status": "running"} if job["id"] in others else job for job in reply.json()["jobs"]]})
        page.route("**/api/jobs", running)
        page.clock.install()
        tab.open("evaluate")
        pick(page, "Add a model", "vuln_hf")
        pick(page, "Add test data", "BigCloneBench (sample)")
        self.score_other_rows(page)
        expect(page.get_by_role("link", name="2 jobs running")).to_be_visible()
        page.route("**/api/**", lambda r: r.abort())
        self.until_it_asks_rarely(page)
        page.unroute_all(behavior="wait")
        page.get_by_role("button", name="Run 1 evaluation").click()
        wait_for(page, lambda: page.clock.run_for(100) or tab.count("POST", "evaluate"), "it is sent", seconds=4)
        expect(page.locator("#banner")).to_be_empty()

    def test_something_in_between_refuses_every_request(self, tab):
        """A firewall, for example. The page asked again and again without a word, and evaluations waited for "a moment"."""
        tab.allow("status of 403")
        page = tab.open("evaluate")
        pick(page, "Add a model", "vuln_hf")
        pick(page, "Add test data", "BigCloneBench (sample)")
        self.score_other_rows(page)
        page.route("**/api/**", lambda r: r.fulfill(status=403, content_type="text/html", body="<h1>Forbidden</h1>"))
        page.get_by_role("button", name="Run 1 evaluation").click()
        expect(page.locator("#banner")).to_have_text("The server refuses the requests of this page (403). Trying again every few seconds.")
        expect(page.get_by_text("1 evaluation will start when the server answers again")).to_be_visible()
        page.wait_for_timeout(2100)
        page.unroute("**/api/**")
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(page.locator("a.score")).to_have_count(1, timeout=JOB_DONE)
        expect(page.locator("#banner")).to_be_empty()
        assert tab.count("POST", "evaluate") == 1

    @pytest.mark.parametrize("where", ["elsewhere", "here, and the answer was lost", "before, and this request was lost"])
    def test_run_an_evaluation_that_has_failed(self, tab, server, where):
        """A program or another window tried it since the page last looked. "Run" took that for its own try, and did nothing."""
        tab.allow("ERR_", "Failed to load resource", "NetworkError", "access control checks")
        me, page, rows, lost = as_visitor(server, tab), tab.page, next(self.unused), []
        request = {"model": "server://vuln_hf", "dataset_ref": "bundled://bigclonebench", "limit": rows}
        earlier = [job["id"] for job in me.get("/api/jobs").ok()["jobs"]]

        def failed(route):
            reply = route.fetch()
            jobs = reply.json()["jobs"]                                     # the newest one comes first
            for job in [job for job in jobs if job["id"] not in earlier][-1:]:
                job.update(status="error", summary=None, error="It failed.")
            route.fulfill(response=reply, json={"jobs": jobs})
        page.route("**/api/jobs", failed)

        def lose(route):
            if lost:
                route.fallback()
            else:
                lost.append(where.startswith("before") or route.fetch().status)
                route.abort()
        page.route("**/api/evaluate", lose if where != "elsewhere" else lambda r: r.fallback())
        if where.startswith("before"):
            me.finish(me.start("evaluate", **request))
        tab.open("evaluate")
        pick(page, "Add a model", "vuln_hf")
        pick(page, "Add test data", "BigCloneBench (sample)")
        self.score_other_rows(page, rows)
        run = page.get_by_role("button", name="Run 1 evaluation")
        expect(run).to_be_visible()
        if where == "elsewhere":
            me.finish(me.start("evaluate", **request))
            run.click()
            expect(page.locator("a.score")).to_have_count(1, timeout=JOB_DONE)
        elif where.startswith("before"):
            expect(page.locator("a.failed")).to_have_count(1)
            run.click()
            expect(page.locator("a.score")).to_have_count(1, timeout=JOB_DONE)
        else:
            run.click()
            expect(page.locator("a.failed")).to_have_count(1, timeout=JOB_DONE)
            page.wait_for_timeout(3000)
        assert len(me.get("/api/jobs").ok()["jobs"]) == len(earlier) + (1 if "answer" in where else 2)
        page.unroute_all(behavior="wait")

    @pytest.mark.parametrize("what", ["merge", "upload"])
    def test_something_works_after_the_server_was_away(self, tab, tiny, what):
        """The page went on saying that the server cannot be reached, next to the job that it had just started there."""
        tab.allow("ERR_", "Failed to load resource", "NetworkError", "access control checks")
        tab.page.clock.install()
        page = tab.open("merge" if what == "merge" else "library")
        if what == "merge":
            for field, name in (("Model 1", "vuln_hf"), ("Model 2", "vuln_hf_b"), ("Base model", "base")):
                pick(page, field, name)
        else:
            page.get_by_role("button", name="Add test data").click()
            page.locator("dialog input[type=file]").set_input_files(tiny / "single.csv")
        page.wait_for_timeout(2100)
        page.route("**/api/**", lambda r: r.abort())
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        self.until_it_asks_rarely(page)
        page.unroute("**/api/**")
        page.get_by_role("button", name="Merge models" if what == "merge" else "Upload", exact=True).click()
        expect(page.get_by_text("1 job running" if what == "merge" else "single", exact=True)).to_be_visible()
        page.clock.run_for(1000)
        expect(page.locator("#banner")).to_be_empty()

    @pytest.mark.parametrize("again", [False, True], ids=["", "stopped and started again"])
    def test_an_evaluation_whose_answer_was_lost(self, tab, server, again):
        """The server has it. Sent again, it would run twice, and count twice."""
        tab.allow("ERR_", "Failed to load resource", "NetworkError", "access control checks")
        me, page, sent, still_run = as_visitor(server, tab), tab.page, [], [True]
        earlier = {job["id"] for job in me.get("/api/jobs").ok()["jobs"]}

        def running(route):
            reply = route.fetch()
            jobs = [{**job, **({"status": "running"} if still_run[0] and job["id"] not in earlier else {})} for job in reply.json()["jobs"]]
            route.fulfill(response=reply, json={"jobs": jobs})
        page.route("**/api/jobs", running)
        tab.open("evaluate")
        before = self.evaluations(me)
        for name in ("vuln_hf", "vuln_hf_b", "clone_a"):
            pick(page, "Add a model", name)
        pick(page, "Add test data", "BigCloneBench (sample)")
        self.score_other_rows(page)
        run = page.get_by_role("button", name="Run 3 evaluations")

        def lose(route):
            if route.request.url.endswith("/evaluate"):
                sent.append(route.fetch().status)
            route.abort() if sent else route.fallback()                     # from the first answer on
        page.route("**/api/**" if again else "**/api/evaluate", lose)
        run.click()
        if again:                                                           # nobody knows yet that it runs
            expect(page.locator("#banner")).to_contain_text("Trying again every few seconds.")
            page.get_by_role("button", name="Stop after the running ones").click()
            run.click()
            page.unroute("**/api/**", lose)
        waiting = page.locator("main .note", has_text="Keep this page open")
        expect(waiting).to_contain_text("1 evaluation will start when the running ones finish.")
        still_run[0] = False
        expect(page.locator("a.score")).to_have_count(3, timeout=2 * JOB_DONE)
        expect(waiting).to_have_count(0)
        assert sent == [202] * (1 if again else 3) and self.evaluations(me) == before + 3

    def test_an_evaluation_that_never_gets_an_answer(self, tab):
        """Everything else works, so it does not help to try for ever."""
        tab.allow("ERR_", "Failed to load resource", "NetworkError", "access control checks")
        page, sent = tab.page, []

        def answer(route):                                                  # nginx gives up, or there is no connection
            sent.append(route)
            if len(sent) % 2:
                route.fulfill(status=504, body="<html>")
            else:
                route.abort()
        page.clock.install()
        page.route("**/api/evaluate", answer)
        tab.open("evaluate")
        for name in ("vuln_hf", "vuln_hf_b"):
            pick(page, "Add a model", name)
        pick(page, "Add test data", "BigCloneBench (sample)")
        self.score_other_rows(page)
        page.clock.run_for(1000)
        start = page.evaluate("Date.now()")
        page.get_by_role("button", name="Run 2 evaluations").click()
        expect(page.locator("#banner")).to_have_text("The server has a problem right now. Trying again every few seconds.")
        gone, notice = "The MergeSE server cannot be reached. Check your connection and try again.", page.locator(".notice")
        for _ in range(60):
            page.clock.run_for(2500)
            if notice.count():
                break
            page.wait_for_timeout(100)
        expect(notice).to_contain_text(gone)
        expect(page.locator(".problems li")).to_have_text(f"vuln_hf on BigCloneBench (sample): {gone}")
        expect(page.get_by_role("button", name="Run 2 evaluations")).to_be_visible()
        assert len(sent) == 6 and page.evaluate("Date.now()") - start > 60_000, "a server that restarts needs a while"

    def test_what_waits_can_be_stopped_whatever_the_table_shows(self, tab, server):
        """After a change of the settings, nothing said that evaluations were waiting, and nobody could stop them. They were
        sent all the same, and on a public server each of them counts."""
        page, earlier = tab.open("evaluate"), {job["id"] for job in as_visitor(server, tab).get("/api/jobs").ok()["jobs"]}

        def answer(route):                                                  # as if the first two never ended
            reply = route.fetch()
            jobs = [{**job, **({} if job["id"] in earlier else {"status": "running"})} for job in reply.json()["jobs"]]
            route.fulfill(response=reply, json={"jobs": jobs})
        for name in ("vuln_hf", "vuln_hf_b", "clone_a", "commit_hf"):
            pick(page, "Add a model", name)
        pick(page, "Add test data", "BigCloneBench (sample)")
        self.score_other_rows(page)
        page.route("**/api/jobs", answer)
        page.get_by_role("button", name="Run 4 evaluations").click()
        waiting = page.locator("main .note", has_text="when the running ones finish")
        expect(waiting).to_have_text("2 evaluations will start when the running ones finish. Keep this page open until then.")
        page.get_by_role("button", name="Remove clone_a from the table").click()
        expect(waiting).to_contain_text(" finish. 1 of them is no longer in this table. Keep this page open")
        page.get_by_label("Rows to score").fill(str(next(self.unused)))
        expect(page.get_by_role("button", name="Run 3 evaluations")).to_be_visible()
        expect(waiting).to_contain_text(" finish. They are no longer in this table. Keep this page open")
        page.get_by_role("button", name="Remove BigCloneBench (sample) from the table").click()
        expect(page.locator(".scores")).to_have_count(0)
        expect(waiting).to_be_visible()
        page.get_by_role("button", name="Stop after the running ones").click()
        expect(waiting).to_have_count(0)
        page.unroute_all(behavior="wait")                                   # one of its answers may be on the way
        page.wait_for_timeout(4000)
        assert tab.count("POST", "evaluate") == 2

    def test_a_window_next_to_this_one(self, tab, server):
        """Both can be seen all the time. What the other one had started came after five minutes, and until then the page
        offered to score everything again."""
        page = tab.open("results")
        expect(page.get_by_role("heading", level=1)).to_be_visible()
        page.wait_for_timeout(2100)
        me = as_visitor(server, tab)
        me.finish(me.start("inspect", models=["server://vuln_hf", "server://vuln_hf_b"], name="From the other window"))
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(page.get_by_role("link", name=re.compile("From the other window"))).to_be_visible()

    def test_what_another_window_has_scored_does_not_run_again(self, tab, server):
        """Both can be seen, but a page follows only what it has started itself. This one still offered to run everything, and
        did."""
        me, rows, page = as_visitor(server, tab), next(self.unused), tab.open("evaluate")
        for name in ("vuln_hf", "vuln_hf_b"):
            pick(page, "Add a model", name)
        pick(page, "Add test data", "BigCloneBench (sample)")
        self.score_other_rows(page, rows)
        run = page.get_by_role("button", name="Run 2 evaluations")
        expect(run).to_be_visible()
        me.finish(me.start("evaluate", model="server://vuln_hf", dataset_ref="bundled://bigclonebench", limit=rows))
        run.click()
        expect(page.locator("a.score")).to_have_count(2, timeout=JOB_DONE)
        assert tab.count("POST", "evaluate") == 1

    def test_what_another_window_runs_takes_the_places(self, tab, server):
        """Two run at a time. The page sent more until it had seen what the other window had started."""
        me, page, still_run = as_visitor(server, tab), tab.open("evaluate"), [True]
        pick(page, "Add a model", "vuln_hf")
        pick(page, "Add test data", "BigCloneBench (sample)")
        self.score_other_rows(page)
        there = [me.start("evaluate", model=f"server://{name}", dataset_ref="bundled://bigclonebench", limit=next(self.unused))
                 for name in ("vuln_hf_b", "clone_a")]

        def running(route):
            reply = route.fetch()
            jobs = [{**job, **({"status": "running"} if still_run[0] and job["id"] in there else {})} for job in reply.json()["jobs"]]
            route.fulfill(response=reply, json={"jobs": jobs})
        page.route("**/api/jobs", running)
        page.get_by_role("button", name="Run 1 evaluation").click()
        expect(page.locator("main .note", has_text="Keep this page open")).to_contain_text("1 evaluation will start when the running ones finish.")
        page.wait_for_timeout(1000)
        assert tab.count("POST", "evaluate") == 0
        still_run[0] = False
        expect(page.locator("a.score")).to_have_count(1, timeout=JOB_DONE)

    def test_stopped_before_the_first_one_is_sent(self, tab):
        """The page looks what runs before it sends anything. Somebody presses "Stop" meanwhile."""
        page = tab.open("evaluate")
        pick(page, "Add a model", "vuln_hf")
        pick(page, "Add test data", "BigCloneBench (sample)")
        self.score_other_rows(page)
        held = hold(page, "**/api/jobs", "GET")
        page.get_by_role("button", name="Run 1 evaluation").click()
        wait_for(page, lambda: held, "the page looks what runs")
        page.get_by_role("button", name="Stop after the running ones").click()
        for look in held:
            look.continue_()
        expect(page.get_by_role("button", name="Run 1 evaluation")).to_be_visible()
        page.wait_for_timeout(500)
        assert tab.count("POST", "evaluate") == 0

    def test_nothing_is_sent_before_the_page_knows_what_runs(self, tab):
        """Another tab may have sent it already."""
        tab.allow("status of 500")
        page = tab.open("evaluate")
        pick(page, "Add a model", "vuln_hf")
        pick(page, "Add test data", "BigCloneBench (sample)")
        self.score_other_rows(page)
        page.route("**/api/jobs", lambda r: r.fulfill(status=500, json={"error": "The server had a problem."}), times=1)
        page.get_by_role("button", name="Run 1 evaluation").click()
        expect(page.locator("#banner")).to_contain_text("The server has a problem right now.")
        expect(page.locator("a.score")).to_have_count(1, timeout=JOB_DONE)
        asked = [answer for answer in tab.answers if answer[1] in ("jobs", "evaluate")]
        failed, sent = asked.index(("GET", "jobs", 500)), asked.index(("POST", "evaluate", 202))
        assert ("GET", "jobs", 200) in asked[failed:sent]

    def test_a_reload_asks_as_long_as_evaluations_wait(self, tab):
        """They wait in the page, so they would be lost with it."""
        page, asked = tab.open("evaluate"), []
        page.on("dialog", lambda d: (asked.append(d.type), d.dismiss()))
        for name in ("vuln_hf", "vuln_hf_b", "clone_a"):
            pick(page, "Add a model", name)
        pick(page, "Add test data", "BigCloneBench (sample)")
        self.score_other_rows(page)
        page.get_by_role("button", name="Run 3 evaluations").click()
        expect(page.get_by_text("1 evaluation will start when the running ones finish")).to_be_visible()
        page.evaluate("setTimeout(() => location.reload())")
        wait_for(page, lambda: asked == ["beforeunload"], "the browser asks")
        page.get_by_role("button", name="Stop after the running ones").click()
        page.reload()
        assert asked == ["beforeunload"]                                   # and not when nothing would be lost

    def test_leaving_during_a_delete(self, tab, finished):
        page = tab.open(f"results/{finished}")
        page.get_by_role("button", name="Delete", exact=True).click()
        held = hold(page, "**/api/jobs/*", "DELETE")
        page.locator("dialog").get_by_role("button", name="Delete").click()
        wait_for(page, lambda: held, "the delete is sent")
        tab.go("help")
        held[0].continue_()
        expect(page.get_by_role("dialog")).to_have_count(0)
        expect(page).to_have_url(re.compile("#/help$"))

    @pytest.mark.parametrize("button, place, message", [
        ("Merge models", "merge", "Your merge did not start."), ("Check compatibility", "inspect", "Your check did not start.")])
    def test_leaving_before_a_refusal(self, tab, button, place, message):
        """The form shows what the server refuses. Whoever had gone to another page was not told that nothing started."""
        tab.allow("status of 400")
        page = tab.open()
        pick(page, "Model 1", "vuln_hf")
        pick(page, "Model 2", "vuln_hf_b")
        pick(page, "Base model", "base")
        on_its_way = hold(page, f"**/api/{place}", "POST")
        page.get_by_role("button", name=button).click()
        wait_for(page, lambda: on_its_way, "the request")
        tab.go("library")
        on_its_way[0].fulfill(status=400, json={"error": "This model is gone.", "hint": "Pick it again.", "field": "models", "index": 1})
        expect(page.locator("#notices")).to_have_text(f"{message} This model is gone. Pick it again.")

    def test_leaving_before_evaluations_are_refused(self, tab):
        """Nothing told whoever had gone to another page that no scores will come."""
        tab.allow("status of 400")
        tab.remember("mergese.table", {"models": [{"ref": "server://vuln_hf"}, {"ref": "server://vuln_hf_b"}],
                                       "data": ["bundled://bigclonebench"], "limit": next(self.unused)})
        page = tab.open("evaluate")
        on_its_way = hold(page, "**/api/evaluate", "POST")
        page.get_by_role("button", name="Run 2 evaluations").click()
        tab.go("library")
        for n in (1, 2):
            wait_for(page, lambda n=n: len(on_its_way) == n, "the request")
            on_its_way[-1].fulfill(status=400, json={"error": "This is too much.", "hint": "Use fewer rows."})
        notice = page.locator(".notice")
        expect(notice).to_have_count(1)                                     # not one for each of them
        expect(notice).to_contain_text("An evaluation did not start.")
        wait_for(page, lambda: tab.count("POST", "evaluate") == 2, "both are refused")
        notice.get_by_role("link", name="See why").click()
        expect(page.locator(".problems li")).to_have_text("vuln_hf on BigCloneBench (sample) and vuln_hf_b on BigCloneBench "
                                                          "(sample): This is too much. Use fewer rows.")

    def test_closing_the_export_dialog_before_a_refusal(self, tab):
        """The dialog shows what the server refuses, but nobody saw it there any more."""
        tab.allow("status of 400")
        page = tab.open("library")
        page.get_by_role("button", name="Export vuln_hf", exact=True).click()
        page.get_by_role("radio", name="Hugging Face folder").check()
        held = hold(page, "**/api/export", "POST")
        page.locator("dialog").get_by_role("button", name="Export").click()
        wait_for(page, lambda: held, "the export is sent")
        page.keyboard.press("Escape")
        held[0].fulfill(status=400, json={"error": "The disk of this server is full.", "hint": "Try again later."})
        expect(page.locator("#notices")).to_have_text("Your export did not start. The disk of this server is full. Try again later.")

    def test_closing_the_export_dialog_while_it_starts(self, tab, finished):
        page = tab.open("library")
        page.get_by_role("button", name="Export vuln_hf", exact=True).click()
        page.get_by_role("radio", name="Hugging Face folder").check()
        held = hold(page, "**/api/export", "POST")
        page.locator("dialog").get_by_role("button", name="Export").click()
        wait_for(page, lambda: held, "the export is sent")
        page.keyboard.press("Escape")
        held[0].continue_()
        wait_for(page, lambda: tab.count("POST", "export"), "the export is accepted")
        page.wait_for_timeout(300)
        assert page.url.endswith("#/library"), "the page moved although the dialog was closed"
        expect(page.locator("#notices")).to_contain_text("Export finished", timeout=JOB_DONE)

    def test_job_list_from_before_a_start_does_not_hide_the_new_job(self, tab):
        """The list was asked for first but arrives last."""
        page = tab.open()
        expect(page.get_by_role("combobox", name="Model 1")).to_be_visible()
        pick(page, "Model 1", "vuln_hf")
        pick(page, "Model 2", "vuln_hf_b")
        pick(page, "Base model", "base")
        old = []
        page.route("**/api/jobs", lambda r: old.append(r) if not old else r.fallback())
        page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
        page.evaluate("import('./js/store.js').then(s => { s.loadJobs(); })")
        wait_for(page, lambda: old, "the job list is asked for")
        answer = old[0].fetch()                                             # made now, before the job exists
        page.get_by_role("button", name="Check compatibility").click()
        expect(page.get_by_role("link", name="1 job running")).to_be_visible()
        old[0].fulfill(response=answer)
        page.wait_for_timeout(300)
        expect(page.get_by_role("link", name="1 job running")).to_be_visible()
        expect(page.locator(".verdict")).to_be_visible(timeout=JOB_DONE)


class TestSessions:
    settings = {"REQUIRE_AUTH": 1, "ANON_DAILY_JOBS": 2, "ANON_MAX_ACTIVE": 1, "ADMIN_TOKEN": ADMIN}
    ROWS = b"code,label\nint a;,0\nint b;,1\n"

    @staticmethod
    def enter(page, key):
        page.get_by_role("button", name=re.compile("jobs? left today$")).click()
        page.get_by_label("Use an API key instead").fill(key)
        page.get_by_role("button", name="Use key").click()
        expect(page.get_by_role("button", name="77 jobs left today")).to_be_visible()

    def test_tabs_that_open_together_share_a_workspace(self, tab, tiny):
        """Both ask for a token. The answer that came second replaced the first one, and what was made with it."""
        held = {}
        tab.context.route("**/api/v1/anon-token", lambda r: held.setdefault(r.request.frame.page, r))
        first, second = tab.open("library"), tab.context.new_page()
        second.goto(tab.address + "#/library")
        wait_for(first, lambda: len(held) == 2, "both tabs ask for a token")
        for page in (first, second):
            with page.expect_response("**/api/v1/anon-token"):
                held[page].continue_()
            expect(page.get_by_role("button", name="2 jobs left today")).to_be_visible()
        first.get_by_role("button", name="Add test data").click()
        first.locator("dialog input[type=file]").set_input_files(tiny / "single.csv")
        first.locator("dialog").get_by_role("button", name="Upload", exact=True).click()
        expect(first.get_by_text("single", exact=True)).to_be_visible()
        for page in (first, second):
            assert "gone" not in page.locator("#notices").inner_text(), "a tab lost its workspace to the other one"
            page.reload()
            expect(page.get_by_text("single", exact=True)).to_be_visible()

    def test_a_browser_that_blocks_the_data_of_websites(self, tab, tiny):
        """It keeps no token, and it refuses everything else that a page can use to talk to its other tabs."""
        tab.context.add_init_script("""
            const no = () => { throw new DOMException('This is not allowed here.', 'SecurityError'); };
            Object.defineProperty(window, 'localStorage', { get: no });
            if (window.LockManager) LockManager.prototype.request = async () => no();""")
        page = tab.open("library")
        expect(page.get_by_role("button", name="2 jobs left today")).to_be_visible()
        page.get_by_role("button", name="Add test data").click()
        page.locator("dialog input[type=file]").set_input_files(tiny / "single.csv")
        page.get_by_role("dialog").get_by_role("button", name="Upload", exact=True).click()
        expect(page.get_by_text("single", exact=True)).to_be_visible()

    def test_a_key_has_a_workspace_of_its_own(self, tab, server, key):
        me = as_visitor(server, tab)
        me.add_dataset(self.ROWS, "mine.csv")
        Client(server, key).add_dataset(self.ROWS, "of the key.csv")
        page = tab.open()
        pick(page, "Model 1", "vuln_hf")
        tab.go("evaluate")
        pick(page, "Add a model", "vuln_hf")
        pick(page, "Add test data", "mine")
        expect(page.get_by_role("button", name="Run 1 evaluation")).to_be_visible()
        other = tab.context.new_page()
        other.goto(tab.address + "#/library")
        expect(other.get_by_text("mine", exact=True)).to_be_visible()

        page.get_by_role("button", name="2 jobs left today").click()
        expect(page.get_by_role("dialog")).to_contain_text("A key has its own models and results")
        page.keyboard.press("Escape")
        self.enter(page, key)
        expect(page.locator("#notices")).to_contain_text(
            "What you made as a visitor comes back when you forget the key")
        expect(page.get_by_text("No scores yet")).to_be_visible()    # it said that they were no longer on the server
        pick(page, "Add test data", "of the key")
        tab.go("merge")
        expect(page.get_by_role("combobox", name="Model 1")).to_have_value("")
        expect(other.get_by_text("of the key", exact=True)).to_be_visible()   # the other tab follows
        expect(other.get_by_text("mine", exact=True)).to_have_count(0)
        stored = page.evaluate("JSON.stringify({ ...localStorage })")
        assert stored.count(key) == 1, "the key is kept in more than one place"

        page.get_by_role("button", name="77 jobs left today").click()
        page.get_by_role("button", name="Forget the key in this browser").click()
        expect(page.locator("#notices .notice")).to_have_text(re.compile("The key is forgotten"))     # and only this
        expect(page.get_by_role("combobox", name="Model 1")).to_have_value("vuln_hf")
        tab.go("evaluate")
        expect(page.get_by_role("columnheader", name=re.compile("^mine"))).to_be_visible()
        expect(page.get_by_role("button", name="Run 1 evaluation")).to_be_visible()
        expect(other.get_by_text("mine", exact=True)).to_be_visible()
        assert key not in page.evaluate("JSON.stringify({ ...localStorage })")

    @pytest.mark.parametrize("what, where", [("table", "evaluate"), ("draft", "merge"), ("draft", "library")])
    def test_what_is_filled_in_when_a_key_ends_while_another_tab_is_open(self, tab, server, key, what, where):
        """The other tab wrote its empty form over it. That was seen after the next reload."""
        tab.allow("status of 403")
        form = "evaluate" if what == "table" else "merge"
        page, other = tab.open(form), tab.context.new_page()
        self.enter(page, key)
        other.add_init_script("""
            const { setItem } = Storage.prototype;
            window.written = [];
            Storage.prototype.setItem = function (name, value) { written.push(name); setItem.call(this, name, value); };""")
        other.goto(tab.address + "#/results")
        expect(other.get_by_role("button", name="77 jobs left today")).to_be_visible()
        half, name = page.get_by_text("Now add test data"), page.get_by_label("Name of the merged model")
        if what == "table":
            pick(page, "Add a model", "vuln_hf")
        else:
            name.fill("Not started yet")

        def is_there():
            expect(half).to_be_visible() if what == "table" else expect(name).to_have_value("Not started yet")
        is_there()
        if where != form:
            tab.go(where)
        switch_off(server, key)
        page.wait_for_timeout(2100)
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        for each in page, other:
            expect(each.locator("#notices")).to_contain_text("This API key has been switched off.")
        if where == form:
            is_there()
        page.reload()
        tab.go(form)
        is_there()
        assert f"mergese.{what}" not in other.evaluate("written")

    @pytest.mark.parametrize("what", ["draft", "table"])
    @pytest.mark.parametrize("change", ["a key is entered", "the key ends"])
    def test_another_tab_shows_the_same_form(self, tab, server, key, change, what):
        """Nobody has touched it there. When a key came, that tab wrote its older form over the newer one, and when a key
        ended, its form was empty."""
        tab.allow("status of 403")
        if change == "a key is entered":                                       # before that, nobody can be signed in here
            tab.context.route("**/api/v1/config", lambda r: r.fulfill(json={**r.fetch().json(), "anon_enabled": False}))
        form, data = ("merge" if what == "draft" else "evaluate"), ("BigCloneBench (sample)", "GPTCloneBench (sample)")
        page, other = tab.open(form), tab.context.new_page()

        def fill_in(step):
            if what == "draft":
                page.get_by_label("Name of the merged model").fill(f"Idea {step}")
            else:
                pick(page, "Add test data", data[step - 1])

        def is_there(where, step):
            if what == "draft":
                expect(where.get_by_label("Name of the merged model")).to_have_value(f"Idea {step}")
            else:
                for name in data[:step]:
                    expect(where.get_by_role("button", name=f"Remove {name}")).to_be_visible()
        if change == "the key ends":
            self.enter(page, key)
        fill_in(1)
        other.goto(tab.address + f"#/{form}")
        is_there(other, 1)
        fill_in(2)
        if change == "the key ends":
            switch_off(server, key)
            page.wait_for_timeout(2100)
            page.evaluate("window.dispatchEvent(new Event('focus'))")
        else:
            page.get_by_label("API key").fill(key)
            page.keyboard.press("Enter")
        for each in page, other:
            expect(each.locator("#notices")).to_contain_text("You are using your API key now." if "entered" in change else "This API key has been switched off.")
            is_there(each, 2)
        for each in page, other:
            each.reload()
            is_there(each, 2)

    def test_whoever_comes_back_from_a_key_may_have_results(self, tab, key):
        """Somebody new has none, and the page says so at once. After some time with a key, it has to look first."""
        page = tab.open("results")
        expect(page.get_by_role("button", name="2 jobs left today")).to_be_visible()
        expect(page.get_by_text("Nothing here yet")).to_be_visible()
        self.enter(page, key)
        page.get_by_role("button", name="77 jobs left today").click()
        jobs = hold(page, "**/api/jobs", "GET")
        page.get_by_role("button", name="Forget the key in this browser").click()
        expect(page.get_by_text("Loading your results")).to_be_visible()
        expect(page.get_by_text("Nothing here yet")).to_have_count(0)
        wait_for(page, lambda: jobs, "the page asks for them")
        for route in jobs:
            route.continue_()
        expect(page.get_by_text("Nothing here yet")).to_be_visible()

    def test_a_key_that_is_cleared_with_everything_else(self, tab, key):
        """Somebody clears all that this website keeps in the browser. A tab that stays open must not go on with the key."""
        page, other = tab.open("library"), tab.context.new_page()
        self.enter(page, key)
        other.goto(tab.address + "#/library")
        other.evaluate("localStorage.clear()")
        expect(page.locator("#notices")).to_contain_text("The key is forgotten in this browser.")
        expect(page.get_by_role("button", name="2 jobs left today")).to_be_visible()

    def test_evaluations_that_wait_stay_with_their_workspace(self, tab, server, key):
        """They would run on the key's budget, and their scores would appear in a workspace that never asked for them."""
        me = as_visitor(server, tab)
        me.start("merge", models=["server://vuln_hf", "server://vuln_hf_b"], base="server://base", **LONG)
        page = tab.open("evaluate")
        expect(page.get_by_role("link", name="1 job running")).to_be_visible()
        pick(page, "Add a model", "vuln_hf")
        pick(page, "Add test data", "BigCloneBench (sample)")
        page.get_by_role("button", name="Run 1 evaluation").click()               # a visitor may run one job at a time here
        expect(page.get_by_text("1 evaluation will start when the running ones finish")).to_be_visible()
        self.enter(page, key)
        page.wait_for_timeout(3500)                                             # it looks for a free place every 1.5 s
        assert tab.count("POST", "evaluate") == 0
        assert Client(server, key).get("/api/jobs").ok()["jobs"] == []

    @staticmethod
    def stored(tab, key, by):
        """A key from an earlier visit. Returns the name under which the browser keeps it."""
        name, value = {"the page of today": ("mergese.key", {"secret": key, "workspace": "cli_1"}),
                       "the page of version 2.0": ("mergese_token", {"token": key, "exp": 0})}[by]
        tab.remember(name, value)
        return name

    @pytest.mark.parametrize("by", ["the page of today", "the page of version 2.0"])
    @pytest.mark.parametrize("why", ["not known", "switched off"])
    def test_a_key_that_does_not_work_any_more(self, tab, server, key, why, by):
        tab.allow("status of 40[13]")
        if why == "switched off":
            switch_off(server, key)
            says = "This API key has been switched off. Ask the operator for a new one."
        else:
            key = "mse_live_gone"
            says = "The server does not accept your API key any more. Ask the operator for a new one."
        entry = self.stored(tab, key, by)
        page = tab.open("results")
        expect(page.locator("#notices")).to_contain_text(says)
        expect(page.get_by_role("button", name="2 jobs left today")).to_be_visible()
        expect(page.get_by_text("Nothing here yet")).to_be_visible()
        assert key not in (page.evaluate(f"localStorage.getItem('{entry}')") or ""), "the server is asked about it every time"

    def test_a_key_that_is_switched_off_while_somebody_uses_it(self, tab, server, key):
        tab.allow("status of 403")
        page = tab.open()
        self.enter(page, key)
        for field, model in (("Model 1", "vuln_hf"), ("Model 2", "vuln_hf_b"), ("Base model", "base")):
            pick(page, field, model)
        page.get_by_label("Name of the merged model").fill("Started all the same")
        switch_off(server, key)
        page.get_by_role("button", name="Merge models").click()
        expect(page.get_by_role("heading", name="Started all the same", level=2)).to_be_visible()
        expect(page.locator("#notices")).to_contain_text("This API key has been switched off. Ask the operator for a "
                                                         "new one. You now see what you have as a visitor.")

    @pytest.mark.parametrize("where, button, form", [("library", "Merge clone_a", "merge"),
                                                     ("library", "Evaluate clone_a", "evaluate"),
                                                     ("results", "Merge these models", "merge")])
    def test_a_form_that_was_filled_in_from_another_page(self, tab, server, key, where, button, form):
        """The key stops working before anybody has touched the form itself. What is in it stays all the same."""
        tab.allow("status of 40[34]")
        me = Client(server, key)
        if where == "results":
            me.finish(me.start("inspect", models=["server://clone_a", "server://vuln_hf"]))
        self.stored(tab, key, "the page of today")
        page = tab.open(where)

        def filled_in():
            if form == "merge":
                expect(page.get_by_role("combobox", name="Model 1")).to_have_value("clone_a")
            else:
                expect(page.get_by_role("button", name="Remove clone_a from the table")).to_be_visible()

        page.get_by_role("button", name=button, exact=True).click()
        filled_in()
        switch_off(server, key)
        tab.go("results/gone")
        expect(page.locator("#notices")).to_contain_text("This API key has been switched off.")
        tab.go(form)
        filled_in()

    @pytest.mark.parametrize("by", ["the page of today", "the page of version 2.0"])
    def test_a_firewall_does_not_cost_anybody_the_key(self, tab, key, by):
        tab.allow("status of 403")
        entry = self.stored(tab, key, by)
        tab.context.route(re.compile("/api/(v1/limits|jobs|library)"),
                          lambda r: r.fulfill(status=403, body="<h1>Forbidden</h1>"))
        page = tab.open("results")
        expect(page.get_by_text("could not be loaded")).to_be_visible()
        assert key in page.evaluate(f"localStorage.getItem('{entry}')")

    @pytest.mark.parametrize("who", ["visitor", "visitor of yesterday", "key"])
    def test_whoever_used_the_page_of_version_2_0(self, tab, server, key, who):
        """It kept visitors and keys in one entry, under another name than the page has now."""
        me = Client(server, key) if who == "key" else visitor(server)
        me.add_dataset(self.ROWS, "made before.csv")
        until = {"visitor": 9_999_999_999, "visitor of yesterday": 1, "key": 0}[who]
        tab.remember("mergese_token", {"token": me.token, "exp": until})
        page = tab.open("library")
        expect(page.get_by_text("made before", exact=True)).to_be_visible()
        expect(page.get_by_role("button", name=f"{77 if who == 'key' else 2} jobs left today")).to_be_visible()
        expect(page.locator("#notices")).to_be_empty()                        # nothing has changed for them
        of_key, of_visitor, for_the_old_page = page.evaluate(self.KEPT)
        assert for_the_old_page == of_visitor
        assert (of_key, of_visitor) == (me.token, None) if who == "key" else of_visitor
        page = tab.context.new_page()
        page.goto(tab.address + "#/library")
        expect(page.get_by_text("made before", exact=True)).to_be_visible()

    KEPT = """['mergese.key', 'mergese.visitor', 'mergese_token'].map((name) => {
        const kept = JSON.parse(localStorage.getItem(name)); return kept && (kept.secret || kept.token); })"""

    def test_the_page_of_version_2_0_finds_the_workspace(self, tab):
        """The operator can go back to it. Everybody who had opened the new page then saw an empty workspace."""
        page = tab.open("library")
        for renewed in (False, True):
            expect(page.get_by_role("button", name="2 jobs left today")).to_be_visible()
            ours, theirs = page.evaluate("['mergese.visitor', 'mergese_token'].map((name) => JSON.parse(localStorage[name]))")
            assert theirs == {"token": ours["token"], "exp": ours["expires_at"]} and theirs["exp"] > time.time(), renewed
            page.evaluate(LET_THE_VISIT_EXPIRE)
            page.reload()

    @pytest.mark.parametrize("ours, theirs, counts", [("fresh", "later", "ours"), ("expired", "later", "theirs"),
                                                      ("expired", "expired before", "ours")])
    def test_whoever_used_the_page_of_version_2_0_in_between(self, tab, server, ours, theirs, counts):
        """The operator went back to it for some days. Where somebody worked last is what they want to see."""
        now = time.time()
        until = {"fresh": now + 40_000, "later": now + 90_000, "expired": now - 100, "expired before": now - 5000}
        for name, entry, field, state in (("ours", "mergese.visitor", "expires_at", ours), ("theirs", "mergese_token", "exp", theirs)):
            somebody = visitor(server)
            somebody.add_dataset(self.ROWS, f"{name}.csv")
            tab.remember(entry, {"token": somebody.token, field: until[state]})
        page = tab.open("library")
        expect(page.get_by_text(counts, exact=True)).to_be_visible()
        expect(page.get_by_text("theirs" if counts == "ours" else "ours", exact=True)).to_have_count(0)

    def test_refused_session_is_replaced_once(self, tab):
        """Several requests are refused, one of them only after the new session has begun."""
        tab.allow("status of 401")
        tab.context.add_init_script("""localStorage.getItem('mergese.visitor') ||
            localStorage.setItem('mergese.visitor', '{"token": "broken", "expires_at": 9999999999}')""")
        page, late = tab.page, []
        page.route("**/api/v1/limits", lambda r: late.append(r)
                   if r.request.headers.get("authorization") == "Bearer broken" else r.fallback())
        tab.open("library")
        expect(page.get_by_text("Models on this server")).to_be_visible()
        expect(page.get_by_role("button", name="2 jobs left today")).to_be_visible()
        late[0].continue_()
        wait_for(page, lambda: tab.count("GET", "v1/limits") == 3, "the refused request is repeated")
        assert tab.count("POST", "v1/anon-token") == 1
        expect(page.locator("#notices")).to_contain_text(
            "Your earlier uploads and results are gone. The server deletes them after 48 hours.")

    def test_late_public_answer_does_not_replace_the_private_one(self, tab):
        page, public = tab.page, []

        def slow(route):
            if "authorization" in route.request.headers:
                route.fallback()
            else:
                public.append(route)
        page.route("**/api/library", slow)
        tab.open("library")
        expect(page.get_by_text("Models on this server")).to_be_visible()
        wait_for(page, lambda: public, "the public list is asked for")
        public[0].continue_()
        page.wait_for_timeout(500)
        expect(page.get_by_text("Models on this server")).to_be_visible()

    def test_daily_budget_used_up_in_another_tab(self, tab, server, tiny):
        tab.allow("status of 429")
        me = as_visitor(server, tab)
        page = tab.open("evaluate")
        expect(page.get_by_role("button", name="2 jobs left today")).to_be_visible()
        for name in ("vuln_hf", "vuln_hf_b"):
            pick(page, "Add a model", name)
        pick(page, "Add test data", "BigCloneBench (sample)")
        for _ in range(2):
            me.finish(me.start("inspect", models=["server://vuln_hf", "server://vuln_hf_b"]))
        page.get_by_role("button", name="Run 2 evaluations").click()
        expect(page.locator("#notices").get_by_role("paragraph")).to_contain_text(re.compile(r"\b(today|daily)\b", re.I))
        expect(page.get_by_role("button", name="0 jobs left today")).to_be_visible()
        page.wait_for_timeout(1500)
        assert tab.count("POST", "evaluate") == 1, "the page keeps asking although the day is used up"


class TestSignIn:
    """A public server asks visitors to pass a Cloudflare check. Here a stand-in plays Cloudflare."""
    settings = {"REQUIRE_AUTH": 1, "ADMIN_TOKEN": ADMIN}
    WIDGET = """window.turnstile = {
        render(box, options) { this.box = box; %s; return "widget"; },
        remove() { this.box.replaceChildren(); } };"""

    @pytest.fixture
    def checked(self, tab):
        """A tab on a server that wants the check, except from visitors that it knows. The argument is what the widget does."""
        def config(route):
            answer = route.fetch()
            route.fulfill(response=answer, json={**answer.json(), "turnstile_required": True, "turnstile_site_key": "test"})

        def token(route):
            answer = route.fetch()
            if route.request.post_data_json.get("cf_turnstile_response") or answer.json()["renewed"]:
                route.fulfill(response=answer)
            else:
                route.fulfill(status=403, json={"error": "The check that you are a person did not succeed."})
        tab.context.route("**/api/v1/config", config)
        tab.context.route("**/api/v1/anon-token", token)

        def open_with(behaviour):
            script = self.WIDGET % behaviour if behaviour else None
            tab.context.route("https://challenges.cloudflare.com/**", lambda r: r.fulfill(
                content_type="text/javascript", body=script) if script else r.abort())
            return tab.open()
        return open_with

    FORGOTTEN = {"token": "YW5vbl9nb25lOjE.c2ln", "expires_at": 1}        # the server does not know this visitor any more

    def test_check_that_passes_by_itself_is_never_seen(self, checked):
        page = checked("setTimeout(() => options.callback('yes'), 100)")
        expect(page.get_by_role("button", name=re.compile("jobs left today$"))).to_be_visible()
        expect(page.locator("#check")).to_be_hidden()

    @pytest.mark.parametrize("answers", ["quick", "slow"])
    @pytest.mark.parametrize("place", ["merge", "evaluate", "library", "results"])
    def test_somebody_new_has_nothing_to_wait_for(self, tab, place, answers):
        """With the first token, the page began to load what a new visitor cannot have yet, and said so for a moment. And the
        models of the server, which come with it, pushed the test data down."""
        page, lists = tab.page, []
        if answers == "quick":                                                 # the page waits for them with its first look
            tab.context.add_init_script(TestFirstLook.WATCH)
        for name in "library", "jobs":
            page.route(f"**/api/{name}", lambda r: lists.append(r) if r.request.headers.get("authorization") else r.fallback())
        tab.open(place)
        wait_for(page, lambda: len(lists) == 2, "the page has a token, and asks for the lists")
        if answers == "slow":
            expect(page.locator("#view h1")).to_be_visible()
        for route in lists:
            page.wait_for_timeout(200)
            expect(page.get_by_text(re.compile("^Loading"))).to_have_count(0)
            route.continue_()
        page.wait_for_timeout(300)
        assert answers == "slow" or page.evaluate("moved") == []

    @pytest.mark.parametrize("keys", [["Tab"], ["ArrowDown", "Enter"]])
    def test_somebody_new_is_quicker_than_the_list(self, tab, keys):
        """The page said that no model here has this name, and the arrow led to the form for uploads."""
        page, library = tab.page, []
        page.route("**/api/library", lambda r: library.append(r) if r.request.headers.get("authorization") else r.fallback())
        tab.open()
        wait_for(page, lambda: library, "the page has a token, and asks for the models")
        model = page.get_by_role("combobox", name="Model 1")
        model.click()
        expect(page.get_by_text("Loading your models")).to_have_count(0)       # there are none
        model.press_sequentially("vuln_hf")
        expect(page.locator(".pick", has=model).get_by_text("Loading your models")).to_be_visible()
        for each in keys:
            page.keyboard.press(each)
        expect(page.get_by_role("listbox")).to_have_count(0)
        page.wait_for_timeout(100)
        expect(page.get_by_role("dialog")).to_have_count(0)
        expect(page.get_by_text("No model here is called")).to_have_count(0)
        library[0].continue_()
        wait_for(page, lambda: "server://vuln_hf" in (page.evaluate("localStorage.getItem('mergese.draft')") or ""), "the form has the model")
        expect(model).to_have_value("vuln_hf")

    def test_names_that_are_there_do_not_wait_for_the_others(self, tab):
        """The arrow keys waited for the whole list."""
        page, library = tab.page, []
        page.route("**/api/library", lambda r: library.append(r) if r.request.headers.get("authorization") else r.fallback())
        tab.open("evaluate")
        wait_for(page, lambda: library, "the page has a token, and asks for the test data")
        data = page.get_by_role("combobox", name="Add test data")
        data.press_sequentially("clone")
        expect(page.locator(".pick", has=data).get_by_text("Loading your test data")).to_be_visible()
        page.keyboard.press("ArrowDown")
        expect(page.get_by_role("option", name="BigCloneBench (sample)")).to_have_class(re.compile("active"))
        library[0].continue_()

    def test_a_key_is_forgotten_where_nobody_was_a_visitor(self, tab, checked, key):
        """Without the key, they cannot have any results. No check has to be passed to see that."""
        tab.remember("mergese.key", {"secret": key, "workspace": "old"})
        page = checked(self.CLICK)
        tab.go("results")
        page.get_by_role("button", name="77 jobs left today").click()
        page.get_by_role("button", name="Forget the key in this browser").click()
        expect(page.get_by_role("button", name="I am a person")).to_be_visible()
        expect(page.get_by_text("Nothing here yet")).to_be_visible()

    @pytest.mark.parametrize("visitors", [True, False])
    def test_the_help_about_visitors_and_keys(self, tab, visitors):
        def config(route):
            answer = route.fetch()
            route.fulfill(response=answer, json={**answer.json(), "anon_enabled": visitors})
        tab.context.route("**/api/v1/config", config)
        limits = tab.open("help/privacy").locator("#limits-text")
        expect(limits).to_contain_text("Only you can see your uploads and results on this site.")
        expect(limits).to_contain_text("An API key has its own models and results.")
        expect(limits.get_by_text("Visitors can run")).to_have_count(int(visitors))

    CLICK = """setTimeout(() => {
            options['before-interactive-callback']();
            const b = document.createElement('button'); b.textContent = 'I am a person';
            b.onclick = () => options.callback('yes'); box.append(b); }, 100)"""

    def test_page_can_be_used_before_the_check_and_the_request_waits(self, tab, checked):
        tab.context.add_init_script(PATIENT)
        page = checked(self.CLICK)
        person = page.get_by_role("button", name="I am a person")
        expect(person).to_be_visible()
        page.get_by_role("button", name="Upload a model").click()
        page.get_by_role("link", name="Library").click()
        for _ in range(3):
            page.get_by_role("button", name="Add test data").click()
        page.wait_for_timeout(300)
        expect(page.get_by_role("dialog")).to_have_count(0)            # it would cover the check
        person.click()
        expect(page.get_by_role("dialog")).to_be_visible()             # the pressed button goes on by itself
        page.wait_for_timeout(200)                                     # only once, and not for the page that was left
        assert page.locator("dialog h2").all_inner_texts() == ["Add test data"]
        assert [a for a in tab.answers if a[2] >= 400] == []

    def test_one_check_is_enough_for_all_tabs(self, tab, checked):
        first, second = checked(self.CLICK), tab.context.new_page()
        second.goto(tab.address + "#/results")
        for page in (first, second):
            expect(page.get_by_role("button", name="I am a person")).to_be_visible()
        expect(second.get_by_text("Nothing here yet")).to_be_visible()  # true for somebody who was never here
        first.get_by_role("button", name="I am a person").click()
        for page in (first, second):
            expect(page.locator("#check")).to_be_hidden()
            expect(page.get_by_role("button", name=re.compile("jobs left today$"))).to_be_visible()

    def test_the_check_is_in_the_way_of_what_somebody_made(self, tab, server, checked):
        """The token of last week has expired. Nothing is loaded before the check, and nothing is empty either."""
        tab.allow("status of 403")
        tab.remember("mergese.visitor", self.FORGOTTEN)
        tab.context.add_init_script(PATIENT)
        page = checked(self.CLICK)
        expect(page.get_by_role("button", name="I am a person")).to_be_visible()
        expect(page.get_by_role("button", name="Merge models")).to_be_visible()    # the form does not wait for the lists
        for address, what in (("results", "results"), ("library", "models")):
            tab.go(address)
            expect(page.get_by_text(f"Finish the check above to see your {what}.")).to_be_visible()
        page.clock.install()
        page.clock.pause_at(page.evaluate("Date.now() / 1000") + 1)           # from here on, no request is sent by a timer
        page.get_by_role("button", name="I am a person").click()
        expect(page.get_by_role("main").get_by_text("vuln_hf", exact=True)).to_be_visible()

    @staticmethod
    def use(page, key):
        page.get_by_text("I have an API key").click()
        page.get_by_label("API key").fill(key)
        page.keyboard.press("Enter")
        expect(page.locator("#check")).to_be_hidden()

    @staticmethod
    def forget(page):
        page.get_by_role("button", name=re.compile("jobs left today$")).click()
        page.get_by_role("button", name="Forget the key in this browser").click()
        expect(page.get_by_role("button", name="I am a person")).to_be_visible()

    def test_an_open_result_when_its_key_is_forgotten(self, tab, server, checked, key):
        """The page then said that it was loading, next to an empty log."""
        tab.allow("status of 404")
        me = Client(server, key)
        job = me.finish(me.start("inspect", models=["server://vuln_hf", "server://vuln_hf_b"], name="Mine"))["id"]
        page = checked(self.CLICK)
        self.use(page, key)
        tab.go(f"results/{job}")
        title, log = page.locator(".record h2"), page.locator(".record .log")
        expect(title).to_have_text("Mine")
        expect(log).to_be_visible()
        self.forget(page)
        expect(title).to_have_text("Not loaded")
        expect(page.get_by_text("Finish the check above to see this result.")).to_be_visible()
        expect(log).to_be_hidden()
        page.get_by_role("button", name="I am a person").click()
        expect(title).to_have_text("This result is not here")               # a visitor has another workspace
        expect(log).to_be_hidden()

    def test_a_key_instead_of_the_check(self, tab, checked, key):
        """The check says: You can fill in the form in the meantime."""
        with_ideas(tab)                                                   # without a token, there are no other models
        page = checked(self.CLICK)
        model, name = page.get_by_role("combobox", name="Model 1"), page.get_by_label("Name of the merged model")
        expect(page.get_by_role("button", name="I am a person")).to_be_visible()
        pick(page, "Model 1", "microsoft/unixcoder-base")
        name.fill("Filled in before")
        page.reload()                                                     # nobody has touched the form after that
        expect(name).to_have_value("Filled in before")
        self.use(page, key)
        expect(page.get_by_role("button", name="77 jobs left today")).to_be_visible()
        expect(page.get_by_role("heading", level=1)).to_be_focused()      # the field with the key is gone
        for _ in range(2):
            expect(model).to_have_value("microsoft/unixcoder-base")
            expect(name).to_have_value("Filled in before")
            page.reload()
        # It belongs to the key now. An empty form does not take its place, only one that was filled in again.
        for text in ("", "Filled in again"):
            self.forget(page)
            expect(name).to_have_value("")
            name.fill(text)
            self.use(page, key)
            expect(name).to_have_value(text or "Filled in before")
        page.unroute_all(behavior="wait")

    def test_a_key_of_somebody_who_was_a_visitor_before(self, tab, server, checked, key):
        """What was made as a visitor stays with the visitor. What is filled in while the check waits goes along."""
        tab.allow("status of 403")
        self.in_the_page(tab)
        tab.remember("mergese.visitor", self.FORGOTTEN)
        page = checked(self.CLICK)
        name = page.get_by_label("Name of the merged model")
        expect(page.get_by_role("button", name="I am a person")).to_be_visible()
        expect(name).to_have_value("It had to wait")
        self.use(page, key)
        expect(name).to_have_value("")
        self.forget(page)
        expect(name).to_have_value("It had to wait")
        name.fill("Filled in now")
        self.use(page, key)
        expect(name).to_have_value("Filled in now")
        tab.go("evaluate")
        expect(page.get_by_text("No scores yet")).to_be_visible()         # nobody has touched the table meanwhile
        tab.go("merge")
        name.fill("Filled in with the key")
        self.forget(page)                                                 # only to look at what the visitor had
        expect(name).to_have_value("Filled in now")
        self.use(page, key)
        expect(name).to_have_value("Filled in with the key")

    THREE = ("vuln_hf", "vuln_hf_b", "clone_a")

    def in_the_page(self, tab, whose=""):
        """A form and a table that were filled in before, by a visitor or with a key."""
        models = [{"ref": f"server://{name}", "weight": 1} for name in self.THREE]
        tab.remember("mergese.draft" + whose, {"models": models[:2], "base": "server://base", "baseByHand": True,
                                               "name": "It had to wait"})
        tab.remember("mergese.table" + whose, {"models": models, "data": ["bundled://bigclonebench"]})

    def sign_in(self, page, key):
        """With a key, or by passing the check. The server does not know the visitor of before any more."""
        if key:
            self.use(page, key)
        else:
            page.get_by_role("button", name="I am a person").click()
            expect(page.locator("#notices")).to_contain_text("Your earlier uploads and results are gone")

    @pytest.mark.parametrize("who", ["new, with a key", "visitor of last week"])
    def test_a_merge_that_waited_opens_its_result(self, tab, checked, key, who):
        self.in_the_page(tab)
        if who == "visitor of last week":
            tab.allow("status of 403")
            tab.remember("mergese.visitor", self.FORGOTTEN)
            key = None
        page = checked(self.CLICK)
        expect(page.get_by_role("button", name="I am a person")).to_be_visible()
        page.get_by_role("button", name="Merge models").click()
        self.sign_in(page, key)
        expect(page.get_by_role("heading", name="It had to wait", level=2)).to_be_visible()

    @pytest.mark.parametrize("who", ["new, with a key", "visitor whose page was open for days"])
    def test_evaluations_that_waited_are_all_sent(self, tab, server, checked, key, who):
        self.in_the_page(tab)
        if who == "visitor whose page was open for days":
            self.open_for_days(tab, server)
            key = None
        page = checked(self.CLICK)
        if key:
            expect(page.get_by_role("button", name="I am a person")).to_be_visible()
        tab.go("evaluate")
        page.get_by_role("button", name="Run 3 evaluations").click()
        expect(page.locator("main .note", has_text="Keep this page open")).to_have_text(
            "Finish the check at the top of the page first, then 3 evaluations will start. Keep this page open until then.")
        self.sign_in(page, key)
        expect(page.locator("a.score")).to_have_count(3, timeout=JOB_DONE)

    def test_evaluations_that_the_key_had_before(self, tab, server, checked, key):
        """Somebody uses a key instead of the check. With it, some of what waits had failed or had been cancelled before, and
        the page took that for started: only the first of the three was sent, and nothing said so."""
        me, page, looks = Client(server, key), tab.page, []
        failed, done, cancelled = (me.start("evaluate", model=f"server://{name}", dataset_ref="bundled://bigclonebench")
                                   for name in self.THREE)
        me.post(f"/api/jobs/{cancelled}/cancel").ok()
        for job in (done, failed):
            me.finish(job)

        def answer(route):
            looks.append(key in route.request.headers.get("authorization", ""))
            first = looks[-1] and sum(looks) == 1
            reply = route.fetch()
            if first:                                                       # the page's own one, right after the change
                page.wait_for_timeout(1000)
            other = {failed: {"status": "error", "summary": None, "error": "The server restarted while this job was running."}}
            route.fulfill(response=reply, json={"jobs": [{**job, **other.get(job["id"], {})} for job in reply.json()["jobs"]]})
        page.route("**/api/jobs", answer)
        self.in_the_page(tab)
        checked(self.CLICK)
        expect(page.get_by_role("button", name="I am a person")).to_be_visible()
        tab.go("evaluate")
        page.get_by_role("button", name="Run 3 evaluations").click()
        self.use(page, key)
        expect(page.locator("a.score")).to_have_count(3, timeout=2 * JOB_DONE)
        assert tab.count("POST", "evaluate") == 2, "one of the scores was there already"

    @pytest.mark.parametrize("how", ["", "because the server is full", "and another tab hears of that first"])
    def test_evaluations_that_wait_while_the_key_is_switched_off(self, tab, server, key, how):
        """They go on as those of a visitor, who had cancelled the same ones before. All but the first were lost. After another
        tab had heard of it, all were, and this one said that somebody had forgotten the key."""
        tab.allow("status of 403", "status of 429")
        me = as_visitor(server, tab)
        for name in self.THREE:
            job = me.start("evaluate", model=f"server://{name}", dataset_ref="bundled://bigclonebench")
            me.post(f"/api/jobs/{job}/cancel").ok()
        tab.remember("mergese.key", {"secret": key, "workspace": "old"})
        self.in_the_page(tab, "@old")
        page = tab.open("evaluate")
        run = page.get_by_role("button", name="Run 3 evaluations")
        expect(run).to_be_enabled()

        def answer(route):
            if "tab" not in how:
                switch_off(server, key)
            if how:
                route.fulfill(status=429, headers={"Retry-After": "60"}, json={"error": "Too many jobs are waiting right now."})
            else:
                route.continue_()
        page.route("**/api/evaluate", answer, times=1)
        run.click()
        if "tab" in how:
            expect(page.locator("main .note", has_text="Keep this page open")).to_contain_text("when the server has room")
            switch_off(server, key)
            tab.context.new_page().goto(tab.address)
        expect(page.locator("#notices")).to_contain_text("This API key has been switched off. Ask the operator for a new one. "
                                                         "You now see what you have as a visitor.")
        wait_for(page, lambda: tab.count("POST", "evaluate") > 1, "the visitor does not have to wait")
        expect(page.locator("a.score")).to_have_count(3, timeout=2 * JOB_DONE)
        sent = [status for method, path, status in tab.answers if (method, path) == ("POST", "evaluate")]
        assert sent == [429 if how else 403, 202, 202, 202]

    @pytest.mark.parametrize("heard", ["from the list", "from the answer to the first one"])
    def test_a_visitor_who_has_the_first_score_already(self, tab, server, key, heard):
        """The key is switched off when the evaluations are sent. In the workspace of the visitor, only two are missing."""
        tab.allow("status of 403")
        me = as_visitor(server, tab)
        me.finish(me.start("evaluate", model=f"server://{self.THREE[0]}", dataset_ref="bundled://bigclonebench"))
        tab.remember("mergese.key", {"secret": key, "workspace": "old"})
        self.in_the_page(tab, "@old")
        page = tab.open("evaluate")
        run = page.get_by_role("button", name="Run 3 evaluations")
        expect(run).to_be_enabled()

        def answer(route):
            switch_off(server, key)
            route.continue_()
        page.route("**/api/jobs" if "list" in heard else "**/api/evaluate", answer, times=1)
        run.click()
        expect(page.locator("#notices")).to_contain_text("You now see what you have as a visitor.")
        expect(page.locator("a.score")).to_have_count(3, timeout=2 * JOB_DONE)
        expect(page.locator("main .note", has_text="Keep this page open")).to_have_count(0)
        sent = [status for method, path, status in tab.answers if (method, path) == ("POST", "evaluate")]
        assert sent == [202, 202] if "list" in heard else sent == [403, 202, 202]

    def test_a_visitor_whose_first_one_had_failed(self, tab, server, key):
        """Long before the key was switched off. The connection breaks right after that, so nobody knows what became of the one
        that was sent. It is not the failed one."""
        tab.allow("status of 403", "ERR_", "Failed to load resource", "NetworkError", "access control checks")
        me, page, looks, sent = as_visitor(server, tab), tab.page, [], []
        old = me.start("evaluate", model=f"server://{self.THREE[0]}", dataset_ref="bundled://bigclonebench")
        me.finish(old)
        tab.remember("mergese.key", {"secret": key, "workspace": "old"})
        self.in_the_page(tab, "@old")

        def failed(route):
            reply = route.fetch()
            if sent and not looks:                                          # the first list of the visitor takes a while
                looks.append(route)
                page.wait_for_timeout(1500)
            error = {"status": "error", "summary": None, "error": "It failed."}
            route.fulfill(response=reply, json={"jobs": [{**job, **(error if job["id"] == old else {})} for job in reply.json()["jobs"]]})
        page.route("**/api/jobs", failed)

        def answer(route):
            sent.append(route)
            if len(sent) == 1:
                switch_off(server, key)
            route.abort() if len(sent) == 2 else route.fallback()
        page.route("**/api/evaluate", answer)
        tab.open("evaluate")
        page.get_by_role("button", name="Run 3 evaluations").click()
        expect(page.locator("a.score")).to_have_count(3, timeout=2 * JOB_DONE)
        assert len(sent) == 5 and len(me.get("/api/jobs").ok()["jobs"]) == 4
        page.unroute_all(behavior="wait")

    @pytest.mark.parametrize("why", ["switched off", "switched off, and it does not take this one", "forgotten"])
    def test_an_evaluation_that_the_server_has_for_the_key(self, tab, server, key, why):
        """Before the page hears that, it has the workspace of the visitor. There, this evaluation was lost if the others went on.
        If somebody had forgotten the key, it was listed, although it is not the visitor's."""
        tab.allow("status of 40[03]")
        me, page, held = as_visitor(server, tab), tab.page, []
        tab.remember("mergese.key", {"secret": key, "workspace": "old"})
        self.in_the_page(tab, "@old")
        page.route("**/api/evaluate", lambda r: held.append((r, r.fetch())), times=1)
        tab.open("evaluate")
        page.get_by_role("button", name="Run 3 evaluations").click()
        wait_for(page, lambda: held, "the server takes the first one")
        if why == "forgotten":
            page.get_by_role("button", name=re.compile("jobs left today$")).click()
            page.get_by_role("button", name="Forget the key in this browser").click()
        else:
            switch_off(server, key)
            page.wait_for_timeout(2100)
            page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(page.locator("#notices")).to_contain_text("You now see what you have as a visitor.")
        [(route, answer)] = held
        if "not take" in why:
            route.fulfill(status=400, json={"error": "The key has no such model."})
        else:
            route.fulfill(response=answer)
        if why == "forgotten":
            page.wait_for_timeout(300)
            assert "running" not in page.locator("#status").inner_text()
            assert tab.count("POST", "evaluate") == 1
        else:
            expect(page.locator("a.score")).to_have_count(3, timeout=2 * JOB_DONE)
            assert len({job["params"]["model"] for job in me.get("/api/jobs").ok()["jobs"]}) == 3
            assert "no such model" not in page.locator("body").inner_text()

    @staticmethod
    def open_for_days(tab, server, notices="evaluate"):
        """A visitor in a page that was open for so long that the server knows nothing about them any more. The page
        `notices` it by a request to this address."""
        tab.allow("status of 40[13]")
        as_visitor(server, tab)
        expired = {"status": 401, "json": {"error": "This token has expired."}}
        tab.page.route(re.compile(f"/api/({notices})$"), lambda r: r.fulfill(**expired), times=1)

        def forgotten(route):
            route.fallback(post_data=json.dumps({**route.request.post_data_json, "renew": None}))
        tab.page.route("**/api/v1/anon-token", forgotten)

    @pytest.mark.parametrize("again", [False, True], ids=["for good", "and started again"])
    @pytest.mark.parametrize("who", ["new", "visitor whose page was open for days"])
    def test_evaluations_that_were_stopped_while_they_waited(self, tab, server, checked, who, again):
        """The first one was on its way already, but only as far as the check. It ran after all, and twice after a new start."""
        self.in_the_page(tab)
        if who != "new":
            self.open_for_days(tab, server)
        page = checked(self.CLICK)
        run, person = (page.get_by_role("button", name=name) for name in ("Run 3 evaluations", "I am a person"))
        if who == "new":
            expect(person).to_be_visible()
        tab.go("evaluate")
        run.click()
        expect(person).to_be_visible()
        before = tab.count("POST", "evaluate")
        page.get_by_role("button", name="Stop after the running ones").click()
        if again:
            run.click()
        person.click()
        expect(page.get_by_role("button", name=re.compile("jobs left today$"))).to_be_visible()
        if again:
            expect(page.locator("a.score")).to_have_count(3, timeout=JOB_DONE)
        page.wait_for_timeout(500)
        assert tab.count("POST", "evaluate") == before + (3 if again else 0)
        expect(page.get_by_role("main")).not_to_contain_text("cancelled")
        assert not [text for text in tab.said() if "cancelled" in text]

    def test_a_visitor_of_yesterday_is_not_checked_again(self, tab, server, checked, tiny):
        """The server knows them by the token that they had. The page asked them to pass the check every day."""
        me = visitor(server)
        me.add_dataset((tiny / "single.csv").read_bytes(), label="My rows")
        tab.remember("mergese.visitor", {"token": me.token, "expires_at": 1})
        page = checked(self.CLICK)
        tab.go("library")
        expect(page.get_by_text("My rows")).to_be_visible()
        expect(page.locator("#check")).to_be_hidden()
        assert tab.count("POST", "v1/anon-token") == 1

    @pytest.mark.parametrize("answer", [{"content_type": "application/json", "body": '{"token": "YW5vb'},
                                        {"content_type": "text/html", "body": "<html>Sign in to this network"}],
                             ids=["half of it", "from the network"])
    def test_an_answer_without_a_token(self, tab, server, tiny, answer):
        """It took the place of the token that the page had, and everything that this visitor had made was lost."""
        me = visitor(server)
        me.add_dataset((tiny / "single.csv").read_bytes(), label="My rows")
        tab.remember("mergese.visitor", {"token": me.token, "expires_at": 1})
        tab.page.route("**/api/v1/anon-token", lambda r: r.fulfill(**answer), times=1)
        page = tab.open("library")
        expect(page.locator("#banner")).to_have_text("The server cannot be reached. Trying again every few seconds.")
        expect(page.get_by_text("My rows")).to_be_visible(timeout=20_000)
        expect(page.locator("#banner")).to_be_empty()
        expect(page.locator("#notices")).to_be_empty()
        assert tab.count("POST", "v1/anon-token") == 2

    @pytest.mark.parametrize("widget", ["passes by itself", "wants a click", "is not needed"])
    def test_a_server_that_has_no_token_at_the_moment(self, tab, request, widget):
        """It cannot ask Cloudflare, for example. The page said that the server cannot be reached, asked it again and again,
        and never offered to use a key."""
        tab.allow("status of 503")
        why = {"error": "The check for visitors does not work at the moment.", "hint": "Try again in a minute."}
        tab.page.route("**/api/v1/anon-token", lambda r: r.fulfill(status=503, headers={"Retry-After": "30"}, json=why))
        self.in_the_page(tab)
        page = tab.open() if widget == "is not needed" else request.getfixturevalue("checked")(
            self.CLICK if widget == "wants a click" else "setTimeout(() => options.callback('yes'), 50)")
        person, check = page.get_by_role("button", name="I am a person"), page.locator("#check")
        if widget == "wants a click":
            person.click()
        expect(check.get_by_text(" ".join(why.values()))).to_have_count(1)
        expect(check.get_by_text("I have an API key")).to_be_visible()
        expect(page.locator("#banner")).to_be_empty()
        page.get_by_role("button", name="Merge models").click()
        page.wait_for_timeout(300)
        expect(page.get_by_role("main").get_by_role("alert")).to_have_count(0)      # it waits
        assert tab.count("POST", "v1/anon-token") == 2
        page.unroute("**/api/v1/anon-token")
        page.get_by_role("button", name="Try the check again").click()
        if widget == "wants a click":
            person.click()
        expect(page.get_by_role("heading", name="It had to wait", level=2)).to_be_visible()

    def test_a_server_that_gives_no_reason(self, tab):
        tab.allow("status of 500")
        tab.page.route("**/api/v1/anon-token", lambda r: r.fulfill(status=500, body="<html>"), times=1)
        page = tab.open()
        expect(page.locator("#check").get_by_text("The check could not be completed.", exact=True)).to_be_visible()
        page.get_by_role("button", name="Try the check again").click()
        expect(page.get_by_role("button", name=re.compile("jobs left today$"))).to_be_visible()

    def test_a_server_that_comes_back_between_two_requests(self, tab):
        """nginx still answers the first one for it. That is no reason to say anything, or to wait."""
        tab.allow("status of 503")
        page = tab.page
        page.clock.install()
        page.clock.pause_at(time.time() + 5)                              # whatever waits, waits for ever
        page.route("**/api/v1/anon-token", lambda r: r.fulfill(headers={"Retry-After": "10"}, **self.INSTEAD["nginx"]), times=1)
        tab.open()
        expect(page.get_by_role("button", name=re.compile("jobs left today$"))).to_be_visible()
        expect(page.locator("#check")).to_be_hidden()
        assert tab.count("POST", "v1/anon-token") == 2

    AWAY = re.compile("/api/v1/(anon-token|config)$")
    INSTEAD = {"nginx": {"status": 503, "json": {"error": "MergeSE is not running at the moment.",
                                                 "hint": "It may just be restarting. Try again in a minute."}},
               "Cloudflare": {"status": 521, "body": "<html>"}}

    @pytest.mark.parametrize("what, who", [
        *itertools.product(["the script", "the script, and then somebody has to click", "the widget", "the token"], ["nobody", "nginx"]),
        ("the token", "Cloudflare")])
    def test_a_check_while_the_server_is_away(self, tab, checked, what, who):
        """The page said that a content blocker may stop the check, or "Failed to fetch", and waited for a click for ever."""
        tab.allow("ERR_", "Failed to load resource", "Loading failed for the <script>", "status of 5", "NetworkError",
                  "access control checks")
        self.in_the_page(tab)
        page, passes, click = tab.page, "setTimeout(() => options.callback('yes'), 50)", what.endswith("click")
        away = [False]                                                    # after the first request, which opens the page

        def respond(route):
            if not away[0]:
                away[0] = True
                route.fallback()
            elif who in self.INSTEAD:
                route.fulfill(**self.INSTEAD[who])
            else:
                route.abort()
        page.route(self.AWAY, respond)
        if what.startswith("the script"):
            page.route("https://challenges.cloudflare.com/**", lambda r: r.abort())
        checked(self.CLICK if click else passes if what != "the widget" else """window.tries = (window.tries || 0) + 1;
            setTimeout(() => (window.tries === 1 ? options['error-callback']() : options.callback('yes')), 50)""")
        expect(page.locator("#banner")).to_have_text("The server cannot be reached. Trying again every few seconds." if who == "nobody"
                                                     else "The server has a problem right now. Trying again every few seconds.")
        page.get_by_role("button", name="Merge models").click()
        expect(page.get_by_role("main").get_by_role("alert")).to_contain_text("The MergeSE server cannot be reached.")
        expect(page.locator("#check")).not_to_have_attribute("data-state", "open")
        page.unroute(self.AWAY)
        page.unroute("https://challenges.cloudflare.com/**")
        if click:
            person = page.get_by_role("button", name="I am a person")
            expect(person).to_be_visible(timeout=40_000)
            expect(page.locator("#banner")).to_be_empty()                 # it said that the server cannot be reached
            person.click()
        expect(page.get_by_role("button", name=re.compile("jobs left today$"))).to_be_visible(timeout=40_000)
        expect(page.locator("#check")).to_be_hidden()
        expect(page.locator("#banner")).to_be_empty()

    @pytest.mark.parametrize("how", ["looks at it", "looks at it after a while in the background", "starts a merge"])
    def test_somebody_comes_back_while_the_server_is_away(self, tab, checked, how):
        """The page asks less and less often, and in the background not at all. Who looks at it does not wait for the next
        turn, and who starts something is not told that the server cannot be reached before it was asked again."""
        tab.allow("ERR_", "Failed to load resource", "NetworkError", "access control checks")
        self.in_the_page(tab)
        page, asked, hidden = tab.page, [], how.endswith("background")

        def respond(route):
            asked.append(route)
            if len(asked) == 1:                                           # this one opens the page
                route.fallback()
            else:
                route.abort()

        def show(is_hidden):
            page.evaluate("""(is) => { Object.defineProperty(document, 'hidden', { get: () => is, configurable: true });
                                       document.dispatchEvent(new Event('visibilitychange')); }""", is_hidden)

        def ask_again():
            count = len(asked)
            for _ in range(40):
                if len(asked) > count:
                    return
                page.clock.run_for(1000)
                page.wait_for_timeout(20)
            raise AssertionError("the page does not ask any more")
        page.clock.install()
        page.route(self.AWAY, respond)
        checked("setTimeout(() => options.callback('yes'), 50)")
        for _ in range(6):                                                  # by now it asks only every half minute
            ask_again()
        if hidden:
            show(True)
            page.clock.run_for(31_000)
            before = len(asked)
            for _ in range(10):
                page.clock.run_for(10_000)
                page.wait_for_timeout(20)
            assert len(asked) == before
        page.unroute(self.AWAY)
        if how == "starts a merge":
            page.get_by_role("button", name="Merge models").click()
        else:
            show(False)
        page.clock.run_for(1000)
        expect(page.get_by_role("button", name=re.compile("jobs left today$"))).to_be_visible()
        expect(page.locator("#banner")).to_be_empty()
        if how == "starts a merge":
            expect(page.get_by_role("heading", name="It had to wait", level=2)).to_be_visible()

    def test_a_check_that_was_passed_while_the_server_was_away(self, tab, checked):
        """It has to be passed again, because its answer is too old by then. What was started meanwhile fails, and what is
        started after that waits for the check."""
        tab.allow("ERR_", "Failed to load resource", "NetworkError", "access control checks")
        self.in_the_page(tab)
        page = checked(self.CLICK)
        person, start = (page.get_by_role("button", name=name) for name in ("I am a person", "Merge models"))
        expect(person).to_be_visible()
        page.route(self.AWAY, lambda r: r.abort())
        person.click()
        expect(page.locator("#banner")).to_contain_text("Trying again every few seconds.")
        expect(person).to_have_count(0)
        start.click()
        failed = page.get_by_role("main").get_by_role("alert")
        expect(failed).to_contain_text("The MergeSE server cannot be reached.")
        page.unroute(self.AWAY)
        expect(person).to_be_visible(timeout=20_000)
        start.click()
        page.wait_for_timeout(300)
        expect(failed).to_have_count(0)
        person.click()
        expect(page.get_by_role("heading", name="It had to wait", level=2)).to_be_visible()

    def test_a_refusal_after_another_tab_was_faster(self, tab):
        tab.allow("status of 403")
        page, held = tab.page, []
        page.route("**/api/v1/anon-token", held.append)
        tab.open()
        wait_for(page, lambda: held, "the page asks for a token")
        tab.context.new_page().goto(tab.address)
        expect(page.get_by_role("button", name=re.compile("jobs left today$"))).to_be_visible()
        held[0].fulfill(status=403, json={"error": "Too many visitors."})
        page.wait_for_timeout(300)
        expect(page.locator("#check")).to_be_hidden()

    def test_another_tab_is_faster_when_the_server_is_back(self, tab):
        tab.allow("ERR_", "Failed to load resource", "NetworkError", "access control checks")
        page = tab.page
        page.route(re.compile("/api/v1/anon-token$"), lambda r: r.abort())
        tab.open("evaluate")
        banner = page.locator("#banner")
        expect(banner).to_contain_text("Trying again every few seconds.")
        tab.context.new_page().goto(tab.address)
        expect(page.get_by_role("button", name=re.compile("jobs left today$"))).to_be_visible()
        expect(banner).to_be_empty()
        asked = []
        page.on("request", lambda r: asked.append(r.url) if r.url.endswith("/config") else None)
        page.wait_for_timeout(6000)                                       # it stops asking
        expect(banner).to_be_empty()
        assert asked == []

    @pytest.mark.parametrize("answer", [None, 503])
    @pytest.mark.parametrize("asks", [False, True], ids=["", "that asks for the check"])
    def test_a_session_that_ended_while_the_server_was_away(self, tab, server, checked, tiny, asks, answer):
        """In the morning, the page said "Failed to fetch" and waited for a click, although the server was back."""
        tab.allow("ERR_", "Failed to load resource", "status of (503|401)", "NetworkError", "access control checks")
        me = as_visitor(server, tab)
        self.in_the_page(tab)
        page = checked(self.CLICK) if asks else tab.open()
        tab.go("evaluate")
        run, before = page.get_by_role("button", name="Run 3 evaluations"), TestTrouble.evaluations(me)
        expect(run).to_be_visible()
        page.route("**/api/evaluate", lambda r: r.fulfill(status=401, json={"error": "This token has expired."}), times=1)
        page.route(self.AWAY, lambda r: r.fulfill(status=answer, body="<html>") if answer else r.abort())
        run.click()
        expect(page.locator("#banner")).to_contain_text("Trying again every few seconds.")
        expect(page.locator("main .note", has_text="Keep this page open")).to_have_text(
            "3 evaluations will start when the server answers again. Keep this page open until then.")
        gone = "The MergeSE server cannot be reached.Check your connection and try again."
        tab.go("library")                                                 # everything else says it at once
        page.get_by_role("button", name="Add test data").click()
        dialog = page.get_by_role("dialog")
        dialog.locator("input[type=file]").set_input_files(tiny / "single.csv")
        dialog.get_by_role("button", name="Upload", exact=True).click()
        expect(dialog.get_by_role("alert")).to_have_text(gone)
        page.keyboard.press("Escape")
        tab.go("merge")
        page.get_by_role("button", name="Merge models").click()
        expect(page.get_by_role("main").get_by_role("alert")).to_have_text(gone)
        expect(page.locator("#check")).to_be_hidden()
        tab.go("evaluate")
        page.unroute(self.AWAY)
        expect(page.locator("a.score")).to_have_count(3, timeout=2 * JOB_DONE)
        expect(page.locator("#banner")).to_be_empty()
        expect(page.locator("#notices")).to_be_empty()
        assert TestTrouble.evaluations(me) == before + 3

    def test_why_there_is_no_token_is_said_once(self, tab):
        """On a server without the check, the page asked again at once and showed the same answer twice."""
        tab.allow("status of 403")
        refusal = {"error": "This server only accepts API keys at the moment.", "hint": "Ask the operator for a key."}
        tab.page.route("**/api/v1/anon-token", lambda r: r.fulfill(status=403, json=refusal))
        page = tab.open()
        expect(page.locator("#check").get_by_text(" ".join(refusal.values()))).to_have_count(1)
        expect(page.get_by_role("button", name="Try the check again")).to_be_visible()
        assert tab.count("POST", "v1/anon-token") == 1

    @pytest.mark.parametrize("hours", [-1000, 30])
    def test_a_computer_whose_clock_is_wrong(self, tab, hours):
        """With one that was a day ahead, every token had expired already, and each request asked for a new one."""
        tab.page.clock.install(time=time.time() + hours * 3600)
        page = tab.open()
        expect(page.get_by_role("button", name=re.compile("jobs left today$"))).to_be_visible()
        for _ in range(3):
            page.clock.run_for(3000)
            with page.expect_response("**/api/library"):
                page.evaluate("window.dispatchEvent(new Event('focus'))")
        assert tab.count("POST", "v1/anon-token") == 1

    @pytest.mark.parametrize("name", ["Merge models", "Run 3 evaluations"])
    def test_a_new_key_in_place_of_one_that_was_switched_off(self, tab, server, checked, key, name):
        """The old one stops working just when somebody starts something. That goes on with the new one."""
        tab.allow("status of 403")
        old = Client(server, ADMIN).post("/api/v1/keys", {}).expect(201)["api_key"]
        tab.remember("mergese.key", {"secret": old, "workspace": "old"})
        tab.remember("mergese.visitor", self.FORGOTTEN)
        self.in_the_page(tab, "@old")
        page = checked(self.CLICK)
        page.set_viewport_size({"width": 390, "height": 600})             # the check is far above the button
        tab.go("merge" if name == "Merge models" else "evaluate")
        start = page.get_by_role("button", name=name)
        expect(start).to_be_enabled()
        switch_off(server, old)
        start.click()
        expect(page.get_by_role("button", name="I am a person")).to_be_in_viewport()
        hint = "Finish the check first. Your request starts right after that."
        wait_for(page, lambda: hint in tab.said(), "the hint")
        self.use(page, key)
        if name == "Merge models":
            expect(page.get_by_role("heading", name="It had to wait", level=2)).to_be_visible()
        else:
            expect(page.locator("a.score")).to_have_count(3, timeout=JOB_DONE)

    def test_the_check_does_not_move_the_page_by_itself(self, tab, checked):
        """It opens while somebody is further down in the form. It comes into view for what they start, and only once."""
        tab.page.clock.install()
        tab.page.set_viewport_size({"width": 390, "height": 600})
        page = checked("setTimeout(() => options['before-interactive-callback'](), 1500)")
        check, below = page.locator("#check"), page.get_by_role("button", name="Merge models")
        below.scroll_into_view_if_needed()
        expect(check).to_have_attribute("data-state", "open")
        page.wait_for_timeout(300)
        expect(check).not_to_be_in_viewport()
        assert not [text for text in tab.said() if "first" in text]
        page.get_by_role("button", name="Upload a model").click()
        expect(check).to_be_in_viewport()
        below.scroll_into_view_if_needed()
        page.clock.run_for(9000)                                          # it takes long, so the page opens it (again)
        expect(check).not_to_be_in_viewport()

    def test_a_check_that_fails_when_nobody_needs_it_any_more(self, tab, checked, key):
        """Somebody was faster with a key."""
        tab.allow("Failed to load resource", "Loading failed for the <script>")
        held = []
        tab.page.route("https://challenges.cloudflare.com/**", held.append)
        page = checked(self.CLICK)
        wait_for(page, lambda: held, "the page asks for the check")
        page.get_by_role("button", name="Access").click()
        page.get_by_label("Use an API key instead").fill(key)
        page.keyboard.press("Enter")
        expect(page.get_by_role("button", name="77 jobs left today")).to_be_visible()
        with page.expect_response("**/api/v1/config"):                     # the page looks whether the server is away
            held[0].abort()
        page.wait_for_timeout(300)
        expect(page.locator("#check")).to_be_hidden()

    @pytest.mark.parametrize("what", ["an export", "an upload"])
    @pytest.mark.parametrize("who", ["key that was switched off", "visitor whose page was open for days"])
    def test_nobody_waits_behind_a_dialog(self, tab, server, checked, key, tiny, who, what):
        """It covers the check, and a message in the corner too. So it says itself what is wrong."""
        tab.allow("status of 40[13]")
        if who == "key that was switched off":
            tab.remember("mergese.key", {"secret": key, "workspace": "old"})
            says = "This API key has been switched off.Ask the operator for a new one."
        else:
            self.open_for_days(tab, server, "export|datasets")
            says = "Finish the check at the top of the page first."
        page = checked(self.CLICK)
        tab.go("library")
        dialog = page.get_by_role("dialog")
        page.get_by_role("button", name="Export clone_a" if what == "an export" else "Add test data", exact=True).click()
        expect(dialog).to_be_visible()
        if who == "key that was switched off":
            switch_off(server, key)
        if what == "an upload":
            dialog.locator("input[type=file]").set_input_files(tiny / "single.csv")
        for expected in (says, "Finish the check at the top of the page first."):       # now, and when they try again
            dialog.get_by_role("button", name="Export" if what == "an export" else "Upload", exact=True).click()
            expect(dialog.get_by_role("alert")).to_have_text(expected)
        page.keyboard.press("Escape")
        page.get_by_role("button", name="I am a person").click()
        expect(page.locator("#check")).to_be_hidden()
        expect(page.get_by_role("button", name=re.compile("jobs left today$"))).to_be_visible()

    def test_an_upload_that_waited_gets_into_the_form(self, checked, key, tiny):
        page = checked(self.CLICK)
        expect(page.get_by_role("button", name="I am a person")).to_be_visible()
        page.get_by_role("button", name="Upload a model").click()
        self.use(page, key)
        page.locator("dialog input[webkitdirectory]").set_input_files(tiny / "wide" / "vuln_hf_b")
        page.get_by_role("dialog").get_by_role("button", name="Upload", exact=True).click()
        expect(page.get_by_role("combobox", name="Model 1")).to_have_value("vuln_hf_b")

    @pytest.mark.parametrize("field, files, header", [("Add test data", "single.csv", "columnheader"),
                                                      ("Add a model", "wide/commit_hf", "rowheader")])
    def test_an_upload_that_waited_gets_into_the_table(self, tab, server, checked, key, tiny, field, files, header):
        """The key has a table of its own in this browser, so that comes back before the dialog opens."""
        self.in_the_page(tab, "@" + Client(server, key).get("/api/v1/limits").ok()["client_id"])
        page = checked(self.CLICK)
        expect(page.get_by_role("button", name="I am a person")).to_be_visible()
        tab.go("evaluate")
        page.get_by_role("combobox", name=field).click()
        page.get_by_role("option", name=re.compile("^Upload a ")).click()
        self.use(page, key)
        path = tiny / files
        page.locator("dialog input[type=file]").first.set_input_files(path)
        page.get_by_role("dialog").get_by_role("button", name="Upload", exact=True).click()
        expect(page.get_by_role(header, name=re.compile(f"^{path.stem}"))).to_be_visible()
        expect(page.get_by_role("columnheader", name=re.compile("^BigCloneBench"))).to_be_visible()

    @pytest.mark.parametrize("who", ["new", "visitor from before"])
    def test_a_server_that_only_takes_keys(self, tab, server, key, who):
        """It says what it needs, and nothing about visitors, who cannot get in."""
        tab.allow("status of 404")
        tab.context.route("**/api/v1/config",
                          lambda r: r.fulfill(json={**r.fetch().json(), "anon_enabled": False}))
        if who == "visitor from before":
            as_visitor(server, tab)
        page = tab.open()
        dialog = page.get_by_role("dialog")

        def nobody_yet():
            expect(page.get_by_role("heading", name="This server needs an API key")).to_be_visible()
            for address, what in (("results", "results"), ("library", "models")):
                tab.go(address)
                expect(page.get_by_text(f"Enter your API key above to see your {what}.")).to_be_visible()
            page.get_by_role("button", name="Access").click()
            expect(dialog).to_have_text(re.compile("This server needs an API key.API keyUse keyAsk for a key"))
            page.keyboard.press("Escape")

        nobody_yet()
        page.get_by_role("button", name="Upload a model").click()
        hint = "Enter your API key first. Your request starts right after that."
        wait_for(page, lambda: hint in tab.said(), "the hint")
        page.get_by_label("API key").fill(key)
        page.keyboard.press("Enter")
        expect(dialog).to_be_visible()                                 # the pressed button goes on by itself
        page.keyboard.press("Escape")
        expect(page.locator("#notices")).to_have_text(re.compile("It has its own models and results.$"))
        tab.go("results/gone")
        expect(page.get_by_text("Or it belongs to another workspace: each API key has its own.")).to_be_visible()
        page.get_by_role("button", name="77 jobs left today").click()
        page.get_by_role("button", name="Forget the key in this browser").click()
        nobody_yet()

    def test_the_arrow_keys_before_anybody_has_signed_in(self, tab):
        """The list shows what is there for everybody. Only a mouse could choose it."""
        tab.context.route("**/api/v1/config", lambda r: r.fulfill(json={**r.fetch().json(), "anon_enabled": False}))
        page = tab.open("evaluate")
        expect(page.get_by_role("heading", name="This server needs an API key")).to_be_visible()
        data = page.get_by_role("combobox", name="Add test data")
        for typed, entry in ("mine", "Upload a CSV"), ("clone", "BigCloneBench (sample)"):
            data.fill(typed)
            expect(page.locator(".pick", has=data).get_by_text("Enter your API key above to see your test data.")).to_be_visible()
            page.keyboard.press("ArrowDown")
            expect(page.get_by_role("option", name=entry)).to_have_class(re.compile("active"))
        page.keyboard.press("Enter")
        expect(page.get_by_role("button", name="Remove BigCloneBench (sample)")).to_be_visible()

    def test_a_check_that_does_not_go_through(self, checked):
        page = checked("""window.tries = (window.tries || 0) + 1;
            setTimeout(() => (window.tries < 3 ? options['error-callback']() : options.callback('yes')), 50)""")
        for _ in range(2):
            expect(page.get_by_text("The check did not go through. Try it again, or use an API key.")).to_be_visible()
            page.get_by_role("button", name="Try the check again").click()
        expect(page.locator("#check")).to_be_hidden()
        expect(page.get_by_role("button", name=re.compile("jobs left today$"))).to_be_visible()

    def test_blocked_check_offers_another_way(self, tab, checked):
        tab.allow("Failed to load resource", "Loading failed for the <script>")
        page = checked(None)
        expect(page.get_by_text("A content blocker may be stopping challenges.cloudflare.com")).to_be_visible()
        page.get_by_text("I have an API key").click()
        for wrong in ("mse_live_…", "mse_live_wrong"):               # a browser cannot even send the first one
            page.get_by_label("API key").fill(wrong)
            page.get_by_role("button", name="Use key").click()
            expect(page.get_by_text("This key is not known here")).to_be_visible()
            page.reload()
            page.get_by_text("I have an API key").click()


# ---- the page changes while somebody uses it ----------------------------------------------------------

PATIENT = """
    const { setTimeout: later } = window;       // the page takes its first look after 800 ms at the latest. Here it has all the time it wants
    window.setTimeout = (fn, ms, ...more) => (ms === 800 ? 0 : later(fn, ms, ...more));"""


class TestFirstLook:
    """Every page drew itself before it knew anything. When the answers came, the examples pushed the merge form down and the
    lists of the library its buttons, and a click that was on its way hit something else."""

    WATCH = PATIENT + """
        const seen = new Map();
        window.moved = [];
        setInterval(() => {
            if (document.readyState !== "complete") return;
            const now = new Map(), count = {};
            for (const e of document.querySelectorAll("main :is(a, button, input, select, summary)")) {
                const { x, y, width } = e.getBoundingClientRect(), name = e.getAttribute("aria-label") || e.innerText || e.placeholder || e.id;
                count[name] = (count[name] || 0) + 1;
                if (width) now.set(`${name} (${count[name]})`, `${Math.round(x)}, ${Math.round(y)}`);
            }
            for (const [name, place] of seen) if (now.get(name) !== place) moved.push(`${name} from ${place} to ${now.get(name)}`);
            seen.clear();
            now.forEach((place, name) => seen.set(name, place));
        }, 20);"""

    @pytest.mark.parametrize("place, button", [("merge", "Merge models"), ("evaluate", "Run 1 evaluation"), ("library", "Add test data"),
                                               ("results/{job}", "Evaluate next to its source models")])
    def test_nothing_moves_while_the_answers_come(self, tab, server, place, button):
        """Whichever of them is the last one."""
        me, page = as_visitor(server, tab), tab.page
        job = None
        if "job" in place:
            me.finish(job := me.start("merge", models=["server://vuln_hf", "server://commit_hf"], base="server://base"))
        if place == "evaluate":
            me.finish(me.start("evaluate", model="server://vuln_hf", dataset_ref="bundled://bigclonebench", limit=8))
        models = [{"ref": f"server://{name}", "weight": 1} for name in ("vuln_hf", "commit_hf")]
        tab.remember("mergese.draft", {"models": models, "base": "server://base", "baseByHand": True})
        tab.remember("mergese.table", {"models": models, "data": ["bundled://bigclonebench"], "limit": 8})
        tab.context.add_init_script(self.WATCH)
        examples = [{"id": kind, "kind": kind, "title": "An example", "summary": "", "body": {}} for kind in ("merge", "evaluate")]
        page.route("**/presets", lambda r: r.fulfill(json={"presets": examples}))
        tab.open(place.format(job=job))
        expect(page.get_by_role("button", name=button)).to_be_visible()
        for last in ["presets", "library", "jobs", f"jobs/{job}?*", f"jobs/{job}/result"][:5 if job else 3]:
            held = hold(page, f"**/api/{last}", "GET")
            page.reload()
            wait_for(page, lambda held=held: held, f"the page asks for {last}")
            page.wait_for_timeout(400)                                      # everything else is there by now
            assert len(held) == 1, f"asks once for {last}"
            held[0].fallback()
            page.unroute(f"**/api/{last}")
            expect(page.get_by_role("button", name=button)).to_be_visible()
            page.wait_for_timeout(300)
            assert page.evaluate("moved") == [], f"{last} came last"

    def test_it_does_not_wait_for_long(self, tab):
        """And the menu does not wait at all."""
        page = tab.page
        settings, library = hold(page, "**/api/v1/config", "GET"), hold(page, "**/api/library", "GET")
        tab.context.add_init_script("""
            const { setTimeout: later } = window;
            window.setTimeout = (fn, ms, ...more) => later(fn, ms === 800 && !sessionStorage.again ? 60000 : ms, ...more);""")
        tab.open("evaluate")
        page.locator("#view").dispatch_event("click")                       # nothing is there yet
        expect(page).to_have_title("Evaluate – MergeSE")
        expect(page.get_by_role("link", name="Evaluate", exact=True)).to_have_attribute("aria-current", "page")
        wait_for(page, lambda: settings and tab.count("GET", "presets"), "the examples are asked for at the same time")
        settings[0].continue_()
        page.get_by_role("link", name="Library", exact=True).click()
        expect(page.get_by_text("Loading your models")).to_be_visible()
        page.unroute("**/api/v1/config")
        page.evaluate("sessionStorage.again = 1")
        page.reload()
        expect(page.get_by_text("Loading your models")).to_be_visible()
        library.clear()
        page.reload()
        expect(page.get_by_text("Loading your models")).to_be_visible()
        wait_for(page, lambda: library, "the page asks for the library")
        library[-1].continue_()
        expect(page.get_by_text("BigCloneBench (sample)")).to_be_visible()

    def test_the_help_does_not_wait_at_all(self, tab):
        """It is in the page. Its links from outside lead to a section."""
        tab.context.add_init_script(PATIENT)
        settings = hold(tab.page, "**/api/v1/config", "GET")
        page = tab.open("help/privacy")
        expect(page.get_by_role("heading", name="Limits and privacy")).to_be_in_viewport()
        wait_for(page, lambda: settings, "the page asks for the settings")

    @staticmethod
    def leave_at(tab, place, y, height=400):
        """Somebody has read this page down to here."""
        page = tab.arrive(place)
        page.set_viewport_size({"width": 1000, "height": height})
        page.evaluate("(y) => scrollTo(0, y)", y)
        wait_for(page, lambda: abs(page.evaluate("history.state ? history.state.y : -1") - y) < 1, "the page notes the place")
        return page

    @staticmethod
    def compared(server, tab) -> str:
        """The address of a result that is longer than its window."""
        me = as_visitor(server, tab)
        me.finish(job := me.start("inspect", models=["server://vuln_hf", "server://commit_hf"], base="server://base"))
        return f"results/{job}"

    @pytest.mark.parametrize("place, height, late", [("library", 400, None), ("library", 400, "library"), ("library", 232, "library"),
                                                     ("result", 400, None), ("result", 400, "jobs/*/result"), ("help", 400, None), ("help/files", 400, None)])
    def test_a_reload_returns_to_the_same_place(self, tab, server, place, height, late):
        """Also when the page is long enough only later. A browser moves the page while it is empty, which is seen in a low window,
        and some of them leave it at the top."""
        page = self.leave_at(tab, self.compared(server, tab) if place == "result" else place, 350, height)
        held = hold(page, f"**/api/{late}", "GET") if late else []
        page.reload()
        if late:
            wait_for(page, lambda: held, "the page asks for it")
            page.wait_for_timeout(400)
            held[0].continue_()
        wait_for(page, lambda: abs(page.evaluate("scrollY") - 350) < 5, "the page is where it was")
        page.wait_for_timeout(300)
        assert abs(page.evaluate("scrollY") - 350) < 5, "and it stays there"
        page.evaluate("scrollTo(0, 100)")                                      # a screen reader moves the page without any key
        wait_for(page, lambda: page.evaluate("history.state.y") == 100, "the page notes the new place")

    @pytest.mark.parametrize("since", ["wheel", "mouse", "keyboard", "another result", "ten seconds"])
    def test_a_page_that_is_in_use_does_not_move(self, tab, server, since):
        """It goes to where somebody was as soon as it is long enough, but not under the hands of somebody, and not much later."""
        page, place, other = tab.page, self.compared(server, tab), self.compared(server, tab)
        if since == "ten seconds":
            page.clock.install()
        self.leave_at(tab, place, 350)
        result = hold(page, "**/api/jobs/*/result", "GET")
        page.reload()
        expect(page.get_by_text("Loading the details")).to_be_visible()
        wait_for(page, lambda: result, "the page asks for the result")
        before = page.evaluate("scrollY")
        {"wheel": lambda: page.mouse.wheel(0, -20), "mouse": lambda: page.mouse.click(990, 390),
         "keyboard": lambda: page.keyboard.press("Shift"), "another result": lambda: tab.go(other),
         "ten seconds": lambda: page.clock.run_for(10_000)}[since]()
        wait_for(page, lambda: len(result) == 1 + (since == "another result"), "the page asks for what it shows")
        page.wait_for_timeout(100)
        for route in result:
            route.continue_()
        expect(page.get_by_text("Loading the details")).to_have_count(0)
        page.wait_for_timeout(300)
        assert page.evaluate("document.documentElement.scrollHeight - innerHeight") >= 350 > before + 50
        assert page.evaluate("scrollY") <= before

    def test_back_to_a_result_that_takes_its_time(self, tab, server):
        """Ten seconds from then on, and not from the last time that the page went somewhere."""
        page = tab.page
        page.clock.install()
        self.leave_at(tab, self.compared(server, tab), 350)
        page.reload()
        wait_for(page, lambda: abs(page.evaluate("scrollY") - 350) < 5, "the page is where it was")
        page.clock.run_for(6000)
        tab.go("help")
        wait_for(page, lambda: page.evaluate("scrollY") == 0, "the help begins at the top")
        result = hold(page, "**/api/jobs/*/result", "GET")
        page.go_back()
        wait_for(page, lambda: result, "the page asks for the result")
        page.clock.run_for(6000)
        result[0].continue_()
        wait_for(page, lambda: abs(page.evaluate("scrollY") - 350) < 5, "the page is where it was")

    @pytest.mark.parametrize("place, away", [("help/scores", "library"), ("help/scores", "help/files"), ("result", "help/scores"), ("result", "another")])
    def test_back_returns_to_the_same_place(self, tab, server, place, away):
        """For a result, that was the top: the page went there while it said "Loading the details"."""
        there, elsewhere = (self.compared(server, tab) if word in ("result", "another") else word for word in (place, away))
        page = self.leave_at(tab, there, 350)
        tab.go(elsewhere)
        wait_for(page, lambda: abs(page.evaluate("scrollY") - 350) > 100, "the page shows something else")
        page.go_back()
        wait_for(page, lambda: abs(page.evaluate("scrollY") - 350) < 5, "the page is where it was")
        page.wait_for_timeout(300)
        assert abs(page.evaluate("scrollY") - 350) < 5, "and it stays there"

    def test_a_section_of_the_help_is_opened_again(self, tab):
        """The same link did nothing, because the address stayed the same."""
        page = tab.open("help")
        link, title = page.locator("#help nav").get_by_role("link", name="Methods"), page.get_by_role("heading", name="Methods", exact=True)
        link.click()
        expect(title).to_be_in_viewport()
        page.evaluate("scrollBy(0, 1000)")
        expect(title).not_to_be_in_viewport()
        page.wait_for_timeout(300)
        link.click()
        expect(title).to_be_in_viewport()
        expect(title).to_be_focused()
        tab.go("help")
        wait_for(page, lambda: page.evaluate("scrollY") == 0, "the whole help begins at the top")


class TestRedrawing:
    """A running job redraws the page every other second. Buttons that were replaced meanwhile lost their click if
    that fell between press and release, and the focus of the keyboard."""
    ROUNDS = 5500           # milliseconds in which every part of the page has been redrawn at least twice

    @pytest.fixture
    def running(self, server):
        """A job that keeps the page busy."""
        me = visitor(server)
        job = me.start("merge", models=["server://vuln_hf", "server://vuln_hf_b"], base="server://base", name="In the background", **LONG)
        yield job
        me.post(f"/api/jobs/{job}/cancel")
        me.wait(job)

    @staticmethod
    def table(page, *models):
        for name in models:
            pick(page, "Add a model", name)
        pick(page, "Add test data", "BigCloneBench (sample)")

    @pytest.mark.parametrize("name, rows", [("Run 1 evaluation", 7), ("Run clone_a on BigCloneBench (sample)", 9)])
    def test_a_number_and_then_run(self, tab, name, rows):
        """Pressing the button is also what leaves the field, so the number counts by then. One that cannot be used was
        dropped, and the same click scored all rows. Now the button leads to it."""
        page = tab.open("evaluate")
        self.table(page, "clone_a")
        run = page.get_by_role("button", name=name)
        page.get_by_text("Settings", exact=True).click()
        numbers = [("Rows to score", "1,000", str(rows)), ("Longest input, in tokens", "1,024", "128"),
                   ("Rows per batch", "0", "8")]
        for label, wrong, _ in reversed(numbers):
            page.get_by_label(label).fill(wrong)
            run.click()
            expect(page.get_by_label(label)).to_be_focused()
        tab.go("library")
        tab.go("evaluate")                                              # with the settings closed, and out of view
        page.set_viewport_size({"width": 390, "height": 400})
        expect(page.locator(".field-error")).to_have_count(3)
        for label, wrong, good in numbers:
            run.click()
            expect(page.get_by_label(label)).to_be_focused()
            expect(page.locator(".field-error").first).to_be_in_viewport()
            expect(page.get_by_label(label)).to_have_value(wrong)
            page.get_by_label(label).fill(good)
        assert tab.count("POST", "evaluate") == 0
        run.click()
        page.locator("a.score").click(timeout=JOB_DONE)
        cells = page.locator("table.confusion tbody td")
        expect(cells).to_have_count(4)
        assert sum(map(int, cells.all_inner_texts())) == rows, "it ran with the number from before"

    def test_the_table_has_changed_before_run_is_pressed(self, tab, server):
        """It changed with the press, when the field was left. The scores of all rows were gone, the button moved up and
        lost its click. And it had said that it starts one evaluation, not two."""
        me = visitor(server)
        data = me.add_dataset(b"code,label\nint a;,0\nint b;,1\n", "few.csv")
        me.finish(me.start("evaluate", model="server://vuln_hf", dataset_ref=data))
        page = tab.open("evaluate")
        for name in ("vuln_hf", "vuln_hf_b"):
            pick(page, "Add a model", name)
        pick(page, "Add test data", "few")
        expect(page.get_by_role("button", name="Run 1 evaluation")).to_be_visible()
        page.get_by_text("Settings", exact=True).click()
        page.get_by_label("Rows to score").fill("1")
        page.get_by_role("button", name="Run 2 evaluations").click()
        expect(page.locator(".scores .waiting, a.score")).to_have_count(2)

    def test_a_number_that_was_scored_before(self, tab):
        """With it, the cell has its score already, and the button that was pressed is gone. But it started an evaluation
        with the number from before."""
        page = tab.open("evaluate")
        self.table(page, "clone_a")
        page.get_by_text("Settings", exact=True).click()
        rows = page.get_by_label("Rows to score")
        run = page.get_by_role("button", name="Run clone_a on BigCloneBench (sample)")
        rows.fill("9")
        run.click()
        expect(page.locator("a.score")).to_have_count(1, timeout=JOB_DONE)
        rows.fill("8")
        rows.press("Enter")
        expect(run).to_be_visible()
        before, there = tab.count("POST", "evaluate"), middle_of(run)
        rows.fill("9")
        page.mouse.click(*there)
        page.wait_for_timeout(1000)
        assert tab.count("POST", "evaluate") == before

    def test_a_double_click_counts_once(self, tab):
        """The second click hit what had taken the place of the button: Stop that of Run, Run that of Stop, and in a
        cell the link to the running evaluation that of Run."""
        models = ("vuln_hf", "vuln_hf_b", "clone_a", "commit_hf")
        tab.remember("mergese.table", {"models": [{"ref": f"server://{name}"} for name in models],
                                       "data": ["bundled://bigclonebench"], "limit": 33})
        page = tab.open("evaluate")

        def buttons(names):
            expect(page.locator(".table-actions .btn", has_text=re.compile("Run|Stop"))).to_have_text(names)
        buttons(["Run 4 evaluations"])
        double_click(page.get_by_role("button", name="Run 4 evaluations"))
        buttons(["Stop after the running ones"])
        wait_for(page, lambda: tab.count("POST", "evaluate") == 2, "two of them run")
        double_click(page.get_by_role("button", name="Stop after the running ones"))
        buttons(["Run 2 evaluations"])
        expect(page.locator("a.score")).to_have_count(2, timeout=JOB_DONE)
        double_click(page.get_by_role("button", name="Run commit_hf on BigCloneBench (sample)"))
        expect(page.locator("a.score")).to_have_count(3, timeout=JOB_DONE)
        assert tab.count("POST", "evaluate") == 3
        double_click(page.get_by_role("button", name="Remove vuln_hf from the table"))
        expect(page.get_by_role("rowheader")).to_have_count(2)         # quick clicks on the crosses count

    @pytest.mark.parametrize("steady", [True, False])
    @pytest.mark.parametrize("name", ["Upload a model", "Add test data"])
    def test_a_double_click_does_not_close_the_dialog_again(self, tab, name, steady):
        page = tab.open("library")
        expect(page.get_by_text("BigCloneBench (sample)", exact=True)).to_be_visible()     # the lists do not move the button any more
        x, y = double_click(page.get_by_role("button", name=name), steady)
        expect(page.get_by_role("dialog")).to_be_visible()
        box = page.get_by_role("dialog").bounding_box()
        assert not (0 < x - box["x"] < box["width"] and 0 < y - box["y"] < box["height"]), "this is for a click beside it"
        page.wait_for_timeout(600)                                     # now it is another click
        page.mouse.click(5, 5)                                         # beside the dialog, on purpose
        expect(page.get_by_role("dialog")).to_have_count(0)

    @pytest.mark.parametrize("last, text, button", [
        ("Model 2", "one_b", "Merge models"), ("Base model", "base", "Merge models"), ("Base model", "base", "Check compatibility"),
        ("Weight of model 1", "much", "Add a model")])
    def test_a_click_right_after_typing(self, tab, families, last, text, button):
        """What somebody typed counts when they leave the field, and that is what pressing a button does. The texts that
        came then moved the button away from the pointer before the mouse was released, and nothing happened."""
        page = tab.open()
        pick(page, "Model 1", "one_a")
        if last != "Model 2":
            pick(page, "Model 2", "one_b")
        on_its_way = hold(page, "**/api/{merge,inspect}", "POST")
        page.get_by_role("textbox" if last.startswith("Weight") else "combobox", name=last, exact=True).fill(text)
        page.get_by_role("button", name=button).hover()
        page.mouse.down()
        page.evaluate("import('/js/store.js').then((store) => store.loadLibrary())")   # the page is drawn again meanwhile
        page.mouse.up()
        if button == "Add a model":
            expect(page.get_by_role("combobox", name="Model 3")).to_be_focused()
        else:
            wait_for(page, lambda: on_its_way, "the click does something")
            sent = on_its_way[0].request.post_data_json
            assert (sent["models"], sent["base"]) == (["server://one_a", "server://one_b"], "server://base" if text == "base" else "lab/one-base")

    def test_another_model_and_then_run(self, tab, families):
        page = tab.open("evaluate")
        self.table(page, "one_a")
        page.get_by_role("combobox", name="Add a model").fill("one_b")
        page.get_by_role("button", name="Run 1 evaluation").click()
        expect(page.locator("a.score")).to_have_count(2, timeout=JOB_DONE)
        # With another number of rows, the two have to run again. The button then says 3 while it is pressed.
        pick(page, "Add a model", "two_a")
        page.get_by_text("Settings", exact=True).click()
        page.get_by_label("Rows to score").fill("7")
        page.get_by_role("button", name="Run 1 evaluation").click()
        expect(page.locator("a.score")).to_have_count(3, timeout=JOB_DONE)

    def test_a_weight_and_then_another_base(self, tab):
        page = tab.open()
        pick(page, "Model 1", "vuln_hf")
        page.get_by_label("Weight of model 1").fill("2")
        page.get_by_role("button", name="Fine-tuned from a different base").first.click()
        own = page.get_by_role("combobox", name="Model 1 was fine-tuned from")
        expect(own).to_be_focused()
        pick(page, "Base model", "base")
        expect(own).to_have_value("base")                       # nobody has said anything else about this model
        own.fill("codebrt")
        own.press("Enter")
        expect(own).to_have_accessible_description("No model here is called codebrt.")
        pick(page, "Model 1 was fine-tuned from", "clone_a")
        expect(page.get_by_text("Its changes are measured from clone_a.")).to_be_visible()
        expect(page.get_by_role("button", name="Change this")).to_be_focused()

    def test_cancel_with_the_keyboard(self, tab, running):
        page = tab.open(f"results/{running}")
        cancel = page.get_by_role("button", name="Cancel")
        cancel.focus()
        page.wait_for_timeout(self.ROUNDS)
        expect(cancel).to_be_focused()
        page.keyboard.press("Enter")
        expect(page.get_by_text("You cancelled this job.")).to_be_visible(timeout=JOB_DONE)
        expect(page.get_by_role("heading", name="In the background", level=2)).to_be_focused()

    def test_every_class_of_test_data_can_be_read(self, tab, server, running):
        """From the ninth on, the library only counted them: "and 4 more". The list with all of them stays open, and
        only that one, while the page is drawn again and other rows go."""
        rows = "".join(f"int a;,{n % 12},kind {n % 12}\n" for n in range(24))
        for name in ("kinds", "others"):
            visitor(server).add_dataset(f"code,label,label_name\n{rows}".encode(), f"{name}.csv")
        page = tab.open("library")
        kinds, others = (page.get_by_role("listitem").filter(has_text=name) for name in ("kinds", "others"))
        every = kinds.get_by_text(", ".join(f"2 rows labelled {n} (kind {n})" for n in range(12)), exact=True)
        summary = kinds.get_by_text("12 classes", exact=True)
        expect(every).to_be_hidden()
        summary.press("Enter")
        expect(every).to_be_visible()
        page.wait_for_timeout(self.ROUNDS)
        expect(summary).to_be_focused()
        others.get_by_role("button", name="Delete").click()
        page.get_by_role("dialog").get_by_role("button", name="Delete").click()
        expect(others).to_have_count(0)
        expect(every).to_be_visible()

    def test_the_focus_after_something_is_gone(self, tab, server):
        """It fell back to the top of the page, and with it everybody who works with the keyboard."""
        me = visitor(server)
        for name in ("first", "second"):
            me.add_dataset(b"code,label\nint a;,0\nint b;,1\n", f"{name}.csv")
        own = [{"ref": f"hf-dataset://somebody/{name}#split=test", "label": f"somebody/{name}"} for name in ("data", "more-data")]
        tab.remember("mergese.datasets", own)
        page = tab.open("library")
        title = page.get_by_role("heading", name="Test data", level=2)
        for name in ("first", "second"):
            page.get_by_role("button", name=f"Delete {name}").focus()
            page.keyboard.press("Enter")
            expect(page.get_by_role("button", name="Cancel")).to_be_focused()
            page.keyboard.press("Tab")
            page.keyboard.press("Enter")
            expect(page.get_by_role("button", name=f"Delete {name}")).to_have_count(0)
            expect(title).to_be_focused()
        page.get_by_role("button", name="Remove somebody/data").focus()
        page.keyboard.press("Enter")
        expect(page.get_by_role("button", name="Remove somebody/data")).to_have_count(0)
        expect(title).to_be_focused()

    def test_the_focus_after_a_message_is_dismissed(self, tab, server):
        page = tab.open("library")
        add = page.get_by_role("button", name="Add test data")
        add.focus()
        page.evaluate("import('/js/dom.js').then((dom) => dom.notify('Something was finished.', { kind: 'bad' }))")
        dismiss = page.get_by_role("button", name="Dismiss")
        expect(dismiss).to_be_visible()
        dismiss.focus()
        page.keyboard.press("Enter")
        expect(dismiss).to_have_count(0)
        expect(add).to_be_focused()

    def test_a_message_waits_until_somebody_can_see_it(self, tab):
        """It left after nine seconds, also when the tab was in the background all that time."""
        page, message = tab.page, tab.page.locator(".notice")
        page.clock.install()
        tab.open("library")

        def look(here):
            page.evaluate("""(here) => {
                Object.defineProperty(document, 'hidden', { configurable: true, get: () => !here });
                document.dispatchEvent(new Event('visibilitychange')); }""", here)

        def say(text):
            page.evaluate("(text) => import('/js/dom.js').then((dom) => dom.notify(text, { kind: 'good' }))", text)
        look(False)
        say("Something was finished.")
        for _ in range(2):                                             # somebody comes back, first only for a moment
            page.clock.run_for(60_000)
            look(True)
            page.clock.run_for(8_000)
            expect(message).to_be_visible()
            look(False)
        look(True)
        page.clock.run_for(10_000)
        expect(message).to_have_count(0)

        say("Something else was finished.")
        message.hover()
        look(False)
        look(True)
        page.clock.run_for(60_000)
        expect(message).to_be_visible()                                # somebody may be reading it
        page.mouse.move(0, 0)
        page.clock.run_for(10_000)
        expect(message).to_have_count(0)

    def test_the_focus_stays_where_it_is(self, tab, running, tiny):
        """On a button, on a choice, on a heading that was just read out."""
        page = tab.open("evaluate")
        self.table(page, "clone_a")
        for place in (page.get_by_role("button", name="Run 1 evaluation"), page.get_by_role("radio", name="Recall"),
                      page.get_by_role("link", name="1 job running")):
            place.focus()
            page.wait_for_timeout(self.ROUNDS)
            expect(place).to_be_focused()
        tab.go("library")
        place = page.get_by_role("button", name="Evaluate clone_a", exact=True)
        place.focus()
        page.wait_for_timeout(self.ROUNDS)
        expect(place).to_be_focused()
        tab.go("results")
        page.locator(".job-list a", has_text="In the background").first.click()
        page.wait_for_timeout(self.ROUNDS)
        expect(page.get_by_role("heading", name="In the background", level=2)).to_be_focused()

    def test_choices_in_the_table_stay_and_count(self, tab, running):
        page = tab.open("evaluate")
        self.table(page, "base", "clone_a")
        lender = page.get_by_role("combobox", name="Classifier from, for base")
        lender.select_option("clone_a")
        page.get_by_role("radio", name="Accuracy").check()
        page.wait_for_timeout(self.ROUNDS)
        expect(lender).to_have_value("server://clone_a")
        expect(page.get_by_role("radio", name="Accuracy")).to_be_checked()
        # Rows move up when one is taken out, and what belongs to them moves along.
        page.get_by_role("button", name="Remove clone_a from the table").click()
        expect(lender).to_have_value("server://clone_a")
        run = page.get_by_role("button", name="Run base with the classifier of clone_a on BigCloneBench (sample)")
        run.focus()
        page.keyboard.press("Enter")
        expect(page.get_by_role("cell").filter(has=page.locator(".waiting, .score"))).to_be_focused()
        page.locator("a.score").click(timeout=JOB_DONE)
        expect(page.locator(".record")).to_contain_text("Classifier from")
        pick_back = page.get_by_role("button", name="Compare with other models")
        pick_back.click()
        expect(page.get_by_role("combobox", name="Classifier from, for base")).to_have_value("server://clone_a")

    def test_the_merge_form_is_left_alone(self, tab, running):
        """A message went away after two seconds, a part of the command could not be copied, and every window wrote its
        form over that of the others: after a reload, somebody found what they had filled in elsewhere."""
        tab.context.add_init_script("""
            const { setItem } = Storage.prototype;
            window.written = [];
            Storage.prototype.setItem = function (...entry) { written.push(entry[0]); setItem.apply(this, entry); };""")
        page = tab.open()
        for field, name in (("Model 1", "clone_a"), ("Model 2", "vuln_hf"), ("Base model", "base")):
            pick(page, field, name)
        page.get_by_role("button", name="Fine-tuned from a different base").first.click()
        own = page.get_by_role("combobox", name="Model 1 was fine-tuned from")
        own.fill("nonsense")
        own.press("Enter")
        page.get_by_text("Run it on your own computer").click()
        page.get_by_label("Command", exact=True).dblclick()
        chosen = page.evaluate("getSelection().toString()")
        page.evaluate("""() => {
            written.length = 0;
            window.replaced = [];
            new MutationObserver((all) => replaced.push(...all.map((m) => m.target.className || m.target.nodeName)))
              .observe(document.querySelector(".work"), { childList: true, characterData: true, subtree: true });
        }""")
        page.wait_for_timeout(self.ROUNDS)
        assert page.evaluate("replaced") == []
        expect(own).to_have_accessible_description("No model here is called nonsense.")
        assert chosen and page.evaluate("getSelection().toString()") == chosen
        page.get_by_label("Weight of model 1").focus()                  # and looking at the form does not change it
        page.get_by_label("Weight of model 2").focus()
        tab.go("results")
        tab.go("merge")
        expect(page.get_by_role("combobox", name="Model 1", exact=True)).to_have_value("clone_a")
        assert "mergese.draft" not in page.evaluate("written")
        pick(page, "Base model", "commit_hf")
        assert "mergese.draft" in page.evaluate("written")

    @pytest.mark.parametrize("place, words", [("results/{job}", "vuln_hf_b"), ("library", "Models and test data you can use here."),
                                              ("evaluate", "no row limit, up to")])
    def test_a_selection_can_be_copied(self, tab, running, place, words):
        page = tab.open(place.format(job=running))
        if place == "evaluate":
            self.table(page, "clone_a")
        page.locator("main").get_by_text(words).first.evaluate("(text) => getSelection().selectAllChildren(text)")
        chosen = page.evaluate("getSelection().toString()")
        page.wait_for_timeout(self.ROUNDS)
        assert words in chosen and page.evaluate("getSelection().toString()") == chosen

    def test_a_copy_has_the_newest_scores(self, tab, running):
        page = tab.open("evaluate")
        self.table(page, "clone_a", "vuln_hf")
        for name in ("clone_a", "vuln_hf"):
            page.get_by_role("button", name=f"Run {name} on BigCloneBench (sample)").click()
            expect(page.locator("a.score")).to_have_count(1 if name == "clone_a" else 2, timeout=JOB_DONE)
            page.get_by_role("button", name="Copy as CSV").click()
            expect(page.get_by_role("button", name="Copied")).to_be_visible()
            assert len(tab.pasted().splitlines()) == 1 + page.locator("a.score").count()
            expect(page.get_by_role("button", name="Copy as CSV")).to_be_visible()


# ---- the results page ---------------------------------------------------------------------------------

class ScoreTable:
    """What the tests of results and scores share."""
    settings = {"REQUIRE_AUTH": 1}

    @pytest.fixture
    def me(self, server, tab):
        return as_visitor(server, tab)

    @staticmethod
    def many(me, count: int) -> list:
        """Jobs that are over, the newest first. They were cancelled, which takes less time than finishing them."""
        jobs = [me.start("inspect", models=["server://vuln_hf", "server://vuln_hf_b"], name=f"Check {n}")
                for n in range(1, count + 1)]
        for job in jobs:
            me.post(f"/api/jobs/{job}/cancel").ok()
        for job in jobs:
            me.wait(job)
        return jobs[::-1]

    def scored(self, tab, me, models, data=("bundled://bigclonebench",), limit=8, tokens=512, task="custom"):
        """The table of scores for these models and test data, with every evaluation done."""
        jobs = [me.start("evaluate", model=ref, dataset_ref=d, limit=limit, max_length=tokens, task=task)
                for ref in models for d in data]
        for job in jobs:
            me.finish(job)
        tab.remember("mergese.table", {"models": [{"ref": ref} for ref in models], "data": list(data),
                                       "limit": limit, "maxLength": tokens})
        page = tab.open("evaluate")
        expect(page.locator("a.score")).to_have_count(len(jobs))
        return page

    @staticmethod
    def swapped(me, tiny, tmp_path, data) -> str:
        """The job of a Layer swap that took a layer from another model because of these data."""
        broken = me.add_model(damaged(tiny / "wide" / "vuln_hf_b", tmp_path / "broken"))
        job = me.start("merge", models=["server://vuln_hf", "server://base"], base=broken, method="architecture",
                       eval_data=data, eval_limit=40)
        assert me.finish(job)["status"] == "done"
        return job

    @staticmethod
    def score_of(page, name):
        return page.locator("a.score").and_(page.get_by_role("link", name=re.compile(f", {re.escape(name)} on ")))

    @staticmethod
    def copied(tab, form):
        tab.page.get_by_role("button", name=f"Copy as {form}").click()
        expect(tab.page.get_by_role("button", name="Copied")).to_be_visible()
        expect(tab.page.get_by_role("button", name="Copied")).to_have_count(0)
        return tab.pasted()


class TestResults(ScoreTable):
    @pytest.mark.parametrize("width", [390, 1280])
    def test_a_result_that_was_opened_is_seen(self, new_tab, server, width):
        """The list was long, and the result opened at the top of the page, out of sight."""
        tab = new_tab(viewport={"width": width, "height": 400})
        self.many(as_visitor(server, tab), 12)
        page = tab.open("results")
        oldest = page.locator(".job-list a").last
        oldest.click()
        title = page.get_by_role("heading", name="Check 1", exact=True)
        expect(title).to_be_focused()
        expect(title).to_be_in_viewport(ratio=1)
        expect(page).to_have_title("Check 1 – MergeSE")
        expect(page.locator("h1:visible")).to_have_text(["Results"])
        page.go_back()                                          # the person is where they were in the list
        expect(oldest).to_be_in_viewport()
        expect(page).to_have_title("Results – MergeSE")

    def test_the_page_stays_where_it_is_when_the_result_is_seen_already(self, tab, me):
        self.many(me, 9)
        page = tab.open("results")
        page.set_viewport_size({"width": 1280, "height": 400})
        expect(page.locator(".job-list a")).to_have_count(9)
        page.evaluate("scrollTo(0, 40)")
        page.locator(".job-list a", has_text="Check 8").click()
        expect(page.get_by_role("heading", name="Check 8")).to_be_focused()
        assert page.evaluate("scrollY") == 40

    @pytest.mark.parametrize("width", [390, 1280])
    def test_a_result_opened_from_another_page_has_the_focus(self, new_tab, server, width):
        """Below 800 pixels, the heading that got the focus was hidden."""
        tab = new_tab(viewport={"width": width, "height": 800})
        me = as_visitor(server, tab)
        me.finish(me.start("evaluate", model="server://vuln_hf", dataset_ref="bundled://bigclonebench", limit=8,
                           max_length=512))
        tab.remember("mergese.table", {"models": [{"ref": "server://vuln_hf"}], "data": ["bundled://bigclonebench"],
                                       "limit": 8})
        page = tab.open("evaluate")
        page.locator("a.score").click()
        expect(page.get_by_role("heading", name="vuln_hf on BigCloneBench (sample)")).to_be_focused()
        expect(page.locator("h1:visible")).to_have_count(1)
        # and so has the message about one that is gone
        tab.allow("status of 404")
        tab.go("library")
        tab.go("results/gone")
        expect(page.get_by_role("heading", name="This result is not here")).to_be_focused()

    def test_deleting_one_after_the_other(self, tab, me):
        """The one that Results opens by itself stayed on the screen after it was deleted."""
        self.many(me, 3)
        page = tab.open("results")

        def delete():
            page.get_by_role("button", name="Delete", exact=True).click()
            page.locator("dialog").get_by_role("button", name="Delete").click()
            expect(page.get_by_role("dialog")).to_have_count(0)
        page.locator(".job-list a", has_text="Check 2").click()
        delete()
        for name in ("Check 1", "Check 3"):         # the next older one, and at the end of the list the one before
            expect(page.get_by_role("heading", name=name, exact=True)).to_be_focused()
            expect(page).to_have_title(f"{name} – MergeSE")
            delete()
        expect(page.get_by_role("heading", name="Nothing here yet")).to_be_focused()
        expect(page).to_have_title("Results – MergeSE")
        page.go_back()
        expect(page.get_by_text("This result is not here")).to_have_count(0)

    def test_deleting_what_is_gone_already(self, tab, me):
        """Another tab was faster. The dialog called that an error, and the only way out was to cancel."""
        tab.allow("status of 404")
        newest, _ = self.many(me, 2)
        page = tab.open(f"results/{newest}")
        page.get_by_role("button", name="Delete", exact=True).click()
        me.delete(f"/api/jobs/{newest}").ok()
        page.locator("dialog").get_by_role("button", name="Delete").click()
        expect(page.get_by_role("heading", name="Check 1", exact=True)).to_be_focused()
        expect(page.get_by_role("dialog")).to_have_count(0)
        expect(page.locator(".notice")).to_have_count(0)

    def test_deleting_the_only_one(self, tab, me):
        self.many(me, 1)
        page = tab.open("results")                  # which opens it by itself, without a change of the address
        page.get_by_role("button", name="Delete", exact=True).click()
        page.locator("dialog").get_by_role("button", name="Delete").click()
        expect(page.get_by_role("heading", name="Nothing here yet")).to_be_focused()

    def test_deleting_on_a_small_screen_leads_to_the_list(self, new_tab, server):
        tab = new_tab(viewport={"width": 390, "height": 800})
        newest, _ = self.many(as_visitor(server, tab), 2)
        page = tab.open(f"results/{newest}")
        page.get_by_role("button", name="Delete", exact=True).click()
        page.locator("dialog").get_by_role("button", name="Delete").click()
        expect(page.locator(".job-list a:visible")).to_have_count(1)
        expect(page.get_by_role("heading", name="Results", level=1)).to_be_focused()

    def test_the_window_gets_another_size(self, tab, me):
        """A tablet is turned, or somebody zooms in. A narrow page has room for the list or for one result."""
        self.many(me, 2)
        page = tab.open("results")
        entry, title = page.locator(".job-list a").first, page.get_by_role("heading", name="Check 2", exact=True)
        narrow, wide = {"width": 768, "height": 1024}, {"width": 1024, "height": 768}

        def seen(listed: bool, opened: bool):
            expect(entry).to_be_visible(visible=listed)
            expect(title).to_be_visible(visible=opened)
        seen(listed=True, opened=True)                              # the newest one stands next to the list
        page.set_viewport_size(narrow)
        seen(listed=True, opened=False)
        page.set_viewport_size(wide)
        seen(listed=True, opened=True)
        delete = page.get_by_role("button", name="Delete", exact=True)
        delete.focus()
        page.set_viewport_size(narrow)                              # it does not vanish while somebody is busy in it
        seen(listed=False, opened=True)
        expect(delete).to_be_focused()
        expect(page).to_have_title("Check 2 – MergeSE")
        page.get_by_role("link", name="All results").click()
        seen(listed=True, opened=False)
        page.set_viewport_size(wide)
        seen(listed=True, opened=True)
        page.emulate_media(media="print")
        page.set_viewport_size({"width": 700, "height": 990})       # a sheet of paper
        expect(title).to_be_visible()

    @pytest.mark.parametrize("width", [390, 799, 800])
    def test_no_results_yet(self, new_tab, width):
        tab = new_tab(viewport={"width": width, "height": 800})
        jobs = hold(tab.page, "**/api/jobs", "GET")                 # somebody new has none, so there is nothing to wait for
        page = tab.open("results")
        wait_for(page, lambda: jobs, "the page has a token, and asks for them")
        merge = page.get_by_role("link", name="Merge models")
        merge.focus()
        for _ in range(2):
            expect(page.get_by_role("heading", name="Nothing here yet")).to_be_visible()
            expect(merge).to_be_focused()
            expect(page.get_by_role("link", name="All results")).to_be_hidden()
            page.set_viewport_size({"width": 1599 - width, "height": 800})
        expect(page).to_have_url(re.compile("#/results$"))

    def test_coming_back_shows_what_was_made_elsewhere(self, tab, me):
        """In another tab, or by a program. It took up to five minutes."""
        def look(away):
            page.evaluate("""away => {
                Object.defineProperty(document, 'hidden', { get: () => away, configurable: true });
                document.dispatchEvent(new Event('visibilitychange')); }""", away)
        page = tab.open("results")
        expect(page.get_by_text("Nothing here yet")).to_be_visible()
        look(away=True)
        self.many(me, 1)
        me.add_dataset(b"code,label\nint a;,0\nint b;,1\n", "elsewhere.csv")
        look(away=False)
        expect(page.locator(".job-list")).to_contain_text("Check 1")
        tab.go("library")
        expect(page.get_by_text("elsewhere", exact=True)).to_be_visible()

    def test_a_result_from_elsewhere_is_listed_once_it_is_opened(self, tab, me):
        """It stood next to a list without it, and the page offered to compute a score again that was there already."""
        page = tab.open("results")
        expect(page.get_by_text("Nothing here yet")).to_be_visible()
        merge = me.start("merge", models=["server://vuln_hf", "server://vuln_hf_b"], base="server://base",
                         name="From elsewhere")
        me.finish(merge)
        tab.go(f"results/{merge}")
        expect(page.locator(".job-list")).to_contain_text("From elsewhere")
        assert page.title() == "From elsewhere – MergeSE"
        tab.go("library")
        expect(page.get_by_text("From elsewhere", exact=True)).to_be_visible()

    def test_run_again_runs_again(self, tab, me):
        job = me.start("evaluate", model="server://vuln_hf", dataset_ref="bundled://bigclonebench", limit=8,
                       max_length=64)
        me.finish(job)
        page = tab.open(f"results/{job}")
        page.get_by_role("button", name="Run again").click()
        wait_for(page, lambda: tab.count("POST", "evaluate") == 1, "it is sent")
        expect(page).to_have_url(re.compile("#/results/"))
        expect(page).not_to_have_url(re.compile(job))
        again = me.get("/api/jobs").expect(200)["jobs"][0]
        assert again["id"] != job and again["params"] == me.job(job)["params"]

    def test_a_dataset_on_hugging_face_is_read_up_to_a_limit(self, tab, me):
        """No score can rest on more rows than the server reads, so a higher limit is the same as none."""
        read, unread = ("hf-dataset://org/" + name for name in ("read#split=test", "unread#split=test"))
        job = me.start("evaluate", model="server://vuln_hf", dataset_ref="bundled://bigclonebench", limit=19)
        me.finish(job)

        def answer(route):
            reply = route.fetch()
            body = reply.json()
            for it in [j for j in body.get("jobs", [body]) if j["id"] == job]:
                it["params"].update(dataset_ref=read, limit=said["limit"])
                it["summary"].update(n_examples=said["rows"], n_available=said["rows"], first_rows_only=True)
                it.update(status=said["status"])
            route.fulfill(response=reply, json=body)
        said = {"limit": 9000, "rows": 8000, "status": "done"}
        tab = with_settings(tab, limits={"hub_dataset_max_rows": 8000}, features={"hub_models": True, "hub_datasets": True})
        page = tab.page
        page.route(re.compile(rf"/api/jobs(/{job}\?.*)?$"), answer)
        tab.remember("mergese.table", {"models": [{"ref": "server://vuln_hf"}], "data": [read, unread], "limit": None})
        tab.open("evaluate")
        expect(page.locator("a.score")).to_have_count(1)
        expect(page.get_by_role("columnheader", name=re.compile("^org.read "))).to_contain_text("the first 8,000 rows")
        expect(page.get_by_role("columnheader", name=re.compile("^org.unread "))).to_contain_text("up to 8,000 rows")
        # To pick a few, the server only reads the first 5,000. That is not all that it can read.
        for limit, rows in ((None, "At most 8,000"), (9000, "At most 8,000"), (30, "At most 30")):
            said.update(limit=limit, rows=5000, status="cancelled")
            tab.open(f"results/{job}")
            page.reload()
            expect(page.locator(".record dl.facts")).to_contain_text(f"Rows{rows}")
        tab.go("help")
        expect(page.locator("#rows-text")).to_contain_text("this server scores the first 8,000 rows at most.")
        page.unroute_all(behavior="wait")

    def test_a_copy_of_the_table_leads_nobody_to_this_page(self, tab, me):
        """It said "Open the score to read what to do", and what to do was not in it."""
        turned = ("The model is worse than guessing: it gives the label 1 to 0% of the rows that have it, and to 100% of the others. "
                  'If the model learned it the other way round, put this into its config.json: "id2label": {"0": "bad", "1": "good"}')
        blank = "rows.csv has a row without code (row 7). It is scored as empty code."
        change_scores(tab.page, lambda s: s.update(doubt="swapped_labels", warnings=2, notes=[turned, blank]))
        page = self.scored(tab, me, ["server://vuln_hf", "server://commit_hf"], limit=20)
        expect(page.locator("a.score").first).to_have_accessible_name(re.compile("labels may be swapped, 2 notes, vuln_hf on "))
        expect(page.locator(".problems li").first).to_contain_text("Open the score to read what to do.")
        both = "vuln_hf on BigCloneBench (sample) and commit_hf on BigCloneBench (sample)"
        table = self.copied(tab, "LaTeX").replace("\\_", "_")
        for line in ("vuln_hf on BigCloneBench (sample): labels may be swapped\n",      # and not "2 notes": here they are
                     "Labels may be swapped: The labels in the test data may mean", f"{both}: {turned}", f"{both}: {blank}"):
            assert f"\n% {line}" in table, table
        assert "Open the" not in table

    def test_a_check_says_from_which_base_it_measured(self, tab, me, tiny):
        """The page of a finished check named no base at all, although all it says is measured from there."""
        own = me.add_model(tiny / "wide" / "base", label="base for Java")
        job = me.start("inspect", models=["server://vuln_hf", "server://vuln_hf_b"], base="server://base",
                       source_bases=["server://base", own])
        me.finish(job)
        held = hold(tab.page, "**/api/library", "GET")
        page = tab.open(f"results/{job}")
        models = page.get_by_role("region", name="Models", exact=True).get_by_role("rowheader")
        expect(models).to_have_text(["vuln_hf", re.compile("^vuln_hf_b.*measured from a file$")])
        held[0].continue_()                                                         # the names of uploads come last
        expect(models).to_have_text(["vuln_hf", re.compile("^vuln_hf_b.*measured from base for Java$")])
        expect(page.locator("dl.facts")).to_have_text("Basebase")

        cancelled = me.start("inspect", **me.job(job)["params"])         # without a result it only says what went in
        me.post(f"/api/jobs/{cancelled}/cancel").ok()
        me.wait(cancelled)
        tab.go(f"results/{cancelled}")
        expect(page.locator("dl.facts")).to_have_text("Modelsvuln_hf, vuln_hf_b (measured from base for Java)Basebase")

    def test_a_result_names_the_versions_from_hugging_face(self, tab, me, server, tiny):
        """A paper has to say which version of a model was used. The reports knew it, and the page did not show it."""
        commit = "3b0952feddeffad0063f274080e3c23d75e7eb39"
        files = f"https://huggingface.co/lab/detector/tree/{commit}"
        for name, folder in (("detector", "vuln_hf"), ("other", "vuln_hf_b")):
            hub = server.home / "hf" / "hub" / f"models--lab--{name}"
            shutil.copytree(tiny / "wide" / folder, hub / "snapshots" / commit)
            (hub / "refs").mkdir()
            (hub / "refs" / "main").write_text(commit)
        merge = {"models": ["lab/detector", "lab/other"], "base": "server://base"}
        jobs = {me.start("merge", **merge): "lab/detector 3b0952f, lab/other 3b0952f",
                me.start("inspect", models=["lab/detector", "server://vuln_hf_b"]): "lab/detector 3b0952f",
                me.start("export", model="lab/detector", format="huggingface"): "lab/detector 3b0952f",
                me.start("evaluate", model="lab/detector", dataset_ref="bundled://bigclonebench", limit=8):
                    "lab/detector 3b0952f"}
        for job, versions in jobs.items():
            me.finish(job)
            line = tab.open(f"results/{job}").get_by_text("Versions on Hugging Face")
            expect(line).to_have_text(f"Versions on Hugging Face: {versions}")
            expect(line.get_by_role("link").first).to_have_attribute("href", files)
        without = me.start("inspect", models=["server://vuln_hf", "server://vuln_hf_b"])
        me.finish(without)
        page = tab.open(f"results/{without}")
        expect(page.get_by_role("region", name="Models", exact=True)).to_be_visible()
        expect(page.locator(".record")).not_to_contain_text("Hugging Face")

    def test_classes_that_have_names(self, tab, me, tiny, tmp_path):
        """MergeSE matches rows with the classes of a model by their names. The page only compared the numbers, and
        refused these rows. The library and the result said 0 and 1, although the names were known."""
        names = {"0": "safe", "1": "vulnerable"}
        me.add_model(with_config(tiny / "wide" / "vuln_hf", tmp_path / "detector", id2label=names))
        me.add_dataset(with_class_names(tiny / "single.csv", {3: "Safe", 7: "Vulnerable"}), label="my rows")
        page = tab.open("library")
        expect(page.get_by_role("listitem").filter(has_text="my rows")).to_contain_text(
            "60 rows labelled 3 (Safe), 60 rows labelled 7 (Vulnerable), deleted in")
        page.get_by_role("button", name="Evaluate my rows").click()
        pick(page, "Add a model", "detector")
        page.get_by_role("button", name="Run 1 evaluation").click()
        page.locator("a.score").click(timeout=JOB_DONE)
        matrix = page.locator("table.confusion")
        expect(matrix.get_by_role("columnheader")).to_have_text(["Predicted 0 (safe)", "Predicted 1 (vulnerable)"])
        expect(matrix.get_by_role("rowheader")).to_have_text(["True 0 (safe)", "True 1 (vulnerable)"])

    def test_a_matrix_of_three_classes_fits_on_a_phone(self, tab, me, tiny):
        """The edge cut its last number, and 40 read as 4."""
        data = me.add_dataset((tiny / "multi.csv").read_bytes())
        job = me.start("evaluate", model="server://commit_hf", dataset_ref=data)
        me.finish(job)
        page = tab.open(f"results/{job}")
        matrix = page.get_by_role("region", name="Confusion matrix")
        expect(matrix.get_by_role("cell").last).to_have_text("40")
        page.set_viewport_size({"width": 360, "height": 800})
        assert matrix.evaluate("""(box) => {
            const number = document.createRange();
            number.selectNodeContents(box.querySelector("tr:last-child td:last-child"));
            return number.getBoundingClientRect().right - box.getBoundingClientRect().right;
        }""") <= 0

    def test_a_result_names_the_length_that_was_read(self, tab, me):
        data = me.add_dataset(b"code,label\nint a;,0\n" + 2 * (300 * b"int a; " + b",1\n"))
        job = me.start("evaluate", model="server://vuln_hf", dataset_ref=data, max_length=1024)
        me.finish(job)
        record = tab.open(f"results/{job}").locator(".record")
        expect(record).to_contain_text("2 rows were longer than 512 tokens and cut off.")

    def test_a_model_with_a_thousand_classes(self, tab, me):
        """Its matrix has a million numbers. The page took them all at once, and then showed nothing."""
        many = [str(n) for n in range(1000)]
        row = {"f1": 0.5, "precision": 0.5, "recall": 0.5, "support": 2}

        def change(facts):
            facts.update(mode="macro", num_classes=1000, positive_class=None)
            if "confusion" in facts:
                facts.update(confusion={"labels": many, "matrix": [[0] * 1000] * 1000}, per_class=dict.fromkeys(many, row))
        change_scores(tab.page, change)
        job = me.start("evaluate", model="server://vuln_hf", dataset_ref="bundled://bigclonebench", limit=8)
        me.finish(job)
        page = tab.open(f"results/{job}")
        expect(page.locator(".classes tbody tr")).to_have_count(1000)
        expect(page.locator(".confusion")).to_have_count(0)
        expect(page.locator(".record")).to_contain_text("F1, precision and recall are the average over 1,000 classes.")

    @pytest.mark.parametrize("number", [2, 10])
    def test_every_model_has_its_dot_on_its_line(self, tab, me, number):
        """With ten models, the last line had turned to the merged model before it came to its dot. And what the lines
        become after that was cut off on the left."""
        job = me.start("merge", models=["server://vuln_hf"] * number, base="server://base", method="average")
        me.finish(job)
        page = tab.open(f"results/{job}")
        expect(page.locator(".rail svg circle")).to_have_count(number + 2)
        page.wait_for_function("""() => {
            const svg = document.querySelector(".rail svg"), paths = [...svg.querySelectorAll("path")], n = paths.length / 2;
            const lines = paths.slice(0, n).reverse(), dots = [...svg.querySelectorAll("circle")].slice(0, n);
            const left = (path) => path.getBBox().x - parseFloat(getComputedStyle(path).strokeWidth) / 2;
            return dots.every((dot, i) => {
                const place = svg.createSVGPoint();
                [place.x, place.y] = [dot.cx.baseVal.value, dot.cy.baseVal.value];
                return lines[i].isPointInStroke(place);
            }) && paths.every((path) => left(path) >= 0);
        }""", timeout=5000)

    def test_the_scores_do_not_wait_for_a_long_log(self, tab, server, me):
        """It comes in pieces. The scores were shown after the last one, and asked for again with every piece."""
        me.finish(job := me.start("evaluate", model="server://vuln_hf", dataset_ref="bundled://bigclonebench", limit=8))
        log, = (path for path in server.home.rglob("log.txt") if job in str(path))
        log.write_text("".join(f"line {n:05}\n" for n in range(20_000)))
        page, more = tab.page, []
        page.route(re.compile(rf"/api/jobs/{job}\?log_offset=[1-9]"), lambda r: r.fallback() if more else more.append(r))
        tab.open(f"results/{job}")
        wait_for(page, lambda: more, "the page asks for the second piece")
        expect(page.locator(".scoreline")).to_be_visible()
        more[0].continue_()
        page.locator("summary", has_text="Log").click()
        expect(page.get_by_label("Log", exact=True)).to_contain_text("line 19999")
        assert tab.count("GET", f"jobs/{job}/result") == 1

    def test_the_tables_in_the_log_stay_whole(self, tab, me):
        """The last column was on a line of its own, even in a wide window."""
        job = me.start("evaluate", model="server://vuln_hf", dataset_ref="bundled://bigclonebench", limit=8)
        me.finish(job)
        page = tab.open(f"results/{job}")
        page.set_viewport_size({"width": 390, "height": 800})
        page.locator("summary", has_text="Log").click()
        log = page.get_by_label("Log", exact=True)
        expect(log).to_contain_text("Predicted 0")
        assert log.evaluate("pre => pre.textContent") == me.get(f"/api/jobs/{job}?log_offset=0").ok()["log"]["text"]
        rows, on_one_line = log.evaluate("""pre => {
            const rows = [...pre.children];
            return [rows.length, rows.filter((row) => [...row.getClientRects()].filter((line) => line.width).length < 2).length];
        }""")
        assert rows == on_one_line > 8
        assert log.evaluate("pre => pre.scrollWidth > pre.clientWidth"), "they can be scrolled"

        # A list is made of sentences, which nobody wants to scroll.
        job = me.start("inspect", models=["server://vuln_hf", "server://commit_hf"], base="server://base")
        me.finish(job)
        tab.go(f"results/{job}")
        page.locator("summary", has_text="Log").click()
        expect(log).to_contain_text("  - The classifiers cannot be merged, because")
        assert log.evaluate("""pre => {
            const line = document.createRange();
            line.selectNodeContents([...pre.childNodes].find((part) => part.textContent.startsWith("  - The classifiers")));
            return line.getBoundingClientRect().right <= pre.getBoundingClientRect().right;
        }""")

    def test_a_layer_swap_says_what_it_took(self, tab, me, tiny, tmp_path):
        """A program can let it start from a model that is not among the others. The page showed the first of the others
        as the base, and left the real one out of the comparison and out of the form. And of all that the swap had done,
        it showed nothing."""
        job = self.swapped(me, tiny, tmp_path, me.add_dataset((tiny / "single.csv").read_bytes()))
        report = me.get(f"/api/jobs/{job}/result").ok()["result"]["stats"]
        page = tab.open(f"results/{job}")
        record = page.locator(".record")
        expect(record.locator(".graph-row").first).to_have_text("Basebroken")
        expect(record.locator(".graph-models .graph-name")).to_have_text(["vuln_hf", "base"])
        taken = [layer for layer, winner in enumerate(report["layer_winners"]) if winner >= 0]
        assert taken
        facts = record.locator("dl.facts")
        expect(facts).to_contain_text(re.compile(rf"Layers taken{len(taken)} of 2: [01](, 1)? from (vuln_hf|base)"))
        expect(facts).to_contain_text("(the first layer is 0)")
        before, after = (f"{report[name]:.3f}" for name in ("base_score", "final_score"))
        expect(facts).to_contain_text(f"F1 on this data, class 1{before} before the swaps, {after} after them. The second is too good")
        page.get_by_role("button", name="Evaluate next to its source models").click()
        names = [me.job(job)["title"], "broken", "vuln_hf", "base"]
        expect(page.locator(".chip")).to_have_text([re.compile(f"^{re.escape(name)}") for name in names])
        page.go_back()
        page.get_by_role("button", name="Change and merge again").click()
        page.get_by_role("radio", name="TIES", exact=True).check()          # the swap had no weights for it
        for number, name in enumerate(("broken", "vuln_hf", "base"), 1):
            expect(page.get_by_role("combobox", name=f"Model {number}")).to_have_value(name)
            expect(page.get_by_label(f"Weight of model {number}")).to_have_value("1")

        multi = me.add_dataset((tiny / "multi.csv").read_bytes(), "multi.csv")
        nothing = me.start("merge", models=["server://commit_hf", "server://commit_hf"], base="server://commit_hf",
                           method="architecture", eval_data=multi, eval_limit=2000)
        me.finish(nothing)
        tab.go(f"results/{nothing}")
        expect(record.locator(".graph-row").first).to_have_text("Basecommit_hf (model 1)")
        rows = me.get(f"/api/jobs/{nothing}/result").ok()["result"]["stats"]["scored_examples"]
        assert rows < 2000
        expect(facts).to_contain_text(f"Labelled data for scoringmultiRows used to score{rows}Rows per batch")   # not "a removed file"
        expect(facts).to_contain_text(re.compile(r"Layers takenNone of 2F1 on this data, average over all classes[01]\.\d\d\dClassifier"))

    @pytest.mark.parametrize("fmt", ["onnx", "torchscript"])
    def test_the_code_on_the_page_runs_an_exported_file(self, tab, me, tiny, tmp_path, fmt):
        """The page offered the file and said nothing about how to use it, and then it did not say which tokenizer goes with
        it. Now the download has all that it takes."""
        job = me.start("export", model="server://vuln_hf", format=fmt)
        me.finish(job)
        apart = me.get(f"/api/jobs/{job}/result").ok()["result"]["check"]["max_difference"]
        page = tab.open(f"results/{job}")
        expect(page.locator(".record")).to_contain_text("It returns one score per class.")
        expect(page.locator(".record .note-good")).to_contain_text(
            re.compile(r"Largest difference: \d\.\de-\d+\.$" if apart else r"There is no difference\.$"))
        page.get_by_text("Load this model in Python").click()
        page.locator("details[open]").get_by_role("button", name="Copy").click()
        expect(page.get_by_role("button", name="Copied")).to_be_visible()
        code = tab.pasted()
        with page.expect_download() as got:
            page.get_by_role("button", name=re.compile("^Download")).click()
        folder = tmp_path / "unpacked"
        with zipfile.ZipFile(save(got.value, tmp_path)) as z:
            z.extractall(folder)
        assert code in (folder / "README.md").read_text(encoding="utf-8")
        # A program of the user's own. MergeSE cannot stop there what ONNX Runtime tells Microsoft.
        run = subprocess.run([PYTHON, "-c", code + "\nprint(output.tolist())"], cwd=folder,
                             env=user_env(ORT_DISABLE_TELEMETRY="1"), capture_output=True, text=True, timeout=90)
        assert run.returncode == 0, run.stderr
        by_hand = models.logits(tiny / "wide" / "vuln_hf", [["int f(int a) { return a; }"], ["int g(int b) { return b; }"]], 512)
        assert json.loads(run.stdout.splitlines()[-1]) == [pytest.approx(row, abs=1e-4) for row in by_hand.tolist()]

    def test_the_code_on_the_page_loads_the_download(self, tab, me, tiny, tmp_path):
        """transformers does not see a classifier in a file of its own and makes one up. The page did not say so."""
        parts = [me.add_model(models.with_safe_head(tiny / "wide" / name, tmp_path / name))
                 for name in ("clone_a", "clone_b")]
        merge = me.start("merge", models=parts, base="server://base")
        export = me.start("export", model=me.finish(merge)["output"]["ref"], format="huggingface")
        me.finish(export)
        for job in (merge, export):
            page = tab.open(f"results/{job}")
            record = page.locator(".record")
            expect(record).to_contain_text("AutoModelForSequenceClassification does not read that file")
            page.get_by_text("Load this model in Python").click()
            page.locator("details[open]").get_by_role("button", name="Copy").click()
            expect(page.get_by_role("button", name="Copied")).to_be_visible()
            code = tab.pasted()
            with page.expect_download() as got:
                page.get_by_role("button", name=re.compile("^Download")).click()
            folder = tmp_path / job
            with zipfile.ZipFile(save(got.value, tmp_path)) as z:
                z.extractall(folder)
            run = subprocess.run([PYTHON, "-c", code + "\nprint(logits.tolist())"], cwd=folder, env=user_env(),
                                 capture_output=True, text=True, timeout=90)
            assert run.returncode == 0, run.stderr
            by_hand = models.logits(folder, [["int f(int a) { return a; }"], ["int g(int b) { return b; }"]], 512)
            assert json.loads(run.stdout.splitlines()[-1]) == [pytest.approx(row, abs=1e-4) for row in by_hand.tolist()]
        expect(record).to_contain_text("There is no difference.")
        expect(record).not_to_contain_text("It returns")                    # a folder with weights does not run by itself

    def test_an_export_says_where_the_classifier_will_be(self, tab, me):
        page = tab.open("library")
        for name, words in (("vuln_hf", "The classifier is part of the export in every format."),
                            ("clone_a", "A Hugging Face folder keeps it like that, and the result page will show the"),
                            ("base", "This model has no classifier, so an export returns embeddings.")):
            page.get_by_role("button", name=f"Export {name}", exact=True).click()
            expect(page.locator("dialog p").first).to_contain_text(words)
            page.keyboard.press("Escape")
            expect(page.locator("dialog")).to_have_count(0)
        job = me.start("export", model="server://base", format="huggingface")
        me.finish(job)
        record = tab.open(f"results/{job}").locator(".record")
        expect(record).to_contain_text("base has no trained classifier that MergeSE can use")
        expect(record).to_contain_text("Load this model in Python")         # where it stands, too
        expect(record).not_to_contain_text("It has no classifier")

    def test_the_rows_in_an_error_have_lines_of_their_own(self, tab, me):
        """They followed each other in one paragraph: row 4: the label is 2 row 5: the label is 3"""
        rows = "".join(f"int a{i};,{i % 4}\n" for i in range(6))
        data = me.add_dataset(f"code,label\n{rows}".encode(), label="other classes")
        job = me.start("evaluate", model="server://vuln_hf", dataset_ref=data)
        assert me.wait(job)["status"] == "error"
        error = tab.open(f"results/{job}").get_by_role("alert")
        expect(error).to_contain_text("that cannot be scored")
        lines = [line.strip() for line in error.inner_text().splitlines()]
        assert lines[1:3] == ["row 4: the label is 2", "row 5: the label is 3"]

    @pytest.mark.parametrize("old", [models.as_bin, partial(models.as_shards, pickled=True)],
                             ids=["one file", "several files"])
    def test_the_help_converts_a_model_as_it_is(self, tab, me, tiny, tmp_path, old):
        """The example gave every model without a classifier a random one, and nobody noticed before the scores.
        It could not read the weights of a large model, which are split into several files."""
        folder = old(tiny / "wide" / "base", tmp_path / "my_model")
        page = tab.open("help/files")
        code = page.locator("#help-files pre[data-copy]").first.text_content()
        run = subprocess.run([PYTHON, "-c", code], cwd=folder, env=user_env(), capture_output=True, text=True,
                             timeout=90)
        assert run.returncode == 0, run.stderr
        assert models.same_numbers(folder, tiny / "wide" / "base")
        assert me.get("/api/library").expect(200)["uploads"] == []
        me.add_model(folder)
        assert [m["model"]["has_head"] for m in me.get("/api/library").expect(200)["uploads"]] == [False]

    def test_times_move_on(self, tab, me):
        """Somebody who leaves the page open must see when the files will be deleted."""
        page = tab.page
        page.clock.install()
        self.many(me, 1)
        tab.open("results")
        expect(page.locator(".record-meta")).to_contain_text("just now")
        expect(page.locator(".job-list")).to_contain_text("just now")
        page.clock.fast_forward("30:00:00")
        expect(page.locator(".record-meta")).to_contain_text("Deleted in 18\u00a0h")
        expect(page.locator(".record-meta")).not_to_contain_text("just now")
        expect(page.locator(".job-list")).not_to_contain_text("just now")

    def test_where_it_was_computed(self, tab, me):
        job = me.start("merge", models=["server://vuln_hf", "server://vuln_hf_b"], base="server://base",
                       method="wudi", wudi_steps=2)
        me.finish(job)
        facts = tab.open(f"results/{job}").locator("dl.facts")
        expect(facts).to_contain_text("Computed on")
        expect(facts).not_to_contain_text("device")


# ---- scores next to each other --------------------------------------------------------------------------

class TestScores(ScoreTable):
    def test_a_double_click_on_a_score_opens_its_result(self, tab, me):
        """The second click hit an entry of the list on the next page, and that one opened instead."""
        self.many(me, 8)
        page = self.scored(tab, me, ["server://vuln_hf"])
        x, y = double_click(page.locator("a.score"))
        expect(page.get_by_role("heading", name="vuln_hf on BigCloneBench (sample)")).to_be_visible()
        expect(page).to_have_title("vuln_hf on BigCloneBench (sample), 8 rows – MergeSE")
        there = page.evaluate("([x, y]) => document.elementFromPoint(x, y).closest('.job-list a').innerText", [x, y])
        assert there.startswith("Check"), "the second click has to hit another result for this test"

    def test_every_score_leads_to_the_settings_of_its_merge(self, tab, me):
        """All merges of two models had the same name, and nothing said which score belongs to which settings."""
        merges = [me.start("merge", models=["server://vuln_hf", "server://vuln_hf_b"], base="server://base",
                           method="ties", trim_percentile=percent) for percent in (50, 90)]
        refs = [me.finish(job)["output"]["ref"] for job in merges]
        refs.append(me.finish(me.start("export", model=refs[1], format="huggingface"))["output"]["ref"])
        names = [f"vuln_hf + vuln_hf_b (TIES, trim {p}%)" for p in (50, 90)]
        names += [f"{names[1]} as Hugging Face folder", "clone_a"]
        page = self.scored(tab, me, [*refs, "server://clone_a"])
        for name in names:
            expect(self.score_of(page, name)).to_have_count(1)
        rows = list(csv.DictReader(io.StringIO(self.copied(tab, "CSV"))))
        assert [row["model"] for row in rows] == names
        assert [row["merge_job"] for row in rows] == [*merges, merges[1], ""]
        assert rows[0]["merge_settings"] == "models=vuln_hf, vuln_hf_b; base=base; method=ties; trim_percentile=50"
        assert [row["merge_settings"][-3:] for row in rows[1:]] == ["=90", "=90", ""]
        for name, text in ((names[2], names[1]), (names[1], names[1])):         # from the export, then from the merge
            self.score_of(page, name).click()
            page.locator(".record p").get_by_role("link", name=text, exact=True).click()
            expect(page.get_by_role("heading", name=text, exact=True)).to_be_focused()
            tab.go("evaluate")
        self.score_of(page, names[0]).click()
        held = hold(page, "**/api/jobs", "GET")
        page.reload()                                                                 # the list of jobs comes last
        expect(page.locator("table.confusion")).to_be_visible()
        held[0].continue_()
        expect(page.locator(".record p").get_by_role("link", name=names[0], exact=True)).to_be_visible()

    def test_equal_names_are_told_apart(self, tab, me):
        """People can type any name for a merge and for their data, also one that is there already."""
        merge = me.start("merge", models=["server://vuln_hf", "server://vuln_hf_b"], base="server://base",
                         name="vuln_hf")
        data = me.add_dataset(b"code,label\nint a;,0\nint b;,1\n", label="BigCloneBench (sample)")
        page = self.scored(tab, me, ["server://vuln_hf", me.finish(merge)["output"]["ref"]],
                           ["bundled://bigclonebench", data])
        models = ["vuln_hf", f"vuln_hf, job {merge}"]
        sets = ["BigCloneBench (sample)", f"BigCloneBench (sample), upload {data.rpartition('/')[2]}"]
        heads = page.locator(".head-cell > div").all_inner_texts()
        assert [text.splitlines()[0] for text in heads] == [*sets, *models]
        rows = csv.DictReader(io.StringIO(self.copied(tab, "CSV")))
        assert [(row["model"], row["test_data"]) for row in rows] == [(m, d) for m in models for d in sets]
        table = self.copied(tab, "LaTeX").replace("\\_", "_")
        assert f"Model & {sets[0]} & {sets[1]} \\\\" in table and f"\n{models[1]} & " in table
        page.get_by_role("button", name=f"Remove {models[1]} from the table").click()
        expect(page.get_by_role("rowheader")).to_have_text([re.compile("^vuln_hf")])

    def test_scores_that_cannot_be_compared(self, tab, me, tiny, tmp_path):
        """A model that gives every row the same label had the best F1, in bold. And nothing told the average of three
        classes from the F1 of one, or a score on the very data that had chosen the layers of the model."""
        single = me.add_dataset((tiny / "single.csv").read_bytes(), label="single")
        alike = me.add_dataset(b"code,label\n" + 3 * b"int a;,1\n" + b"int a;,0\n", label="alike")
        swap = self.swapped(me, tiny, tmp_path, single)
        export = me.start("export", model=f"job://{swap}/merged", format="huggingface")
        models = ["server://vuln_hf", "server://vuln_hf_b", "server://commit_hf", me.finish(export)["output"]["ref"]]
        page = self.scored(tab, me, models, [single, alike], limit=None, tokens=1024)
        names = ["vuln_hf", "vuln_hf_b", "commit_hf", me.job(swap)["title"] + " as Hugging Face folder"]

        cells = page.locator(".scores td")
        for row, remark in enumerate(["", "", " average over 2 classes", " chosen on this data"]):
            expect(cells.nth(2 * row)).to_have_text(re.compile(rf"^[01]\.\d\d\d{remark}$"))
            expect(cells.nth(2 * row + 1)).to_have_text(re.compile(r"^[01]\.\d\d\d one label for all$"))
        expect(page.locator(".best")).to_have_count(2 if cells.nth(0).inner_text() == cells.nth(2).inner_text() else 1)
        expect(cells.nth(6).get_by_role("link")).to_have_accessible_name(re.compile(
            f"^[01][.0-9]+, chosen on this data, (the best in this column, )?{re.escape(names[3])} on single, "))
        expect(page.get_by_role("columnheader", name=re.compile("^single.*F1 of class 1"))).to_be_visible()
        legend = page.locator(".problems li")
        expect(legend).to_have_text([re.compile(f"^{words}") for words in (
            "One label for all: The model gave every row the same label",
            "Average over 2 classes: The rest of the column is about class 1",
            "Chosen on this data: Layer swap chose", "Up to 512 tokens: The model cannot read more")])

        rows = list(csv.DictReader(io.StringIO(self.copied(tab, "CSV"))))
        assert [row["f1_of"] for row in rows[::2]] == ["class 1", "class 1", "average over 2 classes", "class 1"]
        assert [(row["doubt"], row["layers_chosen_on_this_data"]) for row in rows] == \
            [("", "false"), ("one_label", "false")] * 3 + [("", "true"), ("one_label", "false")]
        assert {row["max_length"] for row in rows} == {"512"}
        table = self.copied(tab, "LaTeX").replace("\\_", "_")
        for line in ("% F1, up to 512 tokens", "% single: F1 of class 1, 120 rows", "% alike: F1 of class 1, 4 rows",
                     "% The best comparable score in each column is bold.", f"% {names[1]} on alike: one label for all",
                     f"% {names[2]} on alike: one label for all, average over 2 classes",
                     f"% {names[3]} on single: chosen on this data", "% Chosen on this data: Layer swap chose"):
            assert f"\n{line}" in f"\n{table}", table
        assert table.count("textbf") == page.locator(".best").count()

        page.get_by_role("radio", name="Accuracy").check()                     # the same for any number of classes
        expect(cells.nth(4)).to_have_text(re.compile(r"^[01]\.\d\d\d$"))
        expect(page.get_by_role("columnheader", name=re.compile("F1"))).to_have_count(0)

    @pytest.mark.parametrize("facts, above, below", [
        ({}, "8 random rows of 200", "8 rows of NAME, picked at random from 200."),
        ({"n_examples": 200}, "200 rows", "200 rows of NAME."),
        ({"n_examples": 5000, "n_available": 5000, "first_rows_only": True}, "the first 5,000 rows",
         "The first 5,000 rows of NAME."),
        ({"n_available": 5000, "first_rows_only": True}, "8 random rows of the first 5,000",
         "8 rows of NAME, picked at random from the first 5,000.")], ids=["sample", "all", "start", "sample of the start"])
    def test_a_score_says_which_rows_it_rests_on(self, tab, me, facts, above, below):
        """A large dataset from Hugging Face is cut after some thousand rows. The page called these "every row"."""
        change_scores(tab.page, lambda s: s.update(facts))
        page, name = self.scored(tab, me, ["server://vuln_hf"]), "BigCloneBench (sample)"
        expect(page.get_by_role("columnheader").last).to_contain_text(f"{above}, pairs of code")
        assert f"\n% {name}: F1 of class 1 (clone), {above}\n" in self.copied(tab, "LaTeX")
        row = next(csv.DictReader(io.StringIO(self.copied(tab, "CSV"))))
        assert [row["rows"], row["rows_available"], row["first_rows_only"]] == \
            [str({"n_examples": 8, "n_available": 200, "first_rows_only": "false", **facts}[key]).lower()
             for key in ("n_examples", "n_available", "first_rows_only")]
        page.locator("a.score").click()
        expect(page.locator(".record")).to_contain_text(below.replace("NAME", name))

    def test_a_score_that_says_little_is_never_the_best(self, tab, me):
        """The highest F1 was in bold, also that of a model that says "vulnerable" to almost everything."""
        doubt = None

        def answer(route):
            reply = route.fetch()
            body = reply.json()
            for job in body["jobs"]:
                facts = {"server://vuln_hf": {"f1": 0.5}, "server://vuln_hf_b": {"f1": 0.4}}.get(job["params"]["model"])
                job["summary"].update(doubt=None if facts else doubt, warnings=0, **facts or {"f1": 0.9})
            route.fulfill(response=reply, json=body)
        page, names = tab.page, ("vuln_hf", "vuln_hf_b", "clone_a")
        for name in names:
            me.finish(me.start("evaluate", model=f"server://{name}", dataset_ref="bundled://bigclonebench", limit=8,
                               max_length=512))
        page.route(re.compile("/api/jobs$"), answer)
        self.scored(tab, me, [], limit=8)
        for name in names:
            pick(page, "Add a model", name)
        pick(page, "Add test data", "BigCloneBench (sample)")
        for doubt, words in ((None, ""), ("one_class", "one class in the data"), ("one_label", "one label for all"),
                             ("guessing", "close to guessing"), ("swapped_labels", "labels may be swapped")):
            page.reload()
            expect(page.locator(".scores td")).to_have_text(["0.500", "0.400", f"0.900 {words}".strip()])
            expect(page.locator(".best")).to_have_text(re.compile("^0.500" if doubt else "^0.900"))
            legend = page.locator(".problems li")
            expect(legend).to_have_text([re.compile(f"^{words}: .*(cannot be|do not) compare", re.I)] if doubt else [])
            rows = csv.DictReader(io.StringIO(self.copied(tab, "CSV")))
            assert [row["doubt"] for row in rows] == ["", "", doubt or ""]
            tab.go("results")
            expect(page.locator(".job-list a", has_text="clone_a")).to_contain_text(
                f"Evaluation, {words}, " if doubt else "Evaluation, ")
            tab.go("evaluate")

    def test_scores_about_different_classes_are_not_compared(self, tab, me):
        """If a dataset on Hugging Face has words as labels, F1 is about class 1 of each model: "vulnerable" for one and
        "safe" for another. The table said "F1 of class 1" for both, and the higher number was in bold."""
        def answer(route):
            reply = route.fetch()
            body = reply.json()
            for job in body["jobs"]:
                name, f1 = ("safe", 0.9) if job["params"]["model"] == "server://vuln_hf_b" else ("vulnerable", 0.8)
                job["summary"].update(f1=f1, accuracy=0.85, doubt=None, warnings=1,     # each report has a note on it
                                      positive_class={"label": 1, "name": name, "in_data": name})
            route.fulfill(response=reply, json=body)
        page, both = tab.page, ("server://vuln_hf", "server://vuln_hf_b")
        page.route(re.compile("/api/jobs$"), answer)
        self.scored(tab, me, both, limit=14)
        scores, head = page.locator(".scores td"), page.get_by_role("columnheader").nth(1)
        expect(scores).to_have_text(["0.800", "0.900 class 1 (safe)"])
        expect(head).to_contain_text("F1 of class 1 (vulnerable)")
        expect(page.locator(".best")).to_have_count(0)
        expect(page.locator(".problems li")).to_have_text(
            "Class 1 (safe): The rest of the column is about class 1 (vulnerable), so this score cannot be compared with it. "
            'Under Settings, "Average over all classes" measures all of them in the same way.')
        page.get_by_role("radio", name="Accuracy").check()
        expect(scores).to_have_text(["0.850"] * 2)
        expect(page.locator(".best")).to_have_count(2)

    def test_scores_with_other_settings_can_be_found_again(self, tab, me):
        """A click on an example changed the settings of the table. All its scores were gone, and nothing said why."""
        body = {"model": "server://clone_a", "dataset_ref": "bundled://clcdsa", "task": "clone_detection", "limit": 9,
                "max_length": 64, "metric": "macro"}
        example = {"id": "few", "kind": "evaluate", "title": "A few rows", "summary": "", "body": body}
        tab.page.route("**/api/presets", lambda r: r.fulfill(json={"presets": [example]}))
        me.finish(me.start("evaluate", model="server://vuln_hf", dataset_ref="bundled://bigclonebench", max_length=64))
        page = self.scored(tab, me, ["server://vuln_hf", "server://vuln_hf_b"])
        settings, scores = page.locator(".eval-settings summary"), page.locator("a.score")
        page.get_by_role("button", name="A few rows").click()
        expect(scores).to_have_count(0)
        expect(settings).to_contain_text("at most 9 random rows, up to 64 tokens, averaged over all classes")
        words = "2 scores were made with other settings: at most 8 random rows, up to 512 tokens."
        expect(page.locator("#view").get_by_text(words)).to_be_visible()
        wait_for(page, lambda: words in page.evaluate("said"), "it is read out")
        page.evaluate("window.said = []")
        tab.go("library")
        tab.go("evaluate")                                                  # nothing goes away then, so nobody has to hear it
        expect(page.locator("#view").get_by_text(words)).to_be_visible()
        page.wait_for_timeout(200)
        assert tab.said() == []
        settings.click()                                                    # and what is open stays open
        page.get_by_role("button", name="Use these settings").click()
        expect(scores).to_have_count(2)
        expect(settings).to_be_focused()
        expect(settings).to_contain_text("at most 8 random rows, up to 512 tokens")
        expect(page.locator("#view").get_by_text("made with other settings")).to_have_count(0)
        expect(page.get_by_label("Rows to score")).to_be_visible()
        expect(page.get_by_label("Rows to score")).to_have_value("8")
        expect(page.get_by_label("Precision, recall and F1")).to_have_value("auto")

        # A limit that leaves out no row is none. The first evaluation was of all 200.
        page.get_by_label("Longest input, in tokens").fill("64")
        for rows in ("200", "", "5000"):
            page.get_by_label("Rows to score").fill(rows)
            page.get_by_label("Rows to score").blur()
            expect(self.score_of(page, "vuln_hf")).to_have_count(1)
        page.get_by_label("Rows to score").fill("199")
        expect(self.score_of(page, "vuln_hf")).to_have_count(0)

    def test_compare_with_other_models_keeps_the_way_it_was_scored(self, tab, me):
        job = me.start("evaluate", model="server://vuln_hf", dataset_ref="bundled://bigclonebench", limit=8, max_length=64,
                       metric="macro")
        me.finish(job)
        page = tab.open(f"results/{job}")
        page.get_by_role("button", name="Compare with other models").click()
        expect(page.locator(".eval-settings summary")).to_contain_text(
            "at most 8 random rows, up to 64 tokens, averaged over all classes")
        expect(page.locator("a.score")).to_have_count(1)

    def test_a_score_of_a_model_whose_merge_was_deleted(self, tab, me, tiny, tmp_path):
        """The page looked up in the jobs whether Layer swap had chosen the layers on this data. Without the job of the
        swap, the score of its model, and of what was made from that model, counted as a fair one and could be the best."""
        data = me.add_dataset((tiny / "single.csv").read_bytes(), label="single")
        parts = ["server://vuln_hf", "server://vuln_hf_b"]
        swap = self.swapped(me, tiny, tmp_path, data)
        swapped = f"job://{swap}/merged"
        merges = [me.start("merge", models=[swapped, parts[1]], base="server://base"),
                  me.start("merge", models=parts, base=swapped)]
        page = self.scored(tab, me, [swapped, *(me.finish(job)["output"]["ref"] for job in merges), *parts], [data],
                           limit=None)
        for deleted in False, True:
            if deleted:
                me.delete(f"/api/jobs/{swap}").ok()
                page.reload()
            remarks = 3 * [" chosen on this data"] + 2 * [""]
            expect(page.locator(".scores td")).to_have_text([re.compile(rf"^[01]\.\d\d\d{r}$") for r in remarks])
            expect(page.locator("td", has=page.locator(".best")).filter(has_text="chosen")).to_have_count(0)
            expect(page.locator(".best")).not_to_have_count(0)
            rows = csv.DictReader(io.StringIO(self.copied(tab, "CSV")))
            assert [row["layers_chosen_on_this_data"] for row in rows] == 3 * ["true"] + 2 * ["false"]

    def test_copied_stays_for_two_seconds(self, tab, me):
        """While something ran, the page was drawn again every other second, and that word was gone with it. And when a button
        before it had left, the one with that word went on with the name of the other. So did one that was pressed twice."""
        tab.page.clock.install()
        page = self.scored(tab, me, ["server://vuln_hf"])
        pick(page, "Add a model", "clone_a")
        page.clock.pause_at(page.evaluate("Date.now()") + 1000)
        actions = page.locator(".table-actions").get_by_role("button")
        for others in "running elsewhere", "done":
            for _ in range(2):
                actions.nth(1).click()
                page.clock.run_for(1200)
                expect(actions).to_have_text(["Run 1 evaluation", "Copied", "Copy as LaTeX"])
            if others == "done":
                me.finish(me.start("evaluate", model="server://clone_a", dataset_ref="bundled://bigclonebench", limit=8))
            with page.expect_response("**/api/jobs"):
                page.evaluate("window.dispatchEvent(new Event('focus'))")
            expect(actions).to_have_count(3 if others != "done" else 2)
            page.wait_for_timeout(300)
            expect(actions.nth(1)).to_have_text("Copied")
            page.clock.run_for(900)
        expect(actions).to_have_text(["Copy as CSV", "Copy as LaTeX"])

    def test_the_class_of_the_f1_has_a_name(self, tab, me):
        change_scores(tab.page, lambda facts: facts.update(positive_class={"label": 1, "name": "vulnerable"}))
        page = self.scored(tab, me, ["server://vuln_hf"])
        expect(page.get_by_role("columnheader").nth(1)).to_contain_text("F1 of class 1 (vulnerable)")
        assert next(csv.DictReader(io.StringIO(self.copied(tab, "CSV"))))["f1_of"] == "class 1 (vulnerable)"
        page.locator("a.score").click()
        expect(page.locator(".scoreline dt").first).to_have_text("F1 (vulnerable)")
        expect(page.locator(".record")).to_contain_text("F1, precision and recall describe class 1 (vulnerable).")

    def test_long_names_of_classes(self, tab, me, tiny):
        """They pushed the scores of each class out of sight and made the page with all scores wider than a phone, and
        lines ended inside a word. Whoever moves the matrix to its last column still sees which row is which."""
        name = "CWE119_Improper_Restriction_of_Operations_within_the_Bounds_of_a_Memory_Buffer_" + 60 * "x"
        data = me.add_dataset(with_class_names(tiny / "single.csv", {0: "no_weakness", 1: name}), label="functions")
        average = ["server://commit_hf", me.add_model(tiny / "wide" / "commit_hf", "mine")]  # both know three classes
        page = self.scored(tab, me, [*average, "server://vuln_hf"], [data], limit=None)
        one, three = (page.locator("a.score").nth(row).get_attribute("href") for row in (2, 0))
        each = "[aria-label='Scores per class']"
        for place, fits in (("#/evaluate", ".scores td"), (one, ".scoreline"), (three, each)):
            tab.go(place[2:])
            expect(page.locator(fits).first).to_be_visible()
            for width in (1024, 600, 390):
                page.set_viewport_size({"width": width, "height": 1600})
                for box in page.locator(f"html, {fits}").all():
                    assert box.evaluate("(box) => box.scrollWidth - box.clientWidth") <= 0, (place, width, box)
                broken = page.locator("body").evaluate(WORDS_ON_TWO_LINES)
                assert set("".join(broken)) == {"x"}, (place, width, broken)
        expect(page.get_by_role("columnheader", name="Precision")).to_have_css("text-align", "right")  # as its numbers
        page.set_viewport_size({"width": 320, "height": 1600})
        matrix = page.get_by_role("region", name="Confusion matrix")
        expect(matrix.get_by_role("cell").last).not_to_be_in_viewport(ratio=0.99)
        classes, truth = (page.locator(f".{table} tbody th").last.bounding_box()["width"]
                          for table in ("classes", "confusion"))
        assert classes >= 80 and truth <= 120, "room for the names, and for the numbers next to them"
        matrix.evaluate("box => { box.scrollLeft = box.scrollWidth; }")
        expect(matrix.get_by_role("cell").last).to_be_in_viewport(ratio=0.99)
        expect(matrix.get_by_role("rowheader").last).to_be_in_viewport(ratio=0.99)

    def test_a_score_says_that_there_are_notes(self, tab, me):
        data = me.add_dataset(b"code,label\nint a;,0\nint b;,1\n")
        page = self.scored(tab, me, ["server://vuln_hf"], [data], limit=None, task="clone_detection")    # but no pairs
        score = page.locator("a.score")
        expect(score).to_have_accessible_name(re.compile("^[01][.0-9]+, (one label for all, )?[12] notes?, "))
        score.click()
        note = page.locator(".record .note-warn", has_text="but the task clone_detection is about pairs")
        expect(note).to_be_visible()


class TestLentClassifiers(ScoreTable):
    """A merged encoder without a classifier can be scored with that of another model."""

    def test_lenders_with_equal_names_are_told_apart(self, tab, me, tiny):
        """Two rows, their buttons and what was copied from them said "base with the classifier of vuln_hf"."""
        other = me.add_model(tiny / "wide" / "vuln_hf_b", label="vuln_hf")
        rows = [{"ref": "server://base", "head": lender} for lender in ("server://vuln_hf", other)]
        table = {"data": ["bundled://bigclonebench"], "limit": 8, "models": rows}
        for job in [me.start("evaluate", model=row["ref"], head_from=row["head"], dataset_ref=table["data"][0],
                             limit=8, max_length=512) for row in rows]:
            me.finish(job)
        tab.remember("mergese.table", table)
        page = tab.open("evaluate")
        lenders = ["vuln_hf", f"vuln_hf, upload {other.rpartition('/')[2]}"]
        names = [f"base with the classifier of {lender}" for lender in lenders]
        for name in names:
            expect(page.get_by_role("button", name=f"Remove {name} from the table")).to_be_visible()
            expect(self.score_of(page, name)).to_be_visible()
        choices = page.locator(".borrow select")
        assert choices.evaluate_all("all => all.map((s) => s.selectedOptions[0].text)") == lenders
        assert [row["classifier_from"] for row in csv.DictReader(io.StringIO(self.copied(tab, "CSV")))] == lenders
        latex = self.copied(tab, "LaTeX").replace("\\_", "_")
        assert all(f"\n{name} & " in latex for name in names), latex

    def test_names_from_hugging_face_as_programs_write_them(self, tab, me, server, tiny):
        """The page called them "a removed file": those with hf:// in front, and those of the oldest models, without an
        owner."""
        for name in ("lab--encoder", "roberta-base"):
            shutil.copytree(tiny / "wide" / "base", server.home / "hf" / "hub" / f"models--{name}" / "snapshots" / "1")
        job = me.start("inspect", models=["hf://lab/encoder", "roberta-base"])
        me.finish(job)
        page = tab.open(f"results/{job}")
        expect(page.get_by_role("rowheader")).to_have_text(["lab/encoder", "roberta-base"])

    def test_models_typed_by_their_name_lend_their_classifier(self, tab, me, server, tiny):
        """The library knows nothing about them. So the two sources of a merge were not offered for the result, although
        they stood in the same table, and an encoder had no choice at all."""
        hub = server.home / "hf" / "hub"
        for name, folder in (("detector", "vuln_hf"), ("commits", "commit_hf"), ("encoder", "base")):
            shutil.copytree(tiny / "wide" / folder, hub / f"models--own--{name}" / "snapshots" / "1")
        merge = me.start("merge", models=["own/detector", "own/commits"], base="server://base")
        merged = me.finish(merge)["title"]
        me.add_dataset((tiny / "single.csv").read_bytes(), label="functions")

        def with_downloads(route):                                                  # so that the field takes a name
            answer = route.fetch()
            route.fulfill(response=answer, json={**answer.json(), "features": {"hub_models": True}})
        tab.page.route("**/api/v1/config", with_downloads)
        page = tab.open(f"results/{merge}")
        expect(page.locator(".record")).to_contain_text("To score it, the classifier of own/detector is borrowed.")
        page.get_by_role("button", name="Evaluate next to its source models").click()
        pick(page, "Add test data", "functions")
        lender = page.get_by_role("combobox", name=f"Classifier from, for {merged}")
        expect(lender).to_have_value("own/detector")
        expect(lender.locator("optgroup").first.locator("option")).to_have_text(["own/detector", "own/commits"])

        box = page.get_by_role("combobox", name="Add a model")
        box.fill("own/encoder")
        box.press("Enter")
        choices = page.locator(".borrow")
        expect(choices).to_have_count(1)                            # nobody knows yet that this one has no classifier
        page.get_by_role("button", name="Run own/encoder on functions").click()
        expect(page.locator(".problems")).to_contain_text("choose it under “Classifier from”.", timeout=JOB_DONE)
        expect(choices).to_have_count(2)
        expect(lender.locator("optgroup").first.locator("option")).to_have_text(["own/detector", "own/commits"])
        choices.last.get_by_role("combobox").select_option("own/detector")
        expect(page.locator(".problems")).to_have_count(0)
        page.get_by_role("row").last.get_by_role("button", name=re.compile("^Run")).click()
        page.locator("a.score").click(timeout=JOB_DONE)
        expect(page.locator(".record")).to_contain_text("Scored with the classifier of own/detector.")

    def test_who_can_lend_a_classifier(self, tab):
        """First the models that stand in the table with a classifier of their own, each of them once for a model."""
        gone = "upload://0123456789abcdef"
        tab.remember("mergese.table", {"data": ["bundled://bigclonebench"], "models": [
            {"ref": gone}, {"ref": "server://base", "head": gone}, {"ref": "server://vuln_hf"},
            {"ref": "server://vuln_hf_b", "head": "server://clone_a"}]})
        page = tab.open("evaluate")
        choice = page.get_by_role("combobox", name="Classifier from, for base")
        another = page.get_by_role("button", name=re.compile("^Add another classifier"))
        lenders = ["vuln_hf", "clone_a", "commit_hf", "vuln_hf_b"]
        expect(choice.locator("option")).to_have_text(["Choose", *lenders, "a removed file"])
        for lender in lenders:
            another.click()                                         # not for vuln_hf_b: its other row needs no lender
            expect(another).to_have_count(0)                        # one row that waits for a classifier is enough
            expect(choice.first.locator("option").first).not_to_have_text("Choose")
            choice.last.select_option(label=lender)
        expect(another).to_have_count(0)                            # nobody else has one

    def test_a_classifier_for_other_tasks(self, tab, me, tiny, tmp_path):
        """The library only sees that there is one. The evaluation, which cannot use it, sent people to a choice that was
        not there. And one from a detector would make no sense for this model."""
        kind = ["RobertaForTokenClassification"]
        me.add_model(with_config(tiny / "wide" / "vuln_hf", tmp_path / "tagger", architectures=kind))
        page = tab.open("evaluate")
        pick(page, "Add a model", "tagger")
        pick(page, "Add test data", "BigCloneBench (sample)")
        page.get_by_role("button", name="Run 1 evaluation").click()
        expect(page.locator(".problems li")).to_have_text(
            "tagger on BigCloneBench (sample): tagger has no trained classifier that MergeSE can use: it was trained for "
            "another kind of task than classifying code.", timeout=JOB_DONE)
        expect(page.get_by_role("combobox", name="Classifier from")).to_have_count(0)

    def test_what_was_deleted_cannot_be_run(self, tab, me, tiny):
        """The page offered to run an evaluation with a classifier that it knew to be gone."""
        gone, here = "upload://0123456789abcdef", "bundled://bigclonebench"
        models = [{"ref": gone, "head": None}, {"ref": "server://base", "head": gone}, {"ref": "server://vuln_hf"}]
        tab.remember("mergese.table", {"data": [here, "dataset://0123456789abcdef"], "models": models})
        page = tab.open("evaluate")
        expect(page.get_by_role("cell")).to_have_text(["Removed", "Removed", "Removed", "Removed", "Run", "Removed"])
        expect(page.get_by_role("button", name="Run 1 evaluation")).to_be_visible()
        expect(page.locator(".problems")).to_contain_text("This classifier is no longer on the server.")
        page.get_by_role("combobox", name="Classifier from, for base").select_option("server://clone_a")
        expect(page.get_by_role("cell")).to_have_text(["Removed", "Removed", "Run", "Removed", "Run", "Removed"])

        own = me.add_model(tiny / "wide" / "vuln_hf", label="mine")                 # nor does a merge borrow from it
        merge = me.start("merge", models=[own, "server://commit_hf"], base="server://base")
        me.finish(merge)
        me.delete(own.replace("upload://", "/api/uploads/")).ok()
        page = tab.open(f"results/{merge}")
        expect(page.locator(".record")).to_contain_text("the classifier of commit_hf is borrowed.")

    def test_a_result_is_drawn_when_its_details_are_there(self, tab, me):
        """Half of it came first. Whoever was quick got a table in which the merged model had no classifier, although the page
        said a moment later which one it borrows, and what somebody had opened was closed again."""
        merge = me.start("merge", models=["server://vuln_hf", "server://commit_hf"], base="server://base")
        merged = me.finish(merge)["title"]
        page = tab.page
        rest, details = hold(page, f"**/api/jobs/{merge}?*", "GET"), hold(page, "**/result", "GET")
        tab.open(f"results/{merge}")
        expect(page.locator(".record")).to_contain_text("Loading the details")
        wait_for(page, lambda: rest and details, "the details are asked for together with the job")
        rest[0].continue_()
        page.wait_for_timeout(300)
        assert page.locator(".record").get_by_role("button").all_inner_texts() == []
        details[0].continue_()
        page.get_by_role("button", name="Evaluate next to its source models").click()
        pick(page, "Add test data", "BigCloneBench (sample)")
        expect(page.get_by_role("combobox", name=f"Classifier from, for {merged}")).to_have_value("server://vuln_hf")

    def test_a_job_that_ends_while_somebody_looks_at_it(self, tab, me):
        """What it was made from stays until the details are there. In between, there is no page with nothing on it."""
        page, runs = tab.page, [True]
        job = me.start("evaluate", model="server://vuln_hf", dataset_ref="bundled://bigclonebench", limit=8)
        me.finish(job)

        def running(route):
            reply = route.fetch()
            answer = reply.json()
            for it in answer.get("jobs", [answer]):
                if runs and it["id"] == job:
                    it.update(status="running", has_result=False, finished_at=None)
            route.fulfill(response=reply, json=answer)
        page.route(re.compile(f"/api/jobs(/{job}[?].*)?$"), running)
        details = hold(page, "**/result", "GET")
        tab.open(f"results/{job}")
        record = page.locator(".record")
        expect(record.get_by_role("button", name="Cancel")).to_be_visible()
        expect(record.get_by_text("Test data", exact=True)).to_be_visible()
        runs.clear()
        wait_for(page, lambda: details, "the page asks for the details")
        page.wait_for_timeout(300)
        expect(record.get_by_role("button", name="Cancel")).to_have_count(0)
        expect(record.get_by_text("Test data", exact=True)).to_be_visible()
        details[0].continue_()
        expect(record.get_by_role("heading", name="Confusion matrix")).to_be_visible()
        page.unroute_all(behavior="wait")

    def test_what_is_open_in_a_result_stays_open(self, tab, me):
        """The page is drawn again when the merge that a model came from is deleted."""
        merge = me.start("merge", models=["server://vuln_hf", "server://vuln_hf_b"], base="server://base", name="soon gone")
        me.finish(merge)
        job = me.start("evaluate", model=f"job://{merge}/merged", dataset_ref="bundled://bigclonebench", limit=8)
        me.finish(job)
        page = tab.open(f"results/{job}")
        origin = page.get_by_text("The model comes from the merge soon gone.")
        expect(origin).to_be_visible()
        page.get_by_text("Run this on your own computer").click()
        command = page.get_by_label("Command", exact=True)
        expect(command).to_be_visible()
        me.delete(f"/api/jobs/{merge}").ok()
        page.evaluate("window.dispatchEvent(new Event('focus'))")
        expect(origin).to_have_count(0)
        expect(command).to_be_visible()

    def test_a_merged_encoder_with_the_classifier_of_each_original(self, tab, me, tiny):
        """As in docs/CLI.md. A model had one row and one choice, so the second classifier took the place of the first,
        and the first score was gone from the table and from everything that was copied. Then it had two rows, and they
        looked the same on a phone, which cuts the choices off."""
        merge = me.start("merge", models=["server://vuln_hf", "server://commit_hf"], base="server://base")
        merged = me.finish(merge)["title"]
        me.add_dataset((tiny / "single.csv").read_bytes(), label="functions")
        page = tab.open(f"results/{merge}")
        page.get_by_role("button", name="Evaluate next to its source models").click()
        pick(page, "Add test data", "functions")
        choice = page.get_by_role("combobox", name=f"Classifier from, for {merged}")
        heads = page.get_by_role("rowheader")
        names = [f"{merged} with the classifier of {lender}" for lender in ("vuln_hf", "commit_hf")]
        expect(heads.first.locator(".help")).to_have_text("no classifier")
        page.get_by_role("button", name=f"Run {names[0]} on functions").click()
        page.get_by_role("button", name=f"Add another classifier for {merged}").click()
        expect(choice).to_have_count(2)
        expect(choice.nth(1)).to_be_focused()
        assert "vuln_hf" not in choice.nth(1).locator("option").all_inner_texts()               # it has a row already
        choice.nth(1).select_option("server://commit_hf")
        page.get_by_role("button", name=f"Run {names[1]} on functions").click()
        expect(page.locator("a.score")).to_have_count(2, timeout=JOB_DONE)
        assert [" ".join(text.splitlines()[:2]) for text in heads.all_inner_texts()] == \
            [*names, "vuln_hf 2 classes", "commit_hf 3 classes"]
        rows = list(csv.DictReader(io.StringIO(self.copied(tab, "CSV"))))
        assert [(row["model"], row["classifier_from"]) for row in rows] == [(merged, "vuln_hf"), (merged, "commit_hf")]
        table = self.copied(tab, "LaTeX").replace("\\_", "_")
        assert all(f"\n{name} & " in table for name in names), table
        wait_for(page, lambda: "with the classifier of commit_hf finished: " in "".join(tab.said()), "it is said, too")

        self.score_of(page, names[1]).click()
        expect(page.locator(".job-meta")).to_have_text([re.compile(f"^{words}, ") for words in (
            "Evaluation with the classifier of commit_hf", "Evaluation with the classifier of vuln_hf", "Merge")])
        page.get_by_role("button", name="Compare with other models").click()                    # and back again
        expect(heads).to_have_count(4)
        for name in (merged, merged, "vuln_hf", "vuln_hf"):         # only an encoder gets another row, one at a time
            pick(page, "Add a model", name)
        expect(heads).to_have_count(5)
        page.get_by_role("button", name=f"Remove {names[1]} from the table").click()
        expect(page.locator("a.score")).to_have_count(1)
        expect(choice.nth(1)).to_have_value("")
        page.go_back()
        page.get_by_role("button", name="Compare with other models").click()    # the open row takes this classifier
        expect(heads).to_have_count(4)
        expect(page.locator("a.score")).to_have_count(2)

    def test_what_became_of_the_classifiers_is_said_once(self, tab, me, tiny, tmp_path):
        """A warning, a line below the buttons and a row further down said it, and two of them said why. What is as it
        should be stands only among the settings."""
        apart = "because vuln_hf has 2 classes and commit_hf has 3 classes."
        borrow = "To score it, the classifier of vuln_hf is borrowed."
        below, among = ".row + .help", "dl.facts"
        swap = {"method": "architecture", "eval_data": "bundled://bigclonebench", "eval_limit": 8}
        said = {
            me.start("merge", models=["server://vuln_hf", f"server://{second}"], base=f"server://{base}",
                     **more): (place, words)
            for second, base, more, place, words in (
                ("commit_hf", "base", {}, below, f"Only the encoder was merged, {apart} {borrow}"),
                ("vuln_hf_b", "base", {"encoder_only": True}, below,
                 f"Only the encoder was merged, because you asked for the encoder only. {borrow}"),
                ("commit_hf", "vuln_hf_b", {}, below,
                 f"The classifiers were not merged, {apart} The merged model keeps the classifier of its base "
                 "(2 classes)."),
                ("vuln_hf_b", "base", {}, among,
                 "The classifiers were merged, too: all models have the same kind (2 classes)."),
                ("vuln_hf_b", "vuln_hf", swap, among,
                 "A layer swap keeps the classifier of the model that it starts from (2 classes)."))}
        encoders = me.start("merge", models=me.add_models(tiny / "wide", "base", "base"), base="server://base")
        said[encoders] = below, (
            "Only the encoder was merged, because base has no trained classifier that MergeSE can use (it is an "
            "encoder without a classifier). To score it, borrow the classifier of another model on the Evaluate page.")
        renamed = models.rewrite(tiny / "wide" / "vuln_hf", tmp_path / "renamed",
                                 lambda weights: {name.replace("classifier.", "clf."): t for name, t in weights.items()})
        said[me.start("merge", models=[me.add_model(renamed), "server://vuln_hf"], base="server://base")] = below, (
            "Only the encoder was merged, because renamed has no trained classifier that MergeSE can use (it has a "
            "classifier like that of RobertaForSequenceClassification, but called clf.*, which MergeSE can use if you "
            f"rename it to classifier.*, and only if your training script runs it in the same way). {borrow}")
        for job, (place, words) in said.items():
            me.finish(job)
            record = tab.open(f"results/{job}").locator(".record")
            expect(record.locator(place)).to_contain_text(words)
            rest = record.inner_text().replace(words, "", 1)
            assert not re.search("because|classifier|`", rest), rest        # the engine puts code between backticks
        record.get_by_text("tensors left out").click()
        expect(record.locator("li", has_text="clf.dense.bias")).to_contain_text("but called clf.*, which MergeSE can use")


# ---- for everyone ------------------------------------------------------------------------------------

class TestEveryone:
    @pytest.fixture(scope="class")
    @classmethod
    def places(cls, server, tiny):
        """The views and a result of every kind, with models, test data and classes whose name no line can break, and
        what the browser remembers of them."""
        me, name = visitor(server), "Avulnerabilitydetectorthatsomebodynamedwithoutanyspaceorhyphenorunderscoreatall"
        models = [me.add_model(tiny / "wide" / folder, name) for folder in ("vuln_hf", "vuln_hf_b")]
        data = me.add_dataset(with_class_names(tiny / "single.csv", {0: f"no{name}", 1: name}), label=name)
        many = "".join(f"int a;,{n},{name}{n}\n" for n in range(12))
        me.add_dataset(f"code,label,label_name\n{many}".encode(), label=name)
        merge = me.start("merge", models=models, base="server://base", name=name)
        merged = me.finish(merge)["output"]["ref"]
        jobs = [merge, me.start("evaluate", model=merged, dataset_ref=data, max_length=512),
                me.start("inspect", models=models, base="server://base"),
                me.start("export", model=merged, format="huggingface")]
        for job in jobs:
            me.finish(job)
        return [*VIEWS, *(f"results/{job}" for job in jobs)], {
            "mergese.draft": {"models": [{"ref": ref, "weight": 1} for ref in models], "base": "server://base",
                              "name": name},
            "mergese.table": {"data": [data], "models": [
                *({"ref": ref} for ref in (merged, *models)), {"ref": "server://base", "head": models[0]}]}}

    @pytest.mark.parametrize("width", [320, 390, 768, 1280])
    def test_nothing_sticks_out_of_the_screen(self, new_tab, places, width):
        """Also not what opens on a click, such as the command, which is one long line. And nobody has to aim at a cross
        that a long name leaves no room for."""
        views, remembered = places
        tab = new_tab(viewport={"width": width, "height": 800})
        change_scores(tab.page, lambda facts: facts.update(positive_class={"label": 1, "name": 60 * "x"}))
        for name, value in remembered.items():
            tab.remember(name, value)
        page, wide, small = tab.page, {}, {}

        def measure(what):
            page.evaluate("document.querySelectorAll('details').forEach((part) => { part.open = true; })")
            page.wait_for_timeout(200)
            by = page.evaluate("document.scrollingElement.scrollWidth - document.documentElement.clientWidth")
            wide[what] = max(by, wide.get(what, 0))
            targets = page.locator(".icon-btn, .items .link, .items summary, .borrow .link")
            small[what] = targets.evaluate_all("""(all) => all.map((e) => e.getBoundingClientRect())
                .filter((r) => r.width && Math.min(r.width, r.height) < 24).length""")
        for view in views:
            tab.arrive(view)
            expect(page.get_by_role("heading", level=1)).to_be_visible()             # one, and not two
            measure(view)
            for field in page.locator("main [role=combobox]").all():                 # the list is wider than the field
                field.click()
                expect(field).to_have_attribute("aria-expanded", "true")
                measure(f"{view}, the list of a field")
                page.keyboard.press("Escape")
            if view == "merge":             # the lines take more room with every model, and push the fields to the right
                for n in range(3, 9):
                    page.get_by_role("button", name="Add a model", exact=True).click()
                    field = page.get_by_role("combobox", name=f"Model {n}", exact=True)
                    field.click()
                    expect(field).to_have_attribute("aria-expanded", "true")
                    measure(f"the list of model {n}")
                    page.keyboard.press("Escape")
            if view == "evaluate":
                page.locator("a.score").click(trial=True, timeout=5000)        # the name next to it does not cover it
                page.locator("thead").get_by_role("button", name="Remove").click()
                measure("evaluate, without test data")
        assert max(wide.values()) <= 0, f"pixels too wide on a screen of {width}: {wide}"
        assert not any(small.values()), f"targets of less than 24 pixels on a screen of {width}: {small}"

    def test_large_enough_for_a_finger(self, new_tab, places):
        """On a touch screen, what people press all the time is at least 44 pixels high."""
        views, remembered = places
        tab = new_tab(viewport={"width": 390, "height": 800}, has_touch=True)
        for name, value in remembered.items():
            tab.remember(name, value)
        low = {}
        for view in views:
            page = tab.arrive(view)
            targets = page.locator(".btn, .icon-btn, .choices label, select, .items :is(.link, summary)")
            low[view] = targets.evaluate_all("""(all) => all.filter((e) => e.checkVisibility()
                && e.getBoundingClientRect().height < 44).map((e) => e.textContent)""")
        assert not any(low.values()), low

    def test_a_finger_is_enough(self, new_tab, places, tiny, tmp_path):
        """On a touch screen, buttons and links are at least 24 pixels high, except links in the middle of a text."""
        views, remembered = places
        tab = new_tab(viewport={"width": 390, "height": 800}, has_touch=True)
        for name, value in remembered.items():
            tab.remember(name, value)
        page, low = tab.page, {}

        def measure(what):
            page.evaluate("document.querySelectorAll('details').forEach((part) => { part.open = true; })")
            page.wait_for_timeout(200)
            seen = page.locator(":is(main, dialog, .notice) :is(a, button, summary):visible").evaluate_all("""(all) => {
                const alone = (e) => e.innerText.trim() === e.parentElement.innerText.trim();
                return all.filter((e) => e.matches("button, summary, .help a") || alone(e))
                    .map((e) => [e.innerText || e.getAttribute("aria-label"), e.getClientRects()[0].height]);
            }""")
            assert seen, what
            low.update({(what, name): height for name, height in seen if height < 24})
        for view in views:
            if view != "help":
                tab.arrive(view)
                measure(view)
        window = choose_model(tab.open("library"), tiny / "wide" / "vuln_hf")
        measure("dialog")
        shutil.copy(tiny / "wide" / "vuln_hf" / "config.json", tmp_path)
        (tmp_path / "pytorch_model.bin").write_bytes(b"x")
        window.locator("input[webkitdirectory]").set_input_files(tmp_path)
        expect(window.get_by_role("link", name="How to convert it")).to_be_visible()
        measure("dialog with an error")
        assert not low

    @pytest.mark.parametrize("downloads", [False, True])
    def test_hints_in_empty_fields_are_not_cut_off(self, new_tab, downloads):
        tab = with_downloads(new_tab()) if downloads else new_tab()
        page, cut = tab.page, {}

        def measure(what, least):
            fields = page.locator("input[placeholder]:not([placeholder='']):placeholder-shown:visible")
            for width in (1280, 1021, 390, 360, 320):
                page.set_viewport_size({"width": width, "height": 900})
                hints = fields.evaluate_all("""async (fields) => {
                    await document.fonts.ready;
                    const pen = document.createElement("canvas").getContext("2d");
                    const edges = ["paddingLeft", "paddingRight", "borderLeftWidth", "borderRightWidth"];
                    return fields.map((field) => {
                        const box = getComputedStyle(field), hint = getComputedStyle(field, "::placeholder");
                        const around = edges.reduce((sum, edge) => sum + parseFloat(box[edge]), 0);
                        pen.font = `${hint.fontWeight} ${hint.fontSize} ${hint.fontFamily}`;
                        return [field.placeholder, pen.measureText(field.placeholder).width,
                            field.getBoundingClientRect().width - around];
                    });
                }""")
                assert len(hints) >= least, hints
                cut.update({(what, width, hint): f"{needs:.0f} > {room:.0f}"
                            for hint, needs, room in hints if needs > room})
        tab.arrive()                                                        # downloads are possible, or not
        measure("merge", 4)
        page.get_by_role("radio", name="Layer swap").check()
        measure("layer swap", 4)
        tab.go("evaluate")
        measure("evaluate", 2)
        tab.go("library")
        page.get_by_role("button", name="Add test data").click()
        measure("dialog for test data", 2 * downloads)
        assert not cut

    @pytest.mark.parametrize("width, height", [(1366, 660), (320, 900)])
    def test_a_list_says_that_a_name_can_be_typed(self, new_tab, width, height):
        """The hint in the empty field became too short to say so, and nothing else on the page did."""
        how = "Or type a Hugging Face name, like microsoft/codebert-base."
        page = with_downloads(new_tab(viewport={"width": width, "height": height})).open()
        model, said = page.get_by_role("combobox", name="Model 1"), page.get_by_text(how).locator("visible=true")
        expect(model).to_have_attribute("placeholder", "Pick or type")
        expect(said).to_have_count(0)
        model.click()
        expect(said).to_be_in_viewport(ratio=0.99)                          # below a list that can be scrolled,
        model.press("ArrowUp")
        last = page.get_by_role("option", name="Upload a model")
        expect(last).to_be_in_viewport(ratio=0.99)                          # and it covers nothing there
        assert last.bounding_box()["y"] + last.bounding_box()["height"] <= said.bounding_box()["y"]
        model.press_sequentially("nothing")
        expect(page.locator(".pick-empty:visible")).to_have_text("Nothing here matches.")
        expect(said).to_be_in_viewport(ratio=0.99)
        expect(model).to_have_accessible_description(how)
        expect(page.get_by_role("combobox", name="Base model")).to_have_accessible_description(
            f"The model that yours were fine-tuned from. {how}")

    def test_the_help_is_about_this_server(self, new_tab):
        page = new_tab().open("help/privacy")
        limits = page.locator("#limits-text")
        expect(limits).to_contain_text("Everybody who can open this page sees all uploads and results.")
        expect(limits).not_to_contain_text(re.compile("visitor|key", re.I))
        expect(limits).to_contain_text("Uploads and results are deleted after 48 hours.")
        hub = "A public model on Hugging Face needs no upload."
        expect(page.get_by_text(hub)).to_be_hidden()                       # this server does not download anything,
        expect(page.locator("#rows-text")).to_be_empty()                   # so nobody has to know how much it would read
        expect(with_downloads(new_tab()).open("help/files").get_by_text(hub)).to_be_visible()

    def test_a_server_that_deletes_nothing_by_itself(self, new_tab):
        tab = with_settings(new_tab(), limits={"retention_hours": None})
        page = tab.open("help/privacy")
        expect(page.locator("#limits-text")).to_contain_text("Uploads and results stay on this server until you delete them.")
        tab.go("library")
        expect(page.get_by_text(re.compile("^Models and test data you can use here.$"))).to_be_visible()
        tab.allow("status of 404")
        tab.go("results/0123456789ab")
        expect(page.get_by_text("It was deleted.", exact=True)).to_be_visible()

    @pytest.mark.parametrize("width", [390, 1280])
    def test_long_names_stay_inside(self, new_tab, server, tiny, tmp_path, families, width):
        """People name a model after everything that they tried, and in a_b_c no browser breaks a line by itself."""
        tab = new_tab(viewport={"width": width, "height": 900})
        tab.allow("status of 400")
        name = "graphcodebert_clone_detection_bigclonebench_seed_42_epoch_3_lr_2e_5_warmup_0_1xx"
        as_visitor(server, tab).add_model(tiny / "wide" / "base", label=name)
        folder = shutil.copytree(tiny / "wide" / "vuln_hf", tmp_path / name)
        (folder / "events.out.tfevents.1697031234.deeplearning01.12345.0").write_bytes(b"x")
        page, found = tab.open(), []

        def check(what):
            found.extend(f"{what}: {wide}" for wide in page.evaluate("""() =>
                [document.scrollingElement, ...document.querySelectorAll("dialog[open], .note, .field-error, .chip")]
                  .filter((e) => e.scrollWidth > e.clientWidth + 1).map((e) => `${e.className || e.nodeName} ${e.scrollWidth}/${e.clientWidth}`)"""))
            for note in page.locator(".note").all():                        # a line ends where a part of the name does
                found.extend(f"{what}: {word} on two lines" for word in note.evaluate(WORDS_ON_TWO_LINES))
        pick(page, "Model 1", "one_a")
        pick(page, "Model 2", "one_b")
        pick(page, "Base model", name)
        check("a warning")
        page.get_by_role("button", name="Change this").first.click()
        page.get_by_role("combobox", name="Model 1 was fine-tuned from").fill(f"{name}_no")
        page.keyboard.press("Enter")
        expect(page.locator(".field-error")).to_contain_text(f"No model here is called {name}_no.")
        check("an error at a field")
        on_its_way = hold(page, "**/api/uploads", "POST")
        window = choose_model(page, folder)
        check("the files that were chosen")
        for i in range(2):
            window.get_by_role("button", name="Upload", exact=True).click()
            expect(window).to_contain_text(f"Uploading {name}")
            check("an upload")
            wait_for(page, lambda count=i: len(on_its_way) > count, "the upload starts")
            if i == 0:
                on_its_way[0].fulfill(status=400, json={"error": f"{name} cannot be read.", "hint": f"Is {name}/config.json whole?"})
                expect(window.get_by_role("alert")).to_be_visible()
                check("an error in a dialog")
                window.locator("input[webkitdirectory]").set_input_files(folder)
        on_its_way[1].continue_()
        expect(page.locator("#notices")).to_contain_text("is in your library")
        check("a message")
        tab.go("library")
        page.get_by_role("button", name="Add test data").click()
        page.locator("dialog input[type=file]").set_input_files({"name": f"{name}.csv", "mimeType": "text/csv", "buffer": b"code,label\n"})
        check("test data")
        page.keyboard.press("Escape")
        tab.go("evaluate")
        pick(page, "Add a model", name)
        check("a chosen model")
        assert not found, "\n".join(found)

    def test_the_contents_of_the_help_do_not_run_into_each_other(self, new_tab):
        """On a narrow screen: "Reading the scoresCommand line"."""
        page = new_tab(viewport={"width": 320, "height": 800}).open("help")
        gaps = page.get_by_role("navigation", name="On this page").evaluate("""(nav) => {
            const texts = [...nav.querySelectorAll("a")].map((a) => {
                const text = document.createRange();
                text.selectNodeContents(a);
                return text.getBoundingClientRect();
            });
            return texts.flatMap((a) => texts.filter((b) => b.left > a.left && b.top < a.bottom && a.top < b.bottom)
                .map((b) => b.left - a.right));
        }""")
        assert len(gaps) == 5 and min(gaps) >= 16

    def test_copying_from_a_server_without_https(self, new_tab):
        """A browser has its clipboard function only for secure pages, so not for http://lab-server:8765. Without it,
        WebKit left out the indentation, and Python code could not be run."""
        tab = new_tab()
        tab.context.add_init_script(NO_CLIPBOARD_FUNCTION)
        page = tab.open("help")
        page.get_by_role("button", name="Copy", exact=True).first.focus()
        page.keyboard.press("Enter")
        expect(page.get_by_role("button", name="Copied")).to_be_focused()
        code = page.locator("pre[data-copy]").first.text_content()
        assert "\n    " in code and tab.pasted() == code

    def test_when_the_browser_refuses_to_copy(self, new_tab):
        """Then the page shows the text, and selects it, so that the keys it names do copy it."""
        tab = new_tab()
        tab.context.add_init_script(NO_CLIPBOARD_FUNCTION + "document.execCommand = () => false;")
        page = tab.open("help")
        copy = page.get_by_role("button", name="Copy", exact=True).first
        copy.focus()
        page.keyboard.press("Enter")
        window = page.get_by_role("dialog", name="Copy this text")
        expect(window).to_contain_text("press Ctrl+C, or Cmd+C on a Mac")
        page.keyboard.press("ControlOrMeta+C")
        page.keyboard.press("Escape")
        expect(page.locator("dialog")).to_have_count(0)     # not `window`: that is over before the focus goes back
        expect(copy).to_be_focused()
        assert tab.pasted() == page.locator("pre[data-copy]").first.text_content()

        # The browser gives the focus back by itself. The page did it once more, and took it from whoever had moved on.
        copy.press("Enter")
        expect(window).to_be_visible()
        page.evaluate("() => { document.querySelector('dialog').close(); document.querySelector('.brand').focus(); }")
        expect(page.locator("dialog")).to_have_count(0)
        expect(page.locator(".brand")).to_be_focused()

    @pytest.mark.parametrize("width", [360, 900, 1280])
    def test_no_button_lies_on_the_text_it_copies(self, new_tab, width):
        page = new_tab(viewport={"width": width, "height": 800}).open("help")
        expect(page.locator(".code:visible")).not_to_have_count(0)
        covered = page.locator(".code:visible").evaluate_all("""all => all.filter((code) => {
            const text = code.querySelector("pre").getBoundingClientRect(), button = code.querySelector("button").getBoundingClientRect();
            return text.right > button.left && text.left < button.right && text.bottom > button.top && text.top < button.bottom;
        }).map((code) => code.textContent)""")
        assert covered == []

    @pytest.mark.parametrize("width", [320, 390, 500, 640, 1280])
    def test_examples_read_as_a_sentence_or_as_a_list(self, new_tab, width):
        """A button is one block for the browser: a line can break before the comma that follows it, and
        when its text takes two lines, the comma stands far from the last word."""
        tab = new_tab(viewport={"width": width, "height": 800})
        names = ["Merge two CodeBERT clone detectors", "Merge detectors that started from different models", "Swap layers and see", "Four", "Five"]
        tab.page.route("**/api/presets", lambda route: route.fulfill(json={"presets": [
            {"id": n, "kind": "merge", "title": n, "summary": n, "body": {"models": ["a/b", "c/d"], "base": "e/f"}} for n in names]}))
        page = tab.open("merge")
        for shown in (4, 5):        # with "2 more" at the end, then all of them
            expect(page.locator(".examples button")).to_have_count(shown)
            seen = page.locator(".examples").evaluate("""place => {
                const boxes = (node) => { const all = document.createRange(); all.selectNodeContents(node); return [...all.getClientRects()]; };
                const marks = [...place.querySelectorAll(".item .mark")].filter((m) => m.textContent && boxes(m).length);
                return {
                    marks: marks.length,
                    lost: marks.filter((m) => {
                        const [mark] = boxes(m), word = boxes(m.previousElementSibling).at(-1);
                        return Math.abs(mark.left - word.right) > 3 || mark.top > word.bottom || mark.bottom < word.top;
                    }).length,
                    lines: new Set([...place.querySelectorAll("button")].map((b) => Math.round(b.getBoundingClientRect().top))).size,
                };
            }""")
            assert seen["lost"] == 0, seen
            if width <= 480:
                assert (seen["marks"], seen["lines"]) == (0, shown), "a list: one under the other, without commas"
            else:
                assert seen["marks"] == shown - (shown == 4), seen
            if shown == 4:
                page.get_by_role("button", name="2 more").click()

    @pytest.mark.parametrize("scheme", ["light", "dark"])
    def test_accessibility_rules(self, new_tab, server, tiny, scheme):
        axe = pytest.importorskip("axe_playwright_python.sync_playwright", reason="needs: pip install axe-playwright-python")
        tab = new_tab(color_scheme=scheme, bypass_csp=True)
        me = as_visitor(server, tab)
        job = me.start("inspect", models=["server://vuln_hf", "server://vuln_hf_b"], base="server://base")
        me.finish(job)
        found = []

        def check(what):
            tab.page.wait_for_timeout(300)
            for v in axe.Axe().run(tab.page).response["violations"]:
                found.append(f"{what}: {v['help']} ({', '.join(str(n['target']) for n in v['nodes'][:3])})")
            for names in tab.page.evaluate(SEEN_AND_SPOKEN):    # who controls the page by voice says what they see
                seen, spoken = (" ".join(re.findall(r"\w+", name.lower())) for name in names)
                if seen not in spoken:
                    found.append(f"{what}: one sees {seen!r}, and the name is {spoken!r}")
        for view in (*VIEWS, f"results/{job}"):
            tab.arrive(view)
            check(view)
        job = me.start("evaluate", model="server://base", head_from="server://clone_a",
                       dataset_ref="bundled://bigclonebench", limit=60)
        me.finish(job)
        page = tab.open(f"results/{job}")
        expect(page.get_by_role("heading", name="Confusion matrix")).to_be_visible()
        check("score")
        page.get_by_role("button", name="Compare with other models").click()
        pick(page, "Add a model", "vuln_hf")
        expect(page.locator("a.score .help")).to_be_visible()
        check("table of scores")
        page = tab.open()
        page.get_by_role("button", name="Merge models").click()
        check("form with mistakes")
        page.get_by_role("combobox", name="Model 1").click()
        check("open list")
        page = tab.open("library")
        page.get_by_role("button", name="Add test data").click()
        check("dialog")
        page.locator("dialog input[type=file]").set_input_files(tiny / "single.csv")
        check("dialog with a file")
        page.locator("dialog").get_by_role("button", name="Upload", exact=True).click()
        expect(page.locator(".notice")).to_be_visible()
        check("message in the corner")
        tab.allow("Failed to load resource", "ERR_FAILED")
        page.route(re.compile("/api/(library|jobs)$"), lambda r: r.abort())
        page.reload()
        expect(page.locator("#banner")).to_contain_text("The server cannot be reached")
        check("server away")
        assert not found, "\n".join(found)

    def test_a_message_can_be_found_again(self, tab, tiny):
        """A screen reader reads it out once. Whoever wants to read it again or to use its link jumps to it."""
        page = tab.open("library")
        messages = page.get_by_role("region", name="Messages")
        expect(messages).to_have_count(0)                                   # an empty one would only be in the way
        page.get_by_role("button", name="Add test data").click()
        page.locator("dialog input[type=file]").set_input_files(tiny / "single.csv")
        page.locator("dialog").get_by_role("button", name="Upload", exact=True).click()
        expect(messages).to_contain_text("Added single")
        wait_for(page, tab.said, "the message is said")
        assert [messages.get_by_role("paragraph").inner_text()] == tab.said()
        announced = "e => e.closest('[aria-live], [role]') || e.querySelector('[aria-live], [role]')"
        assert not messages.evaluate(announced), "it would be said twice"
        messages.get_by_role("button", name="Dismiss").click()
        expect(messages).to_have_count(0)

    def test_a_message_waits_until_no_dialog_covers_it(self, tab, server):
        """There, nobody can use it, and a screen reader is silent. It left after 9 seconds all the same."""
        me, page, runs = visitor(server), tab.page, [True]
        job = me.start("merge", models=["server://vuln_hf", "server://vuln_hf_b"], base="server://base", name="in time")
        me.finish(job)

        def jobs(route):
            answer = route.fetch()
            told = answer.json()
            for one in told["jobs"]:
                if one["id"] == job and runs:
                    one["status"] = "running"
            route.fulfill(response=answer, json=told)
        page.route("**/api/jobs", jobs)
        page.clock.install()
        tab.open("library")
        wait_for(page, lambda: tab.count("GET", "jobs"), "the page knows that it runs")
        page.get_by_role("button", name="Add test data").click()
        expect(page.get_by_role("dialog")).to_be_visible()
        runs.clear()
        message = page.locator(".notice")
        expect(message).to_contain_text("Merge finished: in time")
        page.clock.run_for("00:20")
        assert tab.said() == []
        page.keyboard.press("Escape")
        for use in (message.hover, message.get_by_role("link", name="See the result").focus):
            use()                                                           # it also stays as long as somebody uses it
            page.clock.run_for("00:20")
            expect(message).to_be_visible()
            page.mouse.move(10, 10)
        assert tab.said() == ["Merge finished: in time"]
        elsewhere = page.get_by_role("button", name="Upload a model")
        elsewhere.focus()
        page.clock.run_for("00:03")
        expect(message).to_be_visible()
        page.clock.run_for("00:07")
        expect(message).to_have_count(0)
        expect(elsewhere).to_be_focused()                                   # it took the focus along when it left

    def test_a_screen_reader_says_how_evaluations_go(self, tab, server, tiny):
        page = tab.open("evaluate")
        for name in ("vuln_hf", "base", "vuln_hf_b"):
            pick(page, "Add a model", name)
        pick(page, "Add test data", "BigCloneBench (sample)")
        page.get_by_role("combobox", name="Classifier from, for base").select_option("server://clone_a")
        page.route("**/api/evaluate", lambda r: r.fulfill(status=400, json={"error": "This one is refused."})
                   if "clone_a" in r.request.post_data else r.fallback())
        tab.allow("status of 400")
        page.get_by_role("button", name="Run 3 evaluations").click()
        scores = page.locator("a.score")
        expect(scores).to_have_count(2, timeout=JOB_DONE)
        first, second = (text.splitlines()[0] for text in scores.all_inner_texts())
        borrowing = "base with the classifier of clone_a"
        def said():             # but not that there are scores with other settings: those are from other tests
            return sorted(text for text in tab.said() if "made with other settings" not in text)
        wait_for(page, lambda: len(said()) >= 4, "all of it is said")
        assert said() == ["Evaluation finished: vuln_hf on BigCloneBench (sample), F1 " + first,
                          "Evaluation finished: vuln_hf_b on BigCloneBench (sample), F1 " + second,
                          "Starting 3 evaluations",
                          f"{borrowing} on BigCloneBench (sample): This one is refused."]
        # a failure, seen on the page of the result
        me = visitor(server)
        data = me.add_dataset((tiny / "multi.csv").read_bytes(), label="Commits")
        tab.open(f"results/{me.start('evaluate', model='server://vuln_hf', dataset_ref=data)}")
        page.reload()
        expect(page.locator(".record").get_by_role("alert")).to_be_visible(timeout=JOB_DONE)
        wait_for(page, tab.said, "the failure is said")
        assert tab.said() == ["Evaluation failed: vuln_hf on Commits"]

    def test_a_screen_reader_says_whether_models_fit_together(self, tab):
        page = tab.open()
        pick(page, "Model 1", "vuln_hf")
        pick(page, "Model 2", "vuln_hf_b")
        pick(page, "Base model", "base")
        page.get_by_role("button", name="Check compatibility").click()
        wait_for(page, tab.said, "the end of the check is said", seconds=JOB_DONE / 1000)
        assert tab.said() == ["Compatibility check finished: These models fit together."]
        expect(page.locator(".verdict")).to_be_visible()

    def test_names_in_a_sentence_break_where_a_part_of_them_ends(self, tab):
        """In the narrow column next to the form, embeddings.weight became "embeddin" and "gs.weight"."""
        kinds = [f"embeddings.{kind}_embeddings.weight (its shape is [10, 48], the base has [1, 48])" for kind in ("position", "token_type", "word")]
        reason, checks = f"vuln_hf_b does not take part in the merge of {', '.join(kinds)}.", []

        def answer(route):
            checks.append(route.request.url.split("/")[-2])
            reply = route.fetch()
            result = {**reply.json()["result"], "verdict": "RISKY", "reasons": [reason], "warnings": [reason]}
            route.fulfill(response=reply, json={**reply.json(), "result": result})
        tab.page.route(re.compile("/api/jobs/[0-9a-f]+/result$"), answer)
        page = tab.open()
        pick(page, "Model 1", "vuln_hf")
        pick(page, "Model 2", "vuln_hf_b")
        pick(page, "Base model", "base")
        page.get_by_role("button", name="Check compatibility").click()
        expect(page.locator(".verdict")).to_contain_text(reason, timeout=JOB_DONE)
        for place in ("merge", f"results/{checks[0]}"):
            tab.go(place)
            expect(page.locator(".verdict")).to_contain_text(reason)
            for width in range(320, 1240, 40):
                page.set_viewport_size({"width": width, "height": 900})
                # Only in there: the list of results has long names from other tests, which cannot fit in a line.
                assert page.locator(".verdict").evaluate(WORDS_ON_TWO_LINES) == [], f"{place}, {width} pixels wide"

    def test_the_keyboard_can_skip_the_menu(self, tab):
        page = tab.open("library")
        expect(page.get_by_text("Models on this server")).to_be_visible()
        page.keyboard.press("Tab")
        skip = page.get_by_role("link", name="Skip to the content")
        expect(skip).to_be_focused()
        expect(skip).to_be_in_viewport(ratio=1)
        page.keyboard.press("Enter")
        expect(page.locator("main")).to_be_focused()
        assert page.url.endswith("#/library"), "it leads to a place in this page, and not to another one"
        page.keyboard.press("Tab")
        expect(page.get_by_role("button", name="Upload a model")).to_be_focused()

    def test_merge_form_with_the_keyboard_only(self, tab):
        page = tab.open()
        first = page.get_by_role("combobox", name="Model 1")
        first.focus()
        page.keyboard.type("vuln_hf_b")
        page.keyboard.press("ArrowDown")
        page.keyboard.press("Enter")
        expect(first).to_have_value("vuln_hf_b")
        page.keyboard.press("ArrowDown")
        expect(page.get_by_role("listbox", name="Model 1")).to_be_visible()
        page.keyboard.press("Escape")
        expect(page.get_by_role("listbox", name="Model 1")).to_be_hidden()
        page.keyboard.press("Tab")
        expect(page.get_by_role("button", name="Fine-tuned from a different base")).to_be_focused()
        page.keyboard.press("Tab")
        expect(page.get_by_label("Weight of model 1")).to_be_focused()

    def test_the_tab_key_leads_to_the_next_field(self, new_tab):
        """A browser stops at a list that can be scrolled. As the list closes then, the focus was nowhere, and the same
        happened when the field itself was gone, because it had got its answer."""
        page = with_downloads(new_tab(viewport={"width": 1280, "height": 460})).open()
        for field, name in (("Model 1", "clone_a"), ("Model 2", "commit_hf"), ("Base model", "base")):
            pick(page, field, name)
        page.get_by_role("combobox", name="Base model").click()
        choices = page.get_by_role("listbox", name="Base model")
        assert choices.evaluate("(list) => list.scrollHeight > list.clientHeight")
        page.keyboard.press("Tab")
        expect(page.get_by_role("combobox", name="Model 1")).to_be_focused()
        expect(choices).to_be_hidden()
        page.get_by_role("button", name="Fine-tuned from a different base").first.click()
        page.keyboard.type("vuln_hf")
        page.keyboard.press("Tab")
        expect(page.get_by_text("Its changes are measured from vuln_hf.")).to_be_visible()
        expect(page.get_by_label("Weight of model 1")).to_be_focused()

    def test_a_list_stays_open_until_somebody_has_chosen(self, new_tab):
        """A click next to its entries closed it, for example on its scrollbar."""
        page = with_downloads(new_tab()).open()
        model = page.get_by_role("combobox", name="Model 1")
        model.click()
        for place in ("On this server", "Or type a Hugging Face name"):
            page.locator(".pick", has=model).get_by_text(place).click()
            expect(page.get_by_role("listbox", name="Model 1")).to_be_visible()
            expect(model).to_be_focused()
        page.get_by_role("option", name="clone_a").click()
        expect(model).to_have_value("clone_a")
        expect(page.get_by_role("listbox")).to_have_count(0)

