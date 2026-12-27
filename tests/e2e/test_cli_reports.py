"""What a researcher relies on afterwards: evaluation numbers, the merge report and the model card."""
from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest

from . import models
from .contract import EVALUATE_REPORT, MERGE_REPORT, departures
from .harness import assert_refused, mergese, mergese_in_a_terminal, read_json
from .test_cli_merge import METHODS, PAIRS, base_for, by


# ---- evaluation ------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, rows, task", [
    ("clone_a", "pairs.csv", "clone_detection"), ("vuln_hf", "single.csv", "vulnerability_detection"),
    ("commit_hf", "multi.csv", "commit_classification")])
def test_evaluation_agrees_with_one_done_by_hand(tiny, tmp_path, name, rows, task):
    model, three = models.undecided(tiny / name, tmp_path / name), name == "commit_hf"
    mergese("evaluate", model, "--task", task, "--test-file", tiny / rows, "--max-length", "64",
            "--json-out", tmp_path / "r.json").ok()
    report = read_json(tmp_path / "r.json")
    assert not departures(report, EVALUATE_REPORT)

    total, per_class, classes, matrix = models.by_hand(*models.predictions(model, tiny / rows), macro=three)
    assert total["precision"] != total["recall"], "this model is useless here: it cannot tell the two apart"
    assert {k: report[k] for k in total} == pytest.approx(total)
    assert ([int(c) for c in report["confusion"]["labels"]], report["confusion"]["matrix"]) == (classes, matrix)
    assert (report["mode"], report["n_examples"], report["truncated_examples"], report["head"],
            report["pair_mode"]) == ("macro" if three else "binary", 120, 0, "own", name == "clone_a")
    if three:
        assert report["num_classes"] == 3
        for c in classes:
            assert {k: report["per_class"][str(c)][k] for k in per_class[c]} == pytest.approx(per_class[c])


def test_rows_cut_off_at_max_length_are_counted(tiny, tmp_path):
    texts, _ = models.rows_of(tiny / "pairs.csv")
    tokens = models.tokenise(tiny / "clone_a", texts)["attention_mask"].sum(1)
    mergese("evaluate", tiny / "clone_a", "--test-file", tiny / "pairs.csv", "--max-length", "17",
            "--json-out", tmp_path / "r.json").ok()
    report = read_json(tmp_path / "r.json")
    assert 0 < (tokens > 17).sum() < 120
    assert report["truncated_examples"] == (tokens > 17).sum()
    assert report["accuracy"] == pytest.approx(models.accuracy(tiny / "clone_a", tiny / "pairs.csv", max_length=17))


def test_codet5_is_evaluated_or_refused(tiny, tmp_path):
    """The README names CodeT5 encoders among the models that can be merged. They are built differently."""
    model, answer = models.t5_encoder(tiny / "clone_a", tmp_path / "codet5")
    run = mergese("evaluate", model, "--test-file", tiny / "pairs.csv", "--max-length", "64", "--json-out", tmp_path / "r.json")
    if run.code:
        assert_refused(run, "t5")
        return
    texts, labels = models.rows_of(tiny / "pairs.csv")
    expected = models.by_hand(labels, answer(texts).argmax(-1).tolist(), macro=False)[0]
    assert {k: read_json(tmp_path / "r.json")[k] for k in expected} == pytest.approx(expected)


# ---- merge report and model card -------------------------------------------------------------------

@pytest.mark.parametrize("layout", PAIRS)
def test_merge_report_tells_what_was_done(merge, tiny, layout):
    a, b, _ = PAIRS[layout]
    folder = merge(a, b, *by("dare-ties")).ok().folder
    report = read_json(folder / "merge_report.json")
    assert not departures(report, MERGE_REPORT)
    assert (report["method"], Path(report["base"]).name) == ("dare-ties", "base")
    assert [Path(m["model"]).name for m in report["models"]] == [a, b]
    assert report["models"][0]["weight"] == report["models"][1]["weight"] > 0
    assert (report["head"]["status"], report["head"]["num_labels"], report["can_evaluate"]) == ("merged", 2, True)

    model = models.read(folder)
    encoder, head = (sum(t.numel() for t in part.values()) for part in (model.encoder, model.head or {}))
    assert report["num_parameters"] in (encoder, encoder + head)
    on_disk = {p.name: p.stat().st_size for p in folder.iterdir()}
    papers = {"merge_report.json", "README.md"}                     # may be written after the list was made
    listed = {f["name"]: f["size"] for f in report["files"]}
    assert {k: v for k, v in listed.items() if k not in papers} == {k: v for k, v in on_disk.items() if k not in papers}
    assert abs(report["size"] - sum(on_disk.values())) <= sum(on_disk[name] for name in papers)


@pytest.mark.parametrize("method", METHODS)
def test_merge_report_lists_the_settings_that_mattered(merge, tiny, method):
    merged = merge("clone_a", "clone_b", *by(method, tiny / "pairs.csv"), base=base_for(method, "clone_a")).ok()
    report = read_json(merged.folder / "merge_report.json")
    given = set(report["parameters"])
    assert METHODS[method] <= given, f"missing: {METHODS[method] - given}"
    unused = given & (set().union(*METHODS.values()) - METHODS[method] - ({"seed"} if method == "architecture" else set()))
    assert not unused, f"{method} does not use {unused}"
    if method == "dare-ties":
        assert report["parameters"]["seed"] == 42


def test_json_out_is_the_report_in_the_folder(tiny, tmp_path):
    """Only full paths are shortened there, because people publish the folder."""
    def merge(*names):
        mergese("merge", *names[1:], "--base", names[0], "-o", tmp_path / "out", "--json-out", tmp_path / "r.json",
                cwd=tiny).ok()
        full, own = read_json(tmp_path / "r.json"), read_json(tmp_path / "out" / "merge_report.json")
        assert [full["base"], *(m["model"] for m in full["models"])] == [str(name) for name in names]
        return full, own

    names = ["base", "clone_a", "clone_b"]
    full, own = merge(*names)
    assert own == full
    full, own = merge(*(tiny / name for name in names))
    assert [own["base"], *(m["model"] for m in own["models"])] == names


def test_model_card_explains_the_merge_and_how_to_repeat_it(merge, tiny, tmp_path):
    folder = merge("clone_a", "clone_b", *by("dare-ties"), "--seed", "7").ok().folder
    assert (folder / "README.md").is_file(), "the merged model comes without a model card"
    card = (folder / "README.md").read_text(encoding="utf-8")
    missing = [fact for fact in ("clone_a", "clone_b", "base", "dare-ties", "classifier_head") if fact not in card]
    assert not missing, f"the model card does not mention {missing}"

    # Do what the card says, into a folder that exists but is empty.
    commands = re.findall(r"mergese(?:\.py)? merge (.+)", card.replace("\\\n", " "))
    assert commands, "the model card does not show the command that repeats the merge"
    args = shlex.split(commands[0].rstrip("`"))
    for option in ("-o", "--output"):
        if option in args:
            del args[args.index(option):args.index(option) + 2]
    (tmp_path / "again").mkdir()
    mergese("merge", *args, "-o", tmp_path / "again", cwd=tiny).ok()
    assert models.same_numbers(tmp_path / "again", folder), "the command in the model card gives another model"


# ---- what is printed -------------------------------------------------------------------------------

def test_warnings_are_repeated_in_the_report(merge, tiny, tmp_path):
    """clone_b as if a training script had noted that it was fine-tuned from something else."""
    elsewhere = models.copy_model(tiny / "clone_b", tmp_path / "elsewhere")
    (elsewhere / "best_metrics.json").write_text(json.dumps({"model_name": "microsoft/unixcoder-base"}))
    merged = merge("clone_a", elsewhere, *by("average"), "--json-out", tmp_path / "r.json").ok()
    printed = [" ".join(w.split()) for w in merged.run.warnings()]
    reported = [" ".join(w.split()) for w in read_json(tmp_path / "r.json")["warnings"]]
    assert printed and printed == reported
    assert any("microsoft/unixcoder-base" in w for w in reported), reported


@pytest.mark.parametrize("method", ["wudi", "pcb", "architecture"])
def test_output_sent_to_a_file_is_readable(merge, tiny, method):
    """No half-drawn bars, but whole progress lines that a program (the server) can follow."""
    run = merge("clone_a", "clone_b", *by(method, tiny / "pairs.csv"), base=base_for(method, "clone_a")).ok().run
    for name, sign in {"carriage returns": "\r", "colour codes": "\x1b", "progress bars": "\u2588"}.items():
        assert sign not in run.output, run.report(f"The output contains {name}.")
    too_wide = [line for line in run.output.splitlines() if line[:1] in "┏┃┡│└├╭╰╇" and len(line) > 110]
    assert not too_wide, f"a table is {max(map(len, too_wide))} columns wide"

    steps = [json.loads(line[len("[progress] "):]) for line in run.output.splitlines() if line.startswith("[progress] ")]
    assert steps or method == "pcb", run.report("There is not a single progress line.")      # PCB takes no time
    phases = {}
    for step in steps:
        assert not departures(step, {"done": float, "total": float, "label": str}) and step["label"].strip(), step
        phases.setdefault(step["label"], []).append(step)
    for label, reached in phases.items():
        done = [step["done"] for step in reached]
        assert done == sorted(done) and done[-1] == reached[-1]["total"], f"{label!r} never arrives: {reached}"
        assert len(reached) <= run.seconds + 2, f"{len(reached)} lines about {label!r} in {run.seconds:.0f} seconds"


def test_a_terminal_shows_progress_bars(tiny, tmp_path):
    """The lines above are for programs. A person sees bars."""
    run = mergese_in_a_terminal("merge", tiny / "clone_a", tiny / "clone_b", "--base", tiny / "base", *by("wudi"),
                                "-o", tmp_path / "out").ok()
    assert "[progress] {" not in run.output, run.report("A person has to read lines that are made for programs.")
    assert "\r" in run.output or "\x1b[" in run.output, run.report("Nothing moves on the screen.")


def test_names_are_not_cut_off(tiny):
    """In a narrow table, `vulnerability_d...` is no name that anybody can type, and two models with the same
    first letters look the same."""
    tasks = mergese("tasks").ok().output
    cut = [name for name in ("clone_detection", "vulnerability_detection", "commit_classification") if name not in tasks]
    assert not cut, f"`mergese tasks` does not show these names in full: {cut}"
    comparison = mergese("inspect", tiny / "clone_a", tiny / "clone_b", "--base", tiny / "base").ok()
    for name in ("clone_a", "clone_b"):
        assert name in comparison.output, comparison.report(f"Which of these is {name}?")
