"""docs/CLI.md has to describe the tool as it is."""
import csv
import json
import re
import shlex
import shutil
import subprocess
import sys
from fnmatch import fnmatch
from inspect import signature
from pathlib import Path

import click
import pytest
import torch
from click.testing import CliRunner
from safetensors.torch import load_file

import mergese
from mergese import cli
from mergese_data import Examples
from mergese_models import TOKENIZER_FILES
from mergese_tasks import all_tasks
from test_engine_checkpoints import inside, part, renamed, save
from test_engine_fixtures import error, report, rewrite, run, tensors

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "docs" / "CLI.md").read_text(encoding="utf-8")
CHANGES = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def blocks(language):
    return re.findall(rf"^```{language}\n(.*?)^```", TEXT, re.S | re.M)


def commands():
    """Every `mergese ...` command in the guide, as a list of words."""
    lines = "\n".join(blocks("bash")).replace("\\\n", " ").splitlines()
    split = [shlex.split(line, comments=True) for line in lines]
    return [words[1:] for words in split if words[:1] == ["mergese"]]


@pytest.fixture
def example_folder(models, tmp_path, monkeypatch):
    """A folder in which the names that the guide uses exist."""
    for name, model in (("codebert_bcb", "clone_a"), ("codebert_clcdsa", "clone_b"), ("base", "base")):
        shutil.copytree(models / model, tmp_path / name)
    a, b = (tensors(models / name) for name in ("vuln_hf", "vuln_hf_b"))
    save(models / "vuln_hf", tmp_path / "two_encoders", {**part(b, "roberta."), **inside("encoder.", a)})
    save(models / "clone_a", tmp_path / "linear_classifier", tensors(models / "clone_a"))
    save(models / "vuln_hf", tmp_path / "renamed_classifier", renamed(a, "clf"))
    for name, file in (("test", "pairs"), ("single", "single")):
        shutil.copyfile(models / f"{file}.csv", tmp_path / f"{name}.csv")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("code", blocks("python"), ids=lambda code: code.split("\n")[0])
def test_the_python_code_runs(example_folder, code, capsys):
    if "pandas" in code:
        pytest.importorskip("pandas")
    if "onnxruntime" in code:
        for name in ("onnx", "onnxscript", "onnxruntime"):
            pytest.importorskip(name)
        run("merge", "codebert_bcb", "codebert_clcdsa", "--base", "base", "-o", "merged")
        run("export", "merged", "--format", "onnx", "-o", "merged_onnx/")
    exec(code.replace("microsoft/codebert-base", "./base"), {})     # noqa: S102 - our own guide
    assert capsys.readouterr().out.strip()


def test_the_code_puts_all_code_on_one_line(tmp_path, monkeypatch):
    """As the training scripts of CodeXGLUE do it. An empty cell or a function called NA is no missing value."""
    pytest.importorskip("pandas")
    monkeypatch.chdir(tmp_path)
    code = ['\n  int a;\n\n\treturn  "a,b";\r\n', "NA", "x = 1  # one", "f()"]
    with open("test.csv", "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([["code1", "code2", "label"], *([c, code[-1], 1] for c in code)])
    block, = (b for b in blocks("python") if "test_one_line.csv" in b)
    exec(block, {})     # noqa: S102 - our own guide
    batch, = Examples("test_one_line.csv").batches(9)
    assert batch == [(" ".join(c.split()), "f()") for c in code]


@pytest.mark.parametrize("folder, file, reason", [("two_encoders", "single.csv", "2 encoders"),
                                                  ("linear_classifier", "test.csv", "one linear layer"),
                                                  ("renamed_classifier", "single.csv", "but called `clf.*`")])
@pytest.mark.parametrize("with_epoch", [False, True])
def test_the_code_makes_a_checkpoint_usable(example_folder, folder, file, reason, with_epoch):
    if with_epoch:
        weights = example_folder / folder / "pytorch_model.bin"
        torch.save({"epoch": 3, "model_state_dict": torch.load(weights, weights_only=True)}, weights)
    assert reason in error("evaluate", folder, "--test-file", file)
    code, = (c for c in blocks("python") if folder in c)
    exec(code, {})      # noqa: S102 - our own guide
    assert report(example_folder, "evaluate", folder, "--test-file", file)["f1"] > 0.95


def test_the_commands_are_valid(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    found = commands()
    assert len(found) > 15
    for words in found:
        if words[0] != "...":
            context = cli.make_context("mergese", list(words), resilient_parsing=words[0].startswith("-"))
            if not words[0].startswith("-"):
                command = cli.get_command(context, words[0])
                command.make_context(words[0], words[1:], parent=context,
                                     resilient_parsing="--help" in words or "--version" in words)


def test_every_option_is_described():
    for name, command in cli.commands.items():
        section = re.search(rf"^## `mergese {name}`\n(.*?)^## ", TEXT, re.S | re.M).group(1)
        known = {o for p in command.params if isinstance(p, click.Option)
                 for o in (*p.opts, *p.secondary_opts) if o.startswith("--")}
        assert known <= set(re.findall(r"--[a-z][a-z-]*", section)), f"docs/CLI.md, mergese {name}"
        # and nothing is described that is not there
        assert set(re.findall(r"^\| `(--[\w-]+)`", section, re.M)) - {"--format", "--output"} <= known, name


def test_every_method_is_described():
    readme, web, page, rules = ((ROOT / name).read_text(encoding="utf-8") for name in (
        "README.md", "docs/WEB.md", "frontend/index.html", "frontend/js/rules.js"))
    names = dict(re.findall(r'^    id: "([\w-]+)", name: "(.+?)"', rules, re.M))
    known, = re.findall(r"^\| `method` \| (`ties` \(default\).*)", web, re.M)
    for method in mergese._METHODS:
        assert f"\n| `{method}` " in TEXT, f"docs/CLI.md does not describe {method}"
        assert f" | `{method}` | " in readme, f"README.md does not describe {method}"
        assert f"`{method}`" in known, f"docs/WEB.md does not name {method}"
        assert f"<dt>{names[method]}</dt>" in page, f"the help page does not describe {method}"


def test_the_defaults_are_right():
    compared = []
    for name in ("merge", "evaluate"):
        section = re.search(rf"^## `mergese {name}`\n(.*?)^## ", TEXT, re.S | re.M).group(1)
        for option in cli.commands[name].params:
            row = re.search(rf"^\| `{option.opts[0]}`[^|]*\| *`([^`]+)` *\|", section, re.M)
            if row and option.opts[0] != "--source-base" and isinstance(option.default, (int, float, str)):
                assert type(option.default)(row.group(1)) == option.default, option.opts[0]
                compared.append(option.opts[0])
    assert len(compared) >= 15, compared


def test_the_page_starts_with_the_same_values():
    script = (ROOT / "frontend" / "js" / "rules.js").read_text(encoding="utf-8")
    table = re.search(r"^export const SETTINGS = \{\n(.*?)^\};", script, re.S | re.M).group(1)
    page = {name: value.strip('"') for name, value in re.findall(r"^  (\w+): \{[^\n]*?initial: (\"\w*\"|[\d.]+)", table, re.M)}
    defaults = {option.name: option.default for option in cli.commands["merge"].params if option.name in page}
    assert len(page) == len(re.findall(r"^  \w+: \{", table, re.M)) == len(defaults) >= 12
    assert page.pop("eval_data") == "" and not isinstance(defaults.pop("eval_data"), str)
    assert {name: type(defaults[name])(value) for name, value in page.items()} == defaults


def test_no_tokenizer_file_is_left_out():
    """The guide used to name vocab.json and merges.txt. With these two alone, CodeT5 cannot be read."""
    paragraph = next(p for p in TEXT.split("\n\n") if p.startswith("A folder also needs the tokenizer files"))
    named = re.findall(r"`([\w*]+\.\w+)`", paragraph)
    assert [f for f in TOKENIZER_FILES if not any(fnmatch(f, n) for n in named)] == []


def test_the_links_lead_somewhere():
    without_code = re.sub(r"^```.*?^```", "", TEXT, flags=re.S | re.M)
    titles = re.findall(r"^#+ (.*)$", without_code, re.M)
    anchors = {re.sub(r"[^\w\- ]", "", t.lower()).replace(" ", "-") for t in titles}
    links = set(re.findall(r"\]\(#([^)]+)\)", without_code))
    assert links and links <= anchors, links - anchors


def test_the_full_benchmarks_can_be_found():
    """Their addresses were only in the file next to the samples, and that of GPTCloneBench led to a paper about wasps."""
    index = json.loads((ROOT / "data" / "benchmarks" / "index.json").read_text(encoding="utf-8"))
    for sample in index["benchmarks"]:
        assert f"({sample['full_dataset_url']})" in TEXT, sample["name"]


def test_the_report_entries_exist(example_folder):
    """The table of report entries names each command's keys, and those of nested objects in brackets."""
    made = {
        "inspect": report(example_folder, "inspect", "codebert_bcb", "codebert_clcdsa", "--base", "base"),
        "merge": report(example_folder, "merge", "codebert_bcb", "codebert_clcdsa", "--base", "base",
                        "-o", "merged"),
        "evaluate": report(example_folder, "evaluate", "merged", "--test-file", "test.csv"),
        "export": report(example_folder, "export", "merged", "-o", "exported"),
    }
    table = TEXT[TEXT.index("| Command    | Main entries"):]
    for command, found in made.items():
        row = re.search(rf"^\| `{command}` *\| (.*) \|$", table, re.M).group(1)
        values = {"binary", "macro", "logits", "embeddings"}
        names = set(re.findall(r"`(\w+)`", row)) - values
        objects = [o for value in found.values() for o in (value if isinstance(value, list) else [value])]
        nested = {key for o in objects if isinstance(o, dict) for key in o}
        assert names <= set(found) | nested, names - set(found) - nested
        assert {"schema", "kind", "mergese_version", "elapsed_sec", "warnings"} <= set(found)


def changes(title):
    """What the change log says under this title, in one line."""
    return " ".join(re.search(rf"^### {title}\n(.*?)^### ", CHANGES, re.S | re.M).group(1).split())


def test_what_to_merge_and_export_again_is_named():
    """All three versions were run side by side. Version 0.2.0 merged nothing if the base was a pre-trained model."""
    merged = changes("Merge again what you merged with 2.0.0 or earlier")
    for sign in ("0.2.0 (August 2026", "2.0.0 (October 2026", "Version 0.2.0 merged nothing", "saved by `Trainer`",
                 "Transformers 5.0 to 5.5", "`gamma` and `beta`", "WUDI", "unless every model had the weight 1"):
        assert sign in merged, sign
    exported = changes("Export again what you exported with 2.0.0 or earlier")
    for sign in ("`newly initialized`, `UNEXPECTED` or `not used when initializing`", "without a classifier", "of LineVul",
                 "`classifier_head.bin`", "Transformers 5", "no tokenizer files", "`tokenizer.json`", "`token_type_ids`"):
        assert sign in exported, sign


def test_the_tasks_with_a_macro_f1_are_named(models, tmp_path):
    """The guide said that with two classes, the F1 is always that of class 1."""
    table = dict(re.findall(r"^\| `(\w+)`[^|]*\|[^|]*\| ([\w ]+?) *\|", TEXT[TEXT.index("| Task  "):], re.M))
    names = {"binary_f1": "binary F1", "macro_f1": "macro F1", "auto": "auto"}
    assert table == {task.name: names[task.metric] for task in all_tasks()}, "the table of tasks in docs/CLI.md"
    macro = {name for name, score in table.items() if score == "macro F1"}
    test = ("evaluate", models / "vuln_hf", "--test-file", models / "single.csv", "--task")
    assert {report(tmp_path, *test, name)["mode"] for name in macro} == {"macro"}
    guide = TEXT[TEXT.index("It prints precision, recall, F1"):].split("\n| Option")[0]
    assert macro <= set(re.findall(r"`(\w+)`", guide))


def test_a_script_finds_the_whole_message_of_an_error(models, tmp_path):
    """The guide said that the last line starts with `Error: `. This message has eight lines."""
    test = ("evaluate", models / "vuln_hf", "--test-file")
    earlier = report(tmp_path, *test, models / "single.csv")
    done = subprocess.run([sys.executable, ROOT / "mergese.py", *test, models / "multi.csv", "--json-out",
                           tmp_path / "report-0.json"], capture_output=True, text=True, timeout=120)
    assert (done.returncode, done.stdout) == (2, "")
    assert json.loads((tmp_path / "report-0.json").read_text()) == earlier
    (tmp_path / "output.txt").write_text("Warning: something else\n" + done.stderr)
    command, = re.findall(r"`(sed [^`]+ output\.txt)`", TEXT)
    found = subprocess.run(["bash", "-c", command], cwd=tmp_path, capture_output=True, text=True, timeout=60).stdout
    assert found == "Error: " + error(*test, models / "multi.csv") and found.count("\n") == 8


def test_the_exit_codes_are_right(models, tmp_path, monkeypatch):
    meaning = dict(re.findall(r"^\| `(\d)` +\| (.*) \|$", TEXT, re.M))
    broken = rewrite(models / "clone_b", tmp_path / "broken", lambda name, t: (name, t * float("nan")))
    pair = ("inspect", str(models / "clone_a"), str(broken))
    assert "INCOMPATIBLE" in run(*pair, code=0) and "`verdict`" in meaning["0"]

    def stopped(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(mergese, "inspect_models", stopped)
    assert CliRunner().invoke(cli, pair).exit_code == 1 and "Ctrl+C" in meaning["1"]


def test_what_differs_between_python_and_the_options_is_listed():
    """The guide said that settings are named like the options, and format="onnx" ended in a TypeError. The table then
    said that nothing else differs, but --weights is one text, and `weights` a list."""
    section = TEXT[TEXT.index("## Use from Python"):TEXT.index("## Troubleshooting")]
    listed = {option: name for options, name in re.findall(r"^\| (`--.*?) +\| `?(\w+)", section, re.M)
              for option in re.findall(r"`(--[\w-]+)", options)}
    functions = {"inspect": mergese.inspect_models, "merge": mergese.merge_checkpoints,
                 "evaluate": mergese.evaluate_model, "export": mergese.export_model}
    differ = set()
    for command, function in functions.items():
        known = signature(function).parameters
        for option in (o for p in cli.commands[command].params for o in (*p.opts, *p.secondary_opts) if o[:2] == "--"):
            same = known.get(option[2:].replace("-", "_"))
            if same is None or "Sequence" in str(same.annotation):
                differ.add(option)
                assert listed[option] in known or option == "--json-out", option
    assert differ <= set(listed) and "returns the report" in section


def test_python_gets_the_message_that_the_command_prints(models, tmp_path):
    """What to do about it was missing."""
    (tmp_path / "rows.csv").write_bytes("code,label\n".encode("utf-16"))
    test = (str(models / "vuln_hf"), str(tmp_path / "rows.csv"))
    with pytest.raises(mergese.UserError) as e:
        mergese.evaluate_model(*test)
    assert e.value.hint and str(e.value) == error("evaluate", test[0], "--test-file", test[1]).strip()


def test_the_scores_to_repeat_are_named():
    """Earlier versions also got some scores of models wrong that were not merged. Whoever published one has to see it."""
    wrong, other = changes("Score some other models again, too").split("the old score is not wrong")
    for sign in ("`newly initialized`", "without a trained classifier", "`module.roberta.", "of LineVul",
                 "`UNEXPECTED`", "`not used when initializing`", "`using tokenizer from", "`mode=binary`",
                 "three or more classes", "`tokenizer.json` prepares", "no tokenizer files", "`id2label`",
                 "`padding_side`", "`pad_token_id`", "a single output", "not numbered from 0", "or -1 and 1",
                 "`label_name` or `label_text`", "samples of MergeSE", "quotes of its cells", "no quotes around it"):
        assert sign in wrong, sign
    for sign in ("`--limit`", "5,000 rows", "8,000 characters", "version 2.0.0 said `mode=binary`"):
        assert sign in other, sign
    guide = re.search(r"^### Scores differ from an earlier version\n(.*?)^### ", TEXT, re.S | re.M).group(1)
    assert "(../CHANGELOG.md#score-some-other-models-again-too)" in guide and "three or more classes" in guide
    assert "all of them" not in guide, "nobody can know that"


@pytest.mark.parametrize("model, test_file, task, prefix", [
    ("vuln_hf", "single.csv", "vulnerability_detection", "module."),
    ("clone_a", "pairs.csv", "clone_detection", "encoder.")], ids=["classifier inside", "classifier in a file"])
def test_weights_under_the_names_of_a_wrapper_are_used(models, tmp_path, model, test_file, task, prefix):
    """Transformers uses random numbers in their place. Version 2.0.0 made its scores with them."""
    wrapped = shutil.copytree(models / model, tmp_path / "wrapped", ignore=shutil.ignore_patterns("*.safetensors"))
    weights = load_file(models / model / "model.safetensors")
    torch.save({prefix + name: t for name, t in weights.items()}, wrapped / "pytorch_model.bin")
    own, found = (report(tmp_path, "evaluate", folder, "--test-file", models / test_file, "--task", task)
                  for folder in (models / model, wrapped))
    assert found["f1"] == own["f1"] > 0.9 and not found["warnings"]
