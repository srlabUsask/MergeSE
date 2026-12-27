import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { inPageWords, lookup, reportInPageWords } from "../../frontend/js/words.js";

const read = (file) => JSON.parse(readFileSync(new URL(file, import.meta.url), "utf8"));
const known = read("./engine_sentences.json");

test("sentences of the engine get the words of the page", () => {
  for (const { engine, page } of known["on the page"]) {
    assert.equal(inPageWords(engine), page);
    assert.notEqual(page, engine);
    // Commands in quotes are for people's own computers. Everything else must not need a command line.
    assert.doesNotMatch(page.replace(/`[^`]*`/g, ""), /--[a-z]|architecture merge/i);
  }
});

test("sentences of the server get the words of the page", () => {
  for (const { server, page } of read("./server_sentences.json")) {
    assert.equal(inPageWords(server), page);
    assert.doesNotMatch(page, /:\/\/|[a-z]_[a-z]/); // no reference and no field of a request
  }
});

test("what was deleted has its name, as long as the page remembers it", () => {
  const names = { "upload://3989347aecf74fef": "my detector", "dataset://0dce88f460384d0d": "my rows", "job://0aa4268aa7c5/exported": "my export",
    "server://codebert_bcb": "codebert_bcb", "job://d91569fdb964": "my evaluation" };
  const nobody = lookup.name;
  lookup.name = (ref) => names[ref];
  for (const [said, shown] of [
    ["Uploaded model not found: 3989347aecf74fef.", "my detector is no longer on the server."],
    ["Uploaded dataset not found: 0dce88f460384d0d.", "my rows is no longer on the server."],
    ["Job result not found: 0aa4268aa7c5.", "my export is no longer on the server."],
    ["upload://3989347aecf74fef has just been deleted.", "my detector is no longer on the server."],
    ["server://codebert_bcb is not on this server any more.", "codebert_bcb is no longer on the server."],
  ]) assert.equal(inPageWords(said), shown);
  lookup.name = nobody;
});

test("a report gets the words of the page wherever the page shows its sentences", () => {
  const said = "Use --metric macro.", shown = "Choose the average over all classes.";
  const report = { f1: 0.5, warnings: [said, "x"], reasons: [said], evaluate_problem: said, head: { status: "none", reason: said } };
  assert.deepEqual(reportInPageWords(report),
    { f1: 0.5, warnings: [shown, "x"], reasons: [shown], evaluate_problem: shown, head: { status: "none", reason: shown } });
  assert.equal(report.warnings[0], said);
  // Not every report has all of them, and a job without an error has no sentence at all.
  assert.deepEqual(reportInPageWords({ head: "own", evaluate_problem: null }), { warnings: [], reasons: [], evaluate_problem: "", head: "own" });
  assert.equal(inPageWords(undefined), "");
});

test("names of models and other sentences stay as they are", () => {
  assert.equal(inPageWords("Going by their files, all models were fine-tuned from a/b. If My model (2) is not that model, use a/b as --base. Otherwise the difference between the two gets merged, too."),
    "Going by their files, all models were fine-tuned from a/b. If My model (2) is not that model, choose a/b as the base model. Otherwise the difference between the two gets merged, too.");
  assert.equal(inPageWords("If My model (2) is not that model, use <folder of codebert> as --base."),
    "If My model (2) is not that model, choose codebert as the base model.");
  assert.equal(inPageWords("Another base than the one used here is on record for: x from a/b. The difference between the bases then gets merged, too. Merge with `--source-base - --source-base a/b`, so that only what fine-tuning changed is merged."),
    "Another base than the one used here is on record for: x from a/b. The difference between the bases then gets merged, too. On the Merge page, choose for these models what they were fine-tuned from, so that only what fine-tuning changed is merged.");
  assert.equal(inPageWords("The difference between the bases then gets merged, too. If a/b is a pre-trained model, merge with `--source-base - --source-base a/b`, so that only what fine-tuning changed is merged."),
    "The difference between the bases then gets merged, too. If a/b is a pre-trained model, choose on the Merge page what these models were fine-tuned from, so that only what fine-tuning changed is merged.");
  for (const same of ["", "Every row used from test.csv belongs to class 1 (clone).", "a--b is an odd name"]) assert.equal(inPageWords(same), same);
});
