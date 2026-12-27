// Run with: node --test tests/frontend/*.test.mjs
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as format from "../../frontend/js/format.js";
import * as r from "../../frontend/js/rules.js";

// The page keeps numbers and units together with a no-break space; the tests read better without.
const plain = (v) => (typeof v === "string" ? v.replace(/\u00a0/g, " ") : v);
const f = Object.fromEntries(Object.entries(format).map(([k, fn]) => [k, (...args) => plain(fn(...args))]));

const model = (label, over = {}) => ({ ref: `server://${label}`, label, model: {
  model_type: "roberta", hidden_size: 768, num_hidden_layers: 12, vocab_size: 50265, num_labels: 2,
  has_head: true, head_kind: "separate", recorded_base: "microsoft/codebert-base", ...over } });
const pick = (entry, weight = 1) => ({ ref: entry.ref, weight, entry });
const merge = (entries, over = {}) => ({ picked: entries.map((e) => pick(e)), base: "microsoft/codebert-base",
  baseEntry: null, method: "ties", settings: r.initialSettings(), encoderOnly: false, ...over });
const fields = (c) => c.problems.map((p) => p.field);

test("a list of names reads like a sentence", () => {
  assert.deepEqual([[], ["a"], ["a", "b"], ["a", "b", "c"]].map((names) => f.listed(names)), ["", "a", "a and b", "a, b and c"]);
  assert.deepEqual([3, 2, 1].map((most) => f.listed(["a", "b", "c"], most)), ["a, b and c", "a, b and 1 more", "a and 2 more"]);
});

test("no answer is something else than an answer that says no", () => {
  // nginx answers for a server that is away with 502 to 504, and Cloudflare with 520 to 530.
  const isAway = [0, 502, 503, 504, 520, 521, 527, 530], isThere = [200, 202, 400, 401, 403, 404, 409, 413, 429, 499, 500, 501, 505, 507, 519, 531];
  assert.deepEqual([...isAway, ...isThere].filter((status) => r.isAway({ status })), isAway);
});

test("sizes, times and scores read naturally", () => {
  const sizes = [[0, "0 B"], [999, "999 B"], [999.5, "1.0 KB"], [9_949, "9.9 KB"], [9_950, "10 KB"], [999_600, "1.0 MB"],
    [498_700_000, "499 MB"], [3 * 1024 ** 3, "3.2 GB"], [2e12, "2.0 TB"], [5e15, "5000 TB"]];
  assert.deepEqual(sizes.map(([n]) => f.bytes(n)), sizes.map(([, text]) => text));
  const times = [[0, "0.0 s"], [0.84, "0.8 s"], [9.94, "9.9 s"], [9.95, "10 s"], [59.6, "1 min"], [130, "2 min 10 s"], [3599, "59 min 59 s"],
    [3600, "1 h"], [3900, "1 h 5 min"], [9000, "2 h 30 min"]];
  assert.deepEqual(times.map(([n]) => f.duration(n)), times.map(([, text]) => text));
  for (const nothing of [undefined, null, NaN, -1]) assert.deepEqual([f.bytes(nothing), f.duration(nothing)], ["", ""]);
  assert.deepEqual([f.percent(0.617), f.percent(0.5, 0), f.percent(null)], ["61.7%", "50%", ""]);
  assert.equal(f.score(0.8973), "0.897");
  assert.equal(f.score(undefined), "");
  assert.equal(f.plural(1, "job"), "1 job");
  assert.equal(f.plural(1200, "row"), "1,200 rows");
  const now = new Date(2026, 11, 25, 15, 0).getTime() / 1000;
  const passed = [[-90, "just now"], [44, "just now"], [45, "1 min ago"], [89, "1 min ago"], [600, "10 min ago"], [3569, "59 min ago"],
    [3570, "today at 14:00"], [2 * 3600, "today at 13:00"], [15 * 3600, "today at 00:00"], [15 * 3600 + 60, "yesterday at 23:59"],
    [39 * 3600, "yesterday at 00:00"]];
  assert.deepEqual(passed.map(([s]) => f.ago(now - s, now)), passed.map(([, text]) => text));
  assert.match(f.ago(now - 39 * 3600 - 60, now), /23.* at 23:59$/, "the day before yesterday has a date");
  const left = [[-5, "less than a minute"], [59, "less than a minute"], [60, "1 min"], [5399, "90 min"], [5400, "2 h"], [47.6 * 3600, "48 h"],
    [48 * 3600, "2 days"], [7 * 86400, "7 days"]];
  assert.deepEqual(left.map(([s]) => f.timeLeft(now + s, now)), left.map(([, text]) => text));
  const really = Date.now() / 1000; // without the second argument, from now on
  assert.deepEqual([f.ago(really - 600), f.when(really - 600), f.timeLeft(really + 620)], ["10 min ago", "10 min ago", "10 min"]);
});

test("a class has a number, and a name if that says more", () => {
  assert.equal(f.classLabel(1, "clone"), "1 (clone)");
  assert.equal(f.classLabel("0", "79"), "0 (79)");
  for (const name of [undefined, null, "", "1"]) assert.equal(f.classLabel("1", name), "1");
});

test("versions from Hugging Face lead to their files", () => {
  const commit = "3b0952feddeffad0063f274080e3c23d75e7eb39", files = `tree/${commit}`;
  assert.deepEqual(f.hubVersions({ "microsoft/codebert-base": commit, "roberta-base": commit, "hf-dataset://google/code_x_glue": commit }), [
    { text: "microsoft/codebert-base 3b0952f", href: `https://huggingface.co/microsoft/codebert-base/${files}` },
    { text: "roberta-base 3b0952f", href: `https://huggingface.co/roberta-base/${files}` },
    { text: "google/code_x_glue 3b0952f", href: `https://huggingface.co/datasets/google/code_x_glue/${files}` }]);
  for (const nothing of [undefined, null, {}]) assert.deepEqual(f.hubVersions(nothing), []);
  const [{ href }] = f.hubVersions({ "javascript:alert(1)//x?y#z": commit });
  assert.equal(new URL(href).origin + new URL(href).search + new URL(href).hash, "https://huggingface.co", "whatever the name is");
});

test("copied tables survive awkward names", () => {
  assert.equal(f.toCsv([["a,b", 'say "hi"', null, 0]]), '"a,b","say ""hi""",,0\n');
  const rows = [["codebert_bcb", { value: 0.8973, best: true }], ["50%", { value: 0.5 }], ["none", { value: null }]];
  const tex = f.toLatex(["Model", "BCB & co"], rows, ["F1, up to 512 tokens", "class 1 (50%\nor half)"]);
  assert.match(tex, /^% F1, up to 512 tokens\n% class 1 \(50% or half\)\n% needs/, "a line break would end the comment");
  assert.match(tex, /codebert\\_bcb & \\textbf\{0\.897\}/);
  assert.match(tex, /BCB \\& co/);
  assert.match(tex, /50\\% & 0\.500/);
  assert.match(tex, /none & --/);
  assert.match(tex, /\\begin\{tabular\}\{lr\}/, "one column for each heading");
  // A table with these names could not be compiled, or the paper showed other names.
  const [first, ...names] = f.toLatex(["Model", "[x] <own>"], ["[draft] a", "*best* a--b", "a < b > c | d"].map((n) => [n, { value: 1 }]), [])
    .split("\n").filter((line) => line.endsWith("\\\\"));
  assert.equal(first, "Model & [x] \\textless{}own\\textgreater{} \\\\");
  assert.deepEqual(names, ["{[}draft] a & 1.000 \\\\", "{*}best* a-{}-b & 1.000 \\\\",
    "a \\textless{} b \\textgreater{} c \\textbar{} d & 1.000 \\\\"]);
});

/** What `readColumn` makes of a column with these scores, as it is shown: "0.900*" is the best, "0.900 one label for all" has a remark. */
function column(summaries, options = {}) {
  const usual = { mode: "binary", doubt: null, layers_chosen_on_this_data: false, notes: [], max_length: 512,
    n_examples: 120, n_available: 120, first_rows_only: false };
  const cells = summaries.map((s) => ({ summary: s && { ...usual, ...s } }));
  const read = r.readColumn(cells, { show: "f1", name: "F1", length: 512, ...options });
  return { about: read.about, shown: read.cells.map((c) => `${f.score(c.value)}${c.best ? "*" : ""}${c.remarks.map((x) => ` ${x.short}`).join(",")}`) };
}

test("the best score is one that can be compared", () => {
  for (const [doubt, remark] of [["one_label", "one label for all"], ["guessing", "close to guessing"], ["swapped_labels", "labels may be swapped"],
    ["one_class", "one class in the data"]]) {
    assert.deepEqual(column([{ f1: 0.9 }, { f1: 0.95, doubt }, { f1: 0.8 }]).shown, ["0.900*", `0.950 ${remark}`, "0.800"]);
  }
  assert.deepEqual(column([{ f1: 0.9 }, { f1: 0.95, layers_chosen_on_this_data: true }, { f1: 0.8 }]).shown,
    ["0.900*", "0.950 chosen on this data", "0.800"]);
  assert.deepEqual(column([{ f1: 0.9 }, { f1: 0.95, doubt: "one_label" }, null]).shown, ["0.900", "0.950 one label for all", ""], "nothing to compare it with");
  assert.deepEqual(column([{ f1: 0.90001 }, { f1: 0.90002 }, { f1: 0 }]).shown, ["0.900*", "0.900*", "0.000"], "two that look the same");
});

test("the average over several classes is not compared with the F1 of one", () => {
  const macro = { f1: 0.95, accuracy: 0.6, mode: "macro", num_classes: 3 };
  const binary = { f1: 0.9, accuracy: 0.7 };
  assert.deepEqual(column([binary, macro, binary]), { about: "F1 of class 1", shown: ["0.900*", "0.950 average over 3 classes", "0.900*"] });
  assert.deepEqual(column([macro, binary, macro]), { about: "F1, average over 3 classes", shown: ["0.950*", "0.900 class 1", "0.950*"] });
  assert.deepEqual(column([macro, binary], { show: "accuracy", name: "Accuracy" }), { about: false, shown: ["0.600", "0.700*"] }, "accuracy has one meaning");
  const silent = { ...macro, num_classes: null };
  assert.deepEqual(column([silent, silent]), { about: "F1, average over all classes", shown: ["0.950*", "0.950*"] });
  assert.equal(column([null, null]).about, false);
});

test("averages over two and over three classes are not compared with each other", () => {
  const two = { f1: 0.9, mode: "macro", num_classes: 2 };
  const three = { f1: 0.95, mode: "macro", num_classes: 3 };
  const one = { f1: 0.8 };
  assert.deepEqual(column([three, two, two]), { about: "F1, average over 2 classes", shown: ["0.950 average over 3 classes", "0.900*", "0.900*"] });
  assert.deepEqual(column([two, three, three]), { about: "F1, average over 3 classes", shown: ["0.900 average over 2 classes", "0.950*", "0.950*"] });
  assert.deepEqual(column([three, two]), { about: "F1, average over 2 classes", shown: ["0.950 average over 3 classes", "0.900"] }, "as many of each");
  assert.deepEqual(column([three, two, one]), { about: "F1 of class 1", shown: ["0.950 average over 3 classes", "0.900 average over 2 classes", "0.800"] });
});

test("what helps to compare a score depends on the number of classes", () => {
  const advice = (...summaries) => r.explain(r.readColumn(summaries.map((summary) => ({ summary })), { show: "f1", name: "F1" }).cells.at(-1).remarks)[0][1];
  const [one, two, three] = [{ mode: "binary", num_classes: 2 }, { mode: "macro", num_classes: 2 }, { mode: "macro", num_classes: 3 }];
  assert.match(advice(one, two), /^The rest of the column is about class 1, .* Under Settings, "Average over all classes" /);
  assert.match(advice(two, two, one), /^The rest of the column is an average over 2 classes, .* Under Settings, /);
  assert.match(advice(two, three), /^The rest of the column is an average over 2 classes, .* The accuracy can be compared\.$/);
  assert.match(advice(one, three), /^The rest of the column is about class 1, .* The accuracy can be compared\.$/, "averages would not help");
  assert.match(advice(three, three, one), /^The rest of the column is an average over 3 classes, .* The accuracy can be compared\.$/);
});

test("a column names the class that its F1 is about", () => {
  const about = (...names) => column(names.map((name) => ({ f1: 1, positive_class: name && { label: 1, name } }))).about;
  assert.equal(about("clone", "clone", null), "F1 of class 1 (clone)");
  assert.equal(about(null, undefined), "F1 of class 1");
  assert.equal(about("clone", "vulnerable"), "F1 of class 1", "the models do not agree");
  const numbered = (...labels) => column(labels.map((label) => ({ f1: 1, positive_class: { label, name: "clone" } }))).about;
  assert.equal(numbered(0, 0), "F1 of class 0 (clone)");
  assert.equal(numbered(1, 0), "F1 of class clone", "each model has a number of its own for it");
  assert.equal(r.scope({ mode: "macro", num_classes: 1 }), "average over 1 class");
});

test("scores about different classes of the test data are not compared", () => {
  // With words as labels, F1 is about class 1 of each model, and that is not the same class for all models.
  const of = (f1, name, in_data = name, label = 1) => ({ f1, accuracy: f1, mode: "binary", num_classes: 2, positive_class: { label, name, in_data } });
  const bad = of(0.8, "vulnerable"), good = of(0.9, "safe");
  assert.deepEqual(column([bad, good, bad]), { about: "F1 of class 1 (vulnerable)", shown: ["0.800*", "0.900 class 1 (safe)", "0.800*"] });
  assert.deepEqual(column([bad, good]).shown, ["0.800", "0.900 class 1 (safe)"], "one of each");
  assert.deepEqual(column([bad, good], { show: "accuracy", name: "Accuracy" }).shown, ["0.800", "0.900*"], "accuracy has one meaning");
  const [, told] = r.readColumn([bad, good].map((summary) => ({ summary })), { show: "f1", name: "F1" }).cells;
  assert.match(told.remarks[0].text, /^The rest of the column is about class 1 \(vulnerable\), so /);
  // What the data calls the class counts, not what a model calls it, nor which number it has there.
  assert.deepEqual(column([of(0.8, "Vulnerable", "vuln"), of(0.9, "insecure", "vuln", 0)]).shown, ["0.800", "0.900*"]);
  const older = { f1: 0.7, positive_class: { label: 1, name: "clone" } }; // it was always about the class with the label 1
  assert.deepEqual(column([of(0.8, "clone", "1"), of(0.9, null, "1", 0), older]).shown, ["0.800", "0.900*", "0.700"]);
});

test("every doubt that a report can have is explained", () => {
  const guide = readFileSync(new URL("../../docs/CLI.md", import.meta.url), "utf8");
  const [, list] = /`doubt` is `null`, or one of these[^\n]*\n\n((?:- .*\n)+)/.exec(guide);
  assert.deepEqual([...list.matchAll(/^- `(\w+)`/gm)].map(([, word]) => word).sort(), Object.keys(r.DOUBTS).sort());
});

test("a column says which rows its scores rest on", () => {
  const read = (...summaries) => r.readColumn(summaries.map((summary) => ({ summary })), { show: "f1", name: "F1" });
  const of = (used, available, first = false) => ({ f1: 0.5, mode: "binary", n_examples: used, n_available: available, first_rows_only: first });
  assert.equal(read(of(120, 120)).rows, "120 rows");
  assert.equal(read(of(1, 1)).rows, "1 row");
  assert.equal(read(of(200, 2732)).rows, "200 random rows of 2,732");
  assert.equal(read(of(5000, 5000, true)).rows, "the first 5,000 rows");
  assert.equal(read(of(200, 5000, true)).rows, "200 random rows of the first 5,000");
  assert.equal(read(null, of(120, 120)).rows, "120 rows");
  assert.equal(read(null).rows, false, "nothing was scored yet");

  // The dataset has become longer since the second evaluation.
  const { rows, cells } = read(of(130, 130), of(120, 120), of(130, 130));
  assert.deepEqual([rows, cells.map((c) => c.fair)], ["130 rows", [true, false, true]]);
  assert.equal(cells[1].remarks[0].short, "120 rows");
  assert.match(cells[1].remarks[0].text, /^The rest of the column rests on 130 rows\. The test data has changed in between/);
  assert.equal(column([{ f1: 0.9, n_available: 5000, first_rows_only: true }]).shown[0], "0.900", "the head of the column says that");
});

test("a score leads to the notes of its report that the table does not tell", () => {
  // It counted them, and a note could be taken for another one that a remark explained.
  const sentences = JSON.parse(readFileSync(new URL("./engine_sentences.json", import.meta.url), "utf8"));
  const [told, behind] = ["told by the table of scores", "behind a remark of the table"].map((kind) => sentences[kind].map((s) => s.replaceAll("X", "12")));
  const read = (notes) => {
    const [cell] = r.readColumn([{ summary: { f1: 1, mode: "binary", notes } }], { show: "f1", name: "F1", length: 512 }).cells;
    return [cell.notes, cell.remarks.map((x) => x.short)];
  };
  const other = "rows.csv has a row without code (row 7). It is scored as empty code.";
  assert.deepEqual(read([other]), [[other], ["1 note"]]);
  for (const note of told) assert.deepEqual([read([note]), read([note, other])], [[[], []], [[other], ["2 notes"]]], note);
  for (const note of behind) assert.deepEqual([read([note]), read([note, other])], [[[note], []], [[note, other], ["2 notes"]]], "a copy of the table has it");
  assert.deepEqual(read(undefined), [[], []]);
  assert.deepEqual(r.readColumn([{ summary: null }], { show: "f1", name: "F1" }).cells[0].notes, []);
});

test("what a remark says about this page stays out of copies", () => {
  const remark = (summary) => r.readColumn([{ summary: { f1: 1, mode: "binary", n_examples: 9, ...summary } }, ...Array(2).fill({ summary: { f1: 1, mode: "binary", n_examples: 8 } })],
    { show: "f1", name: "F1", length: 512 }).cells[0].remarks[0];
  for (const [summary, here] of [[{ doubt: "swapped_labels" }, "Open the score to read what to do."], [{}, "Open the older one and run it again."],
    [{ n_examples: 8, mode: "macro" }, 'Under Settings, "Average over all classes" measures all of them in the same way.']]) {
    const found = remark(summary);
    assert.equal(found.here, here);
    assert.doesNotMatch(found.text, /Open the|Settings/);
    assert.equal(r.explain([found])[0][1], `${found.text} ${here}`, "the page says both");
  }
  assert.equal(remark({ n_examples: 8, notes: ["A note."] }).text, undefined, "only for this page: a copy has the note itself");
});

test("a score says when less was read, or when its report has notes", () => {
  const short = { f1: 0.5, max_length: 64 };
  assert.deepEqual(column([{ f1: 0.4 }, short]).shown, ["0.400", "0.500* up to 64 tokens"]);
  assert.deepEqual(column([short, short], { length: 64 }).shown, ["0.500*", "0.500*"], "as in the whole table: said once, below it");
  assert.deepEqual(column([{ ...short, notes: ["One.", "Two."] }, { f1: 0.4, notes: ["One."] }], { length: 64 }).shown, ["0.500* 2 notes", "0.400 1 note"]);
});

test("a table says what its scores are based on", () => {
  assert.equal(f.settingsInWords({ limit: null, maxLength: 512, metric: "auto" }), "no row limit, up to 512 tokens");
  assert.equal(f.settingsInWords({ limit: 1, maxLength: 1024, metric: "binary" }), "at most 1 random row, up to 1,024 tokens, class 1 only");
  assert.equal(f.settingsInWords({ limit: 2000, maxLength: 64, metric: "macro" }), "at most 2,000 random rows, up to 64 tokens, averaged over all classes");
  assert.equal(f.scoring({ limit: 9, maxLength: 64, metric: "auto" }), "up to 64 tokens", "how many rows there were is said for each column");
});

test("pasted addresses of Hugging Face are read by the rule of the command line", () => {
  const known = JSON.parse(readFileSync(new URL("./addresses.json", import.meta.url), "utf8")); // see tests/test_page_addresses.py
  const [model, dataset] = [r.typedModel, r.typedDataset];
  for (const [address, id] of Object.entries(known.models)) {
    assert.deepEqual(model(address), { id }, address);
    assert.deepEqual(dataset(address), { problem: "This is the address of a model, not of a dataset." }, address);
  }
  for (const [address, parts] of Object.entries(known.datasets)) {
    const usual = { subset: "", split: "test" };
    assert.deepEqual({ ...usual, ...dataset(address) }, { ...usual, ...parts }, address);
    assert.deepEqual(model(address), { problem: "This is the address of a dataset, not of a model." }, address);
  }
  for (const [address, [id, version]] of Object.entries(known.versions)) { // another model than the current one
    const [read, what] = /datasets/.test(address) ? [dataset, "upload its rows as a CSV file"] : [model, "upload its folder"];
    assert.equal(read(address).problem, `This address is about version ${version} of ${id}, and MergeSE only reads the current version `
      + `from Hugging Face. Download version ${version} and ${what}.`);
  }
  for (const [address, [id, part]] of Object.entries(known.inside)) { // it would stand for something else than it shows
    if (/datasets/.test(address)) assert.match(dataset(address).problem, new RegExp(`^This address is about ${part} in ${id}, .* upload the rows as a CSV file\\.$`));
    else assert.match(model(address).problem, new RegExp(`^This address is about the folder ${part} of ${id}, .* Download this folder and upload it\\.$`));
  }
  for (const address of known["other pages"]) {
    assert.match(model(address).problem, /^This address does not lead to a model\. /, address);
    assert.match(dataset(address).problem, /^This address does not lead to a dataset\. /, address);
  }
});

test("what a table remarks more than once is explained once", () => {
  const cut = { short: "up to 512 tokens", text: "The rest of longer code was cut off." };
  const alike = r.DOUBTS.one_label;
  assert.deepEqual(r.explain([alike, cut, alike, cut]), [["One label for all", alike.text], ["Up to 512 tokens", cut.text]]);
  assert.deepEqual(r.explain([]), []);
  const notes = [["One."], ["One.", "Two."]].map((all) => r.readColumn([{ summary: { f1: 0.5, notes: all } }], { show: "f1", name: "F1" }).cells[0].remarks[0]);
  assert.deepEqual(notes.map((remark) => remark.short), ["1 note", "2 notes"]);
  assert.deepEqual(r.explain(notes).map(([name]) => name), ["Notes"], "one line for both, which cannot be called '2 notes'");
});

test("the address of a dataset only speaks of the rows that it names", () => {
  const read = (end) => r.typedDataset(`https://huggingface.co/datasets/org/x${end}`);
  assert.deepEqual(read(""), { id: "org/x" }, "what is typed next to it stays");
  assert.deepEqual(read("/viewer/java"), { id: "org/x", subset: "java" });
  assert.deepEqual(read("/viewer/default/dev"), { id: "org/x", subset: "", split: "dev" }, "the subset that has no name");
  assert.deepEqual(read("#split=dev"), { id: "org/x", split: "dev" });
});

test("a name is a name, and other text is nothing", () => {
  for (const [text, id] of [[" microsoft/codebert-base ", "microsoft/codebert-base"], ["hf://microsoft/unixcoder-base", "microsoft/unixcoder-base"],
    ["org/x/", "org/x"], ["huggingface.co/org/x", "org/x"], ["www.hf.co/org/x/tree/main", "org/x"], ["roberta-base", "roberta-base"]]) {
    assert.deepEqual(r.typedModel(text), { id }, text);
  }
  for (const text of ["codebert", "../etc/passwd", "a/../b", "--help", "a b/c", "", "org/x/tree/v1", "org/x@v1", "https://example.org/org/x",
    "hf://datasets/org/x"]) {
    assert.deepEqual(r.typedModel(text), {}, text);
  }
  assert.deepEqual(r.typedDataset(" org/x "), { id: "org/x" }, "what is typed next to it stays");
  assert.deepEqual(r.typedDataset("hf-dataset://org/x#config=java#split=dev#columns=a,b"), { id: "org/x", subset: "java", split: "dev", columns: "a,b" });
  for (const text of ["glue", "roberta-base", "", "a b/c", "hf-dataset://glue"]) assert.deepEqual(r.typedDataset(text), {}, text);
});

test("the oldest models have a name without an owner", () => {
  for (const ref of ["roberta-base", "microsoft/codebert-base"]) assert.ok(r.isHubId(ref), ref);
  for (const ref of ["server://roberta-base", "/models/roberta-base", "job://3f2a/merged", "org/x/y", "org/a..b", "-x"]) assert.ok(!r.isHubId(ref), ref);
  const same = (a, b) => r.isBase(a, b, (ref) => ref);
  assert.ok(same("FacebookAI/roberta-base", "roberta-base") && same("roberta-base", "FacebookAI/roberta-base"));
  assert.ok(!same("roberta-base", "microsoft/codebert-base"));
});

test("the base is found from the models", () => {
  const [codebert, graph] = ["microsoft/codebert-base", "microsoft/graphcodebert-base"];
  assert.equal(r.suggestBase([codebert, codebert]), codebert);
  assert.equal(r.suggestBase([graph, codebert, codebert]), codebert, "most of them count");
  assert.equal(r.suggestBase([null, graph, codebert]), graph, "in a tie the first one");
  assert.equal(r.suggestBase([null, null]), null);
});

test("a base that no model names gets a warning, and the merge is not forbidden", () => {
  const seen = (entries, over) => r.checkMerge(merge(entries, over));
  const warning = (...args) => seen(...args).notes.find((n) => n.field === "base");
  const [a, b] = [model("a"), model("b")];
  const [silent, graph] = [model("s", { recorded_base: null }), model("g", { recorded_base: "microsoft/graphcodebert-base" })];
  const wrong = { base: "microsoft/unixcoder-base" };

  assert.match(warning([a, b], wrong).text, /^Your models say they were fine-tuned from microsoft\/codebert-base\. /);
  assert.equal(warning([a, b], wrong).use, "microsoft/codebert-base");
  assert.match(warning([silent, b], wrong).text, /^Model 2 says it was fine-tuned from microsoft\/codebert-base\. .* it can lose what it learned\.$/);
  assert.match(warning([silent, b, graph], wrong).text, /^Models 2 and 3 say they were fine-tuned from microsoft\/codebert-base and microsoft\/graphcodebert-base\. /);
  assert.deepEqual(seen([a, b], wrong).problems, []);
  const told = (first, second, ownBase) => warning([], { ...wrong, picked: [pick(first), { ...pick(second), ownBase }] }).text;
  assert.match(told(silent, silent, "org/x"), /^Model 2 was fine-tuned from org\/x\. /, "the person said so, and not the model");
  assert.match(told(a, b, "org/x"), /^Your models were fine-tuned from microsoft\/codebert-base and org\/x\. /);
  assert.match(told(silent, b, "microsoft/codebert-base"), /^Model 2 says it was fine-tuned from microsoft\/codebert-base\. /);

  assert.equal(warning([a, b]), undefined, "the right base");
  assert.equal(warning([graph, b]), undefined, "one of them names it");
  assert.equal(warning([silent, silent], wrong), undefined, "nothing is known");
  assert.equal(warning([a, b], { base: null }), undefined);
  assert.equal(warning([a, b], { ...wrong, method: "architecture" }), undefined, "Layer swap takes no base");
  const copy = (label) => ({ base: "upload://x", nameOf: (ref) => (ref === "upload://x" ? label : ref) });
  assert.equal(warning([a, b], copy("CodeBERT-base")), undefined, "an uploaded copy");
  assert.ok(warning([a, b], copy("java-base")));
  assert.ok(warning([a, b], { base: "somebody/codebert-base" }), "the model of somebody else, whatever its name");
  // The oldest models on Hugging Face were called roberta-base or gpt2. They still are, but have got an owner, too.
  const old = ["c", "d"].map((label) => model(label, { recorded_base: "roberta-base" }));
  for (const base of ["roberta-base", "FacebookAI/roberta-base"]) assert.equal(warning(old, { base }), undefined, base);
  assert.equal(warning([model("e", { recorded_base: "FacebookAI/roberta-base" })], { base: "roberta-base" }), undefined);
  assert.equal(warning(old).use, "roberta-base");

  // what somebody says about a model, and not the model itself
  const said = (ownBases, base = "microsoft/unixcoder-base") => r.checkMerge({ ...merge([], { base }),
    picked: [silent, b].map((entry, i) => ({ ...pick(entry), ownBase: ownBases[i] })) }).notes.find((n) => n.field === "base");
  assert.match(said(["lab/x"]).text, /^Your models were fine-tuned from lab\/x and microsoft\/codebert-base\. /);
  assert.match(said(["lab/x", r.ABOVE]).text, /^Model 1 was fine-tuned from lab\/x\. .* it can lose what it learned\.$/);
  assert.equal(said([null, r.ABOVE]), undefined);
  // The base may be a copy of the one that they name. That is for the person to say.
  assert.equal(warning([a, b], copy("java-base")).copy, true);
  assert.equal(warning([silent, b], copy("java-base")).copy, true);
  assert.equal(warning([a, graph], copy("java-base")).copy, false, "not of two models");
  assert.equal(said(["lab/x", r.ABOVE]).copy, false, "somebody has just said that it comes from another one");
  const accepted = (...which) => r.checkMerge({ ...merge([]), ...copy("java-base"),
    picked: [a, b].map((entry, i) => ({ ...pick(entry), accepted: which[i] ? "upload://x" : null })) }).notes[0].copy;
  assert.equal(accepted(true, true), false, "it is used like one already");
  assert.equal(accepted(true, false), true, "but not for the model that was added since then");
});

test("after a check, the panel says once that no model comes from the base", () => {
  const warned = (verdict, other = model("b")) => r.checkMerge(merge([model("a"), other], { base: "microsoft/unixcoder-base", verdict }))
    .notes.filter((n) => n.field === "base").map((n) => (n.said ? "at the base" : "at the base and in the panel"));
  assert.deepEqual(warned(null), ["at the base and in the panel"]);
  assert.deepEqual(warned("RISKY"), ["at the base"], "the check says it in the panel");
  assert.deepEqual(warned("COMPATIBLE"), [], "it has compared the weights: this is the same base under another name");
  assert.deepEqual(warned("COMPATIBLE", model("s", { recorded_base: null })), ["at the base and in the panel"],
    "it does not know where one of them comes from");
  assert.deepEqual(warned("INCOMPATIBLE", model("s", { recorded_base: null })), ["at the base"], "there will be no result");
});

test("the vocabulary of the base counts, too", () => {
  const words = (entries, over) => r.checkMerge(merge(entries, over)).notes.map((n) => n.text).filter((t) => /vocabular/.test(t));
  const base = (vocab_size) => ({ baseEntry: { ref: "microsoft/codebert-base", label: "microsoft/codebert-base", model: { ...model("x").model, vocab_size } } });
  const [a, b, u] = [model("a"), model("b"), model("u", { vocab_size: 51416 })];
  assert.deepEqual(words([a, b], base(50265)), []);
  assert.match(words([a, b], base(51416))[0], /than the base/);
  assert.match(words([a, u], base(50265))[0], /^These models read code with different vocabularies/);
  assert.deepEqual(words([a, b], { ...base(51416), method: "architecture" }), [], "Layer swap takes no base");
});

test("a good merge has no problems and merges the classifiers", () => {
  const c = r.checkMerge(merge([model("a"), model("b")]));
  assert.deepEqual(c.problems, []);
  assert.equal(c.classifier, "merged");
});

test("mistakes are caught next to the field they belong to", () => {
  const a = model("a");
  const texts = (...m) => r.checkMerge(merge(...m)).problems.map((p) => p.text);
  assert.deepEqual(fields(r.checkMerge(merge([a, a]))), ["model-1"]);
  assert.deepEqual(texts([model("b"), a, a]), ["This is the same model as model 2."]);
  assert.deepEqual(fields(r.checkMerge(merge([a, model("b", { num_hidden_layers: 6 })]))), ["model-1"]);
  assert.match(r.checkMerge(merge([a, model("b", { num_hidden_layers: 1 })])).problems[0].text, /^b has 1 layer, a has 12\. /);
  assert.deepEqual(fields(r.checkMerge(merge([a, model("b")], { base: null }))), ["base"]);
  assert.deepEqual(fields(r.checkMerge(merge([a, model("b")], { base: a.ref }))), ["base"]);
  assert.match(texts([model("b"), a], { base: a.ref })[0], /not one of the fine-tuned ones \(model 2\)\.$/);
  const small = { base: "server://small", baseEntry: model("small", { num_hidden_layers: 6 }) };
  assert.deepEqual(texts([a, model("b")], small), ["This base has a different shape than a, so it cannot be its starting point."]);
  assert.deepEqual(texts([a, model("b")], { base: "server://same", baseEntry: model("same") }), []);
  const empty = merge([]); empty.picked = [0, 1, 2].map(() => ({ ref: null, weight: 1, entry: null }));
  assert.deepEqual(r.checkMerge(empty).problems.map((p) => [p.field, p.text]),
    [["model-0", "Pick model 1."], ["model-1", "Pick model 2."], ["model-2", "Pick model 3 or remove the row."]]);
  const zero = merge([a, model("b")]); zero.picked.forEach((p) => { p.weight = 0; });
  assert.deepEqual(fields(r.checkMerge(zero)), ["weight-0"]);
  for (const bad of [NaN, -0.5, Infinity]) {
    const m = merge([a, model("b")]); m.picked[1].weight = bad;
    assert.deepEqual(fields(r.checkMerge(m)), ["weight-1"], String(bad));
  }
  assert.deepEqual(fields(r.checkMerge(merge([a, model("b")], { settings: { ...r.initialSettings(), trim_percentile: 120 } }))), ["trim_percentile"]);
  // A setting of another method must not block this one.
  assert.deepEqual(fields(r.checkMerge(merge([a, model("b")], { settings: { ...r.initialSettings(), wudi_steps: -1 } }))), []);
});

const bare = { has_head: false, head_kind: null, num_labels: null };

test("different or missing classifiers mean an encoder-only merge, said in words", () => {
  const seen = (...models) => { const c = r.checkMerge(merge(models)); return [c.classifier, c.notes.map((n) => n.text).join(" ")]; };
  const borrow = "To score it later, borrow the classifier of one of these models.";
  assert.deepEqual(seen(model("a"), model("b", { num_labels: 10 })),
    [null, `These models sort code into different numbers of classes, so only the shared encoder is merged. ${borrow}`]);
  assert.deepEqual(seen(model("a"), model("b", bare)), [null, `b has no trained classifier, so only the shared encoder is merged. ${borrow}`]);
  assert.deepEqual(seen(model("a"), model("b", { head_kind: "inside" }), model("c")),
    [null, `b has its classifier inside the model, a and c in a separate file, so only the shared encoder is merged. ${borrow}`]);
  assert.deepEqual(seen(model("a", bare), model("b", bare)),
    [null, "These models have no trained classifier, so the result has none either and cannot be scored by itself."]);
  for (const unknown of [{ has_head: null, head_kind: null }, { num_labels: null }]) assert.deepEqual(seen(model("a"), model("b", unknown)), [null, ""]);
  assert.match(seen(model("a"), model("u", { vocab_size: 51416 }))[1], /^These models read code with different vocabularies/);
  // The page does not speak for a model that it does not know.
  const other = { ref: "hub/other", label: "other" };
  assert.deepEqual(seen(model("a", bare), other), [null, `a has no trained classifier, so only the shared encoder is merged. ${borrow}`]);
  for (const models of [[model("a"), other], [model("a", bare)]]) assert.deepEqual(seen(...models), [null, ""]);
});

test("nothing is said about the result of models that cannot be merged", () => {
  const other = { num_labels: 10, vocab_size: 1, ...bare };
  const seen = (b, over) => {
    const c = r.checkMerge(merge([model("a"), b], over));
    assert.ok(c.problems.every((p) => p.atOnce), "nobody has to touch a field first");
    return [c.fits, c.classifier, c.notes.map((n) => n.text)];
  };
  assert.deepEqual(seen(model("b", { num_hidden_layers: 6 })), [false, null, []], "it has as many classes and words as the other one");
  assert.deepEqual(seen(model("b", { ...other, hidden_size: 32 })), [false, null, []]);
  assert.deepEqual(seen(model("b"), { baseEntry: model("small", { hidden_size: 32, vocab_size: 1 }) }), [false, null, []]);
  assert.deepEqual(seen(model("b"), { verdict: "INCOMPATIBLE" }).slice(0, 2), [false, null]);
  assert.equal(seen(model("b", other))[0], true);
  assert.equal(seen(model("b", other))[2].length, 2, "about the classifiers and the vocabulary");
  assert.equal(seen({ ref: "hub/other", label: "other" })[0], true, "nobody knows");
});

test("a model with the weight 0 is left out of the merge, so it does not matter what it is like", () => {
  const odd = (over) => model("odd", { num_labels: 10, vocab_size: 1, recorded_base: "somebody/else", ...over });
  const seen = (weight, method, over) => {
    const m = merge([model("a", { recorded_base: null }), model("b", { recorded_base: null }), odd(over)], { method });
    m.picked[2].weight = weight;
    const { problems, notes, classifier } = r.checkMerge(m);
    return [problems.map((p) => p.field), notes.length, classifier];
  };
  assert.deepEqual(seen(1, "ties"), [[], 3, null], "the base, the classifiers and the vocabulary");
  assert.deepEqual(seen(0, "ties"), [[], 0, "merged"]);
  assert.deepEqual(seen(0, "ties", { num_hidden_layers: 6 }), [[], 0, "merged"]);
  assert.deepEqual(seen(0, "architecture", { num_hidden_layers: 6 })[0], ["model-2", "eval_data"], "Layer swap has no weights");
});

test("many models at once get a warning about memory", () => {
  const many = (count) => r.checkMerge(merge(Array.from({ length: count }, (_, i) => model(`m${i}`)))).notes.map((n) => n.text);
  assert.deepEqual([many(6), many(7)], [[], ["Merging this many models needs a lot of memory and may be stopped."]]);
});

test("a base with a classifier gives it to the result when those of the models are not merged", () => {
  const mixed = [model("a"), model("b", { num_labels: 10 })];
  const texts = (entries, over) => r.checkMerge(merge(entries, over)).notes.map((n) => n.text);
  for (const kept of [texts(mixed, { baseEntry: model("tuned") }), texts([model("a", bare), model("b", bare)], { baseEntry: model("tuned") }),
    texts([model("a"), model("b")], { baseEntry: model("tuned"), encoderOnly: true })]) {
    assert.match(kept.join(" "), /only the shared encoder is merged\. The result keeps the classifier of the base\.$/i);
  }
  assert.match(texts(mixed, { baseEntry: model("plain", bare) })[0], /borrow the classifier of one of these models\.$/);
});

test("layer swap keeps the classifier of model 1, whatever the others have", () => {
  const swap = (entries, over) => { const c = r.checkMerge(merge(entries, { method: "architecture", base: null, ...over })); return [c.classifier, c.notes]; };
  for (const other of [model("b"), model("b", { num_labels: 10 }), model("b", bare), model("b", { head_kind: "inside" })]) {
    assert.deepEqual(swap([model("a"), other]), ["first", []]);
    assert.deepEqual(swap([model("a"), other], { encoderOnly: true }), ["first", []], "a choice for the other methods");
  }
  assert.equal(swap([model("a", bare), model("b")])[0], null, "it is refused");
});

test("what a compatibility check said takes the place of the page's own guesses", () => {
  const after = (verdict, over = {}) => {
    const c = r.checkMerge(merge([model("a", { vocab_size: 1 }), model("b", { head_kind: "inside" })], { verdict, ...over }));
    return [c.classifier, c.notes.map((n) => n.text)];
  };
  assert.equal(after(null)[1].length, 2, "the classifiers and the vocabulary");
  for (const verdict of ["COMPATIBLE", "RISKY", "INCOMPATIBLE"]) assert.deepEqual(after(verdict), [null, []]);
  assert.match(after("RISKY", { encoderOnly: true })[1][0], /^Only the shared encoder is merged/, "the person wants it like this");
  assert.deepEqual(after("INCOMPATIBLE", { encoderOnly: true }), [null, []], "there will be no result");
  assert.equal(after("RISKY", { method: "architecture" })[0], "first");
  assert.equal(after("INCOMPATIBLE", { method: "architecture" })[0], null);
});

test("layer swap starts from model 1 and needs data", () => {
  const m = merge([model("a"), model("b")], { method: "architecture", base: null });
  assert.deepEqual(fields(r.checkMerge(m)), ["eval_data"]);
  m.settings.eval_data = "bundled://bigclonebench";
  assert.deepEqual(fields(r.checkMerge(m)), []);
  assert.equal(r.mergeBody(m).base, "server://a");
});

test("the request carries only what the method uses", () => {
  const m = merge([model("a"), model("b")]);
  assert.deepEqual(r.mergeBody(m), { models: ["server://a", "server://b"], base: "microsoft/codebert-base", method: "ties", trim_percentile: 20 });
  m.picked.forEach((p) => { p.weight = 2; });
  assert.ok(!("weights" in r.mergeBody(m)), "the same weight for all is no weight");
  Object.assign(m.picked[0], { weight: 1 });
  Object.assign(m.picked[1], { weight: 0.5 });
  m.sourceBases = [null, "microsoft/graphcodebert-base"];
  const body = r.mergeBody(m);
  assert.deepEqual(body.weights, [1, 0.5]);
  assert.deepEqual(body.source_bases, [null, "microsoft/graphcodebert-base"]);
});

test("a check measures each model from the same base as the merge", () => {
  const m = merge([model("a"), model("b")], { sourceBases: [null, "microsoft/graphcodebert-base"] });
  const { models, base, source_bases } = r.mergeBody(m);
  assert.deepEqual(r.checkBody(m), { models, base, source_bases });
  assert.deepEqual(r.checkBody({ ...m, sourceBases: [null, null] }), { models, base });
  assert.deepEqual(r.checkBody({ ...m, method: "architecture" }), { models }, "Layer swap takes no base");
  Object.assign(m, { picked: [pick(model("c"), 0), ...m.picked], sourceBases: ["org/x", ...m.sourceBases] });
  assert.deepEqual(r.checkBody(m), { models, base, source_bases }, "a model with the weight 0 takes no part");
  assert.equal(r.checkBody({ ...m, method: "architecture" }).models.length, 3, "Layer swap has no weights");
});

test("a check leaves out what the merge leaves out", () => {
  const m = merge([model("a"), model("b"), model("c")], { sourceBases: [null, "x", "y"] });
  m.picked[1].weight = 0;
  assert.deepEqual(r.checkBody(m), { models: ["server://a", "server://c"], base: "microsoft/codebert-base", source_bases: [null, "y"] });
  assert.deepEqual(r.checkMerge(m).parts.map((p) => p.i), [0, 2], "their places in the form");
  assert.ok(!("source_bases" in r.checkBody({ ...m, sourceBases: [null, "x", null] })), "a base of the one left out");
  assert.equal(r.checkBody({ ...m, method: "architecture" }).models.length, 3, "Layer swap has no weights");
});

test("the answer of a check is about these models and these bases only", () => {
  const check = { models: ["a", "b"], base: "x", source_bases: [null, "y"] };
  const same = (over) => r.checkKey(check) === r.checkKey({ ...check, ...over });
  assert.ok(same({ models: ["b", "a"], source_bases: ["y", null] }), "in any order");
  assert.ok(same({ source_bases: ["x", "y"], name: "a job may have a name" }), "null stands for the base");
  for (const other of [{ source_bases: undefined }, { source_bases: ["y", null] }, { source_bases: ["y", "y"] }, { base: "y" },
    { base: undefined, source_bases: undefined }, { models: ["a", "c"] }, { models: ["a", "b", "c"], source_bases: [null, "y", null] }]) {
    assert.ok(!same(other), JSON.stringify(other));
  }
  for (const nothing of [null, ""]) { // what other programs send for what they do not give
    assert.equal(r.checkKey({ models: ["a", "b"], base: nothing, source_bases: null }), r.checkKey({ models: ["a", "b"] }));
  }
});

test("the weights of a merge are numbers, however they were sent", () => {
  const read = (weights) => r.weightsOf({ models: ["a", "b"], weights });
  for (const sent of [[1, 0.5], "1,0.5"]) assert.deepEqual(read(sent), [1, 0.5]);
  for (const nothing of [undefined, null, ""]) assert.deepEqual(read(nothing), [1, 1]);
});

test("a model is measured from the pre-trained model that it names, unless somebody wants it otherwise", () => {
  const names = { "upload://1": "CodeBERT-Java", "upload://2": "our own base" };
  const entry = model("a", { recorded_base: "my-lab/codebert-java" });
  let pretrained = () => true;
  const from = (base, over = {}, it = entry) => r.ownBases([{ ...pick(it), ...over }], base, (ref) => names[ref] || ref, pretrained)[0]; // null = `base`
  assert.equal(from("microsoft/codebert-base"), "my-lab/codebert-java");
  assert.equal(from("my-lab/codebert-java"), null);
  assert.equal(from("upload://1"), null, "an upload of the same model has no owner in its name");
  assert.equal(from("upload://2"), "my-lab/codebert-java");
  assert.equal(from(null), null);
  assert.equal(from("microsoft/codebert-base", {}, model("b", { recorded_base: null })), null);
  assert.equal(from("microsoft/codebert-base", { entry: null }), null, "nothing is known about the model");
  // what somebody says about the model
  assert.equal(from("upload://2", { ownBase: "upload://2" }), null);
  assert.equal(from("microsoft/codebert-base", { ownBase: "upload://2" }), "upload://2");
  assert.equal(from("upload://1", { ownBase: "my-lab/codebert-java" }), null, "that is only what the model says, too");
  for (const base of ["microsoft/codebert-base", "upload://2"]) assert.equal(from(base, { ownBase: r.ABOVE }), null, "whichever it is");
  // an earlier merge measured it from its base, which is no reason to do the same with another base
  assert.equal(from("upload://2", { accepted: "upload://2" }), null);
  assert.equal(from("microsoft/codebert-base", { accepted: "upload://2" }), "my-lab/codebert-java");

  // It may be a fine-tuned model. Everything that this one had learned would be left out of the merge.
  pretrained = (name) => name !== "my-lab/codebert-java";
  for (const base of ["microsoft/codebert-base", "upload://1", "upload://2"]) assert.equal(from(base), null, base);
  assert.equal(from("microsoft/codebert-base", { ownBase: "my-lab/codebert-java" }), "my-lab/codebert-java", "somebody knows it");
  assert.equal(from("upload://1", { ownBase: "my-lab/codebert-java" }), null);
  assert.equal(from("microsoft/codebert-base", { ownBase: "upload://2" }), "upload://2");
});

test("the library knows some pre-trained models", () => {
  const library = { suggestions: ["microsoft/codebert-base", "microsoft/graphcodebert-base"].map((ref) => ({ ref, label: ref, model: null })),
    uploads: [{ ...model("1", bare), ref: "upload://1", label: "Java-Base" }], server: [model("c-base", bare), model("detector"), model("unknown", { has_head: null })],
    jobs: [{ ...model("2", bare), ref: "job://2/merged", label: "merged" }] };
  const nameOf = (ref) => Object.values(library).flat().find((m) => m.ref === ref).label;
  const known = (name) => r.isPretrained(name, library, nameOf);
  for (const name of ["microsoft/graphcodebert-base", "my-lab/java-base", "my-lab/c-base"]) assert.ok(known(name), name);
  assert.ok(!known("my-lab/detector"), "it has a classifier, so it was fine-tuned");
  assert.ok(!known("my-lab/unknown"), "the files do not tell");
  assert.ok(!known("my-lab/merged"), "an encoder that was merged here has no classifier either");
  assert.ok(!known("my-lab/graphcodebert-base"), "the model of somebody else, whatever its name");
});

test("numbers are read the way people write them", () => {
  const read = (kind, ...texts) => texts.map((t) => r.readNumber(t, kind));
  assert.deepEqual(read("number", "0.5", "0,5", ",5", " 2 ", "3.", "1e-5", "1,5E-3"), [0.5, 0.5, 0.5, 2, 3, 0.00001, 0.0015]);
  assert.deepEqual(read("int", "300", "1e3"), [300, 1000]);
  // Everything else stays the text that it is and gets a message, also what is a thousand for one and 1 for another.
  for (const t of ["", "abc", "0,5,3", "1.234,5", "0x10", "50%", "Infinity", "-1"]) assert.equal(r.readNumber(t, "number"), t);
  for (const t of ["1,000", "1.000", "2.5"]) assert.equal(r.readNumber(t, "int"), t);
  const m = merge([model("a"), model("b")]);
  m.picked[0].weight = "0,5,3";
  m.settings.trim_percentile = "0x10";
  assert.deepEqual(fields(r.checkMerge(m)), ["weight-0", "trim_percentile"]);
});

test("files get the names that the server gives them", () => {
  const known = JSON.parse(readFileSync(new URL("./file_names.json", import.meta.url), "utf8")); // see tests/test_server_jobs.py
  for (const [name, file] of Object.entries(known)) assert.equal(r.slug(name), file, name);
});

test("the command is written like the one of the server", () => {
  const command = (m, labels = {}) => r.mergeCommand(r.mergeBody(m), (ref) => labels[ref] || ref).split(" \\\n    ");
  const m = merge([model("a"), { ref: "upload://1", label: "" }], { method: "dare-ties", name: "first try", sourceBases: [null, "microsoft/graphcodebert-base"], encoderOnly: true });
  m.picked[1].weight = 0.5;
  assert.deepEqual(command(m, { "upload://1": "my model; rm -rf" }), ["mergese merge ./a ./my-model-rm-rf", "--base microsoft/codebert-base",
    "--method dare-ties", "--source-base -", "--source-base microsoft/graphcodebert-base", "--weights 1,0.5", "--encoder-only",
    "--trim-percentile 20", "--drop-rate 0.3", "--seed 42", "--output merged"]);

  const old = merge([model("a"), model("b")], { base: "roberta-base", sourceBases: [null, "/models/our base"] });
  assert.deepEqual(command(old).slice(1, 5), ["--base roberta-base", "--method ties", "--source-base -", "--source-base '/models/our base'"]);

  // Every model has a name of its own. Data that people have on their computers, too, keeps its address.
  const swap = merge(["upload://1", "upload://2", "job://7/merged", "lab/x.y"].map((ref) => ({ ref })), { method: "architecture", base: null });
  const names = { "upload://1": "Détecteur Java", "upload://2": "detecteur/Java!", "job://7/merged": "合併" };
  const data = (ref, label) => { swap.settings.eval_data = ref; return command(swap, { ...names, [ref]: label }); };
  assert.equal(data("bundled://bigclonebench", "BigCloneBench (sample)")[0], "mergese merge './Détecteur-Java' ./detecteur-Java './合併' lab/x.y");
  assert.equal(data("bundled://bigclonebench", "BigCloneBench (sample)")[3], "--eval-data bundled://bigclonebench");
  assert.equal(data("hf-dataset://lab/pairs#split=test", "lab/pairs (test)")[3], "--eval-data 'hf-dataset://lab/pairs#split=test'");
  assert.equal(data("dataset://3", "My rows (2).CSV")[3], "--eval-data ./My-rows-2.csv");
  assert.equal(data("server-dataset://bench/clones.csv", "clones")[3], "--eval-data ./clones.csv");
  // The operator of a server may offer other samples, and even give one of them the name of ours.
  for (const [ref, name] of [["bundled://bigclonebench", "./bigclonebench.csv"], ["bundled://java/python", "./java-python.csv"]]) {
    swap.settings.eval_data = ref;
    assert.ok(r.mergeCommand(r.mergeBody(swap), (x) => x, (x) => x === ref).includes(`--eval-data ${name} `), name);
    assert.ok(r.mergeCommand(r.mergeBody(swap), (x) => x).includes(`--eval-data ${ref} `));
  }
  Object.assign(names, { "upload://2": "Détecteur (Java)", "job://7/merged": "😀" });
  assert.equal(data("", "")[0], "mergese merge './Détecteur-Java' './Détecteur-Java-2' ./job-7 lab/x.y");
  for (const ref of ["upload://1", "upload://2", "job://7/merged"]) names[ref] = `${"x".repeat(60)} trained with seed ${ref}`;
  const cut = "x".repeat(60);
  assert.equal(data("", "")[0], `mergese merge ./${cut} ./${cut}-2 ./${cut}-3 lab/x.y`, "long names are cut, and stay different");
  assert.equal(data("", "")[3], "--eval-data DATA.csv");
});

test("the form names what is still missing in the command", () => {
  const m = merge([], { base: null, picked: [pick(model("a")), { ref: null, weight: 1, entry: null }] });
  assert.match(r.mergeCommand(r.mergeBody(m), (ref) => ref), /^mergese merge \.\/a MODEL \\\n {4}--base BASE \\/);
});

test("only evaluations scored the same way share a column", () => {
  const p = { model: "m", dataset_ref: "d", max_length: 512 };
  assert.equal(r.evalKey(p), r.evalKey({ ...p, limit: 0, metric: "auto", head_from: null, batch_size: 8 }));
  assert.equal(r.evalKey(p), r.evalKey({ ...p, max_length: undefined }), "512 tokens unless somebody says otherwise");
  for (const limit of [1, 50]) assert.notEqual(r.evalKey(p), r.evalKey({ ...p, limit }));
  assert.notEqual(r.evalKey(p), r.evalKey({ ...p, max_length: 256 }));
  assert.notEqual(r.evalKey(p), r.evalKey({ ...p, head_from: "server://a" }));
  assert.notEqual(r.evalKey({ ...p, head_from: "server://b" }), r.evalKey({ ...p, head_from: "server://a" }));
  assert.notEqual(r.evalKey(p), r.evalKey({ ...p, metric: "macro" }));
});

test("a limit that leaves out no row is none", () => {
  const p = { model: "m", dataset_ref: "d" };
  for (const limit of [200, 201, 5000]) assert.equal(r.evalKey({ ...p, limit }, 200), r.evalKey(p, 200));
  assert.notEqual(r.evalKey({ ...p, limit: 199 }, 200), r.evalKey(p, 200));
  assert.notEqual(r.evalKey({ ...p, limit: 5000 }), r.evalKey(p), "nobody knows how many rows there are");
});

test("scores that were made with other settings are found", () => {
  const ask = (model, dataset_ref, over = {}) => ({ model, dataset_ref, max_length: 512, batch_size: 16, metric: "auto", ...over });
  const rows = { short: 200, long: 3000 };
  const other = (requests, done) => r.madeOtherwise(requests, done, (p) => r.evalKey(p, rows[p.dataset_ref]));
  const cells = [ask("a", "short"), ask("b", "short"), ask("a", "long")];
  assert.equal(other(cells, []), null);
  assert.equal(other([], [ask("a", "short")]), null, "all places have a score");
  assert.equal(other(cells, [ask("c", "short", { max_length: 64 })]), null, "of another model");
  assert.equal(other([ask("a", "short", { head_from: "x" })], [ask("a", "short", { head_from: "y", max_length: 64 })]), null, "with another classifier");
  assert.deepEqual(other(cells, [ask("a", "short", { max_length: 64, limit: 20 })]), { settings: { limit: 20, maxLength: 64, metric: "auto" }, count: 1 });
  // The settings with the most scores, and the newest if there are as many. A limit of 500 is one only for the long data.
  const few = { max_length: 64 }, macro = { metric: "macro" }, some = { limit: 500, max_length: 128 };
  assert.equal(other(cells, [ask("a", "short", few), ask("a", "short", macro), ask("b", "short", macro)]).settings.metric, "macro");
  assert.equal(other(cells, [ask("a", "short", few), ask("b", "short", macro)]).settings.maxLength, 64);
  assert.deepEqual(other(cells, [ask("a", "long", some), ask("a", "short", { max_length: 128 }), ask("b", "short", { max_length: 128 })]),
    { settings: { limit: 500, maxLength: 128, metric: "auto" }, count: 3 });
});

test("a layer swap starts from its base, also if that is not among its models", () => {
  const swap = (base, ...models) => r.sourcesOf({ method: "architecture", base, models });
  assert.deepEqual(swap("a", "a", "b"), ["a", "b"]);
  assert.deepEqual(swap("b", "a", "b"), ["b", "a"]);
  assert.deepEqual(swap("c", "a", "b"), ["c", "a", "b"]);
  assert.deepEqual(r.sourcesOf({ method: "ties", base: "c", models: ["a", "b"] }), ["a", "b"], "the base of all others was not trained");
});

test("an address that cannot be used is explained at its field", () => {
  const problem = "This is the address of a dataset, not of a model.";
  const wrong = { ref: null, weight: 1, entry: null, problem };
  const texts = (over) => r.checkMerge(merge([model("a"), model("b")], over)).problems;
  assert.deepEqual(texts({ picked: [pick(model("a")), wrong] }), [{ field: "model-1", text: problem }]);
  assert.deepEqual(texts({ base: null, baseProblem: problem }), [{ field: "base", text: problem }]);
  const early = texts({ base: null, baseProblem: problem, picked: [pick(model("a")), { ref: null, weight: 1 }] });
  assert.deepEqual(early.map((p) => p.field), ["model-1", "base"], "also before all models are picked");
  // The base of one model, and the labelled data
  const [a, b] = ["a", "b"].map((name) => pick(model(name)));
  assert.deepEqual(texts({ picked: [a, { ...b, ownProblem: "Pick the base of model 2." }] }), [{ field: "source-1", text: "Pick the base of model 2.", atOnce: true }]);
  assert.deepEqual(texts({ method: "architecture", dataProblem: problem }), [{ field: "eval_data", text: problem }]);
});

test("a merge names models and data that were removed from the server", () => {
  const settings = { ...r.initialSettings(), eval_data: "dataset://d" };
  const gone = (ref) => /^(upload|dataset):/.test(ref);
  const problems = (method) => r.checkMerge(merge([], { base: "upload://b", method, settings, gone,
    picked: [{ ref: "upload://a", weight: 1, entry: null }, pick(model("b"))] })).problems;
  assert.deepEqual(problems("ties").map((p) => p.field), ["model-0", "base"]);
  assert.deepEqual(problems("architecture").map((p) => p.field), ["model-0", "eval_data"]);
  for (const p of [...problems("ties"), ...problems("architecture")]) {
    assert.match(p.text, p.field === "eval_data" ? /^This test data is no longer on the server\./ : /^This model is no longer on the server\./);
    assert.ok(p.atOnce, "nobody has to touch the field first");
  }
});

test("layer swap ignores weights", () => {
  const { problems } = r.checkMerge(merge([], { base: null, method: "architecture",
    picked: [pick(model("a"), NaN), pick(model("b"), 0)],
    settings: { ...r.initialSettings(), eval_data: "bundled://x" } }));
  assert.deepEqual(problems, []);
});

test("evaluation is refused only when it cannot work", () => {
  const two = { label_counts: { 0: 5, 1: 5 } };
  const three = { label_counts: { 0: 5, 1: 5, 2: 5 } };
  const bare = model("bare", { has_head: false, num_labels: null });
  assert.equal(r.evalProblem(model("a"), two), null);
  assert.equal(r.evalProblem(null, three), null, "nothing known: let the server decide");
  for (const unknown of [{}, null]) assert.equal(r.evalProblem(model("a"), unknown), null);
  assert.equal(r.evalProblem(model("a"), three).text, "This data has a label 2, but the model only knows 2 classes (0 to 1).");
  assert.match(r.evalProblem(bare, two).text, /no classifier/);
  assert.equal(r.evalProblem(bare, two, model("a")), null);
  assert.match(r.evalProblem(bare, three, model("a")).text, /label 2/);
  assert.match(r.evalProblem(bare, two, model("wide", { hidden_size: 1024 })).text, /width 1024/);
  assert.match(r.evalProblem(model("a", { label_names: null }), { ...three, label_names: null }).text, /label 2/);
  const single = model("regressor", { num_labels: 1 });
  assert.match(r.evalProblem(single, two).text, /^This model has a single output/);
  assert.match(r.evalProblem(single, {}).text, /^This model has a single output/, "whatever the data is");
  assert.match(r.evalProblem(bare, two, single).text, /^The classifier of regressor has a single output/);
  // A higher number can be right if a class of the model is called like that, or if both sides have names for their classes.
  const numbers = model("weaknesses", { label_names: { 0: "79.0", 1: "89.0" } });
  assert.equal(r.evalProblem(numbers, { label_counts: { 79: 5, 89: 5 } }), null);
  assert.equal(r.evalProblem(model("years", { label_names: { 0: "0", 1: "1999" } }), { label_counts: { 0: 5, 1999: 5 } }), null);
  assert.equal(r.evalProblem(bare, { label_counts: { 79: 5, 89: 5 } }, numbers), null);
  const named = model("detector", { label_names: { 0: "safe", 1: "vulnerable" } });
  const others = { label_counts: { 3: 5, 7: 5 }, label_names: { 3: "Safe", 7: "Vulnerable" } };
  assert.equal(r.evalProblem(named, others), null);
  assert.match(r.evalProblem(model("a"), others).text, /label 7.*2 classes/, "only the data has names");
  assert.match(r.evalProblem(named, { ...others, label_names: null }).text, /label 7.*2 classes/, "only the model has names");
  assert.match(r.evalProblem(named, { ...three, label_names: { 0: "safe", 1: "vulnerable", 2: "other" } }).text, /3 classes.*2 classes/);
});

test("an export says where the classifier goes, if that is known", () => {
  assert.match(r.classifierInExport({ has_head: true, head_kind: "separate" }), /in a file of its own.*Python code that loads both/);
  assert.match(r.classifierInExport({ has_head: true, head_kind: "inside" }), /part of the export/);
  assert.match(r.classifierInExport({ has_head: false, head_kind: null }), /no classifier/);
  for (const unknown of [{ has_head: null, head_kind: null }, {}, null]) assert.equal(r.classifierInExport(unknown), "");
});

test("times in lists are short", () => {
  const now = new Date(2026, 11, 25, 15, 0).getTime() / 1000;
  const at = (...d) => new Date(...d).getTime() / 1000;
  assert.equal(f.when(now - 600, now), "10 min ago");
  assert.equal(f.when(at(2026, 11, 25, 9, 5), now), "09:05");
  assert.equal(f.when(at(2026, 11, 24, 9, 5), now), "yesterday");
  assert.equal(f.when(at(2026, 11, 3, 9, 5), now), f.ago(at(2026, 11, 3, 9, 5), now).split(" at ")[0]);
});

test("a number never gets separated from its unit", () => {
  for (const text of [format.bytes(5e8), format.duration(130), format.timeLeft(1e4, 0)]) assert.doesNotMatch(text, / /);
});

test("several merges of the same models can be compared in one table", () => {
  const start = { models: [{ ref: "old", head: null }], data: ["d1"], metric: "auto" };
  const first = r.extendTable(start, { models: ["merge-1", "a", "b"], fresh: true });
  assert.deepEqual(first.models.map((m) => m.ref), ["merge-1", "a", "b"], "another comparison starts over");
  assert.deepEqual(first.data, ["d1"], "but on the same test data");
  const second = r.extendTable(first, { models: ["merge-2", "a", "b"], fresh: true });
  assert.deepEqual(second.models.map((m) => m.ref), ["merge-1", "a", "b", "merge-2"]);
});

test("adding to the table keeps what is there and never repeats it", () => {
  const start = { models: [{ ref: "a", head: null }], data: ["d1"], metric: "auto" };
  const next = r.extendTable(start, { models: ["a", { ref: "a", head: null }, "c"], data: ["d1", "d2"], settings: { metric: "macro" } });
  assert.deepEqual(next, { models: [{ ref: "a", head: null }, { ref: "c", head: null }], data: ["d1", "d2"], metric: "macro" });
  assert.deepEqual(start, { models: [{ ref: "a", head: null }], data: ["d1"], metric: "auto" }, "the old table is not changed");
});

test("the same model with another classifier is another row", () => {
  const lacksHead = (ref) => ref === "encoder";
  const row = (text) => { const [ref, head = null] = text.split(" < "); return { ref, head }; };
  const add = (rows, ...models) => r.extendTable({ models: rows.map(row), data: [] }, { models }, lacksHead).models
    .map((m) => [m.ref, m.head].filter(Boolean).join(" < "));
  const start = ["encoder < a", "a", "b"];
  assert.deepEqual(add(start, row("encoder < b")), ["encoder < a", "encoder < b", "a", "b"], "next to the first one");
  assert.deepEqual(add(start, row("encoder")), ["encoder < a", "encoder", "a", "b"], "its classifier is still to be chosen");
  for (const there of ["encoder < a", "a"]) assert.deepEqual(add(start, row(there)), start, "no row twice");
  assert.deepEqual(add(["encoder < a", "encoder < b"], row("encoder < a")), ["encoder < a", "encoder < b"], "nor with several classifiers");
  assert.deepEqual(add(start, "encoder", "a"), start, "any row will do for a model that is only named");
  assert.deepEqual(add(["encoder", "a"], row("encoder < b")), ["encoder < b", "a"], "what still has no classifier takes this one");
  assert.deepEqual(add(["a", "b"], row("a < b")), ["a", "a < b", "b"], "and what has one of its own keeps it");
});

test("the page takes the same numbers as the server", () => {
  const source = readFileSync(new URL("../../server/submit.py", import.meta.url), "utf8");
  const table = source.slice(source.indexOf("_NUMBERS"), source.indexOf("_FIELDS"));
  const power = (s) => s.replace(/_/g, "").split(/-(?= )/).map((part) => part.split("**").map(Number).reduce((a, b) => a ** b)).reduce((a, b) => a - b);
  const server = Object.fromEntries([...table.matchAll(/"(\w+)": \(([^,]+), ([^,]+), (True|False)\)/g)]
    .map(([, name, min, max, whole]) => [name, { min: power(min), max: power(max), whole: whole === "True" }]));
  assert.deepEqual([server.seed.max, server.wudi_lr.min], [2 ** 31 - 1, 1e-9]); // the table was understood
  for (const [name, s] of Object.entries({ ...r.SETTINGS, ...r.SCORING })) {
    if (s.kind !== "number" && s.kind !== "int") continue;
    assert.ok(server[name], `the server does not know ${name}`);
    const min = name === "limit" ? 1 : server[name].min; // 0 stands for all rows there. On the page, an empty field does.
    assert.deepEqual([s.min, s.max, s.kind === "int"], [min, server[name].max, server[name].whole], name);
  }
});

test("a merge on the page starts with the settings that the tool uses by itself", () => {
  const source = readFileSync(new URL("../../server/submit.py", import.meta.url), "utf8"); // which tests/test_server_jobs.py compares with the tool
  const [, table] = /\n_DEFAULTS = \{[^\n]*\n([^}]*)\}/.exec(source);
  const defaults = Object.fromEntries([...table.matchAll(/"(\w+)": ("\w+"|[\d.e-]+)/g)].map(([, name, value]) => [name, JSON.parse(value)]));
  const { eval_data: none, ...initial } = r.initialSettings();
  assert.deepEqual([none, initial], ["", defaults]);
});

test("a refused number comes with the numbers that work", () => {
  for (const good of [16, 512, 16384]) assert.equal(r.numberProblem(r.SCORING.max_length, good), null);
  for (const bad of [8, 20000, 64.5, NaN]) assert.equal(r.numberProblem(r.SCORING.max_length, bad), "Use a whole number from 16 to 16384.");
  assert.equal(r.numberProblem(r.SETTINGS.wudi_lr, 0), "Use a number from 1e-9 to 1.");
});
