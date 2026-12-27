import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { datasetName, datasetRef, pickModelFiles, rowProblems } from "../../frontend/js/files.js";

const list = (...paths) => paths.map((path) => ({ path, size: 10 }));
const names = (files, r) => r.send.map((i) => files[i].path.split("/").pop());

test("a Trainer output folder is sent without its training leftovers", () => {
  const files = list("bcb/config.json", "bcb/model.safetensors", "bcb/tokenizer.json", "bcb/tokenizer_config.json", "bcb/vocab.json",
    "bcb/merges.txt", "bcb/special_tokens_map.json", "bcb/optimizer.pt", "bcb/scheduler.pt", "bcb/rng_state.pth", "bcb/training_args.bin",
    "bcb/trainer_state.json", "bcb/.DS_Store", "bcb/checkpoint-500/config.json", "bcb/checkpoint-500/model.safetensors", "bcb/runs/1/events.out",
    "bcb/.cache/huggingface/x.lock");
  const r = pickModelFiles(files);
  assert.equal(r.problem, null);
  assert.equal(r.warning, null);
  assert.equal(r.label, "bcb");
  assert.deepEqual(names(files, r), ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"]);
  assert.equal(r.total, 70);
  assert.deepEqual(r.skipped, ["optimizer.pt", "scheduler.pt", "rng_state.pth", "training_args.bin", "trainer_state.json", "checkpoint-500/", "runs/"]);
});

test("every file of a tokenizer is sent", () => {
  // bpe.codes was missing in the list of the page. The upload worked, and no evaluation of the model did.
  const source = readFileSync(new URL("../../mergese_models.py", import.meta.url), "utf8");
  const lists = source.slice(source.indexOf("_VOCABULARY_FILES = ("), source.indexOf("# Config entries"));
  const all = [...lists.matchAll(/"([\w.]+\.\w+)"/g)].map(([, file]) => file);
  assert.ok(all.includes("bpe.codes") && all.includes("tokenizer_config.json"), "the lists were understood");
  const r = pickModelFiles(list("m/config.json", "m/model.safetensors", ...all.map((file) => `m/${file}`)));
  assert.deepEqual(r.skipped, []);
});

test("what lies next to the folder of the model is left out, too", () => {
  const files = list("run/logs/a/b.txt", "run/logs/c.txt", "run/classifier_head.bin", "run/best/config.json", "run/best/model.safetensors",
    "run/best/tokenizer.json", "run/best/old/pytorch_model.bin");
  const r = pickModelFiles(files);
  assert.deepEqual([r.label, r.problem, names(files, r)], ["best", null, ["config.json", "model.safetensors", "tokenizer.json"]]);
  assert.deepEqual(r.skipped, ["logs/", "classifier_head.bin", "old/"]);
});

test("an archive among the leftovers is left out like them, and only an archive alone is refused", () => {
  const files = list("run/config.json", "run/model.safetensors", "run/tokenizer.json", "run/train.log.gz", "run/optimizer.pt", "run/runs/old.tar");
  const r = pickModelFiles(files);
  assert.equal(r.problem, null);
  assert.deepEqual(names(files, r), ["config.json", "model.safetensors", "tokenizer.json"]);
  assert.deepEqual(r.skipped, ["train.log.gz", "optimizer.pt", "runs/"]);
  assert.match(pickModelFiles(list("model.tar.gz")).problem, /archive/);
  assert.match(pickModelFiles(list("logs/train.log.gz", "logs/eval.log")).problem, /no config\.json/); // the person did choose a folder
});

test("weights in several parts are all sent", () => {
  const files = list("m/config.json", "m/model-00001-of-00002.safetensors", "m/model-00002-of-00002.safetensors", "m/model.safetensors.index.json", "m/tokenizer.json");
  assert.equal(pickModelFiles(files).send.length, 5);
});

test("files chosen one by one work without a folder name", () => {
  const files = list("config.json", "model.safetensors", "tokenizer.json");
  const r = pickModelFiles(files);
  assert.equal(r.problem, null);
  assert.equal(r.label, "model");
  assert.equal(r.send.length, 3);
});

test("a zip is sent as it is", () => {
  const r = pickModelFiles(list("My Model v2.ZIP"));
  assert.deepEqual([r.label, r.send, r.zip, r.problem], ["My Model v2", [0], true, null]);
});

test("mistakes are explained before anything is uploaded", () => {
  assert.match(pickModelFiles([]).problem, /Nothing/);
  assert.match(pickModelFiles(list("m/model.safetensors")).problem, /config\.json/);
  assert.match(pickModelFiles(list("m.tar.gz")).problem, /archive/);
  assert.match(pickModelFiles(list("m/config.json", "m/tokenizer.json")).problem, /weights are missing/);
  const old = pickModelFiles(list("m/config.json", "m/pytorch_model.bin"));
  assert.match(old.problem, /Convert the model/);
  assert.equal(old.convert, true);
  for (const other of ["tf_model.h5", "flax_model.msgpack"]) { // the help cannot convert these
    const r = pickModelFiles(list("m/config.json", `m/${other}`));
    assert.match(r.problem, /only here in TensorFlow or Flax format/);
    assert.ok(!r.convert);
    assert.match(pickModelFiles(list("m/config.json", `m/${other}`, "m/pytorch_model.bin")).problem, /Convert the model/);
  }
  const head = pickModelFiles(list("m/config.json", "m/model.safetensors", "m/classifier_head.bin"));
  assert.match(head.problem, /classifier_head\.bin/);
  assert.equal(head.convert, true);
  assert.match(pickModelFiles(list("runs/a/config.json", "runs/b/config.json", "runs/a/model.safetensors")).problem, /several models: a and b\./);
  assert.match(pickModelFiles(list("config.json", "config.json", "model.safetensors")).problem, /^There are 2 files called config\.json here\./);
  assert.match(pickModelFiles(list("m/config.json", "m/model.safetensors")).warning, /tokenizer/);
});

test("a separate classifier in safetensors is sent, but does not replace the weights", () => {
  const files = list("m/config.json", "m/model.safetensors", "m/classifier_head.safetensors", "m/tokenizer.json");
  assert.equal(pickModelFiles(files).send.length, 4);
  assert.match(pickModelFiles(list("m/config.json", "m/classifier_head.safetensors")).problem, /weights are missing/);
});

test("Hugging Face datasets are named by what is read from them, as on the server", () => {
  const ref = (subset, split, columns) => datasetRef({ id: "org/data", subset, split, columns });
  assert.equal(ref("", " validation ", "a, b ,label"), "hf-dataset://org/data#split=validation#columns=a,b,label");
  assert.equal(datasetName(ref("", " validation ", "a, b ,label")), "org/data (validation)");
  assert.equal(ref(" java", "", ""), "hf-dataset://org/data#config=java#split=test");
  assert.equal(datasetName(ref("java", "", "")), "org/data (java, test)");
  assert.equal(datasetName("hf-dataset://org/data"), "org/data (test)");
  assert.equal(datasetName("bundled://x"), null);
});

test("a dataset that the server refuses is not taken", () => {
  const { good, bad } = JSON.parse(readFileSync(new URL("./addresses.json", import.meta.url), "utf8")).rows; // see tests/test_page_addresses.py
  const wrong = ([subset, split, columns]) => Object.values(rowProblems({ subset, split, columns })).filter(Boolean).length;
  for (const rows of good) assert.equal(wrong(rows), 0, String(rows));
  for (const rows of bad) assert.equal(wrong(rows), 1, String(rows));
});
