// Which files of a model folder to send. Pure functions, tested in tests/frontend.
import { listed } from "./format.js";

const WANTED = [/^config\.json$/, /\.safetensors$/, /\.safetensors\.index\.json$/, /^tokenizer.*\.json$/, /^vocab\.(json|txt)$/,
  /^merges\.txt$/, /^bpe\.codes$/, /^special_tokens_map\.json$/, /^added_tokens\.json$/, /^chat_template\.\w+$/, /\.model$/, /^sentencepiece\.bpe\.model$/,
  /_config\.json$/, /^best_metrics\.json$/, /^merge_report\.json$/];
const OLD_WEIGHTS = /^pytorch_model.*\.bin$/;

const parts = (path) => path.split("/").filter(Boolean);
const name = (path) => parts(path).pop() || "";
const folder = (path) => parts(path).slice(0, -1).join("/");

/** The place where a path leaves the way to the folder `home`: a file, or "runs/" for everything in the folder runs. */
function apart(path, home) {
  const way = parts(home);
  const steps = parts(path);
  const i = steps.findIndex((step, at) => step !== way[at]);
  return steps[i] + (i < steps.length - 1 ? "/" : "");
}

/**
 * files: [{path, size}], paths relative to what was chosen ("my_model/config.json").
 * Returns {label, send: [index], skipped: [names], total, problem, warning}.
 */
export function pickModelFiles(files) {
  const out = { label: "", send: [], skipped: [], total: 0, problem: null, warning: null };
  if (!files.length) return { ...out, problem: "Nothing was chosen." };
  if (files.length === 1 && /\.zip$/i.test(files[0].path)) {
    return { ...out, label: name(files[0].path).replace(/\.zip$/i, ""), send: [0], total: files[0].size, zip: true };
  }
  if (files.every((f) => /\.(tar|tgz|gz|7z|rar)$/i.test(f.path))) {
    return { ...out, problem: "This kind of archive cannot be read. Choose the folder itself, or a .zip file." };
  }
  const configs = files.filter((f) => name(f.path) === "config.json").map((f) => folder(f.path));
  if (!configs.length) {
    return { ...out, problem: "There is no config.json here. Choose the folder that save_pretrained() wrote." };
  }
  const depth = (p) => parts(p).length;
  const top = Math.min(...configs.map(depth));
  const homes = configs.filter((p) => depth(p) === top);
  if (homes.length > 1) { // without a folder: somebody chose files from several places
    return { ...out, problem: homes[0] ? `This folder holds several models: ${listed(homes.map(name), 3)}. Choose one of them.`
      : `There are ${homes.length} files called config.json here. Choose the files of one model.` };
  }
  const home = homes[0];
  out.label = name(home) || "model";
  const around = new Set(); // checkpoints of earlier steps, logs
  files.forEach((f, i) => {
    const n = apart(f.path, home);
    if (n.startsWith(".")) return;
    if (folder(f.path) !== home) around.add(n);
    else if (WANTED.some((re) => re.test(n))) { out.send.push(i); out.total += f.size; } else out.skipped.push(n);
  });
  const sent = out.send.map((i) => name(files[i].path));
  const model = sent.some((n) => n.endsWith(".safetensors") && !/^classifier_head/.test(n));
  if (!model) {
    out.convert = out.skipped.some((n) => OLD_WEIGHTS.test(n));
    out.problem = out.convert ? "The weights are in an old format that can run code when it is opened, so it is not accepted. Convert the model to safetensors first."
      : out.skipped.some((n) => /\.(h5|msgpack)$/.test(n)) ? "The weights are only here in TensorFlow or Flax format. MergeSE needs model.safetensors."
        : "There is no model.safetensors here, so the weights are missing.";
  } else if (out.skipped.includes("classifier_head.bin")) {
    out.problem = "The classifier is stored in classifier_head.bin, a format that can run code when it is opened. Convert the model first so that the classifier comes along.";
    out.convert = true;
  } else if (!sent.some((n) => /^tokenizer|^vocab|\.model$/.test(n))) {
    out.warning = "No tokenizer files were found. Evaluating will only work if the base model's tokenizer fits.";
  }
  out.skipped.push(...around);
  return out;
}

/** Reference for the rows of a Hugging Face dataset. */
export function datasetRef({ id, subset, split, columns }) {
  const rows = { config: subset.trim(), split: split.trim() || "test", columns: columns.split(",").map((c) => c.trim()).join(",") };
  return `hf-dataset://${id}${Object.entries(rows).filter(([, value]) => value).map(([key, value]) => `#${key}=${value}`).join("")}`;
}

/** The rows that the end of a reference names: "#config=java#split=dev" is {subset: "java", split: "dev"}. */
export const rowsOf = (options) => Object.fromEntries([...options.matchAll(/#(config|split|columns)=([^#]+)/g)]
  .map(([, key, value]) => [key === "config" ? "subset" : key, value]));

/** What the server would refuse, said in time: a sentence or null for each of the three. */
export function rowProblems({ subset, split, columns }) {
  const names = columns.split(",").map((c) => c.trim());
  const some = names.length > 1 && names.length < 4 && names.every((c) => c && c.length <= 100);
  return {
    subset: /^([A-Za-z0-9_][A-Za-z0-9_.+ -]{0,99})?$/.test(subset.trim()) ? null : "Use the name of one subset, as it stands on the page of the dataset.",
    split: /^[A-Za-z0-9_.-]{0,64}$/.test(split.trim()) ? null : "Use the name of one split, such as test, validation or train.",
    columns: some || !columns.trim() ? null : "Name two or three columns, with the label last.",
  };
}

/** "org/data (java, dev)" for a dataset reference. */
export function datasetName(ref) {
  const [, id, options] = /^hf-dataset:\/\/([^#]+)(.*)$/.exec(ref) || [];
  if (!id) return null;
  const { subset, split = "test" } = rowsOf(options);
  return `${id} (${subset ? `${subset}, ` : ""}${split})`;
}
