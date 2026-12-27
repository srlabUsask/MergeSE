// What MergeSE knows about merging: methods, their settings, and what fits together.
// Pure functions, tested in tests/frontend. Nothing here touches the page or the network.
import { rowsOf } from "./files.js";
import { classLabel, listed, plural, rowsUsed, score } from "./format.js";

/**
 * Does nobody answer at this moment? The status is 0 without a connection. While the server is being restarted, nginx answers
 * for it with 502 to 504, and Cloudflare's network with 520 to 530.
 */
export const isAway = ({ status }) => [0, 502, 503, 504].includes(status) || (status >= 520 && status <= 530);

export const METHODS = [
  {
    id: "ties", name: "TIES", settings: ["trim_percentile"],
    text: "Drops each model's smallest changes, lets the models vote on the direction of the rest, and averages those that agree. A good first choice.",
  },
  {
    id: "dare-ties", name: "DARE-TIES", settings: ["drop_rate", "trim_percentile", "seed"],
    help: { trim_percentile: "Counts the ones dropped at random, so it only matters above that share." },
    text: "Drops part of each model's changes at random, scales up the rest, then applies TIES.",
  },
  {
    id: "average", name: "Average", settings: [],
    text: "Takes the weighted average of the changes. The simplest baseline to compare against.",
  },
  {
    id: "pcb", name: "PCB", settings: ["pcb_ratio", "pcb_lambda", "pcb_scope"],
    text: "Scores every parameter by how much it matters to its own model and whether the others agree, and keeps the top share.",
  },
  {
    id: "wudi", name: "WUDI", settings: ["wudi_steps", "wudi_lr"],
    text: "Adjusts each linear layer in small steps so the models disturb each other less. The slowest method that needs no data.",
  },
  {
    id: "architecture", name: "Layer swap", settings: ["eval_data", "eval_limit", "eval_max_length", "eval_batch_size"],
    text: "Starts from model 1 and takes a layer from another model only when that raises the F1 score. Needs labelled data.",
  },
];

export const methodById = (id) => METHODS.find((m) => m.id === id) || METHODS[0];

/** kind: number | int | choice | dataset. The limits are those of the server, and so is the order in a command. */
export const SETTINGS = {
  trim_percentile: { kind: "number", label: "Smallest changes to drop", unit: "%", min: 0, max: 99, initial: 20 },
  drop_rate: { kind: "number", label: "Share dropped at random", min: 0, max: 0.99, initial: 0.3,
    help: "0.3 drops 30% of the changes." },
  seed: { kind: "int", label: "Random seed", min: 0, max: 2147483647, initial: 42,
    help: "The same seed gives the same model." },
  pcb_ratio: { kind: "number", label: "Share of parameters kept", min: 0.01, max: 1, initial: 0.1,
    help: "0.1 keeps the top 10%." },
  pcb_lambda: { kind: "number", label: "Strength of the change", min: 0, max: 1000, initial: 1,
    help: "1 adds the merged change as it is." },
  pcb_scope: { kind: "choice", label: "Rank parameters", initial: "global",
    options: [["global", "Across the model"], ["tensor", "Within each tensor"]],
    help: "The paper ranks them across the whole model. Within each tensor needs less memory." },
  wudi_steps: { kind: "int", label: "Steps per layer", min: 1, max: 100000, initial: 300,
    help: "Fewer steps run faster." },
  wudi_lr: { kind: "number", label: "Learning rate", min: 1e-9, max: 1, initial: 0.00001 },
  eval_data: { kind: "dataset", label: "Labelled data for scoring", initial: "",
    help: "This data decides which layers are taken. Test the merged model on other data: its scores on this data are too good." },
  eval_limit: { kind: "int", label: "Rows to score with", min: 0, max: 100000, initial: 200,
    help: "Picked at random, but the same ones every time. 0 means all rows." },
  eval_batch_size: { kind: "int", label: "Rows per batch", min: 1, max: 4096, initial: 16 },
  eval_max_length: { kind: "int", label: "Longest input, in tokens", min: 16, max: 16384, initial: 256 },
};

/** The numbers on the evaluate page, under their names in a request. */
export const SCORING = {
  limit: { kind: "int", min: 1, max: 1000000000 },
  max_length: { kind: "int", min: 16, max: 16384 },
  batch_size: { kind: "int", min: 1, max: 4096 },
};

/** What is wrong with a number, or null. */
export function numberProblem({ kind, min, max }, value) {
  const fits = Number.isFinite(value) && value >= min && value <= max && (kind !== "int" || Number.isInteger(value));
  return fits ? null : `Use a ${kind === "int" ? "whole number" : "number"} from ${min} to ${max}.`;
}

/**
 * The number that was typed, with a point or a comma before its decimals. What is no number stays the text that it is.
 * A whole number has neither of the two: 1,000 and 1.000 are a thousand for some people and 1 for others.
 */
export function readNumber(text, kind) {
  const plain = text.trim().replace(",", ".");
  return (kind === "int" ? /^\d+(e\+?\d+)?$/i : /^(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i).test(plain) ? Number(plain) : text;
}

export const initialSettings = () =>
  Object.fromEntries(Object.entries(SETTINGS).map(([k, s]) => [k, s.initial]));

// ---- names and addresses on Hugging Face -------------------------------------------
// By the rule of the command line, see from_address in mergese_data.py. tests/frontend/addresses.json tests both.
const PART = "[A-Za-z0-9_](?:[A-Za-z0-9_.-]{0,94}[A-Za-z0-9_])?";
const HUB_ID = new RegExp(`^(?!.*(?:--|\\.\\.))(?:(${PART})/)?${PART}$`);
const PAGE = /^(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)(?:\/([^?#]*))?(?:\?[^#]*)?(#.*)?$/i;
const WITHOUT_OWNER = new Set(`albert-base-v1 albert-base-v2 albert-large-v2 bert-base-cased bert-base-multilingual-cased
  bert-base-multilingual-uncased bert-base-uncased bert-large-cased bert-large-uncased distilbert-base-cased distilbert-base-uncased
  distilgpt2 distilroberta-base gpt2 gpt2-large gpt2-medium gpt2-xl openai-gpt roberta-base roberta-large t5-base t5-large t5-small
  xlm-roberta-base xlm-roberta-large xlnet-base-cased xlnet-large-cased`.split(/\s+/)); // the oldest models
const NO_OWNERS = new Set(`blog buckets collections docs kernels learn organizations papers posts settings spaces tasks`.split(" "));
const OF_A_FILE = new Set(`blame blob edit raw resolve`.split(" "));
const OF_A_VERSION = new Set(`blame blob commit commits edit raw resolve tree`.split(" "));

/** Is a reference the name of a model on Hugging Face? Every other one has a : in it, or is a path. */
export const isHubId = (ref) => HUB_ID.test(ref);
const ownerOf = (ref) => (HUB_ID.exec(ref) || [])[1];

/**
 * What the address of a page on Hugging Face stands for: {id, dataset, version, inside, rows}, without an id when that is
 * neither a model nor a dataset. `version` is another one than the current, `inside` a folder of the model, or a folder or
 * file of the dataset, and `rows` see rowsOf. Null for any other text.
 */
function readAddress(text) {
  const page = PAGE.exec(text.trim());
  if (!page) return null;
  let parts = (page[1] || "").split("/").filter(Boolean);
  try { parts = parts.map(decodeURIComponent); } catch { /* no name has a % in it */ }
  const dataset = parts[0] === "datasets";
  if (dataset) parts.shift();
  const length = !dataset && WITHOUT_OWNER.has(parts[0]) ? 1 : 2;
  const id = parts.slice(0, length).join("/");
  const last = parts[length - 1];
  if (!last || !isHubId(id) || NO_OWNERS.has(parts[0]) || OF_A_VERSION.has(last) || last === "viewer") return { dataset };
  const [view, first, ...rest] = parts.slice(length);
  const [subset, split] = view === "viewer" ? [first, rest[0]] : [];
  const [version, ...inside] = OF_A_VERSION.has(view) ? [first, ...rest] : [];
  if (!dataset && OF_A_FILE.has(view)) inside.pop(); // a file of a model stands for the folder that it is in
  return { id, dataset, version: version === "main" ? undefined : version, inside: inside.join("/"),
    rows: { ...(subset && { subset: subset === "default" ? "" : subset }), ...(split && { split }), ...rowsOf(page[2] || "") } };
}

/** Why an address cannot be used where a model or a dataset (`what`) is asked for, or null. */
function wrongAddress({ id, dataset, version, inside }, what) {
  const is = dataset ? "dataset" : "model";
  if (!id) return `This address does not lead to a ${what}. Open the page of the ${what} on Hugging Face and copy its address from there.`;
  if (is !== what) return `This is the address of a ${is}, not of a ${what}.`;
  if (inside && !dataset) return `This address is about the folder ${inside} of ${id}, and MergeSE does not read models from folders on Hugging Face. Download this folder and upload it.`;
  if (version) return `This address is about version ${version} of ${id}, and MergeSE only reads the current version from Hugging Face. `
    + `Download version ${version} and upload its ${dataset ? "rows as a CSV file" : "folder"}.`;
  return inside ? `This address is about ${inside} in ${id}, and MergeSE only reads whole splits of a dataset. Name the dataset and its split, or upload the rows as a CSV file.` : null;
}

/** The model on Hugging Face that somebody typed or pasted: {id}, or {problem} when an address cannot be used, or {} for other text. */
export function typedModel(text) {
  const page = readAddress(text);
  if (page) {
    const problem = wrongAddress(page, "model");
    return problem ? { problem } : { id: page.id };
  }
  const id = text.trim().replace(/^hf:\/\//, "").replace(/\/$/, "");
  return ownerOf(id) || WITHOUT_OWNER.has(id) ? { id } : {};
}

/** The same for a dataset. An address or a reference can also name rows: {id, subset, split, columns}. */
export function typedDataset(text) {
  const page = readAddress(text);
  if (page) {
    const problem = wrongAddress(page, "dataset");
    return problem ? { problem } : { id: page.id, ...page.rows };
  }
  const [, id, rows] = /^(?:hf-dataset:\/\/)?([^#]*?)\/?(#.*)?$/.exec(text.trim());
  return ownerOf(id) ? { id, ...rowsOf(rows || "") } : {};
}

/** What a model says it was fine-tuned from. `entry` is its item in the library, or null. */
export const recordedBase = (entry) => (entry && entry.model && entry.model.recorded_base) || null;

/** The base that most models name, the first one in a tie. `bases` has one for each model, or null. */
export function suggestBase(bases) {
  const votes = new Map();
  for (const b of bases) if (b) votes.set(b, (votes.get(b) || 0) + 1);
  let best = null;
  for (const [b, n] of votes) if (best === null || n > votes.get(best)) best = b;
  return best;
}

const lastPart = (name) => name.split("/").pop().toLowerCase();

/**
 * Is `recorded`, the base that a model names, the one that was picked? An upload, a folder and the oldest models have no
 * owner in their name, so there the last part decides: codebert-base is microsoft/codebert-base, and roberta-base is
 * FacebookAI/roberta-base. MergeSE itself sees it like this.
 */
export const isBase = (recorded, base, nameOf) => recorded === base
  || (!(ownerOf(recorded) && ownerOf(base)) && lastPart(recorded) === lastPart(nameOf(base)));

/**
 * Is `recorded` known to be a pre-trained model? The library suggests some, and says which models have no classifier.
 * Its `jobs` do not count: an encoder that was merged here has none either.
 */
export const isPretrained = (recorded, { suggestions, uploads, server }, nameOf) =>
  suggestions.some((m) => m.ref === recorded)
  || [...uploads, ...server].some((m) => m.model && m.model.has_head === false && isBase(recorded, m.ref, nameOf));

/** For a model that is measured from the base of the merge, whichever that is: its `ownBase`. */
export const ABOVE = "above";

/**
 * The base that the changes of each model are measured from, or null where it is the one of the merge: what the person
 * named for the model (`ownBase`), otherwise what the model records, if that is `pretrained`. It can also be a
 * fine-tuned model that was itself made from the base of the merge, and all that this one had learned would be left out.
 * `accepted` is the base of an earlier merge or check that measured the model from it, whatever the model records.
 */
export function ownBases(picked, base, nameOf, pretrained) {
  return picked.map(({ entry, ownBase, accepted }) => {
    const recorded = recordedBase(entry);
    if (!base || ownBase === ABOVE) return null;
    if (ownBase && ownBase !== recorded) return ownBase === base ? null : ownBase;
    const taken = recorded && (ownBase || pretrained(recorded));
    return !taken || accepted === base || isBase(recorded, base, nameOf) ? null : recorded;
  });
}

const GONE = { model: "This model is no longer on the server. Pick another one or upload it again.",
  data: "This test data is no longer on the server. Pick other test data or upload it again." };

/** Why the classifiers of these models cannot be merged, as far as the library tells, or null. */
function headsApart(models) {
  const those = (fits) => models.filter((m) => fits(m.model)).map((m) => m.label);
  const without = those((m) => m.has_head === false);
  if (without.length) return `${listed(without)} ${without.length === 1 ? "has" : "have"} no trained classifier`;
  if (new Set(models.map((m) => m.model.num_labels).filter(Boolean)).size > 1) return "These models sort code into different numbers of classes";
  const [inside, separate] = ["inside", "separate"].map((kind) => those((m) => m.head_kind === kind));
  if (!inside.length || !separate.length) return null;
  return `${listed(inside)} ${inside.length === 1 ? "has its" : "have their"} classifier inside the model, ${listed(separate)} in a separate file`;
}

/**
 * What the result can be scored with: {classifier, note}. classifier = "merged", "first" (that of model 1), or null when
 * there is none or it is not known.
 */
function headOfResult({ picked, baseEntry, method, encoderOnly, verdict }) {
  const has = (entry) => entry && entry.model && entry.model.has_head;
  if (verdict === "INCOMPATIBLE") return { classifier: null }; // there will be no result
  if (method === "architecture") return { classifier: has(picked[0].entry) === false ? null : "first" }; // it stays where it is
  const chosen = picked.filter((p) => p.ref);
  const models = chosen.map((p) => p.entry).filter((m) => m && m.model);
  const all = chosen.length > 1 && models.length === chosen.length;
  const none = (kind, text) => ({ classifier: null, note: { kind, text } });
  if (all && !has(baseEntry) && models.every((m) => has(m) === false)) {
    return none("warn", "These models have no trained classifier, so the result has none either and cannot be scored by itself.");
  }
  const later = has(baseEntry) ? "The result keeps the classifier of the base." : "To score it later, borrow the classifier of one of these models.";
  if (encoderOnly) return none("info", `Only the shared encoder is merged. ${later}`);
  if (verdict || chosen.length < 2) return { classifier: null };
  const apart = headsApart(models);
  if (apart) return none("warn", `${apart}, so only the shared encoder is merged. ${later}`);
  return { classifier: all && models.every((m) => m.model.head_kind && m.model.num_labels) ? "merged" : null };
}

/** The models that a merge is made from, with their places in the form. One with the weight 0 is left out. */
const takingPart = (picked, method) => picked.map((p, i) => ({ ...p, i })).filter((p) => method === "architecture" || p.weight !== 0);

/**
 * Check a merge before it is sent. `picked` = [{ref, weight, entry, ownBase, problem, ownProblem}]: entry = library
 * item or null when nothing is known about it, ownBase = the base that the person named for it, problem = why the text in
 * its field cannot be used, as ownProblem is for its own base, `baseProblem` for the base, and `dataProblem` for the
 * labelled data. `gone(ref)`: was it on the server and has been removed?
 * `verdict` = that of a compatibility check of these models and this base, or null. The check reads the files and not
 * only the library, so the notes leave to it what it speaks about.
 * Returns problems that stop the merge and notes that do not. A problem has the field it belongs to, and is shown when
 * somebody has used this field, or `atOnce`. A note about the base also has a field, `use`, the base that the models
 * name, `copy`: the base of the merge may be the same model under another name, and it would help to say so, and `said`:
 * the check speaks about it, too. `parts` are the picked models that the merge does not leave out, and `fits` says whether
 * they can be merged, as far as anybody knows. About `classifier` see headOfResult.
 */
export function checkMerge({ picked, base, baseEntry, baseProblem, dataProblem, method, settings, encoderOnly, verdict = null, nameOf = String, gone = () => false }) {
  const problems = [];
  const notes = [];
  const chosen = picked.map((p, i) => ({ ...p, i })).filter((p) => p.ref);
  picked.forEach((p, i) => {
    if (!p.ref) problems.push({ field: `model-${i}`, text: p.problem || (i < 2 ? `Pick model ${i + 1}.` : `Pick model ${i + 1} or remove the row.`) });
    else if (gone(p.ref)) problems.push({ field: `model-${i}`, text: GONE.model, atOnce: true });
    if (p.ownProblem) problems.push({ field: `source-${i}`, text: p.ownProblem, atOnce: true });
    if (method !== "architecture" && !(Number.isFinite(p.weight) && p.weight >= 0)) {
      problems.push({ field: `weight-${i}`, text: "Use a number, 0 or higher." });
    }
  });
  if (method !== "architecture" && chosen.length && picked.every((p) => !(p.weight > 0))) {
    problems.push({ field: "weight-0", text: "At least one weight must be above 0." });
  }
  const seen = new Map();
  for (const p of chosen) {
    if (seen.has(p.ref)) problems.push({ field: `model-${p.i}`, text: `This is the same model as model ${seen.get(p.ref) + 1}.` });
    else seen.set(p.ref, p.i);
  }
  if (method !== "architecture" && !base && (baseProblem || chosen.length === picked.length)) {
    problems.push({ field: "base", text: baseProblem || "Name the model these were fine-tuned from." });
  }
  if (method !== "architecture" && gone(base)) problems.push({ field: "base", text: GONE.model, atOnce: true });
  if (base && method !== "architecture" && seen.has(base)) {
    problems.push({ field: "base", text: `The base must be the original model, not one of the fine-tuned ones (model ${seen.get(base) + 1}).` });
  }

  const parts = takingPart(picked, method); // what follows is about these

  // Same shape? Only judge what is known; the server checks everything again.
  const known = parts.filter((p) => p.entry && p.entry.model);
  const shape = (m) => [m.model_type, m.hidden_size, m.num_hidden_layers].join("/");
  let fits = verdict !== "INCOMPATIBLE";
  if (known.length) {
    const first = known[0].entry;
    for (const p of known.slice(1)) {
      const a = first.model;
      const b = p.entry.model;
      if (shape(a) === shape(b)) continue;
      const why = a.model_type !== b.model_type ? `is a ${b.model_type} model, ${first.label} is a ${a.model_type} model`
        : a.num_hidden_layers !== b.num_hidden_layers ? `has ${plural(b.num_hidden_layers, "layer")}, ${first.label} has ${a.num_hidden_layers}`
          : `has width ${b.hidden_size}, ${first.label} has ${a.hidden_size}`;
      problems.push({ field: `model-${p.i}`, text: `${p.entry.label} ${why}. Only models of the same shape can be merged.`, atOnce: true });
      fits = false;
    }
    if (baseEntry && baseEntry.model && method !== "architecture" && shape(baseEntry.model) !== shape(first.model)) {
      problems.push({ field: "base", text: `This base has a different shape than ${first.label}, so it cannot be its starting point.`, atOnce: true });
      fits = false;
    }
  }

  // What a model learned is its difference from the model that it started from. The check compares the weights of the
  // bases and not their names, if it knows those of all models.
  const from = parts.map((p) => ({ ...p, base: p.ownBase || recordedBase(p.entry), recorded: recordedBase(p.entry) }))
    .filter((p) => p.base && p.base !== ABOVE);
  const said = verdict === "INCOMPATIBLE" || (Boolean(verdict) && from.length === parts.length);
  if (method !== "architecture" && base && from.length && !from.some((p) => isBase(p.base, base, nameOf)) && !(said && verdict === "COMPATIBLE")) {
    const one = from.length === 1;
    const told = from.some((p) => p.base !== p.recorded); // by the person, and not by the model
    const who = from.length === picked.length ? "Your models" : `Model${one ? "" : "s"} ${listed(from.map((p) => p.i + 1))}`;
    const were = one ? `${told ? "" : "says it "}was` : `${told ? "" : "say they "}were`;
    const names = [...new Set(from.map((p) => nameOf(p.base)))];
    notes.push({ kind: "warn", field: "base", said, use: suggestBase(from.map((p) => p.base)),
      copy: !told && names.length === 1 && from.some((p) => p.accepted !== base),
      text: `${who} ${were} fine-tuned from ${listed(names)}. Merged onto a different base, ${one ? "it can lose what it" : "they can lose what they"} learned.` });
  }

  const { classifier, note } = headOfResult({ picked: parts, baseEntry, method, encoderOnly, verdict: fits ? verdict : "INCOMPATIBLE" });
  if (note) notes.push(note);
  if (!verdict && fits) { // the check compares what is in the vocabularies, not only their sizes
    const vocab = new Set(known.map((p) => p.entry.model.vocab_size).filter(Boolean));
    const baseVocab = method !== "architecture" && baseEntry && baseEntry.model && baseEntry.model.vocab_size;
    if (vocab.size > 1) {
      notes.push({ kind: "warn", text: "These models read code with different vocabularies. The merge runs, but check its scores closely." });
    } else if (vocab.size && baseVocab && !vocab.has(baseVocab)) {
      notes.push({ kind: "warn", text: "Your models use another vocabulary than the base. The merged model reads code with that of the base, so check its scores closely." });
    }
  }
  if (chosen.length > 6) notes.push({ kind: "warn", text: "Merging this many models needs a lot of memory and may be stopped." });

  if (method === "architecture") {
    if (!settings.eval_data) problems.push({ field: "eval_data", text: dataProblem || "Pick labelled data to score the layer swaps with." });
    else if (gone(settings.eval_data)) problems.push({ field: "eval_data", text: GONE.data, atOnce: true });
    const start = chosen[0];
    if (start && start.entry && start.entry.model && start.entry.model.has_head === false) {
      problems.push({ field: `model-${start.i}`, text: "Layer swap starts from model 1 and needs its trained classifier. Put a model with a classifier first." });
    }
  }
  for (const key of methodById(method).settings) {
    const s = SETTINGS[key];
    if (s.kind !== "number" && s.kind !== "int") continue;
    const problem = numberProblem(s, settings[key]);
    if (problem) problems.push({ field: key, text: problem });
  }
  return { problems, notes, classifier, parts, fits };
}

/** Request body for POST /api/merge. sourceBases: see ownBases. */
export function mergeBody({ picked, base, sourceBases = [], name, method, settings, encoderOnly }) {
  const body = { models: picked.map((p) => p.ref), base: method === "architecture" ? picked[0].ref : base, method };
  if (name) body.name = name;
  if (method !== "architecture") {
    const weights = picked.map((p) => p.weight);
    if (weights.some((w) => w !== weights[0])) body.weights = weights;
    if (sourceBases.some(Boolean)) body.source_bases = sourceBases;
    if (encoderOnly) body.encoder_only = true;
  }
  for (const key of methodById(method).settings) body[key] = settings[key];
  return body;
}

/** Request body for POST /api/inspect, about the same changes as the merge. Layer swap takes whole layers and no base. */
export function checkBody({ picked, base, sourceBases = [], method }) {
  const parts = takingPart(picked, method);
  const body = { models: parts.map((p) => p.ref) };
  if (method === "architecture" || !base) return body;
  const own = parts.map((p) => sourceBases[p.i]);
  return { ...body, base, ...(own.some(Boolean) ? { source_bases: own } : {}) };
}

/**
 * What the answer of a check is about: these models in any order, each with the base that it is measured from. Other
 * programs may send null or "" for what they do not give.
 */
export const checkKey = ({ models, base, source_bases: own }) =>
  JSON.stringify([base || null, models.map((ref, i) => [ref, (own || [])[i] || base || null]).sort()]);

/** The weights of a merge. Other programs may send them as text, such as "1,0.5", or null or "" for none. */
export const weightsOf = ({ models, weights }) =>
  (weights ? String(weights).split(",").map(Number) : models.map(() => 1));

/** The fine-tuned models of a merge. A layer swap starts from its base, and the form has that one as model 1. */
export const sourcesOf = ({ models, base, method }) => (method === "architecture" ? [base, ...models.filter((ref) => ref !== base)] : models);

const quote = (s) => (/^[A-Za-z0-9_@%+=:,./-]+$/.test(s) ? s : `'${s.replace(/'/g, "'\\''")}'`);

/** `text` as the name of a file, like slug() of the server: letters and digits of any language, at most 60 and 180 bytes. */
export function slug(text) {
  const kept = [...text.normalize("NFC").replace(/[^\p{L}\p{M}\p{N}._]+/gu, "-").replace(/^[-._]+/, "")].slice(0, 60);
  while (new TextEncoder().encode(kept.join("")).length > 180) kept.pop();
  return kept.join("").replace(/[-._]+$/, "");
}

/** Names for the models and the data of a merge, all different: model, model-2, test.csv. */
function fileNames(models, data, labelOf) {
  const names = new Map();
  const add = (ref, fallback, ending = "") => {
    if (names.has(ref)) return;
    const [, sample] = /^bundled:\/\/(.*)/.exec(ref) || [];
    const own = /^(upload|job|dataset):/.test(ref) ? labelOf(ref) : sample || ref.split("/").pop(); // the others have a name in their address
    const stem = slug(ending ? own.replace(/\.csv$/i, "") : own) || fallback;
    let name = stem + ending;
    for (let n = 2; [...names.values()].includes(name); n += 1) name = `${stem}-${n}${ending}`;
    names.set(ref, name);
  };
  for (const ref of models) add(ref, ref.startsWith("job:") ? `job-${ref.split("/")[2]}` : "model");
  if (data) add(data, "dataset", ".csv");
  return names;
}

/**
 * The same merge as a terminal command, in the words of the one that the server shows with the job (`_as_command` in
 * server/submit.py). What everybody can get keeps its address, everything else becomes ./name. `onlyHere` knows the
 * samples that the operator of this server chose.
 */
export function mergeCommand(body, labelOf, onlyHere = () => false) {
  const names = fileNames([...body.models, body.base, ...(body.source_bases || [])].filter(Boolean), body.eval_data, labelOf);
  const known = (ref) => !ref.includes("://") || (/^(bundled|hf-dataset):/.test(ref) && !onlyHere(ref));
  const word = (ref) => quote(known(ref) ? ref : `./${names.get(ref)}`);
  const lines = [`mergese merge ${body.models.map((m) => (m ? word(m) : "MODEL")).join(" ")}`,
    `--base ${body.base ? word(body.base) : "BASE"}`, `--method ${body.method}`];
  for (const own of body.source_bases || []) lines.push(`--source-base ${own ? word(own) : "-"}`);
  if (body.weights) lines.push(`--weights ${quote(body.weights.join(","))}`);
  if (body.encoder_only) lines.push("--encoder-only");
  for (const key of Object.keys(SETTINGS).filter((k) => k in body)) {
    const value = SETTINGS[key].kind === "dataset" ? body[key] && word(body[key]) : quote(String(body[key]));
    lines.push(`--${key.replace(/_/g, "-")} ${value || "DATA.csv"}`);
  }
  lines.push("--output merged");
  return lines.join(" \\\n    ");
}

export const FORMATS = {
  huggingface: { name: "Hugging Face folder", text: "Safetensors weights, config and tokenizer, to load with transformers." },
  onnx: { name: "ONNX", text: "Runs without PyTorch, for example with ONNX Runtime. The tokenizer is included." },
  torchscript: { name: "TorchScript", text: "Loads with torch.jit in Python or C++. The tokenizer is included." },
};

/** Where the classifier of a model goes in an export. `model` is what the server knows about it, which can be nothing. */
export function classifierInExport(model) {
  const { has_head: has, head_kind: kind } = model || {};
  if (has === false) return "This model has no classifier, so an export returns embeddings.";
  if (kind === "separate") return "The classifier of this model is in a file of its own. A Hugging Face folder keeps it like that, and the result page will show the Python code that loads both. In the other formats, the classifier is inside.";
  return kind === "inside" ? "The classifier is part of the export in every format." : "";
}

export const KINDS = { merge: "Merge", evaluate: "Evaluation", inspect: "Compatibility check", export: "Export" };

/**
 * Can this model be scored on this data? Returns null, or {short, text} that says why not.
 * `head` is the library item whose classifier is borrowed, when the model has none.
 */
export function evalProblem(model, data, head) {
  const m = model && model.model;
  if (!head && m && m.has_head === false) return { short: "Needs a classifier", text: "This model has no classifier. Choose one to borrow." };
  const h = head ? head.model : m;
  if (head && m && h && m.hidden_size !== h.hidden_size) {
    return { short: "Classifier does not fit", text: `The classifier of ${head.label} is made for models of width ${h.hidden_size}, this one has ${m.hidden_size}.` };
  }
  const classes = h && h.num_labels;
  if (classes === 1) return { short: "One output only", text: `${head ? `The classifier of ${head.label}` : "This model"} has a single output, not one for each class, so it cannot be scored here.` };
  const labels = data && data.label_counts ? Object.keys(data.label_counts).map(Number) : [];
  if (!classes || !labels.length) return null;
  const names = Object.values(h.label_names || {});
  if (names.some((name) => Number(name) >= 0)) return null; // classes can be called 79 and 89, and then such labels are right
  // If the model and the data both have names for their classes, these decide. Then a label can be higher, but more labels than classes never fit.
  const top = Math.max(...labels);
  const other = top >= classes && !(names.length && data.label_names) ? `a label ${top}` : labels.length > classes ? `${labels.length} classes` : null;
  return other && { short: "Other classes", text: `This data has ${other}, but the model only knows ${classes} classes (0 to ${classes - 1}).` };
}

/**
 * The scores table with more models or test data in it. `fresh` starts a new comparison, unless the
 * table already holds one of the models: then it stays, so several merges of them can be compared.
 * A model has one row for each classifier it is scored with: `head` is the model that lends it, or null.
 * For a model that is only named, any of its rows will do. `lacksHead` tells which models have to
 * borrow: their row without a classifier is not finished, and takes the one that is added.
 */
export function extendTable(table, { models = [], data = [], fresh = false, settings = {} }, lacksHead = () => false) {
  const keep = !fresh || table.models.some((x) => models.some((m) => x.ref === (m.ref || m)));
  const rows = keep ? table.models.map((x) => ({ ...x })) : [];
  for (const m of models) {
    const { ref, head } = m.ref ? m : { ref: m, head: null };
    const same = rows.filter((x) => x.ref === ref);
    if (same.length && (ref === m || same.some((x) => (x.head || null) === head))) continue;
    const unfinished = head && lacksHead(ref) && same.find((x) => !x.head);
    if (unfinished) unfinished.head = head;
    else rows.splice(same.length ? rows.indexOf(same.at(-1)) + 1 : rows.length, 0, { ref, head });
  }
  return { ...table, ...settings, models: rows, data: [...new Set([...(keep || !data.length ? table.data : []), ...data])] };
}

/** The settings in a request for an evaluation that its scores depend on, as the table has them. */
export const settingsOf = (p) => ({ limit: Number(p.limit) || null, maxLength: Number(p.max_length) || 512, metric: p.metric || "auto" });

/**
 * Two evaluations belong in the same place of the table only when they were scored the same way. `rows` is how many the
 * test data has, if that is known: a limit that leaves none of them out is none.
 */
export function evalKey(p, rows = Infinity) {
  const { limit, maxLength, metric } = settingsOf(p);
  return JSON.stringify([p.model, p.dataset_ref, p.head_from || "", limit < rows ? limit : null, maxLength, metric]);
}

/**
 * The settings with which most of these places do have a score: {settings, count}, or null if none has one. `requests` are
 * those for places without a score, `done` those of all finished evaluations, the newest first, and `keyOf` is evalKey with
 * the number of rows that is known.
 */
export function madeOtherwise(requests, done, keyOf) {
  const place = (p) => JSON.stringify([p.model, p.dataset_ref, p.head_from || ""]);
  const empty = new Set(requests.map(place));
  const keys = new Set(done.map(keyOf));
  const ways = new Map(done.filter((p) => empty.has(place(p))).map((p) => [JSON.stringify(settingsOf(p)), p]));
  const found = [...ways.values()].map(({ limit, max_length, metric }) => ({ settings: settingsOf({ limit, max_length, metric }),
    count: requests.filter((p) => keys.has(keyOf({ ...p, limit, max_length, metric }))).length }));
  return found.reduce((most, way) => (most && most.count >= way.count ? most : way), null);
}

// ---- what a score rests on -------------------------------------------------------

/** What F1, precision and recall are about: "class 1 (clone)" or "average over 3 classes". */
export function scope({ mode, positive_class: positive, num_classes: count }) {
  if (mode === "macro") return `average over ${count ? plural(count, "class", "classes") : "all classes"}`;
  const { label = 1, name } = positive || {};
  return `class ${classLabel(label, name)}`;
}

/**
 * Why a score does not show how good a model is, by the word that its report has for that. Like every remark: in `short`,
 * as a `text`, and with what to do on this page (`here`), which a copy of the table leaves out.
 */
export const DOUBTS = {
  one_class: { short: "one class in the data",
    text: "All rows that were used have the same label. So the score does not show whether the model tells the classes apart, and it cannot be compared." },
  one_label: { short: "one label for all",
    text: "The model gave every row the same label. It does not tell the classes apart, so its score cannot be compared." },
  guessing: { short: "close to guessing",
    text: "The model hardly tells the two classes apart, so do not compare its score, even if it looks good." },
  swapped_labels: { short: "labels may be swapped",
    text: "The labels in the test data may mean something else than the model learned, or the data is very different from its training data. So its score cannot be compared.",
    here: "Open the score to read what to do." },
};
const CHOSEN = { short: "chosen on this data",
  text: "Layer swap chose the layers of this model by their score on this same data. The score can be too good, so it cannot be compared. Use other test data for that." };
const otherScope = (s, rest) => {
  const twoClasses = [s, rest].every((x) => (x.num_classes || 2) === 2); // otherwise the averages could not be compared either
  return { short: scope(s),
    text: `The rest of the column is ${rest.mode === "macro" ? `an ${scope(rest)}` : `about ${scope(rest)}`}, so this score cannot be compared with it.${twoClasses
      ? "" : " The accuracy can be compared."}`,
    here: twoClasses && 'Under Settings, "Average over all classes" measures all of them in the same way.' };
};
const otherRows = (own, rest) => ({ short: own,
  text: `The rest of the column rests on ${rest}. The test data has changed in between, so this score cannot be compared with it.`,
  here: "Open the older one and run it again." });
export const cutAt = (tokens) => ({ short: `up to ${plural(tokens, "token")}`,
  text: "The model cannot read more than that. The rest of longer code was cut off." });
const withNotes = (count) => ({ short: plural(count, "note"), name: "Notes", here: "Open the score to read what the evaluation says about it." }); // a copy has the notes

/** Notes of a report that say nothing new next to a remark or to the head of the column. */
const TOLD = [
  /^Every row used from .+ belongs to class /, /^The model gives all [\d,]+ rows the label /, /has layers that were chosen because /,
  /^Only the first [\d,]+ rows of /, / reads at most [\d,]+ tokens, so longer examples are cut /, /^No label in .+ is 1, so F1, /,
];
/** Notes with the numbers behind a remark and with advice. The remark leads to them, and a copy has them. */
const BEHIND_A_REMARK = [/ is worse than guessing: /, / may (number the classes|be) in another order than the model/, / With this label for every row, the F1 of class /];
const isOne = (kinds) => (note) => kinds.some((kind) => kind.test(note));

/** What remarks mean, each one once: [["One label for all", "The model ..."], ...]. `name` stands for several, such as "2 notes". */
export const explain = (remarks) => [...new Map(remarks.map(({ short, name = short, text, here }) => {
  const all = [text, here].filter(Boolean).join(" ");
  return [all, [name[0].toUpperCase() + name.slice(1), all]];
})).values()];

/**
 * Over how many classes F1 is averaged: 0 if it is about one class, Infinity if the evaluation does not say it. What
 * counts are the classes in the data and in the answers of the model, so two models can differ on the same data.
 */
const averagedOver = (s) => (s.mode === "macro" ? s.num_classes || Infinity : 0);

/** What F1 measures: such an average or one class, by the label it has in the test data. An older report does not say this label. */
const inData = (s) => (s.positive_class || {}).in_data ?? "1";
const measured = (s) => averagedOver(s) || `class ${inData(s)}`;

/** The largest group of scores that have the same `trait`, the first one if several are as large. */
function mostCommon(scores, trait) {
  const groups = new Map();
  for (const s of scores) groups.set(trait(s), [...(groups.get(trait(s)) || []), s]);
  return [...groups.values()].reduce((most, group) => (group.length > most.length ? group : most), []);
}

/**
 * One column of the table of scores. `cells` hold the `summary` of an evaluation, if there is one. As a rule, the scores
 * rest on `length` tokens. Returns `about`, what the numbers are, `rows`, which rows they rest on, and for each cell its
 * `value`, whether it is the `best`, `remarks`, the most important one first, and `notes`, those of its report that say
 * more than the table does. What cannot be compared is never the best.
 */
export function readColumn(cells, { show, name, length }) {
  const done = cells.map((c) => c.summary).filter(Boolean);
  const usual = mostCommon([...done].sort((a, b) => averagedOver(a) - averagedOver(b) || 0), measured); // Infinity - Infinity is no number
  const rows = done.length > 0 && rowsUsed(mostCommon(done, rowsUsed)[0]);
  const common = (values) => { const known = new Set(values.filter(Boolean)); return known.size === 1 ? [...known][0] : undefined; };
  // It is the same class of the test data for all of them. A model can have another number for it.
  const name1 = common(usual.map((s) => s.positive_class && s.positive_class.name));
  const mixed = new Set(usual.map((s) => (s.positive_class || {}).label ?? 1)).size > 1;
  const about = show !== "accuracy" && usual.length > 0 && { mode: usual[0].mode, num_classes: common(usual.map((s) => s.num_classes)),
    positive_class: mixed && name1 ? { label: name1 } : { ...usual[0].positive_class, name: name1 } };
  const read = cells.map(({ summary: s }) => {
    if (!s) return { value: null, remarks: [], notes: [] };
    const chosen = s.layers_chosen_on_this_data;
    const against = [DOUBTS[s.doubt], chosen && CHOSEN, rowsUsed(s) !== rows && otherRows(rowsUsed(s), rows),
      about && measured(s) !== measured(usual[0]) && otherScope(s, about)].filter(Boolean);
    const notes = (s.notes || []).filter((note) => !isOne(TOLD)(note));
    return { value: s[show], fair: !against.length, notes,
      remarks: [...against, s.max_length < length && cutAt(s.max_length), !notes.every(isOne(BEHIND_A_REMARK)) && withNotes(s.notes.length)].filter(Boolean) };
  });
  const fair = read.filter((c) => c.fair && Number.isFinite(c.value)).map((c) => c.value);
  const best = fair.length > 1 ? score(Math.max(...fair)) : null; // two that look the same are both the best
  return { about: about && `${name}${about.mode === "macro" ? "," : " of"} ${scope(about)}`, rows,
    cells: read.map((c) => ({ ...c, best: Boolean(c.fair) && score(c.value) === best })) };
}
