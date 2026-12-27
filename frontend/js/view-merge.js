// The Merge page. The form is a branch graph: base, one lane per model, merged model.
import { access, recall, remember, staysFilled } from "./access.js";
import { api } from "./api.js";
import { addDataDialog, uploadModelDialog } from "./add.js";
import { announce, beforeClick, button, busy, copyButton, errorBox, field, fill, goTo, h, icon, inFull, note, notifyError, refill, sentence, setFieldError, uid } from "./dom.js";
import { percent, plural } from "./format.js";
import { attachRail } from "./graph.js";
import { picker } from "./picker.js";
import { ABOVE, checkBody, checkKey, checkMerge, initialSettings, isBase, isHubId, isPretrained, mergeBody, mergeCommand, methodById,
  METHODS, ownBases, readNumber, recordedBase, SETTINGS, sourcesOf, suggestBase, weightsOf } from "./rules.js";
import { datasetFacts, datasetGroups, findModel, isActive, isGone, jobStarted, labelOf, loadJobs, loadLibrary, modelFacts, modelGroups,
  on, onlyHere, store } from "./store.js";
import { aboutCommand, drawExamples, optionRow, verdictBox } from "./parts.js";
import { inPageWords, reportInPageWords } from "./words.js";

const DRAFT = "mergese.draft";
// typed: what is in the field if that names no model, and ownTyped the same for its own base. About ownBase and accepted
// see ownBases in rules.js.
const emptyModel = () => ({ ref: null, typed: "", weight: 1, ownBase: null, ownTyped: "", accepted: null });
// baseFor: the models that the base came with, until it is known whether somebody chose it for them.
const blank = () => ({ models: [emptyModel(), emptyModel()], base: null, baseTyped: "", baseByHand: false, baseFor: null, method: "ties",
  settings: initialSettings(), encoderOnly: false, name: "" });

let kept; // the form as it was read or written last
let draft = load();

/** The page has another workspace. Returns whether the form stays as it is. */
export function moveDraft(goesOn) {
  const saved = load();
  const stays = goesOn && staysFilled("merge", draft, saved, blank());
  if (!stays) draft = saved;
  save(); // it belongs to this workspace now, whoever has filled it in
  return stays;
}

function load() {
  const d = recall(DRAFT);
  const form = d && Array.isArray(d.models) && d.models.length >= 2 ? { ...blank(), ...d, settings: { ...initialSettings(), ...d.settings } } : blank();
  kept = JSON.stringify(form);
  return form;
}
/** Every window has a form of its own, and all write to one place. So only write what somebody has changed here. */
function save() {
  const now = JSON.stringify(draft);
  if (now === kept) return;
  kept = now;
  remember(DRAFT, draft);
}

/** Put an earlier merge or an example back into the form, under its `name` only if there is no model with that name yet. */
export function editMerge(params, name = "") {
  const weights = weightsOf(params);
  const own = params.source_bases || [];
  const swap = params.method === "architecture";
  const models = swap ? sourcesOf(params) : params.models;
  draft = { ...blank(), method: params.method || "ties", encoderOnly: Boolean(params.encoder_only), name,
    models: models.map((ref, i) => ({ ref, weight: swap ? 1 : weights[i], ownBase: own[i] || null, accepted: own[i] ? null : params.base })),
    base: swap ? null : params.base || null, baseFor: models };
  for (const key of Object.keys(SETTINGS)) if (params[key] !== undefined && params[key] !== null) draft.settings[key] = params[key];
  save();
  access.begun.add("merge");
}

/** Merge models that were compared. If the form holds them with the same bases, everything else in it stays, too. */
export function mergeCompared(params) {
  if (checkKey(params) !== checkKey(checkBody(content()))) editMerge(params);
}

/** Start a new merge with one model already picked. */
export function mergeWith(ref) {
  access.begun.add("merge");
  const free = draft.models.find((m) => !m.ref);
  if (draft.models.some((m) => m.ref === ref)) return;
  if (free) Object.assign(free, { ref, typed: "" }); else draft.models.push({ ...emptyModel(), ref });
  save();
}

const entries = () => draft.models.map((m) => (m.ref ? findModel(m.ref) : null));
const sourceBases = () => ownBases(entries().map((entry, i) => ({ ...draft.models[i], entry })), draft.base, labelOf,
  (name) => isPretrained(name, store.library, labelOf));
/** What is in the form, for mergeBody and checkBody. */
const content = () => ({ picked: draft.models, base: draft.base, sourceBases: sourceBases(), name: draft.name.trim(),
  method: draft.method, settings: draft.settings, encoderOnly: draft.encoderOnly });

const link = (text, onclick) => h("button", { type: "button", class: "link", onclick }, sentence(text));

const reports = new Map(); // of compatibility checks, by the id of the job. They never change.
function reportOf(id) {
  if (!reports.has(id)) {
    reports.set(id, api(`/api/jobs/${id}/result`).then((d) => reportInPageWords(d.result)));
    reports.get(id).catch(() => reports.delete(id));
  }
  return reports.get(id);
}

export function mergeView(root) {
  const stops = [];
  const touched = new Set(); // fields whose problems may be shown
  const said = new Map(); // what somebody asked for and cannot have: the name of the field -> {text, holds}
  let asked = null; // id of the last check that was started here
  let pickers = []; // for the models. own: the one for the base of this model, while the page asks for it
  let dataPicker = null; // for the labelled data, if the method needs some
  let open = true; // false once the person has gone to another page
  stops.push(() => { open = false; });

  const isShown = (problem) => problem.atOnce || touched.has(problem.field);
  const byModel1 = () => draft.method === "architecture";
  const shares = () => {
    if (byModel1()) return draft.models.map(() => 0.5);
    const w = draft.models.map((m) => (Number.isFinite(m.weight) && m.weight > 0 ? m.weight : 0));
    const sum = w.reduce((a, b) => a + b, 0);
    return w.map((x) => (sum ? x / sum : 0));
  };
  function examine() {
    const ownProblem = ({ own }, i) => own && own.typed && (own.problem || `Pick the base of model ${i + 1}.`);
    const seen = checkMerge({ base: draft.base, baseEntry: draft.base && findModel(draft.base), baseProblem: baseRow.picker && baseRow.picker.problem,
      dataProblem: dataPicker && dataPicker.problem,
      method: draft.method, settings: draft.settings, encoderOnly: draft.encoderOnly, verdict: verdict(), nameOf: labelOf, gone: isGone,
      picked: draft.models.map((m, i) => ({ ...m, entry: entries()[i], problem: pickers[i].problem, ownProblem: ownProblem(pickers[i], i) })) });
    // First, so that what people are reading stays there when the page finds out the same by itself.
    for (const [name, { text, holds }] of said) if (holds()) seen.problems.unshift({ field: name, text, atOnce: true });
    return seen;
  }
  const request = () => mergeBody(content());

  // ---- page skeleton -------------------------------------------------------
  const examples = h("p", { class: "examples" });
  const rail = h("div", { class: "rail" });
  const baseRow = h("div", { class: "graph-row graph-base" });
  const baseNote = h("div", { class: "field-note", role: "status" });
  const modelRows = h("ol", { class: "graph-models" });
  const mergedRow = h("div", { class: "graph-row graph-merged" });
  const graph = h("div", { class: "graph" }, rail, h("div", { class: "graph-rows" }, baseRow, modelRows,
    h("div", { class: "graph-add" },
      button("Add a model", { class: "small", onclick: () => { addRow(); pickers[pickers.length - 1].input.focus(); } }, "plus"),
      button("Upload a model", { class: "small", onclick: () => uploadModelDialog(useUpload) })),
    mergedRow));
  const methods = h("fieldset", { class: "methods" });
  const encoderBox = h("input", { type: "checkbox", id: uid("enc"), onchange: () => { draft.encoderOnly = encoderBox.checked; update(); } });
  const classifier = h("section", {}, h("h2", {}, "Classifier"),
    h("p", { class: "help" }, "Classifiers are merged when all models have the same kind, for the same number of classes. ",
      h("a", { href: "#/help/fit" }, "More about classifiers")),
    h("label", { class: "check-line", for: encoderBox.id }, encoderBox, "Leave the classifiers out and merge only the encoder"));
  const side = h("aside", { class: "side", "aria-label": "Your merge" });

  fill(root,
    h("div", { class: "page-head" }, h("h1", {}, "Merge fine-tuned code models into one"),
      h("p", { class: "lead" }, "Pick models that were fine-tuned from the same base. MergeSE adds up what each one learned. No training, and for most methods no data."),
      examples),
    h("div", { class: "work" }, h("div", { class: "work-main" }, graph, methods, classifier), side));

  const graphRail = attachRail(graph, rail, () => ({
    base: baseRow.querySelector("[data-dot]"), models: [...modelRows.querySelectorAll("[data-dot]")], merged: mergedRow.querySelector("[data-dot]"),
  }), shares, () => draft.models.map((m) => Boolean(m.ref)));
  stops.push(graphRail.stop);

  /** For the button below the models. An upload can take long, so it leaves alone what somebody is doing by then. */
  function useUpload(ref) {
    if (!open) return; // the message says where the model is
    const free = draft.models.findIndex((m, i) => !m.ref && pickers[i].input.value === m.typed);
    if (free < 0) { addRow(ref); return; }
    Object.assign(draft.models[free], { ref, typed: "" });
    pickers[free].set(ref);
    changed(false);
  }

  // ---- rows ------------------------------------------------------------------
  function addRow(ref = null) {
    const m = { ...emptyModel(), ref };
    draft.models.push(m);
    modelRows.append(modelRow(m, draft.models.length - 1));
    changed(false);
  }

  function drawRows() {
    // base
    if (byModel1()) {
      fill(baseRow, h("div", { "data-dot": "" }, h("b", {}, "Base"), h("p", { class: "help" }, "Layer swap needs no base. It starts from model 1.")));
    } else {
      const base = picker({ label: "Base model", value: draft.base, typed: draft.baseTyped, groups: () => baseGroups(),
        placeholder: "Filled in when known", onUpload: uploadModelDialog,
        onPick: (ref, typed) => {
          Object.assign(draft, { base: ref, baseTyped: typed, baseByHand: Boolean(ref || typed), baseFor: null });
          touched.add("base");
          changed(false);
        } });
      const f = field("Base model", base.root, { name: "base", help: "The model that yours were fine-tuned from." });
      f.append(baseNote);
      base.root.setAttribute("data-dot", "");
      fill(baseRow, f);
      baseRow.picker = base;
    }
    // models
    pickers = [];
    fill(modelRows, draft.models.map((m, i) => modelRow(m, i)));
    // merged
    const name = h("input", { type: "text", maxlength: 80, value: draft.name, placeholder: "Named after its models",
      "data-dot": "", oninput: () => { draft.name = name.value; update(); } });
    fill(mergedRow, field("Name of the merged model", name));
    if (!byModel1()) draft.models.forEach((m, i) => { if (m.ownTyped) modelRows.children[i].editBase(); });
  }

  function modelRow(m, i) {
    const p = picker({ label: `Model ${i + 1}`, value: m.ref, typed: m.typed, groups: modelGroups, onUpload: (use) => uploadModelDialog(use),
      onPick: (ref, typed) => {
        Object.assign(m, { ref, typed, ownBase: null, ownTyped: "", accepted: null });
        stopEditing(i);
        touched.add(`model-${i}`);
        changed(false);
      } });
    pickers.push(p);
    p.root.setAttribute("data-dot", "");
    const pick = field(`Model ${i + 1}`, p.root, { name: `model-${i}` });
    const facts = h("div", { class: "help facts" });
    pick.append(facts);

    const weight = numberInput(`weight-${i}`, "number", m.weight, (v) => { m.weight = v; update(); });
    weight.setAttribute("aria-label", `Weight of model ${i + 1}`);
    const share = h("span", { class: "share", "aria-hidden": "true" });
    const w = !byModel1() && field("Weight", h("div", { class: "weight" }, weight, share), { name: `weight-${i}` });

    const remove = h("button", { type: "button", class: "icon-btn", "aria-label": `Remove model ${i + 1}`,
      onclick: () => { draft.models.splice(i, 1); changed(true); goTo(pickers[Math.min(i, pickers.length - 1)].input); } }, icon("close"));
    const li = h("li", { class: `graph-row graph-model${byModel1() ? " no-weight" : ""}` }, pick, w, h("div", { class: "row-tools" }, remove));
    li.update = () => {
      remove.hidden = draft.models.length < 3;
      refill(share, percent(shares()[i], 0));
      drawFacts(facts, m, i);
    };
    li.editBase = () => { if (!p.own) editOwnBase(facts, m, i); };
    return li;
  }

  /** What is known about a picked model, and where to say it had another base. */
  function drawFacts(el, m, i) {
    const entry = m.ref && findModel(m.ref);
    const { own: question } = pickers[i];
    if (question) { question.redraw(); return; }
    if (!m.ref || byModel1()) { refill(el, m.ref ? modelFacts(entry) : ""); return; }
    const own = sourceBases()[i];
    const recorded = recordedBase(entry);
    const unused = !own && recorded && draft.base && !isBase(recorded, draft.base, labelOf);
    const measured = own ? `Its changes are measured from ${labelOf(own)}. `
      : unused ? `It says it was fine-tuned from ${recorded}, but its changes are measured from the base above. ` : "";
    const classes = entry && entry.model ? modelFacts({ model: { ...entry.model, recorded_base: null } }) : "";
    const where = isHubId(m.ref) && !entry ? "Downloaded from Hugging Face when the merge starts" : classes ? classes[0].toUpperCase() + classes.slice(1) : "";
    const useRecorded = () => { m.ownBase = recorded; changed(false); goTo(el.querySelector("button")); };
    refill(el, where && `${where}. `, measured,
      link(measured ? "Change this" : "Fine-tuned from a different base", () => goTo(editOwnBase(el, m, i))),
      unused && !m.ownBase && m.accepted !== draft.base
        && [h("br"), sentence(`Is ${recorded} another pre-trained model? `), link("Use it for this model", useRecorded)]);
  }

  /** No longer ask what model `i` was fine-tuned from. What was said about the question loses its place. */
  function stopEditing(i) {
    pickers[i].own = null;
    said.delete(`source-${i}`);
  }

  /**
   * Ask for the base of one model, until there is one. A text that names none stays in the field and stops the merge,
   * which would go on with another base than somebody meant. Returns the field, to lead there.
   */
  function editOwnBase(el, m, i) {
    const close = () => {
      const here = el.contains(document.activeElement); // no: a click somewhere else has ended it
      stopEditing(i);
      changed(false);
      if (here) el.querySelector("button").focus();
    };
    const use = (ref) => { Object.assign(m, { ownBase: ref, ownTyped: "", accepted: null }); close(); };
    const now = () => sourceBases()[i] || draft.base;
    const label = `Model ${i + 1} was fine-tuned from`;
    const p = picker({ label, value: m.ownTyped ? null : now(), typed: m.ownTyped, groups: () => baseGroups(), onUpload: uploadModelDialog,
      onPick: (ref, typed) => { if (typed) { m.ownTyped = typed; update(); } else use(ref); } });
    p.redraw = () => { if (!p.typed && p.value !== now()) p.set(now()); }; // the base above can change meanwhile
    pickers[i].own = p;
    fill(el, field(label, p.root, { name: `source-${i}` }),
      h("div", { class: "row" }, button("Done", { class: "small", onclick: () => { if (p.typed) goTo(p.input); else close(); } }),
        button("Use the base above", { class: "small", onclick: () => use(ABOVE) })));
    graphRail.draw();
    return p.input;
  }

  /** Bases: well-known pre-trained models first, then everything else. */
  function baseGroups() {
    const recorded = [...new Set(entries().map(recordedBase).filter(Boolean))].filter((ref) => !findModel(ref)).map((ref) => ({ ref, label: ref }));
    const groups = modelGroups();
    const hub = groups.filter((g) => g.title === "From Hugging Face");
    return [recorded.length && { title: "Recorded in your models", items: recorded }, ...hub, ...groups.filter((g) => !hub.includes(g))].filter(Boolean);
  }

  // ---- method ------------------------------------------------------------------
  function drawMethods() {
    dataPicker = null;
    fill(methods, h("legend", {}, h("h2", {}, "Method")), METHODS.map((m) => {
      const input = h("input", { type: "radio", name: "method", value: m.id });
      input.checked = m.id === draft.method;
      input.addEventListener("change", () => {
        const before = byModel1();
        draft.method = m.id;
        drawMethods();
        methods.querySelector("input[name=method]:checked").focus();
        if (before !== byModel1()) drawRows();
        update();
      });
      return h("div", { class: `method${input.checked ? " chosen" : ""}` }, optionRow(input, m.name, m.text),
        input.checked && m.settings.length > 0 && h("div", { class: "method-settings" }, m.settings.map(settingField)));
    }));
  }

  function settingField(key) {
    const s = SETTINGS[key];
    const help = (methodById(draft.method).help || {})[key] || s.help;
    const set = (v) => { draft.settings[key] = v; update(); };
    if (s.kind === "choice") {
      const sel = h("select", { onchange: () => set(sel.value) }, s.options.map(([v, text]) => h("option", { value: v }, text)));
      sel.value = draft.settings[key];
      return field(s.label, sel, { name: key, help });
    }
    if (s.kind === "dataset") {
      dataPicker = picker({ label: s.label, value: draft.settings[key] || null, groups: datasetGroups, facts: datasetFacts, placeholder: "Pick labelled data", hub: false, what: "test data",
        uploadLabel: "Add test data", onUpload: (use) => addDataDialog(use), onPick: (ref) => { touched.add(key); set(ref || ""); } });
      return h("div", { class: "wide" }, field(s.label, dataPicker.root, { name: key, help }));
    }
    return field(s.label, numberInput(key, s.kind, draft.settings[key], set), { name: key, help, unit: s.unit });
  }

  /**
   * A number in a text field. A number field drops what it does not like, so that Chromium makes 05 of 0,5. `take` gets
   * the number, or the text when it is none.
   */
  function numberInput(name, kind, value, take) {
    const input = h("input", { type: "text", inputmode: kind === "int" ? "numeric" : "decimal", value: String(value),
      oninput: () => take(readNumber(input.value, kind)),
      onblur: () => beforeClick(() => {
        if (readNumber(input.value, kind) !== input.value) input.value = input.value.trim().replace(",", "."); // how it was read
        touched.add(name);
        update();
      }) });
    return input;
  }

  // ---- side panel ----------------------------------------------------------------
  const go = button("Merge models", { class: "primary", onclick: () => busy(go, "Starting", submit) });
  const test = button("Check compatibility", { onclick: () => busy(test, "Starting", startCheck) });
  const summary = h("div", {});
  const failure = h("div", {});
  const checked = h("div", { class: "checked" });
  const command = h("pre", { tabindex: "0", "aria-label": "Command" }, h("code", {}));
  const about = h("div", {});
  fill(side, summary, failure, h("div", { class: "side-actions" }, go, test), checked,
    h("details", { class: "command" }, h("summary", {}, "Run it on your own computer"),
      h("div", { class: "code" }, command, copyButton(() => command.textContent)), about));

  function drawSummary({ notes, classifier: c, parts, fits }) {
    const count = (models) => models.filter((m) => m.ref).length;
    const n = count(draft.models);
    const facts = parts.map((p) => p.entry && p.entry.model);
    const known = facts.find(Boolean);
    const lines = [];
    if (n >= 2) {
      const shape = known ? `${plural(known.num_hidden_layers, "layer")}, width ${known.hidden_size}` : "the same size as each of yours";
      lines.push(h("p", {}, `${methodById(draft.method).name} merge of ${plural(count(parts) || n, "model")}.`,
        fits && ` The result is one model with ${shape}.`));
      const classes = facts[0] && facts[0].num_labels ? plural(facts[0].num_labels, "class", "classes") : "";
      if (c === "merged") lines.push(h("p", {}, `Its classifier knows ${classes}, so you can score it right away.`));
      if (c === "first") lines.push(h("p", {}, `It keeps the classifier of model 1${classes ? ` (${classes})` : ""}, so you can score it right away.`));
    } else {
      lines.push(h("p", {}, "Pick at least two models. You will see here what the merge does before you start it."));
    }
    const l = store.limits;
    if (l && l.jobs_remaining_today === 0) lines.push(note("warn", "You have used all of today's jobs. Run the merge on your own computer with the command below, or come back tomorrow."));
    const wrong = n >= 2 && root.querySelectorAll(".field-error").length;
    refill(summary, h("h2", {}, "Your merge"), lines, notes.filter((x) => !x.said).map((x) => note(x.kind, x.text)),
      wrong > 0 && note("bad", wrong === 1 ? "1 field needs your attention. It is marked in red." : `${wrong} fields need your attention. They are marked in red.`));
    const above = labelOf(draft.base);
    refill(baseNote, notes.filter((x) => x.field === "base").map((x) => note(x.kind, `${x.text} `,
      link(`Use ${labelOf(x.use)}`, () => useBase(x.use)),
      x.copy && [h("br"), sentence(`Is ${above} a copy of ${labelOf(x.use)}? `), link(`Use ${above} for all models`, useForAll)])));
  }

  /** All checks of what is in the form, the newest first. */
  function checks() {
    const now = checkKey(checkBody(content()));
    return store.jobs.filter((j) => j.kind === "inspect" && checkKey(j.params) === now);
  }
  /** The one to show. A check that came to nothing is told only to those who asked for it a moment ago. */
  const lastCheck = () => checks().find((j) => isActive(j) || j.status === "done" || j.id === asked);
  function verdict() {
    const job = checks().find((j) => j.status === "done");
    return job ? job.summary.verdict : null;
  }

  async function startCheck() {
    const { problems, parts } = examineAgain();
    const about = problems.filter((p) => /^(model-|source-|base)/.test(p.field));
    if (about.length) { reveal(about); return; }
    if (parts.length < 2) {
      const left = draft.models.findIndex((m) => m.weight === 0);
      sayAt(`weight-${left}`, "With the weight 0, this model is left out, so there is nothing to compare. Give it a higher weight.",
        () => (draft.models[left] || {}).weight === 0);
      return;
    }
    access.point();
    const form = request();
    try {
      const { job } = await api("/api/inspect", { method: "POST", body: checkBody(content()) });
      asked = job.id;
      jobStarted(job);
    } catch (err) {
      if (err.index !== undefined) err.index = parts[err.index].i; // its place in the form
      refuse(err, form, "check");
    }
  }

  async function drawCheck() {
    const job = lastCheck();
    if (!job) { fill(checked); return; }
    if (isActive(job)) {
      refill(checked, h("p", { class: "waiting" }, h("span", { class: "spin", "aria-hidden": "true" }),
        job.stage === "downloading" ? "Downloading the models" : "Comparing the models"));
      return;
    }
    if (job.status !== "done") { refill(checked, errorBox({ message: inPageWords(job.error) || "The check was cancelled." })); return; }
    let found;
    try {
      found = [verdictBox(await reportOf(job.id)),
        byModel1() && verdict() !== "INCOMPATIBLE" && h("p", { class: "help" }, "Layer swap needs no base and keeps the classifier of model 1. What the check says about bases and classifiers is for the other methods."),
        h("a", { href: `#/results/${job.id}` }, "See the full comparison")];
    } catch (err) { found = errorBox(err); }
    if (job.id === (lastCheck() || {}).id) refill(checked, found);
  }

  async function submit() {
    const { problems } = examineAgain();
    if (problems.length) { reveal(problems); return; }
    access.point();
    const form = request();
    try {
      const { job } = await api("/api/merge", { method: "POST", body: form });
      jobStarted(job);
      if (!open) return;
      draft.name = ""; // the next merge gets its own name
      save();
      location.hash = `#/results/${job.id}`;
    } catch (err) { refuse(err, form, "merge"); }
  }

  /** Before something is sent: what the server refused last time may work now. */
  function examineAgain() {
    fill(failure);
    said.clear();
    update();
    return examine();
  }

  /**
   * The server refuses `form`, a `what`. Its error stands at the field that it is about, for as long as this holds what
   * was sent. If something was deleted elsewhere, the new lists say what else is gone.
   */
  function refuse(err, form, what) {
    const { field: key, index } = err;
    if (key) Promise.all([loadLibrary(), loadJobs()]).catch(() => {});
    if (!open) { notifyError({ message: `Your ${what} did not start. ${err.message}`, hint: err.hint }); return; }
    const name = { models: `model-${index}`, source_bases: `source-${index}`, weights: "weight-0" }[key] || key;
    const place = (body) => JSON.stringify(index === undefined ? body[key] : (body[key] || [])[index]);
    const holds = () => place(request()) === place(form);
    const row = key === "source_bases" && holds() && modelRows.children[index];
    if (row) row.editBase();
    if (!key || !holds() || !root.querySelector(`[data-field="${CSS.escape(name)}"]`)) { fill(failure, errorBox(err)); return; }
    sayAt(name, inFull(err), holds);
  }

  /** Say something about a field for as long as it holds. */
  function sayAt(field, text, holds) {
    said.set(field, { text, holds });
    reveal([{ field, text }]);
  }

  /** Show these problems and lead to the first one, but not away from a field where somebody types by now. */
  function reveal(problems) {
    for (const p of problems) touched.add(p.field);
    update();
    const input = setFieldError(root, problems[0].field, problems[0].text);
    if (!input) return;
    if (document.activeElement.matches("input[type=text]")) { announce(problems[0].text); return; }
    input.scrollIntoView({ block: "center" });
    goTo(input, { preventScroll: true });
  }

  // ---- keeping it together -----------------------------------------------------------
  /**
   * The base follows the models, unless somebody chose it. In an earlier merge somebody did if the page would have
   * filled in another one for the same models.
   */
  function followModels() {
    if (!store.library.authenticated) return; // what the models record is not known yet
    const usual = (refs) => suggestBase(refs.map((ref) => recordedBase(findModel(ref))));
    if (draft.baseFor) {
      draft.baseByHand = draft.base !== null && draft.base !== usual(draft.baseFor);
      draft.baseFor = null;
    }
    if (!draft.baseByHand) draft.base = usual(draft.models.map((m) => m.ref));
  }

  /** Put in the base that the models name. */
  function useBase(ref) {
    draft.base = ref;
    draft.baseFor = draft.models.map((m) => m.ref); // so it follows them again
    changed(false);
    goTo(baseRow.picker.input);
  }

  /** The base above is the one that the models name, only under another name. */
  function useForAll() {
    entries().forEach((entry, i) => { if (recordedBase(entry)) draft.models[i].ownBase = ABOVE; });
    changed(false);
    goTo(baseRow.picker.input);
  }

  /** A model or the base changed. `rows` = other rows than before, so all of them are drawn again. */
  function changed(rows) {
    followModels();
    if (baseRow.picker && baseRow.picker.value !== draft.base) baseRow.picker.set(draft.base);
    if (rows) { touched.clear(); drawRows(); }
    update();
  }

  /** Bring the page in line with the form. A running job calls this every other second: what is right already stays. */
  function update() {
    save();
    const seen = examine();
    for (const el of root.querySelectorAll("[data-field]")) {
      const p = seen.problems.find((x) => x.field === el.dataset.field);
      setFieldError(root, el.dataset.field, p && isShown(p) ? p.text : null);
    }
    for (const li of modelRows.children) li.update();
    encoderBox.checked = draft.encoderOnly;
    classifier.hidden = byModel1();
    drawSummary(seen);
    refill(command.firstChild, mergeCommand(request(), labelOf, onlyHere));
    refill(about, aboutCommand(command.textContent));
    drawCheck();
    graphRail.draw();
  }

  const showExamples = () => drawExamples(examples, store.presets.filter((p) => p.kind === "merge"),
    (body) => { editMerge(body); drawMethods(); changed(true); });

  showExamples();
  drawRows();
  drawMethods();
  changed(false);
  stops.push(on("presets", showExamples), on("jobs", update), on("limits", update),
    on("library", () => { for (const p of [...pickers, ...pickers.map((x) => x.own), baseRow.picker, dataPicker]) if (p) p.refresh(); changed(false); }));
  return { stop: () => stops.forEach((s) => s()) };
}

