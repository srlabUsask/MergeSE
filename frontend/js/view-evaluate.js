// The Evaluate page. The table of scores is also the form: rows are models, columns are test
// data, and one button fills in whatever is missing.
import { access, recall, remember, staysFilled } from "./access.js";
import { addDataDialog, uploadModelDialog } from "./add.js";
import { api } from "./api.js";
import { announce, beforeClick, button, copyButton, field, fill, h, icon, inFull, note, notify, notifyError, refill, sentence, setFieldError, soft } from "./dom.js";
import { listed, plural, score, scoring, settingsInWords, toCsv, toLatex } from "./format.js";
import { picker } from "./picker.js";
import { choices, drawExamples, empty, notLoaded, stageText } from "./parts.js";
import { cutAt, evalKey, evalProblem, explain, extendTable, isAway, madeOtherwise, numberProblem, readColumn, readNumber, scope, SCORING, settingsOf } from "./rules.js";
import { activeJobs, datasetFacts, datasetGroups, findDataset, findModel, hubDatasets, isActive, isGone, jobStarted, labelOf, lentBy, loadJobs, loadLibrary, loadLimits, mergeOf, missingJobs, modelFacts, modelGroups, namesOf, on, pause, rowsIn, store, untilBack } from "./store.js";
import { inPageWords } from "./words.js";

const SAVED = "mergese.table";
// wrong: what somebody typed that is no number for a setting, by its name in a request. It stays in the field.
const blank = () => ({ models: [], data: [], limit: null, maxLength: 512, batch: 16, metric: "auto", show: "f1", wrong: {} });
const SHOWN = [["f1", "F1"], ["precision", "Precision"], ["recall", "Recall"], ["accuracy", "Accuracy"]];
const load = () => ({ ...blank(), ...recall(SAVED) });
const save = () => remember(SAVED, table);
let table = load();

/** Has this model no classifier that can be used? The library sees if there is none. An evaluation looks closer, also at models that it does not know. */
function lacksHead(ref) {
  const { model } = findModel(ref) || {};
  return (model && model.has_head === false)
    || store.jobs.some((j) => j.kind === "evaluate" && j.params.model === ref && /“Classifier from”/.test(inPageWords(j.error)));
}

export function addToTable(additions) {
  table = extendTable(table, additions, lacksHead);
  save();
  access.begun.add("evaluate");
  tell();
}

/** Put an evaluation into the table, and score everything there like this one. `params` is a request for it. */
export const addEvaluation = (params) => addToTable({ models: [{ ref: params.model, head: params.head_from || null }], data: [params.dataset_ref],
  settings: { ...settingsOf(params), batch: params.batch_size || 16, wrong: {} } });

const requestFor = (row, dataset) => ({
  model: row.ref, dataset_ref: dataset, task: (findDataset(dataset) || {}).task || "custom", ...(row.head ? { head_from: row.head } : {}),
  max_length: table.maxLength, batch_size: table.batch, metric: table.metric, ...(table.limit ? { limit: table.limit } : {}),
});

/** Finds the place of an evaluation in the table by its request, see evalKey. What it has to know about the data is looked up once. */
function places() {
  const rows = new Map();
  return (request) => {
    const data = request.dataset_ref;
    if (!rows.has(data)) rows.set(data, rowsIn(data));
    return evalKey(request, rows.get(data));
  };
}

/** The evaluation that counts for each place in the table: the newest one that nobody has cancelled. */
function evaluations(keyOf) {
  const jobs = new Map();
  for (const job of store.jobs) {
    if (job.kind === "evaluate" && job.status !== "cancelled" && !jobs.has(keyOf(job.params))) jobs.set(keyOf(job.params), job);
  }
  return jobs;
}

// ---- queue -------------------------------------------------------------------
// The server takes a few jobs at a time per person. The rest wait here, in the open page.
// [{body, where, known, lost, full}]: `known` are the jobs that say nothing about this one, null = not looked at yet, `lost`
// counts how often nobody answered, and `full` is true if the server had no room for it the last time.
const queue = [];
let pumping = false;
let refused = []; // [{body, message}] of requests that the server did not accept
const watchers = new Set();
const tell = () => { store.queued = queue.length; watchers.forEach((fn) => fn()); };
/** Wait before an evaluation is sent again, but no longer than somebody wants it, and wants it in this workspace. */
async function rest(seconds, next) {
  for (const end = Date.now() + 1000 * Math.min(60, seconds); Date.now() < end && queue[0] === next && next.known;) await pause(500);
}
const PATIENCE = 5; // so often a request is sent again if the server is there, but does not answer this one
/** The same evaluation was started since then: by this request, if only the answer was lost, by an earlier one that somebody
 *  has stopped too late, or in another tab. Nothing runs twice, and the table shows what became of it. One that has failed
 *  can be older than the page knew when somebody pressed "Run", so it only counts if it may come from this request. */
function isStarted({ body, known, lost }) {
  const keyOf = places();
  const job = evaluations(keyOf).get(keyOf(body));
  return Boolean(job) && !known.has(job.id) && (job.status !== "error" || lost > 0);
}

async function pump() {
  if (pumping) return;
  pumping = true;
  let told = false;
  try {
    while (queue.length) {
      const next = queue[0];
      const sent = () => { const i = queue.indexOf(next); if (i >= 0) queue.splice(i, 1); }; // "Stop" may have emptied it
      if (!next.known) { // the page has another workspace now. What is done or runs there already does not run again
        if (!store.jobsLoaded) { await pause(500); continue; }
        next.known = new Set(store.jobs.filter((j) => j.status === "error").map((j) => j.id));
      }
      if (isStarted(next)) { sent(); tell(); continue; }
      const slots = (store.limits && store.limits.max_active_jobs) || 2;
      if (activeJobs().length >= slots) { await pause(1500); continue; }
      try {
        await loadJobs(); // another tab may have sent it since the last look, or something else in its place
      } catch (err) { await untilBack(err); continue; }
      const wanted = () => queue[0] === next && Boolean(next.known); // it may be stopped, or the page gets another workspace
      if (!wanted() || isStarted(next) || activeJobs().length >= slots) continue;
      try {
        const { job } = await api("/api/evaluate", { method: "POST", body: next.body, wanted });
        if (!next.known) continue; // the workspace that has this job is not the one of this page any more
        sent();
        await jobStarted(job);
      } catch (err) {
        if (err.name === "AbortError" || !next.known) continue;
        if (err.status === 429) {
          await loadLimits().catch(() => {}); // another tab may have used up the day
          if (!(store.limits && store.limits.jobs_remaining_today === 0)) {
            next.full = true;
            tell();
            await rest(err.retryAfter || 5, next);
            continue;
          }
        }
        if (isAway(err) && next.lost < PATIENCE) {
          next.lost += 1;
          await untilBack(err);
          if (next.lost > 1) await rest(err.retryAfter || 2 ** next.lost, next);
          continue;
        }
        sent();
        refused.push({ body: next.body, message: inFull(err) });
        if (err.status === 429 || isAway(err)) { // no budget, or no answer: the rest would fail the same way
          queue.length = 0;
          notifyError(err);
        } else {
          announce(`${next.where}: ${err.message}`);
          if (!told) loadLibrary().catch(() => {}); // something that it needs may be gone
          if (!told && !watchers.size) notify("An evaluation did not start.", { kind: "bad", action: { href: "#/evaluate", label: "See why" } });
          told = true;
        }
      }
      tell();
    }
  } finally {
    pumping = false;
    tell();
  }
}
window.addEventListener("beforeunload", (e) => { if (queue.length) e.preventDefault(); });
/** The page has another workspace. Returns whether the table stays as it is. */
export function moveTable(goesOn) {
  const saved = load();
  const stays = goesOn && staysFilled("evaluate", table, saved, blank());
  if (!stays) table = saved;
  for (const next of queue) next.known = null; // also for the one that is on its way
  if (!goesOn) queue.length = 0; // what waits here belongs to the other workspace
  refused = [];
  if (JSON.stringify(table) !== JSON.stringify(saved)) save(); // what is stored may have changed since, by another tab
  tell();
  return stays;
}

// ---- view ----------------------------------------------------------------------
export function evaluateView(root) {
  const examples = h("p", { class: "examples" });
  const adders = h("div", { class: "adders" });
  const box = h("div", {});
  const actions = h("div", { class: "row table-actions", tabindex: "-1" });
  const remarks = h("div", {});
  const based = h("span", { class: "help" });
  let options = settings();
  let told = null; // the last remark about scores with other settings, null before the table is drawn for the first time
  fill(root, h("div", { class: "page-head" }, h("h1", {}, "Evaluate models on labelled code"),
    h("p", { class: "lead" }, "Every model is scored on all the test data you add. Put a merged model next to the ones it was made from to see what it kept."), examples),
  adders, box, actions, remarks, options);

  // An upload goes straight into the table: its dialog opens after the sign-in, and that can draw these fields anew.
  const addModel = picker({ label: "Add a model", groups: modelGroups,
    onUpload: () => uploadModelDialog((ref) => addToTable({ models: [{ ref, head: null }] })),
    onPick: (ref) => { if (ref) { addToTable({ models: [{ ref, head: null }] }); addModel.set(null); } draw(); } });
  const addData = picker({ label: "Add test data", groups: datasetGroups, facts: datasetFacts, hub: false, what: "test data", placeholder: "Search",
    uploadLabel: () => (hubDatasets() ? "Upload a CSV or use a Hugging Face dataset" : "Upload a CSV"), onUpload: () => addDataDialog((ref) => addToTable({ data: [ref] })),
    onPick: (ref) => { if (ref) { addToTable({ data: [ref] }); addData.set(null); } draw(); } });
  fill(adders, field("Add a model", addModel.root, { name: "model" }), field("Add test data", addData.root, { name: "data" }));

  function settings() {
    const number = (key, name, label, help) => {
      const read = () => (key === "limit" && !input.value.trim() ? null : readNumber(input.value, SCORING[name].kind)); // null: every row
      const wrong = () => read() !== null && numberProblem(SCORING[name], read());
      let pause;
      const take = () => {
        clearTimeout(pause);
        if (wrong()) table.wrong[name] = input.value; else { table[key] = read(); delete table.wrong[name]; }
        save();
        draw();
      };
      const input = h("input", { type: "text", inputmode: "numeric", placeholder: key === "limit" ? "All" : null, value: table.wrong[name] ?? table[key] ?? "",
        // A message goes as soon as the text is right, and the table follows when the typing stops.
        oninput: () => {
          if (!wrong()) setFieldError(options, name, null);
          clearTimeout(pause);
          pause = setTimeout(take, 500);
        },
        onchange: () => { clearTimeout(pause); beforeClick(() => { take(); mark(); }); } });
      return field(label, input, { name, help });
    };
    const metric = h("select", { onchange: () => { table.metric = metric.value; save(); draw(); } },
      h("option", { value: "auto" }, "Automatic"), h("option", { value: "binary" }, "Class 1 only"), h("option", { value: "macro" }, "Average over all classes"));
    metric.value = table.metric;
    return h("details", { class: "eval-settings" }, h("summary", {}, h("span", {}, "Settings"), based), h("div", { class: "settings-grid" },
      number("limit", "limit", "Rows to score", "Leave empty for no limit. A number takes a random sample, the same for every model."),
      number("maxLength", "max_length", "Longest input, in tokens", "Longer code is cut off."),
      number("batch", "batch_size", "Rows per batch", "Changes speed and memory, not the scores."),
      field("Precision, recall and F1", metric, { help: "Automatic means class 1 when there are two classes, otherwise the average, also called macro." })),
    h("p", { class: "help" }, "A score counts only for the settings it was made with. Change them and the table shows what still has to run."));
  }

  /** What is going on with the evaluations that this browser knows, by their place in the table. */
  function progress() {
    const keyOf = places();
    return { keyOf, jobs: evaluations(keyOf), queued: new Set(queue.map((q) => keyOf(q.body))),
      refusals: new Map(refused.map((r) => [keyOf(r.body), r.message])) };
  }

  /** Everything the table needs to know about one cell. `where` names its row and column. */
  function cell(row, dataset, where, { keyOf, jobs, queued, refusals }) {
    const body = requestFor(row, dataset);
    const key = keyOf(body);
    const model = findModel(row.ref);
    const gone = (what) => ({ short: "Removed", text: `This ${what} is no longer on the server.` });
    const problem = (isGone(row.ref) && gone("model")) || (isGone(row.head) && gone("classifier")) || (isGone(dataset) && gone("test data"))
      || evalProblem(model, findDataset(dataset), row.head && (findModel(row.head) || { label: labelOf(row.head) }));
    const job = jobs.get(key);
    const refusal = refusals.get(key);
    let state = "missing";
    if (queued.has(key)) state = "queued";
    else if (missingJobs()) state = "unknown";
    else if (job && isActive(job)) state = "active";
    else if (job && job.status === "done") state = "done";
    else if (problem) state = "blocked";
    else if (refusal || (job && job.status === "error")) state = "failed";
    return { where, body, job, state, problem, refusal, message: refusal || inPageWords(job && job.error),
      summary: state === "done" ? job.summary : null };
  }

  /** Says at every setting that is wrong what can be used there. Returns the first of these fields. */
  const mark = () => Object.keys(SCORING).filter((name) => name in table.wrong)
    .map((name) => setFieldError(options, name, numberProblem(SCORING[name], table.wrong[name])))[0];

  /** Every Run button comes here. As long as a setting is wrong, it leads there: nobody asked for the number from before. */
  function start(cells) {
    const wrong = mark();
    if (wrong) { options.open = true; wrong.scrollIntoView({ block: "center" }); wrong.focus({ preventScroll: true }); return; }
    if (!access.point()) announce(`Starting ${plural(cells.length, "evaluation")}`);
    const keyOf = places();
    const again = new Set(cells.map((c) => keyOf(c.body)));
    refused = refused.filter((r) => !again.has(keyOf(r.body)));
    const known = new Set(store.jobs.map((j) => j.id));
    queue.push(...cells.map(({ body, where }) => ({ body, where, known, lost: 0 }))); // whatever waits has no Run button
    tell();
    if (store.offline) access.hurry();
    pump();
  }

  function draw() {
    setFieldError(adders, "model", addModel.problem);
    setFieldError(adders, "data", addData.problem);
    const { models, data } = table;
    const refs = models.flatMap((m) => [m.ref, m.head].filter(Boolean)); // lenders can have equal names, too
    const named = namesOf(refs);
    const nameOf = (ref) => named[refs.indexOf(ref)] || labelOf(ref);
    const names = models.map((m) => nameOf(m.ref));
    const lent = models.map((m) => m.head && lentBy(nameOf(m.head)));
    const rows = names.map((name, r) => (lent[r] ? `${name} ${lent[r]}` : name));
    // The rows of one model differ in nothing else, and on a phone the choice below them has no room for the name.
    const facts = models.map((m, r) => (names.indexOf(names[r]) !== names.lastIndexOf(names[r]) && lent[r]) || modelFacts(findModel(m.ref)));
    const columns = namesOf(data);
    const known = progress();
    const grid = models.map((row, r) => data.map((d, c) => cell(row, d, `${rows[r]} on ${columns[c]}`, known)));
    const all = grid.flat();

    // What waits is sent, whatever became of the table since.
    const waiting = queue.length;
    const hidden = waiting - all.filter((c) => c.state === "queued").length;
    const which = hidden === 0 ? "" : ` ${waiting === 1 ? "It" : hidden === waiting ? "They" : `${hidden} of them`} ${hidden === 1 ? "is" : "are"} no longer in this table.`;
    const stop = waiting > 0 && button("Stop after the running ones", { onclick: () => { queue.length = 0; tell(); } });
    const they = `${plural(waiting, "evaluation")} will start`;
    const wait = waiting > 0 && note("info", `${store.offline ? `${they} when the server answers again`
      : access.asking ? `${access.wants} at the top of the page first, then ${they}`
        : `${they} ${queue[0].full ? "when the server has room" : activeJobs().length ? "when the running ones finish" : "in a moment"}`}.${which} Keep this page open until then.`);

    refill(based, settingsInWords(table));
    options.hidden = !models.length || !data.length;
    if (options.hidden) {
      const chosen = [...models.map((m, r) => chip(rows[r], () => removeModel(m))), ...data.map((d, c) => chip(columns[c], () => removeData(d)))];
      refill(box, empty(models.length ? "Now add test data" : data.length ? "Now add a model" : "No scores yet",
        "The table appears as soon as there is one model and one set of test data."), chosen.length > 0 && h("div", { class: "row" }, chosen));
      refill(actions, stop); refill(remarks, wait);
      return;
    }

    const scored = all.filter((c) => c.summary);
    const lengths = new Set(scored.map((c) => c.summary.max_length));
    const length = lengths.size === 1 ? [...lengths][0] : table.maxLength;
    const [, name] = SHOWN.find(([key]) => key === table.show);
    const kinds = columns.map((_, c) => {
      const { about, rows: used, cells } = readColumn(grid.map((r) => r[c]), { show: table.show, name, length });
      cells.forEach((facts, r) => Object.assign(grid[r][c], facts));
      return { about, used };
    });
    const bold = scored.some((c) => c.best) && `The best ${scored.some((c) => !c.fair) ? "comparable " : ""}score in each column is bold.`;
    refill(box,
      h("div", { class: "table-top" }, choices("Show", SHOWN, table.show, (v) => { table.show = v; save(); draw(); })),
      h("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-label": "Scores" },
        h("table", { class: "scores" },
          h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Model"), data.map((d, c) => h("th", { scope: "col" }, headCell(columns[c], [datasetFacts(findDataset(d) || { ref: d }, kinds[c].used), kinds[c].about], () => removeData(d)))))),
          h("tbody", {}, models.map((row, r) => h("tr", {},
            h("th", { scope: "row" }, headCell(names[r], [facts[r]], () => removeModel(row), rows[r]), headChoice(row, nameOf)),
            grid[r].map((c) => h("td", { tabindex: "-1" }, cellContent(c)))))))));

    const todo = all.filter((c) => c.state === "missing" || c.state === "failed");
    const left = store.limits && store.limits.jobs_remaining_today;
    refill(actions,
      todo.length > 0 && button(todo.length === 1 ? "Run 1 evaluation" : `Run ${todo.length} evaluations`, { class: "primary", onclick: () => start(todo) }),
      stop,
      scored.length > 0 && [copyButton(() => csv(nameOf, columns, grid), "Copy as CSV"), copyButton(() => latex(rows, columns, grid,
        [`${name}, ${scoring({ ...table, maxLength: length })}`, ...kinds.map(({ about, used }, c) => used && `${columns[c]}: ${[about, used].filter(Boolean).join(", ")}`), bold]), "Copy as LaTeX")],
      bold && h("span", { class: "help" }, bold));
    const legend = explain([...scored.flatMap((c) => c.remarks.slice(0, 1)), ...(length < table.maxLength ? [cutAt(length)] : [])]);
    const why = new Map(); // what is said about cells -> which ones
    for (const c of all) {
      const text = c.state === "blocked" ? !/^Needs/.test(c.problem.short) && c.problem.text : c.state === "failed" && c.message;
      if (text) why.set(text, [...(why.get(text) || []), c.where]);
    }
    const unknown = missingJobs("scores");
    const done = [...known.jobs.values()].filter((j) => j.status === "done").map((j) => j.params);
    const other = madeOtherwise(all.filter((c) => c.state === "missing").map((c) => c.body), done, known.keyOf);
    const otherwise = other && `${plural(other.count, "score")} ${other.count === 1 ? "was" : "were"} made with other settings: ${settingsInWords(other.settings)}.`;
    if (otherwise && told !== null && told !== otherwise) announce(otherwise); // whoever cannot see the table would miss that scores are gone
    told = otherwise || "";
    refill(remarks, unknown && notLoaded(unknown),
      other && note("info", otherwise, " ", h("button", { type: "button", class: "link", onclick: () => useSettings(other.settings) }, "Use these settings")),
      wait,
      Number.isFinite(left) && todo.length > left && note("warn", left === 0 ? "You have used all of today's jobs." : `Each evaluation is one job, and you have ${left} left today.`),
      why.size + legend.length > 0 && h("ul", { class: "problems" }, [...[...why].map(([text, cells]) => [listed(cells, cells.length > 3 ? 2 : 3), text]), ...legend]
        .map(([about, text]) => h("li", {}, h("b", {}, soft(`${about}: `)), sentence(text)))));
  }

  function cellContent(c) {
    if (c.state === "done") {
      if (!c.summary) return h("a", { href: `#/results/${c.job.id}` }, "Finished");
      const remarks = c.remarks.map((r) => r.short);
      // What can be seen comes first and in one piece: that is how people name it who control the page by voice.
      const spoken = [score(c.value), ...remarks, c.best && "the best in this column", c.where, "see details"].filter(Boolean).join(", ");
      return h("a", { class: `score${c.best ? " best" : ""}`, href: `#/results/${c.job.id}`, "aria-label": spoken },
        score(c.value), remarks.length > 0 && [" ", h("span", { class: "help" }, soft(remarks[0]))]);
    }
    if (c.state === "active") return h("a", { class: "waiting", href: `#/results/${c.job.id}`, title: stageText(c.job) }, h("span", { class: "spin", "aria-hidden": "true" }), c.job.status === "running" ? running(c.job) : "Waiting");
    if (c.state === "queued") return h("span", { class: "waiting" }, "Waiting");
    if (c.state === "unknown") return h("span", { class: "quiet" }, missingJobs().short);
    if (c.state === "blocked") return h("span", { class: "quiet" }, c.problem.short);
    if (c.state === "failed" && c.job && !c.refusal) return h("a", { class: "failed", href: `#/results/${c.job.id}`, "aria-label": `Failed, ${c.where}, see why` }, icon("stop"), "Failed");
    return button("Run", { class: "small", "aria-label": `Run ${c.where}`, onclick: () => start([c]) });
  }
  const running = (job) => (job.progress && job.progress.total ? `${Math.floor((100 * job.progress.done) / job.progress.total)}%` : "Running");

  /** Models without a classifier can borrow the trained one of another model, most likely of one that stands next to them.
   *  With another one, the model gets another row. */
  function headChoice(row, nameOf) {
    if (!row.head && !lacksHead(row.ref)) return null;
    const name = nameOf(row.ref);
    const rows = table.models.filter((m) => m.ref === row.ref);
    const free = (ref) => ref !== row.ref && !rows.some((m) => m !== row && m.head === ref);
    const near = table.models.filter((m) => !m.head && !isGone(m.ref) && !lacksHead(m.ref)).map((m) => m.ref);
    const lenders = [{ title: "In this table", items: near.map((ref) => ({ ref })) },
      ...modelGroups().map((g) => ({ ...g, items: g.items.filter((x) => x.model && x.model.has_head && !near.includes(x.ref)) }))]
      .map((g) => ({ ...g, items: g.items.filter((x) => free(x.ref)) })).filter((g) => g.items.length);
    const sel = h("select", { "aria-label": `Classifier from, for ${name}`, onchange: (e) => { row.head = e.currentTarget.value || null; save(); draw(); } },
      free(null) && h("option", { value: "" }, "Choose"),
      lenders.map((g) => h("optgroup", { label: g.title }, g.items.map((x) => h("option", { value: x.ref }, nameOf(x.ref))))));
    if (row.head && ![...sel.options].some((o) => o.value === row.head)) sel.append(h("option", { value: row.head }, nameOf(row.head)));
    sel.value = row.head || "";
    const more = row === rows.at(-1) && row.head && lacksHead(row.ref) && lenders.some((g) => g.items.some((x) => x.ref !== row.head));
    return h("div", { class: "borrow" }, h("label", {}, h("span", {}, "Classifier from"), sel),
      more && h("button", { type: "button", class: "link", "aria-label": `Add another classifier for ${name}`, onclick: () => {
        addToTable({ models: [{ ref: row.ref, head: null }] });
        draw();
        box.querySelectorAll("tbody tr")[table.models.findIndex((m) => m.ref === row.ref && !m.head)].querySelector("select").focus();
      } }, "Add another classifier"));
  }

  const headCell = (name, facts, onRemove, label = name) => h("div", { class: "head-cell" },
    h("div", {}, soft(name), facts.filter(Boolean).map((text) => h("span", { class: "help" }, soft(text)))), removeButton(label, onRemove));
  const removeButton = (label, onclick) => h("button", { type: "button", class: "icon-btn small", "aria-label": `Remove ${label} from the table`, onclick }, icon("close"), h("span", { class: "word" }, "Remove")); // the word is for phones
  const chip = (label, onclick) => h("span", { class: "chip" }, label, removeButton(label, onclick));
  const removeModel = (row) => { table.models = table.models.filter((m) => m !== row); save(); draw(); addModel.input.focus(); };
  const removeData = (d) => { table.data = table.data.filter((x) => x !== d); save(); draw(); addData.input.focus(); };

  function csv(nameOf, columns, grid) {
    const lines = [["model", "test_data", "f1", "precision", "recall", "accuracy", "averaging", "f1_of", "rows", "rows_available", "first_rows_only",
      "max_length", "classifier_from", "doubt", "layers_chosen_on_this_data", "notes", "job", "merge_job", "merge_settings"]];
    table.models.forEach((m, r) => grid[r].forEach(({ summary: s, job }, c) => {
      if (!s) return;
      const merge = mergeOf(m.ref);
      lines.push([nameOf(m.ref), columns[c], s.f1, s.precision, s.recall, s.accuracy, s.mode, scope(s), s.n_examples, s.n_available, s.first_rows_only,
        s.max_length, m.head && nameOf(m.head), s.doubt, s.layers_chosen_on_this_data, (s.notes || []).map(inPageWords).join(" "), job.id, merge && merge.id, merge && madeWith(merge.params)]);
    }));
    return toCsv(lines);
  }
  /** What a merge was made with, on one line and in the words of the API. */
  const madeWith = (params) => Object.entries(params).filter(([key]) => key !== "name")
    .map(([key, value]) => `${key}=${[value].flat().map((v) => (v === null ? "-" : /:\/\//.test(v) ? labelOf(v) : v)).join(", ")}`).join("; ");
  function latex(rows, columns, grid, about) {
    // Whoever gets the copy cannot do anything on this page.
    const cells = grid.flat().map((c) => ({ ...c, remarks: c.remarks.filter((r) => r.text).map(({ short, text }) => ({ short, text })) }));
    const noted = new Map(); // what a report says -> the scores that it says it about
    for (const { where, notes } of cells) for (const text of notes.map(inPageWords)) noted.set(text, [...(noted.get(text) || []), where]);
    return toLatex(["Model", ...columns], rows.map((name, r) => [name, ...grid[r]]), [...about,
      ...cells.map((c) => c.remarks.length > 0 && `${c.where}: ${c.remarks.map((r) => r.short).join(", ")}`),
      ...explain(cells.flatMap((c) => c.remarks)).map(([short, text]) => `${short}: ${text}`),
      ...[...noted].map(([text, scores]) => `${listed(scores)}: ${text}`)].filter(Boolean));
  }

  /** The fields for the settings show what the table has now. */
  function redrawSettings() {
    const next = settings();
    next.open = options.open;
    options.replaceWith(next);
    options = next;
    draw();
  }
  function useSettings(wanted) {
    Object.assign(table, wanted, { wrong: {} });
    save();
    redrawSettings();
    options.querySelector("summary").focus(); // the button that was pressed is gone
  }
  const showExamples = () => drawExamples(examples, store.presets.filter((p) => p.kind === "evaluate"), (body) => { addEvaluation(body); redrawSettings(); });

  showExamples();
  mark();
  draw();
  const stops = [on("jobs", draw), on("offline", draw), on("library", () => { addModel.refresh(); addData.refresh(); draw(); }), on("limits", draw), on("presets", showExamples)];
  watchers.add(draw);
  return { stop: () => { stops.forEach((s) => s()); watchers.delete(draw); } };
}
