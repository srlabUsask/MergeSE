// What the page knows: models, test data, jobs. Views read it and listen for changes.
import { access } from "./access.js";
import { api } from "./api.js";
import { announce, notify } from "./dom.js";
import { datasetName } from "./files.js";
import { plural, score } from "./format.js";
import { verdictText } from "./parts.js";
import { KINDS } from "./rules.js";
import { lookup } from "./words.js";

export const store = {
  config: null,
  library: { uploads: [], server: [], jobs: [], suggestions: [], datasets: { bundled: [], uploads: [], server: [], suggestions: [] } },
  jobs: [],
  jobsLoaded: false,
  presets: [],
  presetsLoaded: false,
  limits: null,
  offline: "", // a sentence while the server does not answer
  queued: 0, // evaluations that this page has not sent yet
};

const listeners = new Map();
export function on(event, fn) {
  if (!listeners.has(event)) listeners.set(event, new Set());
  listeners.get(event).add(fn);
  return () => listeners.get(event).delete(fn);
}
const emit = (event, detail) => { for (const fn of [...(listeners.get(event) || [])]) fn(detail); };

export const pause = (ms) => new Promise((r) => { setTimeout(r, ms); });

export const isActive = (job) => job.status === "pending" || job.status === "running";
export const activeJobs = () => store.jobs.filter(isActive);

// ---- names -----------------------------------------------------------------
// Files expire, but the history should still say what was merged. Remember names per browser.
const LABELS = "mergese.names";
let labels = {};
try { labels = JSON.parse(localStorage.getItem(LABELS)) || {}; } catch { /* start empty */ }

function remember(items) {
  let changed = false;
  for (const it of items) if (it.label && labels[it.ref] !== it.label) { labels[it.ref] = it.label; changed = true; }
  if (!changed) return;
  const entries = Object.entries(labels).slice(-400);
  labels = Object.fromEntries(entries);
  try { localStorage.setItem(LABELS, JSON.stringify(labels)); } catch { /* names are a convenience */ }
}

/** The merge or export that made this model, as long as it is in the list. */
function jobOf(ref) {
  const [, id] = /^job:\/\/([A-Za-z0-9]+)/.exec(ref) || [];
  return (id && store.jobs.find((j) => j.id === id)) || null;
}

lookup.name = (ref) => (jobOf(ref) || {}).title || labels[ref]; // for sentences of the server

export function labelOf(ref) {
  if (!ref) return "a model";
  const job = jobOf(ref);
  if (job) return job.title;
  const item = findModel(ref) || findDataset(ref);
  if (item) return item.label;
  if (labels[ref]) return labels[ref];
  if (/^(upload|job|dataset):/.test(ref)) return store.library.authenticated ? "a removed file" : "a file";
  return datasetName(ref) || ref.replace(/^[a-z-]+:\/\//, ""); // all others have their name in the address
}

/** Names of models or data that stand side by side. Anybody can type a name that is there already, so equal ones say more. */
export function namesOf(refs) {
  const names = refs.map(labelOf);
  return refs.map((ref, i) => {
    const [, kind, id] = /^(job|upload|dataset):\/\/([^/]+)/.exec(ref) || [];
    const alone = refs.every((other, j) => other === ref || names[j] !== names[i]);
    return alone || !id ? names[i] : `${names[i]}, ${kind === "job" ? "job" : "upload"} ${id}`;
  });
}

/** The merge that a model comes from, also when the model is an export of the merged one. */
export function mergeOf(ref) {
  const job = jobOf(ref);
  return job && job.kind === "export" ? mergeOf(job.params.model) : job;
}

const modelsOf = (lib) => [...lib.jobs, ...lib.uploads, ...lib.server, ...lib.suggestions];
const datasetsOf = (lib) => [...lib.datasets.bundled, ...lib.datasets.uploads, ...lib.datasets.server, ...lib.datasets.suggestions];
export const findModel = (ref) => modelsOf(store.library).find((m) => m.ref === ref) || null;
export const findDataset = (ref) => datasetsOf(store.library).find((d) => d.ref === ref) || own.find((d) => d.ref === ref) || null;
export const onlyHere = (ref) => Boolean((findDataset(ref) || {}).only_here); // other people do not have this sample

/** Was on this server and is not there any more. Unknown while the library is still loading. */
export function isGone(ref) {
  if (!ref || !store.library.authenticated || !/^(upload|server|job|dataset|server-dataset|bundled):\/\//.test(ref)) return false;
  if (ref.startsWith("job://")) { // ask the job list: the library may not know a merge that finished a moment ago
    const job = jobOf(ref);
    return store.jobsLoaded && (!job || (!isActive(job) && !job.output));
  }
  return !findModel(ref) && !findDataset(ref);
}

// Hugging Face datasets people added themselves. The server needs no record of them.
const OWN = "mergese.datasets";
let own = [];
try { own = JSON.parse(localStorage.getItem(OWN)) || []; } catch { /* start empty */ }
function saveOwn() {
  try { localStorage.setItem(OWN, JSON.stringify(own)); } catch { /* lasts as long as this tab */ }
  emit("library");
}
export function addOwnDataset(ref) {
  if (!findDataset(ref)) { own.push({ ref, label: datasetName(ref) }); saveOwn(); }
}
export function removeOwnDataset(ref) {
  own = own.filter((d) => d.ref !== ref);
  saveOwn();
}
export const ownDatasets = () => own;

/** Groups for the model picker, most personal first. */
export function modelGroups() {
  const lib = store.library;
  return [
    { title: "Made here", items: lib.jobs },
    { title: "Your uploads", items: lib.uploads },
    { title: "On this server", items: lib.server },
    { title: "From Hugging Face", items: lib.suggestions },
  ].filter((g) => g.items.length);
}

/** One line under a model's name. */
export function modelFacts(item) {
  const m = item && item.model;
  if (!m) return "";
  const parts = [];
  if (m.recorded_base) parts.push(`from ${m.recorded_base}`);
  if (m.has_head === false) parts.push("no classifier");
  else if (m.num_labels) parts.push(plural(m.num_labels, "class", "classes"));
  return parts.join(", ");
}

export function datasetGroups() {
  const d = store.library.datasets;
  return [
    { title: "Your test data", items: d.uploads },
    { title: d.bundled.some((sample) => sample.only_here) ? "Samples" : "Samples of published benchmarks", items: d.bundled },
    { title: "On this server", items: d.server },
    { title: "From Hugging Face", items: [...own, ...(hubDatasets() ? d.suggestions : [])] },
  ].filter((g) => g.items.length);
}
/** One line about test data. `used` says which of its rows the scores next to it rest on, if there are some. */
export function datasetFacts(d, used = "") {
  if (!d) return used;
  const most = /^hf-dataset:/.test(d.ref) && hubRows();
  const parts = [used || (d.rows ? plural(d.rows, "row") : most ? `up to ${plural(most, "row")}` : "")].filter(Boolean);
  if (d.kind) parts.push(d.kind === "pair" ? "pairs of code" : "one piece of code per row");
  if (d.language) parts.push(d.language);
  return parts.join(", ");
}

/** How many rows of a dataset on Hugging Face this server reads at most, from its start. */
const hubRows = () => (store.config && store.config.limits && store.config.limits.hub_dataset_max_rows) || 0;

/** How many rows this test data has for a score, or Infinity as long as nobody knows. An evaluation of all rows tells it. */
export function rowsIn(ref) {
  const { rows } = findDataset(ref) || {};
  if (rows) return rows;
  const whole = store.jobs.find(({ kind, params, summary: s }) => kind === "evaluate" && params.dataset_ref === ref && s && s.n_available && !s.first_rows_only);
  return whole ? whole.summary.n_available : (/^hf-dataset:/.test(ref) && hubRows()) || Infinity;
}

const feature = (name) => !store.config || !store.config.features || store.config.features[name] !== false;
export const hubModels = () => feature("hub_models");
export const hubDatasets = () => feature("hub_datasets");

// ---- loading ---------------------------------------------------------------
/** Answers can arrive in another order than they were asked for. Only newer ones count. */
function turns() {
  let asked = 0;
  let shown = 0;
  return {
    next: () => (asked += 1),
    late: (turn) => { if (turn < shown) return true; shown = turn; return false; },
    skip: () => { shown = (asked += 1); }, // whatever was asked before now is out of date
  };
}
const libraryTurns = turns();
const jobTurns = turns();
const limitTurns = turns();

export async function loadLibrary(options) {
  const turn = libraryTurns.next();
  const lib = await api("/api/library", options);
  if (libraryTurns.late(turn)) return;
  store.library = lib;
  remember([...modelsOf(lib), ...datasetsOf(lib)]);
  emit("library");
}

/** Something was uploaded. It is in the library at once, also when that cannot be loaded right now. */
export async function uploaded(item) {
  libraryTurns.skip();
  const { uploads, datasets } = store.library;
  (item.ref.startsWith("dataset:") ? datasets.uploads : uploads).unshift(item);
  remember([item]);
  emit("library");
  await loadLibrary().catch(() => {});
}

export async function loadLimits() {
  if (!access.required) return;
  const turn = limitTurns.next();
  const limits = await api("/api/v1/limits");
  if (limitTurns.late(turn)) return;
  store.limits = limits;
  emit("limits");
}

export async function loadJobs() {
  const turn = jobTurns.next();
  const { jobs } = await api("/api/jobs");
  if (jobTurns.late(turn)) return;
  const before = new Map(store.jobs.map((j) => [j.id, j.status]));
  store.jobs = jobs;
  const first = !store.jobsLoaded;
  store.jobsLoaded = true;
  remember(jobs.filter((j) => j.output).map((j) => ({ ref: j.output.ref, label: j.title })));
  emit("jobs");
  if (first) return;
  const ended = jobs.filter((j) => !isActive(j) && before.has(j.id) && ["pending", "running"].includes(before.get(j.id)));
  if (!ended.length) return;
  loadLibrary().catch(() => {});
  loadLimits().catch(() => {});
  emit("ended", ended);
}

/** Said of a model that borrows the classifier of another one, and of its evaluation: without it, two of them can look the same. */
export const lentBy = (name) => `with the classifier of ${name}`;
export const kindOf = ({ kind, params }) => (params.head_from ? `${KINDS[kind]} ${lentBy(labelOf(params.head_from))}` : KINDS[kind]);

/** How a job ended, in one sentence. */
function ending(job) {
  if (job.status !== "done") return `${kindOf(job)} ${job.status === "error" ? "failed" : "cancelled"}: ${job.title}`;
  const facts = job.summary || {};
  const outcome = facts.verdict ? verdictText(facts.verdict) : Number.isFinite(facts.f1) ? `${job.title}, F1 ${score(facts.f1)}` : job.title;
  return `${kindOf(job)} finished: ${outcome}`;
}

/** Tell people about jobs that ended. What the open page shows anyway is only said, for those who cannot see it. */
let evaluated = 0;
export function reportEnded(jobs, page) {
  const seen = { results: () => true, evaluate: (j) => j.kind === "evaluate", merge: (j) => j.kind === "inspect" }[page] || (() => false);
  jobs.filter(seen).forEach((j) => announce(ending(j)));
  const news = jobs.filter((j) => j.status !== "cancelled" && !seen(j));
  const evaluations = news.filter((j) => j.kind === "evaluate");
  evaluated += evaluations.length;
  const batchDone = evaluated > 0 && !store.queued && !activeJobs().some((j) => j.kind === "evaluate");
  if (batchDone && evaluated > 1) notify("Your evaluations have finished.", { kind: "good", action: { href: "#/evaluate", label: "See the scores" } });
  for (const j of news) {
    if (j.kind === "evaluate" && !(batchDone && evaluated === 1)) continue;
    const ok = j.status === "done";
    notify(ending(j), { kind: ok ? "good" : "bad", action: { href: `#/results/${j.id}`, label: ok ? "See the result" : "See what happened" } });
  }
  if (batchDone) evaluated = 0;
}

function setOffline(text) {
  if (store.offline === text) return;
  store.offline = text;
  emit("offline");
}
function trouble(err) {
  failures += 1;
  if (!loadedAt) redraw();
  if (err.status === 0) setOffline("The server cannot be reached. Trying again every few seconds.");
  else if (err.status >= 500) setOffline("The server has a problem right now. Trying again every few seconds.");
  else if (err.status) setOffline(`The server refuses the requests of this page (${err.status}). Trying again every few seconds.`); // or a firewall does
}

// One timer for the whole page: follows running jobs, repeats what failed, and refreshes everything
// now and then and when somebody comes back, because files expire and other tabs start jobs. In the
// background it rests, unless evaluations wait to be sent, because the next one can start only when a
// running one is known to have ended.
const REFRESH = 5 * 60 * 1000;
let timer = null;
let failures = 0; // in a row
let cameBackAt = 0; // when somebody last came back to this page
let loadedAt = 0; // when everything was last loaded, 0 = not yet
async function tick(everything = false) {
  timer = null;
  if (document.hidden && !store.queued) return;
  try {
    if (everything || !loadedAt || store.offline || Date.now() - loadedAt > REFRESH) await loadMine();
    else if (activeJobs().length) await loadJobs();
    failures = 0;
  } catch (err) {
    trouble(err);
  }
  schedule();
}
const patience = () => (failures ? Math.min(30000, 2500 * 2 ** failures) : document.hidden ? 10000 : 2500);
function schedule() {
  if (timer === null) timer = setTimeout(tick, patience());
}

/** Wait until it is worth asking again, which is earlier if somebody comes back, or if another request gets an answer. */
async function nextTry() {
  const [end, since] = [Date.now() + patience(), cameBackAt];
  while ((failures && Date.now() < end && cameBackAt === since) || (document.hidden && !store.queued)) await pause(500);
}

/** A request got no answer. Waits until the server answers again, and everything has been loaded after that. */
export async function untilBack(err) {
  trouble(err);
  do {
    await nextTry();
    await askNow();
  } while (failures);
}

/** Ask for everything now instead of at the next turn. */
function askNow() {
  clearTimeout(timer);
  return tick(true);
}

// ---- what is not there yet ----------------------------------------------------
/**
 * What to say in the place of a list as long as the page does not know what belongs there: {short, text, again?, soon?}. An
 * empty list would look like lost work. Null when the page does know.
 */
function missing(known, what) {
  if (known) return null;
  if (access.asking) return { short: "Not loaded", text: `${access.wants} above to see your ${what}.` };
  if (failures) return { short: "Not loaded", text: `Your ${what} could not be loaded.`, again };
  return { short: "Loading", text: `Loading your ${what}`, soon: true };
}
export const missingJobs = (what) => missing(store.jobsLoaded || access.isNew, what);
/** `named`: somebody looks for a name. It can be a model of the server, and those are missing for people who are new here, too. */
export const missingFiles = (what, named) => missing(store.library.authenticated || (!named && store.library.authenticated === false && access.isNew), what);
/** Is everything there that the first look of a page shows? Or somebody has to sign in first. */
export const isReady = () => Boolean(store.config && store.presetsLoaded && (access.asking || (store.library.authenticated && store.jobsLoaded)));
const redraw = () => { emit("library"); emit("jobs"); };

async function again() {
  if (!store.config) { location.reload(); return; }
  failures = 0;
  redraw();
  await askNow();
  if (failures) announce(store.offline || "This did not work.");
}

/** Called after a job was started, so it shows up at once. */
export async function jobStarted(job) {
  jobTurns.skip();
  store.jobs = [job, ...store.jobs.filter((j) => j.id !== job.id)];
  emit("jobs");
  loadLimits().catch(() => {});
}

let presetsAsked = null;
async function loadPresets() {
  if (store.presetsLoaded) return;
  presetsAsked = presetsAsked || api("/api/presets", { open: true });
  try {
    const { presets } = await presetsAsked;
    if (store.presetsLoaded) return;
    Object.assign(store, { presets, presetsLoaded: true });
    emit("presets");
  } finally { presetsAsked = null; }
}

async function loadMine() {
  await Promise.all([loadLibrary(), loadJobs(), loadLimits(), loadPresets().catch(() => {})]);
  loadedAt = Date.now();
  setOffline("");
}

export async function boot() {
  loadPresets().catch(() => {}); // `loadMine` asks again
  try {
    store.config = await api("/api/v1/config", { open: true });
  } catch (err) {
    failures = 1; // without it, nothing else can be loaded either
    redraw();
    throw err;
  }
  emit("config");
  access.changed = (goesOn) => { // the lists of the previous workspace may not stay in the page
    for (const turn of [libraryTurns, jobTurns, limitTurns]) turn.skip();
    const { library } = store;
    Object.assign(store, { jobs: [], jobsLoaded: false, limits: null,
      library: { ...library, authenticated: undefined, uploads: [], jobs: [], datasets: { ...library.datasets, uploads: [] } } });
    loadedAt = 0;
    failures = 0;
    evaluated = 0;
    emit("workspace", goesOn);
    emit("limits");
    loadMine().catch(trouble);
  };
  access.asks = () => { setOffline(""); redraw(); }; // the server has answered, or there would be nothing to ask for
  access.unanswered = (res) => { trouble(res); return nextTry(); };
  access.hurry = () => { cameBackAt = Date.now(); if (timer !== null) askNow(); }; // whoever waits for the next try, and the page itself
  access.worked = () => { if (failures) setTimeout(askNow); }; // the server is back. This goes on after the page has taken the answer in
  await access.start(store.config);
  if (access.kind === "none") loadLibrary({ open: true }).catch(() => {}); // the public part, for a quick first look
  // Somebody comes back to this page. Of two windows side by side, both can be seen all the time, but only one has the focus.
  const cameBack = () => {
    if (document.hidden) return;
    if (Date.now() - cameBackAt < 2000) { schedule(); return; } // coming back to a tab makes both events
    cameBackAt = Date.now();
    askNow();
  };
  document.addEventListener("visibilitychange", cameBack);
  window.addEventListener("focus", cameBack);
  setInterval(() => emit("minute"), 60 * 1000); // for "2 min ago" and "deleted in 47 h"
  await loadMine().catch(trouble);
  schedule();
}
