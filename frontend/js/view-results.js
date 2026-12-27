// The Results page: every job on the left, the chosen one on the right.
import { access } from "./access.js";
import { api, download, remove } from "./api.js";
import { add, button, busy, confirmDialog, copyButton, dialog, errorBox, fill, h, note, notifyError, refill, sentence, soft } from "./dom.js";
import { ago, bytes, classLabel, duration, hubVersions, listed, number, percent, plural, score, timeLeft, when } from "./format.js";
import { attachRail } from "./graph.js";
import { aboutCommand, empty, notLoaded, optionRow, progress, stageText, stateMark, verdictBox } from "./parts.js";
import { classifierInExport, DOUBTS, FORMATS, methodById, scope, SETTINGS, sourcesOf, weightsOf } from "./rules.js";
import { findModel, isActive, isGone, jobStarted, kindOf, labelOf, lentBy, loadJobs, loadLibrary, mergeOf, missingJobs, on, rowsIn, store } from "./store.js";
import { addEvaluation, addToTable } from "./view-evaluate.js";
import { editMerge, mergeCompared } from "./view-merge.js";
import { inPageWords, reportInPageWords } from "./words.js";

export function resultsView(root, first) {
  let id = null;
  let record = null; // the open job's page
  let named = false; // opened by its address, so the tab gets its name
  const title = h("h1", { tabindex: "-1" }, "Results");
  const list = h("ul", { class: "job-list" });
  const pane = h("div", { class: "record" });
  const layout = h("div", { class: "results" }, h("nav", { class: "job-nav", "aria-label": "Your jobs" }, title,
    h("a", { class: "back", href: "#/results" }, "All results"), list), pane);
  fill(root, layout);
  const narrow = window.matchMedia("screen and (max-width: 799px)");
  const sideBySide = () => !narrow.matches; // the list and one result
  const entry = (href) => [...list.querySelectorAll("a")].find((a) => a.getAttribute("href") === href);

  function draw() {
    drawList();
    if (record) record.draw();
    const job = named && store.jobs.find((j) => j.id === id);
    if (job) document.title = `${job.title} – MergeSE`;
  }

  function drawList() {
    const missing = missingJobs("results");
    if (missing) { refill(list, h("li", { class: "pad" }, notLoaded(missing))); return; }
    if (!store.jobs.length) { fill(list); return; }
    const focused = document.activeElement && list.contains(document.activeElement) ? document.activeElement.getAttribute("href") : null;
    refill(list, store.jobs.map((j) => h("li", {}, h("a", { href: `#/results/${j.id}`, "aria-current": j.id === id ? "true" : null },
      h("span", { class: "job-title" }, soft(j.title)),
      h("span", { class: "job-meta" }, soft(kindOf(j)), ", ", j.summary && j.summary.doubt && `${DOUBTS[j.summary.doubt].short}, `,
        j.status !== "done" && [stateMark(j, true), " "], !isActive(j) && h("span", { class: "nowrap" }, when(j.finished_at))),
      headline(j)))));
    if (focused && !list.contains(document.activeElement)) { const a = entry(focused); if (a) a.focus({ preventScroll: true }); }
  }
  const headline = (j) => j.status === "done" && j.kind === "evaluate" && j.summary && h("span", { class: "job-score" }, `F1 ${score(j.summary.f1)}`);

  function open(next) {
    id = next || null;
    named = Boolean(id);
    if (record) { record.stop(); record = null; }
    layout.classList.toggle("has-record", named);
    if (!id && sideBySide() && store.jobs.length) id = store.jobs[0].id;
    if (id) record = jobRecord(pane, id, goOn);
    else if (!missingJobs() && !store.jobs.length) {
      refill(pane, empty("Nothing here yet", "Your merges, evaluations, compatibility checks and exports appear here.", h("a", { class: "btn primary", href: "#/merge" }, "Merge models"), h("a", { class: "btn", href: "#/evaluate" }, "Evaluate a model")));
    } else refill(pane);
    draw();
  }

  /** Open another result, or the list again, and take the person there. The page stays where it is if that is in view. */
  function show(next) {
    const before = `#/results/${id}`;
    open(next);
    const place = (!next && !sideBySide() && entry(before)) || pane.querySelector("h2") || title;
    const { top, bottom } = place.getBoundingClientRect();
    if (top < 0 || bottom > window.innerHeight) place.scrollIntoView({ block: "center" });
    place.focus({ preventScroll: true });
  }

  /** The open result was deleted. Nobody wants to go back to it, so the next one also takes its address. */
  function goOn(next) {
    const address = next && sideBySide() ? `#/results/${next.id}` : "#/results";
    if (location.hash === address) show(""); else location.replace(address);
  }

  /** A tablet was turned, or somebody zooms in. The newest result opens by itself only where it has room next to the list. */
  function resized() {
    if (named) return;
    if (!record || !pane.contains(document.activeElement)) { open(null); return; }
    history.replaceState(history.state, "", `#/results/${id}`); // somebody is busy in it, so it stays
    named = true;
    layout.classList.add("has-record");
    draw();
  }

  open(first);
  narrow.addEventListener("change", resized);
  const stops = [on("jobs", () => { if (record) draw(); else open(id); }),
    on("library", draw), on("minute", draw), () => narrow.removeEventListener("change", resized)];
  return { show, stop: () => { stops.forEach((s) => s()); if (record) record.stop(); } };
}

/** Sentences are wrapped to fit. The rows of a table start with a space and stay whole, or its columns would fall apart. */
const logLines = (text) => text.match(/[^\n]*\n|[^\n]+/g).map((line) => (/^ (?! *- )/.test(line) ? h("span", {}, line) : line));

// ---- one job ---------------------------------------------------------------------
function jobRecord(pane, id, goOn) {
  let job = store.jobs.find((j) => j.id === id) || null;
  let waiting = !job; // nobody has said anything about it yet
  let result = null;
  let missing = null; // why the result is not here although there is one: {message, tries}
  let offset = 0;
  let timer = null;
  let stopped = false;
  let rails = [];
  let shown = ""; // what the lower part of the page was drawn from
  const logText = h("pre", { tabindex: "0", "aria-label": "Log" });
  const logBox = h("details", { class: "log" }, h("summary", {}, "Log"), h("div", { class: "code" }, logText, copyButton(() => logText.textContent)));
  const head = h("div", {});
  const live = h("div", {});
  const body = h("div", {});
  fill(pane, head, live, body, logBox);
  logBox.hidden = !job;

  async function poll() {
    timer = null;
    if (stopped) return;
    if (!document.hidden) {
      const path = `/api/jobs/${encodeURIComponent(id)}`;
      const early = job && job.status === "done" && job.has_result && !result && api(`${path}/result`); // the list knows that it is there
      if (early) early.catch(() => {}); // said below
      try {
        const next = await api(`${path}?log_offset=${offset}`);
        if (stopped) return;
        const was = job && job.status;
        const elsewhere = !was && store.jobsLoaded && !store.jobs.some((j) => j.id === id); // made by a program or another tab since then
        if (next.log && next.log.text) {
          const end = logText.scrollHeight - logText.scrollTop - logText.clientHeight < 40;
          logText.append(...logLines(next.log.text));
          offset = next.log.offset;
          if (end) logText.scrollTop = logText.scrollHeight;
        }
        const more = next.log && next.log.text && next.log.text.length > 60000; // long log, fetch the rest right away
        delete next.log;
        job = next;
        if (elsewhere) loadLibrary().catch(() => {});
        if (elsewhere || (was && was !== job.status)) loadJobs().catch(() => {}); // the list and other pages follow at once, and it is announced
        draw();
        if (job.status === "done" && job.has_result && !result) {
          const answer = await (early || api(`${path}/result`));
          if (stopped) return;
          result = reportInPageWords(answer.result);
          missing = null;
          draw();
        }
        if (more) { timer = setTimeout(poll, 0); return; }
        if (!isActive(job)) return;
      } catch (err) {
        if (stopped) return;
        if (err.status === 404) {
          job = null;
          waiting = false;
          const { limits: { retention_hours: hours }, anon_enabled: visitors } = store.config;
          fill(head, h("h2", { tabindex: "-1" }, "This result is not here"), h("p", {}, "It was deleted", hours && `, as all results are after ${plural(hours, "hour")}`,
            access.required && `, or it belongs to another workspace: each API key has its own${visitors ? ", and so has every browser without a key" : ""}`, "."));
          fill(live); fill(body); logBox.hidden = true;
          return;
        }
        if (!job && waiting) fill(head, errorBox(err)); // said once, not on every try
        waiting = false;
        if (job && job.status === "done") {
          missing = { message: err.message, tries: missing ? missing.tries + 1 : 1 };
          draw();
        }
      }
    }
    timer = setTimeout(poll, missing ? Math.min(30000, 1500 * 2 ** missing.tries) : 1500);
  }

  function draw() {
    const stuck = access.asking || (missingJobs() || {}).again; // nothing comes until somebody does something
    if (waiting && !job) refill(head, h("h2", { class: "quiet", tabindex: "-1" }, stuck ? "Not loaded" : "Loading"),
      access.asking && h("p", {}, `${access.wants} above to see this result.`));
    if (!job) return;
    logBox.hidden = false;
    const active = isActive(job);
    const took = job.started_at && job.finished_at && job.finished_at - job.started_at;
    refill(head, h("h2", { tabindex: "-1" }, soft(job.title)),
      h("p", { class: "record-meta" }, h("span", {}, stateMark(job), !active && ` ${ago(job.finished_at)}`), !active && took > 0 && h("span", {}, `Took ${duration(took)}`),
        !active && job.expires_at && h("span", {}, `Deleted in ${timeLeft(job.expires_at)}`)));
    refill(live, active && h("div", { class: "running-box" }, progress(job), h("div", { class: "row between" }, h("p", {}, stageText(job)),
      button("Cancel", { class: "small", onclick: (e) => busy(e.currentTarget, "Cancelling", cancel) }))),
    job.status === "error" && errorBox({ message: inPageWords(job.error) || "This job failed." }),
    job.status === "cancelled" && note("info", "You cancelled this job."),
    missing && errorBox({ message: "The details of this result are not loaded yet. It may have warnings.", hint: `${missing.message} Trying again every few seconds.` }));
    if (active && !logBox.dataset.seen) { logBox.open = false; logBox.dataset.seen = "1"; }
    const { models, model, base, source_bases: own, dataset_ref: data, eval_data: rows, head_from: lender } = job.params;
    const merge = model && mergeOf(model);
    const names = [models, model, base, own, data, rows, lender].flat().map((ref) => ref && labelOf(ref));
    const now = JSON.stringify([active || job.status, Boolean(result), merge && merge.id, names]);
    if (now === shown) return;
    if (job.status === "done" && job.has_result && !result && !missing) { // half of it would jump, and does not know all it needs
      if (!shown) { refill(body, h("p", { class: "quiet" }, "Loading the details")); logBox.hidden = true; }
      return;
    }
    shown = now;
    rails.forEach((r) => r.stop()); rails = [];
    const opened = [...body.querySelectorAll("details[open] > summary")].map((s) => s.textContent);
    fill(body, active ? inputs(job) : [details(), footer()]);
    for (const s of body.querySelectorAll("details > summary")) if (opened.includes(s.textContent)) s.parentElement.open = true;
    rails.forEach((r) => r.draw());
  }

  async function cancel() {
    try { await api(`/api/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" }); } catch (err) { notifyError(err); }
  }

  // ---- what each kind of job shows -------------------------------------------------
  function details() {
    if (job.status !== "done") return [h("div", { class: "row" }, again("primary")), inputs(job)];
    if (job.kind === "merge") return mergeDetails();
    if (job.kind === "evaluate") return evalDetails();
    if (job.kind === "inspect") return inspectDetails();
    return exportDetails();
  }

  function again(cls = "") {
    if (job.kind === "merge") return button(job.status === "done" ? "Change and merge again" : "Edit and run again", { class: cls, onclick: () => { editMerge(job.params, job.status === "done" ? "" : job.params.name); location.hash = "#/merge"; } });
    return button("Run again", { class: cls, onclick: (e) => busy(e.currentTarget, "Starting", async () => {
      try {
        const r = await api(`/api/${job.kind}`, { method: "POST", body: job.params });
        jobStarted(r.job);
        if (!stopped) location.hash = `#/results/${r.job.id}`;
      } catch (err) { notifyError(err); }
    }) });
  }

  /** To the settings behind a score or an export. */
  function origin() {
    const merge = mergeOf(job.params.model);
    return merge && h("p", {}, "The model comes from the merge ", h("a", { href: `#/results/${merge.id}` }, soft(merge.title)), ".");
  }

  /** For people who take the files home: without the text, some would load a model whose classifier is made up.
   *  `headless`: the page has said already that there is no classifier. */
  function howToLoad(headless) {
    const { text, code } = (result && result.how_to_load) || {};
    return code && [!headless && text.split("\n\n").map((part) => part && h("p", {}, part)),
      h("details", { class: "command" }, h("summary", {}, "Load this model in Python"), h("p", { class: "help" }, "Unpack the download into a new folder and run this there."),
        h("div", { class: "code" }, h("pre", { tabindex: "0", "aria-label": "Python code" }, h("code", {}, code)), copyButton(() => code)))];
  }

  function mergeDetails() {
    const { params: p, output } = job;
    const { evaluate_problem: problem, head } = result || {};
    const headless = output && !output.can_evaluate && !problem;
    const unmerged = head && head.status !== "merged" && p.method !== "architecture"; // said once: below the buttons
    const lender = result && p.models.find((ref, i) => result.models[i].has_head && !isGone(ref));
    const evaluate = output && !problem && button("Evaluate next to its source models", { class: "primary", onclick: () => {
      addToTable({ models: [headless && lender ? { ref: output.ref, head: lender } : output.ref, ...sourcesOf(p).filter((r) => !isGone(r))], fresh: true });
      location.hash = "#/evaluate";
    } });
    return [
      ...warnings(/^The classifiers cannot be merged, because /),
      h("div", { class: "row" }, evaluate, downloadButton(), output && button("Export", { onclick: () => exportDialog(output.ref) })),
      unmerged && h("p", { class: "help" }, sentence(head.reason), headless && (lender ? ` To score it, the classifier of ${labelOf(lender)} is borrowed.`
        : " To score it, borrow the classifier of another model on the Evaluate page.")),
      problem && h("p", { class: "help" }, problem),
      howToLoad(headless),
      mergeGraph(job),
      result && mergeFacts(result, p, unmerged ? null : head.reason),
    ];
  }

  /** What a model learned is measured from the common base, unless the person named another one for it. */
  const measured = (i) => {
    const own = (job.params.source_bases || [])[i];
    return own && own !== job.params.base && `measured from ${labelOf(own)}`;
  };

  function mergeGraph({ params: p, name }) {
    const weights = weightsOf(p);
    const sum = weights.reduce((a, b) => a + b, 0) || 1;
    const swap = p.method === "architecture";
    const start = swap && p.models.indexOf(p.base) + 1; // a program can also start from a model that is not among the others
    const rail = h("div", { class: "rail" });
    const base = h("div", { class: "graph-row", "data-dot": "" }, h("span", { class: "help" }, "Base"), h("span", { class: "graph-name" }, labelOf(p.base), start > 0 && ` (model ${start})`));
    const models = p.models.map((ref, i) => h("li", { class: "graph-row", "data-dot": "" }, h("span", { class: "graph-name" }, labelOf(ref)),
      h("span", { class: "help" }, [swap ? null : `weight ${weights[i]}, ${percent(weights[i] / sum, 0)}`, measured(i)].filter(Boolean).join("; "))));
    const merged = h("div", { class: "graph-row", "data-dot": "" }, h("span", { class: "graph-name" }, name || "Merged model"), job.output && h("span", { class: "help" }, bytes(job.output.size)));
    const box = h("div", { class: "graph graph-static" }, rail, h("div", { class: "graph-rows" }, base, h("ol", { class: "graph-models" }, models), merged));
    rails.push(attachRail(box, rail, () => ({ base, models, merged }), () => (swap ? weights.map(() => 0.5) : weights.map((w) => w / sum))));
    return box;
  }

  /** What a layer swap took from which model, and what that did to the score by which it chose. */
  function swapFacts({ layer_winners: winners, base_score: before, final_score: after, metric_mode: mode, positive_class: positive }, p) {
    const taken = p.models.map((ref, i) => [ref, winners.flatMap((winner, layer) => (winner === i ? [layer] : []))]).filter(([, layers]) => layers.length);
    const count = taken.flatMap(([, layers]) => layers).length;
    return [["Layers taken", count ? `${count} of ${winners.length}: ${listed(taken.map(([ref, layers]) => `${layers.join(", ")} from ${labelOf(ref)}`))} (the first layer is 0)` : `None of ${winners.length}`],
      [`F1 on this data, ${scope({ mode, positive_class: positive })}`, count ? `${score(before)} before the swaps, ${score(after)} after them. The second is too good: this data chose the layers.` : score(before)]];
  }

  function mergeFacts(r, p, classifier) {
    const used = (r.stats || {}).scored_examples; // the limit can be higher
    const settings = Object.entries(r.parameters || {}).map(([k, v]) => (k === "device" ? ["Computed on", v.toUpperCase()]
      : k === "eval_limit" && used ? ["Rows used to score", number(used)]
        : [SETTINGS[k] ? SETTINGS[k].label : k.replace(/_/g, " "), settingText(k, v)]));
    const t = r.tensors || {};
    const skipped = t.skipped || [];
    return h("section", {}, h("h3", {}, "What was merged"),
      facts([["Method", methodById(r.method).name], ...settings,
        ...(r.stats && r.stats.layer_winners ? swapFacts(r.stats, p) : []),
        ["Classifier", classifier],
        ["Tensors merged", number(t.merged)], ["Taken from the base unchanged", number(t.kept_from_base)],
        ["Parameters", number(r.num_parameters)]]),
      skipped.length > 0 && h("details", {}, h("summary", {}, `${plural(skipped.length, "tensor")} left out`),
        h("ul", {}, skipped.map((s) => h("li", {}, h("code", {}, soft(s.name)), " ", sentence(s.reason))))));
  }
  const settingText = (k, v) => {
    const s = SETTINGS[k];
    if (s && s.kind === "choice") { const o = s.options.find(([x]) => x === v); return o ? o[1] : String(v); }
    if (s && s.kind === "dataset") return labelOf(v);
    return s && s.unit ? `${v}${s.unit}` : String(v);
  };

  function evalDetails() {
    const s = result || job.summary;
    if (!s) return null;
    const p = job.params;
    const macro = s.mode === "macro";
    const positive = s.positive_class && s.positive_class.name;
    const cut = result && result.truncated_examples;
    return [
      ...warnings(),
      h("dl", { class: "scoreline" }, [[positive ? `F1 (${positive})` : "F1", s.f1], ["Precision", s.precision], ["Recall", s.recall], ["Accuracy", s.accuracy]].map(([k, v]) => h("div", {}, h("dt", {}, soft(k)), h("dd", {}, score(v))))),
      h("p", {}, `${scoredRows(s, labelOf(p.dataset_ref))}. `,
        soft(`F1, precision and recall ${macro ? "are the" : "describe"} ${scope(s)}.`),
        cut > 0 && ` ${plural(cut, "row")} ${cut === 1 ? "was" : "were"} longer than ${plural(s.max_length, "token")} and cut off.`,
        p.head_from && ` Scored ${lentBy(labelOf(p.head_from))}.`),
      origin(),
      result && result.confusion && confusion(result.confusion),
      result && macro && perClass(result.per_class),
      h("div", { class: "row" }, button("Compare with other models", { class: "primary", onclick: () => {
        addEvaluation(job.params);
        location.hash = "#/evaluate";
      } })),
    ];
  }

  function scoredRows({ n_examples: used, n_available: read, first_rows_only: more }, name) {
    if (used < read) return `${plural(used, "row")} of ${name}, picked at random from ${more ? "the first " : ""}${number(read)}`;
    return `${more ? "The first " : ""}${plural(used, "row")} of ${name}`;
  }

  const called = (label) => classLabel(label, (result.label_names || {})[label]);

  function confusion({ labels, matrix }) {
    if (labels.length > 12) return null; // unreadable; the per-class table says the same
    const most = Math.max(1, ...matrix.flat());
    return h("section", {}, h("h3", {}, "Confusion matrix"), h("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-label": "Confusion matrix, rows are the true classes" },
      h("table", { class: "confusion" }, h("caption", { class: "sr-only" }, "Rows are the true classes, columns the predicted ones."),
        h("thead", {}, h("tr", {}, h("td", {}), labels.map((l) => h("th", { scope: "col" }, soft(`Predicted\u00a0${called(l)}`))))),
        h("tbody", {}, matrix.map((row, i) => h("tr", {}, h("th", { scope: "row" }, soft(`True\u00a0${called(labels[i])}`)),
          row.map((n, j) => h("td", { class: i === j ? "right" : n ? "wrong" : "none", style: `--share:${Math.round((100 * n) / most)}%` }, number(n)))))))));
  }

  function perClass(classes) {
    return h("section", {}, h("h3", {}, "Each class"),
      h("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-label": "Scores per class" }, h("table", { class: "classes" },
        h("thead", {}, h("tr", {}, ["Class", "F1", "Precision", "Recall", "Rows"].map((t, i) => h("th", { scope: "col", class: i ? "num" : null }, t)))),
        h("tbody", {}, Object.entries(classes).map(([label, c]) => h("tr", {}, h("th", { scope: "row" }, soft(called(label))),
          [score(c.f1), score(c.precision), score(c.recall), number(c.support)].map((v) => h("td", { class: "num" }, v))))))));
  }

  function inspectDetails() {
    if (!result) return null;
    const p = job.params;
    const name = (x) => labelOf(x);
    const pairs = result.pairs || [];
    return [
      verdictBox(result), ...warnings(),
      h("div", { class: "row" }, button(result.verdict === "INCOMPATIBLE" ? "Change the models" : "Merge these models", { class: result.verdict === "INCOMPATIBLE" ? "" : "primary", onclick: () => { mergeCompared(p); location.hash = "#/merge"; } })),
      pairs.length > 0 && h("section", {}, h("h3", {}, "How similar the changes are"),
        h("p", { class: "help" }, "Similarity is the cosine between what two models learned: 1 is the same direction, 0 is unrelated, below 0 is opposite. Models that pull in opposite directions lose more when merged."),
        h("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-label": "Pairs of models" }, h("table", {},
          h("thead", {}, h("tr", {}, ["Models", "Similarity", "Same direction", "Size of the changes"]
            .map((t, i) => h("th", { scope: "col", class: i ? "num" : null }, t)))),
          h("tbody", {}, pairs.map((x) => h("tr", {}, h("th", { scope: "row" }, `${name(x.a)} and ${name(x.b)}`), h("td", { class: "num" }, score(x.cosine)),
            h("td", { class: "num" }, percent(x.sign_agreement, 1)), h("td", { class: "num" }, `${number(Math.round(x.norm_a * 100) / 100)} and ${number(Math.round(x.norm_b * 100) / 100)}`))))))),
      h("section", {}, h("h3", {}, "The models"), p.base && facts([["Base", labelOf(p.base)]]),
        h("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-label": "Models" }, h("table", {},
          h("thead", {}, h("tr", {}, [["Model"], ["Type"], ["Layers", "num"], ["Width", "num"], ["Vocabulary", "num"], ["Classes", "num"], ["Fine-tuned from"]]
            .map(([text, kind]) => h("th", { scope: "col", class: kind }, text)))),
          h("tbody", {}, (result.models || []).map((m, i) => h("tr", {},
            h("th", { scope: "row" }, name(p.models[i] || m.path), measured(i) && h("span", { class: "help" }, measured(i))),
            h("td", {}, m.model_type || ""), h("td", { class: "num" }, number(m.num_hidden_layers)), h("td", { class: "num" }, number(m.hidden_size)),
            h("td", { class: "num" }, number(m.vocab_size)), h("td", { class: "num" }, m.has_head === false ? "no classifier" : number(m.num_labels)),
            h("td", {}, m.recorded_base || "not recorded"))))))),
    ];
  }

  function exportDetails() {
    const f = FORMATS[job.params.format] || { name: job.params.format, text: "" };
    const r = result;
    const folder = job.params.format === "huggingface";
    const { compared_with_pytorch: compared, max_difference: apart } = (r && r.check) || {};
    return [
      ...warnings(), h("div", { class: "row" }, downloadButton("primary")),
      h("p", {}, f.text, " ", r && !folder && (r.output_kind === "logits" ? "It returns one score per class." : "It returns embeddings, because the model has no classifier.")),
      howToLoad(r && !r.includes_head),
      origin(),
      compared && note("good", `Gives the same output as the original on a test input. ${apart > 0 ? `Largest difference: ${Number(apart).toExponential(1)}` : "There is no difference"}.`),
      r && r.files && h("section", {}, h("h3", {}, "Files"), fileTable(r.files)),
    ];
  }

  const fileTable = (files) => h("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-label": "Files" }, h("table", {},
    h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "File"), h("th", { scope: "col", class: "num" }, "Size"))),
    h("tbody", {}, files.map((x) => h("tr", {}, h("td", {}, h("code", {}, x.name)), h("td", { class: "num" }, bytes(x.size)))))));

  /** How many rows will be scored, as far as that is known. Of a dataset on Hugging Face, the server reads only the first ones. */
  function mostRows({ limit, dataset_ref: data }) {
    const most = Math.min(limit || Infinity, rowsIn(data));
    return most === Infinity ? "All" : most === rowsIn(data) && !/^hf-dataset:/.test(data) ? number(most) : `At most ${number(most)}`;
  }

  /** What went in, shown while the job runs and when it failed. */
  function inputs(j) {
    const p = j.params;
    if (j.kind === "merge") return mergeGraph(j);
    if (j.kind === "evaluate") return facts([["Model", labelOf(p.model)], ["Test data", labelOf(p.dataset_ref)], ["Classifier from", p.head_from && labelOf(p.head_from)], ["Rows", mostRows(p)]]);
    if (j.kind === "export") return facts([["Model", labelOf(p.model)], ["Format", (FORMATS[p.format] || {}).name]]);
    const models = p.models.map((ref, i) => `${labelOf(ref)}${measured(i) ? ` (${measured(i)})` : ""}`);
    return facts([["Models", models.join(", ")], ["Base", p.base && labelOf(p.base)]]);
  }

  const warnings = (known) => ((result && result.warnings) || []).filter((w) => !known || !known.test(w)).map((w) => note("warn", w));

  function downloadButton(cls = "") {
    if (!job.output) return null;
    return button(`Download (${bytes(job.output.size)})`, { class: cls, onclick: (e) => busy(e.currentTarget, "Preparing", async () => {
      try { await download(id); } catch (err) { notifyError(err); }
    }) });
  }

  function footer() {
    const cmd = job.cli && h("pre", { tabindex: "0", "aria-label": "Command" }, h("code", {}, job.cli));
    const versions = hubVersions(result && result.hub_versions);
    return [
      versions.length > 0 && h("p", { class: "help" }, "Versions on Hugging Face: ",
        versions.map(({ text, href }, i) => [i > 0 && ", ", h("a", { href }, soft(text))])),
      cmd && h("details", { class: "command" }, h("summary", {}, "Run this on your own computer"), h("div", { class: "code" }, cmd, copyButton(() => job.cli)),
        aboutCommand(job.cli)),
      h("div", { class: "row record-foot" }, job.status === "done" && job.kind !== "inspect" && again(), button("Delete", { class: "quiet-btn", onclick: () => confirmDialog("Delete this result?",
        job.output ? "The model files are deleted too. This cannot be undone." : "This cannot be undone.", "Delete", async () => {
          const at = store.jobs.findIndex((j) => j.id === id);
          const next = store.jobs[at + 1] || store.jobs[at - 1];
          await remove(`/api/jobs/${encodeURIComponent(id)}`);
          await Promise.all([loadJobs(), loadLibrary()]);
          if (!stopped) goOn(next);
        }) }), h("span", { class: "help" }, `Job ${id}`)),
    ];
  }

  draw();
  poll();
  return { draw, stop: () => { stopped = true; clearTimeout(timer); rails.forEach((r) => r.stop()); } };
}

const facts = (rows) => h("dl", { class: "facts" }, rows.filter(([, v]) => v !== null && v !== undefined && v !== "").map(([k, v]) => h("div", {}, h("dt", {}, k), h("dd", {}, v))));

/** Pick a format and start the export. */
export function exportDialog(ref) {
  const f = (store.config && store.config.features) || {};
  const formats = Object.entries(FORMATS).filter(([k]) => f[k] !== false);
  const about = classifierInExport((findModel(ref) || {}).model);
  dialog(`Export ${labelOf(ref)}`, (close, box) => {
    const failure = h("div", {});
    const radios = formats.map(([k, x], i) => {
      const input = h("input", { type: "radio", name: "format", id: `fmt-${k}`, value: k });
      input.checked = i === 0;
      return h("div", { class: "method" }, optionRow(input, x.name, x.text));
    });
    const go = button("Export", { class: "primary", onclick: () => busy(go, "Starting", async () => {
      try {
        const format = radios.map((r) => r.querySelector("input")).find((r) => r.checked).value;
        const { job } = await api("/api/export", { method: "POST", body: { model: ref, format } });
        jobStarted(job);
        if (!box.open) return; // closed in the meantime; a notice tells when the export is ready
        close();
        location.hash = `#/results/${job.id}`;
      } catch (err) {
        if (box.open) fill(failure, errorBox(err));
        else notifyError({ message: `Your export did not start. ${err.message}`, hint: err.hint });
      }
    }) });
    return [about && h("p", {}, about), h("fieldset", { class: "methods" }, h("legend", { class: "sr-only" }, "Format"), radios), failure, h("div", { class: "row end" }, button("Cancel", { onclick: close }), go)];
  });
}
