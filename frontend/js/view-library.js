// The Library page: every model and all test data that can be used on this server.
import { addDataDialog, removeUpload, uploadModelDialog } from "./add.js";
import { download } from "./api.js";
import { button, busy, confirmDialog, fill, h, notifyError, refill, soft } from "./dom.js";
import { bytes, classLabel, plural, timeLeft } from "./format.js";
import { notLoaded } from "./parts.js";
import { datasetFacts, labelOf, missingFiles, modelFacts, on, ownDatasets, removeOwnDataset, store } from "./store.js";
import { addToTable } from "./view-evaluate.js";
import { mergeWith } from "./view-merge.js";
import { exportDialog } from "./view-results.js";

export function libraryView(root) {
  const lead = h("p", { class: "lead" });
  const mine = h("div", {});
  const onServer = h("section", { "aria-labelledby": "lib-server" });
  const data = h("div", {});
  fill(root, h("div", { class: "page-head" }, h("h1", {}, "Library"), lead),
    h("section", {}, h("div", { class: "section-head" }, h("h2", {}, "Your models"), button("Upload a model", { onclick: () => uploadModelDialog() }, "plus")), mine),
    onServer,
    h("section", {}, h("div", { class: "section-head" }, h("h2", {}, "Test data"), button("Add test data", { onclick: () => addDataDialog() }, "plus")), data));

  const items = (rows) => h("ul", { class: "items" }, rows);
  const action = (label, name, onclick) => h("button", { type: "button", class: "link", "aria-label": `${label} ${name}`, onclick }, label);
  const go = (hash, prepare) => () => { prepare(); location.hash = hash; };
  const remove = (kind, ref) => action("Delete", labelOf(ref), () => confirmDialog(`Delete ${labelOf(ref)}?`, "The files are removed from the server. This cannot be undone.", "Delete", () => removeUpload(kind, ref)));
  const row = (item, facts, detail, actions, more) => h("li", {},
    h("div", {}, h("b", {}, soft(labelOf(item.ref))),
      h("p", { class: "help" }, soft([facts, item.expires_at && `deleted in ${timeLeft(item.expires_at)}`].filter(Boolean).join(", "))), more),
    h("p", {}, detail), h("div", { class: "row" }, actions));

  const modelRow = (m, ...extra) => row(m, modelFacts(m), bytes(m.size), [
    action("Merge", labelOf(m.ref), go("#/merge", () => mergeWith(m.ref))),
    action("Evaluate", labelOf(m.ref), go("#/evaluate", () => addToTable({ models: [m.ref] }))),
    action("Export", labelOf(m.ref), () => exportDialog(m.ref)), extra]);
  const save = (m) => action("Download", labelOf(m.ref), (e) => busy(e.currentTarget, "Preparing", async () => {
    try { await download(m.job_id); } catch (err) { notifyError(err); }
  }));
  const opened = new Set(); // the test data whose list of classes is open, because the page is drawn again every minute
  function dataRow(d, ...extra) {
    const classes = Object.entries(d.label_counts || {}).map(([label, n]) => `${plural(n, "row")} labelled ${classLabel(label, (d.label_names || {})[label])}`);
    const many = classes.length > 8;
    const remember = (e) => { if (e.currentTarget.open) opened.add(d.ref); else opened.delete(d.ref); };
    return row(d, d.description || (many ? "" : classes.join(", ")), datasetFacts(d), [
      action("Evaluate", labelOf(d.ref), go("#/evaluate", () => addToTable({ data: [d.ref] }))), extra],
    many && h("details", { class: "help", open: opened.has(d.ref), ontoggle: remember },
      h("summary", {}, `${classes.length} classes`), h("p", {}, soft(classes.join(", ")))));
  }

  function draw() {
    const lib = store.library;
    const hours = store.config && store.config.limits && store.config.limits.retention_hours;
    refill(lead, `Models and test data you can use here.${hours ? ` Uploads and results are deleted after ${plural(hours, "hour")}.` : ""}`);
    const own = [...lib.jobs.filter((m) => m.kind === "merge").map((m) => modelRow(m, save(m))), ...lib.uploads.map((m) => modelRow(m, remove("uploads", m.ref)))];
    const missing = missingFiles("models");
    refill(mine, missing ? notLoaded(missing) : own.length ? items(own) : h("p", { class: "quiet" }, "Nothing here yet. Models you upload or merge appear here."));
    onServer.hidden = !lib.server.length;
    refill(onServer, h("h2", { id: "lib-server" }, "Models on this server"), items(lib.server.map((m) => modelRow(m))));
    const d = lib.datasets;
    const missingData = missingFiles("test data");
    refill(data, missingData && notLoaded(missingData), items([...d.uploads.map((x) => dataRow(x, remove("datasets", x.ref))),
      ...ownDatasets().map((x) => dataRow(x, action("Remove", x.label, () => removeOwnDataset(x.ref)))), ...d.bundled.map((x) => dataRow(x)), ...d.server.map((x) => dataRow(x))]));
  }

  draw();
  const stops = [on("library", draw), on("jobs", draw), on("config", draw), on("minute", draw)];
  return { stop: () => stops.forEach((s) => s()) };
}
