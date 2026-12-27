// Dialogs for adding a model or test data.
import { access } from "./access.js";
import { ApiError, remove, upload } from "./api.js";
import { button, confirmDialog, dialog, errorBox, field, fill, goTo, h, note, notify, notifyError, setFieldError } from "./dom.js";
import { datasetRef, pickModelFiles, rowProblems } from "./files.js";
import { bytes, listed, plural } from "./format.js";
import { typedDataset } from "./rules.js";
import { addOwnDataset, datasetFacts, hubDatasets, hubModels, loadLibrary, store, uploaded } from "./store.js";

/** A place to drop files, with real buttons for everyone else. onFiles gets [{file, path}]. */
function dropZone(text, inputs, onFiles) {
  const zone = h("div", { class: "drop" }, h("p", {}, text), h("div", { class: "row" }, inputs.map(({ label, ...attrs }) => {
    const input = h("input", { type: "file", class: "sr-only", tabindex: "-1", "aria-hidden": "true", ...attrs });
    input.addEventListener("change", () => {
      if (input.files.length) onFiles([...input.files].map((file) => ({ file, path: file.webkitRelativePath || file.name })));
      input.value = ""; // so the same file can be chosen again
    });
    return [input, button(label, { onclick: () => input.click() })];
  })));
  const over = (on) => (e) => { e.preventDefault(); zone.classList.toggle("over", on); };
  zone.addEventListener("dragover", over(true));
  zone.addEventListener("dragleave", over(false));
  zone.addEventListener("drop", async (e) => {
    over(false)(e);
    const roots = [...e.dataTransfer.items].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
    onFiles(roots.length ? (await Promise.all(roots.map(walk))).flat() : [...e.dataTransfer.files].map((file) => ({ file, path: file.name })));
  });
  return zone;
}

async function walk(entry, depth = 0) { // read a dropped folder, a few levels deep
  if (entry.isFile) return [{ file: await new Promise((ok, no) => { entry.file(ok, no); }), path: entry.fullPath.slice(1) }];
  if (depth > 4) return [];
  const reader = entry.createReader();
  const all = [];
  for (;;) { // the browser hands out folders in parts
    const some = await new Promise((ok) => { reader.readEntries(ok, () => ok([])); }); // nothing if it belongs to somebody else
    if (!some.length) break;
    all.push(...some);
  }
  return (await Promise.all(all.map((e) => walk(e, depth + 1)))).flat();
}

/**
 * Run an upload of `files`, which are in `form`, and show its progress in `out`. Until everything is sent, the dialog
 * stays open, and leaving it asks first. After that the server finishes by itself, so nothing is lost when somebody
 * closes the dialog.
 */
async function send(out, box, path, form, what, files) {
  const bar = h("progress", { max: 1, "aria-label": `Uploading ${what}` });
  const text = h("p", { class: "quiet", "aria-live": "off" }, "Reading the files");
  const foot = h("div", { class: "row between" });
  let question = null, job = null, cancel;
  const cancelled = new Promise((_, no) => { cancel = () => { if (job) job.cancel(); no(new DOMException("cancelled", "AbortError")); }; });
  const unlessCancelled = (work) => Promise.race([cancelled, work]);
  const ask = () => {
    question = confirmDialog("Cancel the upload?", "You would have to start again from the beginning.", "Cancel the upload", cancel, "Keep uploading");
  };
  const guard = (on) => {
    if (on === Boolean(box.hold)) return;
    box.hold = on ? ask : null;
    if (!on && question) question.close();
    fill(foot, text, on && button("Cancel", { class: "small", onclick: ask }));
  };
  const stay = (e) => e.preventDefault(); // makes the browser ask before the page is closed or loaded again
  window.addEventListener("beforeunload", stay);
  guard(true);
  fill(out, h("p", {}, `Uploading ${what}`), bar, foot);
  try {
    const early = await unlessCancelled(unreadable(files)); // takes a while on a slow drive
    if (early) throw early;
    job = upload(path, form, (loaded, total) => {
      const all = loaded >= total;
      guard(!all); // it may start again, after an expired sign-in
      if (all) bar.removeAttribute("value"); else bar.value = loaded / total;
      text.textContent = all ? "Checking the files" : `${bytes(loaded)} of ${bytes(total)}`;
    });
    return await unlessCancelled(job.done.catch(async (err) => { // the connection broke, or the server got nothing that makes sense
      throw ([0, 400].includes(err.status) && await unreadable(files, true)) || err;
    }));
  } finally {
    window.removeEventListener("beforeunload", stay);
    guard(false);
  }
}

/** How many bytes of a chosen file can be read. Most browsers fail here if it has changed since. */
async function count(blob) {
  const reader = blob.stream().getReader();
  for (let sum = 0; ;) {
    const { done, value } = await reader.read();
    if (done) return sum;
    sum += value.byteLength;
  }
}

/**
 * Why these files cannot be sent as they were when somebody chose them, or null. Firefox and WebKit would try for ever to
 * send one that is shorter now. That a file is longer now shows in Firefox only when it is read to the end.
 */
async function unreadable(files, toTheEnd = false) {
  for (const file of files) {
    const part = toTheEnd ? file : file.slice(-1);
    if (await count(part).catch(() => -1) === part.size) continue;
    return new ApiError(`Your browser can no longer read ${file.name}. It was probably changed or moved after you chose it.`,
      { status: 400, hint: files.length > 1 ? "Choose the files again." : "Choose it again." });
  }
  return null;
}

const howToConvert = () => h("a", { href: "#/help/files", class: "link" }, "How to convert it");

const maxBytes = () => store.config && store.config.limits && store.config.limits.max_upload_bytes;

/** A name the way the server keeps it: one line without invisible characters. */
const tidy = (name) => name.replace(/[\p{C}\s]+/gu, " ").trim().slice(0, 80).trim();

/**
 * The part of a dialog that receives files and asks for their name. `look(list)` tells what was chosen: {label, size,
 * files: [[field, file, name]], about}, maybe with a `warning`, or {problem} when it cannot be used. `added(item)` is the
 * good news about the answer. `what` is a word for the thing, and `advice` says what to do when it is too large.
 */
function receiver(box, { text, inputs, look, path, added, onDone, what, advice }) {
  let chosen;
  const page = document.getElementById("view").firstElementChild; // drawn anew by Back and Forward, and in another workspace
  const out = h("div", { class: "drop-result", "aria-live": "polite" });
  const name = h("input", { type: "text", maxlength: 80, spellcheck: "false", autocomplete: "off" });
  const form = h("form", { hidden: true, onsubmit: (e) => { e.preventDefault(); start(); } },
    field("Name", name, { help: "Lists and score tables show this name." }), h("button", { type: "submit", class: "btn primary" }, "Upload"));
  const zone = dropZone(text, inputs, (list) => {
    chosen = look(list);
    if (chosen.size > maxBytes()) {
      chosen = { problem: errorBox({ message: `This ${what} is ${bytes(chosen.size)}. The server accepts up to ${bytes(maxBytes())}.`, hint: advice }) };
    }
    form.hidden = Boolean(chosen.problem);
    fill(out, chosen.problem || [h("p", {}, chosen.about), chosen.warning && note("warn", chosen.warning)]);
    if (chosen.problem) return;
    const usual = tidy(chosen.label);
    if (usual !== name.placeholder) name.value = name.placeholder = usual; // else it is a corrected file: keep what was typed
    goTo(name);
  });
  async function start() {
    const label = tidy(name.value) || name.placeholder;
    const data = new FormData();
    for (const part of chosen.files) data.append(...part);
    data.append("label", label);
    const others = [...out.parentElement.children].filter((x) => x !== out);
    const alone = (on) => { for (const x of others) x.hidden = on; };
    alone(true);
    box.querySelector("h2").focus(); // what had it is hidden now
    try {
      const item = await send(out, box, path, data, `${label} (${bytes(chosen.size)})`, chosen.files.map(([, file]) => file));
      await uploaded(item);
      box.close();
      notify(`${added(item)}${item.label === label ? "" : ` The name ${label} was taken.`}`, { kind: "good" });
      if (onDone && page.isConnected) onDone(item.ref);
    } catch (err) {
      if (err.name === "AbortError") {
        box.close();
        notify(`You cancelled the upload of ${label}. It is not in your library.`);
      } else if (box.open) {
        alone(false);
        form.hidden = [400, 413].includes(err.status); // these files will not do
        const code = /^Convert it once/.test(err.hint); // which programs get from the server, and people from the help
        fill(out, code ? errorBox({ message: err.message }, howToConvert()) : errorBox(err));
      } else notifyError({ message: `${label} was not uploaded. ${err.message}`, hint: err.hint });
    }
  }
  return [zone, out, form];
}

/** Open a dialog after the sign-in, because it would cover the check. One for several clicks, and none on another page. */
async function afterSignIn(open) {
  const here = location.hash;
  access.point();
  await Promise.race([access.ready(), access.held()]);
  if (location.hash === here && !document.querySelector("dialog")) open();
}

/** Ask for a model and upload it. onDone(ref) runs after it is in the library, if the page is still the same by then. */
export const uploadModelDialog = (onDone) => afterSignIn(() => {
  const max = maxBytes();
  const look = (list) => {
    const r = pickModelFiles(list.map(({ file, path }) => ({ path, size: file.size })));
    if (r.problem) return { problem: errorBox({ message: r.problem }, r.convert && howToConvert()) };
    const files = r.send.map((i) => [r.zip ? "file" : "files", list[i].file, list[i].path.split("/").pop()]);
    const about = `${plural(files.length, "file")}, ${bytes(r.total)}.${r.skipped.length ? ` Skipped: ${listed(r.skipped.sort(), 8)}.` : ""}`;
    return { label: r.label, size: r.total, files, about, warning: r.warning };
  };
  dialog("Upload a model", (_, box) => [
    receiver(box, { text: "Drop a model folder or a .zip file here.", path: "/api/uploads", look, onDone, what: "model",
      advice: hubModels() ? "Publish it on Hugging Face and use its name instead, or run MergeSE on your own computer."
        : "Run MergeSE on your own computer instead.",
      inputs: [{ label: "Choose a folder", webkitdirectory: true }, { label: "Choose a .zip or files", multiple: true }],
      added: (m) => `${m.label} is in your library.` }),
    h("p", { class: "help" }, `A model needs config.json, model.safetensors and its tokenizer files. Training leftovers are skipped.${max ? ` Up to ${bytes(max)}.` : ""} `,
      h("a", { href: "#/help/files" }, "More about files"))]);
});

/** Ask for test data: a CSV file or a Hugging Face dataset. */
export const addDataDialog = (onDone) => afterSignIn(() => {
  const look = (list) => {
    if (list.length !== 1) return { problem: errorBox({ message: "Choose one file at a time." }) };
    const { file } = list[0];
    return { label: file.name.replace(/\.(csv|zip)$/i, ""), size: file.size, files: [["file", file, file.name]], about: `${file.name}, ${bytes(file.size)}.` };
  };
  const added = (d) => {
    const classes = Object.keys(d.label_counts || {}).length;
    return `Added ${d.label}: ${datasetFacts(d)}${classes ? `, ${plural(classes, "class", "classes")}` : ""}.`;
  };
  dialog("Add test data", (close, box) => [
    h("h3", {}, "From a file"),
    receiver(box, { text: "Drop a CSV file here.", inputs: [{ label: "Choose a CSV file", accept: ".csv,.zip,text/csv" }],
      path: "/api/datasets", look, added, onDone, what: "file", advice: "Use fewer rows." }),
    h("p", { class: "help" }, "The first row names the columns: ", h("code", {}, "code1,code2,label"), " to compare two pieces of code, or ",
      h("code", {}, "code,label"), " for one. Labels are whole numbers from 0, or True and False. With a column ", h("code", {}, "label_name"),
      ", classes are matched with those of a model by name."),
    hubDatasets() && hubForm((ref) => { close(); if (onDone) onDone(ref); })]);
});

function hubForm(use) {
  const text = (more) => h("input", { type: "text", spellcheck: "false", autocapitalize: "off", ...more });
  const usual = { subset: "", split: "test", columns: "" };
  const parts = { id: text({ placeholder: "owner/name" }), subset: text(), split: text({ value: usual.split }),
    columns: text({ placeholder: "func,target" }) };
  let last = {}; // what was read from the first field
  /**
   * An address can also name a subset, a split and columns. They go into their own fields, for the person to see, and
   * leave with the dataset. All else in these fields stays as the person left it.
   */
  function read() {
    const { problem, ...found } = typedDataset(parts.id.value);
    if (found.id && parts.id.value !== last.id) {
      for (const [key, value] of Object.entries(usual)) {
        if (key in found) parts[key].value = found[key];
        else if (parts[key].value === last[key]) parts[key].value = value;
      }
      parts.id.value = found.id;
      last = found;
    }
    return { problem, id: found.id };
  }
  parts.id.addEventListener("change", read);
  parts.id.addEventListener("input", (e) => { if (/^insertFrom/.test(e.inputType)) setFieldError(form, "id", read().problem); }); // Paste, Drop
  const form = h("form", { novalidate: true, onsubmit: (e) => {
    e.preventDefault();
    const { problem, id } = read();
    const wanted = { id, subset: parts.subset.value, split: parts.split.value, columns: parts.columns.value };
    const problems = { id: id ? null : problem || "Use the form owner/name, as in the dataset's web address.", ...rowProblems(wanted) };
    for (const key of Object.keys(parts)) setFieldError(form, key, problems[key]);
    const wrong = Object.keys(parts).find((key) => problems[key]);
    if (wrong) { goTo(parts[wrong]); return; }
    const ref = datasetRef(wanted);
    addOwnDataset(ref);
    use(ref);
  } }, h("h3", {}, "From Hugging Face"),
  field("Dataset name", parts.id, { name: "id" }),
  h("div", { class: "pair" }, field("Subset, if there are several", parts.subset, { name: "subset" }), field("Split", parts.split, { name: "split" })),
  field("Columns, if they have other names", parts.columns, { name: "columns", help: "Code first, label last, separated by commas." }),
  h("button", { type: "submit", class: "btn" }, "Use this dataset"));
  return form;
}

/** Remove an upload after asking. */
export async function removeUpload(kind, ref) {
  const token = ref.split("://")[1];
  await remove(`/api/${kind}/${encodeURIComponent(token)}`);
  await loadLibrary();
}
