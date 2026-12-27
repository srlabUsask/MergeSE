// Pieces that several pages show: job state, progress, compatibility verdict.
import { fill, h, icon, note, sentence, uid } from "./dom.js";
import { plural } from "./format.js";

const STATES = {
  pending: ["clock", "Waiting"], running: [null, "Running"], done: ["check", "Finished"],
  error: ["stop", "Failed"], cancelled: ["close", "Cancelled"],
};

/** Icon and word for a job's state. The word is always there, colour only helps. */
export function stateMark(job, lower = false) {
  const [name, text] = STATES[job.status] || STATES.pending;
  return h("span", { class: `state state-${job.status}` }, name ? icon(name) : h("span", { class: "spin", "aria-hidden": "true" }),
    lower ? text.toLowerCase() : text);
}

/** What an unfinished job is doing right now, in one sentence. */
export function stageText(job) {
  if (job.status === "pending") {
    const q = job.queue_position;
    return q > 1 ? `Waiting. ${plural(q - 1, "job")} ahead of this one.` : "Waiting for its turn. It starts as soon as the server is free.";
  }
  if (job.stage === "downloading") return "Downloading from Hugging Face";
  const p = job.progress;
  if (p && p.label) return p.total ? `${p.label}, ${p.done} of ${p.total}` : p.label;
  return "Running";
}

export function progress(job) {
  const p = job.progress;
  const known = job.status === "running" && p && p.total > 0;
  return h("progress", { max: 1, "aria-label": "Progress", ...(known ? { value: Math.min(1, p.done / p.total) } : {}) });
}

const VERDICTS = {
  COMPATIBLE: ["good", "These models fit together."],
  RISKY: ["warn", "These models can be merged, but the result may be weak."],
  INCOMPATIBLE: ["bad", "These models cannot be merged into a working model."],
};
export const verdictText = (v) => (VERDICTS[v] || ["info", v])[1];

export function verdictBox(result) {
  const [kind, text] = VERDICTS[result.verdict] || ["info", String(result.verdict)];
  const box = h("div", { class: "verdict" }, note(kind, h("b", {}, text)));
  const reasons = result.reasons || [];
  if (reasons.length === 1) box.append(h("p", {}, sentence(reasons[0])));
  else if (reasons.length) box.append(h("ul", {}, reasons.map((r) => h("li", {}, sentence(r)))));
  return box;
}

/** "Start from an example: ..." with the first few, and the others on request. */
export function drawExamples(place, presets, use, count = presets.length > 4 ? 3 : presets.length) {
  const link = (text, onclick, title = null) => h("button", { type: "button", class: "link", title, onclick }, text);
  const showAll = () => {
    drawExamples(place, presets, use, presets.length);
    place.querySelectorAll("button")[count].focus();
  };
  const more = presets.length - count;
  const mark = (text) => h("span", { class: "mark" }, text);
  // A line can break after a button, also before a comma. As one item, the two stay together.
  const item = (button, end) => h("span", { class: "item" }, button, mark(end));
  fill(place, presets.length > 0 && ["Start from an example: ",
    presets.slice(0, count).map((p, i) => {
      const end = /[?!.]$/.test(p.title) ? "" : i < count - 1 ? "," : more ? "" : "."; // a question ends by itself
      return [i ? " " : "", item(link(p.title, () => use(p.body), p.summary), end)];
    }),
    more > 0 && [mark(" or "), item(link(`${more} more`, showAll), ".")]]);
}

/** A switch between a few options, built from radio buttons. `label` is on the page only once. */
export function choices(label, options, value, onChange) {
  const name = `choice-${label}`;
  const set = h("fieldset", { class: "choices" }, h("legend", {}, label));
  for (const [v, text] of options) {
    const input = h("input", { type: "radio", name, value: v, onchange: () => onChange(v) });
    input.checked = v === value;
    set.append(h("label", {}, input, h("span", {}, text)));
  }
  return set;
}

/** A radio button with its name and what it means. All of it is one label, so a click anywhere chooses it. */
export function optionRow(input, name, text) {
  const id = input.id || (input.id = uid("o"));
  input.setAttribute("aria-labelledby", `${id}-name`); // a screen reader would take the text for a part of the name
  input.setAttribute("aria-describedby", `${id}-text`);
  return h("label", {}, input, h("b", { id: `${id}-name` }, name), h("span", { id: `${id}-text` }, text));
}

/** In the place of a list that is not loaded, see `missing` in the store. */
export const notLoaded = ({ text, again }) => h("p", { class: "quiet" }, text, again && [" ", h("button", { type: "button", class: "link", onclick: again }, "Try again")]);

/** What it takes to run a command of the page on another computer. */
export const aboutCommand = (command) => h("p", { class: "help" },
  / \.\//.test(command) && "Names that start with ./ stand for files that are only on this server or in your uploads. Put the path of your own copy there. ",
  h("a", { href: "#/help/cli" }, "How to install MergeSE"));

export function empty(title, text, ...actions) {
  return h("div", { class: "empty" }, h("h2", {}, title), h("p", {}, text), actions.length > 0 && h("div", { class: "row" }, actions));
}
