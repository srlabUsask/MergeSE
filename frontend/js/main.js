// Starts the page: routes (#/merge, #/results/<id>, ...), header status, help details.
import { access, forgetKey, useKey } from "./access.js";
import { add, announce, button, copyButton, dialog, errorBox, field, fill, h, note, refill } from "./dom.js";
import { plural } from "./format.js";
import { activeJobs, boot, hubModels, isReady, on, reportEnded, store } from "./store.js";
import { evaluateView, moveTable } from "./view-evaluate.js";
import { libraryView } from "./view-library.js";
import { mergeView, moveDraft } from "./view-merge.js";
import { resultsView } from "./view-results.js";

const VIEWS = { merge: mergeView, evaluate: evaluateView, results: resultsView, library: libraryView };
const TITLES = { merge: "Merge", evaluate: "Evaluate", results: "Results", library: "Library", help: "Help" };
const viewBox = document.getElementById("view");
const help = document.getElementById("help");
let current = null; // {name, view}

const decode = (part) => { try { return decodeURIComponent(part); } catch { return part; } };

/** The page that the address names, and what it says about it. The menu and the title show it at once. */
function wanted() {
  const [name = "merge", ...rest] = location.hash.replace(/^#\/?/, "").split("/").map(decode);
  const page = TITLES[name] ? name : "merge";
  for (const a of document.querySelectorAll(".top nav a")) {
    if (a.getAttribute("href") === `#/${page}`) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  document.title = `${TITLES[page]} – MergeSE`;
  return [page, rest.join("/")];
}

function route(first) {
  const [page, arg] = wanted();
  const same = current && current.name === page;
  if (!first) goal = null;
  help.hidden = page !== "help";
  viewBox.hidden = page === "help";

  if (page === "help") {
    if (!same) leave();
    current = { name: page, view: {} };
    const section = arg && document.getElementById(`help-${arg}`);
    if (section && !history.state) { section.scrollIntoView(); focusHeading(section); }
    else if (!first) { toPlace(); focusHeading(section || help); }
    return;
  }
  if (same && current.view.show) {
    current.view.show(arg);
    if (history.state) toPlace();
    return;
  }
  leave();
  const view = VIEWS[page](viewBox, arg);
  current = { name: page, view };
  if (!first) { toPlace(); focusHeading((arg && viewBox.querySelector(".record")) || viewBox); }
}

// Back, Forward and a reload return to where the person was; a new page starts at the top. As long as a result or a list is
// on its way, the page can be too short for that. So it goes there again when it has grown, but not after ten seconds, and
// not once somebody has done something.
const lastPlace = () => (history.state && history.state.y) || 0;
let goal = lastPlace() || null; // after a reload. Read at once, because a browser moves the page while it is still empty
let settling = null;
let patience = null;
window.addEventListener("scroll", () => {
  clearTimeout(settling);
  settling = setTimeout(() => { if (goal === null) history.replaceState({ y: window.scrollY }, ""); }, 150);
}, { passive: true });
for (const event of ["wheel", "pointerdown", "keydown"]) window.addEventListener(event, () => { goal = null; }, { passive: true, capture: true });
function toPlace() {
  clearTimeout(settling);
  clearTimeout(patience);
  goal = lastPlace();
  patience = setTimeout(() => { goal = null; }, 10000);
  comeCloser();
}
function comeCloser() {
  if (goal === null || !current) return;
  window.scrollTo(0, goal);
  if (Math.abs(window.scrollY - goal) < 2) goal = null;
}
new ResizeObserver(comeCloser).observe(document.body);

function leave() {
  if (current && current.view.stop) current.view.stop();
  viewBox.replaceChildren();
}

function focusHeading(root) { // tells screen readers where they are after a page change
  const head = root.querySelector("h1, h2");
  if (!head) return;
  head.tabIndex = -1;
  head.focus({ preventScroll: true });
}

// ---- header ----------------------------------------------------------------
const status = document.getElementById("status");
function drawStatus() {
  const running = activeJobs().length;
  const left = store.limits && store.limits.jobs_remaining_today;
  refill(status,
    running > 0 && h("a", { href: "#/results", class: "running" }, h("span", { class: "spin", "aria-hidden": "true" }), `${plural(running, "job")} running`),
    access.required && h("button", { type: "button", class: "link", onclick: accessDialog },
      Number.isFinite(left) ? `${plural(left, "job")} left today` : "Access"));
}

function accessDialog() {
  dialog("Your access", (close) => {
    const l = store.limits;
    const visitors = store.config.anon_enabled;
    const out = h("div", { role: "status" });
    const input = h("input", { type: "password", autocomplete: "off", spellcheck: "false", placeholder: "mse_live_…" });
    return [
      l && h("p", {}, access.kind === "key" ? "You are using an API key. " : "You are using a private visitor workspace in this browser. ",
        `${plural(l.jobs_used_today, "job")} of ${l.daily_limit} used today, ${l.max_active_jobs} at a time.`),
      h("p", { class: "quiet" }, access.kind === "key"
        ? ["The key has its own models and results. They are the same in every browser where you use it.", visitors && " What you made as a visitor in this browser comes back when you forget the key."]
        : visitors ? "Your models and results are tied to this browser. Clearing its data removes your access to them." : "This server needs an API key."),
      access.kind === "key"
        ? h("div", { class: "row" }, button("Forget the key in this browser", { onclick: () => { forgetKey(); close(); } }))
        : h("form", { onsubmit: async (e) => {
          e.preventDefault();
          const error = await useKey(input.value.trim());
          if (error) fill(out, note("bad", error)); else close();
        } }, visitors ? field("Use an API key instead", input, { help: "A key has its own models and results. The ones you have now come back when you forget the key." }) : field("API key", input), h("div", { class: "row" }, h("button", { class: "btn", type: "submit" }, "Use key"),
          h("a", { href: "#/help/contact" }, "Ask for a key")), out),
    ];
  });
}

// ---- help page details that depend on this server ----------------------------
function drawHelp() {
  const { limits, features, require_auth: auth, anon_enabled: visitors, version } = store.config;
  for (const el of document.querySelectorAll("[data-origin]")) el.textContent = location.origin;
  document.getElementById("version").textContent = version ? `Version ${version}` : "";
  document.getElementById("hub-text").hidden = !hubModels();
  const l = limits || {};
  document.getElementById("rows-text").textContent = features && features.hub_datasets && l.hub_dataset_max_rows
    ? ` Of a dataset on Hugging Face, this server scores the first ${plural(l.hub_dataset_max_rows, "row")} at most. The command line below has no such limit.` : "";
  fill(document.getElementById("limits-text"),
    h("li", {}, l.retention_hours ? `Uploads and results are deleted after ${plural(l.retention_hours, "hour")}. Download what you want to keep.`
      : "Uploads and results stay on this server until you delete them."),
    auth ? h("li", {}, "Only you can see your uploads and results on this site. ",
      "The people who run the server can technically reach its files, so do not upload confidential models or code.")
      : h("li", {}, "Everybody who can open this page sees all uploads and results."),
    visitors && h("li", {}, `Visitors can run ${plural(l.anon_daily_jobs, "job")} a day, ${l.anon_max_active} at a time. An API key raises these limits.`),
    auth && h("li", {}, "An API key has its own models and results. They are the same in every browser where you use it.",
      visitors && " What you made as a visitor stays apart, and comes back when you forget the key."),
    h("li", {}, `One job may take up to ${plural(Math.round(l.job_timeout_sec / 60), "minute")}.`));
}

for (const pre of document.querySelectorAll("pre[data-copy]")) {
  const wrap = h("div", { class: "code" });
  pre.tabIndex = 0; // long lines scroll, also from the keyboard
  pre.replaceWith(wrap);
  wrap.append(pre, copyButton(() => pre.textContent));
}

document.querySelector(".skip").addEventListener("click", (e) => {
  e.preventDefault();
  document.getElementById("main").focus();
});
window.addEventListener("hashchange", () => route(false));
help.addEventListener("click", (e) => { // back to the start of the same section. The address stays, so there is no event
  const link = e.target.closest("a");
  if (!link || link.getAttribute("href") !== location.hash) return;
  history.replaceState(null, "");
  route(false);
});

// The first click of a double click can already change the page: "Stop" takes the place of "Run", another view opens, or
// a dialog. The second one counts only if it still hits the same button or link, and not what happens to be there now.
let aimedAt = null;
document.addEventListener("click", (e) => {
  const target = e.target.closest("a, button");
  const name = target && target.innerText;
  if (e.detail < 2) aimedAt = name;
  else if (name !== aimedAt) { e.preventDefault(); e.stopPropagation(); }
}, true);

for (const event of ["click", "input"]) viewBox.addEventListener(event, () => { if (current) access.begun.add(current.name); });
on("workspace", (goesOn) => { // the open page starts again with other models and results
  const stays = { merge: moveDraft(goesOn), evaluate: moveTable(goesOn), help: true };
  if (!current || stays[current.name]) return;
  const inside = viewBox.contains(document.activeElement);
  leave();
  current = null;
  route(true);
  if (inside) focusHeading(viewBox);
});
on("jobs", drawStatus);
on("limits", drawStatus);
on("ended", (jobs) => reportEnded(jobs, current && current.name));
const banner = document.getElementById("banner");
on("offline", () => {
  fill(banner, store.offline && note("warn", store.offline));
  announce(store.offline || "Connected again.");
});
on("config", drawHelp);

// The first look. Whatever came later than the form would push it away from under the mouse, first of all the examples above
// it. So the page waits until it knows everything, but not for long. Only the help is there already.
function begin() {
  if (current) return;
  route(true);
  if (current.name !== "help") toPlace();
}
if (wanted()[0] === "help") begin();
for (const event of ["config", "presets", "library", "jobs"]) on(event, () => { if (isReady()) begin(); });
setTimeout(begin, 800);
boot().then(drawStatus).catch((err) => {
  if (store.config) return; // the views show their own loading errors
  add(fill(banner), errorBox(err, button("Try again", { onclick: () => location.reload() })));
}).finally(begin);
