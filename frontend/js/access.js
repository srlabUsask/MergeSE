// Who is calling. On a public server every visitor gets a private workspace after a quick
// "are you a person" check. An API key has a workspace of its own. Nothing here blocks reading the page.
import { announce, button, field, fill, h, note, notify } from "./dom.js";
import { plural } from "./format.js";
import { isAway } from "./rules.js";

const TOKEN = "mergese.visitor"; // {token, expires_at, workspace: a number that tells one from another}
const KEY = "mergese.key"; // {secret, workspace: what the server calls it}
const OLD = "mergese_token"; // {token, exp}: either of the two, for version 2.0 and earlier

function read(name) {
  try { return JSON.parse(localStorage.getItem(name)); } catch { return null; }
}
/** The key that this browser keeps. For a moment, the reason why it has none any more can be there instead, see `renew`. */
function keptKey() {
  const kept = read(KEY);
  return kept && kept.secret ? kept : null;
}
function write(name, value) {
  try {
    if (value === null) localStorage.removeItem(name);
    else localStorage.setItem(name, JSON.stringify(value));
  } catch { /* private mode: the workspace lasts as long as this tab */ }
}

let config = null;
let started;
const configured = new Promise((resolve) => { started = resolve; });
let visitor = read(TOKEN);
let key = keptKey();
let isFirst = !visitor && !key && !read(OLD); // nobody has used this site in this browser before the page was opened
let waiting = null; // while sign-in is not finished, what to wait for: {done, asked: it needs somebody, away: nobody answers}
let widget = null;

/** Something to wait for: the promise `when`, and `now`, which resolves it. */
function signal() {
  let now;
  const when = new Promise((resolve) => { now = resolve; });
  return { when, now };
}

const isKey = (token) => /^mse_live_/.test(token);
/** If the server goes back to version 2.0, visitors find their workspace again. A key that waits there to be checked stays. */
function tellOld() {
  const { token } = read(OLD) || {};
  if (!isKey(token)) write(OLD, visitor && { token: visitor.token, exp: visitor.expires_at });
}

const fresh = (who = visitor) => who && who.expires_at - Date.now() / 1000 > 60;
const signedIn = () => !config.require_auth || Boolean(key) || Boolean(fresh());

// ---- one workspace at a time, the same in all tabs --------------------------------
// What the page remembers, such as the table of scores, belongs to a workspace, too.
const nameHere = (name) => (key ? `${name}@${key.workspace}` : name);
export const recall = (name) => read(nameHere(name));
export function remember(name, value) {
  write(nameHere(name), value);
  if (key && !visitor) write(name, null); // from before anybody had signed in, and now it is the key's
}

/**
 * Somebody had to sign in while a form was open, and in that workspace it was left as `saved`. Does it stay as it is now?
 * What was filled in meanwhile is not lost, and an empty form does not replace a saved one.
 */
export function staysFilled(view, form, saved, blank) {
  const [now, before, nothing] = [form, saved, blank].map((x) => JSON.stringify(x));
  return now === before || (now !== nothing && access.begun.has(view));
}

function setVisitor(next) {
  const other = visitor && visitor.workspace !== next.workspace;
  visitor = next;
  if (other && !key) access.changed(true);
}

const REFUSED = "The server does not accept your API key any more. Ask the operator for a new one.";
let retract = () => {}; // takes the message about the last change back
/** `refused` says why the server does not take the last key any more. */
function setKey(next, refused) {
  if ((next && next.workspace) === (key && key.workspace)) return;
  const goesOn = Boolean(refused) || !signedIn(); // whoever changes on purpose wants to see what is there
  key = next;
  isFirst = false; // whoever comes back from a key may have made something before
  access.changed(goesOn);
  if (!goesOn) access.begun.clear();
  retract();
  retract = key ? notify(`You are using your API key now. It has its own models and results.${visitor ? " What you made as a visitor comes back when you forget the key." : ""}`)
    : notify(`${refused || "The key is forgotten in this browser."}${config.anon_enabled ? " You now see what you have as a visitor." : ""}`, { kind: refused ? "bad" : "info" });
}

window.addEventListener("storage", async (e) => { // another tab wrote something
  await configured; // nothing is asked for before that
  if (e.key === TOKEN && read(TOKEN)) setVisitor(read(TOKEN));
  if (e.key === KEY || e.key === null) setKey(keptKey(), (JSON.parse(e.newValue) || {}).refused); // null: everything was cleared
  if (waiting && signedIn()) finish();
});

/** Ask without saying who we are. The status is 0 if there is no answer, or half of one, or if something else answers, such
    as the sign-in page of a network: a token from there would replace a good one, and the workspace would be lost. */
async function askServer(path, options) {
  try {
    const res = await fetch(path, { credentials: "omit", cache: "no-store", ...options });
    const data = await res.json().catch(() => null);
    return { status: res.ok && !data ? 0 : res.status, data: data || {}, date: Date.parse(res.headers.get("Date")) };
  } catch {
    return { status: 0, data: {} };
  }
}

/** Wait until the server answers again. It may go away just when a token ends, for example in the night, and nobody should
    have to click for that. */
async function untilThere(res) {
  const mine = waiting;
  removeWidget(); // what it says would be too old by then
  for (let last = res; mine && isAway(last); last = await askServer("/api/v1/config")) {
    mine.isAway = true;
    mine.away.now();
    mine.away = signal(); // whoever wants something from now on hears of the next try
    await access.unanswered(last);
    if (waiting !== mine) return; // another tab was faster
  }
  if (mine) mine.isAway = false;
}

/** Get a token. Returns false if the server was away meanwhile, which takes another try. Tabs that open together all ask,
    and the first token that is stored counts for all of them. */
async function requestToken(answer) {
  const before = visitor && visitor.token;
  const body = {};
  if (answer) body.cf_turnstile_response = answer;
  if (visitor) body.renew = visitor.token; // keeps the same workspace
  let res = { status: 0 };
  for (let tries = 0; tries < 2 && isAway(res); tries += 1) {
    res = await askServer("/api/v1/anon-token", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    // The server may say itself that it has no token at the moment. nginx says something like that for it until it is back,
    // so this counts only if the server answers something else, and says it again.
    if (isAway(res) && (!res.data.error || isAway(await askServer("/api/v1/config")))) { await untilThere(res); return false; }
  }
  const { data } = res;
  if (!data.token) throw new Error([data.error || "The check could not be completed.", data.hint].filter(Boolean).join(" "));
  const stored = read(TOKEN);
  if (stored && stored.token !== before && fresh(stored)) { setVisitor(stored); return true; } // another tab was faster
  const hours = config.limits.retention_hours;
  if (visitor && !data.renewed) notify(`Your earlier uploads and results are gone.${hours ? ` The server deletes them after ${plural(hours, "hour")}.` : ""} You have a new, empty workspace now.`);
  const wrong = Date.now() - (res.date || Date.now()); // the clock of this computer
  setVisitor({ token: data.token, expires_at: data.expires_at + wrong / 1000, workspace: data.renewed ? visitor.workspace : Math.random() });
  write(TOKEN, visitor);
  tellOld();
  return true;
}

/** Get a token without the widget. `refused` hears why the server gives none. */
async function pass(refused) {
  const mine = waiting;
  try {
    while (waiting === mine) if (await requestToken()) finish();
  } catch (err) { if (waiting === mine) refused(err.message); } // another tab may have got one
}

/** Whoever used version 2.0 or earlier in this browser stays in the same workspace, also if that was in between. */
async function takeOver() {
  const { token, exp } = read(OLD) || {};
  if (isKey(token)) {
    const { error, refused, ...found } = key || await identify(token);
    if (refused) notify(refused, { kind: "bad" });
    else if (error) return; // ask again the next time
    else if (!key) { key = found; write(KEY, key); access.changed(true); }
    write(OLD, null);
  } else if (token && !fresh() && !(visitor && visitor.expires_at >= exp)) {
    visitor = { token, expires_at: exp };
    write(TOKEN, visitor);
  }
  tellOld();
}

const panel = () => document.getElementById("check");

function finish() {
  removeWidget();
  fill(panel()); // the focus goes on to the page
  panel().hidden = true;
  if (waiting) { waiting.done.now(); waiting = null; }
}

function loadWidgetScript() {
  if (window.turnstile) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
    s.onload = resolve;
    s.onerror = () => { s.remove(); reject(new Error("blocked")); };
    document.head.append(s);
  });
}

// The panel starts "quiet" (in the page but not visible): most visitors pass without a click and
// never see it. It opens when a click is needed, when something fails, or when it takes too long.
let pressed = 0; // when somebody last pressed a button that needs it
function open() {
  if (panel().hidden || access.away) return; // somebody has signed in meanwhile, for example with a key, or nobody can now
  const opens = !access.asking;
  panel().dataset.state = "open";
  panel().inert = false;
  waiting.asked.now();
  access.asks();
  if (opens && Date.now() - pressed < 20000) bringIntoView(); // what was just started waits for it
}

function bringIntoView() {
  panel().scrollIntoView({ block: "center" });
  panel().classList.remove("nudge");
  void panel().offsetWidth; // restart the highlight
  panel().classList.add("nudge");
  announce(`${access.wants} first. Your request starts right after that.`);
}

function showCheck(message) {
  const canCheck = config.anon_enabled;
  const box = h("div", { class: "check-widget" });
  const status = h("div", { role: "status" });
  fill(panel(),
    h("div", {}, h("h2", {}, canCheck ? "One quick check before you can run anything" : "This server needs an API key"),
      h("p", {}, canCheck
        ? "It keeps this free service usable for everyone and gives you a private workspace. You can fill in the form in the meantime."
        : "Enter the key you were given to use MergeSE here.")),
    h("div", { class: "check-side" }, status, canCheck && box, keyForm(canCheck)));
  panel().dataset.state = "quiet";
  panel().inert = true;
  panel().hidden = false;
  if (canCheck) runCheck(box, status, message);
  else open();
}

function removeWidget() {
  if (widget !== null) window.turnstile.remove(widget);
  widget = null;
}

/** `failed` = why it did not work until now, so that somebody has to start it. */
async function runCheck(box, status, failed) {
  const fail = (text) => {
    removeWidget();
    fill(status, note("warn", text));
    fill(box, button("Try the check again", { onclick: () => { fill(status); runCheck(box, status); } }));
    open();
  };
  /** Without a connection, the check cannot work either. Then it starts again by itself. */
  const failOrWait = async (text) => {
    const res = await askServer("/api/v1/config");
    if (!isAway(res)) { fail(text); return; }
    await untilThere(res);
    if (box.isConnected) runCheck(box, status);
  };
  if (failed) { fail(failed); return; }
  setTimeout(open, 8000);
  if (!config.turnstile_required) { pass(fail); return; }
  try {
    await loadWidgetScript();
  } catch {
    failOrWait("The check could not load. A content blocker may be stopping challenges.cloudflare.com. Allow it, or use an API key.");
    return;
  }
  if (!box.isConnected) return; // another tab was faster
  removeWidget();
  fill(box);
  widget = window.turnstile.render(box, {
    sitekey: config.turnstile_site_key,
    appearance: "interaction-only",
    callback: async (answer) => {
      try {
        if (await requestToken(answer)) finish();
        else if (box.isConnected) runCheck(box, status);
      } catch (err) { fail(err.message); }
    },
    "before-interactive-callback": open,
    "error-callback": () => { failOrWait("The check did not go through. Try it again, or use an API key."); return true; },
  });
}

function keyForm(optional) {
  const input = h("input", { type: "password", autocomplete: "off", spellcheck: "false", placeholder: "mse_live_…" });
  const out = h("div", { role: "status" });
  const form = h("form", { class: "key-form", onsubmit: async (e) => {
    e.preventDefault();
    const error = await useKey(input.value.trim());
    fill(out, error && note("bad", error));
  } }, field("API key", input), h("button", { class: "btn", type: "submit" }, "Use key"), out);
  return optional ? h("details", {}, h("summary", {}, "I have an API key"), form) : form;
}

/** Whose key is this? Returns {secret, workspace}, or {error}, and when it is the server that does not take the key also
    {refused}, the same for somebody whose key it was until now. */
async function identify(secret) {
  let res = { status: 401 };
  try {
    if (/^[!-~]+$/.test(secret)) res = await fetch("/api/v1/limits", { headers: { Authorization: `Bearer ${secret}` }, cache: "no-store" });
  } catch {
    return { error: "The server cannot be reached. Try again." };
  }
  if (res.status === 401) return { error: "This key is not known here. Check for missing characters.", refused: REFUSED };
  const data = await res.json().catch(() => ({}));
  if (res.ok && data.client_id) return { secret, workspace: data.client_id };
  const error = [data.error || "The key could not be checked. Try again.", data.hint].filter(Boolean).join(" ");
  return { error, refused: res.status === 403 && data.hint && error };
}

/** Returns an error sentence, or null when the key works. */
export async function useKey(value) {
  if (!value) return "Enter your key first.";
  const found = await identify(value);
  if (found.error) return found.error;
  if (!key && !visitor) access.begun.add("merge").add("evaluate"); // nobody else can have filled in anything
  setKey(found); // first, so that the other tabs find the forms in their new place
  write(KEY, found);
  finish();
  return null;
}

export function forgetKey() {
  write(KEY, null);
  setKey(null);
}

export const access = {
  /** Set by the store: another workspace, so load everything again. `goesOn`: somebody only had to sign in, and goes on
      with what is in the page. */
  changed: () => {},
  begun: new Set(), // the views that somebody has used since the page was opened, or since they changed the workspace on purpose
  asks: () => {}, // set by the store: the check waits for the person
  unanswered: async () => {}, // set by the store: says that nobody answers, and waits until it is worth another try
  hurry: () => {}, // set by the store: somebody wants something, so it is worth another try now
  worked: () => {}, // set by the store: the server has just done something for somebody
  get required() { return Boolean(config && config.require_auth); },
  get kind() { return !this.required ? "open" : key ? "key" : fresh() ? "visitor" : "none"; },
  get asking() { return !panel().hidden && panel().dataset.state === "open"; },
  /** The server went away before we were signed in. */
  get away() { return Boolean(waiting && waiting.isAway); },
  /** What the panel wants from people, as the beginning of a sentence. */
  get wants() { return config.anon_enabled ? "Finish the check" : "Enter your API key"; },
  /** Somebody who was never here, and so cannot have any models or results. Whoever has a key can have them already. This
      is asked only as long as the lists are not loaded. */
  get isNew() { return this.required && config.anon_enabled && !key && (!visitor || isFirst); },

  async start(cfg) {
    if (cfg.require_auth) await takeOver();
    if (!cfg.anon_enabled) visitor = null; // the server lets no visitors in (any more)
    config = cfg;
    started();
    if (!signedIn()) this.renew().catch(() => {});
  },
  headers() {
    const t = key ? key.secret : visitor && visitor.token;
    return this.required && t ? { Authorization: `Bearer ${t}` } : {};
  },
  /** Resolves once requests can be sent. */
  ready() {
    if (!config) return configured.then(() => this.ready()); // the page may ask before it knows the rules
    return signedIn() ? Promise.resolve() : this.renew();
  },
  /** Get a working identity again, asking the visitor only when the server insists.
      `refused` = the headers that did not work, and `err` = why; another request may have replaced them already. */
  renew(refused, err) {
    if (waiting) return waiting.done.when;
    if (refused && refused.Authorization !== this.headers().Authorization) return Promise.resolve();
    if (key) {
      const why = err.status === 401 ? REFUSED : `${err.message} ${err.hint}`;
      setKey(null, why); // first, so that the other tabs find the forms in their new place
      write(KEY, { refused: why }); // they hear of every change, and nobody there has forgotten the key either
      write(KEY, null);
      return this.ready();
    }
    if (visitor) visitor.expires_at = 0;
    waiting = { done: signal(), asked: signal(), away: signal(), isAway: false };
    const { when } = waiting.done;
    if (panel().hidden) {
      const { anon_enabled: visitors, turnstile_required: widget } = config;
      if (visitors && (visitor || !widget)) pass((why) => showCheck(widget ? "" : why)); // who was here before has passed it
      else showCheck();
    }
    return when;
  },
  /** Resolves when it makes no sense to wait for the sign-in, because nobody answers, or because it needs somebody who
      cannot see that (`covered`). If nobody has answered the last time, the server is asked again first. */
  held(covered) {
    if (!waiting) return new Promise(() => {});
    if (waiting.isAway) this.hurry();
    return Promise.race([waiting.away.when, ...(covered ? [waiting.asked.when] : [])]);
  },
  /** Someone presses a button that needs the check. Bring it into view, now or when it opens. False when nothing is in the way yet. */
  point() {
    pressed = Date.now();
    if (panel().hidden) return false;
    if (this.asking) bringIntoView(); else open();
    return true;
  },
};
