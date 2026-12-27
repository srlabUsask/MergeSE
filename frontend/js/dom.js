// Small helpers for building the page. User text only ever goes in as text, never as HTML.

/** h("button", {class: "btn", onclick: fn}, "Save") */
export function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) listen(el, k.slice(2), v);
    else if (k === "class") el.className = v;
    else if (k === "value") el.value = v;
    else if (k === "style") el.style.cssText = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  add(el, children);
  return el;
}

const nodes = (children) => [children].flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false && c !== "")
  .map((c) => (c instanceof Node ? c : document.createTextNode(String(c))));

export function add(el, children) {
  el.append(...nodes(children));
  return el;
}

export function fill(el, ...children) {
  return keepPlace(el, () => {
    el.replaceChildren();
    return add(el, children);
  });
}

/**
 * Where the focus goes if `control` leaves the page: to the heading of the part it was in, or to that part itself. A
 * browser would go back to the top of the page. Ask before, and call the answer when it may be gone.
 */
function placeOf(control) {
  const around = [];
  for (let e = control && control.parentElement; e; e = e.parentElement) around.push(e);
  return () => {
    if (!control || control.isConnected || document.activeElement !== document.body) return;
    for (const e of around.filter((x) => x.isConnected)) {
      const place = e.querySelector("h1, h2") || (e.hasAttribute("tabindex") ? e : null);
      if (!place) continue;
      if (!place.hasAttribute("tabindex")) place.setAttribute("tabindex", "-1");
      place.focus({ preventScroll: true });
      return;
    }
  };
}

/** Do `work`, which redraws what is in `el`, without losing the place of people who use the keyboard. */
function keepPlace(el, work) {
  const active = document.activeElement;
  const goThere = active !== el && el.contains(active) && placeOf(active);
  const result = work();
  if (goThere) goThere();
  return result;
}

const handlers = new WeakMap(); // element -> {event: function}
function listen(el, event, fn) {
  if (!handlers.has(el)) handlers.set(el, {});
  const own = handlers.get(el);
  if (!own[event]) el.addEventListener(event, (e) => own[event](e));
  own[event] = fn;
}

/**
 * Like fill, for what is drawn again while people use it. Whatever looks the same stays in the page and only gets the
 * new handlers. A button that is replaced between press and release loses its click, and the focus and any selected
 * text would be gone with every redraw. Nobody may keep a reference to `children`, because they may never get into the
 * page. So handlers find their own element with e.currentTarget.
 */
export function refill(el, ...children) {
  keepPlace(el, () => settle(el, nodes(children)));
}

function settle(parent, wanted) {
  const present = [...parent.childNodes];
  wanted.forEach((node, i) => {
    const old = present[i];
    if (!old) { parent.append(node); return; }
    if (atWork(old, node)) return;
    if (old instanceof Text && node instanceof Text) { // the same one stays, or WebKit forgets that it was pressed
      if (old.data !== node.data) old.data = node.data;
      return;
    }
    if (!old.cloneNode(false).isEqualNode(node.cloneNode(false))) { old.replaceWith(node); return; }
    for (const [event, fn] of Object.entries(handlers.get(node) || {})) listen(old, event, fn);
    if (copied.has(old)) { copied.get(old).label = node.textContent; return; }
    const { value, checked } = node; // settings of the person, which no attribute shows
    settle(old, [...node.childNodes]);
    if (/^(INPUT|SELECT)$/.test(old.nodeName)) {
      if (old.value !== value) old.value = value;
      if (old.checked !== checked) old.checked = checked;
    }
  });
  present.slice(wanted.length).forEach((old) => old.remove());
}

/** A button that shows "Starting" or the like, see `busy`. It comes back by itself. */
const atWork = (old, node) => old instanceof Element && old.getAttribute("aria-busy") === "true"
  && node instanceof Element && old.getAttribute("aria-label") === node.getAttribute("aria-label");

/** Let a long model name wrap after _ - / . instead of in the middle of a word. */
export const soft = (text) => String(text).match(/[^_\-/.]*[_\-/.]?/g).filter(Boolean).flatMap((part, i) => (i ? [h("wbr"), part] : [part]));
/** The same for the long names in a sentence. Everything else in it, such as 0.639, stays in one piece. The engine puts what
 *  stands in a file or a command between backticks. */
export const sentence = (text) => String(text).split(/`([^`\n]+)`/).flatMap((part, i) => (i % 2 ? h("code", {}, soft(part))
  : part.split(/(\S{20,})/).flatMap((piece, j) => (j % 2 ? soft(piece) : piece))));

let ids = 0;
export const uid = (prefix) => `${prefix}-${(ids += 1)}`;

const SVG = "http://www.w3.org/2000/svg";
export function svg(tag, attrs, ...children) {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined) continue;
    if (k === "style") el.style.cssText = v; // a style attribute would need a weaker security policy
    else el.setAttribute(k, v);
  }
  el.append(...children.flat(Infinity).filter(Boolean));
  return el;
}

// One outline set, drawn on a 20-unit grid with a 1.6 stroke.
const ICONS = {
  close: "M5 5l10 10M15 5L5 15",
  plus: "M10 4v12M4 10h12",
  check: "M4 10.5l4 4 8-9",
  alert: "M10 6v5M10 14v.2M10 2.8l8 14H2z",
  stop: "M10 6.2v4.6M10 13.6v.2M10 2.5a7.5 7.5 0 100 15 7.5 7.5 0 000-15z",
  info: "M10 9v5M10 6.2v.2M10 2.5a7.5 7.5 0 100 15 7.5 7.5 0 000-15z",
  clock: "M10 6v4.4l3 1.8M10 2.5a7.5 7.5 0 100 15 7.5 7.5 0 000-15z",
  back: "M12 4l-6 6 6 6",
  down: "M5 7.5l5 5 5-5",
};
export function icon(name, label) {
  return svg("svg", { class: "icon", viewBox: "0 0 20 20", width: 20, height: 20, fill: "none", stroke: "currentColor",
    "stroke-width": 1.6, "stroke-linecap": "round", "stroke-linejoin": "round",
    ...(label ? { role: "img", "aria-label": label } : { "aria-hidden": "true" }) }, svg("path", { d: ICONS[name] }));
}

export function button(label, props = {}, iconName) {
  const { class: cls, ...rest } = props;
  return h("button", { type: "button", class: `btn ${cls || ""}`.trim(), ...rest }, iconName && icon(iconName), label);
}

/** Disable a button while `work` runs, so a double click cannot send twice. */
export async function busy(btn, label, work) {
  if (btn.getAttribute("aria-busy") === "true") return undefined;
  const before = [...btn.childNodes];
  btn.setAttribute("aria-busy", "true");
  fill(btn, h("span", { class: "spin", "aria-hidden": "true" }), label);
  try {
    return await work();
  } finally {
    btn.removeAttribute("aria-busy");
    btn.replaceChildren(...before);
  }
}

let pressed = false;
const waiting = new Set();
const takeAll = () => waiting.forEach((take) => { waiting.delete(take); take(); });
window.addEventListener("mousedown", (e) => { pressed = e.button === 0; }, true);
window.addEventListener("mouseup", () => { pressed = false; setTimeout(takeAll); }, true);
window.addEventListener("click", (e) => {
  takeAll();
  if (!e.target.isConnected) e.stopPropagation(); // with what was typed, the button is no longer there
}, true);

/**
 * For a field that takes what was typed when the focus leaves it. Pressing a button does that, and if the texts that
 * come then move the button away from the pointer, the browser sends no click. So `take` waits until just before it.
 */
export function beforeClick(take) {
  if (!pressed) { take(); return; }
  waiting.add(take);
  setTimeout(takeAll, 1000); // in case nothing was clicked, but dragged
}

/** A sentence with an icon: kind = info | good | warn | bad. */
export function note(kind, ...content) {
  const names = { info: "info", good: "check", warn: "alert", bad: "stop" };
  return h("p", { class: `note note-${kind}` }, icon(names[kind]), h("span", {}, content.map((part) => (typeof part === "string" ? sentence(part) : part))));
}

export function errorBox(err, ...actions) {
  return h("div", { class: "note note-bad", role: "alert" }, icon("stop"),
    h("div", {}, h("p", {}, sentence(err.message || err)), err.hint && h("p", { class: "quiet" }, sentence(err.hint)),
      actions.length > 0 && h("div", { class: "row" }, actions)));
}

/** Announce a change to people using a screen reader. What comes in the same moment is said together. */
let unsaid = [];
export function announce(text) {
  const open = document.querySelector("dialog[open]"); // as long as it is, a screen reader is silent about the rest of the page
  if (open) { open.addEventListener("close", () => announce(text), { once: true }); return; }
  const live = document.getElementById("live");
  live.textContent = "";
  unsaid = [...unsaid.slice(-2), text]; // while the page is in the background, only the newest are kept
  requestAnimationFrame(() => {
    if (unsaid.length) live.replaceChildren(...unsaid.map((t) => h("p", {}, t)));
    unsaid = [];
  });
}

/**
 * A message in the corner. Good news leaves by itself, once somebody could see it: not while the page is in the background,
 * a dialog covers it or someone is using it. Problems stay. Returns a function that removes it.
 */
export function notify(text, { kind = "info", action } = {}) {
  let timer, seconds = 9;
  let goBack = () => {};
  const close = () => {
    clearInterval(timer);
    const used = box.contains(document.activeElement);
    box.remove();
    if (used) goBack();
  };
  const box = h("div", { class: "notice" }, note(kind, text), action && h("a", { href: action.href, onclick: close }, action.label),
    h("button", { type: "button", class: "icon-btn", "aria-label": "Dismiss", onclick: close }, icon("close")));
  const tray = document.getElementById("notices");
  while (tray.children.length > 2) tray.firstChild.remove();
  tray.append(box);
  box.addEventListener("focusin", (e) => { // whoever comes here with the keyboard returns afterwards
    const from = e.relatedTarget;
    if (from && !box.contains(from)) goBack = () => { if (from.isConnected) from.focus(); };
  });
  announce(text);
  if (kind !== "bad") timer = setInterval(() => {
    const waits = document.hidden || document.querySelector("dialog[open]") || box.matches(":hover, :focus-within");
    seconds = waits ? 9 : seconds - 1;
    if (!seconds) close();
  }, 1000);
  return close;
}

/** What went wrong and what to do about it, in one text. */
export const inFull = ({ message, hint }) => [message, hint].filter(Boolean).join(" ");

/** Something the person asked for did not work. */
export const notifyError = (err) => notify(inFull(err), { kind: "bad" });

const copied = new Map(); // button that says "Copied" at the moment -> {label: what it says otherwise, timer}

/** Copy text and say so on the button itself. */
export function copyButton(getText, label = "Copy") {
  return button(label, { class: "small", onclick: async (e) => {
    const b = e.currentTarget, text = getText();
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      if (!copyTheOldWay(text, b)) return showToCopy(text);
    }
    if (copied.has(b)) clearTimeout(copied.get(b).timer); // pressed again
    b.textContent = "Copied";
    copied.set(b, { label, timer: setTimeout(() => { b.textContent = copied.get(b).label; copied.delete(b); }, 2000) });
    announce("Copied");
  } });
}

/** A browser has `navigator.clipboard` only for secure pages, so not for http://lab-server:8765. */
function copyTheOldWay(text, b) {
  const before = document.activeElement;
  const t = h("textarea", { class: "sr-only", style: "white-space: pre", "aria-hidden": "true" }); // or Safari leaves out indentation
  t.value = text;
  b.after(t); // an open dialog makes everything outside of it unusable
  t.select();
  const ok = document.execCommand("copy");
  t.remove();
  before.focus({ preventScroll: true });
  return ok;
}

/** The browser refuses to copy: show the text, already selected, for the person to do it. */
function showToCopy(text) {
  const t = h("textarea", { readonly: true, rows: 10, "aria-label": "Text to copy", autofocus: true });
  t.value = text;
  dialog("Copy this text", () => [
    h("p", {}, "Your browser does not let this page copy it for you. It is selected already: press Ctrl+C, or Cmd+C on a Mac."), t]);
  t.select();
}

const DOUBLE = 500; // milliseconds between the two clicks of a slow double click

/**
 * Native modal dialog. Escape, the close button, a click beside it and the Back button of the browser close it. The
 * browser then returns the focus to the opener; `placeOf` is for when that is gone. As long as something in it must not
 * be lost, `box.hold` is a function that asks the person, and it is called instead. A double click on what opens the
 * dialog counts as one: the second click falls beside it or on a button in it, and does nothing there.
 */
export function dialog(title, build) {
  const opener = document.activeElement;
  const goThere = placeOf(opener);
  const id = uid("dialog");
  const box = h("dialog", { class: "dialog new", "aria-labelledby": id }); // "new": its buttons do not take a click yet
  setTimeout(() => box.classList.remove("new"), DOUBLE);
  const close = () => (box.hold ? box.hold() : box.close());
  const leave = () => { if (!box.hold) box.close(); };
  box.append(h("div", { class: "dialog-head" }, h("h2", { id, tabindex: "-1" }, title),
    h("button", { type: "button", class: "icon-btn", "aria-label": "Close", onclick: close }, icon("close"))));
  const body = h("div", { class: "dialog-body" });
  box.append(body);
  add(body, build(close, box));
  const beside = (e) => { // on the backdrop, which is a part of the dialog
    const r = box.getBoundingClientRect();
    return e.target === box && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom);
  };
  let last = performance.now();
  let pressedBeside = false;
  box.addEventListener("mousedown", (e) => {
    pressedBeside = beside(e);
    if (box.matches(".new")) e.preventDefault(); // or it selects a word and takes the focus
  });
  box.addEventListener("click", (e) => { // also comes when somebody selects a text and lets go beside the dialog
    const again = e.timeStamp - last < DOUBLE;
    last = e.timeStamp;
    if (pressedBeside && beside(e) && !again) leave();
  });
  box.addEventListener("cancel", (e) => { // Escape: the question comes in front of the dialog, which stays where it is
    if (!box.hold || !e.cancelable) return;
    e.preventDefault();
    box.hold();
  });
  box.addEventListener("close", () => {
    if (box.hold) { box.showModal(); box.hold(); return; } // browsers let a page object to Escape only once
    window.removeEventListener("popstate", leave);
    box.remove();
    if (!opener || !opener.isConnected) goThere();
    else if (document.activeElement === document.body) opener.focus(); // most browsers did that already
  });
  window.addEventListener("popstate", leave); // comes before "hashchange", when the next page wants to take the focus
  document.body.append(box);
  box.showModal();
  (box.querySelector("[autofocus]") || box.querySelector("h2")).focus();
  return box;
}

export function confirmDialog(title, text, actionLabel, action, stayLabel = "Cancel") {
  return dialog(title, (close) => [
    h("p", {}, text),
    h("div", { class: "row end" }, button(stayLabel, { onclick: close, autofocus: true }),
      button(actionLabel, { class: "danger", onclick: async (e) => {
        try { await busy(e.currentTarget, "Working", action); close(); } catch (err) { close(); notifyError(err); }
      } })),
  ]);
}

/** Field with its label, optional help and room for an error. `input` keeps its own listeners. It may be in an element. */
export function field(label, input, { help, unit, name } = {}) {
  const control = input.matches("input, select") ? input : input.querySelector("input");
  const id = control.id || (control.id = uid("f"));
  const helpId = help && `${id}-help`;
  describe(control, helpId, true);
  return h("div", { class: "field", "data-field": name || null }, h("label", { for: id }, label),
    unit ? h("div", { class: "with-unit" }, input, h("span", { "aria-hidden": "true" }, unit)) : input,
    help && h("p", { class: "help", id: helpId }, help));
}

/** Put somebody into a field. Its text is selected, as after the Tab key, so that typing replaces it. */
export function goTo(input, options) {
  input.focus(options);
  if (input.select) input.select();
}

/** Show or clear the message under the field called `name` inside `root`. */
export function setFieldError(root, name, text) {
  const wrap = root.querySelector(`[data-field="${CSS.escape(name)}"]`);
  if (!wrap) return null;
  const input = wrap.querySelector("input, select, textarea");
  let msg = wrap.querySelector(":scope > .field-error");
  if (!text) {
    if (msg) msg.remove();
    if (input) { input.removeAttribute("aria-invalid"); describe(input, msg && msg.id, false); }
    return input;
  }
  if (!msg) { msg = h("p", { class: "field-error", id: uid("err") }); wrap.append(msg); }
  if (msg.dataset.text !== text) { msg.dataset.text = text; fill(msg, icon("stop"), h("span", {}, sentence(text))); }
  if (input) { input.setAttribute("aria-invalid", "true"); describe(input, msg.id, true); }
  return input;
}

/** Add or remove one id in aria-describedby, so the message is read out with its field. */
function describe(input, id, on) {
  if (!id) return;
  const ids = (input.getAttribute("aria-describedby") || "").split(" ").filter((x) => x && x !== id);
  if (on) ids.unshift(id);
  if (ids.length) input.setAttribute("aria-describedby", ids.join(" ")); else input.removeAttribute("aria-describedby");
}
