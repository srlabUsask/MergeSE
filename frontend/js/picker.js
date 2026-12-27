// A text field with a list: pick a known model, or type a Hugging Face name.
// Follows the WAI-ARIA combobox pattern (list popup, focus stays in the field).
import { beforeClick, h, icon, uid } from "./dom.js";
import { isHubId, typedModel } from "./rules.js";
import { hubModels, labelOf, missingFiles, modelFacts } from "./store.js";

/**
 * groups()   -> [{title, items: [{ref, label, model?}]}], read each time the list opens
 * onPick(ref, typed) -> called with a ref, or with null and the text that stays in the field because it names nothing.
 *               `problem` says why, once the list is there. As `typed`, the text can be put into another picker
 * onUpload   -> optional; adds an entry at the end of the list that calls onUpload(use). use(ref) can come much later: it
 *               does nothing when the field has got something else by then, or has left the page
 * uploadLabel -> the text of this entry, or a function that returns it
 * hub        -> false when a typed Hugging Face name makes no sense here
 * what       -> what is in the list, in a sentence such as "Loading your models"
 */
export function picker({ label, value = null, typed = "", groups, onPick, onUpload, uploadLabel = "Upload a model", hub = true, what = "models", placeholder,
  facts = modelFacts }) {
  const listId = uid("list");
  let ref = value;
  let other = typed;
  let options = []; // [{el, ref | action}]
  let active = -1;
  let shown = false;
  const byName = () => hub && hubModels(); // the settings of the server may arrive after the form is drawn
  const typedHub = (s) => (byName() ? typedModel(s) : {});

  const hint = h("p", { id: uid("hint"), class: "pick-hint" });
  const input = h("input", { type: "text", id: uid("pick"), role: "combobox", autocomplete: "off", autocapitalize: "off", spellcheck: "false",
    "aria-expanded": "false", "aria-controls": listId, "aria-autocomplete": "list", "aria-label": label, "aria-describedby": hint.id });
  const list = h("div", { id: listId, role: "listbox", "aria-label": label });
  const popup = h("div", { class: "pick-list", hidden: true }, list, hint);
  const root = h("div", { class: "pick" }, input, h("span", { class: "pick-caret", "aria-hidden": "true" }, icon("down")), popup);

  /** Say what can be done here. */
  function sayHow() {
    input.placeholder = placeholder || (byName() ? "Pick or type" : "Search");
    hint.textContent = byName() ? "Or type a Hugging Face name, like microsoft/codebert-base." : "";
  }

  const text = () => (ref ? labelOf(ref) : other);
  const matches = (item, words) => {
    const hay = `${item.label} ${item.ref} ${facts(item)}`.toLowerCase();
    return words.every((w) => hay.includes(w));
  };

  function build(filter) {
    const words = filter.toLowerCase().split(/\s+/).filter(Boolean);
    options = [];
    list.replaceChildren();
    const option = (content, entry) => {
      const el = h("div", { role: "option", id: uid("opt"), "aria-selected": String(entry.ref !== undefined && entry.ref === ref), class: "pick-option" }, content);
      el.addEventListener("click", () => choose(entry));
      options.push({ el, ...entry });
      return el;
    };
    for (const g of groups()) {
      const items = g.items.filter((it) => matches(it, words));
      if (!items.length) continue;
      const id = uid("grp");
      list.append(h("div", { role: "group", "aria-labelledby": id }, h("div", { id, class: "pick-group" }, g.title),
        items.map((it) => option([h("span", { class: "pick-name" }, it.label), facts(it) && h("span", { class: "pick-facts" }, facts(it))], { ref: it.ref }))));
    }
    const { id, problem } = typedHub(filter);
    if (id && !options.some((o) => o.ref === id)) list.append(option(["Use ", h("b", {}, id), " from Hugging Face"], { ref: id }));
    const missing = missingFiles(what, words.length > 0);
    if (missing && missing.again) list.append(option([missing.text, " ", h("b", {}, "Try again")], { action: () => { missing.again(); show(); } }));
    else if (missing) list.append(h("p", { class: "pick-empty" }, missing.text));
    else if (!options.length) list.append(h("p", { class: "pick-empty" }, problem || (words.length ? "Nothing here matches." : "Nothing here yet.")));
    if (onUpload) list.append(option([icon("plus"), typeof uploadLabel === "function" ? uploadLabel() : uploadLabel], { action: onUpload }));
    setActive(-1);
  }

  function setActive(i) {
    if (options[active]) options[active].el.classList.remove("active");
    active = i;
    const o = options[i];
    if (!o) { input.removeAttribute("aria-activedescendant"); return; }
    o.el.classList.add("active");
    input.setAttribute("aria-activedescendant", o.el.id);
    o.el.scrollIntoView({ block: "nearest" });
  }

  function show(filter = "") {
    build(filter);
    if (shown) return;
    shown = true;
    popup.hidden = false;
    // Its end is in sight if the window has room for that, but it always shows a few entries. It is never wider than the
    // window: with many models, the lines of a merge push its fields far to the right.
    const { left, bottom } = input.getBoundingClientRect();
    popup.style.maxWidth = `${Math.min(560, document.documentElement.clientWidth - left - 20)}px`;
    popup.style.maxHeight = `${Math.min(340, Math.max(innerHeight - bottom - 12, 160 + hint.offsetHeight))}px`;
    input.setAttribute("aria-expanded", "true");
  }
  function hide() {
    if (!shown) return;
    shown = false;
    popup.hidden = true;
    input.setAttribute("aria-expanded", "false");
    setActive(-1);
  }

  function set(next, tell = true) {
    const changed = next !== ref || other;
    ref = next;
    other = "";
    input.value = text();
    if (changed && tell) onPick(ref, other);
  }
  function choose(o) {
    hide();
    if (!o.action) { set(o.ref); return; }
    input.value = text();
    const before = input.value;
    o.action((uploaded) => { if (root.isConnected && input.value === before) set(uploaded); });
  }

  popup.addEventListener("mousedown", (e) => e.preventDefault()); // keep focus in the field, also when somebody scrolls the list
  // A browser ends a click into selected text by placing the cursor in it, so nothing is selected when the mouse goes down.
  // The menu with Copy and Paste is about the selected text. A Mac also opens it with Control.
  input.addEventListener("mousedown", (e) => { if (!shown && e.button === 0 && !e.ctrlKey) input.setSelectionRange(0, 0); });
  input.addEventListener("click", () => { if (!shown) { show(); input.select(); } });
  input.addEventListener("input", () => show(input.value));
  input.addEventListener("keydown", (e) => {
    const last = options.length - 1;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (!shown) { show(); return; }
      const missing = missingFiles(what, true);
      const waits = missing && missing.soon && input.value !== text() && !options.some((o) => o.ref);
      if (waits) return; // the arrow is for the names that come, not for "Upload"
      setActive(e.key === "ArrowDown" ? (active >= last ? 0 : active + 1) : (active <= 0 ? last : active - 1));
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (shown && options[active]) choose(options[active]);
      else commit();
    } else if (e.key === "Escape" && shown) {
      e.preventDefault();
      e.stopPropagation(); // do not also close a dialog around the field
      input.value = text();
      hide();
    } else if (e.key === "Tab") { // now, because the focus goes on from here, and could get into the list or a field that is gone
      if (shown && options[active] && !options[active].action) choose(options[active]);
      else commit();
    }
  });
  input.addEventListener("blur", () => beforeClick(commit));

  const all = () => groups().flatMap((g) => g.items);
  /** The one with this name. Many leave out the owner of a model on Hugging Face, which is no question if only one fits. */
  function called(name) {
    const is = (s) => s.toLowerCase() === name.toLowerCase();
    const [found, ...others] = all().filter((it) => isHubId(it.ref) && is(it.ref.split("/").pop()));
    return all().find((it) => is(it.label) || is(it.ref)) || (others.every((it) => it.ref === found.ref) ? found : undefined);
  }

  /** Take what was typed: an exact name, a single match, or a Hugging Face name. */
  function commit() {
    const now = input.value.trim();
    hide();
    if (now === text() && (ref || !now)) return; // text that named nothing may do so by now
    if (!now) { set(null); return; }
    const exact = called(now);
    const near = exact ? [exact] : all().filter((it) => matches(it, now.toLowerCase().split(/\s+/)));
    const { id } = typedHub(now);
    if (exact || (near.length === 1 && !id)) set(near[0].ref);
    else if (id) set(id);
    else { ref = null; other = now; onPick(null, other); } // keep the text so it can be corrected
  }

  input.value = text();
  sayHow();
  return {
    root, input,
    get value() { return ref; },
    get typed() { return other; },
    get problem() {
      if (!other) return undefined;
      const { problem } = typedHub(other);
      if (problem || missingFiles(what, true)) return problem;
      return `No ${what === "models" ? "model" : what} here is called ${other}.${byName() ? " On Hugging Face, a name starts with its owner, like microsoft/codebert-base." : ""}`;
    },
    set: (next) => set(next, false),
    refresh: () => {
      sayHow();
      const found = other && input.value === other && called(other); // typed before the list was there
      if (found) set(found.ref);
      else if (!shown && document.activeElement !== input && ref) input.value = text();
      if (!shown) return;
      const at = options[active];
      build(input.value === text() ? "" : input.value);
      if (at) setActive(options.findIndex((o) => (at.ref ? o.ref === at.ref : o.action === at.action)));
    },
  };
}
