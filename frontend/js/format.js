// Turning values into text people read. Pure functions, tested in tests/frontend.

const LOCALE = "en-CA";
const keep = (s) => s.replace(/ /g, "\u00a0"); // a number and its unit stay on one line

export function bytes(n) {
  if (!Number.isFinite(n) || n < 0) return "";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  while (n >= 999.5 && i < units.length - 1) { n /= 1000; i += 1; }
  return keep(`${i && n < 9.95 ? n.toFixed(1) : Math.round(n)} ${units[i]}`);
}

export function number(n) {
  return Number.isFinite(n) ? n.toLocaleString(LOCALE) : "";
}

export function plural(n, one, many = `${one}s`) {
  return `${number(n)} ${n === 1 ? one : many}`;
}

/** "a, b and c", or "a, b and 4 more" if there are more than `most`. */
export function listed(names, most = names.length) {
  const parts = names.slice(0, most);
  if (names.length > most) parts.push(`${names.length - most} more`);
  return parts.length < 2 ? parts.join("") : `${parts.slice(0, -1).join(", ")} and ${parts[parts.length - 1]}`;
}

/** A class goes by its number, and by its name if that says more: "1 (clone)". */
export const classLabel = (label, name) => (name && name !== String(label) ? `${label} (${name})` : String(label));

/** 0.8973 -> "0.897". Scores are always shown with three decimals so columns line up. */
export function score(x) {
  return Number.isFinite(x) ? x.toFixed(3) : "";
}

export function percent(x, digits = 1) {
  return Number.isFinite(x) ? `${(x * 100).toFixed(digits)}%` : "";
}

export function duration(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "";
  if (sec < 9.95) return keep(`${sec.toFixed(1)} s`);
  sec = Math.round(sec);
  if (sec < 60) return keep(`${sec} s`);
  const min = Math.floor(sec / 60);
  if (min < 60) return keep(sec % 60 ? `${min} min ${sec % 60} s` : `${min} min`);
  return keep(min % 60 ? `${Math.floor(min / 60)} h ${min % 60} min` : `${Math.floor(min / 60)} h`);
}

/** Epoch seconds -> "just now", "12 min ago", "today at 14:05", "3 Dec at 09:12". */
export function ago(ts, now = Date.now() / 1000) {
  if (!Number.isFinite(ts)) return "";
  const s = Math.max(0, now - ts);
  if (s < 45) return "just now";
  if (s < 3570) return `${Math.max(1, Math.round(s / 60))} min ago`;
  const d = new Date(ts * 1000);
  const n = new Date(now * 1000);
  const time = d.toLocaleTimeString(LOCALE, { hour: "2-digit", minute: "2-digit", hour12: false });
  const midnight = new Date(n.getFullYear(), n.getMonth(), n.getDate()).getTime();
  if (d.getTime() >= midnight) return `today at ${time}`;
  if (d.getTime() >= midnight - 864e5) return `yesterday at ${time}`;
  return `${d.toLocaleDateString(LOCALE, { day: "numeric", month: "short" })} at ${time}`;
}

/** The same moment, as short as possible, for lists. */
export function when(ts, now = Date.now() / 1000) {
  return ago(ts, now).replace(/^today at /, "").replace(/ at .*$/, "");
}

/** Time left before a file is removed: "47 h", "35 min", "less than a minute". */
export function timeLeft(ts, now = Date.now() / 1000) {
  if (!Number.isFinite(ts)) return "";
  const s = ts - now;
  if (s < 60) return "less than a minute";
  if (s < 5400) return keep(`${Math.round(s / 60)} min`);
  if (s < 172800) return keep(`${Math.round(s / 3600)} h`);
  return keep(`${Math.round(s / 86400)} days`);
}

/** Which version of a model or dataset from Hugging Face was used: {"my-lab/model": commit} -> [{text, href}]. */
export function hubVersions(commits) {
  return Object.entries(commits || {}).map(([ref, commit]) => {
    const name = ref.replace(/^hf-dataset:\/\//, "");
    const path = [...name.split("/"), "tree", commit].map(encodeURIComponent).join("/");
    return { text: `${name} ${commit.slice(0, 7)}`, href: `https://huggingface.co/${name === ref ? "" : "datasets/"}${path}` };
  });
}

const csvCell = (v) => {
  const s = v === null || v === undefined ? "" : String(v);
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

export function toCsv(rows) {
  return rows.map((r) => r.map(csvCell).join(",")).join("\n") + "\n";
}

// Without a name of its own, "<" becomes an upside-down exclamation mark in the usual fonts, and "--" one long dash.
const TEX = { "\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", $: "\\$", "#": "\\#", _: "\\_", "{": "\\{", "}": "\\}",
  "~": "\\textasciitilde{}", "^": "\\textasciicircum{}", "<": "\\textless{}", ">": "\\textgreater{}", "|": "\\textbar{}" };
const texEscape = (s) => String(s).replace(/[\\&%$#_{}~^<>|]/g, (c) => TEX[c]).replace(/-(?=-)/g, "-{}");
/** The first cell of a row. At its start, "[" and "*" would be taken for options of the line break before it. */
const texName = (s) => texEscape(s).replace(/^\s*[[*]/, "{$&}");

/** How the scores of a table are made, in a few words. Which rows there were is another question: see `rowsUsed`. */
export function scoring({ maxLength, metric }) {
  return `up to ${plural(maxLength, "token")}${{ binary: ", class 1 only", macro: ", averaged over all classes" }[metric] || ""}`;
}
export const settingsInWords = (table) => `${table.limit ? `at most ${plural(table.limit, "random row")}` : "no row limit"}, ${scoring(table)}`;

/** The rows that a score rests on: "120 rows", "200 random rows of 2,732", "the first 5,000 rows". */
export function rowsUsed({ n_examples: used, n_available: read, first_rows_only: more }) {
  if (used < read) return `${plural(used, "random row")} of ${more ? "the first " : ""}${number(read)}`;
  return more ? `the first ${plural(used, "row")}` : plural(used, "row");
}

/** A booktabs table: first column text, the rest scores as {value, best}. `about` says what they are, line by line. */
export function toLatex(head, rows, about) {
  const body = rows.map(([name, ...cells]) => [texName(name), ...cells.map(({ value, best }) =>
    (!Number.isFinite(value) ? "--" : best ? `\\textbf{${score(value)}}` : score(value)))].join(" & ") + " \\\\");
  return [
    ...about.map((line) => `% ${line.replace(/\s+/g, " ")}`), // names of classes come from people's files, and may have line breaks
    "% needs \\usepackage{booktabs}",
    `\\begin{tabular}{l${"r".repeat(head.length - 1)}}`,
    "\\toprule",
    `${head.map(texEscape).join(" & ")} \\\\`,
    "\\midrule",
    ...body,
    "\\bottomrule",
    "\\end{tabular}",
  ].join("\n") + "\n";
}
