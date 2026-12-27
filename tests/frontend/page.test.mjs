// The page has no build step, so nobody else notices a misspelt import or a dead link.
import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

const FRONTEND = join(dirname(fileURLToPath(import.meta.url)), "..", "..", "frontend");
const read = (name) => readFileSync(join(FRONTEND, name), "utf8");
const all = (text, re) => [...text.matchAll(re)].map((m) => m[1]);
const modules = readdirSync(join(FRONTEND, "js")).filter((f) => f.endsWith(".js")).sort();
const html = read("index.html");

test("every import exists and is exported under that name", () => {
  const exported = Object.fromEntries(modules.map((f) => [f, new Set(all(read(`js/${f}`), /^export (?:async )?(?:function|const|let|class) (\w+)/gm))]));
  for (const f of modules) {
    for (const [, names, from] of read(`js/${f}`).matchAll(/^import \{([^}]+)\} from "\.\/([\w-]+\.js)";/gm)) {
      assert.ok(exported[from], `${f} imports from ${from}, which does not exist`);
      for (const name of names.split(",").map((n) => n.trim().split(" as ")[0]).filter(Boolean)) {
        assert.ok(exported[from].has(name), `${f} imports ${name}, which ${from} does not export`);
      }
    }
  }
});

test("every import is used", () => {
  for (const f of modules) {
    const code = read(`js/${f}`);
    const rest = code.replace(/^import [^;]+;/gm, "");
    for (const names of all(code, /^import \{([^}]+)\}/gm)) {
      for (const name of names.split(",").map((n) => n.trim().split(" as ").pop()).filter(Boolean)) {
        assert.ok(new RegExp(`\\b${name}\\b`).test(rest), `${f} imports ${name} but does not use it`);
      }
    }
  }
});

test("whatever a module defines is used", () => {
  const code = Object.fromEntries(modules.map((f) => [f, read(`js/${f}`)]));
  for (const f of modules) {
    for (const name of all(code[f], /^(?:export )?(?:async )?(?:function|const|let|class) (\w+)/gm)) {
      const here = all(code[f], new RegExp(`\\b(${name})\\b`, "g")).length > 1;
      const imported = new RegExp(`^import \\{[^}]*\\b${name}\\b[^}]*\\} from "\\./${f}"`, "m");
      assert.ok(here || modules.some((other) => imported.test(code[other])), `${f} defines ${name}, which nobody uses`);
    }
  }
});

test("index.html preloads every module, so the browser fetches them in one go", () => {
  assert.deepEqual(all(html, /rel="modulepreload" href="js\/([^"]+)"/g).sort(), modules);
});

test("files that the page names exist", () => {
  const named = [...all(html, /(?:src|href)="([^"#:]+)"/g), ...all(read("mergese.css"), /url\(["']?([^"')]+)["']?\)/g)];
  assert.ok(named.length > 5);
  for (const file of named) assert.ok(existsSync(join(FRONTEND, file)), `${file} is missing`);
});

test("links inside the page lead somewhere", () => {
  const sections = new Set(all(html, /id="help-([\w-]+)"/g));
  const code = [html, ...modules.map((f) => read(`js/${f}`))].join("\n");
  for (const target of all(code, /#\/help\/([\w-]+)/g)) assert.ok(sections.has(target), `#/help/${target} has no section`);
});

test("the help installs what the commands on the page need", () => {
  const project = read("../pyproject.toml");
  const extras = project.split("[project.optional-dependencies]")[1].split("\n[")[0];
  const [pip, torch, installed] = all(html, /^pip install (.+)$/gm).map((line) => line.replace("&lt;", "<"));
  for (const line of [pip, torch]) assert.ok(read("../README.md").includes(`\npip install ${line}\n`), `not as in the README: pip install ${line}`);
  const wanted = all(installed, /\[(.+)\]/g).join().split(",");
  for (const [extra, first] of [["export", "onnx"], ["datasets", "datasets"]]) { // --format onnx, --test-file hf-dataset://...
    assert.ok(wanted.includes(extra) && new RegExp(`^${extra} = \\[\\s+"${first}`, "m").test(extras), `pip install ${installed} brings no ${first}`);
  }
  const [oldest] = all(project, /^requires-python = ">=([\d.]+)"/gm);
  assert.ok(html.includes(`Python ${oldest} or newer`), `the help does not say that it needs Python ${oldest}`);
});

test("nothing needs a weaker security policy", () => {
  assert.doesNotMatch(html, /\sstyle="|\son\w+="|<script(?![^>]*\ssrc=)|<style/);
  for (const f of modules) assert.doesNotMatch(read(`js/${f}`), /innerHTML|outerHTML|insertAdjacentHTML|document\.write|setAttribute\("style"|\beval\(|new Function/, f);
});
