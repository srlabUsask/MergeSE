"""A browser tab for the tests: it opens the page like a visitor and notes everything that goes wrong.

The tests use Chromium. For another browser: MERGESE_E2E_BROWSER=firefox (or webkit) pytest ...
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

playwright = pytest.importorskip(
    "playwright.sync_api", reason="needs: pip install playwright && playwright install chromium")
expect = playwright.expect
expect.set_options(timeout=15_000)

BROWSER = os.environ.get("MERGESE_E2E_BROWSER", "chromium")
JOB_DONE = 90_000          # milliseconds; jobs start Python and load torch, on machines that may be busy
VIEWS = ("merge", "evaluate", "results", "library", "help")


def launch(p):
    """The browser, or a skipped test when it is not installed. On CI a missing browser is a failure."""
    try:
        return getattr(p, BROWSER).launch()
    except playwright.Error as e:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"{BROWSER} does not start here. Try: playwright install {BROWSER}. {str(e).strip().splitlines()[0]}")


class Tab:
    def __init__(self, browser, port: int, **options):
        self.address = f"http://127.0.0.1:{port}/"
        self.context = browser.new_context(**{"viewport": {"width": 1280, "height": 900}, **options})
        if BROWSER == "chromium":
            self.context.grant_permissions(["clipboard-write"])
        self.context.add_init_script("""addEventListener('DOMContentLoaded', () => {
            const live = document.getElementById('live');
            window.said = [];
            const note = () => window.said.push(...live.innerText.split('\\n').filter(Boolean));
            if (live) new MutationObserver(note).observe(live, { childList: true });
        });""")
        self.page = self.context.new_page()
        self.trouble, self.answers, self.expected = [], [], []
        self.page.on("pageerror", lambda e: self.trouble.append(f"script error: {e}"))
        self.page.on("console", lambda m: self.trouble.append(f"console {m.type}: {m.text}")
                     if m.type in ("error", "warning") else None)
        self.page.on("response", self._note)

    def _note(self, response):
        if "/api/" in response.url:
            request = response.request
            self.answers.append((request.method, response.url.partition("/api/")[2].partition("?")[0], response.status))

    def open(self, place: str = ""):
        self.page.goto(self.address + (f"#/{place}" if place else ""))
        return self.page

    def arrive(self, place: str = ""):
        """Open a place, and wait until everything is there that the page shows about it."""
        self.open(place)
        self.page.evaluate("() => new Promise((done) => setTimeout(done))")      # the page hears of a new address a moment later
        expect(self.page.locator(".late")).to_have_count(0)
        expect(self.page.get_by_text(re.compile("^Loading"))).to_have_count(0)
        return self.page

    def go(self, place: str):
        """Follow a link inside the page, without loading it again."""
        self.page.evaluate("place => { location.hash = place }", f"#/{place}")

    def remember(self, name: str, value):
        """What the page finds in the storage of the browser when it opens, until it writes something else there."""
        self.context.add_init_script(
            f"localStorage.getItem({name!r}) || localStorage.setItem({name!r}, {json.dumps(value)!r})")

    def allow(self, *patterns: str):
        """Name the trouble that a test causes on purpose, for example "status of 400"."""
        self.expected += patterns

    def count(self, method: str, path: str) -> int:
        return sum((m, p) == (method, path) for m, p, _ in self.answers)

    def said(self) -> list:
        """What a screen reader has read out of its own accord since the page was loaded."""
        return self.page.evaluate("window.said || []")

    def pasted(self) -> str:
        """The text on the clipboard: pasted into a field, like a person would. Not every browser lets a script read it."""
        field = self.page.evaluate_handle("() => { const t = document.createElement('textarea'); document.body.append(t); t.focus(); return t; }")
        self.page.keyboard.press("ControlOrMeta+V")
        text = field.evaluate("async (t) => { for (let i = 0; i < 40 && !t.value; i++) await new Promise((r) => setTimeout(r, 50)); t.remove(); return t.value; }")
        return text

    def surprises(self) -> list:
        return [t for t in self.trouble if not any(re.search(p, t) for p in self.expected)]

    def close(self):
        # A stand-in for the server may still be at work. Its error would come up in the middle of the next test.
        for place in (*self.context.pages, self.context):
            place.unroute_all(behavior="ignoreErrors")
        self.context.close()


def pick(page, field: str, name: str):
    """Choose an entry of a model or test data field, the way a person with a mouse does."""
    box = page.get_by_role("combobox", name=field, exact=True)
    box.click()
    box.press_sequentially(name)
    exactly = page.locator(".pick-name", has_text=re.compile(f"^{re.escape(name)}$"))
    page.get_by_role("option").filter(has=exactly).click()
    return box


def hold(page, pattern: str, method: str):
    """Stop matching requests on their way. Returns a list of them; continue_() or fulfill() each one."""
    held = []

    def stop(route):
        if route.request.method == method:
            held.append(route)
        else:
            route.fallback()
    page.route(pattern, stop)
    return held


def wait_for(page, condition, what: str, seconds: float = 15):
    """Wait for something that is not visible in the page, and keep the browser running meanwhile."""
    for _ in range(int(seconds * 20)):
        if condition():
            return
        page.wait_for_timeout(50)
    raise AssertionError(f"This did not happen within {seconds:.0f} seconds: {what}")


def middle_of(place) -> tuple:
    """Where to click by hand. When something new has arrived, the page may draw the place once more a moment later."""
    boxes = [None]

    def stands_still():
        boxes.append(place.bounding_box())
        return boxes[-1] and boxes[-1] == boxes[-2]
    wait_for(place.page, stands_still, f"{place} stands still")
    box = boxes[-1]
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def save(download, folder: Path) -> Path:
    path = Path(folder) / download.suggested_filename
    download.save_as(path)
    return path
