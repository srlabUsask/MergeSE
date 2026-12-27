"""Keeps this server's paths out of everything a visitor gets to see or to download.

A job reads its models and data through links in its own folder, so the command line tool speaks of
in/my-model. A program that reads a report gets the reference for that, upload://..., which it can use in
its next request. People get the plain name: in the log, in messages, and in the files they take home.
"""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, Tuple

from mergese_models import REPORT_FILE
from server import config, storage

if TYPE_CHECKING:
    from server.refs import Source

# Colours and other instructions to a terminal, and control characters, which could forge log lines.
_ESCAPES = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|[\x00-\x08\x0b-\x1f\x7f]")
_NAMES_A_PATH = re.compile(r"(?:^|_)(?:path|dir|file|folder)$")
_START = r"(?:(?<![\w.-])|(?<=\\[nrt]))"         # of a word. In a JSON file, a line can also begin with \n.
_PATH_IN_JSON = re.compile(r'("\w*(?:path|dir|file|folder)"\s*:\s*")(/[^"\n]*)(?=")')
_BIG_JSON = {"tokenizer.json", "vocab.json", "added_tokens.json"}      # words and tokens, never paths
MAX_TEXT = 20 * 1024 ** 2           # of the other files, which are read into memory
_PIECE = 32 * 1024                  # Python answers no request while it searches a text, so it gets them in pieces


def _pieces(text: str) -> Iterator[str]:
    """The text in pieces that end with a line, or with a quote if a line is very long. No path goes over them."""
    start = 0
    while start < len(text):
        end = start + _PIECE
        if end < len(text):
            end = text.rfind("\n", start, end) + 1 or text.rfind('"', start, end) + 1 or end
        yield text[start:end]
        start = end


def _in_json(text: str) -> Tuple[str, str]:
    """The two ways in which a text can stand in a JSON file: with é, or with \\u00e9."""
    return json.dumps(text, ensure_ascii=False)[1:-1], json.dumps(text)[1:-1]


def _replacer(names: Dict[str, str], roots: Iterable[str]) -> Callable[[str], str]:
    """Returns a function that puts names in place of known paths in a text. Of any other path into the folders `roots`,
    it leaves only the part below them. That says enough."""
    # Longest first: in/model-2 is not in/model followed by "-2".
    paths = "|".join(("" if p.startswith("/") else "(?<!/)") + re.escape(p)
                     for p in sorted(names, key=len, reverse=True))
    known = re.compile(rf"{_START}(?:{paths})(?![\w-])") if paths else None
    folders = re.compile(rf"{_START}(?:%s)(?:/+|(?![\w.-]))" % "|".join(
        re.escape(p) for p in sorted(roots, key=len, reverse=True)))

    def replace(text: str) -> str:
        if known:
            text = known.sub(lambda m: names[m[0]], text)
        return folders.sub(lambda m: "" if m[0].endswith("/") else "(a folder of the server)", text)
    return replace


def _last_part(found: re.Match) -> str:
    """In place of a path in a JSON file."""
    before, path = found.groups()
    if "\\" in path.replace("\\u", ""):
        return found[0]                 # there is something odd in it, so the text may not even end here
    return before + path.rstrip("/").rpartition("/")[2]


def _with_new_checksums(report: bytes, written: Dict[str, bytes]) -> bytes:
    """The report of a merge lists the size and the checksum of each file, and MergeSE replaces a merge only if they
    still fit. `written` holds the content that files have now, by the checksum that they had before."""
    try:
        about = json.loads(report)
        files = [f for f in about["files"] if f["sha256"] in written]
        for file in files:
            content = written[file["sha256"]]
            about["size"] += len(content) - file["size"]
            file.update(size=len(content), sha256=hashlib.sha256(content).hexdigest())
    except (ValueError, KeyError, TypeError, RecursionError):
        return report               # it came with an upload, and is something else
    return (json.dumps(about, indent=2) + "\n").encode() if files else report


class TooLarge(Exception):
    """The file with this name cannot be searched for paths."""


class Names:
    """Knows the paths of one job: `arguments` holds what the command line tool was given for each source."""

    def __init__(self, folder: Path, arguments: Dict["Source", str]):
        self._refs: Dict[str, str] = {}
        self._names: Dict[str, str] = {}
        self._public: Dict[str, str] = {}       # addresses of data that everybody can get
        for source, argument in arguments.items():
            paths = {Path(folder, argument)} | ({source.path} if source.path else set())
            for known in map(storage.in_utf8, {argument, *(str(p) for p in paths), *(str(p.resolve()) for p in paths)}):
                self._refs[known] = source.ref
                self._names[known] = source.hub_model or Path(storage.in_utf8(argument)).name
                if source.everywhere:
                    self._public[known] = source.ref
        roots = {str(p) for p in (folder, config.ARTIFACTS_ROOT, config.UPLOADS_ROOT, config.HUB_CACHE, config.ROOT,
                                  config.CHECKPOINTS_ROOT, config.DATASETS_ROOT, sys.prefix, sys.base_prefix,
                                  Path.home()) if p}
        roots |= {str(Path(p).resolve()) for p in roots}
        self._roots = {storage.in_utf8(p) for p in roots - {"/"}}
        self._in_words = _replacer(self._names, self._roots)

    def clean(self, text: str) -> str:
        """A line of the log, or a message."""
        return self._in_words(_ESCAPES.sub("", text))

    def clean_json(self, value: Any, key: str = "") -> Any:
        """A report: references where a path stood alone, names inside sentences."""
        if isinstance(value, dict):
            return {self.clean(str(k)): self.clean_json(v, str(k)) for k, v in value.items()}
        if isinstance(value, list):
            return [self.clean_json(v, key) for v in value]
        if not isinstance(value, str):
            return value
        before, path = ("from:", value[5:]) if value.startswith("from:") else ("", value)
        if path in self._refs:
            return before + self._refs[path]
        text = self.clean(value)
        # A folder on somebody else's computer, or one we did not think of.
        return text.rstrip("/").rsplit("/", 1)[-1] if text.startswith("/") and _NAMES_A_PATH.search(key) else text

    def clean_files(self, folder: Path) -> None:
        """The model card and the small JSON files of a model that a job made. The card holds the command that makes the
        model again. There, and in the report next to it, public data has the address that everybody can use."""
        in_command = _replacer({**self._names, **{known: shlex.quote(ref) for known, ref in self._public.items()}},
                               self._roots)
        in_json = _replacer({known: name for names in {**self._names, **self._public}.items()
                             for known, name in zip(*map(_in_json, names))},
                            {root for roots in map(_in_json, self._roots) for root in roots})
        written: Dict[str, bytes] = {}
        for path in sorted(storage.files_in(folder), key=lambda p: p.name == REPORT_FILE):     # it lists the others
            if path.name in _BIG_JSON or path.suffix not in (".json", ".md"):
                continue
            if path.stat().st_size > MAX_TEXT:
                raise TooLarge(path.name)
            before = path.read_bytes()
            # Copied from an upload, so it may not quite be UTF-8. This way every other byte stays as it was.
            text = before.decode("utf-8", "surrogateescape")
            clean = "".join(map(in_command if path.suffix == ".md" else in_json, _pieces(text)))
            if path.suffix == ".json":
                clean = _PATH_IN_JSON.sub(_last_part, clean)
            after = clean.encode("utf-8", "surrogateescape")
            if path.name == REPORT_FILE:
                after = _with_new_checksums(after, written)
            if after != before:
                path.write_bytes(after)
                written[hashlib.sha256(before).hexdigest()] = after
