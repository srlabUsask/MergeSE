"""Files the server keeps for visitors: who owns a folder, when it expires, how it is removed.

Uploads, datasets and jobs are one folder each. Small dot-files inside record the owner and the name.
"""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import shutil
import stat
import unicodedata
from contextlib import suppress
from pathlib import Path
from typing import Any, Collection, Iterator, List, Optional, Union

from mergese_tasks import UserError
from server import config

log = logging.getLogger("mergese")

_TRASH = "_trash-"
GB = 1024 ** 3


# ---- owners ------------------------------------------------------------------
#
# All visitors share one file system, so each folder holds a plain `.owner` file with the id of the
# visitor who created it. Listings filter by it and references to someone else's folder are answered
# like references to nothing. Without an `.owner` file a folder is only visible while sign-in is off.

def _write_owner(folder: Path, owner: Optional[str]) -> None:
    if owner:
        (folder / ".owner").write_text(owner)


def _read_owner(folder: Path) -> Optional[str]:
    try:
        return (folder / ".owner").read_text().strip() or None
    except OSError:
        return None


def _owns(folder: Path, owner: Optional[str]) -> bool:
    """May `owner` use this folder? Always, when sign-in is off (owner is None)."""
    return owner is None or _read_owner(folder) == owner


# ---- names -------------------------------------------------------------------

MAX_LABEL = 80


def clean_label(text: Optional[str], limit: int = MAX_LABEL) -> str:
    """A name typed by a visitor, made safe to show and to log: one line, no control characters."""
    kept = "".join(c if unicodedata.category(c)[0] != "C" else " " for c in str(text or ""))
    return " ".join(kept.split())[:limit].strip()


def slug(text: str, fallback: str) -> str:
    """`text` as a short file name of letters and digits, in any language. Never starts with a dash or a dot. The notes
    of a job call its models by these names, so a person has to recognise them."""
    kept = "".join(c if c in "._" or unicodedata.category(c)[0] in "LMN" else "-"
                   for c in unicodedata.normalize("NFC", text))
    short = re.sub("-+", "-", kept).strip("-._")[:60].encode()[:180]       # a file name may have 255 bytes
    return short.decode("utf-8", "ignore").strip("-._") or fallback


def numbered(name: str, taken: Collection[str], limit: int = 0) -> str:
    """`name`, or "name 2", "name 3" and so on if it is taken. With `limit`, never longer than that."""
    number, free = 1, name
    while free in taken:
        number += 1
        free = f"{name[:limit - len(str(number)) - 1] if limit else name} {number}"
    return free


def read_label(folder: Path) -> str:
    try:
        return (folder / ".label").read_text(encoding="utf-8").strip() or folder.name
    except (OSError, UnicodeDecodeError):
        return folder.name


# ---- folders -----------------------------------------------------------------

# Only these mean that there is nothing for us in a file or folder: it is just being deleted, or it is closed to us.
# Any other problem may be over in a moment, for example on a network drive. Whoever deletes something has to know about
# it, or everything would seem to be unused.
GONE = (FileNotFoundError, PermissionError)


def _safe_iterdir(root: Path) -> List[Path]:
    """iterdir() for folders that may be gone or closed to us."""
    try:
        return list(root.iterdir())
    except GONE:
        return []


def _safe_sorted_by_mtime(root: Path) -> List[Path]:
    """Newest first. An entry that vanishes while we look sorts last; callers skip it."""
    return sorted(_safe_iterdir(root), key=last_used, reverse=True)


def last_used(path: Path) -> float:
    """Time of the last change or `touch`; 0 when that cannot be told, for example because the path is gone."""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def expires_at(used: float, hours: float) -> Optional[float]:
    """When something will be deleted that was last used then. None if this server deletes nothing by itself."""
    return used + hours * 3600 if config.JANITOR_ENABLED else None


def touch(path: Path) -> None:
    """Start the retention period of a folder again, because it was just used."""
    try:
        os.utime(path)
    except OSError:
        pass


def _walk(folder: Path) -> Iterator[Path]:
    """Every file below `folder`; none if it is not there or just being deleted. Any other problem is raised, because
    half of the files would look like all of them."""
    def check(problem: OSError) -> None:
        if not isinstance(problem, FileNotFoundError):
            raise problem
    for place, _, names in os.walk(folder, onerror=check):
        for name in names:
            yield Path(place, name)


def files_in(folder: Path) -> Iterator[Path]:
    """Every real file below `folder`. Links are left out, and our own dot-files too."""
    for path in sorted(_walk(folder)):
        if not path.name.startswith(".") and stat.S_ISREG(path.lstat().st_mode):
            yield path


def size_of(folder: Path, links: bool = False) -> int:
    """Bytes in all files below `folder` that can be read, and with `links` also in those that links lead to."""
    total = 0
    for place, _, names in os.walk(folder):
        for path in (os.path.join(place, name) for name in names):
            with suppress(OSError):
                if links or not os.path.islink(path):
                    total += os.path.getsize(path)
    return total


def retire(path: Path) -> Path:
    """Take a folder or file out of sight at once. `purge` then deletes it, which can take a while."""
    trash = path.with_name(_TRASH + secrets.token_hex(8))
    try:
        path.rename(trash)
    except FileNotFoundError:
        pass
    except OSError:
        return path
    return trash


def purge(path: Path) -> None:
    """Delete a folder or file. This never fails, but the log names what is left."""
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path, ignore_errors=True)
    else:
        with suppress(OSError):
            path.unlink()
    if os.path.lexists(path):
        log.warning("Could not delete all of %s. If it is still there tomorrow, delete it yourself.", path)


def empty_trash(root: Path) -> None:
    """Finish deletions that were interrupted, for example by a restart."""
    for path in _safe_iterdir(root):
        if path.name.startswith(_TRASH):
            purge(path)


# Far more than any settings need. Visitors send such files too, and 1 MB of them can become 20 MB of memory.
_MAX_JSON = 4 * 1024 ** 2
# Reports come from our own tool. On 1,000 classes (csvdata.MAX_CLASSES), one holds a table of a million numbers.
MAX_REPORT = 64 * 1024 ** 2


def in_utf8(path: Union[str, Path]) -> str:
    """How a job writes this path: in UTF-8, also where the system of the server does not."""
    return os.fsencode(path).decode("utf-8", "surrogateescape")


def from_utf8(path: str) -> str:
    """The path that a job writes like this."""
    return os.fsdecode(path.encode("utf-8", "surrogateescape"))


def write_json(path: Path, data: object) -> None:
    """Write so that a reader, or a crash, never sees half a file."""
    part = path.with_name(f"{path.name}.{secrets.token_hex(4)}.part")
    # JSON can hold half a character, written \ud800. It has no bytes of its own, so it stays written like that.
    part.write_bytes(json.dumps(data, ensure_ascii=False).encode("utf-8", "backslashreplace"))
    os.replace(part, path)


def read_json(path: Path, limit: int = _MAX_JSON) -> Any:
    """Parsed content, or None when the file is missing, larger than `limit` or not JSON. NaN and Infinity, which
    Python writes but no browser reads, become None."""
    try:
        if path.stat().st_size > limit:
            return None
        return json.loads(path.read_bytes(), parse_constant=lambda name: None)
    except (OSError, ValueError, RecursionError):
        return None


# ---- space -------------------------------------------------------------------

def in_words(size: int) -> str:
    """A number of bytes for people: 286.1 MB, 2 GB."""
    number, unit = (size / GB, "GB") if size >= GB else (max(size / 1024 ** 2, 0.1), "MB")
    return f"{number:,.1f}".replace(".0", "") + f" {unit}"


def has_space(where: Path, needed: int) -> bool:
    """Is there room for `needed` bytes, and for what always stays free?"""
    return shutil.disk_usage(where).free - needed >= config.MIN_FREE_BYTES


def require_space(where: Path, needed: int) -> None:
    """Refuse work that would fill the disk: a full disk stops everybody's jobs."""
    if not has_space(where, needed):
        raise UserError("The server does not have enough free disk space for this right now.",
                        "Old files are deleted after a while, so try again later, or ask the operator to make room."
                        if config.JANITOR_ENABLED else "Ask the operator to make room.", status=507)
