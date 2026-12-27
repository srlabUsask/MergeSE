"""
mergese_data
============

Test data: CSV files, the samples that come with MergeSE, and datasets on the Hugging Face Hub.

    Examples(source)       labelled rows, checked before they are used
    Reader(stream)         a CSV file as people really have them
    HubDataset.parse(ref)  a dataset on the Hub, such as hf-dataset://google/code_x_glue_cc_defect_detection
    from_address(ref)      the name of the model or dataset whose page on Hugging Face has this address

The command line tool and the web server both read test data through this module, so a file that works in
one works in the other.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import random
import re
import shlex
import site
import sys
import tempfile
import zipfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import metadata
from itertools import chain, islice
from pathlib import Path
from typing import IO, Any, Callable, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Set, TextIO, Tuple
from urllib.parse import unquote, urlsplit

from mergese_tasks import UserError, system_problem

logger = logging.getLogger("mergese")

# Python stops at 131,072 characters unless told otherwise, and real functions are longer than that.
# Some limit has to stay: a quote that is never closed would swallow the rest of the file.
MAX_CELL = 1_000_000
csv.field_size_limit(MAX_CELL)

# This many characters of a file are read at a time, and the rest of the last line.
_BLOCK = 100_000

# What a column may be called. func and target are the names in the CodeXGLUE benchmarks. label_name says in words
# what the numbers in label mean, and many datasets on the Hub call it label_text.
_NAMES = {"code1": ("code1", "func1"), "code2": ("code2", "func2"), "code": ("code", "func"),
          "label": ("label", "target"), "label_name": ("label_name", "label_text")}
_KINDS = {"pair": ("code1", "code2", "label"), "single": ("code", "label")}

_SAVE_AS_CSV = 'In Excel, choose Save As and the type "CSV UTF-8 (Comma delimited)".'


# ---------------------------------------------------------------------------
# CSV files
# ---------------------------------------------------------------------------

def _place(column: str, header: Sequence[str]) -> Optional[int]:
    names = [name.strip().lower() for name in header]
    return next((names.index(n) for n in _NAMES[column] if n in names), None)


def find_columns(header: Sequence[str]) -> Optional[Tuple[str, List[int]]]:
    """("pair" or "single", places of its columns in `header`, the label last), or None if one is missing."""
    for kind, wanted in _KINDS.items():
        places = [_place(column, header) for column in wanted]
        if None not in places:
            return kind, places
    return None


def names_column(header: Sequence[str]) -> Optional[int]:
    """The place of the column that says in words what the numbers in the label column mean, if there is one."""
    return _place("label_name", header)


def _twice(header: Sequence[str], places: Iterable[Optional[int]]) -> Optional[str]:
    """The name of one of these columns that another column has, too. Nobody can say which of them is meant."""
    names = [name.strip().lower() for name in header]
    return next((names[i] for i in places if i is not None and names.count(names[i]) > 1), None)


def whole_number(text: str) -> Optional[int]:
    """1, " 1" and "1.0" all mean 1. None for everything that is not a whole number."""
    try:
        value = float(text)
    except ValueError:
        return None
    return int(value) if value.is_integer() else None


def parse_label(text: str) -> Optional[int]:
    """The same for the number of a class. None if it is negative, too."""
    number = whole_number(text)
    return number if number is not None and number >= 0 else None


# What to do about the label -1. It often means that there is none, and sometimes it is the first of two classes.
MINUS_ONE = ("If -1 means that a row has no label, leave these rows out, or use another split of the data. If -1 and 1 "
             "are the two classes, write 0 instead of -1.")


def class_number(label: str) -> Optional[int]:
    """The same for a label: True and False count as 1 and 0."""
    return {"true": 1, "false": 0}.get(label.strip().lower(), parse_label(label))


class Reader:
    """A CSV file as people really have them: with a byte order mark, semicolons or tabs, long cells, and spaces
    around the quotes.

    `header` holds the names in the first row. Iterating gives (row number, cells). The header is row 1, as
    in a spreadsheet, and a blank row has no cells. `name` is what messages call the file.
    """

    def __init__(self, stream: IO[bytes], name: str = "The file"):
        self.name = name
        self._refuse_other_formats(stream)
        # Bytes that are not UTF-8 are let through here, so that they can be reported with their row.
        self._text = io.TextIOWrapper(stream, encoding="utf-8-sig", errors="surrogateescape", newline="")
        first = self._text.readline(MAX_CELL).replace("\0", "")
        self._refuse_json(first.strip())
        if len(first) == MAX_CELL:
            raise UserError(f"{name} has no line breaks in its first {MAX_CELL:,} characters, so it cannot be a table.",
                            "Use a CSV file with a header row and one row per example.")
        self._check_encoding([first], 1)
        self._indent = re.match(" *", first)[0]
        # The separator is the one that makes sense of the header. Failing that, the one that splits it most.
        headers = {sep: next(csv.reader([first], delimiter=sep, skipinitialspace=True), []) for sep in ",;\t|"}
        self.separator = next((sep for sep, names in headers.items() if find_columns(names)),
                              max(headers, key=lambda sep: len(headers[sep])))
        self.header = [n.strip() for n in headers[self.separator]]

    def columns(self) -> Tuple[str, List[int]]:
        """The same as `find_columns`, but it is a UserError if a column is missing, or there twice."""
        found = find_columns(self.header)
        if found:
            twice = _twice(self.header, [*found[1], names_column(self.header)])
            if twice is None:
                return found
            raise UserError(f"{self.name} has more than one column called {twice}.",
                            "Keep the one that MergeSE should read, and rename or delete the rest.")
        names = ", ".join(n[:30] for n in self.header[:8])
        if find_columns([*self.header, "label"]):
            raise UserError(f"{self.name} has no column called label. Its columns are: {names}.",
                            "Rename the column that holds the right answers to label.")
        raise UserError(f"{self.name} needs a header row with the columns code,label (one piece of code per "
                        f"row) or code1,code2,label (pairs). Its first row is: {names}")

    @property
    def quoting(self) -> str:
        """How to write a file whose cells can be told apart."""
        sign = {",": "commas", ";": "semicolons", "\t": "tabs"}.get(self.separator, self.separator)
        return (f'Put code that contains {sign}, line breaks or double quotes in double quotes ("), with no spaces in '
                'front of them, and write every double quote inside of it twice (""). pandas (to_csv) and the csv '
                'module of Python do that by themselves.')

    def close(self) -> None:
        self._text.detach()     # the stream belongs to the caller

    def __iter__(self) -> Iterator[Tuple[int, List[str]]]:
        row = 1
        try:
            for row, cells in enumerate(self._rows(), start=2):
                self._check_encoding(cells, row)
                yield row, cells if any(c.strip() for c in cells) else []
        except csv.Error as e:
            if "limit" not in str(e):
                raise UserError(f"{self.name} cannot be read as a CSV file: in row {row + 1} (the header is row 1), a "
                                'double quote (") is missing or in the wrong place.', self.quoting) from None
            raise UserError(f"{self.name} cannot be read as a CSV file after row {row}: a cell or a line is "
                            f"longer than {MAX_CELL:,} characters.",
                            'Look for a double quote (") that is never closed near that row.') from None

    def _rows(self) -> Iterator[List[str]]:
        """The cells of each row. Python's csv module would do, but people type spaces around the quotes of a cell:
        "f(a, b);", "g();", 1. It takes the quotes behind a space for code, and later ones for the start of a cell.
        Then it is out of step, and swallows the rows that follow. In all else, this reads what csv reads if it is
        strict."""
        sign = re.escape(self.separator)
        quoted, end = r'"([^"]*(?:""[^"]*)*)(?:" *|(\Z))', rf"({sign}|\r\n?|\n|\Z)"
        # Between tabs, code often stands without quotes. Then the spaces in front of a quote are its indentation.
        typed = "" if self.separator == "\t" else " *"
        # The same goes for the start of a row, unless the header is indented, too, or the next cell in the same line
        # has such spaces. What comes after this line may not have been read yet.
        start = rf'(?:{typed}(?="[^"\r\n]*(?:""[^"\r\n]*)*" *{sign} +")|{self._indent})'
        first, later = (re.compile(rf'(?:{spaces}{quoted}|(?!{spaces}")([^{sign}\r\n]*)){end}')
                        for spaces in (start, typed))
        blocks = self._blocks()
        cells: List[str] = []
        for block in blocks:
            place = 0
            while place < len(block):
                found = (later if cells else first).match(block, place)
                if not found:
                    raise csv.Error("something follows the closing quote")
                code, unclosed, plain, ended_by = found.groups()
                cell = plain if code is None else code.replace('""', '"')
                if len(cell) > MAX_CELL:
                    raise csv.Error("the cell is over the limit")
                if unclosed is not None:        # the cell goes on in the next block
                    more = next(blocks, None)
                    if more is None:
                        raise csv.Error("the closing quote is missing")
                    block, place = block[place:] + more, 0
                    continue
                cells.append(cell)
                place = found.end()
                if ended_by != self.separator:
                    yield cells
                    cells = []
        if cells:                               # the file ends with a separator, so there is one more cell
            yield [*cells, ""]

    def _blocks(self) -> Iterator[str]:
        """Many whole lines at a time. A line has a limit: a file without line breaks must not fill the memory."""
        limit = 2 * MAX_CELL + 10_000
        while block := self._text.read(_BLOCK):
            rest = self._text.readline(limit)
            if len(rest) == limit:
                # The rows before this line count, because the message names the last one.
                yield block[:max(block.rfind("\n"), block.rfind("\r")) + 1]
                raise csv.Error("the line is over the limit")
            yield (block + rest).replace("\0", "")      # zero bytes are never part of code

    def _check_encoding(self, cells: Sequence[str], row: int) -> None:
        if any(not c.isascii() and re.search("[\udc80-\udcff]", c) for c in cells):
            raise UserError(f"{self.name} is not saved as UTF-8 text (first seen in row {row}).", _SAVE_AS_CSV)

    def _refuse_json(self, first: str) -> None:
        """Many datasets about code are JSON files: one object in each line, a list of them, or one object with the
        columns, as pandas writes it."""
        if not re.match(r'\{\s*("|$)|\[\s*(\{|$)', first):
            return
        # Many files have empty lines, or a byte order mark at the start, and json fails at both.
        if re.fullmatch(r"\{.*\}", first) and self._text.read(_BLOCK).lstrip().startswith("{"):
            kind, what = "JSON Lines", "it"
            rows = 'json.loads(line) for line in open("test.jsonl", encoding="utf-8-sig") if line.strip()'
        else:
            kind, what = "JSON", "it, or the part with the examples,"
            rows = 'json.load(open("test.json", encoding="utf-8-sig"))'
        # pandas.read_json would be shorter, but gives up on the large numbers in PrimeVul.
        raise UserError(f"{self.name} is a {kind} file, not a CSV file.",
                        f"With the Python package pandas, you can turn {what} into one: import json, pandas; "
                        f'pandas.DataFrame({rows}).to_csv("test.csv", index=False)')

    def _refuse_other_formats(self, stream: IO[bytes]) -> None:
        start = stream.read(64 * 1024)
        if start.startswith(b"PK\x03\x04"):
            names = _names_in_zip(stream)
            refuse_office_file(self.name, names)
            has_table = any(name.lower().endswith(".csv") for name in names)
            raise UserError(f"{self.name} is a zip file, not a CSV file.",
                            "Unpack it first, and use the CSV file in it." if has_table else "Unpack it first.")
        stream.seek(0)
        if not start.strip():
            raise UserError(f"{self.name} is empty.", "It needs a header row (code,label or code1,code2,label) "
                                                      "and one row per example.")
        if start.startswith(b"\xd0\xcf\x11\xe0"):       # Excel before 2007
            raise UserError(f"{self.name} is an Excel workbook, not a CSV file.", _SAVE_AS_CSV)
        if start.startswith((b"\xff\xfe", b"\xfe\xff")):
            raise UserError(f"{self.name} is saved as UTF-16 text, not as UTF-8.", _SAVE_AS_CSV)
        if b"\0" in start:
            raise UserError(f"{self.name} is not a text file.",
                            "Use a CSV file with a header row and one row per example.")


def _names_in_zip(stream: IO[bytes]) -> List[str]:
    """The names of the files in a zip file. zipfile needs several times the size of this list in memory, and an upload
    may hold a huge one. It is at the end of the file, so look at the last megabyte only."""
    stream.seek(0, os.SEEK_END)
    stream.seek(max(0, stream.tell() - 1024 ** 2))
    try:
        return zipfile.ZipFile(io.BytesIO(stream.read())).namelist()
    except Exception:           # it is longer than that, or the file was not copied completely
        return []


def refuse_office_file(name: str, inside: Sequence[str]) -> None:
    """Spreadsheet programs write zip files, but few people know. `inside` are the names of the files in this one."""
    if any(file.startswith("xl/workbook.") for file in inside):
        raise UserError(f"{name} is an Excel workbook, not a CSV file.", _SAVE_AS_CSV)
    if "mimetype" in inside and "content.xml" in inside:
        raise UserError(f"{name} is a LibreOffice document, not a CSV file.",
                        'In LibreOffice, choose Save As and the type "Text CSV (.csv)".')


def _unix(text: str) -> str:
    """Line ends as in text that Python reads from a file, which is how most training scripts get their code."""
    return re.sub("\r\n?", "\n", text)


def stray_spaces(cells: Sequence[str]) -> str:
    """What to say about a row with the wrong number of cells. A quote behind the spaces at the start of a row was taken
    for code, but people see that the code is in quotes."""
    looks_quoted = re.match(' +"', cells[0])
    return ". If its first double quote starts a cell, remove the spaces in front of it" if looks_quoted else ""


class Writer:
    """Writes a clean CSV file: UTF-8, commas, only the columns we need. `names_in` is what to call one more column that
    says in words what the numbers in the label column mean."""

    def __init__(self, file: TextIO, kind: str, names_in: str = ""):
        self.columns = [*_KINDS[kind], *[names_in] * bool(names_in)]
        self.rows = 0
        self._file, self._csv = file, csv.writer(file, lineterminator="\n")
        self._csv.writerow(self.columns)

    def add(self, code: Sequence[str], label: str, name: str = "") -> None:
        # Python 3.10 cannot read a file again if a cell holds a lone \r.
        self._csv.writerow([*map(_unix, code), label, _unix(name)][:len(self.columns)])
        self.rows += 1

    def skip_row(self) -> None:
        """Keep a blank row, so that every row keeps its number."""
        self._file.write("\n")


# ---------------------------------------------------------------------------
# Which class of a model a label means
# ---------------------------------------------------------------------------

def _plain(label: str) -> str:
    """A label without what makes no difference: 79.0 stands for 79."""
    number = whole_number(label)
    return label.strip() if number is None else str(number)


@lru_cache          # all rows of a file have the same few labels
def _spelled(name: str) -> str:
    """What all ways to write a name have in common: not_clone, Not-Clone and "not clone" are one name.
    In what has no letter, every sign counts: -1 is not 1."""
    name = _plain(name)
    return re.sub(r"[\s_-]", "", name).lower() if re.search(r"[^\W\d_]", name) else name


def _first(names: Iterable[str]) -> str:
    """The first few names, for a message."""
    names = [*names]
    return ", ".join(name[:100] for name in names[:20]) + ", ..." * (len(names) > 20)


def class_numbers(names: Dict[int, str]) -> Dict[int, int]:
    """The numbers of the classes, if their names are numbers: {0: "1.0", 1: "0.0"} and {0: "True", 1: "False"} both
    give {0: 1, 1: 0}. Empty if they are names like any other.

    A training script that lists the labels as it comes across them, or sorts them as text, ends up with such names.
    They are the labels in its data. So 1 is the class called 1 or True, wherever the list has it."""
    words = {name.strip().lower() for name in names.values()} == {"true", "false"}
    numbers = {i: class_number(name) if words else parse_label(name) for i, name in names.items()}
    return numbers if {*numbers} == {*numbers.values()} == {*range(len(names))} else {}


def _contradict(one: str, other: str) -> bool:
    """Are these two different numbers, such as 2 and -1, or True and False? Then they are not names of one class."""
    numbers = {whole_number(name) if class_number(name) is None else class_number(name) for name in (one, other)}
    return len(numbers - {None}) == 2


class ClassNames:
    """Finds a class by its name. The spelling does not matter, unless classes differ in nothing else, such as the
    types list and List. If the names are numbers, 1, 1.0 and True are the same name. `as_numbers` is for lists of
    such names in which some may be missing."""

    def __init__(self, names: Dict[int, str], as_numbers: bool = False):
        self.as_numbers = as_numbers or bool(class_numbers(names))
        self._numbers = _unambiguous([(class_number(name), i) for i, name in names.items()])
        self._exact = _unambiguous([(_plain(name), i) for i, name in names.items()])
        self._similar = _unambiguous([(_spelled(name), i) for i, name in names.items()])

    def find(self, name: str) -> Optional[int]:
        if self.as_numbers:
            return self._numbers.get(class_number(name))
        return self._exact.get(_plain(name), self._similar.get(_spelled(name)))


def _unambiguous(names: Sequence[Tuple[Any, int]]) -> Dict[Any, int]:
    """Class numbers by name. A name that stands for several classes is not one to go by, and None is no name."""
    uses = Counter(name for name, _ in names if name is not None)
    return {name: i for name, i in names if uses[name] == 1}


def real_names(names: Dict[int, str]) -> Dict[int, str]:
    """The names of the classes by their numbers, unless they say no more than these: class 1 is not called 1.0."""
    return {} if all(parse_label(name) == number for number, name in names.items()) else dict(sorted(names.items()))


# How much counts of a name in a file, in characters. A wrong column can hold whole functions.
_LONGEST_NAME = 1_000


class _Name(NamedTuple):
    """A name in a file. In a sorted list, those that classes of the model have come first."""
    unknown: bool                       # does no class of the model have it?
    row: int                            # the first one where it stands
    text: str


# By the number of the class with this name or, if there is none, by what all ways to write the name have in common.
_Names = Dict[object, _Name]


class Labels:
    """What the labels in a file mean to a model: which of its classes each of them stands for.

    A label is the number of a class, counted from 0, or its name. If classes have other numbers for names, such as
    the 79 and 89 of CWE-79 and CWE-89, only the names count. A file can also say in words what its numbers mean. Then
    these names decide, because every training script numbers the classes in its own order.

    `names` are those that the model has for its outputs, and `model` is what messages call it. `learn` gets every row
    of the file, `settle` decides, and after that `find` knows the class of a label, and `shown` what to call the
    classes.
    """

    def __init__(self, names: Dict[int, str], model: str = "the model"):
        self._model = model
        numbers = class_numbers(names)
        self._places = {numbers.get(i, i): i for i in names}                    # number of a class -> its output
        self._all = {numbers.get(i, i): name for i, name in names.items()}      # and its name
        self._just_places = not real_names(names)       # are the outputs simply called 0, 1, ...?
        self.names = real_names(self._all)
        self.names_in_file: Dict[int, str] = {}         # what the file calls its numbers, if that says more than these
        self.only_names = any(parse_label(name) not in (None, i) for i, name in self._all.items())
        self._known = ClassNames(self._all)
        # True and False count as 1 and 0, unless classes have these names.
        words = self.names and any(self._known.find(word) is not None for word in ("true", "false"))
        self._number = parse_label if words else class_number
        self._said: Dict[int, _Names] = {}              # number in the file -> its names there
        self._words: _Names = {}                        # labels that are no number and no name of a class
        self._used: Dict[int, str] = {}                 # classes that labels call by their names -> such a label
        self._one = ""                                  # the label that means 1, such as 1.0 or True
        self._found: Dict[int, int] = {}                # what `settle` found out: number in the file -> class,
        self._other: Dict[str, int] = {}                # and word -> class

    def learn(self, label: str, name: str, row: int) -> None:
        number, known = self._number(label), self._known.find(label)
        if known is not None:
            self._used.setdefault(known, label.strip())
        if number is not None:
            self._remember(self._said.setdefault(number, {}), name[:_LONGEST_NAME], row)
        elif known is None:
            self._remember(self._words, label, row)
        if not self._one and class_number(label) == 1:
            self._one = label

    def _remember(self, names: _Names, text: str, row: int) -> None:
        """Add a name, but no more than two that no class has: a second one already shows that there are several."""
        text = text.strip()
        known = self._known.find(text) if text else None
        if known is not None or text and len(names) < 2:
            names.setdefault(_spelled(text) if known is None else known, _Name(known is None, row, text))

    def settle(self, file: str, column: str, meant: Dict[int, str]) -> List[str]:
        """Find out what the labels mean, and return what people should know about it. The names stand in `column`, and
        `meant` holds those for the numbers of a file that says nothing about them."""
        notes = []
        differ = f"{file} and the model name their classes differently."

        # Of two classes, a word that is not the one is the other. With more classes, or next to numbers, it could be a
        # mistake. Numbers that are names of classes are fine, but a word next to 79 does not stand for 89.
        if len(self.names) == 2 and len(self._used) == len(self._words) == 1:
            (word,), (i,) = self._words.values(), self.names.keys() - self._used
            clear = not self._said or self.only_names and parse_label(self.names[i]) is None
            if clear and not _contradict(word.text, self.names[i]):
                self._other[_spelled(word.text)] = i
                notes.append(f"{differ} {word.text} was taken for {self.names[i]}, the only class left.")

        if not any(self._said.values()):
            for n, said in self._said.items():
                self._remember(said, meant.get(n, ""), row=0)
        given = self._names_of_numbers(file, column, notes)
        self.names_in_file = {n: name for n, name in given.items() if _plain(name) != str(n)}
        # A training script can take its labels for names, and call the classes 0 and 1. These are not the names in a
        # file that calls its labels 1 and 2.
        others = any(name.unknown for said in self._said.values() for name in said.values())
        if not self.names_in_file or others and not self.names:
            return notes
        names = {n: given.get(n, str(n)) for n in self._said}
        theirs, found = ClassNames(given, self._known.as_numbers), self._found
        for n, said in self._said.items():
            # A number without any name goes by itself, unless the file calls another one so.
            i = self._known.find(names[n]) if n in given or not said else None
            if i is not None and theirs.find(self._all[i]) == (n if n in given else None):
                found[n] = i
        rest, left = sorted(names.keys() - found.keys()), sorted(self._all.keys() - found.values())
        # The same goes for the last number and the last class.
        if found and len(rest) == len(left) == 1 and not any(
                _contradict(name.text, self._all[left[0]]) for name in self._said[rest[0]].values()):
            n, i = rest.pop(), left.pop()
            found[n] = i
            notes.append(f"{differ} {names[n]} was taken for {self._all[i]}, the only class left.")
        # The rest goes by number. That is only right if the names that were found do not contradict it. Without a rest,
        # this is only worth a note, unless both have the same list, such as 1, 0.
        moved = next((n for n, i in found.items()
                      if i != self._plainly(str(n)) and (rest or n not in (i, self._places[i]))), None)
        if moved is not None and self._just_places and names.keys() <= self._all.keys():
            listed = [f'"{n}": "{given[n]}"' for n in sorted(given)] + ["..."] * (len(given) < len(self._all))
            raise UserError(
                f'It is not clear which class of the model the label {moved} in {file} means. {file} calls it '
                f'"{names[moved]}", and the model calls its classes {_first(self._all.values())}. These can be the '
                f"names in {file} or the labels there. The script run_classification.py of Hugging Face uses the "
                "labels.",
                f'If they are the labels, put the names into the config.json of {self._model}: "id2label": '
                f"{{{_first(listed)}}}. If they are the names, use a CSV file that has them in the column label.")
        if moved is not None and rest:
            two = f"{names[moved]} is class {moved} in {file} and class {found[moved]} in the model, and "
            unknown = [name.text for n in rest for name in self._said[n].values() if name.unknown]
            raise UserError(
                f"{file} and the model do not agree on their classes: {two if moved != found[moved] else ''}"
                + (f"the model has no class called {_first(unknown)}." if unknown else
                   f"it is not clear which class {file} means by {_first(map(str, rest))}."),
                "Use a CSV file whose column label_name holds the names that the model has for its classes: "
                f"{_first(self._all.values())}.")
        if moved is not None:
            notes.append(f"{file} numbers its classes differently from the model. Its rows were matched by class name.")
        same_number = [(names[n], self.names.get(self._plainly(str(n)))) for n in rest]
        if any(name for _, name in same_number):
            notes.append(f"{differ} They were matched by number: {_first(f'{a} = {b}' for a, b in same_number if b)}.")
        return notes

    @property
    def by_name(self) -> bool:
        """Did names decide what the numbers in the file mean?"""
        return bool(self._found)

    @property
    def by_number(self) -> bool:
        """Is a number in the file just taken for the class with this number, although no name confirms it?"""
        return not self.only_names and any(n not in self._found for n in self._said)

    @property
    def one(self) -> Optional[int]:
        """The class with the label 1, or None if no row has this label."""
        return self.find(self._one) if self._one else None

    def label_of(self, i: int) -> Optional[str]:
        """The label that a class has in the file, or None if no row has one."""
        labels = [*self._used.values(), *(word.text for word in self._words.values()), *map(str, self._said)]
        return next((label for label in labels if self.find(label) == i), None)

    @property
    def shown(self) -> Dict[int, str]:
        """What to call the classes: as the model does or, if it has no names for them, as the file does."""
        return self.names or real_names({self.find(str(n)): name for n, name in self.names_in_file.items()})

    def find(self, label: str) -> Optional[int]:
        """The class that a label stands for, or None if it means nothing."""
        number = self._number(label)
        if number in self._found:
            return self._found[number]
        known = self._plainly(label)
        return self._other.get(_spelled(label)) if known is None else known

    def _plainly(self, label: str) -> Optional[int]:
        """The same for a file that does not say what its numbers mean."""
        known = self._known.find(label)
        return known if known is not None or self.only_names else self._number(label)

    def _names_of_numbers(self, file: str, column: str, notes: List[str]) -> Dict[int, str]:
        """What the file calls its classes. If a number has several names, the column can be about something else. Then
        only names that the model knows are used, and `notes` gets the reason. It is an error if the model knows one of
        the several: most likely, somebody mistyped it in one of the rows."""
        several = [(sorted(said.values())[:2], n) for n, said in self._said.items() if len(said) > 1]
        given = {n: name.text for n, said in self._said.items() if len(said) == 1 for name in said.values()
                 if not several or self.names and not name.unknown}
        if not several:
            return given
        (one, other), n = min(several)
        problem = (f'{file} has more than one name for the label {n} in its column {column}: "{one.text[:100]}" (row '
                   f'{one.row}) and "{other.text[:100]}" (row {other.row}).')
        if not one.unknown:
            raise UserError(problem, "Use a CSV file with one name for every label there, or without this column. The "
                                     "header counts as row 1.")
        used = "only the names that the model knows were" if given else "the names in this column were not"
        notes.append(f"{problem} So {used} used.")
        return given


# ---------------------------------------------------------------------------
# Rows to score a model on
# ---------------------------------------------------------------------------

class Examples:
    """The labelled rows of a test file.

    `source` is a CSV file, bundled://<sample> or hf-dataset://<id>. Every row is checked here, so a bad
    cell is reported before a model is opened. The code itself is read again, batch by batch, when it is
    needed: test sets can be larger than memory.

    With `limit`, a random sample of that many rows is used, always the same one for the same file. The first
    rows would not do: many files are sorted by label.

    `class_names` are the names that the model has for its outputs. If these are numbers, they are the numbers of the
    classes (see `class_numbers`), and otherwise the places of the outputs are. `labels` holds such numbers, whatever
    the labels in the file look like. `by_number` is true if that rests on the numbers in the file alone. Afterwards,
    `class_names` says what to call the class with each number: as the model does or, if it has no names, as the file.
    `positive` is the class that the scores of a model with two classes are about, and `positive_in_data` its label in
    the file. That is 1, unless no label there is 1. `sha256` stands for the code in the first rows that have some
    (`MARKED_ROWS`), whether or not there is a limit, `first_rows_only` is true if a dataset on Hugging Face has more
    rows than were read, and `hub_versions` says which version of it this is, by its commit. `model` is what messages
    call the model with these class names.
    """

    def __init__(self, source: str, limit: int = 0, num_labels: Optional[int] = None,
                 class_names: Optional[Dict[int, str]] = None,
                 progress: Optional[Callable[[int, int], None]] = None, model: str = "the model"):
        self.model = model
        self._folder = tempfile.TemporaryDirectory(prefix="mergese-")       # deleted along with this object
        self.path, self.notes, self.first_rows_only, self.hub_versions = find_csv(
            source, limit, Path(self._folder.name), progress)
        self.kind = ""                       # "single" | "pair"
        self.labels: List[int] = []
        self.blank_rows: List[int] = []      # rows with an empty code cell
        self.available = 0                   # rows in the file
        self._sample: Optional[Set[int]] = None
        self._classes = Labels(class_names or {}, model)
        code, marked = hashlib.sha256(), 0
        for row, cells in self._rows():
            self.available += 1
            self._classes.learn(_cell(cells, self._label), _cell(cells, self._names), row)
            if marked < MARKED_ROWS and all(map(str.strip, texts := self._texts(cells))):
                code.update(json.dumps(texts).encode())         # unlike repr(), the same in every version of Python
                marked += 1
        self.sha256 = code.hexdigest()
        self.notes += self._classes.settle(self.path.name, self._names_column, _classes_of_sample(self.path))
        self.by_number = self._classes.by_number
        self.class_names = self._classes.shown          # number of a class -> its name, if it has one
        self.named_by_model = bool(self._classes.names)
        one = self._classes.one
        self.positive = int(one != 0)                   # of two classes, the one with the label 1, or else class 1
        self.positive_in_data = self._classes.label_of(self.positive) if one is None else "1"
        if limit and self.available > limit:
            dice = random.Random(0)          # its random() never changes between versions of Python
            self._sample = set(sorted(range(self.available), key=lambda _: dice.random())[:limit])

        problems = []
        too_wide = False                     # Does a row have more cells than the header?
        minus_one = False                    # Is there a label -1, and the model has no class with this name?
        seen: Set[int] = set()               # labels, also those that do not fit
        # Could the labels also be class numbers, counted from 0?
        places = self._classes.only_names and not self._classes.by_name
        for row, cells in self._rows():
            label = self._classes.find(_cell(cells, self._label))
            seen |= {label} - {None}
            problem = self._problem(cells, label, num_labels)
            if problem:
                problems.append(f"\n  row {row}: {problem}")
                too_wide = too_wide or any(cells[self._width:])
                minus_one = minus_one or label is None and whole_number(_cell(cells, self._label)) == -1
                continue
            self.labels.append(label)
            places = places and parse_label(cells[self._label]) in range(len(self._classes.names))
            if not all(cells[i].strip() for i in self._code):
                self.blank_rows.append(row)
        if problems:
            more = f"\n  and {len(problems) - 5} more" if len(problems) > 5 else ""
            raise UserError(
                f"{self.path.name} has {len(problems)} row{'s' * (len(problems) > 1)} that cannot be scored "
                f"(the header is row 1):{''.join(problems[:5])}{more}\n"
                + f"{self._quoting}\n" * too_wide +
                f"For this model, labels must be {self._wanted(num_labels)}. "
                # Without the rows of the last class, the file would be accepted, and every label be off by one.
                + ("The labels seem to be numbered from 1. MergeSE counts classes from 0. Subtract 1 from every label."
                   if 0 not in seen and max(seen, default=0) == num_labels else
                   MINUS_ONE if minus_one and not self._classes.only_names else
                   "Fix these rows, or use test data for the task that the model was trained on."))
        if not self.labels:
            raise UserError(f"{self.path.name} is empty: it has a header but no labelled rows to score.")
        if places:
            self.notes.append(f"The classes of this model have numbers for names: {_first(class_names.values())}. The "
                              f"labels in {self.path.name} are taken for these names and not for places in this "
                              "list.")
        if 0 not in seen and len(seen) > 1 and self.by_number and not self._classes.names:
            self.notes.append(f"None of the {len(self.labels)} rows used from {self.path.name} has the label 0. "
                              "MergeSE counts classes from 0. If this file counts them from 1, subtract 1 from every "
                              "label.")

    def __len__(self) -> int:
        return len(self.labels)

    def batches(self, size: int) -> Iterator[List[Tuple[str, ...]]]:
        """The code, `size` rows at a time: (code,) or (code1, code2) for each row."""
        batch: List[Tuple[str, ...]] = []
        for _, cells in self._rows():
            batch.append(self._texts(cells))
            if len(batch) == size:
                yield batch
                batch = []
        if batch:
            yield batch

    def _texts(self, cells: List[str]) -> Tuple[str, ...]:
        """The code in a row, with line ends as in text that Python reads from a file. Most training scripts do that."""
        return tuple(_unix(_cell(cells, i)) for i in self._code)

    def _rows(self) -> Iterator[Tuple[int, List[str]]]:
        """(row number, cells) of each row that is used. Blank rows are not."""
        try:
            with open(self.path, "rb") as f:
                reader = Reader(f, self.path.name)
                self.kind, (*self._code, self._label) = reader.columns()
                self._names, self._width = names_column(reader.header), len(reader.header)
                self._names_column = _cell(reader.header, self._names)
                self._quoting = reader.quoting
                filled = ((row, cells) for row, cells in reader if cells)
                for i, (row, cells) in enumerate(filled):
                    if self._sample is None or i in self._sample:
                        yield row, cells
        except OSError as e:
            name = str(self.path)
            on_hub = "/" in name and is_hub_id(name) and not self.path.exists() and self.path.suffix.lower() != ".csv"
            hint = f"To read the dataset {name} on Hugging Face, write hf-dataset://{name}." if on_hub else None
            raise UserError(f"Could not read {name}: {e.strerror}.", hint)

    def _wanted(self, num_labels: Optional[int]) -> str:
        """What the labels have to look like, for a message."""
        names = _first(self._classes.names.values())
        if self._classes.only_names:
            return f"its class names ({names})"
        numbers = {None: "whole numbers, such as 0 and 1", 2: "0 or 1"}.get(
            num_labels, f"whole numbers from 0 to {(num_labels or 0) - 1}")
        return f"{numbers}, or its class names ({names})" if names else numbers

    def _problem(self, cells: List[str], label: Optional[int], num_labels: Optional[int]) -> Optional[str]:
        """What keeps this row from being scored, if anything."""
        if any(cells[self._width:]):
            return f"it has {len(cells)} cells but the header has {self._width}{stray_spaces(cells)}"
        if len(cells) <= max(*self._code, self._label):
            return f"it has only {len(cells)} of the {self._width} cells{stray_spaces(cells)}"
        text = cells[self._label].strip()
        if not text:
            return "the label is empty"
        if label is None:
            what = "the name of a class" if self._classes.names else "a class number"
            return f'the label "{text[:40]}" is not {what}'
        if num_labels and label >= num_labels:
            return f"the label is {label}"
        return None


def _cell(cells: Sequence[str], place: Optional[int]) -> str:
    """What a row holds in a column, which it may not have."""
    return cells[place] if place is not None and place < len(cells) else ""


# What a MergeSE server calls the files that it keeps. Nobody else knows them.
ON_A_SERVER = ("server://", "upload://", "job://", "dataset://", "server-dataset://")

# Reading a large dataset on the Hub to its end, only to pick a few rows, would take long. Then the sample is taken
# from this many rows at its start.
SAMPLED_FROM = 5_000

# So many rows tell whether two datasets are the same one. It has to be far less than SAMPLED_FROM: of the rows that are
# read with a limit, those without code or label are left out, and without a limit, others would take their place.
MARKED_ROWS = 1_000


def find_csv(source: str, limit: int, folder: Path,
             progress: Optional[Callable[[int, int], None]] = None) -> Tuple[Path, List[str], bool, Dict[str, str]]:
    """The CSV file behind what somebody gave as test data, what they should know about it, whether it holds only the
    first rows of a dataset on the Hugging Face Hub, and {name: commit} for such a dataset.

    Rows from the Hugging Face Hub are written into `folder` first: all of them, or enough to pick `limit` rows.
    """
    scheme, colon, name = str(source).partition("://")
    if not colon:
        return Path(source).expanduser(), [], False, {}
    if scheme == "bundled":
        return sample(name), [], False, {}
    if scheme == "hf-dataset":
        wanted = replace(HubDataset.parse(source), rows=limit and max(limit, SAMPLED_FROM))
        path = folder / f"{wanted.id.split('/')[-1]}.csv"
        notes, more, commit = wanted.download(path, progress=progress)
        if more:
            were = "was" if limit == 1 else "were"
            picked = f", and {limit:,} of them {were} picked at random" if limit < wanted.rows else ""
            notes.append(f"Only the first {wanted.rows:,} rows of {wanted.id} were read{picked}. Without a limit, all "
                         "rows are used.")
        return path, notes, more, {f"hf-dataset://{wanted.id}": commit} if commit else {}
    if str(source).startswith(ON_A_SERVER):
        raise UserError(f"{source} is a name on a MergeSE server, and only works there.",
                        "Give the path of a CSV file on this computer.")
    raise UserError(f"{source} is not test data that MergeSE can open.",
                    "Give the path of a CSV file, or write hf-dataset://owner/name for a dataset on Hugging Face.")


# ---------------------------------------------------------------------------
# Samples that come with MergeSE
# ---------------------------------------------------------------------------

def shipped(relative: str, expect_file: str) -> Path:
    """A folder that came with the installation: next to the code, or where a wheel put it."""
    places = [Path(__file__).resolve().parent / relative,
              Path(sys.prefix) / "share" / "mergese" / relative,
              Path(site.getuserbase()) / "share" / "mergese" / relative]
    return next((p for p in places if (p / expect_file).is_file()), places[0])


def _samples(folder: Path) -> List[dict]:
    """What the index.json in a folder of samples says about each of them."""
    try:
        with open(folder / "index.json", encoding="utf-8") as f:
            entries = json.loads(f.read(1_000_000))["benchmarks"]       # one about something else can have any size
        return [entry for entry in entries if {"name", "file"} <= entry.keys()]
    except (OSError, ValueError, LookupError, TypeError, AttributeError, RecursionError):
        return []           # there is none, or it is about something else


def _classes_of_sample(path: Path) -> Dict[int, str]:
    """What the labels in a sample mean; empty for any other file. The web server opens samples through a link."""
    path = Path(os.path.realpath(path))
    entry = next((entry for entry in _samples(path.parent) if entry["file"] == path.name), {})
    classes = entry.get("classes")
    return dict(enumerate(map(str, classes))) if isinstance(classes, list) else {}


def sample(name: str) -> Path:
    """The CSV file of a sample, such as bigclonebench."""
    folder = shipped("data/benchmarks", "index.json")
    files = {entry["name"]: folder / entry["file"] for entry in _samples(folder)}
    if name not in files:
        raise UserError(f"MergeSE comes with no sample called {name[:80]!r}.",
                        f"The samples are: {', '.join(files) or 'none in this installation'}.")
    return files[name]


# ---------------------------------------------------------------------------
# Datasets on the Hugging Face Hub
# ---------------------------------------------------------------------------

# Hugging Face's own rule: letters, digits, "-", "_" and "."; "-" and "." not at either end, and neither
# "--" nor ".." anywhere. So a name can be neither a command line option nor a way out of a folder.
_HUB_PART = r"[A-Za-z0-9_](?:[A-Za-z0-9_.-]{0,94}[A-Za-z0-9_])?"
_HUB_ID = re.compile(rf"(?!.*(?:--|\.\.)){_HUB_PART}(?:/{_HUB_PART})?")

_DO_IT_YOURSELF = "Download it yourself and use its rows as a CSV file."


def is_hub_id(text: str) -> bool:
    return _HUB_ID.fullmatch(text) is not None


# The oldest models on the Hub have no owner in their ids. There will be no more of them.
WITHOUT_OWNER = frozenset("""
    albert-base-v1 albert-base-v2 albert-large-v2 bert-base-cased bert-base-multilingual-cased
    bert-base-multilingual-uncased bert-base-uncased bert-large-cased bert-large-uncased distilbert-base-cased
    distilbert-base-uncased distilgpt2 distilroberta-base gpt2 gpt2-large gpt2-medium gpt2-xl openai-gpt
    roberta-base roberta-large t5-base t5-large t5-small xlm-roberta-base xlm-roberta-large xlnet-base-cased
    xlnet-large-cased""".split())

_PAGE = re.compile(r"https?://(?:www\.)?(?:huggingface\.co|hf\.co)(?:/([^?#]*))?(?:\?[^#]*)?(#.*)?", re.I)
# Addresses of other pages look like owner/name, too.
_NO_OWNERS = frozenset("""
    blog buckets collections docs kernels learn organizations papers posts settings spaces tasks""".split())
# What follows a name when the page is about one version of it, and maybe about a file or a folder in there.
_OF_A_FILE = frozenset("blame blob edit raw resolve".split())
_OF_A_VERSION = _OF_A_FILE | {"commit", "commits", "tree"}


def from_address(ref: str) -> str:
    """The name of the model or dataset whose page on Hugging Face has this address. Anything else stays as it is.

        https://huggingface.co/owner/name/tree/main          owner/name
        https://huggingface.co/datasets/owner/name/viewer    hf-dataset://owner/name
    """
    ref = str(ref)
    page = _PAGE.fullmatch(ref.strip())
    if page is None:
        return ref
    parts = [unquote(part) for part in (page[1] or "").split("/") if part]
    dataset = parts[:1] == ["datasets"]
    parts = parts[dataset:]
    length = 1 if not dataset and WITHOUT_OWNER.intersection(parts[:1]) else 2
    name, view = "/".join(parts[:length]), parts[length:]
    if len(parts) < length or not is_hub_id(name) or parts[0] in _NO_OWNERS \
            or parts[length - 1] in {"viewer", *_OF_A_VERSION}:
        raise UserError(f"MergeSE cannot tell which model or dataset {ref.strip()[:200]} stands for.",
                        "Open the page of the model or dataset, and copy its address from there. It looks like "
                        "https://huggingface.co/owner/name or https://huggingface.co/datasets/owner/name.")
    if view[:1] and view[0] in _OF_A_VERSION:
        _only_the_whole(name, dataset, *view)
    if not dataset:
        return name
    # The viewer shows one split, and what somebody wrote behind the address counts as well.
    shown = zip(("config", "split"), view[1:3] if view[:1] == ["viewer"] else [], ("default", "test"))
    options = [f"#{key}={value}" for key, value, usual in shown if value != usual]
    if re.match("#(config|split|columns)=", page[2] or ""):
        options.append(page[2])
    return f"hf-dataset://{name}{''.join(options)}"


def _only_the_whole(name: str, dataset: bool, page: str, version: str = "main", *inside: str) -> None:
    """Refuse the address of another version, a folder or a file. It must not stand for something else than it shows."""
    folder = "" if dataset else "/".join(inside[:-1] if page in _OF_A_FILE else inside)[:200]
    if folder:
        raise UserError(f"This address is about the folder {folder} of {name}, and MergeSE does not read models from "
                        "folders on Hugging Face.",
                        f"Download it with `hf download {name} --revision {shlex.quote(version[:80])} --include "
                        f"{shlex.quote(folder + '/*')} --local-dir <folder>`, and use <folder>/{folder}.")
    if version != "main":
        raise UserError(f"This address is about the version {version[:80]} of {name}, and MergeSE only reads the "
                        "version main from Hugging Face.",
                        _DO_IT_YOURSELF if dataset else
                        f"Download that version with `hf download {name} --revision {shlex.quote(version[:80])} "
                        "--local-dir <folder>`, and use the folder.")
    if dataset and inside:
        raise UserError(f"This address is about {'/'.join(inside)[:200]} in {name}, and MergeSE only reads whole "
                        "splits of a dataset.",
                        f"Name the split, as in hf-dataset://{name}#split=train. To use single files, download them "
                        "and use their rows as a CSV file.")


@dataclass(frozen=True)
class HubDataset:
    """The rows of a dataset on the Hugging Face Hub that somebody asked for."""
    id: str
    split: str = "test"
    columns: Tuple[str, ...] = ()       # code[,code2],label; empty = find them by their names
    subset: Optional[str] = None        # which one, if there are several ("config")
    rows: int = 0                       # read at most this many (0 = all)
    revision: Optional[str] = None      # which version, as a commit (None = the newest)

    @classmethod
    def parse(cls, ref: str) -> "HubDataset":
        """hf-dataset://<id>[#split=...][#columns=a,b,label][#config=...], checked piece by piece."""
        name, *options = ref[len("hf-dataset://"):].split("#")
        # Without an owner, `datasets` could take the name for one of its file formats or a local folder.
        if "/" not in name or not is_hub_id(name):
            raise UserError(f"{name[:120]!r} is not the name of a dataset on Hugging Face.",
                            "Write it as owner/name.")
        given = {}
        for option in options:
            key, equals, value = option.partition("=")
            if key.strip() not in ("split", "columns", "config") or not equals or not value.strip():
                raise UserError(f"{option[:80]!r} is not an option of a Hugging Face dataset.",
                                "The options are #split=test, #columns=code1,code2,label and #config=name.")
            given[key.strip()] = value.strip()
        split, subset = given.get("split", "test"), given.get("config")
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", split):
            raise UserError(f"{split[:80]!r} is not the name of a split.",
                            "Use a name such as test, validation or train.")
        if subset is not None and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+ -]{0,99}", subset):
            raise UserError(f"{subset[:80]!r} is not the name of a subset.")
        columns = tuple(c.strip() for c in given["columns"].split(",")) if "columns" in given else ()
        if columns and (len(columns) not in (2, 3)
                        or not all(c and c.isprintable() and len(c) <= 100 for c in columns)):
            raise UserError("#columns= has to name two or three columns, with the label last.",
                            "For example #columns=func,target or #columns=code1,code2,label.")
        return cls(name, split, columns, subset)

    def download(self, target: Path, token: object = None,
                 progress: Optional[Callable[[int, int], None]] = None) -> Tuple[List[str], bool, Optional[str]]:
        """Write the rows to a CSV file: (what to know about them, whether there are more than `rows`, the commit)."""
        if Path(self.id).exists():
            raise UserError(f"There is a folder called {self.id} here, which gets in the way of the dataset with "
                            "the same name.", "Run this from another folder.")
        off = hub_is_off()
        if off:
            raise UserError(f"{self.id} cannot be read from Hugging Face while {off} is set.", _DO_IT_YOURSELF)
        if not can_read_hub_datasets():
            raise UserError("Reading datasets from Hugging Face needs version 4 or newer of the Python package "
                            "datasets.", 'Install it with: pip install "datasets>=4"')
        from datasets import load_dataset_builder
        with _only_files_of(self.id), self._faults():
            builder = load_dataset_builder(self.id, name=self.subset, revision=self.revision, token=token)
        if builder.name not in ("csv", "json", "parquet", "arrow"):
            raise UserError(f"{self.id} does not offer its rows as CSV, JSON or Parquet files.", _DO_IT_YOURSELF)
        with self._faults():
            splits = builder.as_streaming_dataset()
        others = f"Its splits are: {', '.join(splits)}."
        if self.split not in splits:
            raise UserError(f"{self.id} has no split called {self.split}.", others)
        data = splits[self.split]
        header = self._header(data)
        kind, columns = self._choose_columns(header, splits)
        for name in columns[:-1]:
            # Look at the type before the content: reading an image needs libraries we do not have.
            if data.features and getattr(data.features[name], "dtype", None) not in ("string", "large_string"):
                raise _no_text(name)
        names = _class_names(data, columns)
        classes = {str(i): name for i, name in enumerate(names)}
        if all(number == name for number, name in classes.items()):
            classes = {}                # they say no more than the numbers
        # Others have the names in a column of their own. That is about the column called label or target.
        place = names_column(header) if not classes and columns[-1].strip().lower() in _NAMES["label"] else None
        extra = [header[place]] if place is not None else []

        left_out = read = 0
        more = minus_one = False
        with open(target, "w", encoding="utf-8", newline="") as out:
            writer = Writer(out, kind, extra[0] if extra else "label_name" if classes else "")
            for row in self._rows(splits, columns, extra):
                if self.rows and read == self.rows:
                    more = True
                    break
                read += 1
                cells = _cells(row, columns, declared=bool(names))
                if cells is None:
                    writer.skip_row()
                    left_out += 1
                    minus_one = minus_one or bool(names) and row.get(columns[-1]) == -1
                else:
                    *code, label = cells
                    writer.add(code, label, str((row.get(extra[0]) if extra else classes.get(label)) or ""))
                if progress and read % 200 == 0 and read < self.rows:
                    progress(read, self.rows)
        if progress and self.rows:
            progress(self.rows, self.rows)
        why = ' The label -1 means "no label" in this dataset.' if minus_one else ""
        if not writer.rows:
            none = f"None of the first {read:,} rows of" if more else "No row in"
            raise self._refusal(f"{none} the split {self.split} of {self.id} has both code and a label.{why}", splits,
                                columns, others)
        note = (f"{left_out:,} of {read:,} rows of {self.id} "
                f"{'was left out: it has' if left_out == 1 else 'were left out: they have'} no code or no label.{why}")
        return [note] if left_out else [], more, builder.hash

    @contextmanager
    def _faults(self) -> Iterator[None]:
        """Let nothing but the library that reads the files work in here. What goes wrong is then about them, and not a
        defect of MergeSE."""
        try:
            yield
        except UserError:
            raise
        except Exception as e:
            logger.debug(f"reading {self.id} failed: {e!r}")
            # CastError: a file has a column more than the first one, or than declared.
            known = self._mixed() if type(e).__name__ == "CastError" else why_hub_failed(e, self.id, _DO_IT_YOURSELF)
            if known is None and system_problem(e):
                raise
            said = (str(e).strip() or type(e).__name__).splitlines()[0][:300].rstrip(".")
            raise known or UserError(f"{self.id} cannot be read. The library that reads it says: {said}.",
                                     _DO_IT_YOURSELF) from e

    def _read(self, rows: Iterable[dict]) -> Iterator[dict]:
        with self._faults():
            try:
                yield from rows
            except KeyError as e:       # a column that the first row of the same file has
                raise self._mixed() from e

    def _select(self, file, columns: Sequence[str]) -> Optional[Iterator[dict]]:
        """The rows of a file with these columns only, or None if it lacks one. That only shows when a row is read."""
        rows = iter(_only_these(file, columns))
        with self._faults():
            try:
                first = list(islice(rows, 1))
            except KeyError:
                return None
        return chain(first, self._read(rows))

    def _header(self, data) -> List[str]:
        """The names of the columns. If the dataset does not say them, the first rows of its files show them."""
        names = list(data.column_names or [])
        for file in [] if names else islice(_files(data), _FIRST_FILES):
            with self._faults():
                first: dict = next(iter(file), {})
            names += [name for name in first if name not in names]
            if set(self.columns) <= set(names) if self.columns else find_columns(names):
                break
        return names

    def _choose_columns(self, names: Sequence[str], splits) -> Tuple[str, List[str]]:
        """(kind, names of the columns to read, label last)"""
        known = f"Its columns are: {', '.join(names) or 'none'}."
        if self.columns:
            missing = [c for c in self.columns if c not in names]
            if missing:
                raise self._no_column(missing, splits, self.columns, known)
            return "pair" if len(self.columns) == 3 else "single", list(self.columns)
        found = find_columns(names)
        if found is None or _twice(names, found[1]):
            others = ", ".join(name for name in splits if name != self.split)
            raise UserError(f"It is not clear which columns of the split {self.split} of {self.id} hold the code and "
                            f"the label. {known}",
                            "Name them, for example #columns=code,label or #columns=code1,code2,label"
                            + (f", or use another split: {others}." if others else "."))
        return found[0], [names[place] for place in found[1]]

    def _rows(self, splits, columns: List[str], extra: List[str]) -> Iterator[dict]:
        """The rows of the split, with these columns only. Files that lack one of `columns` come last: nobody can use
        their rows, but they count."""
        data, lacking, advice = splits[self.split], [], "Choose other columns with #columns=."
        for n, file in enumerate(_files(data), 1):
            rows = self._select(file, columns + extra) or extra and self._select(file, columns)
            if rows:
                yield from rows
            else:
                lacking.append(file)
            if len(lacking) == n == _FIRST_FILES < data.num_shards:
                raise self._refusal(f"None of the first {n} files of the split {self.split} of {self.id} has all "
                                    f"of the columns {', '.join(columns)}.", splits, columns, advice)
        if len(lacking) == data.num_shards:
            missing = [c for c in columns if not any(self._select(file, [c]) for file in lacking)]
            if missing:
                raise self._no_column(missing, splits, columns, advice)
            return
        for file in lacking:
            yield from self._read(_only_these(file, []))

    def _mixed(self) -> UserError:
        return UserError(f"Not all rows of {self.id} have the same columns, or they have other ones than the dataset "
                         "says, so they cannot be read together.", _DO_IT_YOURSELF)

    def _no_column(self, missing: List[str], splits, columns: Sequence[str], otherwise: str) -> UserError:
        return self._refusal(f"The split {self.split} of {self.id} has no column called {', '.join(missing)}.", splits,
                             columns, otherwise)

    def _refusal(self, problem: str, splits, columns: Sequence[str], otherwise: str) -> UserError:
        """The error for a split that cannot be used. Test splits often come without their labels, so look at others."""
        others = [name for name in splits if name != self.split][:10]
        having = [name for name in others
                  if any(_starts_well(file, columns) for file in islice(_files(splits[name]), _FIRST_FILES))]
        if having:
            otherwise = f"These splits do: {', '.join(having)}. Choose one with #split={having[0]}."
        return UserError(problem, otherwise)


# A look into a file takes a request or two, and some splits have thousands of files. If the first ones cannot be used,
# do not look into all of them before saying so.
_FIRST_FILES = 10


def _files(rows) -> Iterator:
    """Each file of a split as a split of its own."""
    return (rows.shard(rows.num_shards, n) for n in range(rows.num_shards))


def _only_these(file, columns: Sequence[str]):
    """A file with these columns only. If one is named twice, as in #columns=func,func,target, the library fails for
    most kinds of files, so ask for it once."""
    return file.select_columns(list(dict.fromkeys(columns)))


def _class_names(rows, columns: Sequence[str]) -> Sequence[str]:
    """The names of the classes, if a dataset declares that its column with the labels holds classes (ClassLabel)."""
    return getattr((rows.features or {}).get(columns[-1]), "names", None) or []


def _starts_well(file, columns: Sequence[str]) -> bool:
    """Do the first rows of a file have both code and a label?"""
    try:
        declared = bool(_class_names(file, columns))
        return any(_cells(row, columns, declared) for row in islice(_only_these(file, columns), 100))
    except Exception:           # it does not have these columns, or something else in them
        return False


def _cells(row: dict, columns: Sequence[str], declared: bool) -> Optional[List[str]]:
    """Code and label as they are written into a file, or None if the row lacks one of them. In a column that is
    `declared` to hold classes, -1 means that there is no label. Elsewhere, it can be a class like any other."""
    *code, label = (row.get(name) for name in columns)
    label = None if declared and label == -1 else _hub_label(label, columns[-1])
    if label is None or not all(_is_code(c, name) for c, name in zip(code, columns)):
        return None
    return [*(c.replace("\0", "") for c in code), label]


def _no_text(column: str) -> UserError:
    return UserError(f"The column {column} does not hold text.", "Name another column for the code.")


def _is_code(value: object, column: str) -> bool:
    if value is not None and not isinstance(value, str):
        raise _no_text(column)
    return bool(value and value.strip()) and len(value) <= MAX_CELL


def _hub_label(value: object, column: str) -> Optional[str]:
    """The label of a row as it is written into a file, or None if it has none."""
    if value is None or value != value or not str(value).strip():
        return None
    if isinstance(value, (str, bool)):
        return str(value).strip()
    number = whole_number(str(value))
    if number is None:
        raise UserError(f'The column {column} holds "{str(value)[:40]}", which is not a class number.',
                        "Labels are whole numbers that start at 0, or words: one class for each row. Name another "
                        "column for the label.")
    return str(number)


def can_read_hub_datasets() -> bool:
    """Is the package for it installed, and new enough? Versions before 4 run programs that come with a dataset. Some
    of them cannot be imported next to newer packages, so find out without that."""
    try:
        return int(metadata.version("datasets").split(".")[0]) >= 4
    except metadata.PackageNotFoundError:
        return False


@contextmanager
def _only_files_of(dataset: str) -> Iterator[None]:
    """The README of a dataset says which files hold its rows. That could just as well be a file on this
    computer, or an address inside its network. Accept only files of the dataset itself."""
    from datasets import data_files

    find = data_files.resolve_pattern
    own = (f"hf://datasets/{dataset}@", f"{data_files.config.HF_ENDPOINT}/datasets/{dataset}/resolve/")

    def checked(pattern: str, base_path: str, *more, **options) -> List[str]:
        place = f"{base_path}/{pattern}"        # "a::b" means a inside of b
        if not base_path.startswith(own) or pattern.startswith("/") or urlsplit(pattern).scheme \
                or "::" in place or ".." in place.split("/"):
            raise UserError(f"{dataset} cannot be used: it names files that are not part of it.", _DO_IT_YOURSELF)
        return find(pattern, base_path, *more, **options)

    data_files.resolve_pattern = checked
    try:
        yield
    finally:
        data_files.resolve_pattern = find


class HubRefusal(UserError):
    """The Hub knows no such model or dataset, or does not let us read it. Trying again will not help."""


def not_open_to_all(name: str, instead: str) -> HubRefusal:
    return HubRefusal(f"{name} is not open to everybody: its authors want to be asked first.",
                      f"Ask for access on its Hugging Face page. {instead}")


def hub_is_off() -> Optional[str]:
    """The setting that forbids downloads from Hugging Face, if there is one. Computers without internet need it."""
    from huggingface_hub import constants
    if not constants.HF_HUB_OFFLINE:
        return None
    return "HF_HUB_OFFLINE" if os.environ.get("HF_HUB_OFFLINE") else "TRANSFORMERS_OFFLINE"


def hub_is_busy(error: Exception) -> Optional[UserError]:
    """What to say if Hugging Face answered, but cannot help at the moment."""
    # After such an answer, the library looks for an earlier download. Its error is then about that.
    answers = [getattr(e, "response", None) for e in (error, error.__cause__)]
    status = next((answer.status_code for answer in answers if answer is not None), 0)
    if status == 429:
        return UserError("Hugging Face is receiving too many requests from here.", "Try again in a few minutes.")
    if status >= 500:
        return UserError(f"Hugging Face has a problem at the moment (error {status}).", "Try again in a few minutes.")
    return None


def why_hub_failed(error: Exception, name: str, instead: str) -> Optional[UserError]:
    """What to tell people about an error of the Hub's libraries, or None if we do not know it.

    `instead` says how to go on without the Hub."""
    from huggingface_hub import errors

    text, kinds = str(error), {cls.__name__ for cls in type(error).__mro__}
    if "GatedRepoError" in kinds or "gated dataset" in text:
        return not_open_to_all(name, instead)
    if kinds & {"RepositoryNotFoundError", "DatasetNotFoundError", "DisabledRepoError"}:
        return HubRefusal(f"{name} was not found on Hugging Face.", f"Check the spelling. Is it private? {instead}")
    if kinds & {"DataFilesNotFoundError", "EmptyDatasetError"} or "scripts are no longer supported" in text:
        return UserError(f"{name} cannot be read: it does not offer its rows as plain data files.", instead)
    options = re.search(r"available[^\[\]]*\[([^\]]*)\]", text, re.I)
    if isinstance(error, ValueError) and options:
        found = [n.strip(" '\"\n") for n in options[1].split(",")]
        subsets = f"{', '.join(found[:12])}{', ...' * (len(found) > 12)}."
        if wanted := re.search(r"BuilderConfig '?(.+?)'? not found", text):
            others = "Its subsets are:" if len(found) > 1 else "It has only one, called"
            return UserError(f"{name} has no subset called {wanted[1]}.", f"{others} {subsets}")
        return UserError(f"{name} has several subsets.", f"Add #config= and one of: {subsets}")
    busy = hub_is_busy(error)
    if busy:
        return busy
    if isinstance(error, (errors.HfHubHTTPError, ConnectionError, TimeoutError)) \
            or kinds & {"LocalEntryNotFoundError", "OfflineModeIsEnabled"} \
            or type(error).__module__.startswith(("httpx", "httpcore", "requests", "urllib3", "aiohttp", "fsspec")):
        return UserError("Hugging Face could not be reached.", "Try again in a few minutes.")
    return None
