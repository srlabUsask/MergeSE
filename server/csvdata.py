"""Test data that people upload: every row is checked and copied into a clean CSV file.

The clean file is UTF-8 with commas, only has the columns we need, and its labels are whole numbers, or True and
False. So a problem shows up at the upload, with its row, and not in a job.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import IO, Dict, List, Tuple

from mergese_data import (
    MINUS_ONE, Labels, Reader, Writer, class_number, names_column, parse_label, stray_spaces, whole_number,
)
from mergese_tasks import UserError
from server.facts import LONGEST_NAME, MOST_NAMES

MAX_CLASSES = 1000
_TOO_LARGE = 10 ** 6        # to be the number of a class
_LABELS = ("Labels are class numbers: whole numbers that start at 0. A column label_name can say what they mean. The "
           "header counts as row 1.")


def clean_copy(source: IO[bytes], target: Path) -> Tuple[dict, List[dict]]:
    """Check every row of `source` and write it to `target`. Returns (facts about the rows, the first rows).

    Raises UserError with the number of the first row that cannot be used.
    """
    reader = Reader(source)
    kind, places = reader.columns()
    names = [reader.header[p] for p in places]
    in_words = names_column(reader.header)      # the column that says what the numbers mean
    preview: List[Dict[str, str]] = []
    counts: Counter = Counter()
    labels = Labels({})
    with open(target, "w", encoding="utf-8", newline="") as out:
        writer = Writer(out, kind, "" if in_words is None else reader.header[in_words])
        for row, cells in reader:
            if not cells:
                writer.skip_row()
                continue
            if any(cells[len(reader.header):]):
                raise UserError(f"Row {row} has {len(cells)} cells, but the header has {len(reader.header)}.",
                                f"{reader.quoting} The header counts as row 1.")
            if len(cells) <= max(places):
                missing = next(name for name, place in zip(names, places) if place >= len(cells))
                raise UserError(f'Row {row} ends before the column "{missing}"{stray_spaces(cells)}.',
                                "Fill in the missing cells or delete the row. The header counts as row 1.")
            *code, text = (cells[p] for p in places)
            label = class_number(text)
            if label is None or label >= _TOO_LARGE:
                what = f'is "{text.strip()[:40]}", which is not a class number' if text.strip() else "is empty"
                raise UserError(f"The label in row {row} {what}.",
                                f"{MINUS_ONE} {_LABELS}" if whole_number(text) == -1 else _LABELS)
            # True and False stay as they are, because they can be the names of classes.
            text = text.strip() if parse_label(text) is None else str(label)
            name = cells[in_words] if in_words is not None and in_words < len(cells) else ""
            writer.add(code, text, name)
            counts[label] += 1
            labels.learn(text, name, row)
            if len(preview) < 3:
                preview.append({column: cell[:120] for column, cell in zip(writer.columns, (*code, text, name))})
            if len(counts) > MAX_CLASSES:
                raise UserError(f'The column "{names[-1]}" holds more than {MAX_CLASSES:,} different values, so it '
                                "does not look like a label.", _LABELS)
    reader.close()
    if not writer.rows:
        raise UserError("The file has a header but no rows.", "Add one row per example.")
    labels.settle(reader.name, "", {})          # an evaluation says why it does not use the names in a file
    called = [*labels.shown.items()][:MOST_NAMES]
    used = {*places, in_words}
    return {"columns": writer.columns, "rows": writer.rows, "kind": kind,
            "label_counts": {str(label): count for label, count in sorted(counts.items())},
            "label_names": {str(label): name[:LONGEST_NAME] for label, name in called} or None,
            "ignored_columns": [name for i, name in enumerate(reader.header) if i not in used]}, preview
