"""Test data: CSV files as people have them, the samples, and datasets on the Hugging Face Hub (with a stand-in)."""
import collections
import contextlib
import csv
import difflib
import errno
import io
import json
import random
import re
import statistics
import sys
import time
import types
import zipfile
from importlib import metadata

import pytest

import mergese_data
from mergese_data import (
    ClassNames, Examples, HubDataset, Reader, Writer, class_number, class_numbers, find_columns, from_address,
    parse_label,
)
from mergese_models import Head
from mergese_tasks import UserError


def table(folder, rows, header=("code", "label"), separator=",", name="test.csv"):
    path = folder / name
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f, delimiter=separator).writerows([header, *rows])
    return str(path)


def refused(action, *args, **options) -> str:
    with pytest.raises(UserError) as e:
        action(*args, **options)
    return e.value.format_message()


# ---- columns and labels ------------------------------------------------------

@pytest.mark.parametrize("header, found", [
    (["code", "label"], ("single", [0, 1])),
    (["code1", "code2", "label"], ("pair", [0, 1, 2])),
    (["id", "target", "func"], ("single", [2, 1])),                 # Devign, as CodeXGLUE names it
    ([" Label", "FUNC2", "func1", "code"], ("pair", [2, 1, 0])),    # two codes and a label are a pair
    (["target", "func", "label", "code"], ("single", [3, 2])),      # our own names come first
    (["text", "label"], None),
    (["code1", "code2"], None),
    ([], None),
])
def test_columns_are_found_by_their_names(header, found):
    assert find_columns(header) == found


@pytest.mark.parametrize("header, name", [
    (["code", "label", "label"], "label"), ([" LABEL ", "code", "Label"], "label"), (["Target", "func", "target"], "target"),
    (["code1", "code2", "code1", "label"], "code1"), (["code", "label", "label_name", "label_name"], "label_name"),
])
def test_two_columns_with_the_same_name(tmp_path, header, name):
    """As in a table that joins the right answers with the predictions of a model. MergeSE 2.0 read the last one, later
    the first one was read, and nobody was told."""
    message = refused(Examples, table(tmp_path, [["0"] * len(header)], header))
    assert message == (f"test.csv has more than one column called {name}. "
                       "Keep the one that MergeSE should read, and rename or delete the rest.")


@pytest.mark.parametrize("header, labels", [
    (["code", "label", "id", "id", "", ""], [1]), (["code", "label", "target", "target"], [1]),
    (["code1", "label", "code2", "code", "code"], [1]), (["code", "label", "label_name", "label_text", "label_text"], [1]),
])
def test_columns_that_are_not_read_can_have_the_same_name(tmp_path, header, labels):
    assert Examples(table(tmp_path, [["f()", "1", "x", "y", "z", ""][:len(header)]], header)).labels == labels


@pytest.mark.parametrize("num_labels, class_names", [(2, None), (3, None), (2, {0: "safe", 1: "vulnerable"})])
def test_the_labels_minus_one_and_one(tmp_path, num_labels, class_names):
    """They are common, and so is -1 for rows without a label. The message only said that -1 is not a class number."""
    path = table(tmp_path, [["f()", -1], ["g()", 1], ["h()", "-1.0"]])
    message = refused(Examples, path, num_labels=num_labels, class_names=class_names)
    assert "2 rows" in message and 'row 2: the label "-1" is not' in message and "Fix these rows" not in message
    assert message.endswith("If -1 means that a row has no label, leave these rows out, or use another split of the data. "
                            "If -1 and 1 are the two classes, write 0 instead of -1.")
    # A model that only knows its classes by name has no class 0, and one with a class of this name needs no advice.
    assert "-1 means" not in refused(Examples, path, num_labels=2, class_names={0: "79", 1: "89"})
    assert Examples(path, num_labels=2, class_names={0: "-1", 1: "1"}).labels == [0, 1, 0]


def test_labels():
    assert [parse_label(t) for t in ("1", " 0", "1.0", "12")] == [1, 0, 1, 12]
    assert [parse_label(t) for t in ("", "-1", "0.5", "nan", "inf", "clone", "1,0")] == [None] * 7


@pytest.mark.parametrize("separator", [",", ";", "\t", "|"])
def test_other_separators(tmp_path, separator):
    """Excel writes semicolons in half of the world."""
    path = table(tmp_path, [["f(a, b);", 1], ["g|h", 0]], ("func", "target"), separator)
    examples = Examples(path)
    assert (examples.kind, examples.labels) == ("single", [1, 0])
    assert list(examples.batches(8)) == [[("f(a, b);",), ("g|h",)]]


def test_line_ends_of_windows_do_not_reach_the_model(tmp_path):
    """MergeSE 2.0 opened the file as text, which makes every line end a \\n, and so do most training scripts.
    With \\r\\n in the code, a detector for CLCDSA went from an F1 of 0.906 to 0.916."""
    path = table(tmp_path, [["f()\r\ng()\rh()\n", 1]])
    assert list(Examples(path).batches(1)) == [[("f()\ng()\nh()\n",)]]
    # So it is the same data with other line ends. A server keeps them as they were in the upload.
    assert Examples(table(tmp_path, [["f()\ng()\nh()\n", 1]], name="other.csv")).sha256 == Examples(path).sha256


def test_the_start_of_a_large_dataset_stands_for_all_of_it(tmp_path):
    """With a limit, only the first rows of a dataset on the Hub are read. If they chose the layers of a model, all rows
    together are no test for it."""
    rows = [[f"f{i}()", i % 2] for i in range(mergese_data.MARKED_ROWS + 3)]
    digests = [Examples(table(tmp_path, rows[:n], name=f"{n}.csv")).sha256 for n in (len(rows), len(rows) - 3, len(rows) - 4)]
    assert digests[0] == digests[1] != digests[2]


@pytest.mark.parametrize("header, mark", [
    (("code", "label"), "6b7095364f99f16be03da54df751269e8d0ff467cff0fc1169f484e1d06b5e84"),
    (("code1", "code2", "label"), "6a0c301b632fb152459e536e173e21334e04be8c33ab5718b505df0b2d3eb888")], ids=["single", "pair"])
def test_the_mark_of_test_data_never_changes(tmp_path, header, mark):
    """The report of a merge keeps it: `layers_chosen_on`. If a later version finds another mark for the same data, nobody
    is told any more that these rows chose the layers of a model that was merged before, and that its score on them is too
    good. So never correct the values here. If this test fails, it is the program that must not change."""
    codes = ["", "s = \"it's\";\r\n\tg(s);\n", "// é, €, \U0001fae0, \\n", *(f"int f{n}();" for n in range(1000))]
    rows = [[code, *["int g();"] * (len(header) - 2), n % 2] for n, code in enumerate(codes)]
    assert Examples(table(tmp_path, rows, header)).sha256 == mark


@pytest.mark.parametrize("code", [
    "f()\rg()", "f()\r", "\rf()", "f()\r\ng()\r\n", "f()\n\rg()", '"f()"\r', "f(a,\rb)", " f()\r\r",
])
def test_mergese_can_read_what_it_wrote(tmp_path, code):
    """Python 3.10 writes a cell with a \\r in it without quotes, and when it reads the file, the row ends there."""
    path = tmp_path / "test.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = Writer(f, "pair", "label_name")
        writer.add([code, code], "1", "clone\r")
        writer.skip_row()
        writer.add(["h()", code], "0")
    examples = Examples(str(path))
    plain = code.replace("\r\n", "\n").replace("\r", "\n")
    assert next(examples.batches(8)) == [(plain, plain), ("h()", plain)] and examples.labels == [1, 0]
    assert b"\r" not in path.read_bytes(), "whatever version of Python reads it"


def test_a_quote_that_is_never_closed_is_found(tmp_path):
    path = tmp_path / "test.csv"
    path.write_text('code,label\nf(),1\n"g(),0\n' + "h(),1\n" * 200_000)
    assert all(part in refused(Examples, str(path)) for part in ("after row 2", "1,000,000 characters", "never closed"))
    for row, end in (('"' + "x" * 1_000_001 + '" ,0', "\n"), ("g()," * 600_000, "\n"), ("g()," * 600_000, "\r")):
        path.write_text(end.join(["code,label", "f(),1", row, ""]))
        assert "after row 2: a cell or a line is longer than 1,000,000 characters" in refused(Examples, str(path))


@pytest.mark.parametrize("rows, row", [
    ('f(),1\n"puts("hello");",0\n', 3),
    ('f(),1\n"puts(\\"hello\\");",0\n', 3),                    # a backslash means nothing in a CSV file
    ('f(),1\n\n"printf("%d", x);",0\n', 4),                    # was told to put the code in quotes, where it is
    ('"int x = 1;,0\nint y = 2;,1\n"int z = 3;",0\nf(),1\n', 2),    # three rows were read as one
    ('f(),1\n"g()\n', 3), ('f(),1\nf(), "g()\n', 3),             # the end of the file is missing
    ('f(),1\n"f()", "puts("hello");", 0\n', 3), ('f(),1\n"f()" + g(),0\n', 3),
])
def test_quotes_in_the_wrong_place_are_found(tmp_path, rows, row):
    """Python guesses what is meant. So code was changed and rows disappeared, and nobody was told."""
    path = tmp_path / "test.csv"
    path.write_text("code,label\n" + rows)
    message = refused(Examples, str(path))
    assert f"test.csv cannot be read as a CSV file: in row {row} (the header is row 1), a double quote" in message
    assert 'write every double quote inside of it twice ("")' in message and "pandas (to_csv)" in message


@pytest.mark.parametrize("separator, sign", [(",", "commas"), (";", "semicolons"), ("\t", "tabs"), ("|", "|")])
def test_too_many_cells(tmp_path, separator, sign):
    path = tmp_path / "test.csv"
    path.write_text("code,label\nf(a, b),1\ng(a, b, c),1\nh(),0\n".replace(",", separator))
    message = refused(Examples, str(path))
    assert "row 2: it has 3 cells but the header has 2\n  row 3: it has 4 cells but" in message
    assert message.count(f"Put code that contains {sign}, line breaks or double quotes in double quotes") == 1


def test_spaces_around_quotes_do_not_count(tmp_path):
    """People type a space after a comma. The code then had this space and the quotes in it, or the file was refused."""
    path = tmp_path / "test.csv"
    path.write_text('"code1", "code2", "label"\n'
                    '"f(a, b);", "g(a,", 1\n'                    # the quote after a comma does not open a cell
                    '"puts(""a, b"");" ,"x = """" + \ny" , 0\n'
                    '\n'
                    '    return x;,    f("a") + "b", 1\n'         # not in quotes: every space counts
                    '" ""a"""," ""b"" ",0\r\n'
                    'f(),   "h(a,", 1')
    examples = Examples(str(path))
    assert examples.labels == [1, 0, 1, 0, 1]
    assert next(examples.batches(8)) == [
        ("f(a, b);", "g(a,"), ('puts("a, b");', 'x = "" + \ny'), ("    return x;", '    f("a") + "b"'),
        (' "a"', ' "b" '), ("f()", "h(a,")]
    # Between tabs, code often stands without quotes. Its spaces are the indentation.
    path.write_text('code1\tcode2\tlabel\n    "key": 1,\t    "key": 2,\t1\n    "a"\t "b"\t0\n')
    assert next(Examples(str(path)).batches(8)) == [('    "key": 1,', '    "key": 2,'), ('    "a"', ' "b"')]


@pytest.mark.parametrize("line", [
    '    "SELECT * FROM x"', '    """Return the name."""', '    "key": value;', ' " "', '  ""',
])
def test_code_without_quotes_can_start_with_one(tmp_path, line):
    """No comma stands in front of the first cell of a row. So its spaces are no typing, but the indentation of the
    code. It was lost along with the quotes, or the file was refused."""
    path = tmp_path / "test.csv"
    path.write_text(f"code,label\n{line},1\n{line}, 0\n")
    examples = Examples(str(path))
    assert next(examples.batches(8)) == [(line,), (line,)] and examples.labels == [1, 0]


def test_a_file_whose_lines_are_all_indented(tmp_path):
    """As in a text between triple quotes. Its header shows that the spaces do not belong to the code."""
    path = tmp_path / "test.csv"
    path.write_text('    code1,code2,label\n    "f(a, b);","g();",1\n    "x = """";", "y", 0\n')
    assert next(Examples(str(path)).batches(8)) == [("f(a, b);", "g();"), ('x = "";', "y")]


def test_rows_that_are_indented_although_the_header_is_not(tmp_path):
    """If the next cell also has spaces in front of its quote, people typed them. If not, nobody can know. Then the
    message has to fit, because the code may well be in quotes."""
    path = tmp_path / "test.csv"
    path.write_text('code1,code2,label\n    "f(a, b);", "g();", 1\n  "x = """"" ,    "y",0\n')
    assert next(Examples(str(path)).batches(8)) == [("f(a, b);", "g();"), ('x = ""', "y")]
    path.write_text('code1,code2,label\n    "f(a, b);","g();",1\n    "f(\n)", "g();", 1\nf(a, b),g(),1\n')
    message = refused(Examples, str(path))
    spaces = ". If its first double quote starts a cell, remove the spaces in front of it\n"
    assert f"row 2: it has 4 cells but the header has 3{spaces}  row 3: it has only 1 of the 3 cells{spaces}" in message
    assert "row 5: it has 4 cells but the header has 3\n" in message
    for code in ('f(a, ""b"");', 'f() {\n    g(a, ""b"");\n}'):         # here, the quotes inside look misplaced
        path.write_text(f'code1,code2,label\n    "{code}","g();",1\n')
        assert 'in double quotes ("), with no spaces in front of them, and write every' in refused(Examples, str(path))


def by_python(**style):
    def write(rows):
        text = io.StringIO()
        csv.writer(text, **style).writerows(rows)
        return text.getvalue()
    return write


def by_excel(rows):
    """With a byte order mark, and semicolons where people write numbers with a comma."""
    return "\ufeff" + by_python(delimiter=";")(rows)


def by_hand(rows):
    """With a space after each comma."""
    typed = ([str(c) if isinstance(c, int) else '"' + c.replace('"', '""') + '"' for c in row] for row in rows)
    return "".join(", ".join(cells) + "\n" for cells in typed)


@pytest.mark.parametrize("write", [
    by_python(), by_python(quoting=csv.QUOTE_ALL), by_python(quoting=csv.QUOTE_NONNUMERIC, lineterminator="\n"),
    by_python(delimiter="\t"), by_excel, by_hand,
], ids=["minimal", "all", "nonnumeric", "tabs", "Excel", "by hand"])
@pytest.mark.parametrize("name", ["bigclonebench", "clcdsa", "gptclonebench"])
def test_real_code_comes_out_as_it_went_in(tmp_path, name, write):
    sample = Examples(f"bundled://{name}")
    pairs = [pair for batch in sample.batches(50) for pair in batch]
    # Whole functions, and their single lines: with indentation, with a comma or a quote at the end, or empty.
    lines = [pair for two in pairs[:40] for pair in zip(*(code.split("\n") for code in two)) if "".join(pair).strip()]
    for codes in (pairs, lines):
        labels = [n % 2 for n, _ in enumerate(codes)]
        path = tmp_path / "test.csv"
        path.write_bytes(write([("code1", "code2", "label"), *((*pair, n) for pair, n in zip(codes, labels))]).encode())
        read = Examples(str(path))
        assert [pair for batch in read.batches(50) for pair in batch] == codes and read.labels == labels


def read(rows, separator=","):
    """What a file with these rows holds, and whether it was read to its end."""
    cells = []
    try:
        for _, row in Reader(io.BytesIO((f"code{separator}label\n" + rows).encode())):
            cells.append(row)
    except UserError:
        return cells, "refused"
    return cells, "read"


@pytest.mark.parametrize("block", [1, 2, 7, 100_000])
def test_tables_are_read_like_python_reads_them(monkeypatch, block):
    """If no space touches a quote, the csv module knows what is right. Files are read in blocks, and their ends must
    not show, wherever they are."""
    monkeypatch.setattr(mergese_data, "_BLOCK", block)
    dice = random.Random(block)
    ends = collections.Counter()
    for _ in range(3000):
        separator = dice.choice(",;\t|")
        parts = ['"', '"', '""', separator, separator, "\n", "\r\n", "\r", "f()", " ", "'", "\x0b", "\u2028"]
        text = "".join(dice.choices(parts, k=dice.randrange(1, 14)))
        if ' "' in text or '" ' in text:
            continue
        wanted, end = [], "read"
        try:
            for row in csv.reader(io.StringIO(text, newline=""), delimiter=separator, strict=True):
                wanted.append(row if "".join(row).strip() else [])
        except csv.Error:
            end = "refused"
        assert read(text, separator) == (wanted, end), repr(text)
        ends[end] += 1
    assert min(ends.values()) > 500, "both kinds occur"


def test_the_time_to_read_a_file_grows_with_its_size():
    """The csv module takes the second quote in x, ",", 1 for the start of a cell. So every row read the rest of the
    file once more, and an upload of 200 kB kept the web server busy for 40 seconds."""
    rows, start = 12_000, time.process_time()
    assert read('x, ",", 1\n' * rows) == ([["x", ",", " 1"]] * rows, "read")
    assert time.process_time() - start < 3, "0.05 s are enough, and it was 15 s"


def test_a_row_with_a_lone_quote_and_a_cell_of_several_lines():
    """By their number alone, the quotes in the first line look complete."""
    assert read("c = '\"';,\"f(\n)\",1\nc = '\"';, \"f(\n)\", 1\n") == (
        [["c = '\"';", "f(\n)", "1"], ["c = '\"';", "f(\n)", " 1"]], "read")


def test_zero_bytes_after_the_start_of_a_file_are_left_out():
    assert read("f(),1\n" * 12_000 + "g(\0),0\n")[0][-1] == ["g()", "0"]


@pytest.mark.parametrize("content, words", [
    (b"", "is empty"), (b" \n ", "is empty"), (b"\xd0\xcf\x11\xe0", "is an Excel workbook, not a CSV file. In Excel, choose"),
    ("code,label\nx,1".encode("utf-16"), "UTF-16"), (b"code,label\nx\0,1", "not a text file"), (b"x" * 3_000_000, "no line breaks"),
    (b"x" * 1_500_000 + b"\nf(),1\n", "has no line breaks in its first 1,000,000 characters"),     # was a traceback
])
def test_files_that_are_no_tables(content, words):
    message = refused(Reader, io.BytesIO(content), "my.csv")
    assert message.startswith("my.csv ") and words in message


def zipped(names, content="code,label\nx,1\n"):
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w") as into:
        for name in names:
            into.writestr(name, content)
    return file.getvalue()


WORKBOOK, PICTURES = ["[Content_Types].xml", "xl/workbook.xml"], [f"xl/media/{n}.png" for n in range(2000)]
UNPACK = "is a zip file, not a CSV file. Unpack it first"


@pytest.mark.parametrize("content, words", [
    (zipped([*WORKBOOK, *PICTURES]), "is an Excel workbook, not a CSV file. In Excel, choose"),
    (zipped([*PICTURES, *WORKBOOK]), "is an Excel workbook, not a CSV file. In Excel, choose"),
    (zipped(["mimetype", "content.xml", "styles.xml"]), "is a LibreOffice document, not a CSV file. In LibreOffice, choose"),
    (zipped(["test.csv"]), f"{UNPACK}, and use the CSV file in it."),
    (zipped([f"{n}.CSV" for n in range(2000)]), f"{UNPACK}, and use the CSV file in it."),
    (zipped(["xl/test.csv", "content.xml"]), f"{UNPACK}, and use the CSV file in it."),        # XL: across languages
    (zipped(["data/test.jsonl"]), f"{UNPACK}."),
    (zipped(["[Content_Types].xml", "word/document.xml"]), f"{UNPACK}."),
    (zipped(["mine.xlsx"], zipped(WORKBOOK)), f"{UNPACK}."),
    (zipped(["test.csv"])[:-9], f"{UNPACK}."),
    # An upload can be a zip file in a zip file. This list could be so long that it fills the memory of a server.
    (zipped([f"{n:0200}.csv" for n in range(5000)]), f"{UNPACK}."),
], ids=["Excel", "openpyxl", "LibreOffice", "a table", "many tables", "names like in a workbook", "JSON", "Word",
        "a workbook inside", "cut off", "a very long list"])
def test_a_zip_file_is_called_what_it_is(content, words):
    """Datasets often come in zip files. People were told to save them as CSV in Excel, or to use a CSV file that is not
    there. And those who have a spreadsheet do not know that it is a zip file."""
    assert refused(Reader, io.BytesIO(content), "mine").startswith(f"mine {words}")


IN_JSON = [{"project": "a", "func": 'int f() {\n\treturn "é,";\n}', "target": 1, "func_hash": 157999551299079595602783012275458877113},
           {"project": "b", "func": "g();", "target": 0, "func_hash": 5}]
IN_LINES = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in IN_JSON)
BY_COLUMNS = {name: {str(n): row[name] for n, row in enumerate(IN_JSON)} for name in IN_JSON[0]}      # as pandas writes it


@pytest.mark.parametrize("content, kind", [
    (IN_LINES, "JSON Lines"), (IN_LINES + "\n", "JSON Lines"), (IN_LINES.replace("\n", "\r\n\r\n"), "JSON Lines"),
    ("\ufeff" + IN_LINES, "JSON Lines"),
    (json.dumps(IN_JSON), "JSON"), (json.dumps(IN_JSON, indent=2), "JSON"), ("\ufeff" + json.dumps(IN_JSON), "JSON"),
    (json.dumps(IN_JSON * 9000), "JSON"),       # one line that is longer than any cell may be
    (json.dumps(BY_COLUMNS), "JSON"), (json.dumps(BY_COLUMNS, indent=2), "JSON"),
], ids=["one object per line", "an empty line at the end", "empty lines between", "lines with a byte order mark", "a list",
        "a list in many lines", "a list with a byte order mark", "a long list", "columns", "columns in many lines"])
def test_a_dataset_in_json(tmp_path, monkeypatch, content, kind):
    """This is how CodeXGLUE and PrimeVul come. People were told that a header row was missing. The way out has to work
    for numbers like those in PrimeVul, too, and pandas.read_json does not."""
    pytest.importorskip("pandas")
    monkeypatch.chdir(tmp_path)
    name = "test.jsonl" if kind == "JSON Lines" else "test.json"
    (tmp_path / name).write_text(content, encoding="utf-8")
    message = refused(Examples, name)
    assert message.startswith(f"{name} is a {kind} file, not a CSV file. With the Python package pandas, you can turn ")
    exec(message.partition(" into one: ")[2], {})       # noqa: S102 - our own advice
    examples = Examples("test.csv")
    assert examples.labels[:2] == [1, 0] and next(examples.batches(2)) == [(row["func"],) for row in IN_JSON]


def test_a_json_file_with_more_than_the_examples(tmp_path, monkeypatch):
    """All splits can be in one file, or a version next to the rows. The same line then fails, or makes a table that MergeSE
    cannot use, so the message has to say what the line is for."""
    pytest.importorskip("pandas")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "test.json").write_text(json.dumps({"version": 1, "train": IN_JSON * 2, "test": IN_JSON}))
    said, _, line = refused(Examples, "test.json").partition(" into one: ")
    assert said.endswith("With the Python package pandas, you can turn it, or the part with the examples,")
    exec(line.replace('-sig"))', '-sig"))["test"]'), {})        # noqa: S102
    assert Examples("test.csv").labels == [1, 0]


def test_a_table_can_look_a_little_like_json():
    for header in ("[id],code,label", '"{id}",code,label', "{id},code,label"):
        assert Reader(io.BytesIO(f"{header}\n1,f(),0\n".encode())).columns() == ("single", [1, 2])


# ---- which class of the model a label means ----------------------------------

CLONES = {0: "not_clone", 1: "clone"}


def named(folder, *rows, names, column="label_name"):
    """Examples of a file that says in one more column what its numbers mean: rows of (label, name)."""
    return Examples(table(folder, [["f()", *row] for row in rows], ("code", "label", column)),
                    num_labels=len(names or {}) or None, class_names=names)


@pytest.mark.parametrize("column", ["label_name", "Label_Text"])
def test_rows_are_matched_by_class_name(tmp_path, column):
    """Two training scripts seldom number their classes in the same order. The numbers alone gave every row to the wrong
    class, without a word."""
    news = {0: "Sports", 1: "World", 2: "Sci/Tech", 3: "Business"}
    rows = [(0, "World"), (1, "Sports"), (2, "Business"), (3, "Sci/Tech"), (0, "World")]
    examples = named(tmp_path, *rows, names=news, column=column)
    assert examples.labels == [1, 0, 3, 2, 1]
    assert examples.notes == [
        "test.csv numbers its classes differently from the model. Its rows were matched by class name."]
    # The same names with the same numbers are nothing to talk about, and neither is a model without names.
    assert (named(tmp_path, *rows, names=dict(enumerate(["World", "Sports", "Business", "Sci/Tech"]))).labels,
            named(tmp_path, *rows, names=None).labels) == ([0, 1, 2, 3, 0], [0, 1, 2, 3, 0])
    assert not named(tmp_path, *rows, names=None).notes


@pytest.mark.parametrize("names, labels", [
    ({0: "Not Clone", 1: "CLONE"}, [0, 1]), ({0: "clone", 1: "not-clone"}, [1, 0]),
    ({0: "Clone", 1: "NotClone"}, [1, 0]),
])
def test_spelling_of_class_names_does_not_matter(tmp_path, names, labels):
    assert named(tmp_path, (0, "not_clone"), (1, "clone"), names=names).labels == labels
    # The same names as labels, without any numbers.
    words = table(tmp_path, [["f()", "not_clone"], ["f()", " Clone"]])
    assert Examples(words, num_labels=2, class_names=names).labels == labels


def test_names_that_differ_in_nothing_but_their_spelling(tmp_path):
    types = {0: "List", 1: "list", 2: "None"}
    assert named(tmp_path, (0, "list"), (1, "List"), (2, "none"), names=types).labels == [1, 0, 2]
    words = table(tmp_path, [["f()", "list"], ["f()", "List"]])
    assert Examples(words, num_labels=3, class_names=types).labels == [1, 0]
    assert 'the label "LIST" is not the name of a class' in refused(
        Examples, table(tmp_path, [["f()", "LIST"]]), num_labels=3, class_names=types)
    # -1 is not another way to write 1.
    assert 'the label "1" is not the name of a class' in refused(
        Examples, table(tmp_path, [["f()", "0"], ["f()", "1"]]), num_labels=2, class_names={0: "-1", 1: "0"})


@pytest.mark.parametrize("names, labels", [
    ({0: "non-clone", 1: "clone"}, [0, 1]), ({0: "Clone", 1: "different"}, [1, 0]),
])
def test_the_last_class_without_a_partner(tmp_path, names, labels):
    """If all other names agree, the two that are left have to be the same class."""
    left = next(name for name in names.values() if name.lower() != "clone")
    words = Examples(table(tmp_path, [["f()", "not_clone"], ["g()", "clone"]]), num_labels=2, class_names=names)
    for examples in (words, named(tmp_path, (0, "not_clone"), (1, "clone"), names=names)):
        assert examples.labels == labels
        assert f"not_clone was taken for {left}, the only class left." in examples.notes[0]


def test_the_last_name_can_be_a_number(tmp_path):
    """Many data sets have 0 for code without a weakness, or 1 for True. But 22 is not another word for 89."""
    examples = named(tmp_path, (0, "0"), (1, "79"), names={0: "none", 1: "79"})
    assert (examples.labels, examples.notes) == (
        [0, 1], ["test.csv and the model name their classes differently. 0 was taken for none, the only class left."])
    assert named(tmp_path, (0, "1"), (1, "unknown"), names={0: "unknown", 1: "True"}).labels == [1, 0]
    for others in (["22"], ["22", "125"]):
        message = refused(named, tmp_path, (0, "79"), *((1, name) for name in others), names={0: "79", 1: "89"})
        assert f"the model has no class called {', '.join(others)}." in message
    # Nor is -1 another word for 2. Here every row would count for a wrong class.
    message = refused(named, tmp_path, (0, "-1"), (1, "0"), (2, "none"), names={0: "0", 1: "none", 2: "2"})
    assert "0 is class 1 in test.csv and class 0 in the model" in message and "the model has no class called -1." in message


def words_as_labels(folder, labels, names):
    path = table(folder, [["f()", label] for label in labels])
    return Examples(path, num_labels=len(names), class_names=dict(enumerate(names)))


@pytest.mark.parametrize("labels, names, left", [
    (["True", "safe"], ["False", "True"], "False"),
    (["79", "safe"], ["none", "79"], "none"),               # the number 79 is a name here
    (["79.0", "safe", "79"], ["none", "79"], "none"),
    (["none", "SQL"], ["89", "none"], "89"),
])
def test_a_word_for_the_only_class_left(tmp_path, labels, names, left):
    examples = words_as_labels(tmp_path, labels, names)
    assert examples.labels == [1, 0, 1][:len(labels)]
    assert examples.notes == ["test.csv and the model name their classes differently. "
                              f"{labels[1]} was taken for {left}, the only class left."]


@pytest.mark.parametrize("labels, names", [
    (["1", "nan"], ["False", "True"]),
    (["safe", "nan", "1"], ["safe", "vulnerable"]), (["safe", "nan", "1"], ["safe", "1"]),
    (["79", "none"], ["79", "89"]),                         # the code can have neither of the two weaknesses
    (["79", "True"], ["79", "False"]), (["unknown", "True"], ["unknown", "False"]), (["safe", "-1"], ["safe", "1"]),
    (["79", "22", "safe"], ["none", "79"]), (["none", "nan", "22"], ["none", "79"]),
    (["safe", "nan", "unknown"], ["safe", "vulnerable"]), (["safe", "nan"], ["safe", "leak", "overflow"]),
])
def test_a_word_that_could_be_a_mistake(tmp_path, labels, names):
    message = refused(words_as_labels, tmp_path, labels, names)
    assert f'row 3: the label "{labels[1]}" is not the name of a class' in message
    assert "double quotes" not in message, "nothing is wrong with the quotes"


@pytest.mark.parametrize("labels, names, positive, in_data", [
    (["0", "1"], ["safe", "leak"], 1, "1"), (["1.0", "0"], ["1", "0"], 1, "1"), (["False", "True"], ["safe", "leak"], 1, "1"),
    # Only one of the classes is called True. The numbers of the model decided, so it depended on their order.
    (["True", "unknown"], ["unknown", "True"], 1, "1"), (["True", "unknown"], ["True", "unknown"], 0, "1"), (["1", "none"], ["1", "none"], 0, "1"),
    # No label is 1, so it is class 1 of the model, and the report says which label this class has.
    (["safe", "leak"], ["safe", "leak"], 1, "leak"), (["safe", "leak"], ["leak", "safe"], 1, "safe"), (["79", "89"], ["89", "79"], 1, "79"),
    (["safe", " LEAK"], ["safe", "leak"], 1, "LEAK"), (["safe", "bad"], ["safe", "leak"], 1, "bad"), (["safe", "safe"], ["safe", "leak"], 1, None),
])
def test_the_class_that_the_scores_are_about(tmp_path, labels, names, positive, in_data):
    examples = words_as_labels(tmp_path, labels, names)
    assert (examples.positive, examples.positive_in_data) == (positive, in_data)


def test_the_label_of_a_class_that_the_data_numbers_in_its_own_way(tmp_path):
    examples = named(tmp_path, (3, "safe"), (7, "leak"), names={0: "leak", 1: "safe"})
    assert (examples.positive, examples.positive_in_data) == (1, "3")


def test_names_that_say_nothing_to_the_model(tmp_path):
    """Then the numbers count, as they do for data without names. Which name was taken for which can be checked."""
    examples = named(tmp_path, (0, "safe"), (1, "vulnerable"), names={0: "good", 1: "bad"})
    assert examples.labels == [0, 1]
    assert examples.notes == ["test.csv and the model name their classes differently. They were matched by number: "
                              "safe = good, vulnerable = bad."]
    message = refused(named, tmp_path, (0, "a"), (1, "b"), (2, "c"), names={0: "x", 1: "y"})
    assert "has 1 row that cannot be scored" in message


def test_names_of_which_some_are_known(tmp_path):
    rows = [(0, "none"), (1, "sql"), (2, "xss"), (3, "path")]
    examples = named(tmp_path, *rows, names={0: "none", 1: "SQL", 2: "script", 3: "traversal"})
    assert examples.labels == [0, 1, 2, 3]
    assert examples.notes == ["test.csv and the model name their classes differently. They were matched by number: "
                              "xss = script, path = traversal."]
    # Here the names and the numbers contradict each other, and nothing says what to do with the rest.
    turned = {0: "script", 1: "SQL", 2: "traversal", 3: "none"}
    message = refused(named, tmp_path, *rows, names=turned)
    assert "none is class 0 in test.csv and class 3 in the model" in message and "no class called xss, path" in message
    # What the message advises is enough.
    assert "column label_name holds the names" in message and "script, SQL, traversal, none" in message
    advised = [(0, "none"), (1, "SQL"), (2, "script"), (3, "traversal")]
    assert named(tmp_path, *advised, names=turned).labels == [3, 1, 0, 2]
    # By number, x would be the class called 1, and so is 0.
    assert "do not agree on their classes: the model has no class called x, y." in refused(
        named, tmp_path, (0, "1"), (1, "x"), (2, "y"), names={0: "1", 1: "2", 2: "3"})
    # A name that two numbers have does not say which of them it means.
    examples = named(tmp_path, (0, "clone"), (1, "clone"), (1, "clone"), names={0: "not_clone", 1: "clone"})
    assert examples.labels == [0, 1, 1] and "They were matched by number" in examples.notes[0]


@pytest.mark.parametrize("rows, names, said", [
    # A typo in one of many rows. All names were ignored then, without a word, and every row counted for the wrong class.
    ([(0, "clone"), (1, "not_clone"), (0, "clnoe")], CLONES, 'label 0 in its column label_name: "clone" (row 2) and "clnoe" (row 4).'),
    ([(0, "clnoe"), (1, "not_clone"), (0, "clone")], CLONES, 'label 0 in its column label_name: "clone" (row 4) and "clnoe" (row 2).'),
    ([(0, "type 1"), (0, "type 2"), (0, "clone")], CLONES, 'label 0 in its column label_name: "clone" (row 4) and "type 1" (row 2).'),
    ([(0, "a"), (0, "b"), (1, "clone"), (1, "not clone")], CLONES, 'label 1 in its column label_name: "clone" (row 4) and "not clone" (row 5).'),
    ([(2, "list"), (2, "List")], {0: "list", 1: "List", 2: "int"}, 'label 2 in its column label_name: "list" (row 2) and "List" (row 3).'),
    ([(0, "1"), (0, "none")], {0: "0", 1: "1"}, 'label 0 in its column label_name: "1" (row 2) and "none" (row 3).'),
])
def test_two_names_for_one_number(tmp_path, rows, names, said):
    message = refused(named, tmp_path, *rows, names=names)
    assert message.startswith(f"test.csv has more than one name for the {said}")
    # Not everybody can change the file: it can be a dataset on Hugging Face.
    assert message.endswith("Use a CSV file with one name for every label there, or without this column. The header counts as row 1.")


@pytest.mark.parametrize("names", [{0: "safe", 1: "vulnerable"}, {0: "1", 1: "0"}, None])
def test_a_column_of_names_that_is_about_something_else(tmp_path, names):
    """None of its names is a class of the model. Then only the numbers count, and somebody has to be told."""
    examples = named(tmp_path, (0, "type 1"), (1, "type 2"), (0, ""), (0, "type 3"), (1, "Type-2"), names=names, column="Label_Text")
    assert examples.labels == [0, 1, 0, 0, 1] and examples.class_names == (names if names and names[0] == "safe" else {})
    assert examples.notes == ['test.csv has more than one name for the label 0 in its column Label_Text: "type 1" (row 2) and '
                              '"type 3" (row 5). So the names in this column were not used.']


@pytest.mark.parametrize("rows, names, labels, left", [
    # The file says of each vulnerable function what is wrong with it.
    ([(1, "safe"), (0, "CWE-79"), (0, "CWE-89")], {0: "safe", 1: "vulnerable"}, [0, 1, 1], "vulnerable"),
    ([(1, "Fix"), (0, "docs"), (0, "style"), (2, "feat")], {0: "fix", 1: "feat", 2: "other"}, [0, 2, 2, 1], "other"),
])
def test_names_that_the_model_knows_count_next_to_others(tmp_path, rows, names, labels, left):
    """None of the names was used because of the others, and every row counted for the wrong class."""
    examples = named(tmp_path, *rows, names=names)
    assert examples.labels == labels
    assert examples.notes == [
        f'test.csv has more than one name for the label 0 in its column label_name: "{rows[1][1]}" (row 3) and "{rows[2][1]}" '
        "(row 4). So only the names that the model knows were used.",
        f"test.csv and the model name their classes differently. 0 was taken for {left}, the only class left.",
        "test.csv numbers its classes differently from the model. Its rows were matched by class name."]


def test_names_that_are_not_enough_to_match_all_labels(tmp_path):
    """Two classes are left for two labels. The numbers can only decide if the names that the model knows allow it."""
    rows, names = [(1, "docs"), (1, "style"), (2, "ci"), (2, "test")], {0: "fix", 1: "feat", 2: "other"}
    examples = named(tmp_path, (0, "fix"), *rows, names=names)
    assert examples.labels == [0, 1, 1, 2, 2] and "They were matched by number: 1 = feat, 2 = other." in examples.notes[1]
    for others, why in ((rows, "the model has no class called docs, style, ci, test."),
                        ([(1, "fix"), (2, "fix")], "it is not clear which class test.csv means by 1, 2."),
                        ([(1, ""), (2, "ci")], "the model has no class called ci."), ([(1, ""), (2, "")], "test.csv means by 1, 2.")):
        message = refused(named, tmp_path, (0, "feat"), *others, names=names)
        assert "feat is class 0 in test.csv and class 1 in the model, and " in message and why in message
    # The file has other names for its label 1, so this is not the class that the model calls 1.
    assert "the model has no class called docs, style, ci." in refused(
        named, tmp_path, (0, "docs"), (0, "style"), (1, "ci"), (2, "3"), names={0: "1", 1: "2", 2: "3"})
    # A model that just calls its classes 0 and 1 does not mean the 1 in such a file.
    examples = named(tmp_path, (0, "1"), (1, "docs"), (1, "style"), names={0: "0", 1: "1"})
    assert examples.labels == [0, 1, 1] and examples.notes[0].endswith("So the names in this column were not used.")


def test_a_number_with_two_names_outside_of_the_sample(tmp_path):
    """The names of all rows count, so a row that contradicts them does, too. Its number is that of a spreadsheet."""
    path = tmp_path / "test.csv"
    path.write_text("code,label,label_name\n\n" + "f(),1,clone\n" * 30 + '"g(\n)",0,not_clone\nh(),1,colne\n')
    assert '"clone" (row 3) and "colne" (row 34)' in refused(Examples, str(path), limit=3, num_labels=2, class_names=CLONES)


@pytest.mark.parametrize("rows", [[(0, "0"), (1, "1")], [(0, ""), (1, " ")], [(0, "0"), (0, "0.0"), (1, ""), (1, "1")]])
def test_a_column_of_names_that_names_no_classes(tmp_path, rows):
    examples = named(tmp_path, *rows, names={0: "clone", 1: "not_clone"})
    assert examples.labels == [n for n, _ in rows] and not examples.notes


def test_one_name_written_in_several_ways(tmp_path):
    examples = named(tmp_path, (0, "Clone"), (0, "clone "), (1, "not_clone"), (1, "Not Clone"), names=CLONES)
    assert examples.labels == [1, 1, 0, 0] and "matched by class name" in examples.notes[0]
    assert named(tmp_path, (0, "1"), (0, "True"), (0, "1.0"), (1, "false"), names={0: "1", 1: "0"}).labels == [1, 1, 1, 0]


def test_names_count_in_all_rows_and_not_only_in_the_sample(tmp_path):
    rows = [(1, "clone")] * 30 + [(0, "not_clone")]
    path = table(tmp_path, [[f"f{n}()", *row] for n, row in enumerate(rows)], ("code", "label", "label_name"))
    examples = Examples(path, limit=3, num_labels=2, class_names={0: "yes", 1: "clone"})
    assert "not_clone was taken for yes, the only class left." in examples.notes[0]


def test_yes_and_no_as_programs_write_them(tmp_path):
    """load_dataset("google/code_x_glue_cc_defect_detection")["test"].to_csv() writes True and False."""
    path = table(tmp_path, [["f()", "True"], ["g()", "false"], ["h()", "TRUE"]])
    for names in (None, {0: "secure", 1: "insecure"}):
        examples = Examples(path, num_labels=2, class_names=names)
        assert examples.labels == [1, 0, 1] and not examples.notes


@pytest.mark.parametrize("names, numbers, words", [
    ((), [0, 1], [0, 1]), (("0", "1"), [0, 1], [0, 1]), (("1", "0"), [1, 0], [1, 0]),
    (("0.0", "1.0"), [0, 1], [0, 1]), (("1.0", "0.0"), [1, 0], [1, 0]),
    (("False", "True"), [0, 1], [0, 1]), (("True", "False"), [1, 0], [1, 0]), (("true", "FALSE"), [1, 0], [1, 0]),
    (("2", "0", "1"), [1, 2], [1, 2]), (("2.0", "1.0", "0.0"), [2, 1], [2, 1]),
    # One of the two words alone, or both next to other classes, are names like any other.
    (("safe", "vulnerable"), [0, 1], [0, 1]), (("True", "unknown"), [0, 1], [1, 0]), (("bad", "False"), [0, 1], [1, 0]),
    (("False", "bad"), [0, 1], [0, 1]), (("True", "False", "unknown"), [0, 1], [1, 0]),
])
def test_names_of_classes_that_are_numbers(tmp_path, names, numbers, words):
    """Which output of the model is right for the labels 0 and 1, and for False and True. With {0: "True", 1: "False"},
    every row was scored as the opposite class."""
    names, size = dict(enumerate(names)), len(names) or 2
    order = Head("file", {}, size, class_names=names).order
    for labels in (("0", "1"), ("0.0", "1.0"), ("False", "True"), ("FALSE", " true")):
        path = table(tmp_path, [["f()", label] for label in labels])
        # `labels` holds numbers of classes, and `order` tells which class each output stands for.
        found = [order.index(n) if order else n for n in Examples(path, num_labels=size, class_names=names).labels]
        assert found == (numbers if "0" in labels[0] else words), labels


@pytest.mark.parametrize("names", [
    {}, {0: "1", 1: "False"}, {0: "True", 1: "0.0"}, {0: "True", 1: "true"}, {0: "True", 1: "False", 2: "TRUE"},
    {0: "True", 1: "False", 2: "2"}, {0: "0", 1: "1", 2: "other"}, {0: "1", 1: "2"}, {0: "0", 1: "0.0"},
    {1: "0", 2: "1"},
])
def test_names_that_do_not_number_the_classes(names):
    assert class_numbers(names) == {}


def test_a_list_of_numbers_in_which_some_are_missing():
    some = ClassNames({0: "True", 2: "other"}, as_numbers=True)
    assert [some.find(name) for name in ("1", "1.0", "true", "0", "other", "unknown")] == [0, 0, 0, None, None, None]


@pytest.mark.parametrize("names", [("1", "0"), ("1.0", "0.0"), ("True", "False"), ("false", "true")])
@pytest.mark.parametrize("said", [("1", "0"), ("0", "1"), ("1.0", "0.0"), ("True", "False"), ("FALSE", "TRUE")])
def test_a_file_whose_names_are_numbers(tmp_path, names, said):
    """A data set can list its classes in the order True, False as well. Then its 0 means True, also if the file has
    rows of one class only."""
    numbers = [class_number(name) for name in said]
    differently = ["test.csv numbers its classes differently from the model. Its rows were matched by class name."]
    for rows in ([(0, said[0]), (1, said[1])], [(0, said[0])], [(1, said[1])]):
        examples = named(tmp_path, *rows, names=dict(enumerate(names)))
        assert examples.labels == [class_number(name) for _, name in rows]
        # They do not if both have the same list.
        assert examples.notes == (differently if numbers == [1, 0] and names[0] == "false" else [])
    # One name is enough to know what both numbers mean. If they mean what they say, there is nothing to talk about.
    for rows in ([(0, said[0]), (1, "")], [(0, ""), (1, said[1])]):
        examples = named(tmp_path, *rows, names=dict(enumerate(names)))
        assert examples.labels == numbers and bool(examples.notes) == (numbers != [0, 1])


@pytest.mark.parametrize("names", [("0", "1"), ("0.0", "1.0")])
@pytest.mark.parametrize("said", [("1", "0"), ("1.0", "0.0"), ("true", "false")])
def test_numbers_that_can_be_the_labels_or_the_names(tmp_path, names, said):
    """run_classification.py from Hugging Face writes the labels into config.json as if they were names. A model that had
    learned from such data, and knew every answer, scored 0 on it."""
    names, rows = dict(enumerate(names)), [*enumerate(said)]
    for some in (rows[1:], [(0, ""), rows[1]]):
        message = refused(named, tmp_path, *some, names=names)
        assert f'the label 1 in test.csv means. test.csv calls it "{said[1]}", and' in message
        assert f'"id2label": {{"1": "{said[1]}", ...}}.' in message
    # What the message advises is enough, whether they are the labels or the names.
    message = refused(named, tmp_path, *rows, names=names)
    advised = {int(i): name for i, name in json.loads(re.search(r'"id2label": ({.*?})', message)[1]).items()}
    order = Head("file", {}, 2, class_names=advised).order
    examples = named(tmp_path, *rows, names=advised)
    assert ([order.index(n) for n in examples.labels], examples.notes) == ([0, 1], [])
    assert Examples(table(tmp_path, [["f()", name] for name in said]), num_labels=2, class_names=names).labels == [1, 0]


@pytest.mark.parametrize("names, first", [(("0", "1", "2"), 1), (("2", "0", "1"), 0)])
def test_numbers_that_are_taken_for_the_names(tmp_path, names, first):
    """None of three classes has the label 3. And if a model has an order of its own, its names count."""
    examples = named(tmp_path, *enumerate(["1", "2", "0"], first), names=dict(enumerate(names)))
    assert (examples.labels, examples.notes) == ([1, 2, 0], [
        "test.csv numbers its classes differently from the model. Its rows were matched by class name."])


@pytest.mark.parametrize("first", [1, -1])
@pytest.mark.parametrize("names", [
    ("0", "1"), ("0.0", "1.0"), ("1", "0"), ("0.0", "1.0", "2.0"), ("2", "1", "0"), sorted(map(str, range(12))),
])
def test_names_that_do_not_count_from_0(tmp_path, names, first):
    """A model that calls its classes 0 and 1 does not mean the names in data that calls them 1 and 2. It was refused,
    because it "has no class called 2"."""
    rows = [(n, str(n + first)) for n in range(len(names))]
    examples = named(tmp_path, *rows, names=dict(enumerate(names)))
    assert (examples.labels, examples.class_names, examples.notes) == ([n for n, _ in rows], dict(rows), [])
    # False and True are names of their own.
    if first == 1:
        assert "1 is class 0 in test.csv and class 1 in the model, and the model has no class called 2." in refused(
            named, tmp_path, (0, "1"), (1, "2"), names={0: "False", 1: "True"})


@pytest.mark.parametrize("names, said", [
    (None, True), ({0: "0.0", 1: "1.0", 2: "2.0"}, True),
    ({0: "safe", 1: "leak", 2: "overflow"}, False),         # the results show what 1 and 2 were taken for
])
def test_a_file_without_the_label_0(tmp_path, names, said):
    """It may count its classes from 1, and names that are only numbers do not show it."""
    examples = Examples(table(tmp_path, [["f()", 1], ["g()", 2]]), num_labels=3, class_names=names)
    assert examples.labels == [1, 2]
    assert any("None of the 2 rows used from test.csv has the label 0" in note for note in examples.notes) is said


def test_a_file_with_the_label_0_for_another_class(tmp_path):
    """It has no row of class 0. That was taken for a file without the label 0, and the advice was to change all labels."""
    examples = named(tmp_path, (0, "1"), (1, "2"), names={0: "2", 1: "1", 2: "0"})
    assert (examples.labels, examples.notes) == ([1, 2], [
        "test.csv numbers its classes differently from the model. Its rows were matched by class name."])


def test_only_real_names_of_classes_are_shown(tmp_path):
    """Class 1 is not called 1.0. If the model has no other name for it, the file may have one."""
    assert named(tmp_path, (0, ""), (1, ""), names={0: "1.0", 1: "0.0"}).class_names == {}
    for names in ({0: "1.0", 1: "0.0"}, {0: "0", 1: "1"}):
        clones = named(tmp_path, (0, "not_clone"), (1, "clone"), names=names)
        assert (clones.labels, clones.class_names, clones.notes) == ([0, 1], CLONES, [])
    for said, shown in (("True", "False"), {0: "False", 1: "True"}), (("1", "0"), {}):
        turned = named(tmp_path, *enumerate(said), names={0: "1", 1: "0"})
        assert (turned.labels, turned.class_names) == ([1, 0], shown)
    assert "its class names (False, True)" in refused(named, tmp_path, (0, ""), (2, ""), names={0: "True", 1: "False"})
    assert "labels must be 0 or 1. " in refused(named, tmp_path, (0, ""), (2, ""), names={0: "1.0", 1: "0.0"})


def test_rows_keep_their_numbers_after_a_blank_row(tmp_path):
    """The numbers are those of a spreadsheet: a blank row counts, and a cell with line breaks is still one row."""
    path = tmp_path / "test.csv"
    text = 'code,label\nf(),0\n\n , \n"g(\n)",1\nh(),7\n,1\n'
    path.write_text(text)
    assert "\n  row 6: the label is 7" in refused(Examples, str(path), num_labels=2)
    path.write_text(text.replace("7", "1"))
    assert Examples(str(path), num_labels=2).blank_rows == [7]


# ---- a limited number of rows ------------------------------------------------

def test_a_limit_takes_a_fair_sample_and_always_the_same(tmp_path):
    """The first rows of a file that is sorted by label are all of one class. A perfect model then got F1 0."""
    path = table(tmp_path, [[f"f{n}()", int(n >= 500)] for n in range(1000)])
    some = Examples(path, limit=100)
    assert (len(some), some.available) == (100, 1000)
    assert 35 <= sum(some.labels) <= 65
    codes = [code for batch in some.batches(30) for code, in batch]
    assert codes == [code for batch in Examples(path, limit=100).batches(7) for code, in batch]
    assert [int(int(c[1:-2]) >= 500) for c in codes] == some.labels, "each code keeps its own label"


def test_a_limit_above_the_number_of_rows_uses_them_all(tmp_path):
    path = table(tmp_path, [["f()", 0], ["g()", 1], ["h()", 0]])
    for limit in (0, 3, 50):
        examples = Examples(path, limit)
        assert (examples.labels, examples.available) == ([0, 1, 0], 3)


def test_only_rows_that_are_used_have_to_be_right(tmp_path):
    path = table(tmp_path, [["f()", 0 if n % 2 else "?"] for n in range(40)])
    assert "20 rows" in refused(Examples, path)
    used = refused(Examples, path, 10)
    assert "cannot be scored" in used and "20 rows" not in used


# ---- names instead of files --------------------------------------------------

def test_the_samples_come_along():
    for name in ("bigclonebench", "clcdsa", "gptclonebench"):
        examples = Examples(f"bundled://{name}")
        assert examples.hub_versions == {}
        assert (examples.kind, len(examples), sum(examples.labels)) == ("pair", 200, 100)
    assert "bigclonebench, clcdsa, gptclonebench" in refused(Examples, "bundled://devign")


def test_the_samples_pair_the_right_code():
    """In the one of GPTCloneBench, the rows labelled as clones had nothing to do with each other, and the others were
    almost the same twice. So the better a detector was, the worse was its score."""
    def alike(a: str, b: str) -> float:
        return difflib.SequenceMatcher(None, *(re.findall(r"\w+|[^\w\s]", code) for code in (a, b)), autojunk=False).ratio()

    for name in ("bigclonebench", "clcdsa", "gptclonebench"):
        with open(Examples(f"bundled://{name}").path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        pairs = {label: [(row["code1"], row["code2"]) for row in rows if row["label"] == label] for label in "01"}
        pairs["strangers"] = [(a, b) for (a, _), (_, b) in zip(pairs["1"], pairs["1"][1:])]
        typical = {what: statistics.median(alike(*pair) for pair in some) for what, some in pairs.items()}
        assert typical["1"] > 1.1 * max(typical["0"], typical["strangers"]), (name, typical)
    assert not any("\n\n\n" in code for some in pairs.values() for pair in some for code in pair), "two functions in one cell"


def test_the_samples_know_what_their_labels_mean(tmp_path):
    """A detector that numbers its classes the other way round was scored upside down."""
    plain = Examples("bundled://clcdsa", num_labels=2, class_names=CLONES)
    # The web server gives jobs a link to the file, with a name of its own.
    (tmp_path / "clcdsa.csv").symlink_to(plain.path)
    for source in ("bundled://clcdsa", str(tmp_path / "clcdsa.csv")):
        turned = Examples(source, num_labels=2, class_names={0: "clone", 1: "not_clone"})
        assert turned.labels == [1 - label for label in plain.labels]
        assert "numbers its classes differently" in turned.notes[0] and not plain.notes
        assert "the model has no class called not_clone." in refused(
            Examples, source, num_labels=3, class_names={0: "clone", 1: "type 3", 2: "type 4"})
    # Whoever runs a server can offer samples of their own.
    index(tmp_path, "test.csv", ["clone", "not_clone"])
    path = table(tmp_path, [["f()", 0], ["g()", 1]])
    assert Examples(path, num_labels=2, class_names=CLONES).labels == [1, 0]


def index(folder, file, classes, **more):
    """An index.json like the one next to the samples."""
    entry = {"name": "mine", "file": file, "classes": classes}
    (folder / "index.json").write_text(json.dumps({**more, "benchmarks": [entry, {}]}))


@pytest.mark.parametrize("write", [
    lambda folder: (folder / "index.json").write_text("[]"),
    lambda folder: (folder / "index.json").write_text("{"),
    lambda folder: (folder / "index.json").write_text("[" * 100_000),
    lambda folder: (folder / "index.json").mkdir(),
    lambda folder: index(folder, "other.csv", ["clone", "not_clone"]),
    lambda folder: index(folder, "test.csv", 2),
    # Reading a large file to its end only to find that it is about something else could take all memory.
    lambda folder: index(folder, "test.csv", ["clone", "not_clone"], more="x" * 10 ** 6),
], ids=["a list", "damaged", "nested", "a folder", "other files", "a number of classes", "large"])
def test_an_index_of_something_else_does_no_harm(tmp_path, write):
    """It can lie next to any file that people test with."""
    write(tmp_path)
    path = table(tmp_path, [["f()", 0], ["g()", 1]])
    assert Examples(path, num_labels=2, class_names=CLONES).labels == [0, 1]


@pytest.mark.parametrize("ref", ["dataset://3f2a", "server-dataset://test", "job://3f2a/merged"])
def test_names_that_only_a_server_knows(ref):
    assert "only works there" in refused(Examples, ref)


@pytest.mark.parametrize("ref, words", [
    ("https://example.org/a.csv", ["https://example.org/a.csv is not test data that MergeSE can open", "a CSV file"]),
    ("hf://datasets/org/x", ["is not test data that MergeSE can open", "hf-dataset://owner/name"]),
    ("no/such.csv", ["Could not read no/such.csv", "No such file"]),
    ("org/x", ["Could not read org/x", "To read the dataset org/x on Hugging Face, write hf-dataset://org/x."]),
])
def test_names_that_stand_for_no_test_data(ref, words):
    message = refused(Examples, ref)
    assert "MergeSE server" not in message
    for word in words:
        assert word in message


# ---- addresses of pages on Hugging Face ---------------------------------------

@pytest.mark.parametrize("address, name", [
    ("https://huggingface.co/org/x", "org/x"),
    ("http://www.hf.co/org/x/", "org/x"),
    (" HTTPS://HuggingFace.co/org/x?library=transformers#split=train ", "org/x"),
    ("https://huggingface.co/org/x/tree/main", "org/x"),
    ("https://huggingface.co/org/x/blob/main/config.json?download=true", "org/x"),      # a file of the model itself
    ("https://huggingface.co/org/x/discussions/3", "org/x"),
    ("https://huggingface.co/bert-base-uncased", "bert-base-uncased"),      # the oldest models have no owner
    ("https://huggingface.co/gpt2/tree/main", "gpt2"),
    ("https://huggingface.co/datasets/org/x", "hf-dataset://org/x"),
    ("https://hf.co/datasets/org/x/tree/main?a=b#usage", "hf-dataset://org/x"),
    ("https://huggingface.co/datasets/org/x/viewer/", "hf-dataset://org/x"),
    ("https://huggingface.co/datasets/org/x/viewer/default/test?row=7", "hf-dataset://org/x"),
    # The viewer shows one split of one version, and options can follow any name. Neither may get lost.
    ("https://huggingface.co/datasets/org/x/viewer/java/train", "hf-dataset://org/x#config=java#split=train"),
    ("https://huggingface.co/datasets/org/x/viewer/a%20b", "hf-dataset://org/x#config=a b"),
    ("https://huggingface.co/datasets/org/x#split=dev#columns=a,b", "hf-dataset://org/x#split=dev#columns=a,b"),
])
def test_addresses_of_models_and_datasets(address, name):
    assert from_address(address) == name == from_address(name)
    if name.startswith("hf-dataset://"):
        HubDataset.parse(name)


@pytest.mark.parametrize("ref", [
    "org/x", "./org/x", " org/x ", "", "server://x", "hf-dataset://org/x#split=train", "hf://org/x",
    "huggingface.co/org/x", "https://example.org/org/x", "https://huggingface.co.example.org/org/x",
    "https://example.org/https://huggingface.co/org/x",
])
def test_everything_else_is_no_address_of_hugging_face(ref):
    assert from_address(ref) == ref


@pytest.mark.parametrize("page, words", [
    *((page, ["cannot tell which model or dataset", "copy its address"]) for page in (
        "", "/", "/org", "/models?search=clone", "/datasets", "/datasets/squad",
        "/datasets/squad/viewer/plain_text/train", "/spaces/org/x", "/collections/org/x-1", "/papers/2002.08155",
        "/docs/transformers", "/org/x%20y")),
    ("/org/x/tree/v1.0", ["version v1.0 of org/x", "only reads the version main",
                          "`hf download org/x --revision v1.0 --local-dir <folder>`, and use the folder."]),
    ("/org/x/blob/refs%2Fpr%2F1/config.json", ["version refs/pr/1 of org/x"]),
    ("/org/x/commit/0a1b2c", ["version 0a1b2c of org/x"]),
    ("/gpt2/resolve/v1/config.json", ["version v1 of gpt2"]),
    ("/org/x/edit/v1/config.json", ["version v1 of org/x"]),
    ("/datasets/org/x/tree/v1", ["version v1 of org/x", "CSV file"]),
    # These stood for the model that is in no folder, or for the split test. That is something else.
    ("/org/x/tree/main/checkpoint-500", [
        "about the folder checkpoint-500 of org/x", "does not read models from folders on Hugging Face",
        "`hf download org/x --revision main --include 'checkpoint-500/*' --local-dir <folder>`, and use "
        "<folder>/checkpoint-500."]),
    ("/org/x/tree/v1/checkpoint-500", ["the folder checkpoint-500 of org/x",
                                       "--revision v1 --include 'checkpoint-500/*'"]),
    ("/org/x/blob/main/tree/v1/config.json?download=true", ["the folder tree/v1 of org/x"]),
    ("/org/x/commits/main/checkpoint-500", ["the folder checkpoint-500 of org/x"]),
    ("/gpt2/tree/main/a%20b", ["the folder a b of gpt2", "--include 'a b/*'"]),
    ("/datasets/org/x/blob/main/train.csv", [
        "about train.csv in org/x", "only reads whole splits", "hf-dataset://org/x#split=train", "CSV file"]),
    ("/datasets/org/x/tree/main/data/java", ["about data/java in org/x"]),
])
def test_addresses_that_name_nothing_to_use(page, words):
    message = refused(from_address, f"https://huggingface.co{page}")
    for word in words:
        assert word in message


# ---- datasets on the Hub -----------------------------------------------------

def test_names_and_options_of_datasets():
    parse = HubDataset.parse
    assert parse("hf-dataset://org/x") == HubDataset("org/x", "test")
    assert parse("hf-dataset://org/x#split=train#columns=a, b,label#config=java") == \
        HubDataset("org/x", "train", ("a", "b", "label"), "java")
    for bad in ("", "x", "csv", "/etc/passwd", "../x/y", "org/x/y", "org/..", "--help", "org/x#split=", "org/x#split=a b",
                "org/x#split=train[:5]", "org/x#columns=a", "org/x#columns=a,,b", "org/x#columns=a,b,c,d",
                "org/x#data_files=/etc/passwd", "org/x#config=../x", "org/x#nonsense"):
        assert " " in refused(parse, f"hf-dataset://{bad}")


class Rows:
    """A split of a dataset that is read row by row, and counts how many were. `names` are those of its classes, and
    `declared` its columns, whether the rows have them or not."""

    def __init__(self, rows, dtype="string", names=None, declared=None):
        self.rows, self.read = rows, 0
        self.column_names = declared or list(rows[0])
        self.features = {c: types.SimpleNamespace(dtype=dtype) for c in self.column_names}
        if names:
            self.features["label"] = types.SimpleNamespace(dtype="int64", names=names)
        self.num_shards = 1         # the number of its files

    def shard(self, num_shards, index):
        return self

    def select_columns(self, names):
        for row in self.rows:
            self.read += 1
            yield {n: row[n] for n in names}


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """hub({"test": Rows(...)}) puts one dataset on a stand-in for the Hub. An exception instead is raised."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)      # whatever this computer is set to
    version = metadata.version
    monkeypatch.setattr(metadata, "version", lambda package: "4.0.0" if package == "datasets" else version(package))

    def install(splits, name="parquet"):
        def load_dataset_builder(path, name=None, **options):
            asked.append((path, name, options))
            if isinstance(splits, Exception):
                raise splits
            return types.SimpleNamespace(name=kind, hash="d" * 40, as_streaming_dataset=lambda: splits)
        kind, asked = name, []
        module = types.ModuleType("datasets")
        module.load_dataset_builder = load_dataset_builder
        module.data_files = types.SimpleNamespace(resolve_pattern=None, config=types.SimpleNamespace(HF_ENDPOINT=""))
        monkeypatch.setitem(sys.modules, "datasets", module)
        return asked
    return install


DEVIGN = [{"id": n, "func": f"f{n}()", "target": n % 2 == 1} for n in range(5000)]


def test_a_dataset_is_read_like_a_file(hub):
    rows = Rows(DEVIGN)
    asked = hub({"test": rows})
    steps = []
    examples = Examples("hf-dataset://org/devign#config=c", limit=450, progress=lambda done, total: steps.append((done, total)))
    assert (examples.kind, len(examples), examples.available, examples.notes) == ("single", 450, 5000, [])
    assert examples.path.name == "devign.csv" and examples.hub_versions == {"hf-dataset://org/devign": "d" * 40}
    assert steps == [(n, 5000) for n in range(200, 5001, 200)]
    assert asked == [("org/devign", "c", {"revision": None, "token": None})], "no program that comes with a dataset may run"
    folder = examples.path.parent
    del examples
    assert not folder.exists(), "the rows are deleted when nobody needs them any more"


def test_without_a_limit_all_rows_are_read(hub):
    hub({"test": Rows(DEVIGN * 3)})
    examples = Examples("hf-dataset://org/devign")
    assert len(examples) == 15_000 and not examples.notes


def test_a_few_rows_of_a_dataset_are_a_random_sample(hub, tmp_path):
    """They were the first ones. In a dataset that is sorted by label, that is a single class."""
    rows = Rows([{"id": n, "func": f"f{n}()", "target": n >= 2500} for n in range(5000)])
    hub({"test": rows})
    examples = Examples("hf-dataset://org/sorted", limit=400)
    assert 150 < sum(examples.labels) < 250 and not examples.notes and not examples.first_rows_only
    # The same rows are picked from the same data in a file.
    file = tmp_path / "sorted.csv"
    file.write_text("code,label\n" + "".join(f"f{n}(),{int(n >= 2500)}\n" for n in range(5000)))
    assert list(examples.batches(400)) == list(Examples(str(file), limit=400).batches(400))


@pytest.mark.parametrize("limit, read, words", [(400, 5000, "Only the first 5,000 rows of org/large were read, and 400 of them were picked at random."),
                                                (1, 5000, "Only the first 5,000 rows of org/large were read, and 1 of them was picked at random."),
                                                (7000, 7000, "Only the first 7,000 rows of org/large were read.")])
def test_a_large_dataset_is_not_read_to_its_end_for_a_few_rows(hub, limit, read, words):
    rows = Rows([{"id": n, "func": f"f{n}()", "target": n % 2} for n in range(20_000)])
    hub({"test": rows})
    examples = Examples("hf-dataset://org/large", limit=limit)
    assert len(examples) == limit and examples.available == read and rows.read <= read + 1 and examples.first_rows_only
    assert examples.notes == [f"{words} Without a limit, all rows are used."]


def test_rows_that_are_left_out_do_not_hide_that_two_datasets_are_one(hub, tmp_path):
    """With a limit, fewer than 5,000 rows were left, and the mark of the data was another one. So a layer swap was tested
    on the data that chose its layers, and nobody was told."""
    rows = [{"code": f"f{n}()" * (n % 5 > 0), "label": n % 2 if n % 7 else None} for n in range(7000)]
    hub({"test": Rows(rows)})
    marks = [Examples("hf-dataset://org/data", limit=limit).sha256 for limit in (60, 6000, 0)]
    # Somebody downloads the data and leaves out the rows without a label, because MergeSE refuses them in a file.
    marks.append(Examples(table(tmp_path, [row.values() for row in rows if row["label"] is not None])).sha256)
    assert len(set(marks)) == 1


def test_the_first_rows_have_no_label(hub):
    """That says nothing about the rest of the split."""
    hub({"test": Rows([{"code": "x", "label": None}] * 5001)})
    message = refused(Examples, "hf-dataset://org/large", limit=10)
    assert "None of the first 5,000 rows of the split test of org/large has both code and a label." in message


def test_rows_without_code_or_label_are_left_out(hub):
    hub({"test": Rows([{"code": "x", "label": 1}, {"code": None, "label": 1}, {"code": " ", "label": 0}, {"code": "y", "label": None},
                       {"code": "y", "label": " "}, {"code": "y", "label": float("nan")}, {"code": "z\0", "label": "0"}])})
    examples = Examples("hf-dataset://org/data")
    assert examples.labels == [1, 0] and list(examples.batches(5)) == [[("x",), ("z",)]]
    assert examples.notes == ["5 of 7 rows of org/data were left out: they have no code or no label."]


def test_messages_about_a_dataset_name_its_own_column_and_rows(hub):
    """They were about a column label_name, which it does not have, and rows without a label did not count."""
    rows = [("x", None, ""), ("x", 0, "clone"), (" ", 0, "clone"), ("x", 1, "not_clone"), ("x", 0, "clnoe")]
    hub({"test": Rows([dict(zip(("text", "label", "Label_Text"), row)) for row in rows])})
    message = refused(Examples, "hf-dataset://org/data#columns=text,label", num_labels=2, class_names=CLONES)
    assert 'the label 0 in its column Label_Text: "clone" (row 3) and "clnoe" (row 6).' in message
    assert 'row 5: the label is 1' in refused(Examples, "hf-dataset://org/data#columns=text,label", num_labels=1)


@pytest.mark.parametrize("written", [int, float, str])
def test_minus_one_can_be_a_class_of_a_dataset(hub, written):
    """As in data about the sentiment of code reviews. All rows of this class were left out, because they "have no label"."""
    hub({"test": Rows([{"code": "x", "label": written(n)} for n in (-1, 0, 1, -1)])})
    examples = Examples("hf-dataset://org/reviews", num_labels=3, class_names={0: "-1", 1: "0", 2: "1"})
    assert examples.labels == [0, 1, 2, 0] and "left out" not in " ".join(examples.notes)
    # To another model, it is a label that means nothing, as in a file.
    message = refused(Examples, "hf-dataset://org/reviews", num_labels=2)
    assert "reviews.csv has 2 rows that cannot be scored" in message and "another split" in message
    # A row of this class can be left out for another reason. That does not turn the class into "no label".
    hub({"test": Rows([{"code": code, "label": written(-1)} for code in ("x", "")])})
    examples = Examples("hf-dataset://org/reviews", num_labels=3, class_names={0: "-1", 1: "0", 2: "1"})
    assert examples.notes[0] == "1 of 2 rows of org/reviews was left out: it has no code or no label."


NO_YES = {"class_label": {"names": {"0": "no", "1": "yes"}}}


def test_minus_one_means_no_label_where_a_dataset_declares_its_classes(files_on_hub):
    """The library `datasets` says so for the type ClassLabel, and test splits often have nothing else there."""
    files_on_hub({"train.csv": b"code,label\nx,1\ny,-1\nz,0\n,1\n", "validation.csv": b"code,label\nx,-1\n",
                  "test.csv": b"code,label\nx,-1\ny,-1\n"}, ["code", ("label", NO_YES)])
    examples = Examples("hf-dataset://org/data#split=train")
    assert examples.path.read_text() == "code,label,label_name\nx,1,yes\n\nz,0,no\n\n"
    assert examples.notes == ["2 of 4 rows of org/data were left out: they have no code or no label. "
                              'The label -1 means "no label" in this dataset.']
    assert refused(Examples, "hf-dataset://org/data") == (
        'No row in the split test of org/data has both code and a label. The label -1 means "no label" in this dataset. '
        "These splits do: train. Choose one with #split=train.")


def test_a_dataset_that_names_its_classes(hub, tmp_path):
    """The names were thrown away. A model that numbers the same classes in another order then got a wrong score."""
    rows = [{"code": "x", "label": 1}, {"code": "y", "label": 0}, {"code": "z", "label": -1}]
    hub({"test": Rows(rows, names=["clone", "not_clone"])})
    examples = Examples("hf-dataset://org/data", num_labels=2, class_names=CLONES)
    assert examples.labels == [0, 1] and "numbers its classes differently" in " ".join(examples.notes)
    # The web server keeps this file for later jobs, so the names have to be in it.
    assert examples.path.read_text() == "code,label,label_name\nx,1,not_clone\ny,0,clone\n\n"
    hub({"test": Rows(rows, names=["0", "1"])})
    assert Examples("hf-dataset://org/data").path.read_text() == "code,label\nx,1\ny,0\n\n"


def test_a_dataset_with_the_names_in_a_column(hub):
    hub({"test": Rows([{"func": "x", "target": 0, "Label_Text": "clone"},
                       {"func": "y", "target": 1, "Label_Text": None}])})
    examples = Examples("hf-dataset://org/data", num_labels=2, class_names=CLONES)
    assert examples.path.read_text() == "code,label,Label_Text\nx,0,clone\ny,1,\n" and examples.labels == [1, 0]
    # It belongs to label or target, not to any column that somebody chooses.
    hub({"test": Rows([{"code": "x", "cwe": 0, "label_text": "clone"}])})
    assert Examples("hf-dataset://org/data#columns=code,cwe").path.read_text() == "code,label\nx,0\n"


def test_words_as_labels_of_a_dataset(hub):
    """They were refused, with the advice to use another column, although a file with the same rows was fine."""
    hub({"test": Rows([{"diff": "x", "type": "fix\r"}, {"diff": "y", "type": "Feat"}, {"diff": "z", "type": ""}])})
    examples = Examples("hf-dataset://org/data#columns=diff,type", num_labels=2, class_names={0: "feat", 1: "fix"})
    assert examples.labels == [1, 0] and examples.path.read_text() == "code,label\nx,fix\ny,Feat\n\n"
    assert examples.notes == ["1 of 3 rows of org/data was left out: it has no code or no label."]
    message = refused(Examples, "hf-dataset://org/data#columns=diff,type", num_labels=2)
    assert 'row 2: the label "fix" is not a class number' in message


@pytest.fixture
def files_on_hub(monkeypatch, tmp_path):
    """files_on_hub({"test.csv": b"code,label\nx,1\n"}) has the real library read these files as a dataset on the Hub.
    `declared` are the columns that the dataset says it has, or pairs of a column and its type."""
    datasets = pytest.importorskip("datasets")
    load = datasets.load_dataset_builder
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", False)
    monkeypatch.setattr(mergese_data, "_only_files_of", lambda name: contextlib.nullcontext())
    monkeypatch.setattr(datasets, "load_dataset_builder",
                        lambda path, name=None, **options: load("files", name, cache_dir="cache"))

    def install(files, declared=()):
        (tmp_path / "files").mkdir()
        for name, content in files.items():
            (tmp_path / "files" / name).write_bytes(content)
        if declared:
            columns = [name if isinstance(name, tuple) else (name, "string") for name in declared]
            about = {"dataset_info": {"features": [{"name": name, "dtype": dtype} for name, dtype in columns]}}
            (tmp_path / "files" / "README.md").write_text(f"---\n{json.dumps(about)}\n---\n")
    return install


@pytest.mark.parametrize("declared", [["message", "kind"], []], ids=["declared", "not declared"])
def test_the_files_of_a_split_can_have_different_columns(files_on_hub, declared):
    """Code and labels are in two files here, and a third one has both. Each split was refused, with the advice to use
    another one."""
    files_on_hub({"train_code.csv": b"message\na\nb\n", "train_labels.csv": b"kind\n1\n0\n",
                  "train_whole.csv": b"message,kind,notes\na,1,\nb,0,x\nc,,\n",
                  "test_code.csv": b"message\nx\n", "test_labels.csv": b"kind\n1\n"}, declared)
    ref = "hf-dataset://org/data#columns=message,kind"
    examples = Examples(f"{ref}#split=train")
    assert examples.labels == [1, 0]
    assert examples.notes == ["5 of 7 rows of org/data were left out: they have no code or no label."]
    assert refused(Examples, ref) == ("No row in the split test of org/data has both code and a label. "
                                      "These splits do: train. Choose one with #split=train.")


def test_a_subset_that_does_not_exist(files_on_hub, tmp_path):
    """The message said that the dataset has several subsets, also if there is only one, and nothing about the wrong name."""
    files_on_hub({"test.csv": b"code,label\nx,1\n"})
    assert Examples("hf-dataset://org/data#config=default").labels == [1]
    assert refused(Examples, "hf-dataset://org/data#config=java") == (
        "org/data has no subset called java. It has only one, called default.")
    configs = [{"config_name": name, "data_files": "test.csv"} for name in ("go", "php")]
    (tmp_path / "files" / "README.md").write_text(f"---\n{json.dumps({'configs': configs})}\n---\n")
    assert refused(Examples, "hf-dataset://org/data#config=java") == (
        "org/data has no subset called java. Its subsets are: go, php.")
    assert refused(Examples, "hf-dataset://org/data") == (
        "org/data has several subsets. Add #config= and one of: go, php.")


def test_a_split_of_many_files_is_refused_after_the_first_ones(files_on_hub):
    """A look into each of a thousand files on the Hub takes minutes."""
    files_on_hub({**{f"{split}_{n:02}.csv": b"code\nx\n" for split in ("test", "train") for n in range(12)},
                  "train_01.csv": b"code,label\ny,1\n"}, ["code", "label"])
    assert refused(Examples, "hf-dataset://org/data") == (
        "None of the first 10 files of the split test of org/data has all of the columns code, label. "
        "These splits do: train. Choose one with #split=train.")
    examples = Examples("hf-dataset://org/data#split=train")
    assert examples.labels == [1]
    assert examples.notes == ["11 of 12 rows of org/data were left out: they have no code or no label."]


def test_rows_without_any_label_do_not_use_up_a_limit(files_on_hub, monkeypatch):
    """Only the first rows of a split are read then, and the first file has none that can be used."""
    monkeypatch.setattr(mergese_data, "SAMPLED_FROM", 4)
    files_on_hub({"test_code.csv": b"code\n" + b"x\n" * 9, "test_whole.csv": b"code,label\na,1\nb,0\nc,1\n"})
    assert Examples("hf-dataset://org/data", limit=3).labels == [1, 0, 1]


@pytest.mark.parametrize("declared", [["code", "label", "label_name"], []], ids=["declared", "not declared"])
def test_only_some_of_the_files_name_the_classes(files_on_hub, declared):
    files_on_hub({"test_1.csv": b"code,label,label_name\nx,1,clone\n", "test_2.csv": b"code,label\ny,0\n",
                  "train.csv": b"code,label\nz,1\n"}, declared)
    assert Examples("hf-dataset://org/data").path.read_text() == "code,label,label_name\nx,1,clone\ny,0,\n"
    assert Examples("hf-dataset://org/data#split=train", num_labels=2, class_names=CLONES).labels == [1]


@pytest.mark.parametrize("row, declared", [
    ({"code": "x", "label": 1}, []), ({"code": "x", "label": 1, "label_name": "clone"}, []),
    ({"code": "x", "label": "1"}, ["code", "label"])], ids=["plain", "with names", "declared"])
def test_files_that_cannot_be_read_together(files_on_hub, row, declared):
    """`datasets` gives up on a file that has a column more than the first one, or than the dataset says. That looked
    like a defect of MergeSE."""
    from pyarrow import Table, parquet
    files = {"train.parquet": io.BytesIO(), "test.parquet": io.BytesIO()}
    for file, more in zip(files.values(), ({}, {"notes": "z"})):
        parquet.write_table(Table.from_pylist([{**row, **more}]), file)
    files_on_hub({name: file.getvalue() for name, file in files.items()}, declared)
    message = refused(Examples, "hf-dataset://org/data")
    assert "Not all rows of org/data have the same columns, or they have other ones than the dataset says" in message
    assert "CSV file" in message


@pytest.mark.parametrize("kind", ["csv", "jsonl", "parquet"])
def test_a_column_can_be_named_twice(files_on_hub, kind):
    """A clone detector has to find that a piece of code is a clone of itself. This only worked with CSV files. With the
    others, the message was that their rows did not have the same columns."""
    pandas = pytest.importorskip("pandas")
    write = {"csv": lambda rows: rows.to_csv(index=False).encode(),
             "jsonl": lambda rows: rows.to_json(orient="records", lines=True).encode(), "parquet": lambda rows: rows.to_parquet()}
    files_on_hub({f"{split}.{kind}": write[kind](pandas.DataFrame({"func": code, "target": [1, 1]}))
                  for split, code in {"train": ["f()", "g()"], "test": [" ", " "]}.items()})
    examples = Examples("hf-dataset://org/data#split=train#columns=func,func,target")
    assert list(examples.batches(2)) == [[("f()", "f()"), ("g()", "g()")]] and examples.labels == [1, 1]
    assert refused(Examples, "hf-dataset://org/data#columns=func,func,target").endswith("Choose one with #split=train.")


@pytest.mark.parametrize("declared", [["code", "label"], []], ids=["declared", "not declared"])
@pytest.mark.parametrize("name, content, words", [
    ("test.csv", 'code,label\n"// größe",1\n'.encode("latin-1"), "can't decode byte"),
    ("test.csv", b"code,label\n" + b"x,1\n" * 10_005 + b"y,0,1,2\n", "Expected 2 fields in line 10007, saw 4"),
    ("test.csv", b'code,label\nx,1\n"y,0\n', "EOF inside string"),
    ("test.jsonl", b'{"code": "x", "label": "1"}\n{"code": "y", "label": "0"\n', "JSON"),
], ids=["Latin-1", "a long row", "an open quote", "a broken line"])
def test_files_that_the_library_cannot_read(files_on_hub, name, content, words, declared):
    """The dataset is at fault. People saw a traceback, and were asked to report a defect of MergeSE."""
    files_on_hub({name: content}, declared)
    message = refused(Examples, "hf-dataset://org/data")
    assert message.startswith("org/data cannot be read. The library that reads it says: ") and words in message
    assert message.endswith(". Download it yourself and use its rows as a CSV file.") and "\n" not in message


@pytest.mark.parametrize("others", [{}, {"notes.docx": b"x"}], ids=["nothing else", "another file"])
def test_a_dataset_without_files_for_its_rows(files_on_hub, others):
    files_on_hub({"README.md": b"# My data\n", **others})
    assert refused(Examples, "hf-dataset://org/data").startswith(
        "org/data cannot be read: it does not offer its rows as plain data files.")


LABELLED, HIDDEN = {"code": "x", "label": 1}, {"code": "x"}


@pytest.mark.parametrize("splits, options, words", [
    ({"train": Rows([{"code": "x", "label": 1}]), "dev": None}, "", ["no split called test", "train, dev"]),
    # Test splits often come without their labels. The dataset may say that they have some, because the others do.
    ({"train": Rows([LABELLED]), "dev": Rows([LABELLED]), "test": Rows([HIDDEN], declared=["code", "label"])}, "",
     ["The split test of org/data has no column called label. These splits do: train, dev. "
      "Choose one with #split=train."]),
    ({"train": Rows([LABELLED]), "test": Rows([HIDDEN])}, "#columns=code,label",
     ["The split test of org/data has no column called label. These splits do: train."]),
    ({"train": Rows([LABELLED]), "test": Rows([HIDDEN])}, "",
     ["which columns of the split test of org/data", "Its columns are: code.", "or use another split: train."]),
    ({"test": Rows([HIDDEN], declared=["code", "label"])}, "",
     ["The split test of org/data has no column called label."]),
    ({"train": Rows([LABELLED]), "test": Rows([{**HIDDEN, "label": None}])}, "",
     ["No row in the split test of org/data has both code and a label. These splits do: train."]),
    # The advice has to lead to rows that can be used.
    ({"train": Rows([{**HIDDEN, "label": None}]), "test": Rows([{**HIDDEN, "label": None}])}, "",
     ["No row in the split test of org/data has both code and a label. Its splits are: train, test."]),
    ({"train": Rows([LABELLED]), "test": Rows([{"func": "x"}])}, "#columns=func,label",
     ["The split test of org/data has no column called label. Its columns are: func."]),
    ({"test": Rows([LABELLED, HIDDEN])}, "", ["Not all rows of org/data have the same columns", "CSV file"]),
    ({"test": Rows([{"text": "x", "y": 1}])}, "", ["Its columns are: text, y", "#columns="]),
    ({"test": Rows([{"code": "x", "Label": 0, "label": 1}])}, "", ["not clear which columns", "are: code, Label, label", "#columns="]),
    ({"test": Rows([{"code": "x", "label": 1}])}, "#columns=func,label", ["no column called func", "code, label"]),
    ({"test": Rows([{"code": "x", "label": 0.5}])}, "", ['holds "0.5"', "whole numbers"]),
    ({"test": Rows([{"code": "x", "label": float("-inf")}])}, "", ['holds "-inf"', "whole numbers"]),
    ({"test": Rows([{"code": "x", "label": [0, 3]}])}, "", ['holds "[0, 3]"', "one class"]),
    ({"test": Rows([{"code": 5, "label": 1}], "int64")}, "", ["code does not hold text"]),
    ({"test": Rows([{"code": "", "label": 1}])}, "", ["No row", "has both code and a label"]),
])
def test_datasets_that_cannot_be_used(hub, splits, options, words):
    hub(splits)
    message = refused(Examples, f"hf-dataset://org/data{options}")
    assert all(w in message for w in words), message


def test_other_ways_to_fail(hub, monkeypatch, tmp_path):
    ref = "hf-dataset://org/data"
    hub({"test": Rows(DEVIGN)}, name="webdataset")
    assert "CSV, JSON or Parquet" in refused(Examples, ref)

    pytest.importorskip("huggingface_hub")
    hub(ConnectionError("Max retries exceeded with url: https://..."))
    assert refused(Examples, ref) == "Hugging Face could not be reached. Try again in a few minutes."
    hub(ValueError("Config name is missing. Please pick one among the available configs: ['java', 'python']"))
    assert "#config= and one of: java, python" in refused(Examples, ref)
    hub(KeyError("surprise"))
    assert "The library that reads it says: 'surprise'. Download it" in refused(Examples, ref)
    hub(AssertionError())
    assert "The library that reads it says: AssertionError. Download it" in refused(Examples, ref)
    full = OSError(errno.ENOSPC, "No space left on device")
    hub(full)
    with pytest.raises(OSError) as error:       # the commands know what to say about the computer
        Examples(ref)
    assert error.value is full

    with monkeypatch.context() as patch:
        patch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
        patch.setenv("HF_HUB_OFFLINE", "1")
        assert refused(Examples, ref).startswith("org/data cannot be read from Hugging Face while HF_HUB_OFFLINE is set.")
    (tmp_path / "org" / "data").mkdir(parents=True)
    assert "There is a folder called org/data here" in refused(Examples, ref)


def no_version(package):
    raise metadata.PackageNotFoundError(package)


@pytest.mark.parametrize("version", [no_version, lambda package: "2.19.0", lambda package: "3.6.0"],
                         ids=["not installed", "2.19.0", "3.6.0"])
def test_reading_a_dataset_needs_a_new_version_of_the_library(hub, monkeypatch, version):
    """MergeSE 2.0.0 was content with 2.18. Such a version lacks what MergeSE uses now, and the dataset got the blame."""
    hub({"test": Rows(DEVIGN)})
    monkeypatch.setattr(metadata, "version", version)
    assert refused(Examples, "hf-dataset://org/data") == (
        "Reading datasets from Hugging Face needs version 4 or newer of the Python package datasets. "
        'Install it with: pip install "datasets>=4"')


def test_nobody_reads_the_output_any_more(hub):
    """As in `mergese evaluate ... | head`. It said that Hugging Face could not be reached."""
    def fail(done, total):
        raise BrokenPipeError
    hub({"test": Rows(DEVIGN)})
    with pytest.raises(BrokenPipeError):
        Examples("hf-dataset://org/data", limit=300, progress=fail)


@pytest.mark.parametrize("error", [KeyError, TypeError])
@pytest.mark.parametrize("where", ["_only_files_of", "_files", "HubDataset._select", "_cells"])
def test_a_mistake_in_mergese_is_not_blamed_on_the_dataset(hub, monkeypatch, where, error):
    """People would look for it in their data, and nobody would tell us."""
    def fail(*_, **__):
        raise error("surprise")
    hub({"test": Rows(DEVIGN)})
    monkeypatch.setattr(f"mergese_data.{where}", fail)
    with pytest.raises(error, match="surprise"):
        Examples("hf-dataset://org/data")


def test_a_dataset_cannot_point_at_other_files(monkeypatch):
    """Its README names the files that hold the rows. Only files of the dataset itself are opened."""
    data_files = pytest.importorskip("datasets").data_files
    monkeypatch.setattr(data_files, "resolve_pattern", lambda pattern, base_path, *more, **options: [f"{base_path}/{pattern}"])
    home = "hf://datasets/org/data@main"
    with mergese_data._only_files_of("org/data"):
        find = data_files.resolve_pattern
        assert find("data/test-*.parquet", home) == [f"{home}/data/test-*.parquet"]
        for pattern, base in (("/etc/passwd", home), ("../../other/x.csv", home), ("http://10.0.0.1/x.csv", home),
                              ("zip://x::/etc/a.zip", home), ("x.csv", "/srv/uploads"), ("x.csv", "hf://datasets/org/database@main")):
            assert "not part of it" in refused(find, pattern, base)
