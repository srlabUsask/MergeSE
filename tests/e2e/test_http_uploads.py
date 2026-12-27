"""Files as people really have them: zipped on a Mac, straight from a training run, half downloaded, in
the wrong format, or made to break in. Each is either usable afterwards or refused with a reason."""
from __future__ import annotations

import csv
import io
import json
import struct
import zipfile
from types import SimpleNamespace

import pytest

from . import contract, models
from .web import files_of, visitor, zip_of, zipped


@pytest.fixture(scope="class")
def web(serve):
    return visitor(serve(REQUIRE_AUTH=1, MAX_UNCOMPRESSED_BYTES=50_000_000))


def on_disk(web) -> set:
    """Everything the server keeps of the uploads, except its own bookkeeping."""
    return {str(p.relative_to(web.server.home)) for p in (web.server.home / "uploads").rglob("*") if p.is_file()}


# ---- models ------------------------------------------------------------------------------------------

def plain(tiny) -> dict:
    return files_of(tiny / "vuln_hf", "vuln_hf/")


def from_a_mac(tiny) -> dict:
    return {**plain(tiny), "__MACOSX/vuln_hf/._config.json": b"\0\5\x16\7\0\2\0\0Mac OS X",
            "__MACOSX/vuln_hf/._model.safetensors": b"\0\5\x16\7\0\2\0\0Mac OS X", "vuln_hf/.DS_Store": b"\0\0\0\1Bud1"}


def from_the_trainer(tiny) -> dict:
    """The output folder of the Transformers Trainer: the model, plus checkpoints and pickled leftovers."""
    model = plain(tiny)
    halfway = {name.replace("vuln_hf/", "vuln_hf/checkpoint-500/"): content for name, content in model.items()}
    pickles = {f"vuln_hf/{name}": b"\x80\x02}q\0." for name in (
        "training_args.bin", "checkpoint-500/training_args.bin", "checkpoint-500/optimizer.pt",
        "checkpoint-500/scheduler.pt", "checkpoint-500/rng_state.pth")}
    return {**halfway, **pickles, **model, "vuln_hf/checkpoint-500/trainer_state.json": b'{"epoch": 1.0}',
            "vuln_hf/runs/Dec24_10-00/events.out.tfevents.1": b"\0" * 64}


def sharded(tiny, tmp_path) -> dict:
    return files_of(models.as_shards(tiny / "vuln_hf", tmp_path / "shards"), "shards/")


def separate_head(tiny, tmp_path) -> dict:
    return files_of(models.with_safe_head(tiny / "clone_a", tmp_path / "clone_a"), "clone_a/")


GOOD_ZIPS = {
    "folder in a zip": lambda tiny, tmp: plain(tiny),
    "files without a folder": lambda tiny, tmp: files_of(tiny / "vuln_hf"),
    "three folders deep": lambda tiny, tmp: files_of(tiny / "vuln_hf", "thesis/models/final/"),
    "zipped on a Mac": lambda tiny, tmp: from_a_mac(tiny),
    "output of the Trainer": lambda tiny, tmp: from_the_trainer(tiny),
    "several weight files": sharded,
    "separate classifier": separate_head,
}


@pytest.fixture(scope="class")
def accepted(web, tiny, tmp_path_factory) -> dict:
    tmp = tmp_path_factory.mktemp("zips")
    return {name: web.upload("/api/uploads", {"My Model.zip": zip_of(make(tiny, tmp))})
            for name, make in GOOD_ZIPS.items()}


class TestModelUploads:
    @pytest.mark.parametrize("name", GOOD_ZIPS)
    def test_usual_ways_to_pack_a_model(self, accepted, name):
        data = accepted[name].ok()
        assert not contract.departures(data, contract.UPLOAD)
        assert (data["model"]["num_labels"], data["model"]["has_head"]) == (2, True), data["model"]
        assert "My Model" in data["label"], f"without a label, the file name should be shown, not {data['label']!r}"
        if name == "output of the Trainer":
            assert "training_args.bin" in str(data["ignored"]), "nobody is told that files were left out"

    def test_accepted_models_really_work(self, web, accepted):
        """All in one job, which reads the weights of each."""
        refs = [f"upload://{answer.json()['token']}" for answer in accepted.values() if answer.status < 300]
        assert len(refs) > 1
        web.finish(web.start("inspect", models=refs[:-1], base=refs[0]))

    def test_files_picked_one_by_one(self, web, tiny):
        """The page also lets people pick the files of a model instead of a zip."""
        data = web.upload("/api/uploads", files_of(tiny / "vuln_hf"), field="files", label="By hand").ok()
        assert (data["label"], data["model"]["has_head"]) == ("By hand", True)
        assert "model.safetensors" in str(data["files"])

    def test_zip_in_a_zip(self, web, tiny):
        answer = web.upload("/api/uploads", {"all.zip": zip_of({"vuln_hf.zip": zipped(tiny / "vuln_hf")})})
        if answer.status < 300:
            assert answer.json()["model"]["has_head"] is True
        else:
            answer.refused(400, about=["zip", "config.json"])

    def test_classifier_in_the_old_file_format(self, web, tiny):
        """classifier_head.bin is a pickle, which the server does not open. The visitor must hear about it,
        or later wonders why the model cannot classify."""
        answer = web.upload("/api/uploads", {"clone_a.zip": zipped(tiny / "clone_a")})
        if answer.status < 300:
            data = answer.json()
            assert data["model"]["has_head"] or "classifier_head.bin" in str(data["ignored"]), data
        else:
            answer.refused(400, about=["classifier_head.bin"])

    @pytest.mark.parametrize("damage, about", [  # one of these words has to be in the message
        ("half", ["model.safetensors", "incomplete", "damaged", "corrupt"]),
        ("pointer", ["model.safetensors", "damaged", "corrupt", "git lfs", "git-lfs"]),
        ("header", ["model.safetensors", "damaged", "corrupt"]),
        ("pickle", ["safetensors", "pickle", "pytorch_model.bin"]),
        ("no weights", ["weights", "safetensors"]),
        ("no config", ["config.json"]),
        ("config is not json", ["config.json"]),
    ])
    def test_model_that_cannot_work_is_refused_at_once(self, web, tiny, damage, about):
        files, weights = plain(tiny), "vuln_hf/model.safetensors"
        if damage == "half":
            files[weights] = files[weights][:len(files[weights]) // 2]
        elif damage == "pointer":                                    # cloned without git-lfs
            files[weights] = b"version https://git-lfs.github.com/spec/v1\noid sha256:4d7a\nsize 498600000\n"
        elif damage == "header":
            files[weights] = struct.pack("<Q", 2**60) + files[weights][8:]
        elif damage in ("pickle", "no weights"):
            content = files.pop(weights)
            if damage == "pickle":
                files["vuln_hf/pytorch_model.bin"] = content
        elif damage == "no config":
            del files["vuln_hf/config.json"]
        else:
            files["vuln_hf/config.json"] = b"<!doctype html>"
        before = on_disk(web)
        web.upload("/api/uploads", {"m.zip": zip_of(files)}).refused(400, about=about)
        assert on_disk(web) == before, "the refused upload was not removed from the disk"

    @pytest.mark.parametrize("kind, about", [
        ("empty zip", ["empty", "config.json", "no files"]), ("not a zip", ["zip"]), ("cut off", ["zip"]),
        ("password", ["password", "encrypted"]), ("unknown compression", ["compress", "zip"]),
        ("bomb", ["large", "big", "compress", "size", "limit"]), ("no file at all", ["file"])])
    def test_zip_that_cannot_be_used(self, web, tiny, kind, about):
        good = zip_of(plain(tiny))
        content = {
            "empty zip": lambda: zip_of({}), "not a zip": lambda: b"this is my model", "cut off": lambda: good[:len(good) // 2],
            "password": lambda: patched(good, flag=1), "unknown compression": lambda: patched(good, method=98),
            "bomb": lambda: zip_of({**plain(tiny), "vuln_hf/merges.txt": b"\0" * 60_000_000}), "no file at all": lambda: b""}[kind]()
        before = on_disk(web)
        files = {} if kind == "no file at all" else {"m.zip": content}
        web.upload("/api/uploads", files).refused(400, 413, about=about)
        assert on_disk(web) == before, "the refused upload was not removed from the disk"

    def test_large_file_that_does_not_belong_to_the_model(self, web, tiny):
        """Such a file is left out and reported. It must not be unpacked on the way."""
        data = web.upload("/api/uploads", {"m.zip": zip_of({**plain(tiny), "vuln_hf/zeros.txt": b"\0" * 60_000_000})}).ok()
        assert "zeros.txt" in str(data["ignored"])
        assert not [p for p in on_disk(web) if p.endswith("zeros.txt")]
        assert data["size"] < 60_000_000

    @pytest.mark.parametrize("trick", ["../../../evil.txt", "/evil.txt", "vuln_hf/../../../../evil.txt", "..\\..\\evil.txt", "link"])
    def test_zip_that_tries_to_break_out(self, web, tiny, trick):
        files = plain(tiny)
        if trick == "link":                                          # a "file" that points into the server
            link = zipfile.ZipInfo("vuln_hf/notes.txt")
            link.create_system, link.external_attr = 3, 0o120777 << 16
            files[link] = "/etc/passwd"
        else:
            files[trick] = b"evil"
        home, uploads = web.server.home, web.server.home / "uploads"
        answer = web.upload("/api/uploads", {"m.zip": zip_of(files)})
        outside = [p for root in (home, home.parent, web.server.code) for p in root.glob("**/evil*" if root == home else "evil*")
                   if uploads not in p.parents]
        assert not outside, f"the zip wrote {outside}"
        links = [p for p in uploads.rglob("*") if p.is_symlink()]
        assert not links, f"the server created a link to {[p.readlink() for p in links]}"
        if answer.status < 300:                                      # harmless, but then say what became of it
            told = f"{answer.json().get('files')} {answer.json().get('ignored')}"
            assert "evil" in told or "notes.txt" in told, answer
        else:
            answer.refused(400)

    def test_no_answer_contained_a_folder_of_the_server(self, web):
        assert not web.server.leaks, "answers that show server folders: " + json.dumps(web.server.leaks, indent=2)


def patched(content: bytes, flag: int = 0, method: int | None = None) -> bytes:
    """The zip with another flag (1: encrypted) or compression method on every entry."""
    data = bytearray(content)
    for signature, at_flag in ((b"PK\3\4", 6), (b"PK\1\2", 8)):
        start = data.find(signature)
        while start >= 0:
            data[start + at_flag] |= flag
            if method is not None:
                data[start + at_flag + 2] = method
            start = data.find(signature, start + 4)
    return bytes(data)


# ---- datasets ----------------------------------------------------------------------------------------

def in_csv(tiny, change=lambda rows: rows, delimiter=",", newline="\n") -> bytes:
    """tests' single.csv after a change to its rows (the first row is the header)."""
    texts, labels = models.rows_of(tiny / "single.csv")
    out = io.StringIO()
    csv.writer(out, delimiter=delimiter, lineterminator=newline).writerows(
        change([["code", "label"], *([code, str(label)] for code, label in zip(texts[0], labels))]))
    return out.getvalue().encode()


def _more_columns(rows):
    return [["id", "label", "project", "code"], *([str(i), label, "a, b", code] for i, (code, label) in enumerate(rows[1:]))]


def _line_breaks(rows):
    return [rows[0], *([code.replace(" ", "\n") + "\n", label] for code, label in rows[1:])]


def _one_huge_cell(rows):
    return [rows[0], [rows[1][0] + " alpha" * 30_000, rows[1][1]], *rows[2:]]


# name: (content, does the server have to accept it?)
CSV_FILES = {
    "saved by Excel": (lambda tiny: b"\xef\xbb\xbf" + in_csv(tiny, newline="\r\n"), True),
    "more columns in another order": (lambda tiny: in_csv(tiny, _more_columns), True),
    "functions with line breaks": (lambda tiny: in_csv(tiny, _line_breaks), True),
    "a 180,000 character function": (lambda tiny: in_csv(tiny, _one_huge_cell), True),
    "zipped on a Mac": (lambda tiny: zip_of({"rows/single.csv": in_csv(tiny), "__MACOSX/rows/._single.csv": b"\0\5\x16\7"}), True),
    "semicolons, as Excel writes in Europe": (lambda tiny: in_csv(tiny, delimiter=";"), False),
    "old encoding": (lambda tiny: in_csv(tiny) + "int größe,0\n".encode("latin-1"), False),
    "utf-16, as Windows tools write it": (lambda tiny: in_csv(tiny).decode().encode("utf-16"), False),
}


@pytest.fixture(scope="class")
def data(web, tiny):
    """Every file, uploaded, and an evaluation on each that was accepted."""
    model = web.add_model(tiny / "vuln_hf")
    run = SimpleNamespace(answers={}, jobs={})
    for name, (make, _) in CSV_FILES.items():
        content = make(tiny)
        run.answers[name] = answer = web.upload(
            "/api/datasets", {"rows.zip" if content[:2] == b"PK" else "rows.csv": content}, label=name)
        if answer.status < 300:
            ref = f"dataset://{answer.json()['token']}"
            run.jobs[name] = web.start("evaluate", model=model, dataset_ref=ref, task="vulnerability_detection", max_length=64)
    return run


class TestDatasetUploads:
    @pytest.mark.parametrize("name", CSV_FILES)
    def test_usual_ways_to_save_a_table(self, web, data, name):
        answer, (_, must_work) = data.answers[name], CSV_FILES[name]
        if answer.status >= 300 and not must_work:
            answer.refused(400, about=["comma", "utf-8", "utf8", "encoding", "separator", "column", "header"])
            return
        found = answer.ok()
        assert not contract.departures(found, contract.DATASET)
        extra = name == "old encoding"
        assert (found["rows"], found["kind"], found["label_counts"]) == (120 + extra, "single", {"0": 60 + extra, "1": 60})
        assert "code" in found["columns"] and "label" in found["columns"], found["columns"]
        web.finish(data.jobs[name])
        result = web.result(data.jobs[name])
        assert result["n_examples"] == 120 + extra and result["accuracy"] > 0.98, result

    @pytest.mark.parametrize("problem, about", [
        ("text labels", ["label"]), ("blank label", ["label"]), ("no label column", ["label"]),
        ("unknown columns", ["code", "column"]), ("only a header", ["row", "empty", "no data"]),
        ("empty file", ["empty", "column", "header"]), ("Excel workbook", ["csv", "excel"]), ("a photo", ["csv", "text", "utf-8"]),
        ("no file at all", ["file"])])
    def test_table_that_cannot_be_used(self, web, tiny, problem, about):
        good = in_csv(tiny)
        content = {
            "text labels": lambda: in_csv(tiny, lambda rows: [rows[0], *([c, {"0": "safe", "1": "vulnerable"}[y]] for c, y in rows[1:])]),
            "blank label": lambda: good + b"int alpha,\n",
            "no label column": lambda: in_csv(tiny, lambda rows: [row[:1] for row in rows]),
            "unknown columns": lambda: good.replace(b"code,label", b"source,label", 1),
            "only a header": lambda: b"code,label\n",
            "empty file": lambda: b"",
            "Excel workbook": lambda: zip_of({"[Content_Types].xml": b"<Types/>", "xl/workbook.xml": b"<workbook/>",
                                              "xl/worksheets/sheet1.xml": b"<worksheet/>"}),
            "a photo": lambda: b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + bytes(range(256)) * 20,
            "no file at all": lambda: None}[problem]()
        before = on_disk(web)
        name = "rows.xlsx" if problem == "Excel workbook" else "rows.csv"
        web.upload("/api/datasets", {} if content is None else {name: content}).refused(400, about=about)
        assert on_disk(web) == before, "the refused file was not removed from the disk"

    def test_no_answer_contained_a_folder_of_the_server(self, web):
        assert not web.server.leaks, "answers that show server folders: " + json.dumps(web.server.leaks, indent=2)
