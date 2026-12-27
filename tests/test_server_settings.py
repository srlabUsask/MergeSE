"""Settings: what wrong ones say, and how a job gets its limits."""
import errno
import fcntl
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_server_support import ROOT, finished, load_server, make_model, model_files, upload, zipped

pytest.importorskip("flask")


@pytest.mark.parametrize("name, value, words", [
    ("MERGESE_REQUIRE_AUTH", "maybe", "must be 1 or 0"),
    ("MERGESE_REQUIRE_AUTH", " ", "is empty"),         # an empty line in a file of settings opened the server
    ("MERGESE_MAX_CONCURRENT", "two", "must be a whole number, 1 or higher"),
    ("MERGESE_MAX_CONCURRENT", "0", "1 or higher"),
    ("MERGESE_UPLOAD_TTL_HOURS", "nan", "must be a number"),
    ("MERGESE_PORT", "87650", "must be a whole number from 0 to 65535"),
    ("MERGESE_TRUSTED_PROXIES", "everybody", "addresses or networks"),
    ("MERGESE_CORS_ORIGINS", "https://a.example,b.example", "contains 'b.example'"),
    ("MERGESE_CORS_ORIGINS", "http://a.example/path", "contains 'http://a.example/path'"),
    ("MERGESE_CORS_ORIGINS", "https://*.example.edu", "contains 'https://*.example.edu'"),      # let https://xexample.edu in
    ("MERGESE_CORS_ORIGINS", "http://[::1]:3000", "contains 'http://[::1]:3000'"),              # let http://1:3000 in
    ("MERGESE_LOGLEVEL", "loud", "must be debug, info"),
    ("MERGESE_ANON_DAILY_JOBS", "many", "must be a whole number"),
    ("MERGESE_ARTIFACTS", "/proc/nowhere", "cannot create /proc/nowhere"),
])
def test_wrong_settings_are_named(monkeypatch, tmp_path, name, value, words):
    with pytest.raises(ValueError) as e:
        load_server(monkeypatch, tmp_path, **{name: value})
    assert words in str(e.value) and (name in str(e.value) or "MERGESE_ARTIFACTS" in str(e.value))


def test_forms_of_settings(monkeypatch, tmp_path):
    for value, expected in (("1", True), ("true", True), ("Yes", True), ("0", False), ("false", False)):
        assert load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=value).config.REQUIRE_AUTH is expected
    # `MERGESE_X: ""` in a compose file means "not set".
    config = load_server(monkeypatch, tmp_path, MERGESE_MAX_CONCURRENT="", MERGESE_UPLOAD_TTL_HOURS="0.5").config
    assert config.MAX_CONCURRENT == 2 and config.UPLOAD_TTL_HOURS == 0.5


def test_settings_that_do_not_fit_together_are_reported(monkeypatch, tmp_path, caplog):
    load_server(monkeypatch, tmp_path, MERGESE_WORKERS=4, MERGESE_TURNSTILE_SECRET="x")
    assert "MERGESE_WORKERS is ignored" in caplog.text and "MERGESE_TURNSTILE_SITE_KEY" in caplog.text


@pytest.mark.parametrize("content, words", [
    (None, "cannot be read (No such file or directory)"), ('{"benchmarks": [{"name": "x"},]}', "is not valid JSON"),
    ("[]", "has no list called `benchmarks`"), ('{"benchmarks": {"x": "x.csv"}}', "has no list called `benchmarks`"),
], ids=["no file", "a comma too many", "no name", "no list"])
def test_a_folder_of_samples_needs_a_list(monkeypatch, tmp_path, content, words):
    """The server started without a word, and had no samples."""
    if content is not None:
        (tmp_path / "index.json").write_text(content)
    with pytest.raises(ValueError) as e:
        load_server(monkeypatch, tmp_path, MERGESE_BENCHMARKS=tmp_path)
    assert "MERGESE_BENCHMARKS" in str(e.value) and f"{tmp_path / 'index.json'} {words}" in str(e.value)


@pytest.mark.parametrize("entry, words", [
    ({"name": "x"}, "needs a name and a file"), ({"file": "good.csv"}, "needs a name and a file"),
    ({"name": "x", "file": "away.csv"}, "No such file or directory"), ({"name": "x", "file": "index.json"}, "not a CSV file"),
    ({"name": "x", "file": "no_label.csv"}, "has no column called label"), ("good.csv", "'str' object"),
], ids=lambda x: json.dumps(x) if isinstance(x, dict) else "")
def test_one_sample_that_cannot_be_used(monkeypatch, tmp_path, caplog, entry, words):
    """Everybody read "The server had a problem with this request" in place of the library."""
    (tmp_path / "no_label.csv").write_text("code\nx\n")
    (tmp_path / "good.csv").write_text("code,label\nx,1\n")
    (tmp_path / "index.json").write_text(json.dumps({"benchmarks": [entry, {"name": "good", "file": "good.csv", "language": None}]}))
    client = load_server(monkeypatch, tmp_path, MERGESE_BENCHMARKS=tmp_path).app.app.test_client()
    for _ in range(2):
        assert [d["name"] for d in client.get("/api/library").get_json()["datasets"]["bundled"]] == ["good"]
    [warning] = [r.getMessage() for r in caplog.records if "index.json" in r.getMessage()]
    assert json.dumps(entry) in warning and words in warning


def test_names_of_samples(monkeypatch, tmp_path, caplog):
    """A slash in the name ended every job with "The server had a problem". Of two samples with one name, both were offered,
    and jobs always used the first."""
    (tmp_path / "one.csv").write_text("code,label\nx,1\n")
    (tmp_path / "two.csv").write_text("code,label\nx,1\ny,0\n")
    make_model(tmp_path / "ckpts" / "a", num_labels=2)
    names = ["java/python", "ours", "../up", "ours", "clones.CSV"]
    (tmp_path / "index.json").write_text(json.dumps({"benchmarks": [
        {"name": name, "file": "one.csv" if names.index(name) == n else "two.csv"} for n, name in enumerate(names)]}))
    client = load_server(monkeypatch, tmp_path, MERGESE_BENCHMARKS=tmp_path, MERGESE_CHECKPOINTS=tmp_path / "ckpts").app.app.test_client()
    different = [*names[:3], names[4]]
    assert [d["name"] for d in client.get("/api/library").get_json()["datasets"]["bundled"]] == different
    assert "Another entry has this name" in caplog.text
    for name in different:
        job = client.post("/api/evaluate", json={"model": "server://a", "dataset_ref": f"bundled://{name}", "task": "vulnerability_detection"})
        job = finished(client, job.get_json()["job_id"])
        assert job["status"] == "done", job["error"]
        assert json.loads((tmp_path / "artifacts" / job["id"] / "call.json").read_text())["missing"] == []
    assert "--test-file ./clones.csv " in job["cli"] + " ", "as in the command that the page shows before"


@pytest.mark.parametrize("whose", ["ours", "ours, named by the operator", "the operator's"])
def test_whose_samples(monkeypatch, tmp_path, whose):
    """A command for the terminal, and that in a model card, said bundled://bigclonebench for a file that the operator had
    given this name. Elsewhere, it scored other rows, without a word."""
    ours = Path(__file__).parents[1] / "data" / "benchmarks"
    (tmp_path / "index.json").write_text(json.dumps({"benchmarks": [{"name": "bigclonebench", "file": "sub/clones.csv"}]}))
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "clones.csv").write_text("code1,code2,label\nx,y,1\nx,z,0\n")
    for name in "ab":
        make_model(tmp_path / "ckpts" / name, num_labels=2)
    folder = {"ours": "", "ours, named by the operator": f"{ours.parent}/../data/benchmarks"}.get(whose, tmp_path)
    client = load_server(monkeypatch, tmp_path, MERGESE_BENCHMARKS=folder, MERGESE_CHECKPOINTS=tmp_path / "ckpts").app.app.test_client()
    is_ours, sample = whose.startswith("ours"), "bundled://bigclonebench"
    assert {d["only_here"] for d in client.get("/api/library").get_json()["datasets"]["bundled"]} == {not is_ours}
    written = sample if is_ours else "./bigclonebench.csv"
    for kind, body in (("evaluate", {"model": "server://a", "dataset_ref": sample, "task": "clone_detection"}),
                       ("merge", {"models": ["server://a", "server://b"], "base": "server://a", "method": "architecture", "eval_data": sample})):
        job = finished(client, client.post(f"/api/{kind}", json=body).get_json()["job_id"])
        assert job["status"] == "done" and f" {written}" in job["cli"] and job["cli"].count("bigclonebench") == 1, job
        assert sample in job["params"].values(), "requests name it as before"
    made = tmp_path / "artifacts" / job["id"] / "merged"
    said = (made / "README.md").read_text(), json.loads((made / "merge_report.json").read_text())["parameters"]["eval_data"]
    assert [text.count(sample) for text in said] == ([1, 1] if is_ours else [0, 0])


@pytest.mark.parametrize("name", ["MERGESE_CHECKPOINTS", "MERGESE_DATASETS"])
def test_what_is_offered_to_all_must_not_hold_the_files_of_visitors(monkeypatch, tmp_path, name):
    """With MERGESE_DATASETS=/data and MERGESE_UPLOADS=/data/uploads, everybody was offered everybody's test data."""
    folders = {name: tmp_path / "data", "MERGESE_UPLOADS": tmp_path / "data" / "uploads"}
    folders[name].mkdir()
    with pytest.raises(ValueError, match=f"{name} is set to .*/data, which also holds the files of visitors"):
        load_server(monkeypatch, tmp_path, MERGESE_REQUIRE_AUTH=1, **folders)
    load_server(monkeypatch, tmp_path, **folders)       # without sign-in, everybody sees everything anyway


def test_where_files_go_if_there_is_no_source_code(monkeypatch, tmp_path):
    """After `pip install mergese`, the folder next to the program belongs to pip."""
    s = load_server(monkeypatch, tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "me"))
    monkeypatch.setattr(s.config, "ROOT", tmp_path / "site-packages")
    monkeypatch.setattr(s.config, "SOURCE_TREE", False)
    assert s.config._data_folder("uploads") == tmp_path / "me/.mergese/uploads"
    (tmp_path / "site-packages" / "uploads").mkdir(parents=True)        # filled by version 0.2
    assert s.config._data_folder("uploads") == tmp_path / "site-packages/uploads"


@pytest.mark.skipif(os.geteuid() == 0, reason="nothing is closed to root")
def test_folders_that_the_server_cannot_write_to(monkeypatch, tmp_path):
    (tmp_path / "closed").mkdir(mode=0o500)
    for place, words in ((tmp_path / "closed", "cannot write to"), (tmp_path / "closed" / "new", "cannot create")):
        with pytest.raises(Exception, match=f"MergeSE {words} {place}") as problem:
            load_server(monkeypatch, tmp_path, MERGESE_ARTIFACTS=place)
        assert type(problem.value).__name__ == "ConfigError" and "write access" in str(problem.value)


@pytest.mark.parametrize("name", ["MERGESE_ARTIFACTS", "HF_HOME", "HF_HUB_CACHE", "MERGESE_UPLOADS", "MERGESE_CHECKPOINTS",
                                  "MERGESE_DATASETS"])
def test_a_folder_whose_name_is_not_utf_8(monkeypatch, tmp_path, name):
    """The libraries for models cannot open anything there. Every job said that the model is damaged. Uploads and models of
    the server may be there, because each job sees them in its own folder."""
    folder = tmp_path / os.fsdecode(b"Mod\xe8les") / "x"
    try:
        folder.mkdir(parents=True)
    except OSError:
        pytest.skip("this system has no such names")
    if name in ("MERGESE_ARTIFACTS", "HF_HOME", "HF_HUB_CACHE"):
        with pytest.raises(ValueError) as e:
            load_server(monkeypatch, tmp_path, **{name: folder})
        assert f"Set {name} to another folder." in str(e.value) and "because Mod\\xe8les is not written in UTF-8" in str(e.value)
        return
    for model in "ab":
        make_model(tmp_path / "ckpts" / model)
        make_model(folder / model)
    client = load_server(monkeypatch, tmp_path, **{"MERGESE_CHECKPOINTS": tmp_path / "ckpts", name: folder}).app.app.test_client()
    model = upload(client, "/api/uploads", zipped(model_files()), "mine.zip").get_json()["ref"]
    job = finished(client, client.post("/api/inspect", json={"models": [model, "server://a"]}).get_json()["job_id"])
    assert job["status"] == "done", job
    assert json.loads((tmp_path / "artifacts" / job["id"] / "call.json").read_text())["missing"] == []


@pytest.mark.skipif(os.geteuid() == 0, reason="nothing is closed to root")
def test_a_folder_that_a_service_may_only_read(monkeypatch, tmp_path):
    """systemd lets a service read /home but not write there. More rights, which the message asked for, do not help."""
    there, new = tmp_path / "closed", tmp_path / "closed" / "new"
    there.mkdir(mode=0o500)
    statvfs, mkdir = os.statvfs, Path.mkdir

    def make(folder, *args, **options):
        if folder == new:
            raise OSError(errno.EROFS, "Read-only file system")
        mkdir(folder, *args, **options)
    monkeypatch.setattr(os, "statvfs", lambda path: SimpleNamespace(f_flag=os.ST_RDONLY) if path == there else statvfs(path))
    monkeypatch.setattr(Path, "mkdir", make)
    for folder in there, new:
        with pytest.raises(Exception, match="read-only here.* `sudo systemctl edit mergese`") as problem:
            load_server(monkeypatch, tmp_path, MERGESE_ARTIFACTS=folder)
        assert str(problem.value).endswith(f"ReadWritePaths={folder}")


def test_a_disk_without_locks(monkeypatch, tmp_path, caplog):
    """Some network disks have none. That is no reason not to start."""
    s = load_server(monkeypatch, tmp_path)

    def flock(*args):
        raise OSError(37, "No locks available")
    monkeypatch.setattr(s.jobs.fcntl, "flock", flock)
    assert s.jobs.claim_folders(wait=False) is None
    assert "does not support locks" in caplog.text and "only one server" in caplog.text


@pytest.mark.skipif(os.geteuid() == 0, reason="nothing is closed to root")
def test_a_model_cache_that_is_closed_is_reported(monkeypatch, tmp_path, caplog):
    """The first visitor who needs a model from Hugging Face should not be the one who finds out."""
    (tmp_path / "closed").mkdir(mode=0o500)
    load_server(monkeypatch, tmp_path, HF_HOME=tmp_path / "closed" / "hf")
    assert "cannot download anything from Hugging Face. Set HF_HOME" in caplog.text
    caplog.clear()
    load_server(monkeypatch, tmp_path, HF_HOME=tmp_path / "closed" / "hf", HF_HUB_OFFLINE=1)
    load_server(monkeypatch, tmp_path)
    assert "HF_HOME" not in caplog.text


# ---- CPUs --------------------------------------------------------------------

def _files(root, **files):
    for name, text in files.items():
        path = root / name.replace("__", "/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def test_quota_of_a_container(monkeypatch, tmp_path):
    """`docker run --cpus 3` on a machine with 64 CPUs. Counting the machine's CPUs gave each job 64 threads."""
    quota = load_server(monkeypatch, tmp_path).config._cgroup_cpus
    v2 = _files(tmp_path / "v2", proc__self__cgroup="0::/\n")
    (v2 / "sys/fs/cgroup").mkdir(parents=True)
    (v2 / "sys/fs/cgroup/cpu.max").write_text("300000 100000\n")
    assert quota(v2) == 3.0
    (v2 / "sys/fs/cgroup/cpu.max").write_text("max 100000\n")
    assert quota(v2) is None
    # systemd: the limit can be on the unit or on a slice above it. The lowest one counts.
    unit = _files(tmp_path / "unit", proc__self__cgroup="0::/system.slice/mergese.service\n")
    for folder, limit in (("system.slice/mergese.service", "max 100000"), ("system.slice", "150000 100000")):
        (unit / "sys/fs/cgroup" / folder).mkdir(parents=True, exist_ok=True)
        (unit / "sys/fs/cgroup" / folder / "cpu.max").write_text(limit)
    assert quota(unit) == 1.5
    v1 = _files(tmp_path / "v1", proc__self__cgroup="5:memory:/\n4:cpu,cpuacct:/\n")
    (v1 / "sys/fs/cgroup/cpu,cpuacct").mkdir(parents=True)
    (v1 / "sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us").write_text("250000\n")
    (v1 / "sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us").write_text("100000\n")
    assert quota(v1) == 2.5
    assert quota(tmp_path / "not linux") is None


def test_threads_and_cpu_time_of_a_job(monkeypatch, tmp_path):
    """The limit counts the seconds of all threads together. At 3600 it ended a job on 3 CPUs after 20 minutes."""
    config = load_server(monkeypatch, tmp_path, MERGESE_WORKER_THREADS="", MERGESE_MAX_CONCURRENT=2).config
    assert config.WORKER_THREADS == max(1, -(-config.CPUS // 2))
    assert config.WORKER_CPU_SEC >= config.WORKER_TIMEOUT_SEC * config.CPUS
    config = load_server(monkeypatch, tmp_path, MERGESE_WORKER_THREADS=200, MERGESE_WORKER_TIMEOUT_SEC=100).config
    assert config.WORKER_CPU_SEC == 20_000
    assert load_server(monkeypatch, tmp_path, MERGESE_WORKER_CPU_SEC=7).config.WORKER_CPU_SEC == 7


def test_limits_reach_the_process(monkeypatch, tmp_path):
    program = "import resource as r; print(*(r.getrlimit(k)[0] for k in (r.RLIMIT_CPU, r.RLIMIT_FSIZE, r.RLIMIT_CORE)))"
    s = load_server(monkeypatch, tmp_path, MERGESE_WORKER_CPU_SEC=77, MERGESE_WORKER_MAX_FILE_BYTES=12345)
    job = s.jobs.Job(id="0" * 12, kind="merge")
    job.folder.mkdir()
    process = s.worker._build_worker(job, [sys.executable, "-c", program])
    assert process.communicate()[0].split() == [b"77", b"12345", b"0"]


# ---- ways to start -----------------------------------------------------------

@pytest.mark.parametrize("command, own", [(["server/app.py"], None), (["-m", "server.app"], None),
                                          (["server/app.py"], "MERGESE_ARTIFACTS"), (["server/app.py"], "MERGESE_UPLOADS")])
def test_a_second_server_on_the_same_folders_does_not_start(monkeypatch, tmp_path, command, own):
    """Two of them would not know each other's jobs, and delete each other's files. If only the results had a place of
    their own, the second one started. Without sign-in, it showed everybody the uploads of all visitors."""
    load_server(monkeypatch, tmp_path)
    if own:
        monkeypatch.setenv(own, str(tmp_path / "own"))
    done = subprocess.run([sys.executable, *command], cwd=ROOT, capture_output=True, text=True, timeout=20)
    shared = os.environ["MERGESE_UPLOADS" if own == "MERGESE_ARTIFACTS" else "MERGESE_ARTIFACTS"]
    assert done.returncode == 1, done.stderr
    assert done.stderr.startswith(f"Error: Another MergeSE server is using {shared}. Stop it first, or set "), done.stderr
    assert "MERGESE_ARTIFACTS and MERGESE_UPLOADS to other folders" in done.stderr and "Traceback" not in done.stderr


def without_locks(s):
    for thread in threading.enumerate():
        if thread.name == "mergese-warm-up":
            thread.join()                                       # a program that is just being started has our locks, too
    s.jobs.release_folders()
    return s


def test_a_server_that_is_refused_takes_no_folder(monkeypatch, tmp_path):
    s = without_locks(load_server(monkeypatch, tmp_path))
    locks = [open(folder / ".lock", "a") for folder in (s.config.UPLOADS_ROOT, s.config.ARTIFACTS_ROOT)]
    fcntl.flock(locks[0], fcntl.LOCK_EX)
    assert s.jobs.claim_folders(wait=False) == s.config.UPLOADS_ROOT
    fcntl.flock(locks[1], fcntl.LOCK_EX | fcntl.LOCK_NB)        # fails if it is taken
    for lock in locks:
        lock.close()
    assert s.jobs.claim_folders(wait=False) is None


def test_one_folder_for_uploads_and_results(monkeypatch, tmp_path):
    """That is unusual, but no reason to wait for oneself."""
    s = without_locks(load_server(monkeypatch, tmp_path))
    monkeypatch.setattr(s.config, "UPLOADS_ROOT", s.config.ARTIFACTS_ROOT)
    assert s.jobs.claim_folders(wait=False) is None             # a real start would wait forever, and this test with it
    s = load_server(monkeypatch, tmp_path, MERGESE_UPLOADS=tmp_path / "all", MERGESE_ARTIFACTS=tmp_path / "all")
    assert s.config.UPLOADS_ROOT == s.config.ARTIFACTS_ROOT and s.app.app.test_client().get("/api/health").status_code == 200
