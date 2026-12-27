"""Old files go when their time is up. Accounts, other people's files and whatever a job needs stay."""
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from test_server_support import (
    ROOT,
    closed,
    finished,
    later,
    load_server,
    make_model,
    model_files,
    no_answer,
    upload,
    visitor,
    wait_until,
    zipped,
)

pytest.importorskip("flask")

HOURS = 3600


def grow_old(path, hours=100):
    """As if nobody had touched this folder and its files for so long."""
    then = time.time() - hours * HOURS
    for p in [*path.rglob("*"), path]:
        os.utime(p, (then, then), follow_symlinks=False)


@pytest.fixture
def public(monkeypatch, tmp_path):
    for name in ("a", "slow"):
        make_model(tmp_path / "ckpts" / name)
    return lambda **settings: load_server(monkeypatch, tmp_path, **{
        "MERGESE_REQUIRE_AUTH": 1, "MERGESE_CHECKPOINTS": tmp_path / "ckpts", "MERGESE_MAX_CONCURRENT": 1, **settings})


# ---- the accounts (GitHub issue: the hosted Evaluate example returned 500) ---

def test_cleaning_up_spares_the_accounts(public):
    """The cleanup used to delete every folder that was untouched for 48 hours, and with it the database of
    all API keys. From then on each request that needed an account was a 500."""
    s = public()
    client, me = visitor(s)
    _, key = s.web.store().mint_key("a@b.c")
    others = [s.config.ARTIFACTS_ROOT / "_auth", s.config.ARTIFACTS_ROOT / "backup of the operator",
              s.config.UPLOADS_ROOT / "_datasets", s.config.UPLOADS_ROOT / "README"]
    for folder in others:
        folder.mkdir(exist_ok=True)
        (folder / "file").touch()
        grow_old(folder)
    s.cleanup.sweep()
    assert all((folder / "file").exists() for folder in others)
    for _ in range(2):
        for token in (me, {"Authorization": f"Bearer {key}"}):
            answer = client.post("/api/evaluate", headers=token, json={
                "model": "server://a", "dataset_ref": "bundled://bigclonebench", "task": "clone_detection"})
            assert answer.status_code == 202, answer.get_data(as_text=True)
            finished(client, answer.get_json()["job_id"], token)
        s = public()        # and after a restart, when both are read from the disk again
        client = s.app.app.test_client()


def test_accounts_come_back_when_their_files_vanish(public, caplog):
    s = public()
    client, me = visitor(s)
    _, key = s.web.store().mint_key("a@b.c")
    mine = {"Authorization": f"Bearer {key}"}
    shutil.rmtree(s.config.AUTH_DB.parent)
    body = {"models": ["server://a", "server://a"]}
    assert client.post("/api/inspect", headers=mine, json=body).status_code == 202
    assert client.post("/api/inspect", headers=me, json=body).status_code == 202
    assert "was deleted while the server was running" in caplog.text
    s = public()
    client = s.app.app.test_client()
    assert client.get("/api/v1/limits", headers=mine).status_code == 200, "the key was restored, not only remembered"
    assert client.get("/api/v1/limits", headers=me).status_code == 200


def test_a_copy_of_the_accounts_can_be_put_back_at_any_time(public, tmp_path, caplog):
    s = public()
    client = s.app.app.test_client()

    def status(key):
        return client.get("/api/v1/limits", headers={"Authorization": f"Bearer {key}"}).status_code
    _, old = s.web.store().mint_key("old@b.c")
    copy = sqlite3.connect(tmp_path / "copy.db")
    s.web.store()._conn.backup(copy)
    copy.close()
    _, new = s.web.store().mint_key("new@b.c")
    assert (status(old), status(new)) == (200, 200)
    os.replace(tmp_path / "copy.db", s.config.AUTH_DB)
    assert (status(old), status(new)) == (200, 401)
    assert "was replaced. Using the new file" in caplog.text


def test_an_account_database_that_cannot_be_used_is_explained(public, monkeypatch, caplog):
    s = public()
    client, me = visitor(s)
    s.config.AUTH_DB.write_bytes(b"this is not a database" * 100)
    s.web.store()._conn.close()
    monkeypatch.setattr(s.web.store(), "_file", None)
    answer = client.get("/api/v1/limits", headers=me)
    assert answer.status_code == 503 and "check accounts" in answer.get_json()["error"] and answer.headers["Retry-After"]
    assert "cannot be used" in caplog.text


def test_keys_can_be_managed_next_to_a_running_server(public, tmp_path):
    s = public()
    env = {**os.environ, "MERGESE_ARTIFACTS": str(tmp_path / "artifacts")}

    def manage(*words):
        return subprocess.run([sys.executable, str(ROOT / "server" / "manage_keys.py"), *words], env=env,
                              capture_output=True, text=True, cwd=tmp_path)
    made = manage("mint", "--email", "a@b.c", "--daily-limit", "9")
    assert made.returncode == 0 and str(s.config.AUTH_DB) in made.stderr
    client_id, key = (made.stdout.splitlines()[i].split(":", 1)[1].strip() for i in (0, 1))
    client, headers = s.app.app.test_client(), {"Authorization": f"Bearer {key}"}
    assert "used=never" in manage("list").stdout
    assert client.get("/api/v1/limits", headers=headers).get_json()["daily_limit"] == 9
    listed = manage("list").stdout
    assert client_id in listed and key not in listed and "used=never" not in listed
    assert manage("revoke", client_id).returncode == 0
    assert client.get("/api/v1/limits", headers=headers).status_code == 403
    slip = manage("mint", "--daily-limit", "-9")
    assert slip.returncode == 1 and "Error: The daily limit must be a whole number" in slip.stderr and not slip.stdout


# ---- uploads and jobs --------------------------------------------------------

def test_what_is_old_goes_and_what_is_needed_stays(public):
    s = public()
    client, me = visitor(s)
    send = [lambda: upload(client, "/api/uploads", zipped(model_files()), "m.zip", headers=me).get_json()["token"],
            lambda: upload(client, "/api/datasets", b"code,label\nx,1\n", "d.csv", headers=me).get_json()["token"]]
    old_model, old_data = send[0](), send[1]()
    new_model, new_data = send[0](), send[1]()
    used_model, used_data = send[0](), send[1]()

    def start(kind, body):
        return client.post(f"/api/{kind}", headers=me, json=body).get_json()["job_id"]
    old_job = finished(client, start("inspect", {"models": ["server://a"] * 2}), me)["id"]
    client.post(f"/api/jobs/{old_job}/download-ticket", headers=me)
    used_job = finished(client, start("merge", {"models": ["server://a"] * 2, "base": "server://a"}), me)["id"]
    running = start("inspect", {"models": ["server://slow", f"upload://{used_model}"]})
    waiting = start("evaluate", {"model": f"job://{used_job}/merged", "dataset_ref": f"dataset://{used_data}"})
    wait_until(lambda: b"Working" in client.get(f"/api/jobs/{running}/log", headers=me).get_data())

    for token in (old_model, used_model):
        grow_old(s.config.UPLOADS_ROOT / token)
    for token in (old_data, used_data):
        grow_old(s.config.DATASET_UPLOADS_ROOT / token)
    for job in (old_job, used_job, running, waiting):
        grow_old(s.config.ARTIFACTS_ROOT / job)
    s.cleanup.sweep()

    left = {p.name for root in (s.config.UPLOADS_ROOT, s.config.DATASET_UPLOADS_ROOT, s.config.ARTIFACTS_ROOT, s.serve.DOWNLOADS_ROOT)
            for p in root.iterdir() if p.name[0] not in "_."}
    assert left == {new_model, new_data, used_model, used_data, used_job, running, waiting}
    assert client.get(f"/api/jobs/{old_job}", headers=me).status_code == 404, "record and files go together"
    assert {j["id"] for j in client.get("/api/jobs", headers=me).get_json()["jobs"]} == {used_job, running, waiting}
    client.post(f"/api/jobs/{running}/cancel", headers=me)
    assert finished(client, waiting, me)["status"] == "done"
    s.cleanup.sweep()
    assert (s.config.UPLOADS_ROOT / used_model).exists(), "just used, so it is kept as long as a new one"


def test_packed_downloads_are_kept_for_an_hour(public):
    """Each of them is a second copy of a whole model."""
    s = public()
    client, me = visitor(s)
    job = finished(client, client.post("/api/export", headers=me, json={"model": "server://a"}).get_json()["job_id"], me)["id"]

    def download():
        return client.get(f"/api/jobs/{job}/download", headers=me).get_data()
    first = download()
    [packed] = s.serve.DOWNLOADS_ROOT.iterdir()
    half = packed.with_name("0123456789ab.part")        # the server was killed while it packed this one
    half.touch()
    for hours, there in (0.9, True), (1.1, False):
        grow_old(packed, hours)
        grow_old(half, hours)
        s.cleanup.sweep()
        assert (packed.exists(), half.exists()) == (there, there)
    assert download() == first, "it is packed again when somebody wants it once more"


def test_cleaning_up_goes_on_after_a_problem(public, monkeypatch, caplog):
    s, rounds = public(), []

    def sweep():
        rounds.append(1)
        if len(rounds) == 1:
            raise OSError(5, "Input/output error")
    monkeypatch.setattr(s.cleanup, "sweep", sweep)
    monkeypatch.setattr(s.config, "JANITOR_INTERVAL_SEC", 0.01)
    loop = threading.Thread(target=s.cleanup._loop, daemon=True)
    loop.start()
    wait_until(lambda: len(rounds) > 2)
    assert caplog.text.count("A part of the clean-up failed. The next try is in") == 1
    s.jobs.announce_stop()
    loop.join(5)
    assert not loop.is_alive()


def _roots(s) -> dict:
    return {"uploads": s.config.UPLOADS_ROOT, "datasets": s.config.DATASET_UPLOADS_ROOT, "jobs": s.config.ARTIFACTS_ROOT,
            "rows": s.config.HUB_DATASETS_ROOT, "downloads": s.serve.DOWNLOADS_ROOT, "models": s.config.HUB_CACHE}


def _outdated(s, number=0) -> dict:
    """One of everything that the clean-up deletes, long past its time, and by whom each was found."""
    names = {"uploads": f"{number:016x}", "datasets": f"{number:016x}", "jobs": f"{number:012x}", "rows": f"{number}.csv",
             "downloads": f"{number:012x}.zip", "models": f"models--org--{number}"}
    old = {part: _roots(s)[part] / name for part, name in names.items()}
    for path in old.values():
        path.mkdir(parents=True)
        (path / ".mergese").touch()     # in the cache, this says that the model is ours
        grow_old(path)
    return old


@pytest.mark.parametrize("part", ["uploads", "datasets", "jobs", "rows", "downloads", "models", "accounts"])
def test_a_part_of_the_clean_up_that_fails_does_not_stop_the_rest(public, monkeypatch, caplog, part):
    s, pruned = public(), []
    old, trash = _outdated(s), s.config.HUB_CACHE / "_trash-1"
    trash.mkdir()

    def prune():
        pruned.append(1)
        if part == "accounts":
            raise OSError(5, "Input/output error")
    monkeypatch.setattr(s.web.store(), "prune", prune)
    with no_answer(Path, "iterdir", _roots(s).get(part)):
        s.cleanup.sweep()
    assert [name for name, path in old.items() if path.exists()] == [part] * (part in old) and pruned
    assert trash.exists() is (part == "models") and "A part of the clean-up failed" in caplog.text


def test_a_folder_that_makes_trouble_does_not_keep_the_others(public, monkeypatch, caplog):
    s = public()
    old = [_outdated(s, number) for number in range(3)]
    listed, retire = s.storage._safe_iterdir, s.storage.retire
    monkeypatch.setattr(s.storage, "_safe_iterdir", lambda root: sorted(listed(root)))
    monkeypatch.setattr(s.storage, "retire", lambda path: 1 / 0 if path == old[0]["uploads"] else retire(path))
    s.cleanup.sweep()
    assert [some["uploads"].exists() for some in old] == [True, False, False]
    assert "A part of the clean-up failed" in caplog.text


@pytest.mark.skipif(os.geteuid() == 0, reason="nothing is closed to root")
def test_a_folder_that_is_closed_to_the_clean_up(public, monkeypatch, caplog):
    """After somebody had worked in there as root. Nothing of anybody was deleted any more, although the page says when it
    will be."""
    s = public()
    shut, other = _outdated(s), _outdated(s, 1)
    del shut["models"]
    listed = s.storage._safe_iterdir
    monkeypatch.setattr(s.storage, "_safe_iterdir", lambda root: sorted(listed(root)))
    for path in shut.values():
        path.chmod(0)
    s.cleanup.sweep()
    assert not any(path.exists() for path in (*shut.values(), *other.values()))
    left = [path for root in _roots(s).values() for path in root.glob("_trash-*")]
    assert len(left) == len(shut) and "failed" not in caplog.text
    assert all(f"Could not delete all of {path}. " in caplog.text for path in left), "only the operator can do it"
    for path in left:
        path.chmod(0o700)
    s.cleanup.sweep()
    assert not any(path.exists() for path in left)


def test_nothing_is_deleted_because_the_disk_does_not_answer(public):
    """What was used a moment ago looked as if it had not been used since 1970."""
    s = public()
    old, new = _outdated(s), _outdated(s, 1)
    for path in new.values():
        os.utime(path)
        os.utime(path / ".mergese")
    with no_answer(Path, "stat", *new.values(), new["models"] / ".mergese"):
        s.cleanup.sweep()
    assert all(path.exists() for path in new.values()) and not any(path.exists() for path in old.values())


@pytest.mark.skipif(os.geteuid() == 0, reason="nothing is closed to root")
def test_a_model_cache_that_is_closed_to_the_clean_up(public, caplog):
    """No upload and no result was deleted any more, although the page says when they will be."""
    s = public()
    old = _outdated(s)
    model = old.pop("models")
    with closed(s.config.HUB_CACHE):
        s.cleanup.sweep()
    assert not any(path.exists() for path in old.values()) and model.exists() and "failed" not in caplog.text


def test_announced_times(public):
    """What the page says about the end of a file is what happens."""
    s = public(MERGESE_UPLOAD_TTL_HOURS=10, MERGESE_ARTIFACT_TTL_HOURS=20)
    client, me = visitor(s)
    model = upload(client, "/api/uploads", zipped(model_files()), "m.zip", headers=me).get_json()["token"]
    job = finished(client, client.post("/api/inspect", headers=me, json={"models": ["server://a"] * 2}).get_json()["job_id"], me)
    entry = client.get("/api/library", headers=me).get_json()["uploads"][0]
    assert abs(entry["expires_at"] - time.time() - 10 * HOURS) < 10 and abs(job["expires_at"] - time.time() - 20 * HOURS) < 10
    for folder, hours in ((s.config.UPLOADS_ROOT / model, 10), (s.config.ARTIFACTS_ROOT / job["id"], 20)):
        grow_old(folder, hours - 0.01)
        s.cleanup.sweep()
        assert folder.exists()
        grow_old(folder, hours + 0.01)
        s.cleanup.sweep()
        assert not folder.exists()


@pytest.mark.parametrize("hours, said", [(1, "1 hour"), (0.5, "0.5 hours"), (48, "48 hours")])
def test_what_is_said_about_files_that_are_gone(public, hours, said):
    client, me = visitor(public(MERGESE_UPLOAD_TTL_HOURS=hours, MERGESE_ARTIFACT_TTL_HOURS=hours))
    answer = client.get("/api/jobs/0123456789ab", headers=me)
    assert answer.get_json()["hint"] == f"Results are deleted after {said}."
    answer = client.post("/api/inspect", headers=me, json={"models": ["upload://0123456789abcdef"] * 2})
    assert answer.get_json()["hint"] == f"Files are deleted {said} after they were last used, so it may have expired."


def test_a_server_that_deletes_nothing_announces_nothing(public, monkeypatch):
    s = public(MERGESE_JANITOR=0)
    client, me = visitor(s)
    model = upload(client, "/api/uploads", zipped(model_files()), "m.zip", headers=me).get_json()["ref"]
    job = finished(client, client.post("/api/inspect", headers=me, json={"models": ["server://a"] * 2}).get_json()["job_id"], me)
    assert client.get("/api/v1/config").get_json()["limits"]["retention_hours"] is None
    assert client.get("/api/library", headers=me).get_json()["uploads"][0]["expires_at"] is job["expires_at"] is None
    for answer in (client.get("/api/jobs/0123456789ab", headers=me),
                   client.post("/api/inspect", headers=me, json={"models": ["upload://0123456789abcdef", model]})):
        assert "deleted" not in answer.get_data(as_text=True) and answer.status_code in (400, 404)
    # The files are still there after a year, so their owner can still get in.
    later(monkeypatch, s, 365 * 24 * 3600)
    answer = client.post("/api/v1/anon-token", json={"renew": me["Authorization"].split()[1]}).get_json()
    library = client.get("/api/library", headers={"Authorization": f"Bearer {answer['token']}"}).get_json()
    assert answer["renewed"] is True and [u["ref"] for u in library["uploads"]] == [model]


def test_interrupted_deletions_and_uploads_are_finished(public):
    s = public()
    (s.config.UPLOADS_ROOT / "_trash-1").mkdir()
    for name in ("0.csv", "0.json", "0.csv.12.part"):
        (s.config.HUB_DATASETS_ROOT / name).write_text("[]")
    grow_old(s.config.HUB_DATASETS_ROOT)
    (s.config.INCOMING_ROOT / "half").mkdir()
    s = public()
    s.cleanup.sweep()
    assert not (s.config.UPLOADS_ROOT / "_trash-1").exists() and not (s.config.INCOMING_ROOT / "half").exists()
    assert not list(s.config.HUB_DATASETS_ROOT.iterdir())


def test_rows_from_the_hub_keep_their_notes(public):
    """The notes say how many rows were left out. A waiting job protected its rows from the cleanup, but not these."""
    s = public()
    source = s.refs.dataset_source("hf-dataset://org/data", None)
    rows, notes = (Path(f"{s.hub.rows_place(source.hub_dataset)}-1.{ending}") for ending in ("csv", "json"))
    rows.write_text("code,label\nx,1\n")
    notes.write_text('{"notes": ["A note."]}')
    grow_old(s.config.HUB_DATASETS_ROOT)
    s.jobs.JOBS["1" * 12] = s.jobs.Job(id="1" * 12, kind="evaluate", sources=[source], places={source: rows})
    s.cleanup.sweep()
    with no_answer(os, "stat", rows):
        s.cleanup.sweep()
    assert rows.exists() and notes.exists()
    del s.jobs.JOBS["1" * 12]
    s.cleanup.sweep()
    assert not rows.exists() and not notes.exists()


def test_old_usage_counts_are_forgotten(public):
    """docs/SECURITY.md promises it: they stay for seven days."""
    s = public()
    today, last_week, before = (time.strftime("%Y-%m-%d", time.gmtime(time.time() - days * 24 * HOURS)) for days in (0, 6, 9))
    with sqlite3.connect(s.config.AUTH_DB) as db:
        db.executemany("INSERT INTO usage_ledger VALUES ('somebody', ?, 1)", [(today,), (last_week,), (before,)])
    s.cleanup.sweep()
    with sqlite3.connect(s.config.AUTH_DB) as db:
        assert {day for day, in db.execute("SELECT day FROM usage_ledger")} == {today, last_week}
