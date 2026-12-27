#!/usr/bin/env python3
"""The MergeSE web server: the page, and the HTTP API that it uses.

    gunicorn -c python:server.gunicorn_conf server.app:app      for real use
    python server/app.py                                        on your own computer

All work is done by the command line tool (mergese.py), which this server runs in a separate process for
every job. The other modules in this folder each take care of one thing:

    config    settings                          submit    from a request to a job
    web       identity, errors, headers         jobs      records, the queue, restarts
    refs      what upload://... stands for      worker    runs one job; sandbox, fetch and scrub help
    uploads   receiving models and data         serve     logs and downloads
    quota     room on the disk                  cleanup   deletes what is past its time
    library   what people can pick from         hub       models kept from Hugging Face; facts: what is in a model
"""
from __future__ import annotations

import atexit
import logging
import math
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    # Run as a script, Python looks for modules next to this file. They belong to the package `server`.
    sys.path[0] = str(ROOT)
    try:
        import fcntl  # noqa: F401      (not on Windows)
        import flask  # noqa: F401
        import flask_cors  # noqa: F401

        from server import auth, config     # these two read the settings
    except ValueError as e:
        sys.exit(f"Error: {e}")
    except ModuleNotFoundError as e:
        sys.exit("Error: The server does not run on Windows. Use Docker or WSL there, see docs/WEB.md."
                 if e.name == "fcntl" else
                 f'Error: The package {e.name} is missing. Install what the server needs with: pip install ".[server]"')

from flask import Response, jsonify, request, send_from_directory  # noqa: E402
from werkzeug.serving import make_server  # noqa: E402

from mergese_tasks import UserError  # noqa: E402
from server import (  # noqa: E402
    auth,
    cleanup,
    config,
    jobs,
    library,
    logs,
    quota,
    refs,
    serve,
    storage,
    submit,
    uploads,
    web,
    worker,
)

log = logging.getLogger("mergese")
app = web.create_app()


# ---- the page ----------------------------------------------------------------

@app.get("/")
@app.get("/<file:name>")
def page(name: str = "index.html") -> Response:
    response = send_from_directory(config.FRONTEND, name)       # with `no-cache`: ask every time whether it changed
    if name.startswith("fonts/"):
        response.headers["Cache-Control"] = "public, max-age=2592000"
    return response


# ---- facts about this server -------------------------------------------------

@app.get("/api/health")
def health() -> Response:
    return jsonify(ok=True, version=library.version())


@app.get("/api/v1/config")
def settings() -> Response:
    anonymous, kept = auth.TIERS["anonymous"], (config.UPLOAD_TTL_HOURS, config.ARTIFACT_TTL_HOURS)
    return jsonify({
        "version": library.version(),
        "require_auth": config.REQUIRE_AUTH,
        "anon_enabled": config.REQUIRE_AUTH and not config.DISABLE_ANON,
        "turnstile_required": bool(config.TURNSTILE_SECRET),
        "turnstile_site_key": config.TURNSTILE_SITE_KEY or None,
        "limits": {
            "max_upload_bytes": config.MAX_UPLOAD_BYTES,
            "anon_daily_jobs": anonymous.daily_jobs,
            "anon_max_active": anonymous.max_active,
            "job_timeout_sec": config.WORKER_TIMEOUT_SEC,
            "retention_hours": min(kept) if config.JANITOR_ENABLED else None,
            "hub_dataset_max_rows": config.HUB_DATASET_MAX_ROWS,
        },
        "features": library.features(),
    })


@app.get("/api/tasks")
def tasks() -> Response:
    return jsonify(library.tasks())


@app.get("/api/presets")
def presets() -> Response:
    return jsonify(presets=library.presets())


@app.get("/api/library")
def everything_to_pick_from() -> Response:
    signed_in = web.store() is None or bool(web.bearer() or request.headers.get("X-Anon-Token"))
    return jsonify(library.library(web.owner() if signed_in else None, signed_in))


@app.get("/api/checkpoints")
def checkpoints() -> Response:
    """The server's own models. Newer clients find them in /api/library."""
    web.owner()
    return jsonify(entries=[{"name": m["label"], "ref": m["ref"]} for m in library.library(None, True)["server"]])


# ---- visitors and keys -------------------------------------------------------

@app.post("/api/v1/anon-token")
def visitor_token() -> Response:
    """A token for the web page: for a new visitor, or a fresh one for a visitor who comes back."""
    if web.store() is None:
        raise UserError("This server does not use tokens. Send your requests without one.")
    if config.DISABLE_ANON:
        raise UserError("This server only accepts API keys at the moment.", "Ask the operator for a key.", status=403)
    body = web.json_body(optional=True)
    old, answer = body.get("renew"), body.get("cf_turnstile_response")
    for field, value in (("renew", old), ("cf_turnstile_response", answer)):
        if value is not None and not isinstance(value, str):
            raise UserError(f"{field} must be a string.", field=field)

    # Whoever holds a token that we signed has passed the check before.
    kept = max(config.UPLOAD_TTL_HOURS, config.ARTIFACT_TTL_HOURS) * 3600 if config.JANITOR_ENABLED else math.inf
    renewed = web.store().renew_anon_token(old, kept) if old else None
    if renewed is None and config.TURNSTILE_SECRET:
        passed = auth.verify_turnstile(config.TURNSTILE_SECRET, answer, request.remote_addr) if answer else False
        if passed is None:
            raise UserError("The check for visitors does not work at the moment.", "Try again in a minute.",
                            status=503, retry_after=30)
        if not passed:
            raise UserError("The check that you are a person did not succeed.", "Reload the page and try again.",
                            status=403)
    token, expires = renewed or web.store().issue_anon_token()
    return jsonify(token=token, expires_at=expires, renewed=renewed is not None)


@app.get("/api/v1/limits")
def limits() -> Response:
    client = web.caller()
    if client is None:
        return jsonify(auth="disabled", note="This server accepts requests without a token.")
    active = sum(1 for job in jobs.visible_to(client.client_id) if job.status in jobs.ACTIVE)
    return jsonify({**web.store().usage(client), "active_jobs": active})


def _administrator_only() -> None:
    if web.store() is None or not auth.same_secret(web.bearer(), config.ADMIN_TOKEN):
        raise UserError("There is nothing at this address.", status=404)       # do not say what is here


@app.post("/api/v1/keys")
def new_key() -> Response:
    _administrator_only()
    body = web.json_body(optional=True)
    tier = body.get("tier", "key")
    if not isinstance(tier, str):
        raise UserError("tier must be a string.", field="tier")
    client_id, key = web.store().mint_key(body.get("email"), tier, body.get("daily_limit"))
    response = jsonify(client_id=client_id, api_key=key, tier=tier,
                       note="Store this key now. It will not be shown again.")
    response.status_code = 201
    return response


@app.delete("/api/v1/keys/<client_id>")
def revoke_key(client_id: str) -> Response:
    _administrator_only()
    if not web.store().revoke_key(client_id):
        raise UserError("There is no key with this client_id.", status=404)
    return jsonify(revoked=True)


# ---- uploads -----------------------------------------------------------------

@app.post("/api/uploads")
def upload_model() -> Response:
    with _receiving() as upload:
        files = [f for f in request.files.getlist("file") + request.files.getlist("files") if f.filename]
        if not files:
            raise UserError("There is no file in this request.",
                            "Send a zip file as `file`, or the files of one model as `files`.", field="file")
        return jsonify(uploads.add_model(files, request.form.get("label", ""), upload))


@app.post("/api/datasets")
def upload_dataset() -> Response:
    with _receiving() as upload:
        file = request.files.get("file")
        if file is None or not file.filename:
            raise UserError("There is no file in this request.", "Send a CSV file as `file`.", field="file")
        return jsonify(uploads.add_dataset(file, request.form.get("label", ""), upload))


@contextmanager
def _receiving() -> Iterator[quota.Upload]:
    """Refuses all that can be refused before gigabytes are read. The body is read inside of this block."""
    size = min(request.content_length or 0, config.MAX_UPLOAD_BYTES)
    with quota.for_an_upload(web.owner(), size) as upload, web.slot("uploads", wait=5):
        yield upload


@app.get("/api/uploads")
def list_uploads() -> Response:
    """Newer clients use /api/library."""
    return jsonify(uploads=library.library(web.owner(), True)["uploads"])


@app.get("/api/datasets")
def list_datasets() -> Response:
    """Newer clients use /api/library."""
    found = library.library(web.owner(), True)["datasets"]
    return jsonify(datasets=found["uploads"], bundled=found["bundled"])


@app.delete("/api/uploads/<token>")
def delete_upload(token: str) -> Response:
    return _delete(config.UPLOADS_ROOT, token, "upload")


@app.delete("/api/datasets/<token>")
def delete_dataset(token: str) -> Response:
    return _delete(config.DATASET_UPLOADS_ROOT, token, "dataset")


def _delete(root: Path, token: str, what: str) -> Response:
    owner = web.owner()
    folder = root / token
    if not refs.TOKEN.fullmatch(token) or not folder.is_dir() or not storage._owns(folder, owner):
        raise UserError(f"There is no such {what}.", status=404)
    with jobs.JOBS_LOCK:
        busy = jobs.users_of(folder)
        if busy:
            raise UserError(f"This {what} is needed by a job that has not finished: {busy[0].title}.",
                            "Wait until it has finished, or cancel it.", status=409)
        gone = storage.retire(folder)
    storage.purge(gone)
    return jsonify(ok=True)


# ---- jobs --------------------------------------------------------------------

@app.post("/api/<any(inspect, merge, evaluate, export):kind>")
def submit_job(kind: str) -> Response:
    client = web.caller()
    job = jobs.public(submit.submit(kind, web.json_body(), client, web.store()))
    response = jsonify(job_id=job["id"], status=job["status"], job=job)
    response.status_code = 202
    return response


@app.get("/api/jobs")
def list_jobs() -> Response:
    return jsonify(jobs=[jobs.public(job) for job in jobs.visible_to(web.owner())])


@app.get("/api/jobs/<job_id>")
def show_job(job_id: str) -> Response:
    job = web.own_job(job_id)
    answer = jobs.public(job)           # before the log, so that a job that has ended comes with all of its log
    offset = request.args.get("log_offset")
    if offset is not None:
        if not re.fullmatch(r"[0-9]{1,15}", offset):
            raise UserError("log_offset must be a whole number, 0 or higher.", field="log_offset")
        answer["log"] = serve.log_piece(job, int(offset))
    return jsonify(answer)


@app.get("/api/jobs/<job_id>/result")
def job_result(job_id: str) -> Response:
    job = web.own_job(job_id)
    if not job.has_result:
        raise UserError(f"There is no result: this job {serve.state_of(job)}.", status=409)
    return jsonify(status=job.status, result=storage.read_json(job.result_path, storage.MAX_REPORT))


@app.get("/api/jobs/<job_id>/log")
def job_log(job_id: str) -> Response:
    with serve.open_log(web.own_job(job_id)) as log:
        return Response(log.read(), mimetype="text/plain")


@app.get("/api/jobs/<job_id>/stream")
def job_live_log(job_id: str) -> Response:
    return serve.live_log(web.own_job(job_id, token_in_address=True))


@app.post("/api/jobs/<job_id>/cancel")
def cancel_job(job_id: str) -> Response:
    job = web.own_job(job_id)
    cancelled = jobs.cancel(job)
    if cancelled:
        job.settled.wait(timeout=10)    # so that who asked knows that it no longer computes
    return jsonify(ok=cancelled, status=job.status, job=jobs.public(job))


@app.delete("/api/jobs/<job_id>")
def delete_job(job_id: str) -> Response:
    job = web.own_job(job_id)
    jobs.delete(job)
    serve.forget_archive(job)
    return jsonify(ok=True)


@app.post("/api/jobs/<job_id>/download-ticket")
def download_ticket(job_id: str) -> Response:
    job = web.own_job(job_id)
    with web.slot("downloads", wait=3):
        serve.archive(job)      # now, while the page can show that it is busy
    ticket, expires = serve.ticket(job)
    return jsonify(url=f"/api/jobs/{job.id}/download?ticket={ticket}", expires_at=expires)


@app.get("/api/jobs/<job_id>/download")
def download_job(job_id: str) -> Response:
    ticket, job = request.args.get("ticket", ""), jobs.JOBS.get(job_id)
    if ticket and job is not None and serve.is_valid_ticket(job_id, ticket):
        return serve.download(job)
    if ticket and web.store() is not None and not web.bearer():
        raise UserError("This download link has expired.", "Go back to the page and click Download again.", status=403)
    return serve.download(web.own_job(job_id))


# ---- start -------------------------------------------------------------------

def _start(patient: bool) -> None:
    """Get everything ready to serve. `patient`: wait for another server that still uses our folders."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=config.LOG_LEVEL.upper(), format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("werkzeug").addFilter(logs.HideSecrets())
    config.make_folders()
    for note in config.NOTES:
        log.warning(note)
    refs.bundled_datasets()     # to say now what is wrong with them
    if taken := jobs.claim_folders(wait=patient):
        raise config.ConfigError(f"Another MergeSE server is using {taken}. Stop it first, or set MERGESE_ARTIFACTS "
                                 "and MERGESE_UPLOADS to other folders.")
    atexit.register(jobs.stop)
    web.open_store()
    jobs.start(worker.run)
    cleanup.start()
    library.warm_up()
    log.info("MergeSE keeps its files in %s and %s. Jobs run %d at a time, with %d threads each and %s.",
             config.ARTIFACTS_ROOT, config.UPLOADS_ROOT, config.MAX_CONCURRENT, config.WORKER_THREADS,
             "no network" if worker.is_offline() else "access to the network")
    if config.REQUIRE_AUTH:
        log.info("Sign-in is on.")
    else:
        log.warning("Sign-in is off: everybody who can reach this server can see and delete all files. Before you open "
                    "it to others, read docs/SECURITY.md.")


if __name__ == "__main__":
    try:
        _start(patient=False)
    except config.ConfigError as e:
        sys.exit(f"Error: {e}")
    if config.LOG_LEVEL != "debug":
        logging.getLogger("werkzeug").setLevel(logging.WARNING)     # a line for each request would hide the one below
    try:
        server = make_server(config.HOST, config.PORT, app, threaded=True)
    except SystemExit:      # it has already said why
        free = config.PORT + 1 if 1024 <= config.PORT < 65535 else 8766
        sys.exit("MERGESE_PORT and MERGESE_HOST set the address, for example: "
                 f"MERGESE_PORT={free} python server/app.py")
    server.socket.setsockopt(*config.SILENCE)
    host = f"[{config.HOST}]" if ":" in config.HOST else config.HOST
    if config.HOST in ("0.0.0.0", "::"):        # every address of this computer
        host = "localhost"
    only_here = config.HOST in ("127.0.0.1", "localhost", "::1")
    if only_here and not config.REQUIRE_AUTH:
        app.before_request(web.refuse_other_names)
    print(f"MergeSE is running. Open http://{host}:{server.port}/ in your browser."
          + " Only this computer can open it (see MERGESE_HOST in docs/WEB.md)." * only_here
          + " Press Ctrl+C to stop it.", flush=True)
    server.serve_forever()
else:
    _start(patient=True)
