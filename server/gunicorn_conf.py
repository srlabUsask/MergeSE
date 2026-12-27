"""How gunicorn runs MergeSE. The only place where this is written down: Docker, systemd and the docs use it.

    gunicorn -c python:server.gunicorn_conf server.app:app

Address, number of threads and log level come from the environment, see config.py.
"""
import errno
import signal
import sys
from functools import partial

from gunicorn.glogging import Logger
from gunicorn.workers.base import Worker

# `config` is the name of a gunicorn setting, so our module needs another one here.
from server import auth, logs  # noqa: F401  (auth: to hear about wrong limits now)
from server import config as ours

bind = ours.BIND
loglevel = ours.LOG_LEVEL
accesslog = errorlog = "-"

# Exactly one process: jobs live in its memory, so a second one would answer 404 for half of them.
# More visitors at once need more threads.
workers = 1
worker_class = "gthread"
threads = ours.THREADS + ours.WAITING

timeout = 0             # an upload takes as long as the visitor's connection needs
graceful_timeout = 30
# Like nginx, longer than a browser keeps a connection that it does not use. Safari loses a request that it sends just
# when the server closes the connection.
keepalive = 75
control_socket_disable = True       # newer versions open a socket for remote control; nobody needs it here

# Say now, in one line, when a folder cannot be used. In the worker process it would be a stack trace.
ours.make_folders()
ours.samples()


class logger_class(Logger):
    """Writes the usual log, without tokens and download tickets."""

    def setup(self, cfg):
        super().setup(cfg)
        for log in (self.error_log, self.access_log):
            log.filters = [logs.HideSecrets()]

    def exception(self, msg, *args, **kwargs):
        """Not for visitors who have vanished: they are no problem of the server."""
        if getattr(sys.exc_info()[1], "errno", None) not in (errno.EAGAIN, errno.ETIMEDOUT, errno.EHOSTUNREACH):
            super().exception(msg, *args, **kwargs)


def on_starting(server):
    if server.cfg.workers != 1:
        server.log.warning("MergeSE runs with one worker process, not %s: jobs live in its memory. "
                           "Raise MERGESE_THREADS to serve more visitors at once.", server.cfg.workers)
        server.cfg.set("workers", 1)
        server.num_workers = 1


on_reload = on_starting


def when_ready(server):
    for listener in server.LISTENERS:
        listener.sock.setsockopt(*ours.SILENCE)


def post_worker_init(worker):
    """Tell jobs and log streams at once when the server is asked to stop: gunicorn waits for them."""
    from server import jobs

    def announce_first(handler):
        def handle(number, frame):
            jobs.announce_stop()
            # Browsers open connections ahead of time. Newer versions would wait for a request on them as long.
            for connection in getattr(worker, "pending_conns", ()):
                connection.timeout = 0
            handler(number, frame)
        return handle

    signal.signal(signal.SIGTERM, announce_first(signal.getsignal(signal.SIGTERM)))
    # This worker's own way to quit can wait forever for a lock that the interrupted code holds. The usual one does not.
    for number in (signal.SIGINT, signal.SIGQUIT):
        signal.signal(number, announce_first(partial(Worker.handle_quit, worker)))
