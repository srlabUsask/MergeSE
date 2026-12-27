"""Settings: every environment variable the server reads, and the folders it uses.

Read once, when the server starts. docs/WEB.md lists all of them for operators.
"""
from __future__ import annotations

import errno
import ipaddress
import json
import math
import os
import re
import shlex
import shutil
import socket
import struct
import sys
from pathlib import Path
from typing import List, Optional

from mergese_data import shipped
from mergese_tasks import odd_name

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NOTES: List[str] = []       # what the operator should know about these settings; logged when the server starts


class ConfigError(ValueError):
    """A setting that cannot be used. The text tells the operator which one and what to write."""


def _text(name: str, default: str = "") -> str:
    # An empty value (`MERGESE_X: ""` in a compose file) means "not set".
    return os.environ.get(name, "").strip() or default


def _number(name: str, default, kind=int, low: float = 0, high: float = math.inf):
    raw = _text(name)
    if not raw:
        return default
    try:
        value = kind(raw)
    except ValueError:
        value = None
    if value is None or not math.isfinite(value) or not low <= value <= high:
        what = "a whole number" if kind is int else "a number"
        span = f", {low} or higher" if high == math.inf else f" from {low} to {high}"
        raise ConfigError(f"{name} must be {what}{span}, but it is set to {raw!r}.")
    return value


def _flag(name: str, default: bool) -> bool:
    raw = _text(name).lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name} must be 1 or 0, but it is set to {raw!r}.")


def _for_models(name: str, folder: Path) -> Path:
    """A folder from which jobs open models. If they cannot, they would call every model damaged."""
    odd = odd_name(folder)
    if odd:
        raise ConfigError(f"Set {name} to another folder. Jobs cannot open models in {folder}, because {odd} is not "
                          "written in UTF-8.")
    return folder


# ---- where things are --------------------------------------------------------

# In a source tree (and in the Docker image) the page, the sample data and the folders for uploads
# and results sit next to this package. A wheel puts the first two under <prefix>/share/mergese.
SOURCE_TREE = (ROOT / "frontend" / "index.html").is_file()


def _data_folder(name: str) -> Path:
    """Default place for files the server creates. Not inside site-packages: that belongs to the
    installer. A folder an older version already filled there keeps being used."""
    if SOURCE_TREE or (ROOT / name).is_dir():
        return ROOT / name
    return Path.home() / ".mergese" / name


FRONTEND = shipped("frontend", "index.html")
_OUR_SAMPLES = shipped("data/benchmarks", "index.json")
BENCHMARKS_ROOT = Path(_text("MERGESE_BENCHMARKS") or _OUR_SAMPLES)
OWN_SAMPLES = BENCHMARKS_ROOT.resolve() != _OUR_SAMPLES.resolve()      # chosen by the operator: nobody else has them
ARTIFACTS_ROOT = _for_models("MERGESE_ARTIFACTS",
                             Path(_text("MERGESE_ARTIFACTS") or _data_folder("artifacts")).resolve())
UPLOADS_ROOT = Path(_text("MERGESE_UPLOADS") or _data_folder("uploads")).resolve()
DATASET_UPLOADS_ROOT = UPLOADS_ROOT / "_datasets"
HUB_DATASETS_ROOT = UPLOADS_ROOT / "_hf_datasets"
INCOMING_ROOT = UPLOADS_ROOT / "_incoming"          # uploads that are still being received
CHECKPOINTS_ROOT = _text("MERGESE_CHECKPOINTS")     # optional: models the operator provides
DATASETS_ROOT = _text("MERGESE_DATASETS")           # optional: CSV files the operator provides

# The command line tool does all the work; the server only runs it.
MERGESE_BIN: List[str] = shlex.split(_text("MERGESE_BIN")) or (
    [sys.executable, str(ROOT / "mergese.py")] if (ROOT / "mergese.py").exists()
    else [sys.executable, "-m", "mergese"])
# Jobs run in a folder of their own and with a short PATH, so find the program now.
MERGESE_BIN[0] = shutil.which(MERGESE_BIN[0]) or MERGESE_BIN[0]


# ---- limits ------------------------------------------------------------------

MAX_CONCURRENT = _number("MERGESE_MAX_CONCURRENT", 2, low=1)
# Jobs waiting plus jobs running, over all visitors. More are refused with a 429.
MAX_QUEUE = _number("MERGESE_MAX_QUEUE", MAX_CONCURRENT * 4, low=1)
MAX_MODELS_PER_JOB = 16

MAX_UPLOAD_BYTES = _number("MERGESE_MAX_UPLOAD_BYTES", 3 * 1024 ** 3, low=1)
# What one visitor may keep here at a time, uploads and results together (0 = no limit). Applies when
# sign-in is on: without it the server cannot tell visitors apart.
MAX_VISITOR_BYTES = _number("MERGESE_MAX_VISITOR_BYTES", 20 * 1024 ** 3)
# Uploads, downloads and jobs are refused when less than this would stay free on the disk.
MIN_FREE_BYTES = _number("MERGESE_MIN_FREE_BYTES", 2 * 1024 ** 3)
# Defences against zip bombs.
MAX_UNCOMPRESSED_BYTES = _number("MERGESE_MAX_UNCOMPRESSED_BYTES", 12 * 1024 ** 3, low=1)
MAX_ARCHIVE_ENTRIES = _number("MERGESE_MAX_ARCHIVE_ENTRIES", 10000, low=1)
MAX_COMPRESSION_RATIO = _number("MERGESE_MAX_COMPRESSION_RATIO", 200.0, kind=float, low=1)

# Pickle files run code when they are opened. Only for a server whose users are all trusted.
ALLOW_PICKLE_UPLOADS = _flag("MERGESE_ALLOW_PICKLE_UPLOADS", False)
# Lets requests name any file on this machine. Only for a server that nobody else can reach.
ALLOW_LOCAL_PATHS = _flag("MERGESE_ALLOW_LOCAL_PATHS", False)

UPLOAD_TTL_HOURS = _number("MERGESE_UPLOAD_TTL_HOURS", 48.0, kind=float)
ARTIFACT_TTL_HOURS = _number("MERGESE_ARTIFACT_TTL_HOURS", 48.0, kind=float)
JANITOR_INTERVAL_SEC = _number("MERGESE_JANITOR_INTERVAL", 3600, low=1)
JANITOR_ENABLED = _flag("MERGESE_JANITOR", True)        # without it, nothing has an end, and nobody is told so


# ---- the process that runs a job ---------------------------------------------

def _cgroup_cpus(root: Path = Path("/")) -> Optional[float]:
    """CPU quota of the container or systemd unit we run in, or None when there is none."""
    def quota(folder: Path) -> Optional[float]:
        try:
            limit, period = (folder / "cpu.max").read_text().split()          # cgroup v2
        except (OSError, ValueError):
            try:
                limit = (folder / "cpu.cfs_quota_us").read_text().strip()     # cgroup v1
                period = (folder / "cpu.cfs_period_us").read_text().strip()
            except OSError:
                return None
        return int(limit) / int(period) if limit.isdigit() and int(period) > 0 else None

    found = []
    try:
        groups = (root / "proc/self/cgroup").read_text().splitlines()
    except OSError:
        groups = []
    for line in groups:
        _, controllers, path = line.split(":", 2)
        if controllers and "cpu" not in controllers.split(","):
            continue
        for mount in (root / "sys/fs/cgroup", root / "sys/fs/cgroup/cpu", root / "sys/fs/cgroup/cpu,cpuacct"):
            folder = mount / path.lstrip("/")
            # A quota on any parent applies too. Inside a container the path is just "/".
            while folder.is_relative_to(mount):
                found.append(quota(folder))
                folder = folder.parent
    limits = [q for q in found if q]
    return min(limits) if limits else None


def _available_cpus() -> float:
    try:
        cpus = float(len(os.sched_getaffinity(0)))
    except AttributeError:
        cpus = float(os.cpu_count() or 1)
    return min(cpus, _cgroup_cpus() or cpus)


CPUS = _available_cpus()
# A job gets its share of the CPUs. Rounded up: a little too many threads costs less than idle CPUs.
WORKER_THREADS = _number("MERGESE_WORKER_THREADS", max(1, math.ceil(CPUS / MAX_CONCURRENT)), low=1)
WORKER_TIMEOUT_SEC = _number("MERGESE_WORKER_TIMEOUT_SEC", 3600, low=1)
# CPU seconds add up over all threads, so the default leaves room for every thread to be busy for the
# whole time limit. Set it lower to stop jobs earlier; 0 switches the limit off.
WORKER_CPU_SEC = _number("MERGESE_WORKER_CPU_SEC", WORKER_TIMEOUT_SEC * max(WORKER_THREADS, math.ceil(CPUS)))
WORKER_MAX_FILE_BYTES = _number("MERGESE_WORKER_MAX_FILE_BYTES", 20 * 1024 ** 3)
# Off by default: Linux counts every process of the same user, not only this job's, so on a shared
# machine a busy user trips it and torch fails with "can't start new thread".
WORKER_MAX_NPROC = _number("MERGESE_WORKER_MAX_NPROC", 0)
# Off by default: torch and CUDA reserve far more address space than they use.
WORKER_AS_BYTES = _number("MERGESE_WORKER_AS_BYTES", 0)
# Jobs have no use for the network: everything from the Hub is fetched before they start.
WORKER_OFFLINE = _flag("MERGESE_WORKER_OFFLINE", True)
MAX_LOG_BYTES = _number("MERGESE_MAX_LOG_BYTES", 5 * 1024 ** 2, low=1024)


# ---- who may use the server --------------------------------------------------

if not os.environ.get("MERGESE_REQUIRE_AUTH", "0").strip():        # lost, it seems. That must not open a server.
    raise ConfigError("MERGESE_REQUIRE_AUTH is empty. Set it to 1, so that everybody needs a token, or to 0.")
REQUIRE_AUTH = _flag("MERGESE_REQUIRE_AUTH", False)
for _name, _folder in (("MERGESE_CHECKPOINTS", CHECKPOINTS_ROOT), ("MERGESE_DATASETS", DATASETS_ROOT)):
    if REQUIRE_AUTH and _folder \
            and any(own.is_relative_to(Path(_folder).resolve()) for own in (UPLOADS_ROOT, ARTIFACTS_ROOT)):
        raise ConfigError(f"{_name} is set to {_folder}, which also holds the files of visitors, and everybody may see "
                          f"what is in there. Set {_name} to a folder that holds nothing else.")
DISABLE_ANON = _flag("MERGESE_DISABLE_ANON", False)    # emergency switch: only API keys
ADMIN_TOKEN = _text("MERGESE_ADMIN_TOKEN")
TURNSTILE_SECRET = _text("MERGESE_TURNSTILE_SECRET")
TURNSTILE_SITE_KEY = _text("MERGESE_TURNSTILE_SITE_KEY")
if bool(TURNSTILE_SECRET) != bool(TURNSTILE_SITE_KEY):
    NOTES.append("MERGESE_TURNSTILE_SECRET and MERGESE_TURNSTILE_SITE_KEY belong together, but only one of them is "
                 "set. " + ("Without the site key the page cannot show the check, so no visitor gets in."
                            if TURNSTILE_SECRET else "Without the secret nothing is checked."))
AUTH_DB = Path(_text("MERGESE_AUTH_DB") or ARTIFACTS_ROOT / "_auth" / "auth.db")
AUTH_SECRET = _text("MERGESE_AUTH_SECRET")
# A visitor's token is valid this long, and can be renewed for as long as their files are kept.
ANON_TTL_SEC = _number("MERGESE_ANON_TTL_SEC", 86400, low=1)


def _networks(name: str, default: str) -> list:
    try:
        return [ipaddress.ip_network(part.strip()) for part in _text(name, default).split(",") if part.strip()]
    except ValueError as e:
        raise ConfigError(f"{name} must be a list of addresses or networks such as 127.0.0.1,10.0.0.0/8 ({e}).")


# Only these may tell us, in X-Forwarded-For, which visitor a request comes from.
TRUSTED_PROXIES = _networks("MERGESE_TRUSTED_PROXIES", "127.0.0.0/8,::1")


# ---- Hugging Face Hub --------------------------------------------------------

# The same rules as in the huggingface_hub library.
HUB_HOME = Path(_text("HF_HOME") or os.path.join(_text("XDG_CACHE_HOME", "~/.cache"), "huggingface")
                ).expanduser().absolute()
_cache = _text("HF_HUB_CACHE") or _text("HUGGINGFACE_HUB_CACHE")
HUB_CACHE = _for_models("HF_HUB_CACHE" if _cache else "HF_HOME",
                        Path(_cache or HUB_HOME / "hub").expanduser().absolute())
HUB_OFFLINE = _flag("HF_HUB_OFFLINE", False) or _flag("TRANSFORMERS_OFFLINE", False)
HUB_DOWNLOADS = _flag("MERGESE_HF_AUTO_PREFETCH", True) and not HUB_OFFLINE
_exists = next(p for p in (HUB_CACHE, *HUB_CACHE.parents) if os.path.exists(p))
if HUB_DOWNLOADS and not os.access(_exists, os.W_OK | os.X_OK):
    NOTES.append(f"MergeSE cannot write to {HUB_CACHE}, so it cannot download anything from Hugging Face. Set HF_HOME "
                 "to a folder that it can write to.")
HUB_MODEL_MAX_BYTES = _number("MERGESE_HF_PREFETCH_MAX_BYTES", 5 * 1024 ** 3)    # 0 = no limit
HUB_CACHE_MAX_BYTES = _number("MERGESE_HF_CACHE_MAX_BYTES", 50 * 1024 ** 3)      # 0 = no limit
HUB_DATASET_MAX_ROWS = _number("MERGESE_HF_DATASET_MAX_ROWS", 5000, low=1)
DOWNLOAD_TIMEOUT_SEC = _number("MERGESE_DOWNLOAD_TIMEOUT_SEC", 1800, low=1)
# The operator's own Hub login opens their private models. Visitors of a public server must not
# reach those by typing a name, so it is only used where everybody is trusted.
HUB_USE_TOKEN = _flag("MERGESE_HF_USE_TOKEN", not REQUIRE_AUTH)


# ---- serving -----------------------------------------------------------------

THREADS = _number("MERGESE_THREADS", _number("GUNICORN_THREADS", 16, low=1), low=1)
# Requests that wait for something: for a place among the long ones, or for the rest of an upload that was refused,
# because a browser that is still sending does not read the answer. They get threads of their own, so that nobody waits
# for them. Enough for a class in which everybody sends a file at the same moment.
WAITING = 2 * THREADS
# Log streams and downloads hold a thread for as long as they last. Keep two for everything else.
_wanted_streams = _number("MERGESE_MAX_SSE_STREAMS", max(THREADS - 2, 1), low=1)
MAX_SSE_STREAMS = max(1, min(_wanted_streams, THREADS - 2))
if MAX_SSE_STREAMS != _wanted_streams:
    NOTES.append(f"MERGESE_MAX_SSE_STREAMS={_wanted_streams} would leave no thread for other requests "
                 f"(MERGESE_THREADS={THREADS}). Using {MAX_SSE_STREAMS}.")
# Who sends nothing for two minutes in the middle of a request has vanished, and their thread is needed. The socket that
# the server listens on hands this limit down to its connections. A Unix socket does not, but nginx has its own limits.
SILENCE = (socket.SOL_SOCKET, socket.SO_RCVTIMEO, struct.pack("ll", 120, 0))


def _origins(name: str) -> List[str]:
    """Addresses of web pages as browsers send them: in small letters, and without a slash or the usual port at the end.
    Or `*` for all pages. Anything else would never match, or flask_cors would take it for a regular expression."""
    origins = []
    for part in filter(None, map(str.strip, _text(name).split(","))):
        origin = part.lower()
        if not re.fullmatch(r"\*|https?://[a-z0-9._-]+(:[0-9]+)?/?", origin):
            raise ConfigError(f"{name} must be a list of addresses such as https://tools.example.edu,"
                              f"http://localhost:3000, but it contains {part!r}. Write each address in full, with "
                              "http:// or https://, and without a path.")
        origins.append(origin.rstrip("/").removesuffix(":443" if origin.startswith("https:") else ":80"))
    return origins


CORS_ORIGINS = ["https://mergese.usask.ca", "http://localhost:5173", "http://127.0.0.1:5173",
                *_origins("MERGESE_CORS_ORIGINS")]
# Without sign-in, everyone who can reach the server can use it. So other machines must be let in on purpose.
HOST = _text("MERGESE_HOST", "127.0.0.1")
PORT = _number("MERGESE_PORT", 8765, high=65535)
BIND = _text("MERGESE_BIND", f"[{HOST}]:{PORT}" if ":" in HOST else f"{HOST}:{PORT}")
LOG_LEVEL = _text("MERGESE_LOGLEVEL", "info").lower()
if LOG_LEVEL not in ("debug", "info", "warning", "error", "critical"):
    raise ConfigError(f"MERGESE_LOGLEVEL must be debug, info, warning, error or critical, not {LOG_LEVEL!r}.")

if _text("MERGESE_WORKERS", "1") != "1":
    NOTES.append("MERGESE_WORKERS is ignored. MergeSE always runs one worker process, because jobs live in its "
                 "memory. To serve more visitors at once, raise MERGESE_THREADS.")


def samples() -> list:
    """The sample datasets, as the operator or MergeSE describes them in index.json."""
    file = BENCHMARKS_ROOT / "index.json"
    try:
        index = json.loads(file.read_bytes())
        listed = index.get("benchmarks") if isinstance(index, dict) else None
        if isinstance(listed, list):
            return listed
        problem = "has no list called `benchmarks`"
    except OSError as e:
        problem = f"cannot be read ({e.strerror})"
    except (ValueError, RecursionError) as e:
        problem = f"is not valid JSON ({e})"
    raise ConfigError(f"MERGESE_BENCHMARKS must be a folder with sample datasets and their index.json, but {file} "
                      f"{problem}.")


def make_folders() -> None:
    """Create the folders the server writes to, or say which one it cannot use."""
    for folder in (ARTIFACTS_ROOT, UPLOADS_ROOT, DATASET_UPLOADS_ROOT, HUB_DATASETS_ROOT, INCOMING_ROOT):
        read_only = ConfigError(
            f"MergeSE cannot write to {folder}: this place is read-only here. If systemd runs MergeSE, that is so for "
            "everything below /home. To allow this folder, make sure that it exists and belongs to the user of the "
            f"service, run `sudo systemctl edit mergese`, and add the lines [Service] and ReadWritePaths={folder}")
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            if e.errno == errno.EROFS:
                raise read_only
            raise ConfigError(f"MergeSE cannot create {folder} ({e.strerror}). Give the user that runs the server "
                              "write access, or set MERGESE_ARTIFACTS and MERGESE_UPLOADS to other folders.")
        if not os.access(folder, os.W_OK | os.X_OK):
            if os.statvfs(folder).f_flag & os.ST_RDONLY:
                raise read_only
            raise ConfigError(f"MergeSE cannot write to {folder}. Give the user that runs the server write access "
                              f"(for example: chown -R <user> {folder}).")
