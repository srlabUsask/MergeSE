#!/usr/bin/env python3
"""Put MergeSE behind nginx, or bring its nginx settings up to date.

    sudo ./deploy/install_nginx.py
    sudo ./deploy/install_nginx.py --domain mergese.example.edu --email you@example.edu

The second command also gets a certificate from Let's Encrypt, so that the page is served over https.

/etc/nginx/sites-available/mergese is yours: the address, https, and who can open the page. This script writes it on a
new server, and later only changes it if you ask for that with an option. /etc/nginx/mergese belongs to MergeSE, and
every update replaces it. deploy/provision.sh runs this script, too.
"""
import argparse
import collections
import contextlib
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import time
from pathlib import Path

NEW = Path(__file__).resolve().parent / "nginx"
NGINX = Path("/etc/nginx")
SITE, LINK = NGINX / "sites-available/mergese", NGINX / "sites-enabled/mergese"
EXAMPLE = NGINX / "sites-enabled/default"
OURS = NGINX / "mergese"
UNDO = OURS / "undo.json"       # how to get back, while this script changes something
INCLUDE = f"include {OURS}/server.conf"
STOPS = signal.SIGHUP, signal.SIGINT, signal.SIGTERM        # the first one when the connection breaks off
GUIDE = 'docs/DEPLOY.md says under "The settings of nginx" how to change the file by hand.'

# What older versions wrote into the operator's file, and MergeSE's own files say now. nginx refuses most of this if it
# is there twice.
REPLACED = re.compile(
    r"(client_max_body_size|limit_(req|conn)_status|gzip(_types|_min_length|_vary)?|chunked_transfer_encoding"
    r"|proxy_(http_version|read_timeout|(request_)?buffering|cache(_valid)?)) .*|limit_(req |conn |req zone=)mergese_.*"
    r"|proxy_set_header (Host|Connection|X-Real-IP|X-Forwarded-For|X-Forwarded-Proto) .*"
    r"|add_header (X-Accel-Buffering|Cache-Control) .*|include (/etc/nginx/)?proxy_params")
# One of each kind of address for which nginx has rules
PLACES = ("/", "/api/health", "/api/jobs", "/api/v1/keys", "/api/v1/anon-token", "/api/merge", "/api/uploads",
          "/api/jobs/x/stream", "/api/jobs/x/download")


def fail(message, status=1):
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(status)


def works(*command):
    """Does this command work? If not, people see what it said."""
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if done.returncode:
        print(done.stdout, end="", file=sys.stderr)
    return done.returncode == 0


def output(*command):
    return subprocess.run(command, capture_output=True, text=True).stdout


def read(path):
    return path.read_text(encoding="utf-8", errors="surrogateescape") if path.exists() else ""


def write(path, text, mode=0o644):
    """The whole text or nothing. A file that is there already stays readable for the same people."""
    part = path.with_name(f".{path.name}.part")         # nginx does not read names that begin with a dot
    part.unlink(missing_ok=True)
    with open(os.open(part, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf-8",
              errors="surrogateescape") as f:
        if path.exists():
            os.fchown(f.fileno(), path.stat().st_uid, path.stat().st_gid)
            mode = path.stat().st_mode & 0o777
        os.fchmod(f.fileno(), mode)
        f.write(text)
    part.replace(path)


# ---- the language of nginx ---------------------------------------------------

TOKEN = re.compile(r"""\s+ | \#[^\n]* | (?P<sign>[;{}])
    | (?P<word> "(?:\\.|[^"\\])*" | '(?:\\.|[^'\\])*' | (?:\\.|\$\{|[^\s;{\\])+ )""", re.X | re.S)
# `text` has no comments, and one space between its words. `inner` are the statements in a block.
Statement = collections.namedtuple("Statement", "text inner start end")


def block(tokens):
    """The statements up to the end of this block, and where it ends."""
    found, words, start, end = [], [], 0, 0
    for token in tokens:
        end = token.end()
        if token["word"]:
            start = start if words else token.start()
            words.append(token["word"])
        elif token["sign"] == "}":
            break
        elif token["sign"]:
            inner = None
            if token["sign"] == "{":
                inner, end = block(tokens)
            found.append(Statement(" ".join(words), inner, start, end))
            words = []
    return found, end


def statements(text):
    """All statements of a file, also those inside of others."""
    def walk(found):
        for one in found:
            yield one
            yield from walk(one.inner or ())
    return list(walk(block(TOKEN.finditer(text))[0]))


def lines_of(text, one):
    """Where a statement begins and ends. Its lines and the comment above are a part of it, unless it shares them."""
    start = text.rfind("\n", 0, one.start) + 1
    rest = re.compile(r"[ \t]*(#[^\n]*)?(\n|\Z)").match(text, one.end)
    if text[start:one.start].strip() or not rest:
        return one.start, one.end
    comment = re.search(r"(^[ \t]*#[^\n]*\n)+\Z", text[:start], re.M)
    return comment.start() if comment else start, rest.end()


def edit(text, changes):
    """The text with these changes: (start, end, what is there afterwards)."""
    for start, end, new in sorted(changes, reverse=True):
        text = text[:start] + new + text[end:]
    return text


# ---- the operator's file -----------------------------------------------------

def files_of_nginx():
    places = [NGINX / "nginx.conf", *sorted(NGINX.glob("conf.d/*.conf")), *sorted(NGINX.glob("sites-enabled/[!.]*"))]
    return [path.resolve() for path in places if path.is_file()]


def has_include(text):
    """Does this file use MergeSE's own files?"""
    return any(one.text == INCLUDE for one in statements(text))


def leads_to_mergese(text):
    """A pattern for the statements in this file that lead visitors to MergeSE."""
    names = [re.escape(one.text.split()[1]) for one in statements(text)
             if one.text.startswith("upstream ") and any(":8765" in line.text for line in one.inner)]
    return re.compile(rf"proxy_pass http://({'|'.join([r'[^/ ]+:8765', *names])})/?|{re.escape(INCLUDE)}")


def servers(text):
    """The `server` blocks that lead visitors to MergeSE."""
    pattern, found = leads_to_mergese(text), statements(text)
    ways = [one.start for one in found if pattern.fullmatch(one.text)]
    return [one for one in found if one.text == "server" and any(one.start < way < one.end for way in ways)]


def old_part(text, server, path):
    """What an older version of MergeSE wrote into this block. MergeSE's own files replace it."""
    pattern = leads_to_mergese(text)
    found = [one for one in server.inner if one.inner is None and REPLACED.fullmatch(one.text)]
    only_once = [one.text for one in statements(read(NEW / "server.conf")) if re.match("location [^~]+$", one.text)]
    for place in (one for one in server.inner if one.text.startswith("location ")):
        own = [one for one in place.inner
               if one.inner is not None or not (REPLACED.fullmatch(one.text) or pattern.fullmatch(one.text))]
        if not own and any(pattern.fullmatch(one.text) for one in place.inner):
            found.append(place)
        elif place.text in only_once:
            lines = "\n".join(f"    {text[one.start:one.end]}" for one in own)
            fail(f"In {path}, there are lines of your own in `{place.text}`:\n\n{lines}\n\nMergeSE's new settings have "
                 "a part with the same name, and there can be only one. Move your lines directly into the `server` "
                 "block. There, they hold for the whole page. Then run this again. Nothing has been changed so far.")
    return found


def first_lines(text, address):
    """What comes before the `server` block. MergeSE's address stays, also if it is the name of an `upstream`."""
    new = read(NEW / "site.conf").partition("\nserver {")[0] + "\n"
    if address == "mergese":        # theirs has the same name as ours
        return edit(new, [(*lines_of(new, one), "") for one in statements(new) if one.text == "upstream mergese"])
    lines = [line.text for one in statements(text) if one.text == f"upstream {address}" for line in one.inner]
    return new.replace("server 127.0.0.1:8765;", ";\n    ".join(lines or [f"server {address}"]) + ";")


def converted(text, path):
    """The operator's file, but MergeSE's part of it comes from MergeSE's own files now."""
    pattern, changes = leads_to_mergese(text), []
    for server in servers(text):
        ways = [pattern.fullmatch(line.text) for one in server.inner if one.text == "location /" for line in one.inner]
        way = next(filter(None, ways), None)
        if not way:
            continue
        if not changes:
            start = lines_of(text, server)[0]
            changes.append((start, start, first_lines(text, way[1])))
        gone = old_part(text, server, path)
        last = max(one.start for one in gone if one.inner is not None)      # own locations stay in front of it, and win
        for one in gone:
            start, end = lines_of(text, one)
            new = f"    {INCLUDE};\n" if text[start:end].endswith("\n") else f"{INCLUDE};"
            changes.append((start, end, new if one.start == last else ""))
    if not changes:
        fail(f"{path} has no `location /` that passes all requests on to MergeSE. {GUIDE} Nothing has been changed "
             "so far.")
    text = edit(text, changes)
    # The limits and the address of older versions, if nothing uses them any more
    found, unused = statements(text), []
    for one in found:
        name = re.fullmatch(r"limit_(?:req|conn)_zone .* zone=(mergese_\w+):.*|upstream (mergese_\w+)", one.text)
        if name and not any(re.search(rf"\b{name[1] or name[2]}\b", other.text) for other in found if other is not one):
            unused.append((*lines_of(text, one), ""))
    return with_http2(re.sub(r"\n[ \t]*\n([ \t]*\n)+", "\n\n", edit(text, unused)).strip("\n") + "\n")


def renamed(text, name, path):
    """The operator's file for another address."""
    ours = servers(text)
    names = {word for server in ours for one in server.inner if one.text.startswith("server_name ")
             for word in one.text.split()[1:]}
    if name in names:
        return text
    if len(names) != 1:
        fail(f"In {path}, MergeSE has {'these names: ' + ', '.join(sorted(names)) if names else 'no name'}. Write "
             f"{name} there yourself, behind `server_name`. Then run this again. Nothing has been changed so far.")
    old, = names
    pattern, changes = re.compile(rf"(?<![\w.-]){re.escape(old)}(?![\w.-])"), []
    for one in statements(text):
        if re.match(r"(server_name|if|return|rewrite) ", one.text) and \
                (old != "_" or any(server.start < one.start < server.end for server in ours)):
            end = one.end if one.inner is None else text.index("{", one.start)
            changes.append((one.start, end, pattern.sub(name, text[one.start:end])))
    return edit(text, changes)


def with_http2(text):
    """Browsers load a page of many small files faster with HTTP/2. Certbot does not switch it on."""
    return re.sub(r"^(\s*listen .*\bssl)( ipv6only=on)?(; # managed by Certbot)$", r"\1 http2\2\3", text, flags=re.M)


# ---- what visitors get -------------------------------------------------------

ANY_CERTIFICATE = ssl.create_default_context()      # this machine asks itself
ANY_CERTIFICATE.check_hostname = False
ANY_CERTIFICATE.verify_mode = ssl.CERT_NONE


def doors(blocks):
    """Where these `server` blocks let people in: [(is it https, name, address on this machine, port)]"""
    found = []
    for one in blocks:
        lines = [line.text.split() for line in one.inner]
        names = [name for words in lines if words[0] == "server_name" for name in words[1:]]
        name = next((name for name in names if re.fullmatch(r"\w[\w.-]*", name, re.ASCII)), "_")
        for words in [words for words in lines if words[0] == "listen"] or [["listen", "80"]]:
            there = re.fullmatch(r"(?:(\S+):)?(\d+)|(\S+)", words[1])
            address = (there[1] or there[3] or "*").strip("[]")
            address = {"*": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}.get(address, address)
            found.append(("ssl" in words, name, address, int(there[2] or 80)))
    return found


def link(door):
    https, name, _, port = door
    name = "<the address of this machine>" if name == "_" else name
    return f"http{'s' * https}://{name}{'' if port == (443 if https else 80) else f':{port}'}"


def answer(door, place):
    """(status, where it sends people), or None if nobody answers."""
    https, name, address, port = door
    name = "127.0.0.1" if name == "_" else name
    try:
        with socket.create_connection((address, port), timeout=10) as connection:
            client = http.client.HTTPConnection(name)
            client.sock = ANY_CERTIFICATE.wrap_socket(connection, server_hostname=name) if https else connection
            client.request("GET", place)
            response = client.getresponse()
            return response.status, response.getheader("Location")
    except (OSError, http.client.HTTPException):
        return None


def compare(before):
    """New settings must not let in people whom the old ones refused, nor lose the way from http to https."""
    for (door, place), old in before.items():
        if old and old[0] != 429 and old[0] < 500:
            new = answer(door, place)
            if new != old:
                old, new = (" ".join(str(part) for part in one or ["nothing"] if part) for one in (old, new))
                fail(f"With the new settings, {link(door)}{place} answers with {new}, and before with {old}. {GUIDE}")


# ---- changing something ------------------------------------------------------

def present(path):
    """What is in this place now, for put_back()."""
    if path.is_symlink():
        return {"link": os.readlink(path)}
    return {"text": read(path)} if path.exists() else None


def put_back():
    for name, old in json.loads(read(UNDO)).items():
        path = Path(name)
        if old and "text" in old:
            write(path, old["text"])
        else:
            path.unlink(missing_ok=True)
            if old:
                path.symlink_to(old["link"])
    UNDO.unlink()
    if nginx_works():
        print("nginx uses the settings from before again.", file=sys.stderr)


@contextlib.contextmanager
def all_or_nothing(*paths):
    """If anything goes wrong while these files are changed, nginx goes on with the old ones."""
    write(UNDO, json.dumps({str(path): present(path) for path in paths}), 0o600)
    try:
        yield
    except BaseException:
        put_back()
        raise
    UNDO.unlink()


def workers():
    """The processes of nginx that answer visitors. Those from before a reload stop, and get a longer name."""
    nginx = output("systemctl", "show", "--property=MainPID", "--value", "nginx").strip()
    return {line for line in output("ps", "--ppid", nginx, "-o", "pid=,args=").splitlines()
            if line.endswith("nginx: worker process")}


def nginx_works():
    """Let nginx read its settings again, and wait until it uses them."""
    old = workers()
    if not works("nginx", "-t") or not works("systemctl", "reload-or-restart", "nginx"):
        return False
    for _ in range(100):
        if not old & workers():
            return True
        time.sleep(0.1)
    # For example if another program has the port. systemctl does not say so.
    print("nginx goes on with its old settings. The end of /var/log/nginx/error.log should say why.", file=sys.stderr)
    return False


def use_settings():
    if not nginx_works():
        fail("nginx does not accept the new settings, see above.")


def came_with_nginx(path):
    """Is this the example page of Ubuntu, and has nobody changed it?"""
    if not path.exists():
        return False
    known = output("dpkg-query", "--show", "--showformat=${Conffiles}", "nginx-common")
    return hashlib.md5(path.read_bytes()).hexdigest() in known


def install(changes, site):
    """Write these files, {path: text}, and let nginx use them. The old ones are kept."""
    today = time.strftime("%Y-%m-%d-%H%M%S")
    copies = {path: SITE.with_name(f"{path.name}.{today}") if path == site else path.with_name(f"{path.name}.before")
              for path in changes if path.exists()}
    blocks = [one for one in statements(read(site)) if one.text == "server"]
    before = {(door, place): answer(door, place) for door in doors(blocks) for place in PLACES}
    with all_or_nothing(*changes, *copies.values(), LINK, EXAMPLE):
        for path, copy in copies.items():
            write(copy, read(path), path.stat().st_mode & 0o777)
        for path, text in changes.items():
            write(path, text)
        if site not in files_of_nginx():
            LINK.unlink(missing_ok=True)
            LINK.symlink_to(site)
        if not blocks and came_with_nginx(EXAMPLE):
            EXAMPLE.unlink()
        use_settings()
        compare(before)
    for path, copy in copies.items():
        if path == site:
            print(f"Your old nginx settings are in {copy}. This shows what is different now:\n    diff {copy} {site}")
        else:
            print(f"{path} is new. If you had changed it, your version is in {copy.name}")


def get_certificate(site, name, email):
    """Certbot adds the lines for https to the file. A certificate that is still valid stays."""
    with all_or_nothing(site):
        write(site, renamed(read(site), name, site))
        use_settings()
        # If somebody stops this script, certbot still puts its own things in order, and we wait for that. So no signal
        # may come between its start and the line that waits.
        signal.pthread_sigmask(signal.SIG_BLOCK, STOPS)
        with subprocess.Popen(["certbot", "--nginx", "-d", name, "--non-interactive", "--agree-tos", "--redirect",
                               "--keep-until-expiring", *(["-m", email] if email else [])],
                              preexec_fn=lambda: signal.pthread_sigmask(signal.SIG_UNBLOCK, STOPS)) as certbot:
            signal.pthread_sigmask(signal.SIG_UNBLOCK, STOPS)
            certbot.wait()
        if certbot.returncode:
            fail(f"There is no certificate for {name}, see above. Does its DNS record point to this machine?")
        write(site, with_http2(read(site)))
        use_settings()


# ---- the script --------------------------------------------------------------

def public_name(written):
    """Many people copy it from the browser, with https:// in front and a slash behind it."""
    name = re.sub(r"[/:?#].*", "", re.sub(r"^[a-z]+://", "", written.lower())).rstrip(".")
    if not re.fullmatch(r"([a-z0-9]([a-z0-9-]*[a-z0-9])?\.)+[a-z][a-z0-9-]*", name):
        fail(f'--domain needs the public name of this server, such as mergese.example.edu, not "{written}".', 2)
    if name != written.lower():
        fail(f"--domain needs only the name of this server. Try: --domain {name}", 2)
    return name


def read_options():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--domain", metavar="NAME",
                        help="public address of this server. Its DNS record must already point here")
    parser.add_argument("--email", metavar="ADDRESS",
                        help="where Let's Encrypt can reach you (needed the first time you use --domain)")
    parser.add_argument("--replace-nginx", action="store_true",
                        help="bring a file from 2.0.0 or older up to date. Your own lines stay, and so does a copy")
    parser.add_argument("--check", action="store_true", help="only see whether this would work with these options")
    options = parser.parse_args()
    if options.domain:
        options.domain = public_name(options.domain)
    if not os.access(NGINX.parent, os.W_OK):
        fail("This script changes the system, so it must run as root. Put sudo in front of it.")
    if options.domain and not options.email and not Path("/etc/letsencrypt/live", options.domain).is_dir():
        fail("--domain needs --email the first time: Let's Encrypt wants to know whom to write to.", 2)
    return options


def tell(site, is_new):
    """What people should know at the end."""
    text = read(site)
    if not has_include(text):
        print(f"Your nginx settings stay as they are: {site}")
        if "mergese_general" in text:
            print("They are from MergeSE 2.0.0 or older. With their limits, the page stays empty when several people "
                  "open it.")
        print("They do not use MergeSE's own settings, which updates improve. To change that, run this again with "
              "--replace-nginx.\nYour own lines stay, and so does a copy of the old file.")
    door = max(doors(servers(text)), default=None)
    if not door:
        return
    print(f"The address of the page: {link(door)}/")
    if not door[0]:
        print("To add https, run this again with --domain <name> --email <your address>.")
    status = (answer(door, "/api/health") or [0])[0]
    if is_new and status == 503:
        print(f"But MergeSE does not answer yet. nginx looks for it at the address after `upstream mergese` in {site}.")
    elif is_new and status not in (200, 401, 403):
        print("But another page answers there. Give MergeSE a name of its own with --domain, or remove the other page "
              f"from {LINK.parent}.")


def main():
    sys.stdout.reconfigure(line_buffering=True)         # so that its lines and those of certbot stay in order
    options = read_options()
    for number in STOPS:
        signal.signal(number, lambda *_: fail("This script was stopped."))
    if UNDO.exists():       # the last run was cut off in the middle
        put_back()

    # First find out everything, and only then change something.
    sites = [path for path in files_of_nginx()
             if any(":8765" in one.text or one.text == INCLUDE for one in statements(read(path)))]
    sites = list(dict.fromkeys(sites)) or [SITE.resolve()]
    if len(sites) > 1 and (options.domain or options.replace_nginx):
        fail(f"MergeSE's nginx settings are in more than one file: {', '.join(map(str, sites))}. This script can only "
             f"change one. {GUIDE} Nothing has been changed so far.")
    site, old = sites[0], read(sites[0])
    new = old or read(NEW / "site.conf")
    if options.replace_nginx and not has_include(new):
        new = converted(new, site)
    if options.domain:
        renamed(new, options.domain, site)
    if options.check:
        return
    for program, packages in ("nginx", "nginx"), ("certbot", "certbot python3-certbot-nginx"):
        if not shutil.which(program) and (program == "nginx" or options.domain):
            fail(f"{program} is not installed. Run this first: sudo apt-get install -y {packages}")
    if not (SITE.parent.is_dir() and LINK.parent.is_dir()):
        fail(f"This script needs nginx as Ubuntu and Debian install it, with {SITE.parent} and {LINK.parent}.")
    OURS.mkdir(exist_ok=True)
    changes = {OURS / name: read(NEW / name) for name in ("limits.conf", "server.conf")} | {site: new}
    changes = {path: text for path, text in changes.items() if read(path) != text}
    enabled = site in files_of_nginx()
    if (changes or not enabled or options.domain) and not nginx_works():
        fail("nginx does not work with the settings that it has now, see above. Correct that, then run this again.")
    if changes or not enabled:
        install(changes, site)
    if options.domain:
        get_certificate(site, options.domain, options.email)
    tell(site, not old)


if __name__ == "__main__":
    main()
