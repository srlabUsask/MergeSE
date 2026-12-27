# Security

MergeSE accepts files from people it does not know and computes with them. This page says what protects the
server and its visitors, what you have to switch on yourself, and what is left for you to do. Read it before you
let anybody else use your server.

- [Before you go public](#before-you-go-public): the short list
- [Who may use the server](#who-may-use-the-server)
- [API keys](#api-keys)
- [What people can upload](#what-people-can-upload)
- [What a job can do](#what-a-job-can-do)
- [Downloads from Hugging Face](#downloads-from-hugging-face)
- [Limits that keep the server usable](#limits-that-keep-the-server-usable)
- [In the browser](#in-the-browser)
- [What is stored about people](#what-is-stored-about-people)
- [What MergeSE does not do](#what-mergese-does-not-do)
- [If something happens](#if-something-happens)

---

## Before you go public

- [ ] Sign-in is on: `MERGESE_REQUIRE_AUTH=1`. `deploy/provision.sh` switches it on when it sets up a new server, and
      `deploy/install_service.py` always does. **Everywhere else it is off until you do that**, and then everybody who
      can reach the server can see and delete everybody's files.
- [ ] Cloudflare Turnstile keeps programs out (`MERGESE_TURNSTILE_SITE_KEY` and `MERGESE_TURNSTILE_SECRET`), or
      only people with a key get in (`MERGESE_DISABLE_ANON=1`).
- [ ] The page is served over https, by nginx with [MergeSE's settings](DEPLOY.md#the-settings-of-nginx). Port 8765
      cannot be reached from outside. Do not rely on `ufw` for that: Docker opens the ports of containers past it.
      `docker-compose.yml` therefore only opens the port for the machine itself.
- [ ] `MERGESE_ALLOW_LOCAL_PATHS` and `MERGESE_ALLOW_PICKLE_UPLOADS` are not set.
- [ ] The container cannot reach internal systems, see [What a job can do](#what-a-job-can-do).
- [ ] Your secrets are in `docker-compose.override.yml` or `/etc/mergese.env`, readable only by root
      (`chmod 600`), and in no repository.
- [ ] Somebody installs updates of MergeSE, Docker and the system, and gets the mail about the certificate.
- [ ] Your IT department knows about the server.

To check from another computer, with your own address:

```bash
curl -s https://mergese.example.edu/api/v1/config       # "require_auth": true
curl -s https://mergese.example.edu/api/jobs            # an error that asks who you are
curl -s --max-time 5 http://mergese.example.edu:8765/   # no answer
```

---

## Who may use the server

Without sign-in, MergeSE only listens on the computer it runs on, unless you tell it otherwise. That is right
for your own computer. Note that nginx or a published Docker port opens it to others.

With `MERGESE_REQUIRE_AUTH=1`, every request that reads or changes something needs a token:

| Who | Token | Where it comes from |
|---|---|---|
| Visitor of the page | Visitor token, valid for 24 hours | The page gets it by itself, after Cloudflare's check if you switched that on. It renews it for as long as the visitor's files are kept. |
| Script or colleague | API key, valid until you switch it off | You create it, see [API keys](#api-keys). |

Each visitor and each key sees only their own uploads, jobs and results. Those of others get the same answer as
something that does not exist.

A visitor token holds a random number and an expiry date, signed with a secret that only your server knows. The
browser keeps it. Whoever clears the data of their browser cannot get back to their files, and nobody can look
up whose they are.

**Turnstile.** Create a widget for your address in the [Cloudflare dashboard](https://dash.cloudflare.com/) under
Turnstile. Set both keys that you get there. Cloudflare then sees the address of every visitor.

**The way of the token.** It travels in a header, never in a cookie, so other web pages cannot act for a visitor.
The one exception is the live log, which also takes it as `?token=`, because browsers cannot send headers there.
For a download, the page first asks for a link that works for six hours and for one job, so that a large download can
be continued after a break. Anybody who gets hold of that link within this time can use it.

**Tokens in logs.** Such a token or link is part of an address, and web servers write addresses into their logs.
MergeSE leaves both out of its own log. With [MergeSE's settings](DEPLOY.md#the-settings-of-nginx), nginx also leaves
them out, except in two cases:

- When the machine itself has a problem, such as a full disk, the whole address is in `/var/log/nginx/error.log`.
- When somebody uses `http://` although the server has https, it is in `/var/log/nginx/access.log`. Such a request is
  not encrypted either, so always write `https://` in scripts.

Let only administrators read these logs.

## API keys

On the server:

```bash
# with Docker, in /opt/mergese
sudo docker compose exec mergese python server/manage_keys.py mint --email alice@example.edu
sudo docker compose exec mergese python server/manage_keys.py list
sudo docker compose exec mergese python server/manage_keys.py revoke cli_1a2b3c4d5e6f7a8b

# without Docker
sudo -u mergese .venv/bin/python server/manage_keys.py list
```

`mint` shows the key once. The server only stores a hash of it, so a lost key has to be replaced. `--tier approved`
allows more jobs, and `--daily-limit 500` sets the number of jobs per day for this key. [WEB.md](WEB.md#sign-in)
lists the limits of each tier. A key that you switch off stops working at once.

Whoever enters a key on the page stays signed in with it in this browser. On a shared computer, click the number of jobs
left at the top of the page afterwards, then *Forget the key in this browser*.

Without Docker, these commands do not read `/etc/mergese.env`. If you have set `MERGESE_ARTIFACTS` or `MERGESE_AUTH_DB`
there, write the same in front of the command. Otherwise it works on another list of keys, which the server does not
know: `sudo -u mergese env MERGESE_ARTIFACTS=/srv/mergese/artifacts .venv/bin/python server/manage_keys.py list`

To create keys over the network, set `MERGESE_ADMIN_TOKEN` to a long random text (`openssl rand -hex 32`):

```bash
curl -X POST https://mergese.example.edu/api/v1/keys -H "Authorization: Bearer $MERGESE_ADMIN_TOKEN" \
     -H "Content-Type: application/json" -d '{"email": "alice@example.edu", "tier": "key"}'
```

Without that setting, or with a wrong token, this address answers as if it did not exist.

---

## What people can upload

- **No files that can run code.** Weights are only accepted as safetensors, which hold nothing but numbers. Files
  in Python's pickle format (`.bin`, `.pt`, `.ckpt` and others) can run code when they are opened, so they are
  refused. Set `MERGESE_ALLOW_PICKLE_UPLOADS=1` only if you trust everybody who can upload.
- **Only what a model needs.** From a zip file, MergeSE unpacks the files it knows and nothing else. Links are
  refused, and so are names that lead out of the folder.
- **No zip bombs.** The number of files, their size and how far they were compressed are limited, both by what
  the zip file says and by what really comes out. Small files that would take up much memory are refused as well.
- **Checked at once.** Configuration, table of contents of the weights and every row of test data are checked
  during the upload. The server never loads the weights itself; only jobs do.
- **Nothing is left behind** when an upload is refused or cut off.

## What a job can do

Every job runs in a process of its own:

- It gets a fixed list of arguments. No text from a visitor reaches a shell or can become an option.
- It works in its own folder and gets none of the server's settings or secrets in its environment.
- It has limits for running time, computing time and the size of files, and ends together with the server.
- If memory runs out, Linux ends the job rather than the server.
- Models are never allowed to bring their own code (`trust_remote_code` is off).

**It is no wall, though.** A job runs as the same user as the server. If somebody found a way to take over
PyTorch or another library with a crafted model, they would have the rights of the server: they could read the
files of others and the account database. The wall around this is the container, so prefer Docker on a public
server, and run nothing else that matters on the same machine.

**Network.** Jobs need no network. Where the system allows it, MergeSE cuts them off. The log says at every
start whether it does: `Jobs run ... and no network`, or `... and access to the network`. **In Docker, the default
settings do not allow it.** Then a job that was taken over could reach whatever the container can reach. Limit
that with your firewall. On a cloud machine, at least block the address that gives out data about the machine:

```bash
sudo iptables -I DOCKER-USER -d 169.254.169.254 -j DROP     # gone after a restart, unless you save it
```

**Root in the container.** The server runs as root inside its container, because the volumes of existing
installations belong to root. This is not root on your machine, but it makes a weakness in Docker more
serious. Keep Docker up to date.

## Downloads from Hugging Face

People can name any public model or dataset on the Hugging Face Hub. The server downloads it in a separate
process, before the job starts and without the job's data.

- The server never opens an address that somebody gives it, so nobody can make it call another machine. From the address
  of a page on huggingface.co, it only takes the name of the model or dataset. All other addresses are refused.
- Models and datasets with their own program code are not run. If a model only exists as a `.bin` file, the job
  opens it in PyTorch's safe mode, which does not run code. That is why MergeSE needs PyTorch 2.6 or newer.
- A dataset can only bring files of its own. If its description points to other places, such as files on this server or
  addresses in your network, it is refused.
- Size and time are limited, and so is the disk space for all downloaded models.
- With sign-in, your own Hugging Face login is not used, and every job asks whether a model is open to everybody. So
  visitors cannot reach your private models, even if you have downloaded them on this machine before.

`MERGESE_HF_AUTO_PREFETCH=0` switches downloads off. Then nobody is asked, and visitors can use every model in the folder
of downloaded models (`HF_HOME`). Give such a server a folder of its own.

## Limits that keep the server usable

| What | Limit | Setting |
|---|---|---|
| Jobs of one visitor | 30 per day, 2 at a time | `MERGESE_ANON_DAILY_JOBS`, `MERGESE_ANON_MAX_ACTIVE` |
| Jobs of all | 2 at a time, 8 with those that wait | `MERGESE_MAX_CONCURRENT`, `MERGESE_MAX_QUEUE` |
| Length of a job | 1 hour. A job that would need several times as long is refused at once. | `MERGESE_WORKER_TIMEOUT_SEC` |
| One upload | 3 GB | `MERGESE_MAX_UPLOAD_BYTES` |
| All files of one visitor | 20 GB | `MERGESE_MAX_VISITOR_BYTES` |
| Free disk space that is never used | 2 GB | `MERGESE_MIN_FREE_BYTES` |
| Requests from one address | 30 per second, new jobs and uploads 2 per second | `deploy/nginx/limits.conf` |
| Memory, CPUs, processes | 6 GB, 3 CPUs, 512 | `docker-compose.yml` |

The first and the fifth need sign-in. [WEB.md](WEB.md#settings) describes all settings.

MergeSE cannot stop an attack with very many requests from many addresses. Your network or a service such as
Cloudflare has to do that. If you put one in front, read
[DEPLOY.md](DEPLOY.md#behind-another-proxy-or-cloudflare) first.

**Whose request is it?** nginx limits the requests of each address. MergeSE needs the address of a visitor for
Cloudflare's check and for its log. It takes it from the header `X-Forwarded-For`, but only if the request comes from an
address in `MERGESE_TRUSTED_PROXIES`. Anybody else could write anything into that header.

## In the browser

The server sends these headers with every answer: a content security policy that only allows scripts of the page
itself and Cloudflare's check, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, a referrer and a
permissions policy, and over https also `Strict-Transport-Security`. Do not add them in nginx as well.

Web pages at other addresses cannot read answers of the API, and the server refuses it if they want to start, upload or
delete something. The exceptions are `https://mergese.usask.ca`, a page that you develop at `http://localhost:5173`, and
those that you list in `MERGESE_CORS_ORIGINS`. A `*` in this setting stands for all web pages. Only use it with sign-in:
without it, every page that one of your visitors has open could read and delete all uploads and results.

There are two gaps:

- Only the browser knows which page a request comes from. It tells the server over https and on your own computer, but
  not over `http://` to another one. Old browsers, such as Safari before version 16.4, never tell. If others reach your
  server over `http://`, any page that they open can start jobs there. With sign-in it cannot, because it has no token.
- A page can let its own name lead to your server. Over https the browser refuses that, because the certificate is for
  another name. Over `http://` it takes MergeSE for a part of that page, and the page can read everything. With sign-in
  it cannot get at anybody's files, but it can do what every new visitor can: see the models that you offer, start jobs
  and download the results. `MERGESE_DISABLE_ANON=1` prevents that.

  Without sign-in, `python server/app.py` is safe from this as long as you do not change `MERGESE_HOST`, because it only
  answers at `localhost`, `127.0.0.1` and `[::1]`. In Docker or with gunicorn, MergeSE answers to every name.

Error messages hold no paths and no program code. Some name the version of PyTorch or Transformers on the server,
because a model may need another one. An unexpected error gives a number, and the details are in the server's log under
that number.

## What is stored about people

| What | Where | How long |
|---|---|---|
| Uploads, jobs, results and logs of jobs | `MERGESE_UPLOADS`, `MERGESE_ARTIFACTS` | 48 hours after their last use, or until the visitor deletes them |
| Number of jobs per visitor and day | the account database | 7 days |
| Email address of a key, if you gave one | the account database | Until you delete the database. Switching a key off keeps the entry. |
| Address, time and requested page | the logs of nginx and of the server | As long as you keep these logs. Docker keeps the last 100 MB. |

There are no names, passwords or cookies.

MergeSE tells nobody about its use, and stops the libraries that would do so in a job. The server only calls Hugging
Face, for the models and datasets that people name, and Cloudflare, if you switched its check on.

## What MergeSE does not do

- **https.** nginx does that, with a certificate from Let's Encrypt.
- **Scan files for viruses.** It only accepts files that hold numbers, text and tables.
- **Separate people as strictly as different machines would.** All jobs share one container. If you need more, run
  one server per group.
- **Copy its data to another place.** See [Backup](DEPLOY.md#backup).
- **Watch itself.** Let your monitoring ask `GET /api/health`.

## If something happens

- **The server is misused.** `MERGESE_DISABLE_ANON=1` lets only API keys in.
  [Add it to your settings](DEPLOY.md#settings) and start the server with them; running jobs end. Visitors can reach
  their files again as soon as you remove the setting, but not after 48 hours: then the files are deleted, as always.
- **A key got into the wrong hands.** [Switch it off](#api-keys) with `manage_keys.py revoke`.
- **The secret with which visitor tokens are signed may be known**, for example from a copy of your backup. Delete it
  and start the server again. Running jobs end, and all visitors get a new, empty workspace. API keys keep working.

  ```bash
  # with Docker, in /opt/mergese
  sudo docker compose exec mergese rm artifacts/_auth/signing.secret && sudo docker compose restart

  # without Docker
  sudo rm /opt/mergese/artifacts/_auth/signing.secret && sudo systemctl restart mergese
  ```

  If you have set `MERGESE_ARTIFACTS` or `MERGESE_AUTH_DB`, the file is next to your account database. If you have set
  `MERGESE_AUTH_SECRET`, change that instead.
- **You found a weakness in MergeSE.** Please do not describe it in public. If the
  [Security page](https://github.com/srlabUsask/MergeSE/security) of the repository offers "Report a vulnerability", use
  that. Otherwise open an issue that only asks how to reach the maintainers in private.
