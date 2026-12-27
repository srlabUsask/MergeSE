# Run MergeSE on a server

This page is for the person who sets up MergeSE for a group, a class or the public, and keeps it running. To try
it on your own computer, [WEB.md](WEB.md#run-it-on-your-own-computer) is enough.

On the server, MergeSE runs in a Docker container that only the machine itself can reach. nginx stands in front of
it and serves the page to everybody, over https.

- [What you need](#what-you-need)
- [Install](#install)
- [Settings](#settings)
- [Day to day](#day-to-day)
- [Update](#update)
- [Update from 0.2.0 or 2.0.0](#update-from-020-or-200)
- [Go back to the version before](#go-back-to-the-version-before)
- [Backup](#backup)
- [When something goes wrong](#when-something-goes-wrong)
- [The settings of nginx](#the-settings-of-nginx)
- [With your own certificate](#with-your-own-certificate)
- [Behind another proxy or Cloudflare](#behind-another-proxy-or-cloudflare)
- [Without Docker](#without-docker)

---

## What you need

| | At least | Better |
|---|---|---|
| System | Ubuntu 22.04 or 24.04 LTS, used for nothing else that matters | |
| CPUs | 2 | 4 or more |
| Memory | 4 GB | 8 GB or more |
| Disk | 40 GB | 80 GB or more |

A job on models of the size of CodeBERT needs 1 to 3 GB of memory. By default, two jobs run at the same time. On a
machine with 4 GB, [let only one run](#fit-it-to-the-machine). Jobs use the CPU: the Docker image does not support
graphics cards.

The machine must be able to reach the internet, to install MergeSE and to download models from Hugging Face.

---

## Install

### 1. Create the machine

On OpenStack, for example:

1. Choose an Ubuntu image, a size from the table above, and your SSH key.
2. Choose a security group that lets in TCP port 22 (SSH, if possible only from your own network), 80 and 443.
3. Give the machine a floating IP address.

### 2. Run the script

```bash
sudo apt-get update && sudo apt-get install -y git
sudo git clone https://github.com/srlabUsask/MergeSE.git /opt/mergese
sudo /opt/mergese/deploy/provision.sh
```

This installs Docker and nginx, opens the firewall for ports 22, 80 and 443, and builds and starts MergeSE. It takes
several minutes. In the end it prints the address of the page. If the firewall of the machine is already on, the script
only opens ports 80 and 443.

The script switches sign-in on. Nobody has to register or type anything for that: the page gets a token for each
visitor by itself, and every visitor sees only their own models and jobs. Without it, everybody who can reach the
server could see, download and delete the files of all others. If you have tried MergeSE on this machine before, without
sign-in, the files from then are not listed any more.

You can also let the machine do all of this when it starts for the first time: paste
[deploy/cloud-init.yaml](../deploy/cloud-init.yaml) as user data when you create it.

### 3. Add https

1. Create a DNS record (type A) that points your address, for example `mergese.example.edu`, to the machine.
2. When it works, run the script once more:

```bash
sudo /opt/mergese/deploy/provision.sh --domain mergese.example.edu --email you@example.edu
```

This gets a certificate from Let's Encrypt, which then renews itself. Visitors who come over http are sent on to https.
If you already have a certificate, see [With your own certificate](#with-your-own-certificate).

### 4. Look whether it works

```bash
curl https://mergese.example.edu/api/health        # {"ok":true,"version":"2.1.0"}
```

Then open the page and run one of the examples on it.

### 5. Before you give the address to others

Go through the list in [SECURITY.md](SECURITY.md#before-you-go-public).

---

## Settings

Your settings belong into `/opt/mergese/docker-compose.override.yml`. The script creates this file on a new server.
Docker reads it together with `docker-compose.yml`, and updates leave it alone. Do not change `docker-compose.yml`
itself: the next update would stop because of it.

```yaml
services:
  mergese:
    environment:
      MERGESE_REQUIRE_AUTH: "1"
      MERGESE_TURNSTILE_SITE_KEY: "0x4AAAAAAA..."
      MERGESE_TURNSTILE_SECRET: "0x4AAAAAAA..."
      MERGESE_ANON_DAILY_JOBS: "50"
```

After a change:

```bash
cd /opt/mergese
sudo chmod 600 docker-compose.override.yml      # it can hold secrets
sudo docker compose config                      # shows both files together, and complains about mistakes
sudo docker compose up -d                       # restarts the server with the new settings
```

`docker compose restart` is not enough, because it keeps the old settings. A restart ends running jobs. The
page tells their owners to start them again.

[WEB.md](WEB.md#settings) lists all settings.

### Fit it to the machine

`docker-compose.yml` is made for 4 CPUs and 8 GB. For other sizes, put this into your own file:

| Machine | `cpus` | `mem_limit` | `MERGESE_MAX_CONCURRENT` |
|---|---|---|---|
| 2 CPUs, 4 GB | `2` | `3500m` | `"1"` |
| 4 CPUs, 8 GB | `3.0`, already set | `6g`, already set | `"2"`, already set |
| 8 CPUs, 16 GB | `7` | `14g` | `"4"` |

```yaml
services:
  mergese:
    cpus: 7
    mem_limit: 14g
    environment:
      MERGESE_MAX_CONCURRENT: "4"
      MERGESE_MAX_QUEUE: "16"
```

`cpus` must not be more than the machine has, or Docker refuses to start the container. Leave some memory to the
system, and plan 3 GB for each job that runs at the same time.

On a small disk, also lower what one visitor may keep (`MERGESE_MAX_VISITOR_BYTES`, 20 GB). Models from Hugging Face
need no attention: when the disk gets full, the ones that nobody used for the longest time are deleted.

### Let in only one network

Everybody who can reach the machine can open the page. To let in only the people in your own network, add two lines to
`/etc/nginx/sites-available/mergese`, above the line that begins with `include /etc/nginx/mergese/server.conf`:

```nginx
    allow 192.0.2.0/24;           # your network
    deny  all;

    include /etc/nginx/mergese/server.conf;
```

`sudo nginx -t && sudo systemctl reload nginx` checks the file and starts to use it. Updates of MergeSE leave it alone.

### Offer your own models

Put each model into a folder of its own, for example `/srv/models/my_clone_detector` with `config.json`,
`model.safetensors` and the tokenizer files. Then all visitors find them in the library:

```yaml
services:
  mergese:
    environment:
      MERGESE_CHECKPOINTS: /data/checkpoints
    volumes:
      - /srv/models:/data/checkpoints:ro
```

Most of the ready-made examples on the page need the clone detectors from the paper there, in folders called
`codebert_bcb`, `codebert_clcdsa`, `graphcodebert_bcb`, `unixcoder_bcb`, `unixcoder_clcdsa` and `unixcoder_crosslang`.
The page shows an example as soon as its models exist.

---

## Day to day

Run these in `/opt/mergese`:

| What you want | Command |
|---|---|
| See whether it runs | `sudo docker compose ps` should say `healthy`. |
| Read the log | `sudo docker compose logs --tail 100 -f` |
| Stop it, and start it again | `sudo docker compose stop`, `sudo docker compose up -d` |
| Create an API key | See [SECURITY.md](SECURITY.md#api-keys). |
| See what fills the disk | `df -h` and `sudo docker system df -v` |
| Delete what earlier versions left | `sudo docker image prune` |

Uploads, results and accounts are kept in Docker volumes. They survive all of these commands. **Only
`docker compose down -v` deletes them.**

**Monitoring.** `GET /api/health` answers with status 200 and `"ok": true` as long as the server works. Let your
monitoring ask `https://<your address>/api/health`. It needs no token and costs the server nothing.

---

## Update

Jobs that run during an update are lost, and their owners have to start them again. Everything else stays.

```bash
cd /opt/mergese
sudo docker tag mergese:latest mergese:before      # the way back
sudo git pull --ff-only
sudo ./deploy/provision.sh
```

The script builds the new version while the old one still runs, and then changes over. Your settings and the firewall
stay as they are. In the settings of nginx, your address, https and who can open the page stay, too. The script only
replaces the files that [belong to MergeSE](#the-settings-of-nginx).

Do this for every new version of MergeSE. `sudo docker compose build --pull` before the last command also gets the
newest security fixes for the system inside the container. The machine itself needs updates, too:
`sudo apt-get update && sudo apt-get upgrade`.

---

## Update from 0.2.0 or 2.0.0

The first update from one of these versions needs a few more steps, because your settings move to a file of their own.
Visitors and API keys stay, and so do uploads from 2.0.0. Tell people who still need a result to download it before.

A server that says 0.2.0 can be either of the two, because the tag v2.0.0 still has the old number in it. The first step
shows which one you have: it is 2.0.0 if the answer starts with `v2.0.0`.

These are the steps for a server with Docker. Without Docker,
[other steps](#update-from-020-or-200-without-docker) are needed.

**1. Keep the way back open.**

```bash
cd /opt/mergese
sudo git describe --tags --always                  # which version this is; write it down
sudo docker tag mergese:latest mergese:before
```

**2. Save your accounts and settings.** If you never switched sign-in on, there are no accounts, and the second
command says that it could not find the folder. That is all right.

```bash
sudo mkdir -p -m 700 /root/mergese-backup
sudo docker cp mergese:/app/artifacts/_auth /root/mergese-backup/
sudo cp docker-compose.yml /etc/nginx/sites-available/mergese /root/mergese-backup/
```

**3. Move your settings.** This shows what you changed in `docker-compose.yml`. Your lines start with a `+`:

```bash
sudo git diff docker-compose.yml
```

If it shows nothing, go on with step 4. Otherwise, write these lines into a new file
`/opt/mergese/docker-compose.override.yml`, as shown under [Settings](#settings). Take special care of
`MERGESE_REQUIRE_AUTH`: if you had set it to 1 and it gets lost here, your server is open to everybody. Then put the
original back:

```bash
sudo chmod 600 docker-compose.override.yml
sudo git checkout docker-compose.yml
```

**4. Update.** Get the new version first and then run its script. The old script would install old settings for
nginx, and with those the new page stays empty when several people open it.

```bash
sudo git pull --ff-only
sudo ./deploy/provision.sh --replace-nginx
```

`--replace-nginx` also brings the settings of nginx up to date. Older versions wrote all of them into your own file,
`/etc/nginx/sites-available/mergese`. The script removes from it what MergeSE had written, because those settings are in
[files of their own](#the-settings-of-nginx) now. Your address, https and all lines that you have added stay. If you had
changed one of MergeSE's lines, such as a limit, MergeSE's value counts again. A copy of the old file is kept, and the
script prints a command that shows what is different.

The script also looks whether the server answers as before. If it would let in people whom it refused before, or if http
no longer led to https, nginx goes on with the old settings, and the script says so.

**5. Check.**

```bash
curl -s http://127.0.0.1:8765/api/health                                   # says the new version
sudo docker compose logs | grep "Sign-in"                                  # is it on, as before?
sudo docker compose exec mergese python server/manage_keys.py list         # your API keys
```

Then open the page and run an example.

**What else is different**

- If your API keys are gone, they were lost before the update: the old versions deleted their accounts when nobody had
  started a job or used a key for 48 hours. [Create new ones](SECURITY.md#api-keys).
- Jobs from before the update and their results are not listed any more. Older versions only remembered them until the
  next restart.
- Uploads from 0.2.0 are not listed any more if sign-in is on, because that version did not record whose they are. People
  have to upload them again. The old ones are deleted when their time is up.
- Models that the old version downloaded stay in use, but MergeSE does not delete them when the disk gets full. It only
  deletes what it has downloaded itself since the update. This lists the old ones with their size:

  ```bash
  sudo docker compose exec mergese find /data/hf/hub -maxdepth 1 -name 'models--*' \
      ! -exec test -e {}/.mergese \; -exec du -shL {}/blobs \;
  ```

  If you need the space, `sudo docker compose exec mergese hf cache rm model/microsoft/codebert-base` deletes the one in
  `models--microsoft--codebert-base`. Do not delete the folder by hand: its large files are in another one. MergeSE
  downloads the model again when somebody needs it. Without Docker, look in `/opt/mergese/.cache/huggingface/hub`, and
  use `sudo -H -u mergese .venv/bin/hf cache rm`.

---

## Go back to the version before

This needs the image that you kept with `docker tag` before the update. Without Docker, see
[the way back](#the-way-back-without-docker).

```bash
cd /opt/mergese
sudo git checkout v2.0.0                           # the version that you wrote down
sudo docker tag mergese:before mergese:latest
sudo docker compose up -d
```

The old version finds uploads, visitors and API keys as they are now, and it works with the new settings for nginx. Only
people who use an API key on the page have to enter it there again. Do not stay on the old version for long, because it
can delete its own accounts. To return to the new one:

```bash
sudo git checkout main
sudo ./deploy/provision.sh
```

If the accounts are damaged, put back the copy that you saved:

```bash
sudo docker compose stop
sudo docker cp /root/mergese-backup/_auth mergese:/app/artifacts/
sudo docker compose start
```

---

## Backup

MergeSE deletes uploads and results 48 hours after they were last used, so there is little to save. What you would miss:

```bash
sudo mkdir -p -m 700 /root/mergese-backup
sudo docker cp mergese:/app/artifacts/_auth /root/mergese-backup/            # API keys, and the secret for tokens
sudo cp /opt/mergese/docker-compose.override.yml /root/mergese-backup/       # your settings
```

You can do this while the server runs. Treat the copy like a password. The section above shows how to put it back.

To save everything that visitors have on the server as well:

```bash
sudo docker run --rm --volumes-from mergese -v /root/mergese-backup:/backup mergese:latest \
    tar czf /backup/files.tar.gz /app/artifacts /app/uploads
```

---

## When something goes wrong

The log usually says what is wrong and what to do: `cd /opt/mergese && sudo docker compose logs --tail 50`, or
[without Docker](#without-docker) `journalctl -u mergese -n 50`.

| What you see | What to do |
|---|---|
| The browser cannot connect at all | Are ports 80 and 443 open, in the security group and in `sudo ufw status`? Does `systemctl status nginx` say `active`? |
| "MergeSE is not running at the moment" | nginx works, but the container does not. `sudo docker compose ps` and the log say why. |
| The log repeats an error that names a setting, `MERGESE_...` | It says what is wrong with it. Correct it in `docker-compose.override.yml`, then `sudo docker compose up -d`. |
| `range of CPUs is from 0.01 to 2.00` | The machine has fewer CPUs than `cpus` says. [Set it lower](#fit-it-to-the-machine). |
| `MergeSE could not be updated` | Your settings are in `docker-compose.yml`. [Move them](#update-from-020-or-200), step 3. |
| `address already in use` | Another program uses port 80 or 8765. `sudo ss -ltnp` shows which. |
| No certificate | The DNS record does not point to this machine yet, or port 80 is closed. Correct it and [run the script again](#3-add-https), with `--domain` and `--email`. |
| Jobs end because "the server ran out of memory" | Let fewer jobs run at the same time, or [give the container more memory](#fit-it-to-the-machine). |
| "The server does not have enough free disk space" | `df -h` shows how full the disk is. Lower `MERGESE_MAX_VISITOR_BYTES` or the time that files are kept, or get a larger disk. |
| "Hugging Face could not be reached" | The container needs https access to `huggingface.co`. If your network has a proxy, set `HTTPS_PROXY` in your settings. |
| "Too many requests from your network", for everybody | Another proxy stands in front of nginx. See [below](#behind-another-proxy-or-cloudflare). |
| Your own models do not appear in the library | Each needs [a folder of its own](#offer-your-own-models) with a `config.json`. If the server cannot read the folder that holds them, the log says so. |
| "The server had a problem", with a number | `sudo docker compose logs \| grep -A 40 <number>` shows the details, down to the line that names the error. Please [report it](https://github.com/srlabUsask/MergeSE/issues) with these lines. Leave out what follows: it can hold the addresses of visitors. |

---

## The settings of nginx

They are in two places:

| Where | What | Who changes it |
|---|---|---|
| `/etc/nginx/sites-available/mergese` | The address, https, and who can open the page | You. Updates leave this file alone. |
| `/etc/nginx/mergese/` | Limits, compression, error messages, logs | MergeSE. Every update replaces these files. |

Your own lines belong into the first file, into the `server` block with `include /etc/nginx/mergese/server.conf;`.
There, they hold for the whole page. If you write a `location` of your own, begin it with `location =` or `location ^~`,
because otherwise one of MergeSE's can win. This checks the file and starts to use it:

```bash
sudo nginx -t && sudo systemctl reload nginx
```

To change something that is in MergeSE's own files, such as a limit, copy the file to another place, change the copy,
and name the copy in the `include` line. Updates then no longer improve this part.

### By hand

`deploy/install_nginx.py` writes all of these files, also as a part of `deploy/provision.sh`. With `--replace-nginx`, it
brings a file from 2.0.0 or older up to date. If it says that it cannot do that with your file, do it yourself:

1. Run the script without `--replace-nginx`. It then puts MergeSE's own files into `/etc/nginx/mergese/`, and leaves
   yours alone.
2. Copy your file to `/root`, so that you can get back.
3. In the `server` block that leads to MergeSE, delete the `location` blocks that came from MergeSE, and the lines that
   begin with `limit_`, `gzip`, `proxy_` or `client_max_body_size`. Write `include /etc/nginx/mergese/server.conf;` in
   their place.
4. Outside of this block, delete the lines that begin with `limit_` and the `upstream` block. Write this in their place,
   above the `server` block:

   ```nginx
   include /etc/nginx/mergese/limits.conf;
   upstream mergese {
       server 127.0.0.1:8765;
   }
   ```

5. Run `sudo nginx -t && sudo systemctl reload nginx`. Then look whether the page still answers over https, and only to
   the people who may open it.

---

## With your own certificate

[Run the script](#2-run-the-script), but not with `--domain`: then it would get a certificate from Let's Encrypt.
Afterwards, in `/etc/nginx/sites-available/mergese`, replace the two lines `listen 80;` and `server_name _;` by these,
with your own address and files:

```nginx
    listen 443 ssl http2;
    server_name mergese.example.edu;
    ssl_certificate     /etc/ssl/certs/mergese.pem;        # with all certificates in between
    ssl_certificate_key /etc/ssl/private/mergese.key;
```

and add this at the end of the file:

```nginx
server {
    listen 80;
    server_name mergese.example.edu;
    return 301 https://$host$request_uri;
}
```

`sudo nginx -t && sudo systemctl reload nginx` checks the file and starts to use it. Updates leave it alone.

---

## Behind another proxy or Cloudflare

nginx limits how many requests come from one address. If another proxy stands in front of it, all visitors seem to
have the address of that proxy, and share one limit. Tell nginx where to find the real address:

```nginx
# /etc/nginx/conf.d/real-address.conf
set_real_ip_from 10.0.0.5;            # your proxy; one line for each address or network
real_ip_header   X-Forwarded-For;
```

Then run `sudo nginx -t && sudo systemctl reload nginx`. Only name addresses that you trust: they can claim that a
request comes from anywhere.

**Cloudflare.** Turnstile, the check for visitors, works without Cloudflare's proxy, so leave the DNS record on "DNS
only". The proxy refuses uploads of more than 100 MB on the plans Free and Pro, and most models are larger. If your plan
allows more and you want to use the proxy, set SSL/TLS to "Full (strict)" and tell nginx Cloudflare's addresses:

```bash
for network in $(curl -fsS https://www.cloudflare.com/ips-v4) $(curl -fsS https://www.cloudflare.com/ips-v6); do
    echo "set_real_ip_from $network;"
done | sudo tee /etc/nginx/conf.d/real-address.conf
echo "real_ip_header CF-Connecting-IP;" | sudo tee -a /etc/nginx/conf.d/real-address.conf
sudo nginx -t && sudo systemctl reload nginx
```

**Another web server instead of nginx.** [deploy/nginx/server.conf](../deploy/nginx/server.conf) shows what it has to
do: https, limits per address, no limit and no buffer for uploads, and ten minutes of patience. It must send the headers
`Host`, `X-Forwarded-For` and `X-Forwarded-Proto`. Add its address to `MERGESE_TRUSTED_PROXIES`, or MergeSE does not
believe the last two: in its log, and for Cloudflare's check, all visitors then have the address of the web server. The
logs of the web server should not show what follows a `?` in an address, because that can be a token. Do not use
`deploy/provision.sh` on this machine, because it installs nginx. To update, run `sudo git pull --ff-only` and then
`sudo docker compose up -d --build`.

---

## Without Docker

For machines on which you cannot use Docker. The files of visitors are less well protected this way, see
[SECURITY.md](SECURITY.md#what-a-job-can-do).

```bash
sudo apt-get update && sudo apt-get install -y git python3-venv nginx certbot python3-certbot-nginx
sudo useradd --system --home-dir /opt/mergese --shell /usr/sbin/nologin mergese
sudo git clone https://github.com/srlabUsask/MergeSE.git /opt/mergese
sudo chown -R mergese: /opt/mergese
cd /opt/mergese
sudo -H -u mergese python3 -m venv .venv
sudo -H -u mergese .venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
sudo -u mergese mkdir checkpoints                                # for models that you offer to everybody
sudo ./deploy/install_service.py
sudo ./deploy/install_nginx.py --domain mergese.example.edu --email you@example.edu
```

`install_service.py` installs MergeSE as a service that starts with the machine. It ends with
`MergeSE is running on 127.0.0.1:8765. Sign-in is on.`

`install_nginx.py` puts nginx in front of it, and gets a certificate from Let's Encrypt. The DNS record of your address
must already point to the machine. If it does not, or if you have [your own certificate](#with-your-own-certificate),
leave out both options. The page is then served over http. You can run the script again at any time.

Your settings belong in `/etc/mergese.env`, one per line, for example `MERGESE_MAX_CONCURRENT=1`. Only root can read
this file, so it may hold passwords. [WEB.md](WEB.md#settings) lists all settings.

| What you want | Command |
|---|---|
| Read the log | `journalctl -u mergese -f` |
| Use changed settings | `sudo systemctl restart mergese` |
| Limit the memory, or change something else in the service | `sudo systemctl edit mergese` |
| Manage API keys | `cd /opt/mergese && sudo -u mergese .venv/bin/python server/manage_keys.py list`, see [SECURITY.md](SECURITY.md#api-keys) |
| Offer your own models | Put them into `/opt/mergese/checkpoints`, one folder for each. |

There must be exactly one server process. `mergese.service` takes care of that. If you start MergeSE in another way, use
the same command: `gunicorn -c python:server.gunicorn_conf server.app:app`

### Update without Docker

Jobs that run during an update are lost. `stat` finds out who owns the folder, because git and pip have to run as this
user.

```bash
cd /opt/mergese
sudo systemctl stop mergese
sudo -H -u "$(stat -c %U .git)" git pull --ff-only
sudo -H -u "$(stat -c %U .venv)" .venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
sudo ./deploy/install_service.py
sudo ./deploy/install_nginx.py
```

Your settings stay, and so does what you changed with `systemctl edit`. In the settings of nginx, only the files are
replaced that [belong to MergeSE](#the-settings-of-nginx).

### Update from 0.2.0 or 2.0.0 without Docker

These versions had your settings in the service file. Now they are in `/etc/mergese.env`, and the script moves them
there.

**1. Save your accounts and the old service file.** If you never switched sign-in on, there are no accounts, and `cp`
says that `_auth` does not exist. That is all right.

```bash
cd /opt/mergese                                                     # or where your copy of MergeSE is
sudo -H -u "$(stat -c %U .git)" git describe --tags --always        # which version this is; write it down
sudo systemctl stop mergese
sudo mkdir -p -m 700 /root/mergese-backup
sudo cp -a artifacts/_auth /root/mergese-backup/                    # or _auth in the folder MERGESE_ARTIFACTS
sudo cp -L /etc/systemd/system/mergese.service /root/mergese-backup/
```

**2. Update.** The guide for these versions said to write your settings into `deploy/mergese.service`, and with changes
in that file, `git pull` stops. The first two commands make sure that the service has a copy of its own, and then put
back the original. The command `mergese` in `.venv` is removed, because it would stay the old version. The server does
not use it.

```bash
sudo cp --remove-destination /root/mergese-backup/mergese.service /etc/systemd/system/
sudo -H -u "$(stat -c %U .git)" git checkout deploy/mergese.service
sudo -H -u "$(stat -c %U .git)" git pull --ff-only
sudo -H -u "$(stat -c %U .venv)" .venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
sudo -H -u "$(stat -c %U .venv)" .venv/bin/pip uninstall -y mergese
sudo ./deploy/install_service.py
```

In the end, the script must say `Sign-in is on.` If your server was open to everybody before, it is not any more, and
the script says how to change that. If the old service file has lines of your own that are no settings, the script stops
and says what to do with them. Until then, the server stays stopped.

**3. Bring the settings of nginx up to date.** With the old ones, the page stays empty when several people open it.
[Step 4 above](#update-from-020-or-200) says what this command changes.

```bash
sudo ./deploy/install_nginx.py --replace-nginx
```

**4. Check.**

```bash
curl -s http://127.0.0.1:8765/api/health                            # says the new version
sudo cat /etc/mergese.env                                           # your settings
sudo -u mergese .venv/bin/python server/manage_keys.py list         # your API keys, see SECURITY.md
```

The list "What else is different" [above](#update-from-020-or-200) is true here, too.

### The way back without Docker

```bash
cd /opt/mergese
sudo systemctl stop mergese
sudo -H -u "$(stat -c %U .git)" git checkout v2.0.0                 # the version that you wrote down
sudo cp /root/mergese-backup/mergese.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl start mergese
```

The old version reads its settings from the old service file. People who use an API key on the page have to enter it
there again. If the accounts are damaged, put back your copy before the last command:
`sudo cp -a /root/mergese-backup/_auth artifacts/`

To return to the new version, run `git checkout main` in the same way, and then `sudo ./deploy/install_service.py`.
