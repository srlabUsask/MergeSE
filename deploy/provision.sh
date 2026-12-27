#!/usr/bin/env bash
# Set up MergeSE on an Ubuntu machine: Docker, the MergeSE container, nginx in front of it, and a firewall.
# With --domain it also gets a certificate from Let's Encrypt, so that the page is served over https.
# A new server starts with sign-in on, so that every visitor sees only their own files.
#
# Run it again to update MergeSE, or to add https later. It then leaves alone
#   - your settings in docker-compose.override.yml,
#   - the firewall,
#   - your settings of nginx in /etc/nginx/sites-available/mergese: the address, https, and who can open the page.
# docs/DEPLOY.md describes each step.
#
# Usage:
#   sudo ./provision.sh
#   sudo ./provision.sh --domain mergese.example.edu --email you@example.edu
#
# Options:
#   --domain <name>   Public address of this server. Its DNS record must already point here.
#   --email  <addr>   Where Let's Encrypt can reach you (needed the first time you use --domain).
#   --replace-nginx   Bring nginx settings from 2.0.0 or older up to date. Your own lines stay, and so does a copy.
#   --repo   <url>    Git repository to install (default: the public MergeSE repository).
#   --dir    <path>   Where to install (default: /opt/mergese).

set -euo pipefail

REPO="https://github.com/srlabUsask/MergeSE.git"
DIR="/opt/mergese"
DOMAIN=""
NGINX=()

fail() {
    echo "Error: $1" >&2
    exit "${2:-1}"
}

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) sed -n '2,/^$/ s/^# \{0,1\}//p' "$0"; exit 0 ;;
        --replace-nginx) NGINX+=("$1"); shift; continue ;;
        --domain|--email|--repo|--dir) [ -n "${2:-}" ] || fail "$1 needs a value." 2 ;;
        *) fail "There is no option $1. See --help." 2 ;;
    esac
    case "$1" in
        --domain) DOMAIN="$2"; NGINX+=("$1=$2") ;;
        --email)  NGINX+=("$1=$2") ;;
        --repo)   REPO="$2" ;;
        --dir)    DIR="$2" ;;
    esac
    shift 2
done

[ "$(id -u)" -eq 0 ] || fail "This script changes the system, so it must run as root. Put sudo in front of it."
# Say now what is wrong with the options for nginx, and not after everything else is done.
CHECK="$(dirname "$0")/install_nginx.py"
[ ! -e "$CHECK" ] || python3 "$CHECK" --check "${NGINX[@]}"

# Once nginx passes visitors on to MergeSE, this server is in use. Then somebody has decided about its firewall, and
# with sign-in, its visitors would no longer see their files.
IS_NEW=1
if grep -qsE '^[^#]*(:8765|/nginx/mergese/server\.conf)' /etc/nginx/nginx.conf /etc/nginx/conf.d/*.conf \
        /etc/nginx/sites-enabled/* /etc/nginx/sites-available/mergese; then
    IS_NEW=""
fi

APT_CONFIG="$(mktemp)"
trap 'rm -f "$APT_CONFIG"' EXIT

export DEBIAN_FRONTEND=noninteractive
# A new machine often installs updates by itself when it has just started. Wait for that, also in Docker's own script.
export APT_CONFIG
echo 'DPkg::Lock::Timeout "300";' > "$APT_CONFIG"
update_package_lists() {
    local said try
    for try in $(seq 60); do
        said="$(LC_ALL=C apt-get update 2>&1)" && return
        [[ "$said" == *"Could not get lock"* ]] || break
        [ "$try" -gt 1 ] || echo "Another program is just updating this machine. Waiting for it."
        sleep 5         # for these lists, apt-get cannot wait by itself
    done
    fail "The lists of packages could not be updated.
$said"
}

echo "[1/6] Installing packages"
update_package_lists
apt-get install -y ca-certificates curl git ufw nginx python3 ${DOMAIN:+certbot python3-certbot-nginx} \
    || fail "The packages could not be installed, see above. Nothing else has been changed."

echo "[2/6] Installing Docker"
if ! command -v docker >/dev/null 2>&1; then
    curl -fsSL https://get.docker.com | sh
fi
systemctl enable --now docker
docker compose version >/dev/null 2>&1 || fail "Docker is installed, but its Compose plugin is not. Install the \
package docker-compose-v2 (or docker-compose-plugin, if Docker came from docker.com). Then run this script again."

echo "[3/6] Setting up the firewall"
if [ -z "$IS_NEW" ]; then
    echo "This server is not new, so its firewall stays as it is."
else
    # If a firewall is already on, somebody has decided who can log in.
    if ! grep -q "Status: active" <<< "$(LC_ALL=C ufw status)"; then
        ufw allow OpenSSH || ufw allow 22/tcp
        ufw --force enable
    fi
    ufw allow 80/tcp
    ufw allow 443/tcp
fi

echo "[4/6] Getting MergeSE into $DIR"
if [ -d "$DIR/.git" ]; then
    git -C "$DIR" pull --ff-only || fail "MergeSE could not be updated, see above. If it names docker-compose.yml: \
your own settings are in that file. Move them to docker-compose.override.yml, as described in \
$DIR/docs/DEPLOY.md under \"Settings\". Then run this script again."
else
    git clone "$REPO" "$DIR"
fi

echo "[5/6] Building and starting the container"
cd "$DIR"
OWN="docker-compose.override.yml"
if [ -n "$IS_NEW" ] && [ ! -e "$OWN" ]; then
    {
        echo "# The settings of this server. Updates of MergeSE leave this file alone. docs/WEB.md lists all settings."
        echo "# After a change, run: docker compose up -d"
        echo "services:"
        echo "  mergese:"
        # Docker refuses to start a container that may use more CPUs than there are.
        [ "$(nproc)" -ge 3 ] || echo "    cpus: $(nproc)"
        echo "    environment:"
        echo "      # Everybody sees only their own files. Without this, everybody sees and can delete everything."
        echo '      MERGESE_REQUIRE_AUTH: "1"'
    } > "$OWN"
    chmod 600 "$OWN"        # secrets go in here, too
    echo "Sign-in is on, so every visitor sees only their own files. $DIR/$OWN says so."
    echo "Files from a trial without sign-in are not listed any more."
elif [ -n "$IS_NEW" ]; then
    SETTINGS="$(docker compose config)"
    grep -q MERGESE_REQUIRE_AUTH <<< "$SETTINGS" || fail "In a moment, others can open the page, and your settings in \
$DIR/$OWN do not say who may see which files. Add MERGESE_REQUIRE_AUTH there: \"1\" if every visitor sees only \
their own files, \"0\" if everybody may see and delete everything. Then run this script again."
fi
docker compose up -d --build
echo "Waiting for MergeSE to answer"
TRIES=60
until curl -fsS http://127.0.0.1:8765/api/health 2>/dev/null; do
    TRIES=$((TRIES - 1))
    [ "$TRIES" -gt 0 ] || fail "MergeSE does not answer. Look at its log: cd $DIR && docker compose logs --tail 50"
    sleep 2
done
echo

echo "[6/6] Setting up nginx"
python3 deploy/install_nginx.py "${NGINX[@]}"
if ! grep -q '"require_auth": *true' <<< "$(curl -fsS http://127.0.0.1:8765/api/v1/config)"; then
    echo "Sign-in is off: everybody who can reach this page can see and delete all files on it."
    echo "$DIR/docs/SECURITY.md says how to switch it on."
fi
