"""deploy/provision.sh sets up a server and updates it, and leaves alone what its operator has decided."""
import shutil
import stat
import subprocess
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Stands for all commands that change a machine. test_server_install_nginx.py runs the last step with a real nginx.
COMMAND = r"""#!/bin/bash
echo "$(basename "$0") $*" >> "$ETC/calls"
case "$(basename "$0") $*" in
    "id -u") echo 0 ;;
    "nproc ") echo "$CPUS" ;;
    "apt-get update") [ "$(grep -c "^apt-get update" "$ETC/calls")" -gt "$LOCKED" ] || {
        echo "E: Could not get lock /var/lib/apt/lists/lock. It is held by process 4711 (apt-get)"; exit 100; } ;;
    "apt-get install "*) cat "$APT_CONFIG" >> "$ETC/calls"
        [[ -z "$MISSING" || "$*" != *"$MISSING"* ]] || exit 100 ;;
    "ufw status") echo "Status: $FIREWALL" ;;
    "docker volume ls "*) printf 'mergese_artifacts\nmlflow_artifacts\n' ;;
    "docker compose version") [ -z "$NO_COMPOSE" ] || exit 1 ;;
    "docker compose config") cat docker-compose.override.yml ;;
    "curl "*health) [ -z "$NO_ANSWER" ] || exit 22 ;;
    "curl "*config) echo "$CONFIG" ;;
    "git clone "*) mkdir -p "${@: -1}/.git" && cp -r "$SOURCE" "${@: -1}/" ;;
    "git "*pull*) [ -z "$PULL_FAILS" ] || exit 1 ;;
    "python3 "*install_nginx.py" --check"*) exit "$REFUSED" ;;
    "python3 "*install_nginx.py*) echo "proxy_pass http://127.0.0.1:8765;" > "$ETC/nginx/sites-available/mergese" ;;
esac
"""


@pytest.fixture
def machine(tmp_path):
    """A machine made of folders: provision.sh finds its /etc there, and the stand-ins."""
    if shutil.which("bash") is None:
        pytest.skip("needs bash")
    etc, programs, folder, deploy = (tmp_path / name for name in ("etc", "bin", "mergese", "deploy"))
    programs.mkdir()
    for name in "id", "nproc", "apt-get", "docker", "systemctl", "ufw", "git", "curl", "sleep", "python3":
        (programs / name).write_text(COMMAND)
        (programs / name).chmod(0o755)
    for name in "sites-available", "sites-enabled", "conf.d":
        (etc / "nginx" / name).mkdir(parents=True)
    shutil.copytree(ROOT / "deploy", deploy)
    (deploy / "provision.sh").write_text((deploy / "provision.sh").read_text().replace("/etc/", f"{etc}/"))
    env = {"PATH": f"{programs}:/usr/bin:/bin", "ETC": str(etc), "SOURCE": str(deploy), "CPUS": "4", "REFUSED": "0",
           "CONFIG": '{"require_auth":true}', "FIREWALL": "inactive", "LOCKED": "0"}

    def run(*options, **more):
        (etc / "calls").write_text("")
        done = subprocess.run(["bash", deploy / "provision.sh", "--dir", folder, *options], capture_output=True,
                              text=True, timeout=20, env={**env, **more})
        done.calls = (etc / "calls").read_text().splitlines()
        done.called = lambda program: [line for line in done.calls if line.startswith(program)]
        return done
    return types.SimpleNamespace(run=run, nginx=etc / "nginx", deploy=deploy, folder=folder,
                                 own=folder / "docker-compose.override.yml")


# ---- a new server ------------------------------------------------------------

def test_it_starts_with_sign_in(machine):
    """The script opens the server to the network. Without sign-in, everybody can see and delete everything there."""
    yaml = pytest.importorskip("yaml")
    done = machine.run()
    settings = yaml.safe_load(machine.own.read_text())["services"]["mergese"]
    assert done.returncode == 0 and settings == {"environment": {"MERGESE_REQUIRE_AUTH": "1"}}, done.stderr
    assert stat.S_IMODE(machine.own.stat().st_mode) == 0o600 and "Sign-in is on" in done.stdout


def test_a_small_machine(machine):
    """Docker does not start a container that may use more CPUs than there are, and docker-compose.yml says 3."""
    yaml = pytest.importorskip("yaml")
    assert machine.run(CPUS="2").returncode == 0
    assert yaml.safe_load(machine.own.read_text())["services"]["mergese"]["cpus"] == 2


def test_a_trial_and_other_programs_do_not_make_a_server_old(machine):
    """It took a server for an old one if Docker had a volume with a name like mlflow_artifacts. Then it stayed without
    sign-in and without a firewall, and was open to everybody."""
    done = machine.run()
    assert machine.own.exists() and "ufw --force enable" in done.calls
    assert "Files from a trial without sign-in are not listed any more." in done.stdout


@pytest.mark.parametrize("answer", ["0", "1"])
def test_own_settings_on_a_new_server(machine, answer):
    """They can be there from a trial. Then somebody has to say whether everybody may see everything."""
    machine.folder.mkdir()
    machine.own.write_text("services: {}")
    done = machine.run()
    assert done.returncode == 1 and "MERGESE_REQUIRE_AUTH" in done.stderr and f"{machine.own} do not say" in done.stderr
    assert not done.called("docker compose up") and not done.called("python3 deploy/install_nginx.py")
    own = f'services: {{mergese: {{environment: {{MERGESE_REQUIRE_AUTH: "{answer}"}}}}}}'
    machine.own.write_text(own)
    done = machine.run()
    assert done.returncode == 0 and done.called("docker compose up") and machine.own.read_text() == own


def test_the_firewall_of_a_new_server(machine):
    web = ["ufw allow 80/tcp", "ufw allow 443/tcp"]
    assert machine.run().called("ufw") == ["ufw status", "ufw allow OpenSSH", "ufw --force enable", *web]
    # If one was on before MergeSE came, its rules about who can log in stay.
    (machine.nginx / "sites-available/mergese").unlink()
    assert machine.run(FIREWALL="active").called("ufw") == ["ufw status", *web]


@pytest.mark.parametrize("place", ["nginx.conf", "conf.d/lab.conf", "sites-enabled/lab", "sites-available/mergese"])
@pytest.mark.parametrize("line", ["proxy_pass http://127.0.0.1:8765;", "include /etc/nginx/mergese/server.conf;"])
def test_a_server_that_is_in_use(machine, place, line):
    """Updates let in everybody again where the operator had let in one network only. And with sign-in, the visitors of
    a server without it no longer see their files."""
    (machine.nginx / place).write_text(f"server {{\n    {line}\n}}\n")
    done = machine.run(CONFIG='{"require_auth":false}')
    assert done.returncode == 0 and not done.called("ufw") and "firewall stays as it is" in done.stdout, done.stderr
    assert not machine.own.exists() and "Sign-in is off: everybody" in done.stdout and "docs/SECURITY.md" in done.stdout


def test_other_pages_of_nginx_do_not_make_a_server_old(machine):
    (machine.nginx / "sites-enabled/default").write_text("server {\n    # not :8765\n    listen 80;\n}\n")
    assert machine.run().called("ufw") and machine.own.exists()


def test_it_waits_for_other_updates(machine):
    """A new machine installs updates by itself, often just when it runs this script."""
    done = machine.run(LOCKED="3")
    assert done.returncode == 0 and len(done.called("apt-get update")) == 4 and done.called("sleep") == ["sleep 5"] * 3
    assert 'DPkg::Lock::Timeout "300";' in done.calls
    done = machine.run(LOCKED="1000")
    assert done.returncode == 1 and "held by process 4711" in done.stderr and not done.called("docker")


def test_it_needs_docker_compose(machine):
    done = machine.run(NO_COMPOSE="1")
    assert done.returncode == 1 and "Compose" in done.stderr and not done.called("docker compose up")


# ---- updates, and when something goes wrong ----------------------------------

def test_an_update(machine):
    machine.run()
    own = machine.own.read_text()
    done = machine.run(CPUS="2")
    assert done.returncode == 0 and machine.own.read_text() == own and done.called("docker compose up")
    assert done.called("git") == [f"git -C {machine.folder} pull --ff-only"] and "Sign-in is off" not in done.stdout


def test_the_options_for_nginx(machine):
    """What is wrong with them has to be clear before anything is changed, and not some minutes later."""
    options = ["--domain", "Merge.example.edu", "--replace-nginx", "--email", "me@example.edu"]
    passed_on = "--domain=Merge.example.edu --replace-nginx --email=me@example.edu"
    check = f"python3 {machine.deploy}/install_nginx.py --check {passed_on}"
    done = machine.run(*options, REFUSED="2")
    assert done.returncode == 2 and done.calls == ["id -u", check]
    done = machine.run(*options)
    assert done.returncode == 0 and done.called("python3") == [check, f"python3 deploy/install_nginx.py {passed_on}"]
    # Somebody has downloaded only this one file.
    (machine.deploy / "install_nginx.py").unlink()
    assert machine.run().returncode == 0


def test_an_update_that_cannot_get_the_new_version(machine):
    machine.run()
    done = machine.run(PULL_FAILS="1")
    assert done.returncode == 1 and "docker-compose.override.yml" in done.stderr
    assert not done.called("docker compose up") and len(done.called("python3")) == 1


def test_all_packages_come_first(machine):
    """certbot was installed when the settings had been replaced. If that failed, https was gone some time later."""
    done = machine.run("--domain", "merge.example.edu", MISSING="certbot")
    assert done.returncode == 1 and "Nothing else has been changed" in done.stderr
    assert not done.called("docker") and not done.called("git") and len(done.called("python3")) == 1
    done = machine.run("--domain", "merge.example.edu")
    after = done.calls[done.calls.index("docker compose version"):]
    assert done.returncode == 0 and not any(line.startswith("apt-get") for line in after)


def test_a_server_that_does_not_answer(machine):
    done = machine.run(NO_ANSWER="1")
    assert done.returncode == 1 and "docker compose logs" in done.stderr and len(done.called("sleep")) == 59
    assert len(done.called("python3")) == 1, "nginx stays as it is"
