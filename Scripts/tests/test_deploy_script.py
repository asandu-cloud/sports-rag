"""deploy/deploy.sh, run by the GitHub Action on a push to ``production`` (tracker D115, server-move task 10).

It runs here against a scratch clone, with systemctl, sudo, uv and curl replaced by stubs that log their calls."""
import hashlib
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy" / "deploy.sh"
RESTART = "-n systemctl try-restart spix-website spix-fixtures-live spix-telegram-bot spix-owner-dashboard"
GIT_ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True,
                           env={**os.environ, **GIT_ENV}).stdout.strip()


@pytest.fixture
def server(tmp_path):
    origin, work, app, stubs = (tmp_path / name for name in ("origin.git", "work", "app", "stubs"))
    git(tmp_path, "init", "-q", "--bare", "-b", "production", str(origin))
    git(tmp_path, "clone", "-q", str(origin), str(work))
    git(work, "checkout", "-q", "-b", "production")
    (work / "requirements.txt").write_text("fastapi==0.1\n")
    (work / "deploy" / "systemd").mkdir(parents=True)
    (work / "deploy" / "systemd" / "spix-website.service").write_text("[Service]\n")
    git(work, "add", ".")
    git(work, "commit", "-q", "-m", "one")
    git(work, "push", "-q", "origin", "production")
    git(tmp_path, "clone", "-q", "-b", "production", str(origin), str(app))
    (app / ".venv").mkdir()
    (app / ".venv" / ".requirements.sha256").write_text(
        hashlib.sha256((app / "requirements.txt").read_bytes()).hexdigest() + "\n")
    (app / "Index").mkdir()
    stubs.mkdir()
    log = tmp_path / "calls.log"
    for name in ("sudo", "uv", "curl", "systemctl"):
        (stubs / name).write_text(f"""#!/usr/bin/env bash
echo "{name} $*" >> "{log}"
if [[ "{name}" == systemctl && "$*" == "is-active --quiet spix-daily-data-refresh.service" ]]; then
  [[ "${{STUB_REFRESH_ACTIVE:-}}" == 1 ]] && exit 0 || exit 3
fi
if [[ "{name}" == systemctl && "$*" == "is-active --quiet spix-website" ]]; then exit 0; fi
if [[ "{name}" == curl ]]; then  # the status code curl prints for -w '%{{http_code}}'; 000 when nothing answers
  printf '%s' "${{STUB_HTTP:-200}}"
  [[ "${{STUB_HTTP:-200}}" != 000 ]] || exit 7
  if [[ " $* " == *" -f"* && "${{STUB_HTTP:-200}}" -ge 400 ]]; then exit 22; fi  # as curl --fail does
fi
exit 0
""")
        (stubs / name).chmod(0o755)

    def push(files, message):
        for name, text in files.items():
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            (work / name).write_text(text)
        git(work, "add", ".")
        git(work, "commit", "-q", "-m", message)
        git(work, "push", "-q", "origin", "production")
        return git(work, "rev-parse", "HEAD")

    def deploy(*args, **env):
        result = subprocess.run(["bash", str(DEPLOY), *args], capture_output=True, text=True, timeout=60,
                                env={**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "SPIX_APP": str(app),
                                     "DEPLOY_POLL": "0", "DEPLOY_ANSWER_POLL": "0", **env})
        calls = log.read_text().splitlines() if log.exists() else []
        log.unlink(missing_ok=True)
        return result, calls

    return type("Server", (), {"app": app, "work": work, "push": staticmethod(push), "deploy": staticmethod(deploy)})


def head(app):
    return git(app, "rev-parse", "HEAD")


def test_a_push_is_fast_forwarded_and_the_running_services_restarted(server):
    sha = server.push({"Scripts/x.py": "print(1)\n"}, "two")
    result, calls = server.deploy(sha)
    assert result.returncode == 0, result.stderr
    assert head(server.app) == sha and f"Running {sha[:7]} two" in result.stdout
    assert f"sudo {RESTART}" in calls and not any(call.startswith("uv ") for call in calls)


def test_requirements_are_installed_only_when_they_changed(server):
    sha = server.push({"requirements.txt": "fastapi==0.2\n"}, "bump")
    result, calls = server.deploy(sha)
    assert result.returncode == 0, result.stderr
    assert "uv pip install --python .venv/bin/python -r requirements.txt" in calls
    want = hashlib.sha256(b"fastapi==0.2\n").hexdigest()
    assert (server.app / ".venv" / ".requirements.sha256").read_text().strip() == want
    _, again = server.deploy()
    assert not any(call.startswith("uv ") for call in again)


@pytest.mark.parametrize("busy", ["marker", "refresh"])
def test_it_waits_while_the_refresh_holds_the_gate_and_gives_up_without_touching_anything(server, busy):
    before = head(server.app)
    sha = server.push({"Scripts/x.py": "print(2)\n"}, "three")
    env = {"DEPLOY_WAIT_MAX": "0"}
    if busy == "marker":
        (server.app / "Index" / "platform.db.refresh-incomplete").write_text("x")
    else:
        env["STUB_REFRESH_ACTIVE"] = "1"
    result, calls = server.deploy(sha, **env)
    assert result.returncode == 75 and "refresh" in result.stdout + result.stderr
    assert head(server.app) == before and not any(call.startswith("sudo") for call in calls)


def test_it_refuses_another_branch_a_diverged_history_and_a_bad_argument(server):
    before = head(server.app)
    assert server.deploy("; rm -rf /")[0].returncode == 2
    git(server.app, "checkout", "-q", "-b", "main")
    result, calls = server.deploy()
    assert result.returncode != 0 and "production" in result.stdout + result.stderr and calls == []
    git(server.app, "checkout", "-q", "production")
    (server.app / "local.txt").write_text("x")
    git(server.app, "add", "local.txt")
    git(server.app, "commit", "-q", "-m", "a commit made on the server")
    server.push({"Scripts/y.py": "1\n"}, "upstream")
    result, calls = server.deploy()
    assert result.returncode != 0 and not any(call.startswith("sudo") for call in calls)
    assert git(server.app, "log", "-1", "--format=%s") == "a commit made on the server" and before


def test_changed_unit_files_raise_a_warning_to_reinstall(server):
    sha = server.push({"deploy/systemd/spix-website.service": "[Service]\nRestart=always\n"}, "units")
    result, _ = server.deploy(sha)
    assert result.returncode == 0
    assert "::warning::" in result.stdout and "run deploy/push-install.sh from the Mac" in result.stdout


@pytest.mark.parametrize("code", ["200", "401", "404"])
def test_any_answer_below_500_counts_as_the_website_being_up(server, code):
    # 7 Dec, the first real release: with the preview password on (D147) the website answers 401, and curl -f called
    # that a failure, so the Action went red on a healthy site
    sha = server.push({"Scripts/x.py": "print(3)\n"}, "gate")
    result, calls = server.deploy(sha, STUB_HTTP=code)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"Running {sha[:7]} gate" in result.stdout
    assert sum(call.startswith("curl ") for call in calls) == 1


@pytest.mark.parametrize("code", ["000", "500", "502"])
def test_no_answer_or_a_server_error_fails_the_release(server, code):
    sha = server.push({"Scripts/x.py": "print(4)\n"}, "down")
    result, calls = server.deploy(sha, STUB_HTTP=code)
    assert result.returncode == 1 and "The website did not answer after the restart" in result.stderr
    assert sum(call.startswith("curl ") for call in calls) == 30


def test_staging_settings_deploy_its_own_branch_and_website_without_waiting_for_the_refresh(server):
    # D149 task 5: one script serves both sites; staging's forced command sets these.
    git(server.work, "checkout", "-q", "-b", "staging")
    (server.work / "Scripts").mkdir(exist_ok=True)
    (server.work / "Scripts" / "s.py").write_text("1\n")
    git(server.work, "add", ".")
    git(server.work, "commit", "-q", "-m", "staging one")
    git(server.work, "push", "-q", "origin", "staging")
    git(server.app, "fetch", "-q", "origin", "staging")
    git(server.app, "checkout", "-q", "-b", "staging", "origin/staging")
    (server.work / "Scripts" / "s.py").write_text("2\n")
    git(server.work, "commit", "-q", "-am", "staging two")
    git(server.work, "push", "-q", "origin", "staging")
    sha = git(server.work, "rev-parse", "HEAD")
    result, calls = server.deploy(sha, SPIX_BRANCH="staging", SPIX_SERVICES="spix-staging-website",
                                  SPIX_WEBSITE="spix-staging-website", SPIX_PORT="8001", STUB_REFRESH_ACTIVE="1",
                                  DEPLOY_WAIT_MAX="0")
    assert result.returncode == 0, result.stdout + result.stderr
    assert head(server.app) == sha and "Waiting" not in result.stdout  # production's refresh doesn't hold staging
    assert "sudo -n systemctl try-restart spix-staging-website" in calls
    assert not any("spix-website " in call or call.endswith("spix-website") for call in calls if "sudo" in call)
    assert any(call.startswith("curl ") and "127.0.0.1:8001" in call for call in calls)
    assert "systemctl is-active --quiet spix-staging-website" in calls

