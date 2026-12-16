"""The server's files (tracker D115, server-move task 3): systemd units, logrotate, install.sh and requirements."""
import os
import re
import shlex
import subprocess
from importlib import metadata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy"
UNITS = DEPLOY / "systemd"
PY = "/srv/spix/.venv/bin/python"

# Today's launchd jobs (plan section 2, checked against ~/Library/LaunchAgents on 6 Dec), plus the server's nightly
# copy: command after the interpreter, and when it runs. phase6-shadow was stopped by the owner (6 Dec) and has no unit.
JOBS = {
    "daily-data-refresh": ("-m Scripts.data_platform refresh-season --include-europe --if-due", "*-*-* *:15:00"),
    "match-read-worker": ("-m Scripts.data_platform match-read-cycle --once --mode website", 600),
    "prediction-measurement": ("-m Scripts.data_platform measurement-cycle --once", 60),
    "fixture-schedule": ("-m Scripts.data_platform sync-schedule --days-ahead 35 --if-stale-hours 6", 3600),
    "odds-archive": ("-B -m Scripts.ops.odds_archive --execute", 10800),
    "odds-archive-near-kickoff": ("-B -m Scripts.ops.odds_archive --execute --near-kickoff-hours 3", 600),
    "true-close": ("-B -m Scripts.ops.true_close", "*-*-* *:30:00"),
    "bookmaker-coverage": ("-B -m Scripts.ops.bookmaker_coverage", "*-*-* 09,13,17,21:45:00"),
    "scorecard": ("-B -m Scripts.ops.scorecard --notify", "Mon *-*-* 08:00:00"),
    "backup": ("-B -m Scripts.ops.platform_backup", "*-*-* 04:30:00"),  # new on the server (task 4)
}
SERVICES = {  # always running: restart policy and the command after the interpreter
    "website": ("always", "-B -m uvicorn Scripts.web_app.api:app --host 0.0.0.0 --port 8000"),
    "fixtures-live": ("on-failure", f"-m Scripts.ops.redacted_log fixtures-live -- {PY} -m Scripts.data_platform "
                                    "fixtures-live"),
    "telegram-bot": ("on-failure", f"-m Scripts.ops.redacted_log telegram-bot -- {PY} -m web_app.telegram_bot"),
    "owner-dashboard": ("on-failure", None),
}
SECONDS = {"1min": 60, "10min": 600, "1h": 3600, "3h": 10800}


def unit(name):
    """{section: {key: [values]}}; systemd allows a key more than once."""
    sections, current = {}, None
    for line in (UNITS / name).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            current = sections.setdefault(line.strip("[]"), {})
        else:
            key, _, value = line.partition("=")
            current.setdefault(key, []).append(value)
    return sections


def one(sections, section, key):
    values = sections.get(section, {}).get(key, [])
    assert len(values) == 1, (section, key, values)
    return values[0]


def test_every_launchd_job_has_a_systemd_twin():
    expected = {f"spix-{job}.{kind}" for job in JOBS for kind in ("service", "timer")}
    expected |= {f"spix-{name}.service" for name in SERVICES}
    assert {path.name for path in UNITS.iterdir()} == expected
    for job, (command, when) in JOBS.items():
        service, timer = unit(f"spix-{job}.service"), unit(f"spix-{job}.timer")
        assert one(service, "Service", "Type") == "oneshot"
        assert one(service, "Service", "ExecStart") == f"{PY} {command}"  # caffeinate dropped, nothing else changed
        assert "caffeinate" not in (UNITS / f"spix-{job}.service").read_text()
        if isinstance(when, int):
            assert SECONDS[one(timer, "Timer", "OnUnitActiveSec")] == when
        else:
            assert one(timer, "Timer", "OnCalendar") == f"{when} Europe/Bucharest"
        assert one(timer, "Install", "WantedBy") == "timers.target"


def test_calendar_timers_are_local_and_persistent():
    for job, (_, when) in JOBS.items():
        timer = unit(f"spix-{job}.timer")["Timer"]
        assert timer["AccuracySec"] == ["1s"]  # systemd's default of a minute would blur the minute jobs
        if isinstance(when, str):
            assert timer["OnCalendar"][0].endswith(" Europe/Bucharest") and timer["Persistent"] == ["true"]
        else:  # launchd's RunAtLoad: first run soon after start, then start to start
            assert timer["OnActiveSec"] == ["1min"] and "OnCalendar" not in timer


def test_every_unit_runs_as_spix_in_bucharest_time_and_logs_where_launchd_did():
    for path in UNITS.glob("*.service"):
        service = unit(path.name)["Service"]
        name = path.stem.removeprefix("spix-")
        assert service["User"] == ["spix"] and service["WorkingDirectory"] == ["/srv/spix"], name
        assert "TZ=Europe/Bucharest" in service["Environment"], name
        if name in ("fixtures-live", "telegram-bot"):  # the wrapper writes and redacts their files
            assert "StandardOutput" not in service and f"redacted_log {name} --" in service["ExecStart"][0]
        else:
            assert service["StandardOutput"] == [f"append:/srv/spix/Index/logs/{name}.stdout.log"], name
            assert service["StandardError"] == [f"append:/srv/spix/Index/logs/{name}.stderr.log"], name


def test_every_unit_creates_files_closed_to_other_users():
    # D149 task 4: a staging user on the same server must not read the live database, logs or copies.
    for path in UNITS.glob("*.service"):
        assert unit(path.name)["Service"].get("UMask") == ["0027"], path.name


def test_the_deploy_creates_files_closed_to_other_users():
    # deploy.sh runs as the SSH forced command, outside systemd, so the units' UMask doesn't reach it.
    script = (DEPLOY / "deploy.sh").read_text()
    assert "\numask 027\n" in script and script.index("\numask 027\n") < script.index("\nmain() {")


def test_install_never_opens_the_app_folder_or_index_to_other_users():
    # `install -d` resets the mode of a folder that exists, so a rerun would undo the one-off chmod 750.
    lines = [line.strip().removeprefix("as_app ") for line in (DEPLOY / "install.sh").read_text().splitlines()
             if line.strip().removeprefix("as_app ").startswith("install -d")]
    checked = 0
    for line in lines:
        words = shlex.split(line)
        mode = int(words[words.index("-m") + 1], 8)
        targets = [word for word in words[words.index("-m") + 2:] if not word.startswith("-")]
        if any(target in ("$APP", "Index", "Index/logs", "Output") for target in targets):
            assert mode & 0o007 == 0, line
            checked += 1
    assert checked >= 2


def test_long_running_services_restart_and_start_at_boot():
    for name, (restart, command) in SERVICES.items():
        sections = unit(f"spix-{name}.service")
        assert one(sections, "Service", "Type") == "simple"
        assert one(sections, "Service", "Restart") == restart
        assert one(sections, "Install", "WantedBy") == "multi-user.target"
        if command:
            assert one(sections, "Service", "ExecStart") == f"{PY} {command}"
    for job in JOBS:
        assert "Restart" not in unit(f"spix-{job}.service")["Service"]


def test_the_owner_dashboard_listens_on_the_tailscale_address_only():
    sections = unit("spix-owner-dashboard.service")
    start = one(sections, "Service", "ExecStart")
    assert start == ("/bin/sh -c 'exec /srv/spix/.venv/bin/python -m Scripts.ops.owner_dashboard "
                     "--host \"$$(tailscale ip -4 2>/dev/null | head -n 1)\"'")  # $$ is systemd's literal $
    assert "tailscaled.service" in one(sections, "Unit", "After")
    assert "0.0.0.0" not in start


def test_every_command_names_a_module_in_the_repo():
    for path in UNITS.glob("*.service"):
        start = one(unit(path.name), "Service", "ExecStart")
        for module in re.findall(r"-m ([\w.]+)", start):
            if module == "uvicorn":
                continue
            base = ROOT / ("Scripts" if module.startswith("web_app") else "") / Path(*module.split("."))
            assert base.with_suffix(".py").is_file() or (base / "__main__.py").is_file(), (path.name, module)


def test_no_unit_reads_or_names_a_secret():
    allowed = {"TZ", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE"}
    for path in list(UNITS.iterdir()) + [DEPLOY / "logrotate" / "spix"]:
        text = "\n".join(line for line in path.read_text().splitlines() if not line.lstrip().startswith("#"))
        assert "EnvironmentFile" not in text and ".env" not in text, path.name
        assert not re.search(r"(?i)key|token|secret|password|SPIX_", text.replace("tailscale", "")), path.name
        for value in unit(path.name).get("Service", {}).get("Environment", []) if path.parent == UNITS else []:
            assert value.split("=")[0] in allowed, (path.name, value)


def test_logrotate_keeps_eight_weeks_of_every_log_without_closing_the_files():
    text = (DEPLOY / "logrotate" / "spix").read_text()
    assert "/srv/spix/Index/logs/*.log {" in text
    for line in ("weekly", "rotate 8", "copytruncate", "su spix spix", "missingok"):
        assert re.search(rf"^\s+{line}$", text, re.M), line


def install_lines():
    return [line.strip() for line in (DEPLOY / "install.sh").read_text().splitlines()
            if line.strip() and not line.strip().startswith("#")]


def test_install_sets_the_bucharest_zone_and_closes_the_firewall():
    script = (DEPLOY / "install.sh").read_text()
    lines = install_lines()
    assert subprocess.run(["bash", "-n", str(DEPLOY / "install.sh")]).returncode == 0
    assert script.startswith("#!/usr/bin/env bash") and "set -euo pipefail" in lines
    assert "ZONE=Europe/Bucharest" in lines and 'timedatectl set-timezone "$ZONE"' in lines
    assert "ufw default deny incoming" in lines and "ufw --force enable" in lines
    assert 'ufw allow in on tailscale0 to any port "$port" proto tcp' in lines and "for port in 22 8000 8300; do" in lines
    for port in ("8000", "8300"):  # never opened to the whole internet
        assert not any(re.search(rf"ufw allow (in )?(to any port )?{port}\b", line) for line in lines), port
    assert lines.count("ufw allow 22/tcp") == 2  # public SSH kept until Tailscale is up and --close-public-ssh
    assert 'APT::Periodic::Unattended-Upgrade "1";' in lines
    assert 'install -m 644 "$HERE/logrotate/spix" /etc/logrotate.d/spix' in lines  # from the trusted copy (D150)


def test_install_never_enables_a_unit_or_reads_env():
    script = (DEPLOY / "install.sh").read_text()
    assert not re.search(r"systemctl (enable|start|restart)", script)
    assert not re.search(r"(cat|source|\.|<)\s+\S*\.env\b", script)
    assert "uv venv --python" in script and "-r requirements.txt" in script


def _pins():
    """requirements.txt as {name: Requirement}: exact pins only, a marker where a package is platform-only."""
    from packaging.requirements import Requirement
    pins = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            requirement = Requirement(line)
            assert len(requirement.specifier) == 1 and next(iter(requirement.specifier)).operator == "==", line
            pins[re.sub(r"[-_.]+", "-", requirement.name).lower()] = requirement
    return pins


def test_requirements_pin_every_package_the_venv_runs():
    pins = _pins()
    installed = {re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower(): dist.version
                 for dist in metadata.distributions()}
    missing = {name: version for name, version in installed.items()
               if name not in ("pip", "setuptools", "wheel")
               and (name not in pins or next(iter(pins[name].specifier)).version != version)}
    assert not missing, f"requirements.txt is missing or pins another version of: {missing}"
    skipped_here = {name for name, pin in pins.items() if pin.marker and not pin.marker.evaluate()}
    assert not (skipped_here & installed.keys())  # a marker that is false here must really leave it out


SERVER = {"sys_platform": "linux", "platform_system": "Linux", "platform_machine": "x86_64", "os_name": "posix"}


def test_requirements_also_pin_what_only_the_linux_server_installs():
    # greenlet (SQLAlchemy, x86_64 only) and watchdog (streamlit, not on macOS) were missing on the server (6 Dec).
    from packaging.requirements import Requirement
    pins = _pins()
    for dist in metadata.distributions():
        for line in dist.requires or []:
            requirement = Requirement(line)
            marker = requirement.marker
            if marker is None or "extra" in str(marker):
                continue
            name = re.sub(r"[-_.]+", "-", requirement.name).lower()
            if marker.evaluate(SERVER) and not marker.evaluate():
                assert name in pins, f"{dist.metadata['Name']} needs {name} on the server; pin it with its marker"
                assert pins[name].marker is not None and not pins[name].marker.evaluate()


@pytest.mark.parametrize("name", sorted(JOBS))
def test_the_job_commands_parse_as_launchd_ran_them(name):
    command, _ = JOBS[name]
    assert shlex.split(one(unit(f"spix-{name}.service"), "Service", "ExecStart")) == [PY, *shlex.split(command)]


def test_the_deploy_may_restart_the_four_services_and_nothing_else():
    script = (DEPLOY / "install.sh").read_text()
    rule = ("spix ALL=(root) NOPASSWD: /usr/bin/systemctl try-restart spix-website spix-fixtures-live "
            "spix-telegram-bot spix-owner-dashboard")
    assert rule in script.splitlines() and "visudo -cf /etc/sudoers.d/spix-deploy" in script
    deploy = (DEPLOY / "deploy.sh").read_text()
    assert ('services=${SPIX_SERVICES:-spix-website spix-fixtures-live spix-telegram-bot spix-owner-dashboard}'
            in deploy and "sudo -n systemctl try-restart $services" in deploy)
    assert set(SERVICES) == {"website", "fixtures-live", "telegram-bot", "owner-dashboard"}  # the same four units
    assert subprocess.run(["bash", "-n", str(DEPLOY / "deploy.sh")]).returncode == 0
    assert deploy.rstrip().endswith('main "$@"\nexit')  # read whole before it runs, so a pull can't change it midway


def test_the_workflow_deploys_production_over_tailscale_with_a_checked_host_key():
    text = (ROOT / ".github" / "workflows" / "deploy.yml").read_text()
    assert "on:\n  push:\n    branches: [production]\n" in text
    assert re.search(r"uses: tailscale/github-action@[0-9a-f]{40}  # v3\.\d+\.\d+\n", text)  # pinned to a commit
    assert "cancel-in-progress: false" in text
    assert "StrictHostKeyChecking=yes" in text and '"spix@$HOST" "$GITHUB_SHA"' in text
    assert set(re.findall(r"secrets\.(\w+)", text)) == {"TAILSCALE_AUTHKEY", "DEPLOY_SSH_KEY", "DEPLOY_KNOWN_HOSTS",
                                                        "DEPLOY_HOST"}
    assert "permissions:\n  contents: read" in text
    assert not re.search(r"echo .*\$(SSH_KEY|KNOWN_HOSTS)", text)  # secrets go to files, never to the log


def test_a_release_that_ran_is_tagged_by_a_job_that_alone_may_write():
    text = (ROOT / ".github" / "workflows" / "deploy.yml").read_text()
    deploy, tag = text.split("\n  tag:\n")
    assert "    needs: deploy\n" in tag and "permissions:\n      contents: write" in tag
    assert "uses:" not in tag  # no third-party code runs with write rights
    assert "contents: write" not in deploy and "permissions:\n  contents: read" in deploy
    assert "date -u +prod-%Y-%m-%d-%H%M" in tag and "${{ github.token }}" in tag


def test_the_tag_step_makes_an_annotated_tag_on_the_deployed_commit(tmp_path):
    import yaml
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "deploy.yml").read_text())
    (step,) = workflow["jobs"]["tag"]["steps"]
    stubs, log = tmp_path / "stubs", tmp_path / "curl.log"
    stubs.mkdir()
    (stubs / "curl").write_text(f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> "{log}"
printf '{{"sha": "1111111111111111111111111111111111111111"}}'
""")
    (stubs / "curl").chmod(0o755)
    sha = "abcdef0123456789abcdef0123456789abcdef01"
    env = {**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "GH_TOKEN": "t", "REPO": "owner/repo", "SHA": sha}
    result = subprocess.run(["bash", "-e", "-c", step["run"]], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    make_tag, make_ref = log.read_text().splitlines()
    name = re.search(r'"tag":"(prod-\d{4}-\d{2}-\d{2}-\d{4})"', make_tag).group(1)
    assert "repos/owner/repo/git/tags" in make_tag and f'"object":"{sha}"' in make_tag and '"type":"commit"' in make_tag
    assert "repos/owner/repo/git/refs" in make_ref and f'"ref":"refs/tags/{name}"' in make_ref
    assert '"sha":"1111111111111111111111111111111111111111"' in make_ref
    assert f"Tagged {sha[:7]} as {name}" in result.stdout


def test_the_github_key_may_only_run_the_deploy():
    script = (DEPLOY / "install.sh").read_text()
    assert 'KEY_LINE="restrict,command=\\"/usr/bin/bash $APP/deploy/deploy.sh\\" $(head -n 1 "$DEPLOY_KEY")"' in script
    assert ('as_app grep -qxF "$KEY_LINE" "$AUTH" 2>/dev/null || printf \'%s\\n\' "$KEY_LINE" | as_app tee -a "$AUTH"'
            in script)  # once, on reruns too, and as spix (D150)
    assert '--close-public-ssh) CLOSE_PUBLIC_SSH=yes ;;' in script and '*) echo "Unknown option: $1" >&2; exit 2 ;;' in script


def test_install_leaves_the_callers_folder_before_uv_runs_as_spix():
    # uv reads uv.toml from the current folder; run from /home/ubuntu (mode 750) it failed as spix (6 Dec, real server).
    lines = (DEPLOY / "install.sh").read_text().splitlines()
    first_uv = next(n for n, line in enumerate(lines) if re.search(r"sudo -u \"\$APP_USER\" -H uv ", line))
    assert "cd /" in [line.strip() for line in lines[:first_uv]]


def test_a_relative_deploy_key_is_resolved_before_install_leaves_the_folder(tmp_path):
    script = (DEPLOY / "install.sh").read_text()
    lines = [line.strip() for line in script.splitlines()]
    assert lines.index("cd /") > lines.index("done")  # the options (and the key's path) are read first
    assert 'DEPLOY_KEY="$(cd "$(dirname "$DEPLOY_KEY")" && pwd)/$(basename "$DEPLOY_KEY")"' in lines
    run = lambda *args: subprocess.run(["bash", str(DEPLOY / "install.sh"), *args], cwd=tmp_path,  # noqa: E731
                                       capture_output=True, text=True)
    missing = run("--deploy-key", "nope.pub")
    assert missing.returncode == 2 and "No such key file: nope.pub" in missing.stderr
    if os.geteuid() != 0:
        (tmp_path / "key.pub").write_text("ssh-ed25519 AAAA test\n")
        assert "Run it with sudo." in run("--deploy-key", "key.pub").stderr  # found, then stops before any change


def test_install_brings_the_system_libraries_the_venv_needs():
    # lightgbm's wheel links libgomp, which plain Ubuntu 24.04 lacks (found on the real server, 6 Dec).
    line = next(line for line in (DEPLOY / "install.sh").read_text().splitlines() if "apt-get install" in line)
    assert {"git", "rsync", "sqlite3", "ufw", "libgomp1"} <= set(line.split())


UFW_STUB = """#!/usr/bin/env bash
# Keeps the added rules in $UFW_STATE, one per line, as `ufw show added` prints them.
case "$1" in
  show) echo "Added user rules (see 'ufw status' for running firewall):"; cat "$UFW_STATE" 2>/dev/null || true ;;
  allow) grep -qxF "ufw $*" "$UFW_STATE" 2>/dev/null || echo "ufw $*" >> "$UFW_STATE" ;;
  delete) shift; grep -vxF "ufw $*" "$UFW_STATE" > "$UFW_STATE.new" || true; mv "$UFW_STATE.new" "$UFW_STATE" ;;
esac
"""
TAILNET = [f"ufw allow in on tailscale0 to any port {port} proto tcp" for port in (22, 8000, 8300)]


@pytest.fixture
def firewall(tmp_path):
    """Runs install.sh's firewall step alone, with ufw and ip replaced by stubs; returns the rules and the summary."""
    stubs, state = tmp_path / "stubs", tmp_path / "ufw.rules"
    stubs.mkdir()
    (stubs / "ufw").write_text(UFW_STUB)
    (stubs / "ip").write_text('#!/usr/bin/env bash\n[[ "${TAILSCALE_UP:-}" == 1 ]]\n')
    for stub in stubs.iterdir():
        stub.chmod(0o755)
    script = (DEPLOY / "install.sh").read_text()
    step = re.search(r"^firewall\(\) \{\n.*?^\}\n", script, re.M | re.S).group(0)

    def run(*, tailscale, close=False):
        result = subprocess.run(
            ["bash", "-c", f"set -euo pipefail\nCLOSE_PUBLIC_SSH={'yes' if close else 'no'}\n{step}\nfirewall\n"
                           'echo "Public SSH: $PUBLIC_SSH"'],
            capture_output=True, text=True, timeout=30,
            env={**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}", "UFW_STATE": str(state),
                 "TAILSCALE_UP": "1" if tailscale else "0"})
        assert result.returncode == 0, result.stderr
        return (state.read_text().splitlines() if state.exists() else []), result.stdout.splitlines()[-1]

    return run


def test_public_ssh_stays_open_until_tailscale_is_up_and_closed_on_request(firewall):
    rules, said = firewall(tailscale=False)
    assert rules == ["ufw allow 22/tcp"] and "Tailscale is not up yet" in said
    rules, said = firewall(tailscale=True)
    assert rules == ["ufw allow 22/tcp", *TAILNET] and "still open" in said
    rules, said = firewall(tailscale=True, close=True)
    assert rules == TAILNET and "closed" in said


@pytest.mark.parametrize("tailscale", [True, False])
def test_a_rerun_never_reopens_public_ssh_once_it_is_closed(firewall, tailscale):
    # 7 Dec, the live server: a rerun for --deploy-key added `ufw allow 22/tcp` back after it was closed on 6 Dec
    firewall(tailscale=True)
    firewall(tailscale=True, close=True)
    rules, said = firewall(tailscale=tailscale)
    assert "ufw allow 22/tcp" not in rules and set(TAILNET) <= set(rules)
    assert "closed" in said and "still open" not in said


def test_a_deploy_key_alone_adds_the_key_and_the_sudo_rule_and_stops():
    # So the push-to-deploy set-up touches no package, firewall, venv or unit
    lines = install_lines()
    stop = lines.index('if [[ $KEY_ONLY == yes ]]; then')
    assert lines[stop + 1:stop + 4] == ["deploy_access", 'say "Done: the deploy key and its sudo rule, nothing else"',
                                        "exit 0"]
    assert stop < lines.index("apt-get update -q") and stop < lines.index("firewall")
    assert 'KEY_ONLY=yes' in " ".join(lines[:stop])
    assert lines.count("deploy_access") == 2  # alone, and in a full run


def _ssh_step(tmp_path, *, sshd_t_ok=True, key=True, user="ubuntu"):
    """Run install.sh's ssh_keys_only step alone, with sshd, systemctl and getent stubbed and the drop-in in tmp."""
    script = (DEPLOY / "install.sh").read_text()
    start = script.index("ssh_keys_only() {")
    block = script[start:script.index("\n}\n", start) + 3] + "ssh_keys_only\n"
    dropin = tmp_path / "sshd_config.d" / "05-spix-keys-only.conf"
    dropin.parent.mkdir()
    block = block.replace("/etc/ssh/sshd_config.d/05-spix-keys-only.conf", str(dropin))
    home, bin_dir, calls = tmp_path / "home", tmp_path / "bin", tmp_path / "calls"
    (home / ".ssh").mkdir(parents=True)
    bin_dir.mkdir()
    if key:
        (home / ".ssh" / "authorized_keys").write_text("ssh-ed25519 AAAA owner\n")
    effective = "permitrootlogin no\npasswordauthentication no\nkbdinteractiveauthentication no\nport 22"
    stubs = {
        "getent": f'echo "{user}:x:1000:1000::{home}:/bin/bash"',
        "sshd": (f'echo "sshd $*" >> {calls}; if [[ $1 == -t ]]; then exit {0 if sshd_t_ok else 1}; fi; '
                 f'printf "{effective}\\n"'),
        "systemctl": f'echo "systemctl $*" >> {calls}',
    }
    for name, body in stubs.items():
        (bin_dir / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    prelude = "set -euo pipefail\nsay() { printf '== %s\\n' \"$*\"; }\n"
    run = subprocess.run(["bash", "-c", prelude + block], capture_output=True, text=True,
                         env={"PATH": f"{bin_dir}:/usr/bin:/bin", "SUDO_USER": user})
    return run, dropin, (calls.read_text() if calls.exists() else "")


def test_ssh_keys_only_writes_the_drop_in_checks_it_then_reloads(tmp_path):
    run, dropin, calls = _ssh_step(tmp_path)
    assert run.returncode == 0, run.stderr
    assert dropin.read_text().splitlines() == ["PasswordAuthentication no", "KbdInteractiveAuthentication no",
                                               "PermitRootLogin no"]
    assert calls.splitlines() == ["sshd -t", "systemctl try-reload-or-restart ssh", "sshd -T"]
    assert "Warning" not in run.stderr


def test_ssh_keys_only_removes_the_file_and_never_reloads_when_sshd_refuses_it(tmp_path):
    run, dropin, calls = _ssh_step(tmp_path, sshd_t_ok=False)
    assert run.returncode == 1 and "removed" in run.stderr
    assert not dropin.exists() and "systemctl" not in calls


@pytest.mark.parametrize("key, user", [(False, "ubuntu"), (True, "root"), (True, "")])
def test_ssh_keys_only_stops_unless_the_caller_logs_in_by_key(tmp_path, key, user):
    run, dropin, calls = _ssh_step(tmp_path, key=key, user=user)
    assert run.returncode == 1 and "Stopped" in run.stderr and not dropin.exists() and calls == ""


def test_ssh_keys_only_alone_changes_ssh_and_stops():
    # The owner runs it on the live server: no package, firewall, venv or unit
    script, lines = (DEPLOY / "install.sh").read_text(), install_lines()
    assert "--ssh-keys-only) SSH_KEYS_ONLY=yes ;;" in script and "SSH_KEYS_ONLY=no" in lines
    stop = lines.index('if [[ $SSH_KEYS_ONLY == yes && $CLOSE_PUBLIC_SSH == no ]]; then')
    assert lines[stop + 1:stop + 5] == ["if [[ -n $DEPLOY_KEY ]]; then deploy_access; fi", "ssh_keys_only",
                                        'say "Done: SSH by key only, nothing else"', "exit 0"]
    assert stop < lines.index("if [[ $KEY_ONLY == yes ]]; then") < lines.index("apt-get update -q")
    assert lines[lines.index("ufw --force enable") + 1] == "if [[ $SSH_KEYS_ONLY == yes ]]; then ssh_keys_only; fi"
    assert "05-spix-keys-only.conf" < "50-cloud-init.conf" < "60-cloudimg-settings.conf"
    assert script.index("sshd -t") < script.index("systemctl try-reload-or-restart ssh")


def _admin_step(tmp_path, *, status="P", user=True, check_file=0, check_all=0):
    """Run install.sh's admin_sudo step alone, with passwd, visudo, getent and usermod stubbed and sudoers.d in tmp."""
    script = (DEPLOY / "install.sh").read_text()
    start = script.index("admin_sudo() {")
    block = script[start:script.index("\n}\n", start) + 3] + "admin_sudo\n"
    sudoers, bin_dir, calls = tmp_path / "sudoers.d", tmp_path / "bin", tmp_path / "calls"
    sudoers.mkdir()
    bin_dir.mkdir()
    (sudoers / "90-cloud-init-users").write_text("ubuntu ALL=(ALL) NOPASSWD:ALL\n")
    block = block.replace("/etc/sudoers.d/", f"{sudoers}/")
    stubs = {
        "getent": f'echo "getent $*" >> {calls}; exit {0 if user else 2}',
        "usermod": f'echo "usermod $*" >> {calls}',
        "passwd": f'echo "ubuntu {status} 2026-12-06 0 99999 7 -1"',
        "visudo": (f'echo "visudo $1" >> {calls}; ls -A {sudoers} >> {calls}; '
                   f'if [[ $1 == -cf ]]; then exit {check_file}; fi; exit {check_all}'),
    }
    for name, body in stubs.items():
        (bin_dir / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    prelude = "set -euo pipefail\nAPP_USER=spix\nsay() { printf '== %s\\n' \"$*\"; }\n"
    run = subprocess.run(["bash", "-c", prelude + block], capture_output=True, text=True,
                         env={"PATH": f"{bin_dir}:/usr/bin:/bin"})
    return run, sudoers, (calls.read_text() if calls.exists() else "")


def test_admin_sudo_asks_for_ubuntus_password_before_root_and_never_as_spix(tmp_path):
    run, sudoers, calls = _admin_step(tmp_path)
    assert run.returncode == 0, run.stderr
    assert [p.name for p in sudoers.iterdir()] == ["91-ubuntu"]
    rule = sudoers / "91-ubuntu"
    assert rule.read_text().splitlines() == ["ubuntu ALL=(ALL:ALL) ALL", "ubuntu ALL=(spix) NOPASSWD: ALL"]
    assert rule.stat().st_mode & 0o777 == 0o440
    assert "usermod -aG systemd-journal ubuntu" in calls
    # The new rule is checked before it is in place, and the cloud-init file stays until the whole set-up parses.
    file_check, all_check = calls.index("visudo -cf"), calls.index("visudo -cq")
    assert "91-ubuntu\n" not in calls[file_check:all_check] and "90-cloud-init-users" in calls[all_check:]


def test_admin_sudo_changes_nothing_when_visudo_refuses_the_rule(tmp_path):
    run, sudoers, calls = _admin_step(tmp_path, check_file=1)
    assert run.returncode == 1 and "nothing changed" in run.stderr
    assert [p.name for p in sudoers.iterdir()] == ["90-cloud-init-users"]


def test_admin_sudo_takes_the_rule_back_when_the_whole_set_up_no_longer_parses(tmp_path):
    run, sudoers, calls = _admin_step(tmp_path, check_all=1)
    assert run.returncode == 1 and "removed" in run.stderr
    assert [p.name for p in sudoers.iterdir()] == ["90-cloud-init-users"]


@pytest.mark.parametrize("status", ["L", "NP"])
def test_admin_sudo_never_takes_root_away_from_ubuntu_without_a_password(tmp_path, status):
    run, sudoers, calls = _admin_step(tmp_path, status=status)
    assert run.returncode == 0 and "no password" in run.stderr and "visudo" not in calls
    assert [p.name for p in sudoers.iterdir()] == ["90-cloud-init-users"]


def test_admin_sudo_skips_a_server_with_no_ubuntu_user(tmp_path):
    run, sudoers, calls = _admin_step(tmp_path, user=False)
    assert run.returncode == 0 and "no ubuntu user" in run.stderr and "usermod" not in calls
    assert [p.name for p in sudoers.iterdir()] == ["90-cloud-init-users"]


def test_admin_sudo_runs_in_a_full_install_only():
    lines = install_lines()
    assert lines.count("admin_sudo") == 1 and lines[lines.index("admin_sudo") - 1] == "deploy_access"
    assert lines.index("if [[ $KEY_ONLY == yes ]]; then") < lines.index("admin_sudo")


# D150: root never follows a path spix controls. The test copy runs as you; `sudo -u spix` is a stub that records the
# call and, in a normal run, runs it. Anything root does itself runs for real, so a stand-in for a root file would show
# any write, chmod or chown made through a planted link.
INSTALL_STUBS = {
    "apt-get": "", "timedatectl": "", "useradd": "", "ufw": "", "systemctl": "", "visudo": "",
    "ip": "exit 1",  # Tailscale not up
    "uv": 'if [[ ${1:-} == --version ]]; then echo "uv 0.8.0"; fi',
    "id": 'if [[ ${!#} == spix ]]; then echo 1001; else exec /usr/bin/id "$@"; fi',
    "sha256sum": 'exec shasum -a 256 "$@"',
    "ssh-keygen": 'f=${@: -1}; echo key > "$f"; echo "ssh-ed25519 AAAA spix" > "$f.pub"',
    "passwd": 'echo "ubuntu P 2026-12-06 0 99999 7 -1"', "usermod": "",
    "install": 'args=(); while (( $# )); do case $1 in -o|-g) shift ;; *) args+=("$1") ;; esac; shift; done; '
               'exec /usr/bin/install "${args[@]}"',  # as you, -o and -g can't apply
    "sudo": 'echo "sudo $*" >> "$SUDO_LOG"; [[ $1 == -u && $2 == spix ]] || exit 99; shift 2; '
            '[[ $1 != -H ]] || shift; [[ $1 != -- ]] || shift; [[ $SUDO_RUNS == 1 ]] || exit 0; exec "$@"',
}


def _install_copy(tmp_path):
    """install.sh, its units and logrotate file in tmp, with /srv/spix, /etc and spix's home moved into tmp."""
    base = tmp_path / "t"
    app, home, etc, copy = base / "srv" / "spix", base / "home" / "spix", base / "etc", base / "copy" / "deploy"
    for folder in (app / ".git", home, etc / "systemd", etc / "logrotate.d", etc / "sudoers.d", etc / "apt", copy,
                   base / "bin"):
        folder.mkdir(parents=True, exist_ok=True)
    (app / "requirements.txt").write_text("fastapi==1\n")
    (app / ".venv" / "bin").mkdir(parents=True)
    (app / ".venv" / "bin" / "python").write_text("")
    (app / ".venv" / "bin" / "python").chmod(0o755)
    script = (DEPLOY / "install.sh").read_text()
    for old, new in (("APP=/srv/spix", f"APP={app}"), ("[[ $EUID -eq 0 ]] ||", "true ||"),
                     ("/etc/sudoers.d/", f"{etc}/sudoers.d/"), ("/etc/logrotate.d/", f"{etc}/logrotate.d/"),
                     ("/etc/systemd/system/", f"{etc}/systemd/"), ("/etc/apt/apt.conf.d/", f"{etc}/apt/"),
                     ('[[ $dir != / ]] || break', f'[[ $dir != {base} ]] || break'),  # tmp's parents aren't ours
                     ("chmod 440 ", "chmod 640 ")):  # so you can rewrite the sudoers stand-in on a rerun
        assert old in script, old
        script = script.replace(old, new)
    (copy / "install.sh").write_text(script)
    for folder in ("systemd", "logrotate"):
        (copy / folder).mkdir()
        for path in (DEPLOY / folder).iterdir():
            (copy / folder / path.name).write_text(path.read_text())
    stubs = {**INSTALL_STUBS, "getent": f'echo "spix:x:1001:1001::{home}:/bin/bash"'}
    for name, body in stubs.items():
        (base / "bin" / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (base / "bin" / name).chmod(0o755)
    for path in [base, *base.rglob("*")]:
        if not path.is_symlink():
            path.chmod(path.stat().st_mode & ~0o022)

    def run(*args, runs=True):
        log = base / "sudo.log"
        result = subprocess.run(["bash", str(copy / "install.sh"), *args], capture_output=True, text=True, timeout=60,
                                env={"PATH": f"{base / 'bin'}:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(base),
                                     "SUDO_USER": os.environ.get("USER") or subprocess.check_output(
                                         ["id", "-un"], text=True).strip(),
                                     "SUDO_LOG": str(log), "SUDO_RUNS": "1" if runs else "0"})
        return result, (log.read_text() if log.exists() else "")

    return run, base, app, home, etc, copy


def test_install_runs_as_today_on_a_clean_tree(tmp_path):
    run, base, app, home, etc, copy = _install_copy(tmp_path)
    (etc / "sudoers.d" / "90-cloud-init-users").write_text("ubuntu ALL=(ALL) NOPASSWD:ALL\n")
    for _ in range(2):  # safe to run more than once
        result, sudo = run()
        assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in (etc / "sudoers.d").iterdir()) == ["91-ubuntu", "spix-deploy"]
    assert (home / ".ssh").stat().st_mode & 0o777 == 0o700
    assert (home / ".ssh" / "known_hosts").read_text().count("github.com ssh-ed25519") == 1
    assert (app / "Index" / "logs").stat().st_mode & 0o777 == 0o750 and (app / "Index").stat().st_mode & 0o777 == 0o750
    log = app / "Index" / "logs" / "website.stdout.log"
    assert log.exists() and log.stat().st_mode & 0o777 == 0o640
    assert (etc / "logrotate.d" / "spix").read_text() == (DEPLOY / "logrotate" / "spix").read_text()
    assert (etc / "systemd" / "spix-website.service").read_text() == (UNITS / "spix-website.service").read_text()
    assert "try-restart spix-website" in (etc / "sudoers.d" / "spix-deploy").read_text()
    for step in (f"install -d -m 700 {home}/.ssh", f"tee -a {home}/.ssh/known_hosts", "install -d -m 750 Index",
                 "install -m 640 /dev/null Index/logs/website.stdout.log", "sha256sum requirements.txt"):
        assert f"sudo -u spix -- {step}" in sudo, step


def test_install_adds_the_deploy_key_as_spix(tmp_path):
    run, base, app, home, etc, copy = _install_copy(tmp_path)
    (home / ".ssh").mkdir(mode=0o700)
    key = base / "deploy.pub"
    key.write_text("ssh-ed25519 AAAA github\n")
    for _ in range(2):
        result, sudo = run("--deploy-key", str(key))
        assert result.returncode == 0, result.stderr
    auth = home / ".ssh" / "authorized_keys"
    assert auth.read_text().count("restrict,command=") == 1 and auth.stat().st_mode & 0o777 == 0o600
    assert f"sudo -u spix -- tee -a {auth}" in sudo and f"sudo -u spix -- chmod 600 {auth}" in sudo


@pytest.mark.parametrize("planted", ["authorized_keys", "known_hosts", ".ssh", "Index", "Index/logs", "log"])
def test_root_never_acts_through_a_link_spix_planted(tmp_path, planted):
    run, base, app, home, etc, copy = _install_copy(tmp_path)
    stand_in = base / "root-file"  # stands for /etc/shadow, a root folder or the live database
    stand_in.mkdir() if planted in (".ssh", "Index", "Index/logs") else stand_in.write_text("root's\n")
    stand_in.chmod(0o750 if stand_in.is_dir() else 0o640)  # so a chmod 700 or 600 through the link would show
    (home / ".ssh").mkdir(mode=0o700, exist_ok=planted != ".ssh") if planted != ".ssh" else None
    (app / "Index" / "logs").mkdir(parents=True) if planted == "log" else None
    (app / "Index").mkdir() if planted == "Index/logs" else None
    link = {"authorized_keys": home / ".ssh" / "authorized_keys", "known_hosts": home / ".ssh" / "known_hosts",
            ".ssh": home / ".ssh", "Index": app / "Index", "Index/logs": app / "Index" / "logs",
            "log": app / "Index" / "logs" / "website.stdout.log"}[planted]
    link.symlink_to(stand_in)
    before = (stand_in.stat().st_mode, stand_in.stat().st_uid, sorted(p.name for p in stand_in.iterdir())
              if stand_in.is_dir() else stand_in.read_text())
    key = base / "deploy.pub"
    key.write_text("ssh-ed25519 AAAA github\n")
    result, sudo = run("--close-public-ssh", "--deploy-key", str(key), runs=False)  # spix's own steps do nothing here
    assert result.returncode == 0, result.stderr
    after = (stand_in.stat().st_mode, stand_in.stat().st_uid, sorted(p.name for p in stand_in.iterdir())
             if stand_in.is_dir() else stand_in.read_text())
    assert after == before
    assert sudo and all(line.startswith("sudo -u spix ") for line in sudo.splitlines())


def test_install_stops_when_the_app_folder_is_a_link(tmp_path):
    run, base, app, home, etc, copy = _install_copy(tmp_path)
    stand_in = base / "elsewhere"
    stand_in.mkdir(mode=0o700)
    app.rename(base / "srv" / "old")
    app.symlink_to(stand_in)
    result, _ = run()
    assert result.returncode == 1 and "is not a folder" in result.stderr
    assert stand_in.stat().st_mode & 0o777 == 0o700


@pytest.mark.parametrize("weak", ["script group-writable", "unit group-writable", "logrotate a link",
                                  "folder world-writable", "unit owned by another"])
def test_install_runs_only_from_a_copy_spix_cannot_change(tmp_path, weak):
    run, base, app, home, etc, copy = _install_copy(tmp_path)
    if weak == "script group-writable":
        (copy / "install.sh").chmod(0o664)
    elif weak == "unit group-writable":
        (copy / "systemd" / "spix-website.service").chmod(0o664)
    elif weak == "logrotate a link":
        target = base / "evil-logrotate"
        target.write_text("/var/log/*.log { postrotate\n  id\n endscript }\n")
        (copy / "logrotate" / "spix").unlink()
        (copy / "logrotate" / "spix").symlink_to(target)
    elif weak == "folder world-writable":
        copy.parent.chmod(0o777)
    else:
        if os.geteuid() != 0:
            pytest.skip("only root can give a file to another owner")
        os.chown(copy / "systemd" / "spix-website.service", 1001, 1001)
    result, _ = run()
    assert result.returncode == 1 and "Stopped: root runs install.sh only from a copy" in result.stderr
    assert "Run deploy/push-install.sh from the Mac" in result.stderr
    assert not (etc / "logrotate.d" / "spix").exists() and not list((etc / "systemd").iterdir())


def test_install_walks_every_folder_up_to_the_root_and_refuses_spix_as_the_owner():
    script = (DEPLOY / "install.sh").read_text()
    assert "[[ $dir != / ]] || break" in script and 'SCRIPT="$HERE/$(basename "${BASH_SOURCE[0]}")"' in script
    assert "    spix|spix-staging) echo" in script
    lines = install_lines()
    assert lines.index("trusted_copy") < lines.index("if [[ $SSH_KEYS_ONLY == yes && $CLOSE_PUBLIC_SSH == no ]]; then")
    assert "chown" not in script and ">> " not in script.split("as_app()")[1]
    for line in lines:  # root's own installs go into /etc or make $APP, nothing spix controls
        if line.startswith("install ") and "-o" in line.split():
            assert line.startswith('install -d -o "$APP_USER" -g "$APP_USER" -m 750 "$APP"'), line
    assert 'install -m 644 "$HERE/logrotate/spix" /etc/logrotate.d/spix' in lines


def test_push_install_sends_the_released_deploy_folder_and_runs_it_from_there():
    script = (DEPLOY / "push-install.sh").read_text()
    assert subprocess.run(["bash", "-n", str(DEPLOY / "push-install.sh")]).returncode == 0
    assert "git fetch --quiet origin production" in script and 'HASH=$(git rev-parse origin/production)' in script
    assert script.index("git fetch") < script.index("git archive") and 'git archive --format=tar "$HASH" deploy' in script
    assert 'echo "$SCRIPT from production at $HASH"' in script and 'SCRIPT=install-staging.sh; shift' in script
    assert "mkdir -m 700 ~/spix-deploy" in script and "chmod -R go-w ~/spix-deploy" in script
    assert "sudo bash ~/spix-deploy/deploy/$SCRIPT" in script and "/srv/spix" not in script.split("set -euo")[1]


@pytest.mark.parametrize("user", ["spix", "spix-staging"])
def test_install_refuses_to_run_for_either_app_user(tmp_path, user):
    script = (DEPLOY / "install.sh").read_text()
    step = re.search(r"^owned_safely\(\) \{[^\n]*\n.*?^\}\n", script, re.M | re.S).group(0)
    result = subprocess.run(["bash", "-c", f"{step}\nowned_safely {tmp_path}"], capture_output=True, text=True,
                            env={"PATH": "/usr/bin:/bin", "SUDO_USER": user})
    assert result.returncode == 1 and f"not as {user}" in result.stderr


def test_the_staging_refusal_names_push_install_staging(tmp_path):
    script = (DEPLOY / "install-staging.sh").read_text()
    steps = "".join(re.search(rf"^{name}\(\) \{{[^\n]*\n.*?^\}}\n", script, re.M | re.S).group(0)
                    for name in ("owned_safely", "trusted_copy"))
    copy = tmp_path / "copy"
    copy.mkdir(mode=0o777)
    copy.chmod(0o777)  # writable by others: refused
    (copy / "install-staging.sh").write_text("")
    result = subprocess.run(["bash", "-c", f"HERE={copy}\nSCRIPT={copy}/install-staging.sh\n{steps}\ntrusted_copy"],
                            capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "SUDO_USER": "root"})
    assert result.returncode == 1 and "root runs install-staging.sh only" in result.stderr
    assert "Run deploy/push-install.sh --staging from the Mac" in result.stderr
