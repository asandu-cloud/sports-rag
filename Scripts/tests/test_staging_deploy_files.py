"""The staging site's units, installer and workflow (tracker D149, task 5). Production's files stay as they were."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy"
STAGING_UNITS = DEPLOY / "staging" / "systemd"
INSTALL = DEPLOY / "install-staging.sh"


def unit(name):
    sections, current = {}, None
    for line in (STAGING_UNITS / name).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            if line.startswith("["):
                current = sections.setdefault(line.strip("[]"), {})
            else:
                key, _, value = line.partition("=")
                current.setdefault(key, []).append(value)
    return sections


def test_the_staging_units_are_these_six_and_none_sits_with_productions():
    assert sorted(path.name for path in STAGING_UNITS.iterdir()) == [
        "spix-staging-alert@.service", "spix-staging-export.service", "spix-staging-pull.service",
        "spix-staging-release.service", "spix-staging-release.timer", "spix-staging-website.service"]
    assert not list((DEPLOY / "systemd").glob("spix-staging-*"))  # install.sh never installs staging


def test_the_staging_website_runs_as_its_own_user_behind_the_guard_and_cannot_see_production():
    service = unit("spix-staging-website.service")["Service"]
    assert service["User"] == ["spix-staging"] and service["Group"] == ["spix-staging"]
    assert service["SupplementaryGroups"] == ["spix-feed"]
    assert service["WorkingDirectory"] == ["/srv/spix-staging"] and service["UMask"] == ["0027"]
    assert "SPIX_ROLE=staging" in service["Environment"] and "TZ=Europe/Bucharest" in service["Environment"]
    assert service["ExecStartPre"] == ["/srv/spix-staging/.venv/bin/python -B -m Scripts.ops.staging_guard"]
    assert service["ExecStart"] == [
        "/srv/spix-staging/.venv/bin/python -B -m uvicorn Scripts.web_app.api:app --host 0.0.0.0 --port 8001"]
    assert service["InaccessiblePaths"] == ["/srv/spix"] and service["NoNewPrivileges"] == ["yes"]
    assert service["StandardOutput"] == ["append:/srv/spix-staging/Index/logs/website.stdout.log"]


def test_the_rebuild_is_three_steps_chained_each_as_its_own_user():
    release, export, pull = (unit(f"spix-staging-{step}.service") for step in ("release", "export", "pull"))
    assert release["Unit"]["OnSuccess"] == ["spix-staging-export.service"]
    assert export["Unit"]["OnSuccess"] == ["spix-staging-pull.service"]
    for step, sections in (("release", release), ("export", export), ("pull", pull)):
        assert sections["Unit"]["OnFailure"] == [f"spix-staging-alert@{step}.service"]
        assert sections["Service"]["Type"] == ["oneshot"] and sections["Service"]["NoNewPrivileges"] == ["yes"]
        assert sections["Service"]["ExecStart"][0].endswith(f"-m Scripts.ops.staging_refresh {step}")
    assert release["Service"]["User"] == pull["Service"]["User"] == ["spix-staging"]
    assert export["Service"]["User"] == ["spix"] and export["Service"]["SupplementaryGroups"] == ["spix-feed"]
    assert "SupplementaryGroups" not in release["Service"]  # release touches only its own folder
    for sections in (release, pull):
        assert sections["Service"]["InaccessiblePaths"] == ["/srv/spix"]
    assert release["Service"]["ExecStartPre"] == ["+/usr/bin/systemctl stop spix-staging-website"]
    assert pull["Service"]["ExecStartPost"] == ["+/usr/bin/systemctl start spix-staging-website"]
    timer = unit("spix-staging-release.timer")["Timer"]
    assert timer["OnCalendar"] == ["*-*-* 04:20:00 Europe/Bucharest"] and timer["Persistent"] == ["false"]
    alert = unit("spix-staging-alert@.service")["Service"]
    assert alert["User"] == ["spix"] and alert["ExecStart"] == [
        "/srv/spix/.venv/bin/python -B -m Scripts.ops.staging_refresh alert %i"]


def test_no_staging_unit_runs_as_root_and_each_runs_only_its_own_users_code():
    # Orchestrator's review of task 5: root running /srv/spix's venv would let whoever controls spix become root.
    # The only root lines allowed: the fixed stop and start of the staging website, in these root-owned files.
    owners = {"spix": "/srv/spix/", "spix-staging": "/srv/spix-staging/"}
    fixed = {"+/usr/bin/systemctl stop spix-staging-website", "+/usr/bin/systemctl start spix-staging-website"}
    for path in STAGING_UNITS.glob("*.service"):
        service = unit(path.name)["Service"]
        assert service.get("User") in (["spix"], ["spix-staging"]), path.name
        user = service["User"][0]
        for key in ("ExecStartPre", "ExecStart", "ExecStartPost", "ExecStop", "ExecStopPost", "ExecReload"):
            for command in service.get(key, []):
                assert command in fixed or command.startswith(owners[user]), (path.name, command)
                assert command in fixed or command[0] not in "+!", (path.name, command)


def test_no_staging_unit_names_a_secret_or_an_env_file():
    for path in STAGING_UNITS.iterdir():
        text = "\n".join(line for line in path.read_text().splitlines() if not line.lstrip().startswith("#"))
        assert "EnvironmentFile" not in text and ".env" not in text, path.name
        assert not re.search(r"(?i)key|token|secret|password", text), path.name


def test_install_staging_makes_a_separate_closed_user_and_never_starts_anything():
    script = INSTALL.read_text()
    assert subprocess.run(["bash", "-n", str(INSTALL)]).returncode == 0
    assert "useradd --create-home --shell /bin/bash spix-staging" in script
    assert 'id -nG "$STAGING_USER" | tr \' \' \'\\n\' | grep -qx spix' in script  # never in the spix group
    assert 'install -d -o "$STAGING_USER" -g "$STAGING_USER" -m 750 "$STAGING"' in script
    assert 'install -d -o root -g "$FEED" -m 750 "$HANDOFF"' in script
    assert 'install -d -o spix -g spix -m 700 "$HANDOFF/work"' in script
    assert 'install -d -o spix -g "$FEED" -m 2770 "$HANDOFF/copy"' in script
    assert 'find "$LIVE" -xdev -group "$FEED" -print -quit' in script  # nothing live ever has group spix-feed
    assert "usermod" not in script and "gpasswd" not in script  # spix-feed has no members; units hold it per run
    assert "ufw allow in on tailscale0 to any port 8001 proto tcp" in script
    assert "spix-staging ALL=(root) NOPASSWD: /usr/bin/systemctl try-restart spix-staging-website" in script
    assert script.count("NOPASSWD") == 1  # the nightly stop and start live in the root-owned units
    assert not re.search(r"systemctl (enable|start|restart)", script)
    assert not re.search(r"(cat|source|\.|<)\s+\S*\.env\b", script)


def test_the_staging_deploy_key_may_only_run_stagings_deploy():
    script = INSTALL.read_text()
    assert ('command=\\"SPIX_APP=$STAGING SPIX_BRANCH=staging SPIX_SERVICES=spix-staging-website '
            'SPIX_WEBSITE=spix-staging-website SPIX_PORT=8001 /usr/bin/bash $STAGING/deploy/deploy.sh\\"') in script
    assert "restrict," in script


def test_install_staging_refuses_until_the_live_side_is_closed():
    script = INSTALL.read_text()
    assert 'stat -c %a "$LIVE"' in script and "deploy/README.md, section 8" in script


def test_the_staging_workflow_deploys_the_staging_branch_as_spix_staging_and_tags_it():
    text = (ROOT / ".github" / "workflows" / "deploy-staging.yml").read_text()
    assert "on:\n  push:\n    branches: [staging]\n" in text
    assert re.search(r"uses: tailscale/github-action@[0-9a-f]{40}  # v3\.\d+\.\d+\n", text)
    assert "group: deploy-staging" in text and "cancel-in-progress: false" in text
    assert '"spix-staging@$HOST" "$GITHUB_SHA"' in text and "StrictHostKeyChecking=yes" in text
    assert set(re.findall(r"secrets\.(\w+)", text)) == {"TAILSCALE_AUTHKEY", "DEPLOY_SSH_KEY", "DEPLOY_KNOWN_HOSTS",
                                                        "DEPLOY_HOST"}
    deploy, tag = text.split("\n  tag:\n")
    assert "permissions:\n  contents: read" in deploy and "contents: write" not in deploy
    assert "needs: deploy" in tag and "contents: write" in tag and "uses:" not in tag
    assert "date -u +staging-%Y-%m-%d-%H%M" in tag


def test_install_staging_never_has_root_follow_or_give_away_a_users_path():
    # Cyber's item 7: a link planted at ~/.ssh/known_hosts must not let root hand /etc/shadow to the user. So root never
    # chowns or chmods, and every command on a path inside a user's own folders runs as that user.
    lines = [line.strip() for line in INSTALL.read_text().splitlines() if line.strip() and not line.strip().startswith("#")]
    assert not any(re.match(r"(chown|chmod|chgrp)\b", line) for line in lines if "sudoers" not in line)
    users_paths = re.compile(r'"\$(KNOWN|AUTH)"|\$HOME_DIR/\.ssh|\b(Index|requirements\.txt|\.venv)\b')
    for line in lines:
        if users_paths.search(line) and not line.startswith(("say ", "echo ", "STEP=", "KNOWN=", "AUTH=")):
            assert "as_staging" in line, line
    assert "spix-feed" not in (DEPLOY / "install.sh").read_text()  # production's installer never touches it


def test_the_clone_address_is_fixed_never_read_from_spixs_repository():
    # Cyber: a compromised spix could point staging's clone at another repository through its own git config.
    script = INSTALL.read_text()
    assert "remote get-url" not in script
    assert 'REPO=git@github.com:asandu-cloud/sports-rag.git' in script


def _function(script, name):
    return re.search(rf"^{name}\(\) \{{[^\n]*\n.*?^\}}\n", script, re.M | re.S).group(0)


def test_install_staging_carries_installs_trust_checks_byte_for_byte():
    # D150: root runs an installer only from a copy root or the owner alone can change; one text for both scripts.
    production, staging = (DEPLOY / "install.sh").read_text(), INSTALL.read_text()
    for name in ("owned_safely", "trusted_copy"):
        assert _function(staging, name) == _function(production, name), name
    assert 'HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)\nSCRIPT="$HERE/$(basename "${BASH_SOURCE[0]}")"\n' in staging
    lines = [line.strip() for line in staging.splitlines()]
    root_check = lines.index('[[ $EUID -eq 0 ]] || { echo "Run it with sudo." >&2; exit 1; }')
    assert lines.index("cd /") < root_check
    first_change = next(i for i, line in enumerate(lines) if line.startswith(("useradd", "groupadd", "install ", "ufw")))
    assert lines.index("trusted_copy") < first_change and lines.index("trusted_copy") > root_check
    units = lines.index('install -m 644 "$HERE"/staging/systemd/spix-staging-* /etc/systemd/system/')
    assert lines[units - 1] == 'trusted_copy "$HERE/staging" "$HERE/staging/systemd" "$HERE"/staging/systemd/spix-staging-*'


def test_nothing_tells_anyone_to_run_the_staging_installer_from_the_live_folder():
    for path in (INSTALL, DEPLOY / "README.md", DEPLOY / "deploy.sh", DEPLOY / "push-install.sh"):
        assert "bash /srv/spix/deploy/install-staging.sh" not in path.read_text(), path.name
    assert "deploy/push-install.sh --staging" in INSTALL.read_text()


def test_the_runbook_covers_setup_release_stop_and_the_rehearsal_and_stops_every_staging_unit():
    text = (DEPLOY / "README.md").read_text()
    section = text[text.index("## 9. The staging site"):]
    stop = next(line.strip() for line in section.splitlines() if line.strip().startswith("sudo systemctl disable --now"))
    named = {name if "." in name else f"{name}.service" for name in stop.split()[4:]}
    assert named == {path.name for path in STAGING_UNITS.iterdir() if "@" not in path.name}
    assert not any(name.startswith("spix-") and not name.startswith("spix-staging-") for name in named)
    for step in ("deploy/push-install.sh --staging", "staging_env export", "staging_env write",
                 "spix-staging-release.service", "bash deploy/rollback.sh", ":staging", "staging-", "ufw status",
                 ":8000", ":8001", "SupplementaryGroups", "never open"):
        assert step in section, step
    assert "sudo .venv/bin/python" not in section and "sudo bash /srv/spix" not in section  # no root runs spix's code
