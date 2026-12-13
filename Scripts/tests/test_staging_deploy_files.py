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


def test_the_staging_units_are_these_three_and_none_sits_with_productions():
    assert sorted(path.name for path in STAGING_UNITS.iterdir()) == [
        "spix-staging-refresh.service", "spix-staging-refresh.timer", "spix-staging-website.service"]
    assert not list((DEPLOY / "systemd").glob("spix-staging-*"))  # install.sh never installs staging


def test_the_staging_website_runs_as_its_own_user_behind_the_guard_and_cannot_see_production():
    service = unit("spix-staging-website.service")["Service"]
    assert service["User"] == ["spix-staging"] and service["Group"] == ["spix-staging"]
    assert service["WorkingDirectory"] == ["/srv/spix-staging"] and service["UMask"] == ["0027"]
    assert "SPIX_ROLE=staging" in service["Environment"] and "TZ=Europe/Bucharest" in service["Environment"]
    assert service["ExecStartPre"] == ["/srv/spix-staging/.venv/bin/python -B -m Scripts.ops.staging_guard"]
    assert service["ExecStart"] == [
        "/srv/spix-staging/.venv/bin/python -B -m uvicorn Scripts.web_app.api:app --host 0.0.0.0 --port 8001"]
    assert service["InaccessiblePaths"] == ["/srv/spix"] and service["NoNewPrivileges"] == ["yes"]
    assert service["StandardOutput"] == ["append:/srv/spix-staging/Index/logs/website.stdout.log"]


def test_the_rebuild_runs_productions_reviewed_code_as_root_at_0420():
    service = unit("spix-staging-refresh.service")["Service"]
    assert service["User"] == ["root"] and service["Type"] == ["oneshot"]
    assert service["WorkingDirectory"] == ["/srv/spix"]  # never the staging branch's unreleased code
    assert service["ExecStart"] == ["/srv/spix/.venv/bin/python -B -m Scripts.ops.staging_refresh"]
    timer = unit("spix-staging-refresh.timer")["Timer"]
    assert timer["OnCalendar"] == ["*-*-* 04:20:00 Europe/Bucharest"]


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
    assert 'install -d -o root -g root -m 700 "$WORK"' in script
    assert "ufw allow in on tailscale0 to any port 8001 proto tcp" in script
    assert "spix-staging ALL=(root) NOPASSWD: /usr/bin/systemctl try-restart spix-staging-website" in script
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
