#!/usr/bin/env bash
# Set up the staging site on the Spix server (tracker D149, task 5): Ubuntu 24.04, run as root, from production's
# checkout. Safe to run more than once. It stops before any change until the live side is closed to other users
# (deploy/README.md, section 8).
#
#   sudo bash /srv/spix/deploy/install-staging.sh                    first run: the spix-staging user, its folders,
#                                                                     its GitHub key, the firewall rule for 8001
#   sudo bash /srv/spix/deploy/install-staging.sh                    after the clone: the venv, the log files, the
#                                                                     three units (installed, not enabled)
#   ... --deploy-key FILE.pub                                         the GitHub Action's public key, allowed to run
#                                                                     staging's deploy/deploy.sh only
#
# spix-staging is never in the spix group. The nightly rebuild's work folder is root's alone (700). It never enables or
# starts a unit and never reads an env file; staging's own is made by Scripts.ops.staging_env (deploy/README.md).
set -euo pipefail

LIVE=/srv/spix
STAGING=/srv/spix-staging
WORK=/srv/spix-staging-work
STAGING_USER=spix-staging
PYTHON_VERSION=3.13
HERE=$(cd "$(dirname "$0")" && pwd)
DEPLOY_KEY=
while (( $# )); do
  case "$1" in
    --deploy-key) DEPLOY_KEY=${2:?--deploy-key needs the public key file}; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
if [[ -n $DEPLOY_KEY ]]; then
  [[ -f $DEPLOY_KEY ]] || { echo "No such key file: $DEPLOY_KEY" >&2; exit 2; }
  DEPLOY_KEY="$(cd "$(dirname "$DEPLOY_KEY")" && pwd)/$(basename "$DEPLOY_KEY")"
fi
# Commands run as spix-staging inherit this folder; uv reads uv.toml from it.
cd /

say() { printf '\n== %s\n' "$*"; }
[[ $EUID -eq 0 ]] || { echo "Run it with sudo." >&2; exit 1; }

say "The live side must be closed to other users first"
live_mode=$(stat -c %a "$LIVE")
if [[ ${live_mode: -1} != 0 ]]; then
  echo "Stopped: $LIVE is $live_mode, so other users can look inside it. Close the live side first" \
       "(deploy/README.md, section 8). Nothing changed." >&2
  exit 1
fi

say "User $STAGING_USER and $STAGING"
id -u "$STAGING_USER" >/dev/null 2>&1 || useradd --create-home --shell /bin/bash spix-staging
if id -nG "$STAGING_USER" | tr ' ' '\n' | grep -qx spix; then
  echo "Stopped: $STAGING_USER is in the spix group, which may read the live files. Remove it first." >&2
  exit 1
fi
install -d -o "$STAGING_USER" -g "$STAGING_USER" -m 750 "$STAGING"
install -d -o root -g root -m 700 "$WORK"
HOME_DIR=$(getent passwd "$STAGING_USER" | cut -d: -f6)
install -d -o "$STAGING_USER" -g "$STAGING_USER" -m 700 "$HOME_DIR/.ssh"
if [[ ! -f "$HOME_DIR/.ssh/id_ed25519" ]]; then
  sudo -u "$STAGING_USER" ssh-keygen -q -t ed25519 -N "" -C "spix-staging-server" -f "$HOME_DIR/.ssh/id_ed25519"
fi
# GitHub's published host key (docs.github.com, "GitHub's SSH key fingerprints"): no trust-on-first-use.
KNOWN="$HOME_DIR/.ssh/known_hosts"
GITHUB_KEY="github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl"
grep -qxF "$GITHUB_KEY" "$KNOWN" 2>/dev/null || echo "$GITHUB_KEY" >> "$KNOWN"
chown "$STAGING_USER:$STAGING_USER" "$KNOWN"

say "Firewall: the staging website (8001) on Tailscale only"
ufw allow in on tailscale0 to any port 8001 proto tcp

say "sudo for staging's deploy: $STAGING_USER may restart the staging website, and nothing else"
cat > /etc/sudoers.d/spix-staging-deploy <<'CONF'
spix-staging ALL=(root) NOPASSWD: /usr/bin/systemctl try-restart spix-staging-website
CONF
chmod 440 /etc/sudoers.d/spix-staging-deploy
visudo -cf /etc/sudoers.d/spix-staging-deploy
if [[ -n $DEPLOY_KEY ]]; then
  # The same push-to-deploy key as production's, here allowed to run staging's deploy only: no shell, no forwarding.
  KEY_LINE="restrict,command=\"SPIX_APP=$STAGING SPIX_BRANCH=staging SPIX_SERVICES=spix-staging-website SPIX_WEBSITE=spix-staging-website SPIX_PORT=8001 /usr/bin/bash $STAGING/deploy/deploy.sh\" $(head -n 1 "$DEPLOY_KEY")"
  AUTH="$HOME_DIR/.ssh/authorized_keys"
  grep -qxF "$KEY_LINE" "$AUTH" 2>/dev/null || echo "$KEY_LINE" >> "$AUTH"
  chown "$STAGING_USER:$STAGING_USER" "$AUTH"
  chmod 600 "$AUTH"
fi

if [[ -d "$STAGING/.git" ]]; then
  cd "$STAGING"
  say "Python $PYTHON_VERSION and the venv from requirements.txt, as $STAGING_USER"
  sudo -u "$STAGING_USER" -H uv python install "$PYTHON_VERSION"
  [[ -x .venv/bin/python ]] || sudo -u "$STAGING_USER" -H uv venv --python "$PYTHON_VERSION" .venv
  WANT=$(sha256sum requirements.txt | cut -d' ' -f1)
  if [[ "$(cat .venv/.requirements.sha256 2>/dev/null)" != "$WANT" ]]; then
    sudo -u "$STAGING_USER" -H uv pip install --python .venv/bin/python -r requirements.txt
    echo "$WANT" | sudo -u "$STAGING_USER" tee .venv/.requirements.sha256 >/dev/null
  fi

  say "Log files, owned by $STAGING_USER"
  install -d -o "$STAGING_USER" -g "$STAGING_USER" -m 750 Index Index/logs
  for stream in stdout stderr; do
    log="Index/logs/website.$stream.log"
    [[ -e "$log" ]] || install -o "$STAGING_USER" -g "$STAGING_USER" -m 640 /dev/null "$log"
  done

  say "The three staging units, from production's checkout (installed, not enabled)"
  install -m 644 "$HERE"/staging/systemd/spix-staging-* /etc/systemd/system/
  systemctl daemon-reload
  STEP="Units installed. Next: the staging .env, the first rebuild and the start (deploy/README.md, section 9)."
else
  ORIGIN=$(sudo -u spix git -C "$LIVE" remote get-url origin)
  STEP="Next: add this key on GitHub as a second read-only deploy key, then clone and run this script again:
  $(cat "$HOME_DIR/.ssh/id_ed25519.pub")
  sudo -u $STAGING_USER git clone -b staging $ORIGIN $STAGING"
fi

say "Done"
echo "$STEP"
