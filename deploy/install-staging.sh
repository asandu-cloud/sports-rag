#!/usr/bin/env bash
# Set up the staging site on the Spix server (tracker D149, task 5): Ubuntu 24.04, run as root. Safe to run more than
# once. It stops before any change until the live side is closed to other users (deploy/README.md, section 8).
#
#   deploy/push-install.sh --staging                  from the owner's Mac. First run: the spix-staging user, the
#                                                     spix-feed group, the folders, its GitHub key, the firewall rule
#   deploy/push-install.sh --staging                  after the clone: the venv, the log files, the units (installed,
#                                                     not enabled)
#   ... --deploy-key FILE.pub                         the GitHub Action's public key (a path on the server), allowed
#                                                     to run staging's deploy/deploy.sh only
#
# Like install.sh (D150), it runs only from a copy that root or the owner alone can change, never from /srv/spix, which
# spix can edit, and takes the units from that copy. push-install.sh copies deploy/ at origin/production there.
#
# spix-staging is never in the spix group. The nightly rebuild has no root step: spix scrubs a copy in the hand-off's
# work folder (spix's alone, 700) and renames it into the hand-off's copy folder (spix:spix-feed 2770), where
# spix-staging takes it. Group spix-feed has no members: the units that need it hold it for their run only
# (SupplementaryGroups). The database in /srv/spix-staging/Index stays owned by spix (660, group spix-feed); that is
# safe only while /srv/spix-staging is 750 spix-staging and never opened to spix.
# Root never follows or changes ownership of a path spix or spix-staging controls: what lives in a user's own folders
# is made by that user (sudo -u), and root only makes folders directly under /srv, which only root can write.
# It never enables or starts a unit and never reads an env file; staging's own is made by Scripts.ops.staging_env.
set -euo pipefail

LIVE=/srv/spix
STAGING=/srv/spix-staging
HANDOFF=/srv/spix-handoff
STAGING_USER=spix-staging
FEED=spix-feed
REPO=git@github.com:asandu-cloud/sports-rag.git  # fixed here, never read from spix's own git settings
PYTHON_VERSION=3.13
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
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
SCRIPT="$HERE/$(basename "${BASH_SOURCE[0]}")"
# Commands run as spix-staging inherit this folder; uv reads uv.toml from it.
cd /

say() { printf '\n== %s\n' "$*"; }
[[ $EUID -eq 0 ]] || { echo "Run it with sudo." >&2; exit 1; }

# install.sh's checks, word for word (D150; a test holds them equal).
owned_safely() {  # each path: no link, owned by root or the sudo user, not writable by group or others
  local path perms uid sudo_uid
  case ${SUDO_USER:-root} in  # the same text in install-staging.sh (D150)
    spix|spix-staging) echo "Run it as the owner, not as ${SUDO_USER}." >&2; return 1 ;;
  esac
  sudo_uid=$(id -u "${SUDO_USER:-root}")
  for path in "$@"; do
    [[ -e $path && ! -L $path ]] || { echo "$path: missing or a link" >&2; return 1; }
    read -r perms _ uid _ < <(ls -ldn "$path")
    [[ ${perms:5:1} != w && ${perms:8:1} != w ]] || { echo "$path: writable by group or others" >&2; return 1; }
    [[ $uid == 0 || $uid == "$sudo_uid" ]] || { echo "$path: owned by uid $uid" >&2; return 1; }
  done
}

trusted_copy() {  # the script, the given files, and every folder above the script
  local dir=$HERE paths=("$SCRIPT" "$@")
  while true; do
    paths+=("$dir")
    [[ $dir != / ]] || break
    dir=$(dirname "$dir")
  done
  if ! owned_safely "${paths[@]}"; then
    local name push=deploy/push-install.sh
    name=$(basename "$SCRIPT")
    [[ $name != install-staging.sh ]] || push+=" --staging"
    echo "Stopped: root runs $name only from a copy that root or ${SUDO_USER:-root} alone can change. Run" \
         "$push from the Mac (deploy/README.md). Nothing changed." >&2
    exit 1
  fi
}
trusted_copy

say "The live side must be closed to other users first"
live_mode=$(stat -c %a "$LIVE")
if [[ ${live_mode: -1} != 0 ]]; then
  echo "Stopped: $LIVE is $live_mode, so other users can look inside it. Close the live side first" \
       "(deploy/README.md, section 8). Nothing changed." >&2
  exit 1
fi

say "User $STAGING_USER, group $FEED and the folders"
id -u "$STAGING_USER" >/dev/null 2>&1 || useradd --create-home --shell /bin/bash spix-staging
if id -nG "$STAGING_USER" | tr ' ' '\n' | grep -qx spix; then
  echo "Stopped: $STAGING_USER is in the spix group, which may read the live files. Remove it first." >&2
  exit 1
fi
getent group "$FEED" >/dev/null || groupadd --system "$FEED"
if [[ -n "$(getent group "$FEED" | cut -d: -f4)" ]]; then
  echo "Stopped: group $FEED has members; the units hold it for their run only. Remove them first." >&2
  exit 1
fi
if [[ -n "$(find "$LIVE" -xdev -group "$FEED" -print -quit)" ]]; then
  echo "Stopped: something under $LIVE has group $FEED, which staging's units hold. Put it back to spix first." >&2
  exit 1
fi
install -d -o "$STAGING_USER" -g "$STAGING_USER" -m 750 "$STAGING"
install -d -o root -g "$FEED" -m 750 "$HANDOFF"
install -d -o spix -g spix -m 700 "$HANDOFF/work"
install -d -o spix -g "$FEED" -m 2770 "$HANDOFF/copy"
HOME_DIR=$(getent passwd "$STAGING_USER" | cut -d: -f6)
as_staging() { sudo -u "$STAGING_USER" -H "$@"; }
as_staging install -d -m 700 "$HOME_DIR/.ssh"
as_staging test -f "$HOME_DIR/.ssh/id_ed25519" \
  || as_staging ssh-keygen -q -t ed25519 -N "" -C "spix-staging-server" -f "$HOME_DIR/.ssh/id_ed25519"
# GitHub's published host key (docs.github.com, "GitHub's SSH key fingerprints"): no trust-on-first-use.
KNOWN="$HOME_DIR/.ssh/known_hosts"
GITHUB_KEY="github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl"
as_staging grep -qxF "$GITHUB_KEY" "$KNOWN" 2>/dev/null || printf '%s\n' "$GITHUB_KEY" | as_staging tee -a "$KNOWN" >/dev/null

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
  as_staging grep -qxF "$KEY_LINE" "$AUTH" 2>/dev/null || printf '%s\n' "$KEY_LINE" | as_staging tee -a "$AUTH" >/dev/null
  as_staging chmod 600 "$AUTH"
fi

if as_staging test -d "$STAGING/.git"; then
  cd "$STAGING"
  say "Python $PYTHON_VERSION and the venv from requirements.txt, as $STAGING_USER"
  as_staging uv python install "$PYTHON_VERSION"
  as_staging test -x .venv/bin/python || as_staging uv venv --python "$PYTHON_VERSION" .venv
  WANT=$(as_staging sha256sum requirements.txt | cut -d' ' -f1)
  if [[ "$(as_staging cat .venv/.requirements.sha256 2>/dev/null)" != "$WANT" ]]; then
    as_staging uv pip install --python .venv/bin/python -r requirements.txt
    echo "$WANT" | as_staging tee .venv/.requirements.sha256 >/dev/null
  fi

  say "Log files, made by $STAGING_USER"
  as_staging install -d -m 750 Index Index/logs Output
  for stream in stdout stderr; do
    as_staging sh -c 'f=$1; [ -e "$f" ] || install -m 640 /dev/null "$f"' sh "Index/logs/website.$stream.log"
  done

  say "The staging units (installed, not enabled)"
  trusted_copy "$HERE/staging" "$HERE/staging/systemd" "$HERE"/staging/systemd/spix-staging-*
  install -m 644 "$HERE"/staging/systemd/spix-staging-* /etc/systemd/system/
  systemctl daemon-reload
  STEP="Units installed. Next: the staging .env, the first rebuild and the start (deploy/README.md, section 9)."
else
  STEP="Next: add this key on GitHub as a second read-only deploy key, then clone and run this script again:
  $(as_staging cat "$HOME_DIR/.ssh/id_ed25519.pub")
  sudo -u $STAGING_USER git clone -b staging $REPO $STAGING"
fi

say "Done"
echo "$STEP"
