#!/usr/bin/env bash
# Set up the Spix server (tracker D115): Ubuntu 24.04, run as root. Safe to run more than once.
#
#   sudo bash install.sh                      first run: the system, the spix user and its GitHub deploy key
#   deploy/push-install.sh                    after the clone, from the owner's Mac: the venv, the log files, logrotate,
#                                             the units (D150: root never runs the copy in /srv/spix, which spix can edit)
#   ... --close-public-ssh                    once you are connected over Tailscale: SSH on tailscale0 only
#   ... --deploy-key FILE.pub                 the GitHub Action's public key, allowed to run deploy/deploy.sh only;
#                                             given alone, it adds the key and the deploy's sudo rule and stops
#   ... --ssh-keys-only                       SSH by key only, no passwords, no root login (keep a session open);
#                                             without --close-public-ssh, it does only that (and --deploy-key) and stops
#
# A rerun never reopens public SSH once --close-public-ssh has closed it. A full run leaves ubuntu's sudo asking for
# its password before root (D155), once ubuntu has one.
#
# Root never follows a path spix controls (D150). It runs only from a copy that root or the sudo user owns, takes the
# units and logrotate file from that copy, and does every step on spix's own files as spix.
#
# Releases after that come through deploy/deploy.sh (push-to-deploy from the production branch, deploy/README.md).
#
# It never enables or starts a unit, never reads .env, and never calls a Spix API. See deploy/README.md.
set -euo pipefail

APP=/srv/spix
APP_USER=spix
ZONE=Europe/Bucharest
PYTHON_VERSION=3.13
UV_VERSION=0.8.0
CLOSE_PUBLIC_SSH=no
SSH_KEYS_ONLY=no
DEPLOY_KEY=
while (( $# )); do
  case "$1" in
    --close-public-ssh) CLOSE_PUBLIC_SSH=yes ;;
    --ssh-keys-only) SSH_KEYS_ONLY=yes ;;
    --deploy-key) DEPLOY_KEY=${2:?--deploy-key needs the public key file}; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
if [[ -n $DEPLOY_KEY ]]; then
  [[ -f $DEPLOY_KEY ]] || { echo "No such key file: $DEPLOY_KEY" >&2; exit 2; }
  DEPLOY_KEY="$(cd "$(dirname "$DEPLOY_KEY")" && pwd)/$(basename "$DEPLOY_KEY")"
fi
KEY_ONLY=no
if [[ -n $DEPLOY_KEY && $CLOSE_PUBLIC_SSH == no ]]; then KEY_ONLY=yes; fi
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
SCRIPT="$HERE/$(basename "${BASH_SOURCE[0]}")"
# Commands run as spix inherit this folder; uv reads uv.toml from it, and the caller's home is closed to spix.
cd /

say() { printf '\n== %s\n' "$*"; }
[[ $EUID -eq 0 ]] || { echo "Run it with sudo." >&2; exit 1; }

# Steps on spix's own files run as spix, so a link spix planted leads nowhere spix couldn't already reach (D150).
as_app() { sudo -u "$APP_USER" -- "$@"; }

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

deploy_access() {
  local home
  home=$(getent passwd "$APP_USER" | cut -d: -f6) || true  # getent fails for a missing user; say so below
  [[ -n $home ]] || { echo "No $APP_USER user yet: run install.sh without options first." >&2; exit 1; }
  if [[ -n $DEPLOY_KEY ]]; then
    # The push-to-deploy key (task 10) may run deploy.sh and nothing else: no shell, no forwarding.
    KEY_LINE="restrict,command=\"/usr/bin/bash $APP/deploy/deploy.sh\" $(head -n 1 "$DEPLOY_KEY")"
    AUTH="$home/.ssh/authorized_keys"
    as_app grep -qxF "$KEY_LINE" "$AUTH" 2>/dev/null || printf '%s\n' "$KEY_LINE" | as_app tee -a "$AUTH" >/dev/null
    as_app chmod 600 "$AUTH"
  fi

  say "sudo for the deploy (task 10): $APP_USER may restart the four long-running services, and nothing else"
  cat > /etc/sudoers.d/spix-deploy <<'CONF'
spix ALL=(root) NOPASSWD: /usr/bin/systemctl try-restart spix-website spix-fixtures-live spix-telegram-bot spix-owner-dashboard
CONF
  chmod 440 /etc/sudoers.d/spix-deploy
  visudo -cf /etc/sudoers.d/spix-deploy
}

admin_sudo() {
  # D155: cloud-init gave ubuntu root with no password. Root now asks for ubuntu's password; running as spix stays
  # passwordless (dev_copy, read-only checks). That file is ubuntu's only sudo rule, so it goes only once the new rule
  # parses, and never while ubuntu has no password: then only OVH's console could reach root.
  local rule=/etc/sudoers.d/91-ubuntu cloud=/etc/sudoers.d/90-cloud-init-users new status
  getent passwd ubuntu >/dev/null || { echo "Skipped: no ubuntu user, its sudo is left as it is." >&2; return 0; }
  usermod -aG systemd-journal ubuntu  # reads the logs without sudo (owner, 15 Dec)
  read -r _ status _ < <(passwd -S ubuntu)
  if [[ $status != P ]]; then
    echo "Skipped: ubuntu has no password, so its sudo is left as it is. Set one (sudo passwd ubuntu), then run" \
         "deploy/push-install.sh again." >&2
    return 0
  fi
  say "sudo for ubuntu (D155): root asks for its password, running as $APP_USER does not"
  new=$(mktemp /etc/sudoers.d/.91-ubuntu.XXXXXX)  # sudo skips names with a dot, so a half-made file is never read
  printf '%s\n' "ubuntu ALL=(ALL:ALL) ALL" "ubuntu ALL=($APP_USER) NOPASSWD: ALL" > "$new"
  chmod 440 "$new"
  if ! visudo -cf "$new"; then
    rm -f "$new"
    echo "visudo refused the new rule; nothing changed." >&2
    exit 1
  fi
  mv -f "$new" "$rule"
  if ! visudo -cq; then
    rm -f "$rule"
    echo "sudo's whole set-up no longer parsed with $rule; it is removed and $cloud kept." >&2
    exit 1
  fi
  rm -f "$cloud"
}

ssh_keys_only() {
  # Security review (D115, cyber): 05- sorts before cloud-init's 50-cloud-init.conf, and sshd keeps the first value
  # it reads, so this wins over its "PasswordAuthentication yes".
  local dropin=/etc/ssh/sshd_config.d/05-spix-keys-only.conf login_user=${SUDO_USER:-} login_home effective
  say "SSH: keys only, no root login ($dropin)"
  login_home=$(getent passwd "$login_user" | cut -d: -f6) || true
  if [[ -z $login_user || $login_user == root ]] \
      || ! grep -qE '^(ssh-|ecdsa-|sk-)' "$login_home/.ssh/authorized_keys" 2>/dev/null; then
    echo "Stopped: run it with sudo from the account you log in with by key (no key found for '${login_user:-?}')." >&2
    exit 1
  fi
  cat > "$dropin" <<'CONF'
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin no
CONF
  chmod 644 "$dropin"
  if ! sshd -t; then
    rm -f "$dropin"
    echo "sshd -t refused the new settings; they are removed and SSH was not reloaded." >&2
    exit 1
  fi
  systemctl try-reload-or-restart ssh
  effective=$(sshd -T | grep -Ei '^(passwordauthentication|kbdinteractiveauthentication|permitrootlogin) ' | sort)
  if [[ $effective != $'kbdinteractiveauthentication no\npasswordauthentication no\npermitrootlogin no' ]]; then
    echo "Warning: sshd still reports other values; another file in /etc/ssh/sshd_config.d may set them first:" >&2
    echo "$effective" >&2
  fi
}

# --ssh-keys-only without --close-public-ssh (run on the live server): SSH settings, and the deploy key if given, only.
if [[ $SSH_KEYS_ONLY == yes && $CLOSE_PUBLIC_SSH == no ]]; then
  if [[ -n $DEPLOY_KEY ]]; then deploy_access; fi
  ssh_keys_only
  say "Done: SSH by key only, nothing else"
  exit 0
fi

# --deploy-key alone (push-to-deploy set-up): the key and its sudo rule only, no packages, firewall, venv or units.
if [[ $KEY_ONLY == yes ]]; then
  deploy_access
  say "Done: the deploy key and its sudo rule, nothing else"
  exit 0
fi

say "Packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q git rsync sqlite3 ufw unattended-upgrades logrotate curl ca-certificates libgomp1

say "Time zone: $ZONE"
timedatectl set-timezone "$ZONE"

say "Security upgrades every day (unattended-upgrades, security only, no automatic reboot)"
cat > /etc/apt/apt.conf.d/20auto-upgrades <<'CONF'
APT::Periodic::Update-Package-Lists "1";
APT::Periodic::Unattended-Upgrade "1";
CONF

say "User $APP_USER and $APP"
id -u "$APP_USER" >/dev/null 2>&1 || useradd --create-home --shell /bin/bash "$APP_USER"
# /srv is root's, so spix can't swap $APP for a link after this check.
if [[ -L $APP || ( -e $APP && ! -d $APP ) ]]; then echo "Stopped: $APP is not a folder." >&2; exit 1; fi
install -d -o "$APP_USER" -g "$APP_USER" -m 750 "$APP"  # closed to other users (D149 task 4)
HOME_DIR=$(getent passwd "$APP_USER" | cut -d: -f6)
as_app install -d -m 700 "$HOME_DIR/.ssh"
if [[ ! -f "$HOME_DIR/.ssh/id_ed25519" ]]; then
  sudo -u "$APP_USER" ssh-keygen -q -t ed25519 -N "" -C "spix-server-deploy" -f "$HOME_DIR/.ssh/id_ed25519"
fi
# GitHub's published host key (docs.github.com, "GitHub's SSH key fingerprints"): no trust-on-first-use.
KNOWN="$HOME_DIR/.ssh/known_hosts"
GITHUB_KEY="github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl"
as_app grep -qxF "$GITHUB_KEY" "$KNOWN" 2>/dev/null || printf '%s\n' "$GITHUB_KEY" | as_app tee -a "$KNOWN" >/dev/null
deploy_access
admin_sudo

say "uv $UV_VERSION and Python $PYTHON_VERSION"
if ! command -v uv >/dev/null || [[ "$(uv --version | cut -d' ' -f2)" != "$UV_VERSION" ]]; then
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
fi
sudo -u "$APP_USER" -H uv python install "$PYTHON_VERSION"

firewall() {
  # Public SSH is opened only before Tailscale's SSH rule exists. After that a rerun never adds it back, so once
  # --close-public-ssh has closed it, it stays closed (a rerun for --deploy-key reopened it on 7 Dec).
  local added tailnet_ssh=no
  added=$(ufw show added)  # read whole first: under pipefail, grep -q could stop ufw early and read as "no rule"
  if grep -qxF "ufw allow in on tailscale0 to any port 22 proto tcp" <<<"$added"; then tailnet_ssh=yes; fi
  ufw default deny incoming
  ufw default allow outgoing
  if ip link show tailscale0 >/dev/null 2>&1; then
    for port in 22 8000 8300; do
      ufw allow in on tailscale0 to any port "$port" proto tcp
    done
    if [[ $CLOSE_PUBLIC_SSH == yes ]]; then
      ufw delete allow 22/tcp >/dev/null 2>&1 || true
    elif [[ $tailnet_ssh == no ]]; then
      ufw allow 22/tcp
    fi
  elif [[ $tailnet_ssh == no ]]; then
    ufw allow 22/tcp
  fi
  added=$(ufw show added)
  if ! grep -qxF "ufw allow 22/tcp" <<<"$added"; then
    PUBLIC_SSH="closed: SSH only over Tailscale"
  elif ip link show tailscale0 >/dev/null 2>&1; then
    PUBLIC_SSH="still open; run again with --close-public-ssh once you are connected over Tailscale"
  else
    PUBLIC_SSH="still open, because Tailscale is not up yet (no tailscale0); 8000 and 8300 stay closed"
  fi
}
say "Firewall: nothing in, except SSH, the website (8000) and the owner dashboard (8300) on Tailscale"
firewall
ufw --force enable
if [[ $SSH_KEYS_ONLY == yes ]]; then ssh_keys_only; fi

if [[ -d "$APP/.git" ]]; then
  cd "$APP"
  say "Python venv from requirements.txt"
  [[ -x .venv/bin/python ]] || sudo -u "$APP_USER" -H uv venv --python "$PYTHON_VERSION" .venv
  WANT=$(as_app sha256sum requirements.txt | cut -d' ' -f1)
  if [[ "$(as_app cat .venv/.requirements.sha256 2>/dev/null)" != "$WANT" ]]; then
    sudo -u "$APP_USER" -H uv pip install --python .venv/bin/python -r requirements.txt
    echo "$WANT" | sudo -u "$APP_USER" tee .venv/.requirements.sha256 >/dev/null
  fi

  say "Log files, owned by $APP_USER (systemd would create missing ones as root)"
  as_app install -d -m 750 Index Index/logs
  for unit in "$HERE"/systemd/spix-*.service; do
    job=$(basename "$unit" .service); job=${job#spix-}
    for stream in stdout stderr; do
      log="Index/logs/$job.$stream.log"
      [[ -e $log || -L $log ]] || as_app install -m 640 /dev/null "$log"
    done
  done

  say "logrotate and the systemd units from this copy (installed, not enabled), never from $APP"
  trusted_copy "$HERE/systemd" "$HERE/logrotate" "$HERE/logrotate/spix" "$HERE"/systemd/spix-*
  install -m 644 "$HERE/logrotate/spix" /etc/logrotate.d/spix
  install -m 644 "$HERE"/systemd/spix-*.service "$HERE"/systemd/spix-*.timer /etc/systemd/system/
  systemctl daemon-reload
  STEP="Units installed. Nothing is enabled: see deploy/README.md for seeding and the switch."
else
  STEP="Next: add this deploy key on GitHub (read only), then clone into $APP and run this script again:
$(as_app cat "$HOME_DIR/.ssh/id_ed25519.pub")"
fi

say "Done"
echo "Time zone: $(timedatectl show -p Timezone --value). Public SSH: $PUBLIC_SSH."
echo "$STEP"
