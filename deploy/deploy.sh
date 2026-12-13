#!/usr/bin/env bash
# Bring the Spix server to the newest commit on `production` (tracker D115, server-move task 10). Run as spix:
#   by the GitHub Action, over SSH as a forced command (the pushed commit arrives in SSH_ORIGINAL_COMMAND);
#   by hand: sudo -u spix bash /srv/spix/deploy/deploy.sh [commit]
# It waits while the daily refresh runs or its gate marker is there (up to 90 minutes), fast-forwards to
# origin/production (never a merge or a reset), installs requirements.txt only when it changed, restarts the website
# and the three long-running services if they are running, and prints the commit now running. Timer jobs take the new
# code at their next run. Changed unit files need `deploy/push-install.sh` from the Mac (D150), and the run says so.
# The staging site (D149) runs the same script as spix-staging, with settings from its SSH forced command:
#   SPIX_APP=/srv/spix-staging SPIX_BRANCH=staging SPIX_SERVICES=spix-staging-website SPIX_WEBSITE=spix-staging-website
#   SPIX_PORT=8001. Only production waits for the daily refresh, which writes production's data alone.
set -euo pipefail
# Files closed to other users (D149 task 4). As the SSH forced command it runs outside the units' UMask.
umask 027

main() {
  local app=${SPIX_APP:-/srv/spix} wait_max=${DEPLOY_WAIT_MAX:-5400} poll=${DEPLOY_POLL:-60}
  local branch=${SPIX_BRANCH:-production} website=${SPIX_WEBSITE:-spix-website} port=${SPIX_PORT:-8000}
  local expected=${1:-${SSH_ORIGINAL_COMMAND:-}}
  local services=${SPIX_SERVICES:-spix-website spix-fixtures-live spix-telegram-bot spix-owner-dashboard}
  if [[ -n $expected && ! $expected =~ ^[0-9a-f]{7,40}$ ]]; then
    echo "deploy.sh takes one commit hash or nothing." >&2
    exit 2
  fi
  cd "$app"
  if [[ "$(git branch --show-current)" != "$branch" ]]; then
    echo "The server is not on the $branch branch; nothing deployed." >&2
    exit 1
  fi

  local waited=0
  while [[ $branch == production ]] \
      && { systemctl is-active --quiet spix-daily-data-refresh.service || [[ -e Index/platform.db.refresh-incomplete ]]; }; do
    if (( waited >= wait_max )); then
      echo "The daily refresh still holds the data after ${waited} s; nothing deployed. Run the deploy again later."
      exit 75
    fi
    echo "Waiting: the daily refresh holds the data."
    sleep "$poll"
    waited=$(( waited + (poll > 0 ? poll : 1) ))
  done

  local old new
  old=$(git rev-parse HEAD)
  git fetch --quiet origin "$branch"
  if [[ -n $expected ]] && ! git merge-base --is-ancestor "$expected" "origin/$branch" 2>/dev/null; then
    echo "Commit $expected is not on origin/$branch; nothing deployed." >&2
    exit 1
  fi
  if ! git merge --ff-only --quiet "origin/$branch"; then
    echo "The server's copy has commits $branch does not; nothing deployed. Look before going on." >&2
    exit 1
  fi
  new=$(git rev-parse HEAD)
  if [[ $old == "$new" ]]; then
    echo "Already running $(git log -1 --format='%h %s')"
    exit 0
  fi

  local want
  want=$(hash_of requirements.txt)
  if [[ "$(cat .venv/.requirements.sha256 2>/dev/null)" != "$want" ]]; then
    echo "requirements.txt changed: installing."
    uv pip install --python .venv/bin/python -r requirements.txt
    echo "$want" > .venv/.requirements.sha256
  fi
  if ! git diff --quiet "$old" "$new" -- deploy/systemd deploy/logrotate deploy/install.sh; then
    echo "::warning::The server's unit files changed: run deploy/push-install.sh from the Mac (never sudo bash /srv/spix/deploy/install.sh, D150), then restart what changed."
  fi
  if ! git diff --quiet "$old" "$new" -- deploy/staging deploy/install-staging.sh; then
    echo "::warning::The staging units changed: once production carries them, run deploy/push-install.sh --staging from the Mac (D150)."
  fi

  # try-restart restarts only what runs, so before the switch nothing starts. The sudoers rule allows this one line.
  sudo -n systemctl try-restart $services
  # Any answer below 500 means it is up: with the preview password on (D147) every page answers 401 (7 Dec).
  if systemctl is-active --quiet "$website"; then
    local try code
    for try in $(seq 1 30); do
      code=$(curl -sS -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:$port/" || true)
      if [[ $code =~ ^[1-4][0-9][0-9]$ ]]; then
        echo "The website answers (HTTP $code)."
        break
      fi
      if (( try == 30 )); then
        echo "The website did not answer after the restart (last HTTP ${code:-000})." >&2
        exit 1
      fi
      sleep "${DEPLOY_ANSWER_POLL:-2}"
    done
  fi
  echo "Running $(git log -1 --format='%h %s')"
}

hash_of() {
  if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

main "$@"
exit
