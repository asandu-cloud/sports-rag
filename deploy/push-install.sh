#!/usr/bin/env bash
# Run install.sh on the server from a copy root can trust (tracker D150). On the owner's Mac, from the repo:
#
#   deploy/push-install.sh [install.sh options]     e.g. deploy/push-install.sh --ssh-keys-only
#   deploy/push-install.sh --staging [options]      install-staging.sh instead (D149)
#
# spix can edit everything in /srv/spix, so root never runs install.sh, the units or the logrotate file from there. This
# fetches origin/production, takes deploy/ at that hash (what the server was released at) from this checkout, copies it
# to ~/spix-deploy on the server and runs it there with sudo. Paths in the options (--deploy-key) are on the server.
set -euo pipefail

SERVER=${SPIX_SERVER:-ubuntu@spix-server}
SCRIPT=install.sh
if [[ ${1:-} == --staging ]]; then SCRIPT=install-staging.sh; shift; fi
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"

git fetch --quiet origin production
HASH=$(git rev-parse origin/production)
if [[ ! $HASH =~ ^[0-9a-f]{40}$ ]]; then
  echo "Could not read origin/production; nothing sent." >&2
  exit 1
fi
echo "$SCRIPT from production at $HASH"

# A fresh folder each time, closed to everyone but ubuntu; install.sh checks it again before acting.
git archive --format=tar "$HASH" deploy \
  | ssh "$SERVER" 'rm -rf ~/spix-deploy && mkdir -m 700 ~/spix-deploy && tar -x --no-same-owner -C ~/spix-deploy && chmod -R go-w ~/spix-deploy'
ssh -t "$SERVER" "sudo bash ~/spix-deploy/deploy/$SCRIPT $(printf '%q ' "$@")"
