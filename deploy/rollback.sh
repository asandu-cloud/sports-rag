#!/usr/bin/env bash
# The emergency way back to a release that already ran (tracker D149, task 7). Run on main in the Mac's main folder,
# after `git fetch --tags origin`:
#   bash deploy/rollback.sh prod-YYYY-MM-DD-HHMM
# deploy.sh only fast-forwards, so going back is a new commit: this makes one commit whose files are exactly the
# tag's, with main's HEAD as its parent, checks `git diff --quiet <tag> HEAD`, and prints the push commands. It pushes
# nothing; pushing needs the owner's OK. The files already ran as that release, so no new checks are needed. It also
# takes main back to that version: work merged after the tag comes back later with `git revert <this commit>`.
# The normal way back is `git revert -m 1 <merge>` on main, the usual checks, then a release.
set -euo pipefail

main() {
  local tag=${1:-}
  if [[ ! $tag =~ ^(prod|staging)-[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{4}$ ]]; then
    echo "Usage: bash deploy/rollback.sh <prod-YYYY-MM-DD-HHMM or staging-YYYY-MM-DD-HHMM tag>" >&2
    exit 2
  fi
  if ! git rev-parse -q --verify "refs/tags/$tag" >/dev/null; then
    echo "There is no tag $tag here. Run git fetch --tags origin, then try again." >&2
    exit 1
  fi
  if [[ "$(git branch --show-current)" != main ]]; then
    echo "Run this on main, in the Mac's main folder. Nothing changed." >&2
    exit 1
  fi
  # The main folder always carries tracked changes that aren't ours (13 Dec), so only changes to files the rollback
  # would change stop it. git merge --ff-only refuses to overwrite local changes anyway.
  local overlap
  overlap=$(comm -12 <({ git diff --name-only; git diff --cached --name-only; } | sort -u) \
                     <(git diff --name-only HEAD "$tag" | sort -u))
  if [[ -n $overlap ]]; then
    echo "Uncommitted changes touch files the rollback would change; commit or set them aside first:" >&2
    printf '  %s\n' $overlap >&2
    echo "Nothing changed." >&2
    exit 1
  fi
  if ! git rev-parse -q --verify refs/remotes/origin/production >/dev/null; then
    echo "There is no origin/production here. Run git fetch origin, then try again." >&2
    exit 1
  fi
  if ! git merge-base --is-ancestor origin/production HEAD; then
    echo "origin/production has commits main lacks, so the server could not fast-forward. Merge them first." >&2
    exit 1
  fi

  local released before rollback_commit
  released=$(git rev-parse "$tag^{commit}")
  before=$(git rev-parse HEAD)
  if [[ "$(git rev-parse "$tag^{tree}")" == "$(git rev-parse 'HEAD^{tree}')" ]]; then
    echo "main already has the files of $tag; nothing to do."
    exit 0
  fi
  rollback_commit=$(git commit-tree "$tag^{tree}" -p HEAD \
    -m "Roll back to $tag (${released:0:7}): the same files as that release, an emergency return (D149)")
  git merge --ff-only --quiet "$rollback_commit"
  if ! git diff --quiet "$tag" HEAD; then
    git reset --quiet --keep "$before"
    echo "The new commit does not match $tag; main is back where it was." >&2
    exit 1
  fi
  echo "main now has the files of $tag in one new commit, $(git rev-parse --short HEAD)."
  echo "To release it, with the owner's OK:"
  echo "  git push origin main"
  echo "  git push origin $(git rev-parse HEAD):production"
  echo "To try it on staging first, push the same hash to :staging instead of :production."
}

main "$@"
