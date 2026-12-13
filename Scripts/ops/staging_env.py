"""Build the staging site's .env from production's, by allow-list (tracker D149, task 3).

    sudo /srv/spix-staging/.venv/bin/python -I -m Scripts.ops.staging_env \
        --production /srv/spix/.env --out /srv/spix-staging/.env --owner spix-staging

Run as root, since production's .env is 600 and owned by spix. It copies only the switches named in ``COPIED``, and
only when production sets them, then sets staging's own values: ``SPIX_ROLE=staging``, its own database, its own
preview cookie name, line-ups and live status off (they would spend production's API-Football budget). The sign-in
secret and the preview password are staging's own: made (the password is asked for, not echoed) the first time and
kept on every rebuild after, so nobody is signed out. Everything else, every key, token and password among it, is
left out. It prints names only, never a value.
"""
from __future__ import annotations

import argparse
import getpass
import os
import re
import secrets
import shutil
import sys
from pathlib import Path
from typing import Callable, Mapping

from Scripts.rag_ingest.core.engine_switches import SWITCHES

STAGING_ROOT = Path("/srv/spix-staging")
COPIED = (
    *SWITCHES,  # the nine engine switches and DOCUMENT_STORE: staging reads matches exactly as production does
    "PLATFORM_ENABLED",  # accounts go through platform.db, scrubbed each night (D149)
    "SPIX_RECOMMENDATIONS", "SPIX_BEFORE_KICKOFF", "SPIX_PICK_EVIDENCE", "SPIX_PICK_NOTES", "SPIX_VOTE_MARKETS",
    "SPIX_1X2", "SPIX_FIXTURES_TAB", "SPIX_STATS_QUESTIONS", "SPIX_STATS_STORE", "SPIX_BET_TRACKER",
    "SPIX_TELEGRAM_BOT", "SPIX_TELEGRAM_BOT_USERNAME",
)
STAGING_SETS = {
    "SPIX_ROLE": "staging",
    "DATABASE_URL": f"sqlite:///{STAGING_ROOT}/Index/platform.db",
    "SPIX_PREVIEW_COOKIE": "spix_preview_staging",  # cookies ignore ports: 8000 and 8001 would sign each other out
    "SPIX_LINEUPS": "off",
    "SPIX_LIVE_STATUS": "off",
}
STAGING_SECRETS = ("JWT_SECRET", "SPIX_PREVIEW_PASSWORD")
NEVER = {
    "SPIX_TELEGRAM_BOT_TOKEN": "a token",
    "SPIX_LIVE_FEED_DB": "a path to production's file",
    "SPIX_BET_TRACKER_DB": "a path to production's file",
    "SPIX_TELEGRAM_BOT_DB": "a path to production's file",
    "SPIX_OPS_ALERT_DIR": "a path to production's folder",
    "SPIX_RUNNER_HOST_FILE": "the jobs' runner marker; staging runs no jobs",
    "SPIX_FIXTURES_LIVE_DAILY_CAP": "the poller's cap; staging runs no poller",
    "SPIX_BET_TRACKER_DAILY_CAP": "the tracker's cap; staging runs no tracker",
    "SPIX_APP": "deploy.sh's folder setting, not an .env line",
}
_BARE = re.compile(r"^[A-Za-z0-9_.:/,+@=-]*$")


def build(production: Mapping[str, str | None], existing: Mapping[str, str | None], *,
          ask_password: Callable[[], str]) -> tuple[dict[str, str], dict[str, list[str]]]:
    values = {name: production[name] for name in COPIED if production.get(name)}
    values.update(STAGING_SETS)
    values["JWT_SECRET"] = existing.get("JWT_SECRET") or secrets.token_urlsafe(48)
    values["SPIX_PREVIEW_PASSWORD"] = existing.get("SPIX_PREVIEW_PASSWORD") or ask_password()
    report = {"copied": sorted(name for name in COPIED if name in values and name not in STAGING_SETS),
              "staging_own": sorted([*STAGING_SETS, *STAGING_SECRETS]),
              "left_out": sorted(name for name in production if name not in values)}
    return values, report


def _line(name: str, value: str) -> str:
    if _BARE.match(value):
        return f"{name}={value}\n"
    return '{}="{}"\n'.format(name, value.replace("\\", "\\\\").replace('"', '\\"'))


def write(path: Path, values: Mapping[str, str], owner: str | None = None) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.unlink(missing_ok=True)
    with os.fdopen(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as handle:
        handle.write("# Built by Scripts.ops.staging_env from production's .env (D149). Rebuild rather than edit.\n")
        handle.writelines(_line(name, value) for name, value in values.items())
    if owner:
        shutil.chown(partial, owner, owner)
    os.replace(partial, path)


def _ask_password() -> str:
    while True:
        first = getpass.getpass("Staging's own preview password (not production's): ")
        if first and first == getpass.getpass("Again: "):
            return first
        print("Empty, or the two differ. Try again.", file=sys.stderr)


def main(argv=None) -> int:
    from dotenv import dotenv_values

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--production", type=Path, default=Path("/srv/spix/.env"))
    parser.add_argument("--out", type=Path, default=STAGING_ROOT / ".env")
    parser.add_argument("--owner", help="the user that owns the file, e.g. spix-staging (needs root)")
    args = parser.parse_args(argv)
    existing = dotenv_values(args.out) if args.out.exists() else {}
    values, report = build(dotenv_values(args.production), existing, ask_password=_ask_password)
    write(args.out, values, args.owner)
    print(f"Wrote {args.out} (600{', owned by ' + args.owner if args.owner else ''}).")
    for title, key in (("Copied from production", "copied"), ("Staging's own", "staging_own"),
                       ("Left out", "left_out")):
        print(f"{title}: {', '.join(report[key]) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
