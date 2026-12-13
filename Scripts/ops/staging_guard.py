"""The staging site's start-up guard (tracker D149, task 3).

The website calls ``enforce()`` before it builds the app, and the staging unit runs it first as
``python -m Scripts.ops.staging_guard``. On production (no ``SPIX_ROLE=staging``) it does nothing. On staging it
refuses to start, naming each reason and never a value, when:
- the database is outside ``/srv/spix-staging``;
- any key, token, secret or password is set, other than staging's own sign-in secret and preview password;
- the preview cookie is missing or production's name, or there is no preview password;
- line-ups or live status are on (they would spend production's API-Football budget);
- it runs from the live folder ``/srv/spix``;
- it can open the live database or list ``/srv/spix``, or it is in the ``spix`` group;
- ``app_users`` holds an account from before the last nightly rebuild that the rebuild did not restore
  (``Index/staging_accounts.json``): an unscrubbed copy. Accounts made on staging since then are fine.
"""
from __future__ import annotations

import grp
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

ROOT = Path(__file__).resolve().parents[2]
STAGING_ROOT = Path("/srv/spix-staging")
LIVE_ROOT = Path("/srv/spix")
PRODUCTION_COOKIE = "spix_preview"
STAGINGS_OWN_SECRETS = frozenset({"JWT_SECRET", "SPIX_PREVIEW_PASSWORD"})
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|WEBHOOK|CREDENTIAL", re.IGNORECASE)
OFF = frozenset({"", "0", "off", "false", "no"})


def _database_path(url: str) -> Path | None:
    if not url.startswith("sqlite:///"):
        return None
    return Path(url[len("sqlite:///"):])


def _inside(path: Path, folder: Path) -> bool:
    return Path(os.path.realpath(path)).is_relative_to(os.path.realpath(folder))


def _live_exposure(live_root: Path) -> list[str]:
    found = []
    try:
        with open(live_root / "Index" / "platform.db", "rb"):
            found.append(f"It can open the live database in {live_root}.")
    except OSError:
        pass
    try:
        os.listdir(live_root)
        found.append(f"It can list {live_root}.")
    except OSError:
        pass
    if found:
        found[-1] += " Close the live side first (deploy/README.md, section 8)."
    return found


def _when(text) -> datetime | None:
    try:
        moment = datetime.fromisoformat(str(text))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _account_problems(database: Path, accounts_file: Path) -> list[str]:
    if not database.exists():
        return [f"There is no database at {database}."]
    conn = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT id, email, created_at FROM app_users").fetchall()
    except sqlite3.OperationalError as error:
        if "no such table" in str(error):
            return []
        raise
    finally:
        conn.close()
    if not rows:
        return []
    if not accounts_file.exists():
        return [f"app_users holds {len(rows)} account(s), but {accounts_file.name} is missing, so none can be "
                "known to be staging's own. Run the nightly rebuild."]
    saved = json.loads(accounts_file.read_text())
    known = {(account["id"], account.get("email")) for account in saved.get("accounts", [])}
    rebuilt = _when(saved.get("rebuilt_at"))
    unknown = [row for row in rows if (row[0], row[1]) not in known
               and not (rebuilt and (_when(row[2]) or rebuilt) > rebuilt)]
    if unknown:
        count = len(unknown)
        return [f"app_users holds {count} account{'s' if count != 1 else ''} from before the last rebuild that it "
                "did not restore: the copy may not be scrubbed. Run the nightly rebuild."]
    return []


def problems(env: Mapping[str, str], *, staging_root: Path, live_root: Path, code_path: Path, cwd: Path,
             groups: Iterable[str]) -> list[str]:
    found = []
    database = _database_path(env.get("DATABASE_URL", "").strip())
    sealed_database = database is not None and _inside(database, staging_root)
    if not sealed_database:
        found.append(f"The database is outside {staging_root} (DATABASE_URL).")
    secrets = sorted(name for name, value in env.items()
                     if value and SECRET_NAME.search(name) and name not in STAGINGS_OWN_SECRETS)
    if secrets:
        found.append(f"Keys, tokens or secrets are set: {', '.join(secrets)}. Staging holds none of production's.")
    cookie = env.get("SPIX_PREVIEW_COOKIE", "").strip()
    if not cookie or cookie == PRODUCTION_COOKIE:
        found.append("SPIX_PREVIEW_COOKIE must be staging's own name, not missing or production's.")
    if not env.get("SPIX_PREVIEW_PASSWORD", "").strip():
        found.append("SPIX_PREVIEW_PASSWORD is not set: staging must sit behind its own preview password.")
    for name in ("SPIX_LINEUPS", "SPIX_LIVE_STATUS"):
        if env.get(name, "").strip().lower() not in OFF:
            found.append(f"{name} is on: it would spend production's API-Football budget.")
    if _inside(code_path, live_root) or _inside(cwd, live_root):
        found.append(f"It runs from the live folder {live_root}.")
    found += _live_exposure(live_root)
    if "spix" in set(groups):
        found.append("It is in the spix group, which may read the live files.")
    if sealed_database:
        found += _account_problems(database, staging_root / "Index" / "staging_accounts.json")
    return found


def _groups() -> list[str]:
    names = []
    for gid in {os.getgid(), *os.getgroups()}:
        try:
            names.append(grp.getgrgid(gid).gr_name)
        except KeyError:
            pass
    return names


def enforce(env: Mapping[str, str] | None = None) -> None:
    """Stop a staging site that isn't sealed off; do nothing anywhere else."""
    if env is None:
        from dotenv import dotenv_values
        env = {**{name: value or "" for name, value in dotenv_values(ROOT / ".env").items()}, **os.environ}
    if env.get("SPIX_ROLE", "").strip().lower() != "staging":
        return
    found = problems(env, staging_root=STAGING_ROOT, live_root=LIVE_ROOT, code_path=Path(__file__).parent,
                     cwd=Path.cwd(), groups=_groups())
    if found:
        raise SystemExit("The staging site refuses to start (D149):\n- " + "\n- ".join(found))


def main() -> int:
    from dotenv import dotenv_values
    env = {**{name: value or "" for name, value in dotenv_values(ROOT / ".env").items()}, **os.environ}
    if env.get("SPIX_ROLE", "").strip().lower() != "staging":
        print("SPIX_ROLE is not staging: this guard is for the staging site.", file=sys.stderr)
        return 1
    enforce(env)
    print("Staging guard: sealed off from production.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
