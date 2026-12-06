"""Name the .env lines that point into a Mac home folder, without showing any value (tracker D115).

    python -m Scripts.ops.env_paths_check [--env /srv/spix/.env]

The server's ``.env`` is a copy of the Mac's, so a value holding ``/Users/`` (``DATABASE_URL`` was one, 6 Dec) points
at a folder the server does not have. This prints each such key with the kind of value (a SQLite URL, another URL or
a path) and never the value itself, so it is safe to run where keys sit beside paths. Exit 0 when there is none,
1 when there is, 2 when the file is missing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from Scripts.ops.odds_archive import ROOT


def kind(value: str) -> str:
    if value.startswith("sqlite:"):
        return "a SQLite URL"
    if "://" in value:
        return "a URL"
    return "a path"


def mac_paths(env_file: Path) -> list[tuple[str, str]]:
    from dotenv import dotenv_values

    return [(key, kind(value)) for key, value in dotenv_values(env_file).items() if value and "/Users/" in value]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", type=Path, default=ROOT / ".env")
    args = parser.parse_args(argv)
    if not args.env.is_file():
        print(f"No .env at {args.env}.")
        return 2
    found = mac_paths(args.env)
    if not found:
        print("No .env value points into a Mac home folder.")
        return 0
    print("These .env values point into a Mac home folder; change them for the server:")
    for key, what in found:
        print(f"  {key}: {what}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
