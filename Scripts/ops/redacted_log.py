"""Run a long-running Spix service with its output appended to its log files, keys taken out (tracker D115).

    python -m Scripts.ops.redacted_log [--logs Index/logs] <name> -- <command...>

On the server, the Fixtures tab's poller and the Telegram bot run under this wrapper. Their stdout and stderr go
to ``Index/logs/<name>.stdout.log`` and ``.stderr.log``, as launchd's files did on the Mac. An OddsPapi
``apiKey=`` value and a bot token (``bot<digits>:<token>``) are replaced on each line before it is written. The
wrapper returns the command's exit code, so systemd's restart-on-failure still sees a crash. A stop signal is
passed on to the command, and the wrapper waits for its last lines.
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path

from Scripts.ops.odds_archive import ROOT

LOGS = ROOT / "Index" / "logs"
_PATTERNS = (
    (re.compile(r"(apiKey=)[^&\s\"']+"), r"\1<redacted>"),
    (re.compile(r"bot\d+:[A-Za-z0-9_-]+"), "bot<token>"),
)


def redact(line: str) -> str:
    for pattern, replacement in _PATTERNS:
        line = pattern.sub(replacement, line)
    return line


def _copy(stream, path: Path) -> None:
    with path.open("a", encoding="utf-8") as out:
        for raw in iter(stream.readline, b""):
            out.write(redact(raw.decode("utf-8", "replace")))
            out.flush()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", type=Path, default=LOGS)
    parser.add_argument("name", help="the log files' name, e.g. fixtures-live")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- then the command to run")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command to run")
    args.logs.mkdir(parents=True, exist_ok=True)
    out_path, err_path = args.logs / f"{args.name}.stdout.log", args.logs / f"{args.name}.stderr.log"
    try:
        child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 env={**os.environ, "PYTHONUNBUFFERED": "1"})
    except OSError as error:
        with err_path.open("a", encoding="utf-8") as err:
            err.write(redact(f"redacted_log: could not start {command[0]}: {error.strerror}\n"))
        return 127
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda number, _frame: child.send_signal(number))
    copiers = [threading.Thread(target=_copy, args=(child.stdout, out_path)),
               threading.Thread(target=_copy, args=(child.stderr, err_path))]
    for copier in copiers:
        copier.start()
    code = child.wait()
    for copier in copiers:
        copier.join()
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main())
