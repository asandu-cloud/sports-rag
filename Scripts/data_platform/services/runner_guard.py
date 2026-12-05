"""One runner at a time (tracker D115, server-move task 2).

``Index/runner-host`` names the one machine whose scheduled jobs may run. Without the file every machine may (the Mac's
behaviour before the server). With it, each scheduled job on any other machine prints one line, "not the runner:
<host>", and exits 0 before an API call, a database write or an alert, so a job left loaded on the Mac after the
switch does nothing. A marker that exists but cannot be read, or is empty, stops the job too: two runners would double
the API calls and split the data.

    python -m Scripts.data_platform.services.runner_guard    says whether this machine runs the jobs (exit 0 or 1)

``SPIX_RUNNER_HOST_FILE`` points at another marker (the tests use it).
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[3]
MARKER = ROOT / "Index" / "runner-host"


def _short(name: str) -> str:
    return name.strip().split(".")[0].lower()


def this_host() -> str:
    """This machine's short name. A Mac on DHCP may call itself by its address ("192.168.1.23"), so on a Mac it is the
    Bonjour name from System Settings (``scutil --get LocalHostName``), which stays put."""
    if sys.platform == "darwin":
        try:
            name = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True,
                                  timeout=5).stdout.strip()
            if name:
                return _short(name)
        except (OSError, subprocess.SubprocessError):
            pass
    return _short(socket.gethostname())


def marker_path() -> Path:
    return Path(os.environ.get("SPIX_RUNNER_HOST_FILE") or MARKER)


def named_runner(path: Optional[Path] = None) -> Optional[str]:
    """The host the marker names; None when there is no marker; "" when it is empty or unreadable."""
    path = path or marker_path()
    if not path.exists():
        return None
    try:
        text = path.read_text().strip()
    except OSError:
        return ""
    return _short(text.splitlines()[0]) if text else ""


def allowed(path: Optional[Path] = None, host: Optional[str] = None) -> bool:
    runner = named_runner(path)
    return runner is None or (runner != "" and runner == _short(host or this_host()))


def stop(job: str) -> bool:
    """True when this machine must not run ``job``; the caller then exits 0 at once."""
    if allowed():
        return False
    host, runner = this_host(), named_runner()
    print(f"not the runner: {host} ({job} skipped; {marker_path()} names {runner or 'no host'})", flush=True)
    return True


def main(argv=None) -> int:
    host, runner = this_host(), named_runner()
    if allowed():
        print(f"{host} runs the scheduled jobs" + ("" if runner else " (no marker: every machine may)"))
        return 0
    print(f"{host} does not run the scheduled jobs: {marker_path()} names {runner or 'no host'}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
