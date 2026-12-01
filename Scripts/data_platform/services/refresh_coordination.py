"""Local cross-process gate between refresh writes and fixture generation.

Use a separate advisory lock, not a database transaction, while running model
or provider work. This gate is for the current single-host deployment; it is
not a distributed lock for multiple cloud machines.
"""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time
from uuid import uuid4

from sqlalchemy.engine import make_url


class RefreshBusy(RuntimeError):
    pass


def _paths():
    from .. import config
    url = make_url(config.SETTINGS.database_url)
    if url.get_backend_name() != "sqlite" or not url.database or url.database == ":memory:":
        raise RefreshBusy("Local refresh coordination requires a file-backed SQLite database.")
    database = Path(url.database).resolve()
    return Path(str(database) + ".refresh.lock"), Path(str(database) + ".refresh-incomplete")


def refresh_generation():
    lock_path, _ = _paths()
    try:
        return Path(str(lock_path) + ".generation").read_text()
    except FileNotFoundError:
        return "initial"


@contextmanager
def _locked_file(path, mode, deadline):
    with path.open("a+") as handle:
        while True:
            try:
                fcntl.flock(handle, mode | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RefreshBusy("Data refresh or fixture generation is active; retry on the next tick.")
                time.sleep(0.1)
        try:
            yield handle
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def _data_access(*, writer=False, full_refresh=False, wait_seconds=0):
    lock_path, incomplete = _paths()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # refresh-season passes its descriptor explicitly to its child commands.
    # Only a descriptor for this exact lock file is accepted as inherited.
    inherited = os.environ.get("BETTING_REFRESH_LOCK_FD")
    inherited_valid = False
    if inherited is not None:
        try:
            descriptor = int(inherited)
            inherited_stat = os.fstat(descriptor)
            disk_stat = lock_path.stat()
            if (inherited_stat.st_dev, inherited_stat.st_ino) == (disk_stat.st_dev, disk_stat.st_ino):
                inherited_valid = True
        except (OSError, ValueError):
            pass
    if inherited_valid:
        yield
        return
    deadline = time.monotonic() + wait_seconds
    mode = fcntl.LOCK_EX if writer else fcntl.LOCK_SH
    # A waiting writer closes the entrance to new readers. Otherwise a busy
    # worker could repeatedly reacquire its shared gate between fixtures and
    # starve the automatic upstream refresh indefinitely.
    intent = Path(str(lock_path) + ".intent")
    with _locked_file(intent, mode, deadline) as entrance, _locked_file(lock_path, mode, deadline) as handle:
        if not writer:
            fcntl.flock(entrance, fcntl.LOCK_UN)
        previous = os.environ.get("BETTING_REFRESH_LOCK_FD")
        try:
            if not writer and incomplete.exists():
                raise RefreshBusy("A full season refresh did not complete; rerun refresh-season before generating cards.")
            if writer:
                os.environ["BETTING_REFRESH_LOCK_FD"] = str(handle.fileno())
                Path(str(lock_path) + ".generation").write_text(uuid4().hex)
            if full_refresh:
                # Keep the age of an interrupted refresh across retries.
                if not incomplete.exists():
                    incomplete.write_text("Full refresh in progress or interrupted; rerun refresh-season.\n")
            yield
            if full_refresh:
                incomplete.unlink(missing_ok=True)
        finally:
            if writer:
                if previous is None:
                    os.environ.pop("BETTING_REFRESH_LOCK_FD", None)
                else:
                    os.environ["BETTING_REFRESH_LOCK_FD"] = previous


@contextmanager
def season_refresh_lock():
    """One refresh-season at a time, over both of its phases (D140). The legacy step runs before the board's gate
    is taken, so the gate alone no longer keeps two runs apart. Never waits: a second run stops with ``RefreshBusy``.
    """
    lock_path, _ = _paths()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with _locked_file(Path(str(lock_path).replace(".refresh.lock", ".season-refresh.lock")), fcntl.LOCK_EX,
                      time.monotonic()):
        yield


@contextmanager
def read_gate():
    """A reader's gate that never waits and never alerts: ``RefreshBusy`` at once while a refresh writes, is waiting
    to write, or left its data incomplete. For website reads that skip and try again later (pick evidence, D82);
    scheduled jobs keep ``data_access``, whose observations drive the refresh alerts."""
    with _data_access():
        yield


@contextmanager
def data_access(*, writer=False, full_refresh=False, wait_seconds=0):
    from .refresh_alerts import observe_gate
    _, marker = _paths()
    try:
        with _data_access(writer=writer, full_refresh=full_refresh, wait_seconds=wait_seconds):
            if not writer and not marker.exists():
                observe_gate(marker, blocked=False)
            yield
    except RefreshBusy:
        observe_gate(marker, blocked=True)
        raise
    else:
        if full_refresh and not marker.exists():
            observe_gate(marker, blocked=False)
