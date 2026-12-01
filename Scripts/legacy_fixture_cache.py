"""Per-match cache for the legacy season scripts (D138).

The legacy team and player scripts used to download every finished match of the season on every run (about 2,450
API-Football requests a day by December 2026). Each script now keeps the rows it built for each match in a cache
beside its outputs and downloads only:

- a match it has never stored;
- a match it stored before it had settled, once more after ``SETTLE`` (the provider corrects statistics, player ids
  and minutes for a while after the final whistle);
- a match the provider had no statistics for yet, while it is younger than ``RECHECK_EMPTY``.

A failed download no longer stops the season: the match keeps the rows already held, or is left out and tried again
next run, and the run reports it. After the daily request limit, nothing more is asked in that run.

On the first run the cache is seeded from the season's existing per-match file, so the switch costs no downloads.
Rows come back in the fixture list's order, so the saved files are the same as a full download's.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import time

from Scripts.team_stat_export import EVIDENCE_KEY, statistic_number

SETTLE = timedelta(hours=48)
RECHECK_EMPTY = timedelta(days=14)
PAUSE_SECONDS = 0.5
# The only player field the scripts build as a float. The saved table turns whole-number ints in columns with gaps
# into floats (14 -> 14.0); seeding turns them back, so the raw-row exports (clustered performances) stay the same.
PLAYER_FLOAT_FIELDS = frozenset({"pass_accuracy_%"})


def _when(value):
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _write(path: Path, data) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data))
    os.replace(temporary, path)


def _limit_reached(exc: Exception) -> bool:
    text = str(exc)
    return "request limit" in text or "HTTP 429" in text


def _seed(output_dir: Path, pattern: str, kind: str, names) -> dict:
    """The season's saved per-match rows, by match, stamped with the file's time. Player rows carry only the match
    name, so a name shared by two matches in the season is not seeded and those matches are downloaded; their
    whole-number values get back the int type the saved table lost (``PLAYER_FLOAT_FIELDS``)."""
    files = sorted(output_dir.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not files:
        return {}
    saved = json.loads(files[-1].read_text())
    stamp = datetime.fromtimestamp(files[-1].stat().st_mtime, timezone.utc).isoformat()
    if kind == "player":
        by_name = {}
        for fid, name in (names or {}).items():
            by_name.setdefault(name, []).append(fid)
        key = {name: ids[0] for name, ids in by_name.items() if len(ids) == 1}
        fixture_of = lambda row: key.get(row.get("fixture"))
        saved = [{k: int(v) if isinstance(v, float) and v.is_integer() and k not in PLAYER_FLOAT_FIELDS else v
                  for k, v in row.items()} for row in saved] if isinstance(saved, list) else saved
    else:
        fixture_of = lambda row: row.get("fixture_id")
        # The figures are rebuilt from the provider's raw values, exactly as export_statistics built them; the saved
        # table loses some (a "-0.00" comes back as 0.0).
        saved = [{**row, **{k: statistic_number(v) for k, v in
                            ((row.get(EVIDENCE_KEY) or {}).get("values") or {}).items() if k in row}}
                 for row in saved] if isinstance(saved, list) else saved
    seeded = {}
    for row in saved if isinstance(saved, list) else []:
        fid = fixture_of(row)
        if fid is not None:
            seeded.setdefault(str(fid), {"rows": [], "fetched_at": stamp})["rows"].append(row)
    return seeded


def _due(entry, kickoff, now) -> bool:
    if entry is None:
        return True
    played = _when(kickoff)
    if played is None:
        return False
    fetched = _when(entry.get("fetched_at"))
    if fetched is not None and fetched < played + SETTLE <= now:
        return True
    return not entry.get("rows") and now - played < RECHECK_EMPTY


def collect_season(label, fixture_ids, *, kickoffs, fetch, output_dir, pattern, kind, season, names=None,
                   now=None, sleep=time.sleep):
    """Every match's rows in ``fixture_ids`` order, downloading only what is due (module docstring)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    now = now or datetime.now(timezone.utc)
    path = output_dir / f".fixture_cache_{kind}_{season}.json"
    store = json.loads(path.read_text()) if path.exists() else _seed(output_dir, pattern, kind, names)
    downloaded, reused, failed, empty, stopped, error = 0, 0, [], 0, False, None
    for fid in fixture_ids:
        entry = store.get(str(fid))
        if _due(entry, kickoffs.get(fid), now):
            if stopped:
                failed.append(fid)
            else:
                try:
                    found = fetch(fid)
                except Exception as exc:  # one match must not stop the season (D138)
                    failed.append(fid)
                    error = f"{type(exc).__name__}: {exc}"[:300]
                    print(f"⚠️ Error fetching fixture {fid}: {error}")
                    stopped = _limit_reached(exc)
                else:
                    entry = store[str(fid)] = {"rows": found, "fetched_at": now.isoformat()}
                    downloaded += 1
                    if downloaded % 10 == 0:
                        print(f"Progress: {downloaded} fixtures downloaded")
                    sleep(PAUSE_SECONDS)
                    if not found:
                        empty += 1
                    continue
        if entry is not None:
            reused += 1
    _write(path, store)
    status = {"label": label, "season": season, "checked_at": now.isoformat(), "fixtures": len(fixture_ids),
              "downloaded": downloaded, "reused": reused, "failed": failed, "without_statistics": empty,
              "stopped": stopped, "last_error": error}
    _write(output_dir / f".fixture_cache_{kind}_{season}.status.json", status)
    print(f"[legacy cache] {label}: {downloaded} downloaded, {reused} reused, {len(failed)} failed"
          f"{f' {failed[:20]}' if failed else ''}, {empty} without statistics"
          f"{', stopped at the daily request limit' if stopped else ''}")
    rows = []
    for fid in fixture_ids:
        rows.extend((store.get(str(fid)) or {}).get("rows") or [])
    return rows
