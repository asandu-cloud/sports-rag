"""D149 task 2: the one-off rewrite of stored reads, checked row by row before the slim file is named."""
import hashlib
import json
import sqlite3
import stat
from contextlib import nullcontext

import pytest
from sqlalchemy import create_engine

from Scripts.data_platform import read_json_codec as codec
from Scripts.data_platform.models import Base
from Scripts.ops import compress_reads

ROOM = lambda folder: 10 ** 12  # noqa: E731


def big_read(n):
    return {"canonical_results": [{"context": {"decision_audit": {"candidates": [
        {"bookmaker": f"Book {k % 9}", "odds": round(1.5 + k / 97, 3), "team": "Lyon"} for k in range(300)]}}}],
        "thesis": f"Read {n} — Ünïcode"}


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "platform.db"
    Base.metadata.create_all(create_engine(f"sqlite:///{path}"))
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO competitions (id, code, name, api_football_id, competition_type, created_at, "
                   "updated_at) VALUES (1, 'EPL', 'Premier League', 39, 'domestic_league', '2026-12-01', '2026-12-01')")
        for n in range(1, 8):
            raw = json.dumps(big_read(n))
            if n == 7:  # written packed after the release switched it on, before the window
                raw = codec.pack_text(raw)
            db.execute(
                "INSERT INTO match_reads (id, read_key, fixture_api_id, league, home_team, away_team, kickoff, stage, "
                "version, status, thesis, input_snapshot_id, pipeline_version, evaluated_at, read_json, created_at, "
                "updated_at) VALUES (?, ?, ?, 'EPL', 'Lyon', 'Lens', '2026-12-14T15:00:00Z', 'pre_match', 1, "
                "'recommended', '', 's', 'p', '2026-12-14 10:00:00', ?, '2026-12-14', '2026-12-14')",
                (n * 3, f"key-{n}", str(100 + n), raw))
        db.execute("PRAGMA user_version = 11")
    return path


def texts(path):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        return {rowid: raw for rowid, raw in db.execute("SELECT rowid, read_json FROM match_reads ORDER BY rowid")}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_every_read_is_packed_the_same_text_comes_back_and_the_source_is_untouched(source, tmp_path):
    before, out = digest(source), tmp_path / "platform.db.compressed"
    result = compress_reads.convert(source, out, free_bytes=ROOM, batch=2)
    assert result["status"] == "ok", result
    assert (result["rows"], result["changed"]) == (7, 6)  # the read already packed is left as it is
    assert digest(source) == before and not source.with_name("platform.db-journal").exists()
    old, new = texts(source), texts(out)
    assert list(old) == list(new) == [3, 6, 9, 12, 15, 18, 21]
    assert all(codec.is_packed(raw) for raw in new.values())
    assert {rowid: codec.text(raw) for rowid, raw in new.items()} == {rowid: codec.text(raw) for rowid, raw in old.items()}
    assert out.stat().st_size < source.stat().st_size and stat.S_IMODE(out.stat().st_mode) == 0o640
    with sqlite3.connect(out) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 11
        assert db.execute("SELECT code FROM competitions").fetchall() == [("EPL",)]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["platform.db", "platform.db.compressed"]  # no work files


def test_unpacking_gives_the_old_form_back_for_a_code_rollback(source, tmp_path):
    packed, plain = tmp_path / "packed.db", tmp_path / "plain.db"
    assert compress_reads.convert(source, packed, free_bytes=ROOM)["status"] == "ok"
    result = compress_reads.convert(packed, plain, unpack=True, free_bytes=ROOM)
    assert result["status"] == "ok" and result["changed"] == 7
    assert texts(plain) == {rowid: codec.text(raw) for rowid, raw in texts(source).items()}
    assert all(isinstance(raw, str) for raw in texts(plain).values())


def test_a_difference_in_any_row_stops_it_and_names_no_slim_file(source, tmp_path, monkeypatch):
    real = codec.pack_text
    monkeypatch.setattr(compress_reads.read_json_codec, "pack_text", lambda text: real(text.replace("Lyon", "Lens")))
    out = tmp_path / "platform.db.compressed"
    result = compress_reads.convert(source, out, free_bytes=ROOM)
    assert result["status"] == "mismatch" and result["problems"]
    assert not out.exists() and sorted(p.name for p in tmp_path.iterdir()) == ["platform.db"]


def test_it_refuses_without_room_for_the_copy_and_the_slim_file(source, tmp_path):
    seen = []
    result = compress_reads.convert(source, tmp_path / "out.db", free_bytes=lambda folder: seen.append(folder) or 10)
    assert result["status"] == "no_room" and result["needed_gb"] > 0 and seen == [tmp_path]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["platform.db"]


def test_it_refuses_while_the_refresh_holds_the_gate_or_when_the_output_exists(source, tmp_path):
    (tmp_path / "taken.db").write_text("")
    assert compress_reads.convert(source, tmp_path / "taken.db", free_bytes=ROOM)["status"] == "out_exists"
    source.with_name("platform.db.refresh-incomplete").write_text("")
    assert compress_reads.convert(source, tmp_path / "out.db", free_bytes=ROOM)["status"] == "gate_closed"
    assert not (tmp_path / "out.db").exists()


def test_the_check_compares_every_table_and_the_schema(source, tmp_path):
    out = tmp_path / "out.db"
    assert compress_reads.convert(source, out, free_bytes=ROOM)["status"] == "ok"
    assert compress_reads.differences(source, out, packed=True) == []
    with sqlite3.connect(out) as db:
        db.execute("DELETE FROM competitions")
    assert any("competitions" in problem for problem in compress_reads.differences(source, out, packed=True))


def test_the_newest_reads_show_which_form_new_reads_are_written_in(source, tmp_path, monkeypatch):
    assert compress_reads.newest(source, 3) == {"packed": 1, "plain": 2}  # rowids 21 (packed), 18 and 15
    entered = []
    monkeypatch.setattr(compress_reads, "data_access", lambda: entered.append(1) or nullcontext())
    monkeypatch.setattr(compress_reads, "_live_database", lambda: source)
    assert compress_reads.main(["--newest", "7"]) == 0 and entered == [1]  # read only inside the refresh gate
