"""D149 task 2: a Match Read's JSON stored compressed, and every reader takes both forms."""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pytest

from data_platform import read_json_codec as codec
from Scripts.tests.data_platform.test_match_read_release import _market_result

SCRIPTS = Path(__file__).resolve().parents[2]
READ = {"canonical_results": [{"context": {"decision_audit": {"candidates": [
    {"odds": 1.9 + n / 100, "bookmaker": f"Book {n % 7}", "point": 2.5} for n in range(400)]}}}],
    "thesis": "Ünïcode — kept exactly"}
TEXT = json.dumps(READ)


def test_packing_keeps_the_exact_text_and_is_much_smaller():
    packed = codec.pack_text(TEXT)
    assert packed.startswith(codec.MARK) and codec.text(packed) == TEXT
    assert len(packed) * 5 < len(TEXT.encode())


def test_both_forms_read_back_the_same():
    for raw in (TEXT, codec.pack_text(TEXT), memoryview(codec.pack_text(TEXT)), TEXT.encode()):
        assert codec.loads(raw) == READ and codec.text(raw) == TEXT
    assert codec.loads(READ) is READ  # PostgreSQL's JSONB hands back the object itself
    assert codec.loads(None) is None and codec.text(None) is None


@pytest.mark.parametrize("raw", [codec.MARK + b"not zlib at all", b"\x00q" + b"unknown form"])
def test_a_value_in_an_unknown_form_is_refused_not_guessed(raw):
    with pytest.raises(ValueError):
        codec.text(raw)


def _create(session_factory, fixture_id):
    from data_platform.repositories.match_reads import MatchReadRepository
    from data_platform.services.match_reads import MatchReadService
    reads = MatchReadService(repo=MatchReadRepository(session_factory=session_factory))
    made = reads.create(canonical_results=[_market_result(fixture_id)], thesis="A read.", status="recommended",
                        selections=[{"result_index": 0, "role": "core"}], game_script={"tags": ["test"]},
                        evaluated_at="2026-09-06T12:00:00Z")
    return reads, made


def _raw(settings, read_id):
    path = settings.database_url.split("sqlite:///", 1)[1]
    with sqlite3.connect(path) as db:
        return db.execute("SELECT read_json FROM match_reads WHERE id = ?", (read_id,)).fetchone()[0]


def test_reads_stay_plain_until_the_switch_and_both_forms_read_back(settings, engine, session_factory, monkeypatch):
    monkeypatch.delenv("SPIX_READ_JSON_STORE", raising=False)
    reads, plain = _create(session_factory, "fixture-plain")
    assert isinstance(_raw(settings, plain["id"]), str)  # released code writes what the old code can read
    monkeypatch.setenv("SPIX_READ_JSON_STORE", "zlib")
    _, packed = _create(session_factory, "fixture-packed")
    raw = _raw(settings, packed["id"])
    assert isinstance(raw, bytes) and raw.startswith(codec.MARK)
    for made in (plain, packed):
        again = reads.get(made["id"])
        assert again["data"] == made["data"] and again["data"]["canonical_results"]
    assert [r["id"] for r in reads.get_many([plain["id"], packed["id"]])] == [plain["id"], packed["id"]]


def test_the_calibration_rows_hand_on_text_whichever_form_is_stored(traced_table):
    from data_platform import calibration_data as cd
    row = {"fixture_api_id": "7", "stage": "pre_match", "evaluated_at": "2026-10-10T12:00:00Z",
           "kickoff": "2026-10-10T15:00:00Z", "read_json": codec.pack_text(TEXT)}
    path, _ = traced_table("match_reads", [row])
    assert list(cd.latest_read_rows(path)) == [{**row, "read_json": TEXT}]


# Files that name read_json for something else: pandas' read_json, the benchmarks' artifacts.read_json and the tools
# built on it, the knowledge graph and the normaliser. None of them reads the match_reads column.
NOT_THE_COLUMN = {"graph/build_graph.py", "rag_ingest/00_normalize_to_docs.py", "rag_ingest/backtest_heuristics.py"}
DIRECT = re.compile(r"SELECT\b[^;]*?\bread_json\b[^;]*?\bFROM\s+match_reads|\[\s*['\"]read_json['\"]\s*\]",
                    re.IGNORECASE | re.DOTALL)


def test_every_file_that_reads_the_column_itself_goes_through_the_codec():
    unguarded = []
    for path in SCRIPTS.rglob("*.py"):
        name = path.relative_to(SCRIPTS).as_posix()
        if name.startswith("tests/") or name in NOT_THE_COLUMN or "/alembic/" in name:
            continue
        text = path.read_text(errors="ignore")
        if DIRECT.search(text) and "read_json_codec" not in text:
            unguarded.append(name)
    assert unguarded == []
