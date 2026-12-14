"""The staging site's .env builder and its start-up guard (tracker D149, task 3)."""
import json
import os
import re
import sqlite3
import stat
from datetime import datetime, timezone
from pathlib import Path

import pytest
from dotenv import dotenv_values

from Scripts.ops import staging_env, staging_guard
from Scripts.rag_ingest.core.engine_switches import SWITCHES

ROOT = Path(__file__).resolve().parents[2]
PRODUCTION = {
    "SPIX_MARKET_ANCHOR": "full", "SPIX_SELECTION_POLICY": "market_value", "DOCUMENT_STORE": "sqlite",
    "SPIX_CARDS_REFERENCE": "pinnacle", "PLATFORM_ENABLED": "1", "SPIX_RECOMMENDATIONS": "on",
    "SPIX_LINEUPS": "on", "SPIX_LIVE_STATUS": "on", "SPIX_FIXTURES_TAB": "on",
    "DATABASE_URL": "sqlite:////srv/spix/Index/platform.db", "JWT_SECRET": "production-jwt-value",
    "SPIX_PREVIEW_PASSWORD": "production-preview-value", "OPENAI_API_KEY": "sk-production-value",
    "API-FOOTBALL-KEY": "production-football-value", "STRIPE_SECRET_KEY": "sk_live_production_value",
    "SPIX_TELEGRAM_BOT_TOKEN": "123:production-telegram-value", "DISCORD_TOKEN": "production-discord-value",
    "SPIX_LIVE_FEED_DB": "/srv/spix/Index/live_feed.db", "FRONTEND_URL": "https://example.test",
}
SECRET_VALUES = [value for name, value in PRODUCTION.items() if "production" in value or value.startswith("sk")]


def build(existing=None, password="owner's \"staging\" pass"):
    asked = []

    def ask():
        asked.append(True)
        return password

    values, report = staging_env.build(PRODUCTION, existing or {}, ask_password=ask)
    return values, report, asked


def test_only_named_switches_are_copied_and_staging_sets_its_own():
    values, report, asked = build()
    for name in ("SPIX_MARKET_ANCHOR", "SPIX_SELECTION_POLICY", "DOCUMENT_STORE", "SPIX_CARDS_REFERENCE",
                 "PLATFORM_ENABLED", "SPIX_RECOMMENDATIONS"):
        assert values[name] == PRODUCTION[name]
    assert values["SPIX_ROLE"] == "staging" and values["SPIX_PREVIEW_COOKIE"] == "spix_preview_staging"
    assert values["SPIX_LINEUPS"] == "off" and values["SPIX_LIVE_STATUS"] == "off"  # no API-Football from staging
    assert values["SPIX_FIXTURES_TAB"] == "off"  # the live job's switch (D153); staging's tab answers from stored data
    assert values["DATABASE_URL"] == "sqlite:////srv/spix-staging/Index/platform.db"
    assert values["JWT_SECRET"] not in (PRODUCTION["JWT_SECRET"], "") and len(values["JWT_SECRET"]) >= 40
    assert values["SPIX_PREVIEW_PASSWORD"] == "owner's \"staging\" pass" and asked == [True]
    for name in ("OPENAI_API_KEY", "API-FOOTBALL-KEY", "STRIPE_SECRET_KEY", "SPIX_TELEGRAM_BOT_TOKEN",
                 "DISCORD_TOKEN", "SPIX_LIVE_FEED_DB", "FRONTEND_URL"):
        assert name not in values
    assert not set(values.values()) & set(SECRET_VALUES)
    assert "OPENAI_API_KEY" in report["left_out"] and "SPIX_MARKET_ANCHOR" in report["copied"]


def test_a_rebuild_keeps_stagings_own_secrets_so_nobody_is_signed_out():
    first, _, _ = build()
    again, _, asked = build(existing=first)
    assert again["JWT_SECRET"] == first["JWT_SECRET"]
    assert again["SPIX_PREVIEW_PASSWORD"] == first["SPIX_PREVIEW_PASSWORD"] and asked == []


def _export(tmp_path, capsys):
    production = tmp_path / "production.env"
    production.write_text("".join(f"{name}={value}\n" for name, value in PRODUCTION.items()))
    assert staging_env.main(["export", "--production", str(production)]) == 0
    return capsys.readouterr()


def test_spix_exports_only_the_allowed_switches(tmp_path, capsys):
    # D150's rule: no root. spix reads its own .env and passes on the allowed switches only.
    printed = _export(tmp_path, capsys)
    exported = dotenv_values(stream=__import__("io").StringIO(printed.out))
    assert set(exported) <= set(staging_env.COPIED) and exported["SPIX_MARKET_ANCHOR"] == "full"
    assert "SPIX_LINEUPS" not in exported  # staging sets its own (off)
    for value in SECRET_VALUES:
        assert value not in printed.out + printed.err
    assert "DATABASE_URL" not in exported and "JWT_SECRET" not in exported


def test_staging_writes_its_own_600_file_from_the_export_and_prints_names_only(tmp_path, capsys, monkeypatch):
    printed = _export(tmp_path, capsys)
    out = tmp_path / "staging.env"
    smuggled = printed.out + "OPENAI_API_KEY=sk-smuggled\nDATABASE_URL=sqlite:////srv/spix/Index/platform.db\n"
    monkeypatch.setattr(staging_env.sys, "stdin", __import__("io").StringIO(smuggled))
    monkeypatch.setattr(staging_env.getpass, "getpass", lambda prompt="": "pa ss\"word\\x")
    assert staging_env.main(["write", "--out", str(out)]) == 0
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    written = dotenv_values(out)
    assert written["SPIX_PREVIEW_PASSWORD"] == "pa ss\"word\\x" and written["SPIX_MARKET_ANCHOR"] == "full"
    assert written["SPIX_LINEUPS"] == "off" and "OPENAI_API_KEY" not in written  # only allowed names come in
    assert written["DATABASE_URL"] == "sqlite:////srv/spix-staging/Index/platform.db"
    printed = capsys.readouterr()
    for value in [*SECRET_VALUES, "sk-smuggled", written["JWT_SECRET"], written["SPIX_PREVIEW_PASSWORD"]]:
        assert value not in printed.out + printed.err


@pytest.mark.parametrize("argv", [["export", "--production", "x.env"], ["write", "--out", "x.env"]])
def test_neither_half_runs_as_root(monkeypatch, argv):
    monkeypatch.setattr(staging_env.os, "geteuid", lambda: 0)
    assert staging_env.main(argv) == 1


def test_every_spix_name_in_the_code_has_a_decision_and_every_engine_switch_is_copied():
    names = set()
    for path in (ROOT / "Scripts").rglob("*.py"):
        if "tests" not in path.parts:
            names |= set(re.findall(r"\b(SPIX_[A-Z0-9_]*[A-Z0-9])\b", path.read_text(errors="ignore")))
    decided = set(staging_env.COPIED) | set(staging_env.STAGING_SETS) | set(staging_env.STAGING_SECRETS) \
        | set(staging_env.NEVER)
    assert names - decided == set()  # a new switch needs a decision here before staging copies anything
    assert set(SWITCHES) <= set(staging_env.COPIED)
    assert not set(staging_env.COPIED) & set(staging_env.NEVER)


# ----------------------------------------------------------------------------------------------- the guard


@pytest.fixture
def server(tmp_path):
    staging, live = tmp_path / "spix-staging", tmp_path / "spix"
    (staging / "Index").mkdir(parents=True)
    (live / "Index").mkdir(parents=True)
    (live / "Index" / "platform.db").write_bytes(b"live")
    conn = sqlite3.connect(staging / "Index" / "platform.db")
    conn.execute("CREATE TABLE app_users (id INTEGER PRIMARY KEY, email TEXT, created_at DATETIME)")
    conn.execute("INSERT INTO app_users VALUES (1, 'owner-test@example.test', '2026-12-10 09:00:00.000000')")
    conn.commit()
    conn.close()
    accounts = staging / "Index" / "staging_accounts.json"
    accounts.write_text(json.dumps({"rebuilt_at": "2026-12-14T04:40:00+00:00",
                                    "accounts": [{"id": 1, "email": "owner-test@example.test"}]}))
    values, _, _ = build()
    env = {**values, "DATABASE_URL": f"sqlite:///{staging / 'Index' / 'platform.db'}", "PATH": "/usr/bin"}
    live.chmod(0o750 if os.geteuid() == 0 else 0o000)  # closed: this user can't look inside
    yield {"env": env, "staging_root": staging, "live_root": live, "code_path": staging / "Scripts" / "web_app",
           "cwd": staging, "groups": ["spix-staging"]}
    live.chmod(0o755)


def problems(server, **changes):
    args = {**server, **changes}
    return staging_guard.problems(args.pop("env"), **args)


def test_a_sealed_staging_site_passes(server):
    assert problems(server) == []


@pytest.mark.parametrize("change, words", [
    ({"DATABASE_URL": "sqlite:////srv/spix/Index/platform.db"}, "outside"),
    ({"OPENAI_API_KEY": "sk-x"}, "OPENAI_API_KEY"),
    ({"API-FOOTBALL-KEY": "x"}, "API-FOOTBALL-KEY"),
    ({"SPIX_TELEGRAM_BOT_TOKEN": "1:x"}, "SPIX_TELEGRAM_BOT_TOKEN"),
    ({"STRIPE_WEBHOOK_SECRET": "whsec"}, "STRIPE_WEBHOOK_SECRET"),
    ({"SPIX_PREVIEW_COOKIE": "spix_preview"}, "SPIX_PREVIEW_COOKIE"),
    ({"SPIX_PREVIEW_COOKIE": ""}, "SPIX_PREVIEW_COOKIE"),
    ({"SPIX_PREVIEW_PASSWORD": ""}, "SPIX_PREVIEW_PASSWORD"),
    ({"SPIX_LINEUPS": "on"}, "SPIX_LINEUPS"),
    ({"SPIX_LIVE_STATUS": "on"}, "SPIX_LIVE_STATUS"),
])
def test_each_unsafe_setting_stops_it(server, change, words):
    found = problems(server, env={**server["env"], **change})
    assert len(found) == 1 and words in found[0]
    assert not any(value in found[0] for value in change.values() if len(value) > 3 and "spix" not in value)


def test_it_refuses_to_run_from_the_live_folder(server):
    live = server["live_root"]
    assert any("live folder" in text for text in problems(server, code_path=live / "Scripts" / "web_app"))
    assert any("live folder" in text for text in problems(server, cwd=live))


@pytest.mark.skipif(os.geteuid() == 0, reason="root can look inside any folder")
@pytest.mark.parametrize("live_mode, index_mode, words", [
    (0o755, 0o755, ["open the live database", "list"]),  # today's modes
    (0o100, 0o755, ["open the live database"]),          # can't list, but can reach the file by name
    (0o755, 0o000, ["list"]),                            # can list, but the database is out of reach
])
def test_it_refuses_while_the_live_side_is_open_to_it(server, live_mode, index_mode, words):
    # The test runs as the folders' owner, so the owner's bits stand in for what spix-staging would get.
    live = server["live_root"]
    live.chmod(live_mode)
    (live / "Index").chmod(index_mode)
    try:
        found = problems(server)
    finally:
        (live / "Index").chmod(0o755)
    assert len(found) == len(words)
    for word in words:
        assert any(word in text for text in found), (word, found)


def test_it_refuses_a_member_of_the_spix_group(server):
    assert any("spix group" in text for text in problems(server, groups=["spix-staging", "spix"]))


def test_the_hand_off_group_is_not_the_spix_group(server):
    # Task 5: the website holds spix-feed to write the database spix handed over; that is not membership of spix.
    assert not any("spix group" in text for text in problems(server, groups=["spix-staging", "spix-feed"]))


def add_user(server, user_id, email, created_at):
    conn = sqlite3.connect(server["staging_root"] / "Index" / "platform.db")
    conn.execute("INSERT INTO app_users VALUES (?, ?, ?)", (user_id, email, created_at))
    conn.commit()
    conn.close()


def test_an_account_from_before_the_rebuild_that_it_did_not_restore_stops_it(server):
    add_user(server, 7, "member@example.test", "2026-11-02 18:00:00.000000")
    (found,) = problems(server)
    assert "1 account" in found and "member@example.test" not in found  # names a count, never an address


def test_accounts_made_on_staging_after_the_rebuild_are_fine(server):
    add_user(server, 8, "owner-new@example.test", "2026-12-14 10:00:00.000000+00:00")
    assert problems(server) == []


def test_no_accounts_file_means_no_accounts_may_exist(server):
    (server["staging_root"] / "Index" / "staging_accounts.json").unlink()
    assert any("staging_accounts.json" in text for text in problems(server))


def test_production_is_left_alone(monkeypatch):
    monkeypatch.delenv("SPIX_ROLE", raising=False)
    called = []
    monkeypatch.setattr(staging_guard, "problems", lambda *a, **k: called.append(True) or ["x"])
    staging_guard.enforce(env={})
    assert called == []


def test_a_staging_site_with_a_problem_does_not_start(monkeypatch):
    monkeypatch.setattr(staging_guard, "problems", lambda *a, **k: ["the database is outside /srv/spix-staging"])
    with pytest.raises(SystemExit) as stopped:
        staging_guard.enforce(env={"SPIX_ROLE": "staging"})
    assert "outside" in str(stopped.value)


def test_the_website_runs_the_guard_before_it_builds_the_app():
    text = (ROOT / "Scripts" / "web_app" / "api.py").read_text()
    assert "staging_guard" in text and text.index("staging_guard") < text.index("app = FastAPI(")
