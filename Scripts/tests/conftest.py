"""Shared test setup: the engine's prediction switches start at their defaults.

The engine loads ``.env`` when it is imported, and ``.env`` turns rollout stages on in production
(A3.7, e.g. ``SPIX_COUNT_DISPERSION=fixed`` since 20 Oct 2026). ``load_dotenv`` never overrides a
variable that is already set, so pinning the defaults here, before any engine import, keeps the
tests (the golden bundle above all) independent of what is live. A test that needs a stage sets it
with ``monkeypatch.setenv``. ``DOCUMENT_STORE`` is left alone: it changes where documents are read,
not what is predicted (parity proven, tracker D11).
"""
import os
import tempfile

from Scripts.rag_ingest.core.engine_switches import SWITCHES

for _name, (_default, _accepted) in SWITCHES.items():
    if _name != "DOCUMENT_STORE":
        os.environ[_name] = _default

# ``.env`` also holds the owner's private alert chat (Telegram since 28 Oct). Blank, these stay unset when the
# engine loads ``.env``, so no test reaches the chat; a test that sends sets its own. Alert state goes to a
# temporary folder, never ``Index/ops-alerts``.
for _name in ("REFRESH_ALERT_TELEGRAM_TOKEN", "REFRESH_ALERT_TELEGRAM_CHAT_ID", "REFRESH_ALERT_WEBHOOK_URL"):
    os.environ[_name] = ""
# The website's display switches start off too, whatever is live; SPIX_LIVE_STATUS on would let a board test ask
# API-Football. A test that needs one sets it.
for _name in ("SPIX_RECOMMENDATIONS", "SPIX_BEFORE_KICKOFF", "SPIX_LIVE_STATUS", "SPIX_PICK_NOTES",
              "SPIX_PICK_EVIDENCE", "SPIX_STATS_QUESTIONS", "SPIX_STATS_STORE", "SPIX_BET_TRACKER",
              "SPIX_TELEGRAM_BOT", "SPIX_TELEGRAM_BOT_TOKEN", "SPIX_FIXTURES_TAB", "SPIX_FIXTURES_LIVE_DAILY_CAP",
              "SPIX_PREVIEW_PASSWORD", "SPIX_PREVIEW_COOKIE", "SPIX_READ_JSON_STORE"):
    os.environ[_name] = ""
# The bet tracker (D143) never writes Index/bet_tracker.db from a test.
os.environ["SPIX_BET_TRACKER_DB"] = os.path.join(tempfile.mkdtemp(prefix="spix-bet-tracker-"), "bet_tracker.db")
# The Fixtures tab's live feed (D144) never writes Index/live_feed.db from a test.
os.environ["SPIX_LIVE_FEED_DB"] = os.path.join(tempfile.mkdtemp(prefix="spix-live-feed-"), "live_feed.db")
os.environ["SPIX_LINEUPS_DB"] = os.path.join(tempfile.mkdtemp(prefix="spix-lineups-"), "lineups.sqlite3")
# The SpixTracker bot (D143 phase 3) never writes Index/telegram_bot.db from a test, and never has a token.
os.environ["SPIX_TELEGRAM_BOT_DB"] = os.path.join(tempfile.mkdtemp(prefix="spix-telegram-bot-"), "telegram_bot.db")
os.environ["SPIX_OPS_ALERT_DIR"] = tempfile.mkdtemp(prefix="spix-ops-alerts-")
# The signals behind Spix's picks (D181) are never read from or written to Index/pick_signals.sqlite3 by a test.
os.environ["SPIX_PICK_SIGNALS_DB"] = os.path.join(tempfile.mkdtemp(prefix="spix-pick-signals-"), "pick_signals.sqlite3")
# One runner (D115): the Mac's real Index/runner-host names the server after the switch; tests never read it.
os.environ["SPIX_RUNNER_HOST_FILE"] = os.path.join(tempfile.mkdtemp(prefix="spix-runner-"), "runner-host")
