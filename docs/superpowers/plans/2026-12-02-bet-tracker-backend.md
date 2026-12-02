# Bet tracker on Telegram: backend (D143)

**Goal:** a member's saved bet is followed live, each leg is decided by Spix's grading rules, and the messages the
plan describes are queued in an outbox for the Telegram bot (cyber) to send.

**Spec:** the plan "Bet tracker on Telegram" (frontend, 1 Dec 2026): https://claude.ai/artifact/KTVRQbk6N1ZJ3vcS8nDfz4.
This file covers its backend phases 1 and 2. Cyber builds the bot (phase 3), the frontend the screens (phase 4).

**Owner to confirm** (the plan's six proposals, taken as working defaults on 2 Dec while the owner was away):
1. Spix's markets only: result, handicap, goals, both teams to score, corners, cards.
2. Free accounts track 1 bet at a time, paid unlimited.
3. Default setting: decisions only (leg won or lost, full time, bet finished, corrections).
4. The bot's name: open (cyber, owner).
5. A daily cap of 2,000 API-Football requests, an owner alert at 80%.
6. The owner alone on the Mac now; members after the server move.

## Global constraints

- Nothing live changes. `SPIX_BET_TRACKER` (off by default) gates the routes (404 when off) and the job. No launchd
  install, no website restart, no published pick touched (D26 does not apply: it alters no pick).
- `Index/bet_tracker.db` is its own SQLite file (WAL), never committed. Nothing here reads `platform.db` during a match;
  a bet's fixture is copied in when it is saved. The replay tool reads `platform.db` only inside `data_access()`.
- Accounts stay with cyber: a bet stores the account id from `get_current_user`, and no column is added to their tables.
- Messages never contain prices, odds, cash-out prompts, bookmaker links or another bet. No stake or price is stored.
- Counting follows Spix's grading: 90 minutes only; quarter lines as two half-stakes (`asian_outcome`); cards yellow 1,
  red 2, at most 3 per player, players only. A leg is decided early only when no later event can change it.
- Errors are logged by type only, never their text (requests can carry the key).

## Tasks

| # | Task | Status | Commits | Tests |
|---|---|---|---|---|
| 1 | Leg rules: a match state from a `/fixtures` answer, each leg's state | Done | 3bba14e.. | 22 passed |
| 2 | The store: `bet_tracker.db`, bets, legs, followed matches, outbox, settings | Done | 67ddceb.. | 9 passed |
| 3 | Messages: what changed between two states becomes outbox rows | Done | dde7088.. | 9 passed |
| 4 | The tracker job: polling in batches of 20, its cap, `bet-tracker` command, launchd file (not installed) | Done | 8451e4a.. | 12 passed |
| 5 | `/api/bets` routes (`bet-tracker.v1`) | Done | 4affcbe.. | 10 passed |
| 6 | Replay on stored matches, final grades checked against `home_wins.grade` | Done | fd793c5.. | 2 passed; 220 of 220 legs agree |

### 1. Leg rules (`Scripts/data_platform/services/bet_tracker_rules.py`)
- `match_state(row) -> dict`: status, minute, teams, kickoff, 90-minute goals (`score.fulltime` once extra time
  starts), cards on Spix's count from the events (regulation minutes only; "Red card cancelled" removes a red),
  corners from the statistics (None when missing or once extra time is played).
- `evaluate(leg, state) -> dict`: state (waiting, live, won, half_won, lost, half_lost, stake_back, void, unknown),
  count, needed, note. Over won / under lost early; both teams to score decided once both score; result and handicap
  only at full time. Postponed waits; abandoned and cancelled void with "check your bookmaker".
- `label(leg, home, away) -> str`.

### 2. Store (`Scripts/data_platform/services/bet_tracker_store.py`)
- Tables `tracked_bets`, `tracked_legs`, `followed_matches`, `outbox`, `settings`, `request_days`.
- Interface cyber consumes: `pending_messages`, `mark_sent`, `mark_failed`, `get_settings`, `set_settings`,
  `list_bets`, `set_muted`, `stop_bet`, `stop_delivery`.

### 3. Messages (`Scripts/data_platform/services/bet_tracker_messages.py`)
- Progress (every update), leg won or lost, full time, bet finished, correction, can't follow, one live message per
  bet edited in place. Pings from one poll for one bet go out as one message; a unique key stops doubles.
- Mute, pause and quiet hours hold pings; one summary follows when they end.

### 4. Tracker job (`Scripts/data_platform/services/bet_tracker.py`, `bet-tracker` command)
- Follows matches with an undecided leg from 5 minutes before kickoff; one `/fixtures?ids=` request per 20 matches,
  each match at most every 60 s; a corners leg is graded once two polls after full time agree.
- Its own daily cap; owner alerts at 80% and at the cap. Every queued message is also written to the log.
- `ops/launchd/com.bettingrag.bet-tracker.plist` in the repo, for the orchestrator to install when the owner says so.

### 5. Routes (`Scripts/web_app/routers/bets.py`)
- `POST /api/bets`, `GET /api/bets`, `GET/PATCH/DELETE /api/bets/{id}`, `GET/PUT /api/bets/settings`.
- A bet's fixtures are looked up in the stored schedule inside `read_gate()`; while the refresh writes, the leg keeps
  what the slip sent and the tracker takes names and kickoff from the feed.

### 6. Replay (`Scripts/ops/bet_tracker_replay.py`)
- Feeds finished matches' stored events through the rules minute by minute and prints the messages; done when 20 real
  matches give the same final grades as `home_wins.grade`.
