# Fixtures tab: backend (D144)

**Goal:** the data behind the Fixtures tab (option A, the dense scoreboard): one route for a day's matches and one for
a match's panel, plus one live poller shared with the bet tracker so the minute moves every minute.

**Spec:** the frontend's mockups, option A in depth: https://claude.ai/artifact/CSKRp9BEwDtoP2QKGCkd4z (its last
table lists each row's fields), and the frontend's request of 3 Dec (fields below). The frontend builds the tab and
panel (D144 frontend part).

**Owner's decisions** (3 Dec, through the orchestrator): free accounts see everything; the live minute updates every
minute; the day strip runs 7 days back, today and 7 days ahead; the live cap rises from 400 to about 1,000 requests a
day with one poller shared with the bet tracker, behind the switch or a setting.

## Global constraints

- Nothing live changes. `SPIX_FIXTURES_TAB` (off by default) gates the routes (404 when off), the poller job and the
  board's use of the poller's answers. With it off the board's live status (D70) and the bet tracker behave as today.
- The poller's answers live in their own SQLite file, `Index/live_feed.db` (WAL), never `platform.db`, so a final
  score survives a website restart until the next morning's refresh stores it.
- `platform.db` is read only inside `read_gate()` (503 while the refresh writes); the odds archive read-only.
- Prices are "price before kickoff", frozen at the last update before kickoff, never called closing odds. No Value
  picks (D142). A pick with no grading yet has result null. Grading is the reel's (`home_wins.grade`).
- Errors are logged by type only (provider requests carry the key).
- Route paths: `/api/fixtures-tab/...`, because `/api/fixtures/{league}/{target_date}` (the legacy route in
  `api.py`) would catch `/api/fixtures/day/<date>`.

## Tasks

| # | Task | Status | Commits | Tests |
|---|---|---|---|---|
| 1 | Prices from the odds archive: result, goals 2.5, BTTS, main corners line; middle, best, first; history | Done | 4118da2.. | 5 passed |
| 2 | Live feed: `live_feed.db`, the shared poller, `fixtures-live` command, the tracker and the board reading it | Done | 552263f.. | 15 passed; 322 related pass |
| 3 | Day route `GET /api/fixtures-tab/day/{date}` (and `?live=1`) | Done | 6dac46a.. | 12 passed; suite 3,462 passed |
| 4 | Match route `GET /api/fixtures-tab/match/{event_id}` | Done | d50b1e6.. | 11 route + 9 row tests; suite 3,470 passed |

### 1. Prices (`Scripts/data_platform/services/fixture_prices.py`)
- `Archive(path)` reads `Index/odds_archive/odds.sqlite3` read-only. `day_prices(fixtures) -> {event_id: result block}`
  and `match_prices(event_id, kickoff) -> {markets, history, as_of, frozen}`.
- A snapshot counts when it has quotes; after kickoff only snapshots with `source_updated_at <= kickoff` count, and
  the block is `frozen`. Each outcome: `middle` (median across bookmakers), `best`, `books`; the panel adds `first` and
  `first_at` (the earliest archived middle). Corners: the line most bookmakers quote, then the one nearest even.
- History: up to 10 evenly spaced distinct updates before kickoff, middle result prices.
- Parsed bodies are cached by their sha (a frozen answer never changes).

### 2. Live feed (`Scripts/data_platform/services/live_feed.py`)
- `Feed`: `answers(event_id, polled_at, row_json)` trimmed to fixture, teams, goals, score, events, statistics and
  `lineups_confirmed`; `requests(day, count)`. Answers older than 10 days are pruned.
- `Poller.cycle(now)`: today's and yesterday's stored fixtures in the public leagues; from kickoff −60 min every 5
  minutes until the elevens are named, from kickoff every minute until a final status, never after 6 hours. Batches of
  20. Cap `SPIX_FIXTURES_LIVE_DAILY_CAP` (default 1,000), alert at 80% and at the cap.
- The `fixtures-live` command runs the poller every 30 s and, when `SPIX_BET_TRACKER` is on, the tracker from the
  poller's fresh answers (a tracked match the poller does not cover is still asked directly, on the tracker's cap).
- The board's live status (D70) takes a match's status from the feed when its answer is under 5 minutes old.

### 3. Day route
Per match: `event_id`, `league`, `kickoff`, `home`/`away` `{name, team_id, logo}`, `status`, `elapsed`, `extra`,
`goals`, `red_cards`, `lineups_confirmed`, `read {status: out|waiting|none, opens_at}`, `prices.result`, `picks
{won, half, total}` once graded. Per day: `generated_at`, `live_count`. `?live=1` returns only started, unfinished
matches' live fields.

### 4. Match route
The day entry plus `events`, `stats` (home/away), `picks` (Most likely as shown at kickoff, or the current read's),
`read` (the research view's read block), `prices.markets` and `prices.history`. Form, head to head, referee and
line-ups stay on `/api/research/matches/{id}`.
