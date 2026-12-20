# OddsPapi history backfill — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every covered match since 1 Jan 2026 gets each bookmaker's last price before kickoff for every market in
the new-markets list plus today's five, in `Index/oddspapi_history.sqlite3`, in the same shape as phase 0's price
table, so Priced like this and the model bench have about a year of prices instead of ten weeks.

**Architecture:** One module, `Scripts/data_platform/services/oddspapi_history.py`, and one CLI command. It reads our
own fixture list from `platform.db` (gated, read-only), finds each match's OddsPapi id with one billable
`/v4/fixtures` call per competition and window, then asks the free `/v4/historical-odds` for each match, keeps only
the last active price before kickoff per bookmaker and outcome, and translates OddsPapi's markets into API-Football
bet ids and selections. Raw histories are never cached (they run to about 10 MB each; `Index/oddspapi` is already
2.6 GB). The run is resumable and stops at a monthly cap of billable requests.

**Tech Stack:** Python 3.13, SQLite, `Scripts/data_platform/oddspapi.py` (`OddsPapiClient`, `match_fixtures`,
`histories`).

**Spec:** `docs/superpowers/specs/2026-12-17-new-markets-design.md` section 8.1 (D158).

## Progress

| Task | What | Status | Commits | Tests and outcome |
|---|---|---|---|---|
| 1 | Translate a history into rows | Done | 66a7ac1, done commit | 5 tests; suite 3,876 passed, 5 skipped. The cached /v4/markets maps 509 markets onto all 24 bet ids |
| 2 | The file and the match list | Done | 647430f, done commit | 6 tests; suite 3,882 passed, 5 skipped. Windows counted from 1 Jan 2026; a failed list is not recorded as listed |
| 3 | The run | Done | cb1bd3a, done commit | 5 tests; suite 3,887 passed, 5 skipped. `--books four` = Pinnacle, Bet365 (ES), 1xBet, William Hill |
| 4 | Coverage and agreement report | Done | 4449ec9, done commit | 2 tests; suite 3,985 passed, 5 skipped. First 488 priced matches: second-half goals and btts William Hill only, cards Pinnacle only, corners whole on 12 |

## Global Constraints

- OddsPapi keeps nothing before 1 Jan 2026 on any plan; the free plan's history covers finished matches only.
- `/v4/historical-odds` is free, at most 3 bookmakers a call, at least 5.1 s apart (`COOLDOWN`); Pinnacle alone.
- `/v4/fixtures` costs 1 request from 250 a month (resets on the 1st). The run takes a cap (`--cap`) and counts its
  own billable requests per calendar month in the file; it never goes past the cap.
- **Owner's OK before any request** (outward-facing and quota-using). The key is read from `ODDSPAPI_API_KEY` in the
  environment, never printed or stored; output prints only named safe fields (allowlist, never a whole answer).
- `platform.db` read only inside `data_access()`, short read-only statements, never while the refresh runs.
- Writes only `Index/oddspapi_history.sqlite3`; one writer.
- Commits `Start/Done oddspapi-history task N: …`, tracker under D158, ledger
  `.superpowers/sdd/2026-12-18-oddspapi-history-backfill/progress.md`.

## OddsPapi markets → API-Football bet ids

| OddsPapi `marketType` | period | Bet id | Selections (API-Football words) |
|---|---|---|---|
| `1x2` | fulltime, p1, p2 | 1, 13, 3 | 1 → Home, X → Draw, 2 → Away |
| `doublechance` | fulltime | 12 | 1X → Home/Draw, 12 → Home/Away, 2X → Draw/Away |
| `totals` | fulltime, p1, p2 | 5, 6, 26 | Over, Under |
| `teamtotals-team1` / `-team2` | fulltime | 16 / 17 | Over, Under |
| `teamtotals-team1` / `-team2` | p1 | 105 / 106 | Over, Under |
| `teamtotals-team1` / `-team2` | p2 | 107 / 108 | Over, Under |
| `highestscoringh` | fulltime | 11 | 1st → 1st Half, 2nd → 2nd Half, X → Draw |
| `bothteamsscore` | fulltime, p1, p2 | 8, 34, 35 | Yes, No |
| `spreads` | fulltime, p1 | 4, 19 | 1 → Home, 2 → Away; line stored as API-Football gives it (the home side's handicap on both) |
| `totals-corners` | fulltime | 45 | Over, Under |
| `teamtotals-corners-team1` / `-team2` | fulltime | 57 / 58 | Over, Under |
| `spreads-corners` | fulltime | 56 | as `spreads` |
| `totals-bookings` | fulltime | 80 | Over, Under (OddsPapi's booking count; checked against bet 80 in task 4) |

## Review Focus

1. **A price moved after kickoff, or a suspended price.** Only active prices timed before kickoff count. Pinned in
   task 1 (`test_last_active_price_before_kickoff`).
2. **The handicap's sign.** OddsPapi's outcome "2" is the away side at minus the market's handicap; stored the way
   API-Football stores it, so `new_markets.options` reads both files alike. Pinned in task 1
   (`test_spreads_stored_as_api_football_does`).
3. **The cap.** A run that reaches the month's cap stops before the next billable call and says so; the next month
   carries on. Pinned in task 2 (`test_cap_stops_before_the_next_billable_call`).
4. **A match OddsPapi does not list, or lists twice.** Left unmatched, counted, never guessed (`match_fixtures`
   needs one hit). Pinned in task 2 (`test_unmatched_fixture_is_counted_not_guessed`).
5. **An interrupted run.** A second run skips matches already done and windows already listed, with no repeated
   billable call. Pinned in task 3 (`test_rerun_repeats_no_billable_call`).

---

### Task 1: Translate a history into rows

**Files:** Create `Scripts/data_platform/services/oddspapi_history.py`; test
`Scripts/tests/data_platform/test_oddspapi_history.py`.

**Interfaces:**
- Consumes: a `/v4/markets` catalogue (the cached file under `Index/oddspapi/confirmation/`), a history body as
  `oddspapi.histories` returns it.
- Produces: `MARKETS: dict[(market_type, period), int]` (the table above); `catalogue(markets) -> dict[market_id,
  (bet_id, selection_map, handicap)]`; `rows(bodies, catalogue, kickoff) -> list[tuple]` of `(book, bet_id, selection,
  line, price, updated_at)`, the last active price before kickoff per book and outcome.

- [ ] Failing tests: `test_market_map_covers_every_new_market_bet` (every bet id in `new_markets.BET_IDS` plus 1, 4,
  5, 8, 45 is reached), `test_last_active_price_before_kickoff`, `test_spreads_stored_as_api_football_does`,
  `test_double_chance_and_highest_half_selections`, `test_unknown_market_ignored`.
- [ ] Fail, implement, pass, suite (`… && echo SUITE_OK || echo SUITE_FAILED`), Done commit.

### Task 2: The file and the match list

**Files:** Modify `oddspapi_history.py`; same test file.

**Interfaces:**
- Produces: `SCHEMA` for `Index/oddspapi_history.sqlite3`: `matches(fixture_id PRIMARY KEY, oddspapi_id, league,
  kickoff_utc, home, away)`, `windows(league, start, end, listed_at, found)`, `prices(fixture_id, book, bet_id,
  selection, line, price, updated_at)`, `done(fixture_id PRIMARY KEY, status, rows, done_at)`, `billable(month
  PRIMARY KEY, used)`.
  `our_fixtures(since, until, *, gate=data_access) -> list[dict]` (finished fixtures of the leagues in
  `oddspapi.TOURNAMENTS`, `{fixture_id, league, kickoff, home, away}`).
  `match(conn, client, fixtures, *, cap, window_days) -> dict` (one `/v4/fixtures` per league and window not yet
  listed; `match_fixtures` for the ids; billable counted per month; `{listed, matched, unmatched, stopped_at_cap}`).

- [ ] Failing tests (fake client, no network): `test_one_list_per_league_and_window`,
  `test_cap_stops_before_the_next_billable_call`, `test_unmatched_fixture_is_counted_not_guessed`,
  `test_listed_window_not_asked_again`, `test_our_fixtures_reads_inside_the_gate`.
- [ ] Fail, implement, pass, suite, Done commit.

### Task 3: The run

**Files:** Modify `oddspapi_history.py`, `Scripts/data_platform/cli.py` (`oddspapi-history`); same test file.

**Interfaces:**
- Produces: `python -m Scripts.data_platform oddspapi-history --since 2026-01-01 --until <date> --cap <n>
  [--window-days 7] [--books all|four] [--limit <matches>]`. Lists, then fetches histories with `client.fresh`
  (never cached), writes each match's rows and its `done` line in one transaction, prints a count line every 50
  matches (matched, priced, rows, billable used this month), and a summary at the end. Exit 0 when finished or
  stopped at the cap; exit 1 on an error answer other than 404 "no history" (counted as `no_history`).

- [ ] Failing tests: `test_rerun_repeats_no_billable_call`, `test_histories_never_cached`,
  `test_no_history_is_recorded_not_fatal`, `test_output_has_no_key`.
- [ ] Fail, implement, pass, suite, Done commit.

### Task 4: Coverage and agreement report

**Files:** Create `Scripts/ops/oddspapi_history_report.py`; test `Scripts/tests/test_oddspapi_history_report.py`.

**Interfaces:**
- Produces: `python -m Scripts.ops.oddspapi_history_report --out Research/oddspapi-history-<date>`: per league and
  month, matches listed, matched and priced; per bet id, the share of matches with at least 2 bookmakers and the
  median kept; and on the matches both files hold (Oct–Dec 2026), each bet's consensus chance from this file
  against the price table's (median absolute difference), cards (bet 80 vs `totals-bookings`) shown alone.

- [ ] Failing tests: `test_report_counts_per_league_and_month`, `test_agreement_on_shared_matches`.
- [ ] Fail, implement, pass, suite, Done commit.

## The run (owner's OK first)

1. **One probe request** (owner's OK): a `/v4/fixtures` call with a 31-day window for one league. If OddsPapi accepts
   it, `--window-days 31` lists 2026 in about 130 requests; if not, weekly windows take about 480 across December's
   and January's quotas (plus February's if needed).
2. Where it runs: the server (`sudo -n -u spix`, always on, 64 GB free) after a release with the owner's OK, or the
   Mac on mains with the lid open. Recommended: the server.
3. Time: about 20 s a match for 8 bookmakers (4 free calls 5.1 s apart), roughly 3,500–4,000 matches, so about a day;
   `--books four` (Pinnacle plus one call of three) halves it.
4. The report (task 4) goes to the owner; Priced like this (plan 3) and the bench (plan 4) read the file.
