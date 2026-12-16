# Priced like this (D156, Part 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status: written 16 Dec 2026; the owner reviewed it and chose native execution the same day. Building.**

**Goal:** Each Most likely pick in the 10 domestic leagues gets its own groups of past matches where the same bet was priced like tonight. Each group is judged against what that price said, behind `SPIX_PICK_EVIDENCE=priced`, with a study that shows whether the groups mean anything.

**Architecture:**
- Two pure modules:
  - `priced_history.py`: each past match's chance for a bet;
  - `priced_groups.py`: groups, the tail test, verdicts and the `pick-evidence.v2` payload.
- A history file, `Index/priced_history.sqlite3`, built by a CLI and a best-effort refresh stage. It is never part of `platform.db`.
- The existing pick evidence service reads the file when the switch says `priced`, and keeps today's behaviour for `on`.
- A study script runs the card's exact rules over 14 seasons.

**Tech Stack:** Python 3.11, sqlite3, numpy/scipy (already used by `market_goals`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-16-spix-picks-design.md` (section 5 is this plan's spec).

## Global Constraints

- Nothing changes a published pick. `python -m Scripts.ops.golden_snapshots check` stays "no changes" with the switches at their defaults (write the switches out inline, never `env $PINS`).
- `platform.db` is read only through `refresh_coordination.read_gate()` or `data_access()`, with short read-only statements. New data goes only to `Index/priced_history.sqlite3`.
- Never read `.env`. The owner adds `SPIX_PICK_EVIDENCE=priced` to the server's `.env` themselves. Never print keys.
- Development and studies use the Mac's copies (`Index/football_data.sqlite3` is static; `platform.db` and the archive are stale copies from 7 Dec) or a fresh nightly copy. Never use the server's live files.
- Values fixed by the spec:
  - team groups: 12 matches, minimum 8 for goal bets and 6 for corners;
  - league group: 40 matches, minimum 20;
  - at least 2 groups per pick;
  - `ALPHA` starts at 0.10, chosen from (0.05, 0.10, 0.20) on tuning seasons only;
  - fit error cut-off 0.005;
  - the window runs from 1 August two seasons back;
  - `VERSION = "pick-evidence.v2"`;
  - switch value `priced`;
  - refresh stage `priced_history_file`;
  - CLI `python -m Scripts.data_platform priced-history`;
  - study blocks: tuning 2013–2022, locked 2023–2025, fresh 2026 (season start years);
  - study bets with a chance from 0.50 to 0.77.
- Verdict wording, exactly:
  - "All three groups agree." / "Both groups agree."
  - "All three groups lean against it." / "Both groups lean against it."
  - "Two of the three groups lean against it."
  - "Two of the three groups agree."
  - "The groups are split."
  - "Only one group clearly agrees."
  - "In line with the price."
- Commits:
  - `Start priced-groups task N: …` and `Done priced-groups task N: … (<tests>, D156)`, one pair per task;
  - files staged by name, with no attribution lines;
  - never stage `Index/`, `Output/`, `Research/`, `.claude/`, `.superpowers/`, `.impeccable/` or `.taste-skill/`;
  - each done commit carries its progress row and a tracker line under D156.
- Test-then-commit chains use `set -euo pipefail`.
- Run `GRAPHIFY_BACKEND=none graphify update .` after code changes.
- `$SCRATCH` in commands means the session's scratchpad folder. Built files and suite output go there, never in the repo.

## Review Focus

1. **A past match where the group's team played away.** The bet must be read from the stand-in's side (an "Arsenal −1.5" pick is "Brentford's opponent −1.5" in Brentford's group). Pinned in task 1 (`test_goal_chance_flips_roles_for_away_venue`) and task 2 (`test_team_group_uses_stand_in_roles`).
2. **A corners pick whose line was never priced in a team's past matches.** That match is left out, never counted at another line's chance. Pinned in task 2 (`test_corners_group_skips_matches_without_the_line`).
3. **The history file missing, half-written or from an older schema while the website runs.** The card keeps what it had, and nothing raises. Pinned in task 6 (`test_priced_mode_without_file_keeps_card`, `test_reader_ignores_unknown_schema`).
4. **Tonight's match itself, or later matches, leaking into a group** (a refresh can add the match before kickoff is past). Only matches dated before tonight's kickoff day count. Pinned in task 2 (`test_groups_exclude_tonight_and_later`).
5. **A bet with a chance of exactly 0 or 1 in history** (a fit at the bounds). The logit must not blow up. Pinned in task 1 (`test_logit_distance_clamps_extremes`).

---

## Progress

| Task | What | Status | Commits | Tests |
|---|---|---|---|---|
| 1 | Past chances for a bet | Done | 76ec660, done in the next commit | 6 in `test_priced_history.py`; suite 3,758 passed, 5 skipped |
| 2 | Groups, the tail test, verdicts, the v2 payload | Done | a3d722b, done in the next commit | 14 in `test_priced_groups.py`; suite 3,772 passed, 5 skipped |
| 3 | History file: football-data seasons, and the CLI | Done | 4c6fba0, done in the next commit | 6 in `test_priced_history_store.py`; suite 3,778 passed, 5 skipped; real build 44,456 matches, 44,331 fitted, 125 left out (0.3%), 3 min 51 s |
| 4 | The study on goal bets (tuning, then locked) | Done (locked run: failed) | 8c79f4c, done in the next commit | 8 in `test_priced_groups_study.py`; suite 3,786 passed, 5 skipped; tuning 184,227 bets, alpha 0.20; locked 62,917 bets, agreeing verdicts +0.1 pts over all bets (−0.6 to +0.8): failed |
| 5 | History file: this season and corners, and the refresh stage | Done | e45fb7c, done in the next commit | 6 new (repository 2, archive 1, refresh 1, store 2); suite 3,792 passed, 5 skipped; Mac copy: 1,372 matches this season, 416 with goal means (final snapshots start in October), 9,723 corners lines from 9 Oct |
| 6 | The website: `SPIX_PICK_EVIDENCE=priced` | Done | c5353ba, done in the next commit | 5 new (service 4, API 1); suite 3,797 passed, 5 skipped; golden no changes across 54 fixtures; real card Tottenham v Arsenal (6 Dec) checked by hand |
| 7 | Real cards for the mockup, the fresh-season check, handover | Done | 9daa3e0, done in the next commit | 1 new; suite 3,798 passed, 5 skipped; 7 real cards in `Research/priced-groups-cards-2026-12-16/`; fresh 2,437 bets: failed, same way as locked (agreeing verdicts −0.2 pts over all bets, −3.4 to +2.7) |

Order: 1, 2, 3, 4, 5, 6, 7. Task 4 runs before the live wiring, so the owner sees whether the groups mean anything before any switch exists to flip. Ledger: `.superpowers/sdd/2026-12-16-priced-like-this/progress.md`.

## Files

| File | Responsibility |
|---|---|
| `Scripts/data_platform/priced_history.py` (new) | Pure: a past match's chance for a bet from its goal means or corners chances; targets from football-data averages; the logit distance |
| `Scripts/data_platform/priced_groups.py` (new) | Pure: choosing groups by chance, the Poisson-binomial tail, states, verdict, combined reading, `build_v2` |
| `Scripts/data_platform/services/priced_history_store.py` (new) | The history file: schema, building both parts, the atomic swap, the reader |
| `Scripts/data_platform/repositories/pick_evidence.py` | Adds `final_payloads(event_ids)` (raw final pre-kickoff snapshot per event) |
| `Scripts/data_platform/services/fixture_prices.py` | Adds `Archive.last_books_before(event_id, kickoff)` (public wrapper over `_snapshots` and `_books`) |
| `Scripts/data_platform/cli.py` | `priced-history` command |
| `Scripts/data_platform/season_refresh.py` | `priced_history_file` stage while `SPIX_PICK_EVIDENCE` is `on` or `priced` |
| `Scripts/data_platform/services/pick_evidence_service.py` | `mode()`, `PricedPickEvidence`, and choosing by mode |
| `Scripts/web_app/routers/match_reads.py` | Calls `attach` when the mode is `on` or `priced` |
| `Scripts/ops/priced_groups_study.py` (new) | The study and the mockup's real cards |
| Tests | `Scripts/tests/data_platform/test_priced_history.py`, `test_priced_groups.py`, `test_priced_history_store.py`, `test_pick_evidence_service.py` (extended), `test_pick_evidence_api.py` (extended), `Scripts/tests/test_priced_groups_study.py`, `Scripts/tests/test_season_refresh.py` (extended) |

---

### Task 1: Past chances for a bet

**Files:**
- Create: `Scripts/data_platform/priced_history.py`
- Test: `Scripts/tests/data_platform/test_priced_history.py`

**Interfaces:**
- Consumes:
  - `market_goals.poisson_pmf(mean, goals)` and `market_goals.MAX_GOALS` (12);
  - `market_goals.solve(targets)`;
  - `line_selection._two_way_fair(a, b)` and `_three_way_fair([h, d, a])`;
  - `recommendations.wins(option, home, away)`;
  - `fair_prices.MIN_BOOKS`.
- Produces:
  - `MAX_FIT_ERROR = 0.005`.
  - `goal_chance(bet: Mapping, home_mean: float, away_mean: float) -> float`: the chance that `bet` (`market`, `side`, `line`) wins with these goal means, summing `recommendations.wins` over a Poisson score grid to `MAX_GOALS`.
  - `stand_in_means(row: Mapping, view: str) -> tuple[float, float]`: the (home stand-in, away stand-in) goal means of a past match for a group view (`"home"`, `"away"` or `"league"`), with the same role rule as `pick_evidence.roles`. Row keys: `home_mean`, `away_mean`, `venue`.
  - `corners_over_chance(books: Sequence[Mapping], line: float) -> Optional[float]`: the median across books of each book's fair over chance at exactly `line`, or None under `MIN_BOOKS` books. `books` is in `fixture_prices.book_prices` shape, with lines as strings such as `"8.5"`.
  - `corners_chance(bet, over_chances: Mapping[float, float]) -> Optional[float]`: over → `p`, under → `1 − p`, None when the line is missing.
  - `fit_targets(one_x_two: Sequence[float], over_under: Optional[Sequence[float]], handicap: Optional[tuple]) -> dict`: `market_goals.solve` targets from one set of average prices. `handicap` is `(home_line, home_price, away_price)`, with the home side's line.
  - `fit(targets) -> Optional[dict]`: `market_goals.solve`, or None when it fails or `error > MAX_FIT_ERROR`.
  - `logit_distance(p: float, q: float) -> float`: clamps both to [0.001, 0.999].

- [ ] **Step 1: Write the failing tests**

```python
def test_goal_chance_matches_market_goals_for_totals():
    assert goal_chance({"market": "goals", "side": "over", "line": 2.5}, 1.5, 1.2) == pytest.approx(
        market_goals.over_probability(1.5, 1.2, 2.5), abs=1e-6)

def test_goal_chance_sides_sum_to_one():
    yes, no = ({"market": "btts", "side": s} for s in ("yes", "no"))
    home, away = {"market": "spreads", "side": "home", "line": -1.5}, {"market": "spreads", "side": "away", "line": 1.5}
    assert goal_chance(yes, 1.6, 0.9) + goal_chance(no, 1.6, 0.9) == pytest.approx(1, abs=1e-6)
    assert goal_chance(home, 1.6, 0.9) + goal_chance(away, 1.6, 0.9) == pytest.approx(1, abs=1e-6)

def test_goal_chance_flips_roles_for_away_venue():
    row = {"home_mean": 1.8, "away_mean": 0.7, "venue": "A"}  # the group's team played away
    assert stand_in_means(row, "home") == (0.7, 1.8)
    assert stand_in_means(row, "away") == (1.8, 0.7)
    assert stand_in_means({**row, "venue": None}, "league") == (1.8, 0.7)

def test_corners_over_chance_needs_min_books_and_exact_line():
    books = [{"corners": {"8.5": {"over": 1.36, "under": 3.1}}}] * fair_prices.MIN_BOOKS
    assert corners_over_chance(books, 8.5) == pytest.approx(line_selection._two_way_fair(1.36, 3.1)[0])
    assert corners_over_chance(books, 9.5) is None
    assert corners_over_chance(books[:fair_prices.MIN_BOOKS - 1], 8.5) is None

def test_fit_targets_use_home_line_and_fit_rejects_large_error():
    t = fit_targets([1.6, 4.0, 5.5], [1.8, 2.0], (-0.75, 1.95, 1.95))
    assert set(t["handicaps"]) == {-0.75} and set(t["totals"]) == {2.5} and len(t["1x2"]) == 3
    assert fit({"1x2": [0.9, 0.05, 0.05], "totals": {2.5: 0.1}}) is None  # contradictory: error over 0.005

def test_logit_distance_clamps_extremes():
    assert math.isfinite(logit_distance(0.0, 1.0)) and logit_distance(0.6, 0.6) == 0
```

- [ ] **Step 2: Run the tests and check they fail**

Run: `.venv/bin/python -m pytest Scripts/tests/data_platform/test_priced_history.py -q`
Expected: FAIL (`ModuleNotFoundError: Scripts.data_platform.priced_history`)

- [ ] **Step 3: Implement `Scripts/data_platform/priced_history.py`** with the functions in Interfaces. Use a module docstring in the house style (what it is, D156, "Pure").

- [ ] **Step 4: Run the tests and check they pass**

Run: `.venv/bin/python -m pytest Scripts/tests/data_platform/test_priced_history.py -q`
Expected: 6 passed

- [ ] **Step 5: Commit** (start commit before step 1, done commit now, with the progress row and the tracker line)

```bash
set -euo pipefail
.venv/bin/python -m pytest Scripts/tests -q -x > "$SCRATCH/suite.txt"; tail -3 "$SCRATCH/suite.txt"
git add Scripts/data_platform/priced_history.py Scripts/tests/data_platform/test_priced_history.py \
  docs/superpowers/plans/2026-12-16-priced-like-this.md docs/rework-tracker.md
git commit -m "Done priced-groups task 1: a past match's chance for any pick from its goal means or corners prices (6 tests, D156)"
```

### Task 2: Groups, the tail test, verdicts and the v2 payload

**Files:**
- Create: `Scripts/data_platform/priced_groups.py`
- Test: `Scripts/tests/data_platform/test_priced_groups.py`

**Interfaces:**
- Consumes:
  - task 1: `goal_chance`, `stand_in_means`, `corners_chance` and `logit_distance`;
  - `pick_evidence`: `roles`, `won`, `means`, `detail`, `story`, `DOMESTIC`, `SHOWN`, `_newest_first`;
  - `recommendations.MARKETS`.
- Produces:
  - Constants: `VERSION = "pick-evidence.v2"`, `TEAM_MATCHES, TEAM_MINIMUM, CORNERS_TEAM_MINIMUM = 12, 8, 6`, `LEAGUE_MATCHES, LEAGUE_MINIMUM = 40, 20`, `ALPHA = 0.10`.
  - A history row: `{date, season, competition, home_id, away_id, home, away, home_goals, away_goals, corners, home_mean, away_mean, corners_over: {line: p}}`. `home_mean` and `away_mean` are None when there is no fit, and `corners_over` is `{}` when there are no corners prices.
  - `window_start(kickoff_day: str) -> str`: 1 August two seasons back (`"2026-12-16"` gives `"2024-08-01"`; `"2027-08-01"` gives `"2025-08-01"`).
  - `past_chance(pick, row, view) -> Optional[float]`: the chance of `pick` in a past match, seen from `view`.
  - `team_group(history, team_id, pick, chance, before, since, *, n=TEAM_MATCHES) -> list[dict]` and `league_group(history, league, pick, chance, before, since, *, n=LEAGUE_MATCHES) -> list[dict]`. Each returned row adds `venue` (team groups) and `chance`. Rows are the closest by `logit_distance`, ties to the newer match, newest first.
  - `upper_tail(chances, won) -> float` (`P(X ≥ won)`) and `lower_tail(chances, won) -> float` (`P(X ≤ won)`): exact Poisson-binomial by dynamic programming.
  - `state(chances, won, *, alpha=ALPHA) -> str`: `"agrees"`, `"leans_against"` or `"in_line"`.
  - `verdict(states: Sequence[str]) -> str`: the spec's sentences.
  - `combined(groups, *, alpha=ALPHA) -> dict`: `{won, of, expected, z, state}` over the union of matches (keyed by date and both team ids), each counted once.
  - `build_v2(block, fixture, *, history, team_ids, figures, alpha=ALPHA) -> dict`: the same shape as `pick_evidence.build` (`{"story", "evidence", "picks"}`), with the payload of spec 5.6.

- [ ] **Step 1: Write the failing tests**

```python
def test_tails_and_state_for_twelve_at_seventy():
    p = [0.7] * 12
    assert upper_tail(p, 12) == pytest.approx(0.7 ** 12)
    assert upper_tail(p, 11) == pytest.approx(0.0850, abs=1e-4)
    assert state(p, 11) == "agrees" and state(p, 10) == "in_line"           # P(X>=10)=0.2528
    assert state(p, 11, alpha=0.05) == "in_line" and state(p, 12, alpha=0.05) == "agrees"
    assert state(p, 10, alpha=0.20) == "in_line"                             # 0.2528 > 0.20
    assert state(p, 5) == "leans_against" and state(p, 6) == "in_line"      # P(X<=5)=0.0386, P(X<=6)=0.1178

def test_verdict_middle_is_in_line_with_the_price():
    assert verdict(["in_line", "in_line", "in_line"]) == "In line with the price."
    assert verdict(["agrees", "agrees", "in_line"]) == "Two of the three groups agree."
    assert verdict(["agrees", "leans_against", "in_line"]) == "The groups are split."
    assert verdict(["agrees", "agrees"]) == "Both groups agree."
    assert verdict(["agrees", "in_line", "in_line"]) == "Only one group clearly agrees."

def test_team_group_picks_closest_chance_not_win_odds(history_fixture):
    rows = team_group(history_fixture, 10, OVER_25, 0.55, "2026-12-16", "2024-08-01")
    every = sorted((logit_distance(past_chance(OVER_25, r, "home"), 0.55), r["date"]) for r in team_rows(10))
    assert len(rows) == 12 and {r["date"] for r in rows} == {d for _, d in every[:12]}
    assert [r["date"] for r in rows] == sorted((r["date"] for r in rows), reverse=True)  # newest first

def test_team_group_uses_stand_in_roles():  # Review Focus 1
    pick = {"market": "spreads", "side": "home", "line": -1.5}
    row = {**ROW, "home_id": 99, "away_id": 20, "home_mean": 0.8, "away_mean": 2.0}  # team 20 away
    assert past_chance(pick, {**row, "venue": "A"}, "home") == pytest.approx(goal_chance(pick, 2.0, 0.8))

def test_corners_group_skips_matches_without_the_line():  # Review Focus 2
    pick = {"market": "corners", "side": "over", "line": 8.5}
    assert past_chance(pick, {**ROW, "corners_over": {9.5: 0.5}}, "league") is None

def test_groups_exclude_tonight_and_later(history_fixture):  # Review Focus 4
    rows = league_group(history_fixture, "EPL", OVER_25, 0.55, "2026-12-16", "2024-08-01")
    assert all(r["date"] < "2026-12-16" for r in rows)

def test_window_start():
    assert window_start("2026-12-16") == "2024-08-01" and window_start("2027-08-01") == "2025-08-01"

def test_combined_counts_shared_matches_once(): ...  # a head-to-head match in both team groups counts once

def test_build_v2_payload_shape(card_fixture, history_fixture):
    out = build_v2(card_fixture["block"], card_fixture["fixture"], history=history_fixture, team_ids=(10, 20),
                   figures={})
    assert out["evidence"] == {"version": "pick-evidence.v2", "since": "2024-08-01", "competition": "EPL",
                               "alpha": 0.10}
    g = out["picks"][0]["groups"][0]
    assert set(g) == {"key", "team", "won", "of", "expected", "state", "chance_from", "chance_to", "means", "matches"}
    assert set(g["matches"][0]) >= {"date", "home", "away", "chance", "won", "venue"}
    assert set(out["picks"][0]["combined"]) == {"won", "of", "expected", "z", "state"}

def test_build_v2_outside_domestic_or_one_group_gives_no_evidence(card_fixture, history_fixture): ...
```

`history_fixture` and `card_fixture` live in the test file: about 60 synthetic EPL rows with known means for two teams (ids 10 and 20), and one card with an over 2.5, a home −1.5 and an over 8.5 corners pick. `team_rows(id)` is a test helper giving
that team's fixture rows with `venue` set. Write the elided tests (`...`) with concrete rows and exact counts.

- [ ] **Step 2: Run the tests and check they fail**

Run: `.venv/bin/python -m pytest Scripts/tests/data_platform/test_priced_groups.py -q`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `Scripts/data_platform/priced_groups.py`.**
  - `build_v2` reuses `pick_evidence.story`, `means` and `detail`. It passes `detail` the pick's own groups in the `{"key", "rows"}` shape that `pick_evidence._first_sentence` reads.
  - A pick with fewer than 2 groups at their minimums gets no entry, while the card's other picks still do.
  - `evidence` is None outside `DOMESTIC`, without team ids, or when no pick has groups.

- [ ] **Step 4: Run the tests and check they pass**

Run: `.venv/bin/python -m pytest Scripts/tests/data_platform/test_priced_groups.py Scripts/tests/data_platform/test_pick_evidence.py -q`
Expected: all pass (today's v1 tests unchanged)

- [ ] **Step 5: Commit** (pattern as task 1): `Done priced-groups task 2: groups chosen by the pick's own price, judged against it, v2 payload (<n> tests, D156)`

### Task 3: History file — football-data seasons, and the CLI

**Files:**
- Create: `Scripts/data_platform/services/priced_history_store.py`
- Modify: `Scripts/data_platform/cli.py` (a `priced-history` subcommand beside `home-wins`, documented in the module docstring)
- Test: `Scripts/tests/data_platform/test_priced_history_store.py`

**Interfaces:**
- Consumes: task 1's `fit_targets`, `fit` and `MAX_FIT_ERROR`; `pick_evidence.DOMESTIC`.
- Produces:
  - `DEFAULT_PATH = ROOT / "Index/priced_history.sqlite3"` and `SCHEMA = "priced-history.v1"`.
  - Tables:
    - `meta(key, value)`: `schema`, `football_data_sha256`, `devig_method`, `built_at`, `fresh_built_at`;
    - `matches(source, match_key, date, season, competition, home_id, away_id, home, away, home_goals, away_goals, corners, home_mean, away_mean, fit_error)`, with `source` set to `football_data` or `platform`;
    - `corners_over(match_key, line, chance)`.
  - `football_data_rows(path) -> Iterator[dict]`: every match with both team ids and goals, its average prices (BetBrain average for seasons up to 2018, Market average from 2019, `closing = 0`), fitted with task 1's `fit`. Unfitted matches have `home_mean` None.
  - `build(path=DEFAULT_PATH, *, football_data=FOOTBALL_DATA, fresh_rows: Iterable[dict] = ()) -> dict`: writes to `path.with_suffix(".tmp")`, then `os.replace`. Football-data rows are copied from the existing file when its `football_data_sha256` matches. Returns counts `{football_data, fitted, left_out, platform, corners_lines}`.
  - `read(path=DEFAULT_PATH) -> list[dict]`: task 2's history rows. Returns `[]` if the file is missing or `meta.schema != SCHEMA`.
  - CLI: `python -m Scripts.data_platform priced-history [--out PATH] [--football-data-only]`. It prints the counts and exits 0, or 1 on failure (the refresh treats 1 as a warning).

- [ ] **Step 1: Write the failing tests** against a tiny football-data sqlite built in `tmp_path` with the real schema (`matches`, `odds`):
  - `test_football_data_rows_fit_and_left_out`: one clean match fits (means > 0, error ≤ 0.005), and one with no 1X2 has `home_mean` None.
  - `test_bookmaker_by_season`: a 2018 match reads BetBrain average, and a 2019 match reads Market average.
  - `test_build_is_atomic_and_reuses_football_data_part`: a second build with the same sha does not refit (monkeypatch `fit` to raise), and no `.tmp` file is left.
  - `test_read_ignores_unknown_schema` (Review Focus 3): `read` returns `[]` when `meta.schema` is `"other"`.
  - `test_cli_priced_history_prints_counts` (via `cli.main([...])`).
- [ ] **Step 2: Run and check they fail.** Run: `.venv/bin/python -m pytest Scripts/tests/data_platform/test_priced_history_store.py -q`. Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3: Implement** the store and the CLI.
- [ ] **Step 4: Run and check they pass.** Expected: 5 passed.
- [ ] **Step 5: Build the real file on the Mac.**
  - Run: `PYTHONPATH=. .venv/bin/python -m Scripts.data_platform priced-history --football-data-only --out "$SCRATCH/priced_history.sqlite3"`
  - Expected: about 44,456 football-data matches, with about 3 minutes of fitting. Write `left_out` into the progress row. If over 5% are left out, look at the error distribution and record a ruling on `MAX_FIT_ERROR`.
- [ ] **Step 6: Commit:** `Done priced-groups task 3: the past-prices file for 14 seasons of football-data, with the priced-history command (<n> tests, D156)`

### Task 4: The study on goal bets (tuning, then locked)

**Files:**
- Create: `Scripts/ops/priced_groups_study.py`
- Test: `Scripts/tests/test_priced_groups_study.py`

**Interfaces:**
- Consumes: task 2 (`team_group`, `league_group`, `past_chance`, `state`, `combined`, `window_start`); task 3 (`read`).
- Produces:
  - `BETS`: result (home, draw, away), goals over/under 1.5, 2.5 and 3.5, btts yes/no, and spreads home/away at −1.5, −0.5, +0.5 and +1.5. Only bets with a chance from 0.50 to 0.77 are kept.
  - `BLOCKS = {"tuning": range(2013, 2023), "locked": range(2023, 2026), "fresh": range(2026, 2027)}`.
  - `rows_for(history, season_block) -> Iterator[dict]`: one row per (match, bet), with every group state, the combined state, the chance and whether the bet won. Groups are built from earlier matches only, with the card's exact rules.
  - `summarise(rows, *, alpha) -> dict`: per state, per row key and combined: `n`, mean chance, hit rate, hit minus chance, and a 95% bootstrap interval over matchdays (1,000 resamples, seed 0).
  - `choose_alpha(tuning_rows) -> float`: from (0.05, 0.10, 0.20), the alpha with the largest "agrees" hit-minus-chance lower bound, provided "agrees" covers at least 5% of bets. Ties go to 0.10.
  - CLI:
    - `python -m Scripts.ops.priced_groups_study run --block tuning|locked|fresh --history PATH --out Research/priced-groups-<date>`;
    - `--alpha` is required for `locked` and `fresh`;
    - a `locked` run refuses if `Research/priced-groups-*/locked-<version>.json` already exists for this `priced_groups.VERSION` and alpha.

- [ ] **Step 1: Write the failing tests** on synthetic history where outcomes are drawn from the stated chances:
  - `test_calibrated_history_agrees_bucket_near_zero`: the "agrees" interval contains 0.
  - `test_planted_edge_is_found`: one team's overs come in 15 points above their chance, and that team's "agrees" bucket shows a positive lower bound.
  - `test_no_future_matches_in_groups`.
  - `test_choose_alpha_prefers_point_ten_on_ties`.
  - `test_locked_run_refuses_second_time`.
- [ ] **Step 2: Run and check they fail.** Run: `.venv/bin/python -m pytest Scripts/tests/test_priced_groups_study.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the study.
- [ ] **Step 4: Run and check they pass.** Expected: 5 passed.
- [ ] **Step 5: Tuning run.**
  - Run: `PYTHONPATH=. .venv/bin/python -m Scripts.ops.priced_groups_study run --block tuning --history "$SCRATCH/priced_history.sqlite3" --out Research/priced-groups-2026-12-XX`
  - Expected: a report with the chosen alpha. Set `priced_groups.ALPHA` to it. If it is not 0.10, update the test values and add a ledger ruling.
- [ ] **Step 6: Locked run, once.** Run the same command with `--block locked --alpha <chosen>`. Write the result, pass or fail, into the progress row and the tracker in plain words. Do not change any rule after this run for this version.
- [ ] **Step 7: Commit:** `Done priced-groups task 4: the groups study, alpha <a> from tuning seasons, locked run <passed|failed> (<n> tests, D156)`. Then tell the owner the result in one short message through this session, before task 6's switch is offered.

### Task 5: History file — this season, corners, and the refresh stage

**Files:**
- Modify: `Scripts/data_platform/repositories/pick_evidence.py` (adds `final_payloads`)
- Modify: `Scripts/data_platform/services/fixture_prices.py` (adds `Archive.last_books_before`)
- Modify: `Scripts/data_platform/services/priced_history_store.py` (adds `platform_rows`)
- Modify: `Scripts/data_platform/season_refresh.py` (adds the stage)
- Test: `test_pick_evidence_repository.py`, `test_priced_history_store.py`, `Scripts/tests/test_season_refresh.py` (extended)

**Interfaces:**
- Consumes: `PickEvidenceRepository.finished(...)` (exists); `odds_provider._transform_apifootball_odds(api_bookmakers, home, away)`; `core.odds_extraction.extract_moneyline_odds`, `extract_total_line_options(event, "goals")` and `extract_spread_line_options`; `market_goal_model.solve(...)`; task 1's `corners_over_chance`.
- Produces:
  - `PickEvidenceRepository.final_payloads(event_ids) -> dict[str, dict]`: the latest `final_prematch` snapshot's raw payload per event, read in batches of `BATCH`.
  - `Archive.last_books_before(event_id: int, kickoff: str) -> list[dict]`: `book_prices` dicts from the last archived update at or before kickoff, or `[]`.
  - `platform_rows(*, repository, archive, after_season: int) -> list[dict]`: this season's finished domestic matches with goals, corners, an M1 fit from the final snapshot (fit error over 0.005 → `home_mean` None) and corners chances for every line with at least `MIN_BOOKS` books. All `repository` calls run inside one `read_gate()`; the archive is a separate file and needs no gate.
  - The CLI without `--football-data-only` also builds this part.
  - The stage `RefreshStage(name="priced_history_file", command=(py, "-m", "Scripts.data_platform", "priced-history"), accepted_exit_codes=(0, 1))` is added before `platform_health` while `SPIX_PICK_EVIDENCE` is `on` or `priced`, so the file is ready before the owner flips to `priced`. It writes only its own file.

- [ ] **Step 1: Write the failing tests:**
  - `test_final_payloads_latest_per_event` (in-memory SQLAlchemy, as the existing repository tests do);
  - `test_last_books_before_ignores_updates_after_kickoff` (tiny archive in `tmp_path`, with the real schema and gzip bodies);
  - `test_platform_rows_fit_from_snapshot_and_corners_lines`;
  - `test_platform_rows_read_inside_gate` (a gate that records entry, and repository calls fail outside it);
  - `test_refresh_plan_adds_priced_history_stage_when_evidence_on` (monkeypatched env: `on` and `priced` add it, while empty does not).
- [ ] **Step 2: Run and check they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and check they pass.** Then run the whole suite.
- [ ] **Step 5: Build on the Mac's copies** (stale to 7 Dec, which is fine for a check). Run: `PYTHONPATH=. .venv/bin/python -m Scripts.data_platform priced-history --out "$SCRATCH/priced_history.sqlite3"`. Expected: platform matches from July 2026 onward, and corners lines only from 6 Oct.
- [ ] **Step 6: Commit:** `Done priced-groups task 5: this season and corners in the past-prices file, daily refresh stage while the evidence is on (<n> tests, D156)`

### Task 6: The website — `SPIX_PICK_EVIDENCE=priced`

**Files:**
- Modify: `Scripts/data_platform/services/pick_evidence_service.py`
- Modify: `Scripts/web_app/routers/match_reads.py:263-264`
- Test: `test_pick_evidence_service.py`, `test_pick_evidence_api.py` (extended)

**Interfaces:**
- Consumes: task 2's `build_v2`; task 3's `read` and `DEFAULT_PATH`.
- Produces:
  - `mode() -> str`: `"priced"`, `"on"` or `"off"` from `SPIX_PICK_EVIDENCE`. `enabled()` stays and means `mode() != "off"`.
  - `PricedHistory(path=DEFAULT_PATH, *, keep=KEEP)`: reloads the file when its modification time has changed, checked at most once per `keep`. It keeps the last good rows if a reload fails, and does no database reads. `subset(league, team_ids)` behaves like `History.subset`. Team ids come from the existing `History.teams` (gated, cached).
  - `PricedPickEvidence.attach(card, canonical_results, *, now)`: same contract as `PickEvidence.attach`, through `build_v2`.
  - The router calls `_get_pick_evidence()` for `on`, and a new `_get_priced_pick_evidence()` for `priced`.

- [ ] **Step 1: Write the failing tests:**
  - `test_mode_values` (`priced`, `on`, empty and junk → off);
  - `test_priced_mode_attaches_v2` (a file built with task 3's `build` in `tmp_path`, plus a real-shaped card);
  - `test_priced_mode_without_file_keeps_card` (Review Focus 3: no file → card unchanged, no exception, `story` still added);
  - `test_priced_history_reloads_on_mtime_change`;
  - `test_api_card_carries_v2_when_priced` (extends `test_pick_evidence_api.py`).
- [ ] **Step 2: Run and check they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and check they pass.** Then run the whole suite and the golden check with the switches written inline. Expected: suite green; golden "no changes across 54 fixtures".
- [ ] **Step 5: Look at it on 8200** with `SPIX_PICK_EVIDENCE=priced` set inline on the command line, never in `.env`, and the scratch history file. Check one domestic card's JSON by hand: groups differ per pick, `expected` is about Σ chance, and the verdict matches the states.
- [ ] **Step 6: Commit:** `Done priced-groups task 6: SPIX_PICK_EVIDENCE=priced puts Priced like this on the cards, off by default (<n> tests, D156)`

### Task 7: Real cards for the mockup, the fresh-season check, handover

**Files:**
- Modify: `Scripts/ops/priced_groups_study.py` (adds the `cards` subcommand)
- Modify: `docs/superpowers/plans/2026-12-16-priced-like-this.md`, `docs/rework-tracker.md`
- Test: `Scripts/tests/test_priced_groups_study.py` (extended)

**Interfaces:**
- Consumes: tasks 2, 3 and 6.
- Produces: `python -m Scripts.ops.priced_groups_study cards --events <id,id,...> --history PATH --out Research/priced-groups-cards-<date>`. It reads each event's saved card through the same read path the website uses, inside `data_access()`, and writes one JSON per card containing today's v1 evidence and the v2 evidence side by side.

- [ ] **Step 1: Write the failing test** `test_cards_writes_v1_and_v2_side_by_side` (injected reader, two cards).
- [ ] **Step 2: Run and check it fails.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and check it passes.**
- [ ] **Step 5: Write the real cards.**
  - Use about 6 real domestic matches from the Mac's copy: Brentford v Newcastle and Brighton v Brentford (8 Nov, the D84 preview card) plus four with corners, handicap and result picks.
  - Run the fresh-season block of the study with the locked alpha and write its result beside the locked one.
- [ ] **Step 6: Commit:** `Done priced-groups task 7: real cards for the Priced like this mockup, fresh-season check <same way|not> (<n> tests, D156)`
- [ ] **Step 7: Hand over.**
  - Tell the owner in one short message: the study results (locked and fresh), and where the real cards are.
  - Tell the orchestrator that the branch is ready to merge (no migration, no `.env` line yet, no restart needed while the switch is off).
  - The frontend's mockup and display are their own work, built from `pick-evidence.v2` (spec 5.6), after the owner has seen the study.
  - The switch flip waits for the owner, after the frontend ships.
