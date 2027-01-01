# Engine rework tracker

The single source of truth for the rework's **current** plan, status, decisions and
deviations. The Engine Rework report (claude.ai artifact BHP6rm7e4Xf5a29KGoCiUe) is the
original design; where this file differs, **this file wins**. Update it in the same
commit as the work it describes; the report is refreshed from it at milestones.

Last updated: 2026-11-24 (best bets on the match cards behind SPIX_BEST_BETS, D129; the bet-building assistant chosen, D128). Earlier: 2026-11-16 (research endpoints for the Research Area overhaul, plan, D110). Earlier: 2026-11-15 (a late daily refresh waits for match time, D109; why cards were missing at kickoff, D108; the game-read engine's design approved and its plan for phases 0–1, A4 closed as a stage of its own, D77). Earlier: 2026-11-04 (A5.4 cards merged behind its switch, live Tue 10 Nov, D58, D62; match events live with a backfill from 20 Sep, D64; recommendation layer live with `SPIX_RECOMMENDATIONS=on`, D68; owner dashboard, D67)

## Status

| Step | Status | Commits |
|---|---|---|
| A0 Safety net | Done 15 Oct | 02fa536, f7459f0, c1e9b42 |
| A1 Measurement | **Done 20 Oct** (step 4 closed: equal weights kept, true close live, D39, D40) | see below |
| A2 Canonical features | A2a live since 17 Oct 16:28 (`DOCUMENT_STORE=sqlite`; D11); A2b after A6 (D13) | 7af457b |
| A3 Market anchor and honest uncertainty | Started 16 Oct under D16 (research and shadow only) | see A3 table |
| A4 Calibration | A4.1 dataset done 16 Oct (25,527 graded candidates, 160 fixtures; grading matches settlement on all 1,918 overlapping picks). A4.2 method study done 16 Oct: no calibrator adopted yet (D28), rerun weekly; live as A3.7 stage 5, not before Tue 10 Nov (D29). **Closed as a stage of its own 15 Nov (owner, D77)**: no calibrator passed in corners or cards, and the markets where one helped are priced from the market; the weekly reruns stop once the game-read bench runs | 197dc73; see D28 |
| A5 Selection policy | Research started 16 Oct (D30): A5.1 done (Spix's disagreement with the market is almost all error); A5.2 done (pricing against the market wins, D31); A5.3 part 1 done 20 Oct (half the best prices were not on offer at the read, D39); price confirmation built 23 Oct, off until stage 4 (D42); exchange commission dropped, the feed has no exchange prices (D43); confidence labels built 23 Oct behind `SPIX_CONFIDENCE_LABELS`, all low until a spread cut-off passes (D44); stage 4 replay with confirmation 24 Oct (Findings); the goal-market selection rule ships with stage 4 (D33), the rest at stage 6, earliest Tue 17 Nov | see D30, D31, D33 |
| A6–A8, Part B | A6 is now the game-read engine (D77): design approved 15 Nov, plan for phases 0–1 (`docs/superpowers/plans/2026-11-15-game-read-bench-and-ratings.md`); code started 15 Nov. Phases 0–1 (tasks 1–13) merged 16 Nov: the bench, four rating models and their average, and the one locked run (1f665d6): every model fails every score on both blocks; no pick changes. Task 14 (ClubElo) dropped by the owner. Phase 2 (9 tasks) merged 17 Nov: six versions add a little to the market on the result in the locked seasons; none passes Most likely or Value, so phase 4 has nothing to start with; no pick changes. Owner, 17 Nov: yes to a market-only sharpening check (a new version with its own locked run) to tell Spix's read from the market's favourite-longshot lean. Done 17 Nov (tasks 10–11): the market alone gives 62–79% of the gain; Spix's share is small and unproven. A6 prep done 24 Oct (penaltyblog checked, not used: ratings fitted in-house, Findings). A7, A8 and Part B not started | 43b4431 |
| Market expansion (D25) | Planned after A5 | see D25 |

### A1 (order changed 15 Oct, see D6)

| # | Task | Status | Commit |
|---|---|---|---|
| 1 | Handicap grading fix | Done | dfb7f93 |
| 2 | Closing prices from API-Football's final pre-kickoff snapshot | Done | aa2f2ee |
| 3 | Market reference price at publication | Done | 1854f23 |
| 4 | Bookmaker weights for the reference price | Done 20 Oct: no weights, the median stays (owner, D40; accuracy is flat, D15); freshness handled by the true close (D18, D39) and price confirmation (D40) | 405e9c9 |
| 5 | Weekly scorecard | Done (Mondays 08:00) | d1ae597 |
| 6 | Market baseline in the research protocol | Done | see D9 |

A1 gate (report): >90% of finished picks settled and with a closing price ✓ (95.9% closing,
handicap regrade finishing 15 Oct night); first scorecard ✓; first reference weights with
Pinnacle's freshness measured ✓ (20 Oct: freshness D15 and D39, true close live; the owner kept equal weights, D40).

### A3 (started 16 Oct, ahead of A1 step 4 and the A2a switch; rules in D16)

| # | Task | Status | Live? |
|---|---|---|---|
| 3.1 | Margin-removal method: proportional vs additive vs power vs Shin on football-data closing history | Done: power (D17) | No: option `method="power"`, default unchanged until A1's gate |
| 3.2 | M1 market goal expectations per team (handicap + totals) | Done: research (D19) | No: `market_goals.solve`; used by 3.3 and A8 |
| 3.3 | Fitted blend `logit p = a + b·logit p_market + c·logit p_spix` per market | Done: research; gate not passed with the 2023 engine (D20) | No: at go-live, c = 0 for 1X2/O/U 2.5 **until A6** (D21) |
| 3.4 | Gamma-distributed team rates replacing n/(n+8) and the variance floors | Done: research; not adopted (D22) | No: the simpler 3.5 wins |
| 3.5 | Phase 4 dispersions (corners 0.025, SoT 0.01) replace the variance floors, behind a switch | Done: built (D23), all competitions and stages | No: `SPIX_COUNT_DISPERSION=fixed` at go-live |
| 3.6 | Dixon–Coles rho per league | Done: research; not adopted, rho stays −0.10 (D24) | No change |
| 3.7 | Go-live package, staged (D26): build by Mon 19 Oct; stage 1 dispersions Tue 20; stage 2 power margin removal in selection Fri 23; stage 3 market anchor (strict scope) Tue 27; confirm at the Mon 2 Nov scorecard; stage 4 market anchor for all goal markets via M1, earliest Tue 3 Nov (D29); stage 5 A4 calibrators, earliest Tue 10 Nov | **Stage 1 live 20 Oct 11:44 UTC** (`SPIX_COUNT_DISPERSION=fixed` saved in `.env`; the first read after it, 12:09 UTC, records `fixed`; the golden preview on today's code is unchanged: corners 33 → 38, 5 added, 10 moved). **Stage 2 live 23 Oct 07:52 UTC** (`SPIX_DEVIG_METHOD=power` saved in `.env`; reads waited for the refresh rerun: all 90 reads of 08:26–08:32 UTC and the 230 picks they recorded carry `power` and `fixed`; 88 of their 90 totals results have the quoting bookmaker's power fair price exactly, none the proportional one; the other 2 are long shots whose opposite price is below the odds floor, so the raw price is used, as before). **Stage 3 live 28 Oct** (`SPIX_MARKET_ANCHOR=strict` saved in `.env` 01:07 local, owner; website restarted 01:17; the first reads came after the refresh rerun reopened the gate at 23:44 UTC 27 Oct: all 50 of 23:52–23:58 UTC record `fixed`, `power`, `strict`; see Findings). Package build started 17 Oct: switch record done (`core/engine_switches.py`); stage 2 switch built (`SPIX_DEVIG_METHOD=power`); stage 3 switch built (`SPIX_MARKET_ANCHOR=strict`); stage 4 built (`SPIX_MARKET_ANCHOR=goals`); `golden_snapshots preview` summarises a stage's pick changes | Staged, one change at a time |

## Open items with a destination

Things found along the way that must not be lost. Each names where it gets done.

| Item | Goes to | Why deferred |
|---|---|---|
| Settlement for player picks (participant) and period backfill | Part B | No current pick needs it (0 affected) |
| Unit-bet slip link to the legacy `predictions.db` | A7 | Lives in the Discord legacy tracker A7 replaces |
| Phase 6 shadow controller (`com.bettingrag.phase6-shadow`, hourly, runs `Research/phase6-shadow-logo-2026-10-07/controller.py`): fails on every run since A0 changed a file it fingerprints (`alembic/env.py`, 02fa536, 15 Oct): "Operational prediction input changed; review a new release"; the last 148 runs failed, so its diagnostic window (to 20 Oct) lost its last days. Owner: retire it, or move it into `Scripts/` and re-release | Owner, now | Its window ended 20 Oct |
| Done: tag `pre-rework` is on GitHub at cf00af8 (checked 21 Oct with `git ls-remote`) | Done | |
| Keep the Mac awake for scheduled jobs: the daily refresh runs under `caffeinate -i -s` since 17 Oct (it cannot idle-sleep mid-run); still open, a daily scheduled wake before 07:15 (`sudo pmset repeat wakeorpoweron MTWRFSU 07:05:00`), mains power, or a server. On 17 Oct the Mac slept on battery until ~11:48, waking for 2–3 s every ~17 min: the 07:15 refresh ran only in those slices and finished at 12:25 (stage times normal). While asleep the Match Read worker, measurement worker and odds archive do not run either, which matters for this weekend's near-kickoff captures (A1 step 4 freshness rerun, Mon 19 Oct). Again on 20 Oct: on battery, no daily wake scheduled (`pmset -g sched`), the Mac slept 07:00–11:00 with brief wakes and the refresh took 4 h 35 min (04:21–08:56 UTC; 19 Oct: 1 h 3 min). 21 Oct: 6 h 43 min (04:17–11:00 UTC), still no daily wake scheduled. 26 and 27 Oct: the refresh failed on a sleeping Mac both mornings and nothing reran it, so the gate stayed shut 8 h 22 min and 18 h 27 min (no Match Reads, no measurement) until rerun by hand; since 28 Oct the job retries hourly (`--if-due`, see Findings). 15 Nov: still no daily wake scheduled; from 5 Sep to 14 Nov, 123 cards went off the board because the worker did not run in the 2 hours before kickoff (D108) | Owner (wake, mains); Telegram alerts set up 28 Oct | Operational risk to every scheduled job |
| Cards hidden at kickoff by a late refresh (D108): the worker stands down while the daily refresh runs, and on a sleeping Mac the 07:15 refresh stretches into match hours (7 Nov until about 15:20 local; 8 Nov 16:15–18:41 local). 41 cards went off the board this way, 5 Sep–14 Nov, 12 of them in the week of 2–8 Nov. Options: hold a missed refresh until no domestic match kicks off in the next 2–3 hours, or keep the worker checking prices near kickoff during the refresh | Built 15 Nov (D109): a late refresh waits for match time; live when merged. A morning run stretched by a sleeping Mac still needs the daily wake | Changes the jobs, not the picks |
| Closed 20 Oct: no bookmaker weights; the median stays (owner, D40) | Done | Power margin removal still becomes the default at stage 2 (D17) |
| **Done 2 Nov.** Make power the default margin-removal method in measurement (`reference_price`, closing consensus, publication reference, scorecard). Owner, 20 Oct: keep proportional through stages 1–3 so every stage is judged on the same yardstick; switch at the Mon 2 Nov scorecard and recompute the history from the stored per-book prices | Built 28 Oct (`reference_price.MEASUREMENT_METHOD`, `refair`, scorecard `--method`; see Findings); switch Mon 2 Nov after the scorecard | Refit anything fitted on v1 |
| Closed 20 Oct: no weighted reference (D40); the scorecard adds the true close instead (D39) | Done | |
| Refresh the report artifact from this tracker | Now due (A1 done 20 Oct) | |
| Done 23 Oct (D42): the 22 Oct probe met no error up to its end at 23:11 UTC (6.4 h after Juventus v Rennes's kickoff, 4.2 h after Bournemouth v Milan's); OddsPapi rewrites a match's history about 2 h after kickoff (adding in-play markets); `DUE_AFTER` 2 h and `SETTLED` 6 h stay; the 21 Oct evening cause is not reproduced (errors are retried since D41) | Done | |
| Done 23 Oct (D42): OddsPapi's "No historical odds found" answers stayed so. Two of 22 Oct's (William Hill on Celtic v Celta, one Betfair outcome on Juventus v Rennes) were re-asked every 30 minutes until the Mac slept at 23:51 UTC, then once at 07:19 UTC 23 Oct: still 404 at 12.3 h and 14.6 h after kickoff. `SETTLED` (6 h) stays | Done | |
| Done 28 Oct: no, the rewrite keeps every pre-kickoff price (56 fixtures compared, see Findings). Was: Does OddsPapi's post-match rewrite drop soft bookmakers' pre-kickoff lines? 27 minutes before Juventus v Rennes kicked off (22 Oct), Betano's history had 227 markets; after the rewrite 214 have pre-kickoff prices (1xBet 366 → 347, Bet365 230 → 227; Pinnacle unchanged, 106). Save a weekend match's history at kickoff and compare it with the rewritten one (D42). **Capture running since 23 Oct 07:39 UTC** (`ops/history_rewrite_check.py capture`, `Research/history-rewrite-2026-10-24/`): 73 fixtures of 23–25 Oct (top five, Championship, Primeira Liga, Süper Lig), each saved 2–100 min after kickoff and 3–12 h after; Pinnacle, Betano, 1xBet, Bet365 (ES), Marathonbet, William Hill; free histories, 3 fixture lists bought (the true close reuses them); the Mac must be awake (mains, lid open). Then `compare` | Mon 26 Oct | Own-bookmaker closes (`same_book`) come from the rewritten history |
| Delete `Index/chroma` (about 18 GB) and the Chroma write code | A7 | The daily embedding stopped on 9 Nov by the owner's call (D81, `refresh-season --embed` brings it back). Whale chat and `rag_cli_v2` would still search the old index by meaning until A7 retires them |
| A6c LightGBM market-error challenger (D14) | After A6's base model passes | Must beat fitted A6 vs the market baseline |
| Rerun the blend study (`Scripts/ops/blend_study.py`) on A6's forecasts: does Spix earn c > 0? | A6 gate | D20 |
| **Temporary (D21):** 1X2 and O/U 2.5 publish the market's probability (power) with c = 0 **only until A6**; rerun the blend study on A6's forecasts and refit c if Spix earns it | A3.7 go-live, then A6 gate | Not permanent: revisit at A6 |
| OddsPapi true close: built 20 Oct (`services/true_close.py`, `ops/true_close.py`; Pinnacle plus the pick's own bookmaker; API-Football's snapshot kept as fallback, D18, D39); first capture run 20 Oct. Job `com.bettingrag.true-close` installed 20 Oct (owner); hourly at half past since 21 Oct (the 10:30 run met the 6 h 43 min refresh and deferred); the scorecard shows value at the true close and true price CLV; repaired 22 Oct (D41): an OddsPapi error is retried next hour instead of being recorded as "no price", Betfair is requested alone per outcome, names with Turkish letters or short forms match, the settled kickoff is used, `--recapture` replaces named fixtures' records | Live | About 13 billable requests a week (one fixture list per competition and week) |
| Done 20 Oct: OddsPapi's quota resets on the 1st of each month (docs, Requests & Quota); `/v4/account` reports the count (52 of 250 used by 20 Oct) | Done | |
| Quote age near kickoff in selection (API-Football prices ~2 h old in the last 3 h, D15) | A5.3 (D30) | Apparent edge may be a price no longer offered |
| Retire `ml_edge.py` and `Index/elo_ratings.json` | A7 | Replaced by A6 |
| Evidence-aware variance (`uncertainty.py`, D22) for fitted ratings' uncertainty | A6 | Not needed with today's means |
| Go-live of stage 1: set `SPIX_COUNT_DISPERSION=fixed`. Review pack ready (17 Oct). Golden preview (`Research/stage1-preview-2026-10-17/`): corner picks 33 → 38 (5 added, 10 moved, none removed; the earlier '59' counted probability changes, not picks); picks move to safer lines at shorter prices. Live replay of the corners selector on the audited reads (`ops/stage1_replay.py`, `Research/stage1-replay-2026-10-17/`): floors 162 picks, said 72.2%, won 62.8%, market 64.4%, value at the close −2.5% (−3.3 to −1.6); fixed 177 picks, said 76.8%, won 67.3%, market 67.9%, value at the close −2.1% (−2.9 to −1.2). Same overstatement (~9.5 pts) and no worse at the close, so no reason to hold; both versions lose value on corners (selection, A5) | Live 20 Oct 11:44 UTC (first read with it 12:09 UTC) | Confirm on the live scorecard (split by engine switches) |
| Scorecard splits picks by rollout stage: done 17 Oct (`scorecard.engine_stage`, section "By engine switches"; groups by the prediction-changing switches, so `DOCUMENT_STORE` does not split; picks before 17 Oct count as defaults) | Done | Read it at each stage's scorecard check |
| Done 21 Oct: the test suite pins the prediction switches to their defaults (`Scripts/tests/conftest.py`): with stage 1 in `.env`, two golden tests had started failing; 2,444 pass with no switch forced | Done | Tests stay independent of what is live |
| Done 20 Oct: `golden_snapshots preview --baseline SWITCH=VALUE` replays each fixture under the baseline settings and the candidate's, so a stage is previewed on top of the stages already live; regression `check` still runs with the switches forced off | Done | Use it for stages 3 and 4 too |
| Done 20 Oct 15:39 local: website restarted (owner); `/api/health`, `/`, `/app`, `/api/leagues`, `/api/track-record` answer 200, no errors in its log | Done | |
| Go-live of stage 2: set `SPIX_DEVIG_METHOD=power` (built 17 Oct, off). Golden preview with stage 1 off: no pick added or removed; 4 of 54 fixtures move a pick to a better-priced quote (3 corners, 1 goals; one corners line 9.25 → 9.5), one Asian handicap label medium → low; the fair probability shown changes on 293 results. Preview on top of stage 1 done 20 Oct (`Research/stage2-preview-2026-10-20/`): no pick added or removed, 1 corners pick moved (over 9.25 @ 1.36 → over 9.5 @ 1.50), 3 price only; the fair probability shown changes on 309 of 378 results (median 1.07 pts, largest 5.45 on short-priced favourites); 1 handicap label medium → low. Ready to go live: add `SPIX_DEVIG_METHOD=power` to `.env` | Live 23 Oct 07:52 UTC (`.env` saved; first reads with it 08:26 UTC, after the refresh rerun) | Selection's four margin-removal sites (totals, handicap, BTTS, 1X2) use `data_platform/devig.power` when on |
| Go-live of stage 3: set `SPIX_MARKET_ANCHOR=strict` (built 17 Oct, off). 1X2 and goals O/U 2.5 take the market's consensus (median across books of each book's fair price, with selection's margin removal, so it assumes stage 2 is live; 1X2 rescaled to sum to one); Spix's own probability kept as `_spix_prob` / `spix_prob` and a `market_anchor` record in the result context. Golden preview, stage 3 alone: all 7 1X2 picks in the 54 fixtures become no-bets (at the market's number no price clears the 1X2 thresholds); the only O/U 2.5 pick of 38 goals picks moves to over 2.75, still priced on Spix's numbers (strict scope; stage 4 closes that). Preview on top of stages 1–2 done 23 Oct (`Research/stage3-preview-2026-10-23/`): the same picks change (7 1X2 picks become no-bets; Eredivisie 1552197 over 2.5 @ 1.38 → over 2.75 @ 1.39); BTTS, corners and handicap picks all kept; the O/U 2.5 probability moves in all 54 fixtures (median 5.15 pts, largest 25.64; Spix's over was above the market's in 8 of 54). **Gap closed 23 Oct:** the 1X2 numbers the surfaces showed came from `projection.components`, which keeps Spix's own (the A5.1 study reads it there); the market's are in `context.market_anchor.market`. Now `core/market_result.published_result_probabilities` and `probability_source` read the anchor record, and the Match Read metrics and briefing ("The market's consensus gives …", `source: market` in the facts), the website card's result balance, the web API (`probability_source` on the 1X2 prediction), the text renderer ("1X2 (market)", "Market probability") and the Discord cards ("📊 Market") show the market's numbers when anchored; nothing changes while the switch is off (golden check unchanged, 54 fixtures). **Stage 4 gap closed 24 Oct:** the BTTS yes probability, expected goals and goal difference the surfaces showed stayed Spix's under M1. The service now records M1's figures beside the fit (`market_anchor.goal_figures`, from `market_goal_model.figures`: each team's and the total expected goals, goal difference, BTTS yes), and `core/market_result.published_projection` reads them. They are shown by the Match Read metrics (goals and team-goal split with `source: market`; Spix's season and recent blends left out), the briefing ("The market's consensus projects …"; a total and a split from different sources are never joined), the website card's figures, the web API (`projection_source` and `probability_source` on the totals, BTTS and handicap predictions), the text renderer and the Discord cards ("Projected total (market)", "BTTS Yes (market)", "Goal difference (market)"). Golden fixtures under stage 4 (stages 1–2 on): all 162 goal-market results fitted and published M1's figures (e.g. EPL 1557431, goal difference Spix +0.09, market +0.81). **Found and fixed with it (also a stage 3 gap):** the pick explanation (website card and Discord hub) and the website's Match Read selection called every probability "model probability"; under the anchor they now say "market probability" (`stored_probability_source` on the stored result; the card carries `probability_source`). Nothing changes while the switches are off (golden check unchanged, 54 fixtures). The website labels the balance and figures only with the fair-price card (D36). **At go-live, restart the website** (`com.bettingrag.website`, running since 20 Oct): it builds each card per request with the code it loaded. Then re-record (D16 rule 4) | Live 28 Oct (a day late, owner; see Findings) | Other goal lines, Asian handicap and BTTS stay on Spix's probability until stage 4 (D29) |
| Go-live of stage 4 as a bundle (D33 (b), D35): `SPIX_MARKET_ANCHOR=full` and `SPIX_SELECTION_POLICY=market_value`, built 17 Oct and off; `SPIX_BOOKMAKER_SET=romania` stays off, so picks come from every bookmaker in the feed (D36, D45). The goal-market part (`SPIX_MARKET_ANCHOR=goals`, built 17 Oct, off; `core/market_goal_model.py`). M1 is solved per read from the read's own prices (A3.2 targets: 1X2, O/U 2.5, the main Asian handicap; median of each book's fair price) and prices every goal line, the Asian handicap and BTTS; 1X2 and O/U 2.5 keep stage 3's direct consensus; line scoring and the handicap goal-edge rule use M1's means; Spix's probabilities kept (`_spix_prob`) and the fit recorded in `market_anchor.goal_model`. Golden preview (stages 1–2 off), recommended picks before → after: goals 38 → 5 (34 removed, 4 moved, 1 added), Asian handicap 47 → 3, BTTS 12 → 0, 1X2 7 → 0, corners 33 unchanged. D29 gate passed 17 Oct (D34); ships together with A5.2's selection rule for these markets (D33 (b)) | A3.7 stage 4, earliest Tue 3 Nov | Gate (D29): M1 beats Spix's log loss per market on the audited lines |
| Rerun the D29 gate (`python -m Scripts.ops.m1_gate_study --out Research/m1-gate-<date>`) with the weeks since 17 Oct. Rerun 23 Oct (`Research/m1-gate-2026-10-23/`, 15,606 lines, 295 fixtures, M1 solved on every read): passes in every market again; M1 against Spix's log loss: goals other than 2.5 −12.0%, Asian handicap −10.7%, BTTS −8.9% (all intervals below zero); against the bookmakers' own price: goals −1.4% (−0.0121 to −0.0016), handicap −0.2% and BTTS 0.0% (both intervals include zero). Rerun 28 Oct (`Research/m1-gate-2026-10-28/`, 20,793 lines, 393 fixtures, M1 solved on every read): passes in every market again; against Spix: goals other than 2.5 −10.2%, Asian handicap −9.0%, BTTS −7.5% (all intervals below zero); against the bookmakers' own price: goals −1.4% (−0.0109 to −0.0024), handicap −0.2% and BTTS −0.1% (both include zero). Run once more before stage 4 | Before stage 4 goes live | Passed 17 Oct on one audited week (D34) |
| OddsPapi key: a one-off cache file of 16 Oct (`Index/oddspapi/v4_account.json`, git-ignored, never committed) kept the key that OddsPapi's account answer echoes; it was printed into a working session on 23 Oct and redacted in the file. Owner: issue a new key and replace `ODDSPAPI_API_KEY` in `.env` | Done 28 Oct: rotated by the owner (`.env` saved 13:59 local); one free `/v4/historical-odds` request answered 200 with the new key, billable count unchanged (66). Owner: revoke the old key if OddsPapi allows | The current client and `ops/true_close.py` do not store account answers |
| Done 23 Oct (D43): Betfair is not carried. OddsPapi has no Betfair sportsbook history open to our plan (`betfair-spb` 403 RESTRICTED_ACCESS; `betfair.es` / `betfair.it` 404 on Serie A, LaLiga and UEL matches, while a clone can have one: Betano RO 264 markets), so `oddspapi.BOOKS` no longer maps Betfair. Its picks keep Pinnacle's true close without an own close; price confirmation turns them down as not carried. 82 published picks in 43 fixtures had an own close from the exchange: recaptured 23 Oct 08:33 UTC from the cache (no billable request; `Research/betfair-recapture-2026-10-23/`): the 814 other picks of those fixtures unchanged; of 88 Betfair picks, Pinnacle's close unchanged on all, the exchange close gone on 82, and 12 now unavailable (Pinnacle has no price on their line); 70 final, 18 unavailable | Done | True close, price check and price confirmation of Betfair picks rely on it |
| Price confirmation before publishing (D40 (a)): **built 23 Oct (D42)**, `services/price_confirmation.py`, run by the Match Read dispatcher on stored reads between evaluation and compilation; acts only on reads made under `SPIX_SELECTION_POLICY=market_value`, so nothing changes before stage 4. **Owner chose 60 minutes (28 Oct, D45; `MAX_AGE`, was 30)**: on 670 replayed picks of 8–21 Oct it publishes 224 at 30 minutes, 264 at 60, 339 with no limit; a price confirmed from an older record was still there at the bookmaker's next check 83–86% of the time (fresh: 91%) On the stage 4 bundle's own picks (24 Oct replay, 2%): 18 / 22 / 32 published at all books and 4 / 6 / 9 Romanian at 30 / 60 minutes / no limit, of 159 and 40 before confirmation. Rerun 28 Oct with the histories downloaded (9–27 Oct, 1 pick without one): 49 / 58 / 71 at all books and 18 / 22 / 27 Romanian, of 225 and 61, still worth +1.6% / +1.7% / +2.8% and +2.6% / +1.8% / +1.9% at the close (Findings) | Done 28 Oct: 60 minutes (D45) | No limit publishes half again as many picks |
| Stage 4 bundle: A5.3 part 1 (D39, corrected in D41): Betano's best prices were real at the read in 56% of checked picks, Pinnacle's 53%; price rules decided (D40): (b) built behind the stage 4 switch, (a) price confirmation before publishing must be built before stage 4 (built 23 Oct, D42; freshness limit to choose); bundle preview with (b), 54 golden fixtures of 17–18 Oct (Betano absent those days), all books: goals 38 → 8, corners 33 → 7, BTTS 12 → 4, 1X2 7 → 3, Asian handicap 47 → 0; Romanian books only: 2, 3, 1, 0, 0; bundle replay on 9–23 Oct done 24 Oct (`ops/stage4_replay.py`, see Findings): at 2% before confirmation 159 published picks at all books, 40 Romanian; after confirmation with no limit 32 and 9 (histories downloaded so far); rerun 28 Oct on 9–27 Oct with histories (Findings): 225 and 61 at 2%, after confirmation with no limit 71 and 27; golden preview on top of stages 1–3 done 28 Oct (Findings); published value threshold: 2%, owner 28 Oct (D45; 1–5% in the replay; Romania volume in D35) | Before stage 4, earliest Tue 3 Nov | Built 17 Oct (D35) |
| A5.3: part 1 done 20 Oct (D39, `ops/price_check.py`). Exchange commission dropped 23 Oct: the feed's Betfair is the sportsbook (D43). Labels designed 23 Oct with the owner (D44): high when the market and Spix agree, market firmness until Spix earns its vote per market. **Built 23 Oct behind `SPIX_CONFIDENCE_LABELS` (off)**; checks run the same day (finding of 23 Oct): price age supported, bookmaker spread not yet (no cut-off, so every label would be low), Spix check passes for the handicap only (a candidate). Rerun both checks weekly (`ops/confidence_study.py`, `ops/confidence_age_study.py`); owner: whether labels may go on price freshness alone until the spread passes, and whether to approve the handicap's Spix vote after a confirming week. **Rerun 28 Oct** (`Research/confidence-2026-10-28/`, `Research/confidence-age-2026-10-28/`; Findings): the bookmaker spread now has a cut-off that passes on the holdout (0.0159, 24% high; +1.6%, +0.2 to +3.1), though not on its training half (+0.7%, −0.6 to +2.0) and the other way on cards (−3.4%, −5.3 to −1.6); price age supported again (+7.0 pts, +0.5 to +14.3); the Spix check passes in no market, the handicap now +1.9% (−0.0 to +4.1): the confirming week does not confirm its vote | A5.3 (D31, D44) | Half the best-price books' quotes were unchanged or missing at the close (D31) |
| Bookmaker sets per country: Romania first (D35); built, off. Used once Romanian prices are available (D36) | After Romanian prices exist | Since 16 Oct the feed has no Romanian-licensed bookmaker |
| Ask ONJN in writing whether a subscription analysis service that names no bookmaker and takes no commission needs a Class II licence; and whether analysis content counts as gambling promotion under the pending 06:00–24:00 bill | Owner, before launch | Applies to every launch option in Romania |
| OddsPapi (parked until paying users, owner 19 Oct): free-plan check of showing prices inside Spix; written permission request drafted 20 Oct (display to paying members, pre-revenue, B2B later) | Owner sends; then after paying users | Free Romanian prices found 19 Oct (D36) |
| Romanian prices on the card from OddsPapi's free endpoint (fixture mapping exists in `pinnacle_check`; market-id mapping for O/U, handicap, BTTS, corners to build) | After the card, if OddsPapi agrees | Within the free allowance (~50 billable a month) |
| Fair-price card output: per fixture the main lines with fair probability, fair odds and minimum odds worth taking (fair × 1.02), Spix's take beside it; member-facing text in English with a Romanian translation ready to switch on. Website card built 29 Oct (D46) and **reverted the same day (D47)**: the owner is reworking the card in a Claude Design canvas and brings back the version to ship; left after that: the Discord card, the Romanian text | Owner's design, then the build (D36, D37, D47) | EU-wide launch format |
| EU VAT on subscriptions (One-Stop-Shop, per-country rates) and euro pricing in Stripe; entry-tier price | Owner, before launch (D37) | Selling across the EU |
| Price list on the card from bookmakers licensed in the reader's country: reader country at sign-up or as a Discord role; per-country bookmaker lists confirmed on each regulator's register (UK done); a "checked at" time on every price. API-Football's Bet365 prices are not the UK site's (D39): UK Bet365 prices need another source | Card build, after A5.3 (D38) | Replaces the single engine-wide `SPIX_BOOKMAKER_SET` for display |
| Headline rule for the fair-price card (market decisiveness, line movement since opening, or other) | Owner, with the card build (D36) | Value cannot rank angles without bookmaker prices |
| Odds source for Romanian bookmakers (Superbet, Fortuna, Casa Pariurilor, Unibet, NetBet, MaxBet, WinBet, Mozzart, Betano): OddsPapi carries them; free plan too small for live picks; paid from $15 a month for Superbet RO, $25 with Fortuna RO (football, pre-match, 20 Oct finding) | Owner, 20 Oct: Superbet RO + Betano RO with player props ($50 a month quoted; $35 without props, $95 with live odds), not yet; subscribe when the owner is ready | Since 16 Oct API-Football sends no Romanian-licensed bookmaker (Betano and Betfair dropped) |
| API-Football support: Superbet and Unibet answered 18 Oct (discontinued for /odds since ~Sep 2026); Betano, Betfair, SBO and Dafabet were missing 17–18 Oct and are back (19 Oct partly, 20 Oct: Betano 187 of 193 fixtures); the follow-up email is no longer needed unless they drop again | Owner | Back 19–20 Oct |
| Done 23 Oct: bookmaker coverage watch (`ops/bookmaker_coverage.py`, job `com.bettingrag.bookmaker-coverage` at 09:45, 13:45, 17:45, 21:45 local, installed 23 Oct). Per UTC day, each bookmaker's share of the fixtures kicking off within 48 h in the odds archive's raw responses; alert when today's share is under half its median over the previous 7 days (median at least 20%; at least 20 fixtures today and 3 earlier days). Replay on 7–22 Oct: alerts on 16, 17 and 18 Oct for Betano, Betfair, SBO and Dafabet only. Alerts go to `REFRESH_ALERT_WEBHOOK_URL` (a private Discord webhook), the job log and `Index/bookmaker_coverage/latest.json`. **Owner: the webhook is not set in `.env`, so neither this nor the refresh-blocked alert reaches Discord** (the 23 Oct refresh alert was not delivered) | Done; alerts reach Telegram since 28 Oct | |
| Red cards: the selector also outputs the bets to skip (prices below fair, boosts that are not, high-margin bet builders) | A5.4 (D32) | Part of the Daily Card |
| Bet builder and combination pricing from the score model (correlated legs), anchored to the market | Goal-market legs: now, in the recommendation layer (D53). Goals with corners or cards: after D51's factor is measured | The bet builder needs it: same-match legs are allowed (D51) |
| Price Check for singles: the member's odds against the fair price (good price / fair / overpaying) | Next build, after the card (D36) | Needs only the fair probabilities |
| The Ledger (member bet tracking, settlement, overpayment against the fair price) | Product backlog (D32) | Web app work; reuses settlement and reference prices |
| How to show Spix's own view when it disagrees with the market (≥10 pts on 3.4 markets per read; ≥25 pts on half the reads), given A5.1 found it mostly error | Owner, stage 6. For cards on 10 Nov: as stage 4, Spix's number kept, not shown (D61) | Product decision (D31) |
| If A5.4 prices corners and cards against the market too, A4's calibrators (stage 5) lose their purpose except where no two-sided price exists. Stage 1 replay (17 Oct): Spix's corner picks lose ~2% at the close under either variance; A5.2's market rule kept +4.2% on corners. Candidate to join the stage 4 bundle (owner) | Decide with A5.4 (D31) | Calibrators fit Spix's own probability |
| A5.4: build the chosen policy behind a switch (`line_selection`, `match_read_compiler`, `confidence_from_edge`), golden preview; proposal in D31. Cards from Pinnacle's fair price: plan `docs/superpowers/plans/2026-11-03-cards-work.md` (D58, revised D61: Pinnacle re-checked at price confirmation, no referee guardrail on Pinnacle-priced lines, cards left out of the recommendation layer's Value list). Built 3 Nov on the backend branch (plan task 2): switch `SPIX_CARDS_REFERENCE` (`off` | `pinnacle`, default off; merge checks pin it to off with the others); on, each cards line takes Pinnacle's own fair price, a line Pinnacle does not price on both sides is never picked, the referee guardrail is skipped for those picks, and the anchor record says `reference: pinnacle`. **Ready for Tue 10 Nov, switch off (D62).** Plan task 3 (3 Nov): price confirmation also reads Pinnacle's own price now for such a pick, in the same free history request; the pick needs Pinnacle seen within 60 min, both sides listed, and 2% value against Pinnacle's current fair price, which becomes the published chance; otherwise no bet (`reference_not_recent`, `reference_not_listed`, `reference_moved`) | A5; cards live Tue 10 Nov if ready (D58), the rest at A3.7 stage 6, earliest Tue 17 Nov | Gate (report): published picks' calibration error ≤ 3 pts and closing line value at least neutral over 4+ live matchweeks |
| Rerun the A5.1 study (`python -m Scripts.ops.disagreement_study --out Research/disagreement-<date>`) as weeks accrue | A5, with each A5 step | Rerun 23 Oct on two weeks (`Research/disagreement-2026-10-23/`, 32,855 lines, 295 fixtures): see the finding of 23 Oct on corners. Rerun 28 Oct (`Research/disagreement-2026-10-28/`, 44,196 lines, 393 fixtures): corners again carry information (c +0.38, +0.08 to +0.63); no other market's interval excludes zero |
| Rerun the A4.2 study weekly (`python -m Scripts.ops.calibration_study --out Research/calibration-<date>`); calibrator decision with ≥3 weeks of audited fixtures | A4, decision at A3.7 stage 5 (not before Tue 10 Nov, D29). Stops once the game-read bench runs: A4 closed as a stage of its own (D77) | Not adopted 16 Oct: one audited week, no market passes the gate (D28). Rerun 23 Oct (`Research/calibration-2026-10-23/`, up to 238 fixtures): Platt passes the gate on goals (−5.77%) and Asian handicap (−3.41%), which leave A4's scope at stage 4 (M1, D29); not on corners (+0.21%) or cards (+0.00%), the markets A4 keeps; BTTS not adopted (389 rows). Fixed corner dispersions still no worse than the floors on counts. Rerun 28 Oct (`Research/calibration-2026-10-28/`, up to 336 fixtures): no market passes; Platt on goals −3.78% (−0.0433 to +0.0031) and the handicap −2.47% (−0.0286 to +0.0011) no longer clear zero, corners +0.14%, cards −0.60%, BTTS −6.40% (542 rows, interval includes zero); Spix's log loss is above the market's in every market. Rerun 3 Nov (`Research/calibration-2026-11-03/`, up to 439 fixtures, D54 c): only the handicap passes (Platt −3.24%, −0.0316 to −0.0056), but stage 4 prices the handicap from the market, so it has no use there; in the markets A4 still owns no calibrator passes: corners +0.11% (−0.0060 to +0.0066), cards −0.61% (−0.0126 to +0.0068); goals −3.22% and BTTS −4.71% include zero. Stage 5 has nothing to ship. The market is ahead of Spix in all five markets (every interval above zero). Cards rerun 3 Nov with the bookmakers' count (D54 b; `Research/calibration-2026-11-03-cards-rule/`, 4,748 rows, 416 fixtures): the market's own cards error falls from 3.2 to 2.6 pts (slope 1.21 to 1.14), as expected when grading by the rule the bookmakers price; Spix's rises from 5.7 to 8.6 (slope 0.94 to 0.89); Spix − market log loss +0.0123 to +0.0569. Platt on cards −1.32% (−0.0207 to +0.0075): still no calibrator |
| Qualify the card settlement definition (yellow + red vs bookmakers' bookings rules, second yellows) before calibrating or scoring cards | Studies done 3 Nov (D54 b): `calibration_data.fixture_outcomes` grades cards as published picks settle (player statistics, yellow 1, red 2, at most 3, FT only; incomplete statistics ungraded), so every study rerun recomputes past rows. The `/fixtures/events` refresh: built 3 Nov (cards plan task 6), into a new table `fixture_match_events` (migration 0010). The refresh asks for one more request per finished match. It skips events until `init-db` creates the table after the merge, and an events failure keeps that match's statistics and fetches it again next run. The backfill: built 3 Nov (task 7), `python -m Scripts.data_platform backfill-events --since 2026-09-20 [--limit N] [--dry-run]`: finished matches with no events, oldest first, one request each, under the writer gate. Rehearsed on a copy 4 Nov (D64): 20 matches, reds agree with the statistics in all 20. The full run after the merge waits for the owner's go, with the dry-run count and the day's remaining requests (D58, D61, D64) | Published picks already settled this way; on the old grading (yellow + red) the market's card slope was 1.40 in D28 and 1.21 on the 3 Nov data; 1.14 on the same data with the new count |
| Cards and goals variance floors (no qualified dispersion yet) | A6 | Cards outside research qualification; goals use the score matrix |
| Market expansion wave 1: team goal totals, double chance, draw no bet (D25) | After A5 | No new modelling; anchored by M1 |
| Market expansion wave 2: team corners totals, corners handicap (D25) | After wave 1 | Team corner projections exist; priced on ~half of fixtures |
| Market expansion wave 3: first-half goals O/U and handicap (D25) | After wave 2 | Needs a half-split model (football-data half-time scores) and storing half-time scores in `fixtures` |
| The n/(n+8) early-season prior on means | A6 | 3.4 changed widths only, not means |
| penaltyblog (MIT licence, Cython) for A6's Dixon–Coles ratings: check time-decay weights, per-league home advantage, promoted-team offset and clean install; use pinned if it covers them, else in-house fit validated against it. **Checked 24 Oct (see Findings): it does not cover them; A6 fits in-house, validated against penaltyblog's Poisson fit and its Dixon–Coles fit with numerical gradients** | A6 start | Not used in A3: margin removal in-house (D17); 3.6 fits rho only, with the engine's own Dixon–Coles code |
| First-round variables (D12): M1 | A3, A8 | Selected 16 Oct |
| First-round variables (D12): S1–S4, C1, D1–D3 | A2b builder, A6 models | Selected 16 Oct; each must pass the ablation gate |
| Second-round variables: M2 line movement | A3 blend | Needs 6–8 weeks of odds archive (from ~mid-Nov 2026) |
| Second-round variables: M3 bookmaker disagreement | A5.3 confidence labels (D30) | With A5 |
| Not selected for now: C2 stakes, C3 derby, L1 lineup strength, L2 player load | Revisit at Part B (L1, L2) or after A6 | Owner chose market, strength/form, discipline/set pieces + C1 |
| Recommendation layer: Most likely and Value lists per match, with a typical price (D50) | Now (D52, approved 3 Nov, D53); design `docs/superpowers/specs/2026-11-03-recommendation-layer-design.md`; plan `docs/superpowers/plans/2026-11-03-recommendation-layer.md` (8 tasks; mockups are task 3, after the data block). Tasks 1–2 (the data block behind `SPIX_RECOMMENDATIONS`, off) merged 3 Nov, D56; task 3 look chosen (version B, D63); tasks 4–5 (match page, board card, slip) merged 4 Nov, D59, D60, shown only when the switch is on. Task 6 replaced by the owner dashboard (D67, merged 4 Nov, no migration); task 7 dropped. Live 4 Nov (D68). Open: the methodology copy (draft kept for the owner's sign-off); the "Worth it at" fix (D68, owner 4 Nov) waits for the merge and a website restart | Uses stage 4's market chances from stored reads; no engine switch, so the stage 4 measurement is untouched |
| Pick notes (one line for, one against) on every Most likely and Value pick: into `recommendations.v1` behind an off switch, then the frontend on 8100 (D75) | Frontend on 8100 after the merge; live when the owner adds `SPIX_PICK_NOTES=on` | Fixed wording chosen and built behind `SPIX_PICK_NOTES` (off) 5 Nov; the owner chose layout B, built on the frontend 5 Nov (D76); the owner then rejected the wording (the two lines can contradict each other), so the display is on hold until notes explained from the data behind the pick are agreed, and the switch stays off. Replaced 9 Nov by pick evidence (D82 data, merged behind `SPIX_PICK_EVIDENCE`, off; D83 display, on the frontend branch): live when the owner adds `SPIX_PICK_EVIDENCE=on` and the website is restarted |
| Remove the sample match (D84): `Scripts/web_app/static/preview/pick-evidence-card.json`, the D84 helpers and methods in `app.js`, `.preview-note` in `style.css`, `Scripts/tests/test_preview_match_web.js`, and a new cache tag | Frontend, once club matches are back (from 20 Nov) and the owner no longer needs it | It shows the pick evidence during the international break; only `/app?preview=evidence` opens it |
| Two tiers in the code and in Stripe, replacing Rookie, Tipster and Whale (D50) | Before launch, with Stripe euro pricing and VAT | Needs the bet builder and the recommendation lists first |
| Website and Discord link: one-tap sharing of a bet to Discord, Discord posts linking back to the match (D50) | A7, when the bot moves to the new engine | The bot still runs the old engine |
| Building bets inside Discord; community selections (D50) | After A7 | Owner: for later |
| The privacy page should say that Research Assistant questions are sent to OpenAI to be read (asked not to keep them, `store=False`) and that Spix keeps each question with the member's id in `Index/stats_questions/log.db` (D94). The owner words it; `privacy.html` is the frontend's | Before `SPIX_STATS_QUESTIONS=on` | The owner's call on public copy |
| OpenAI shuts down `gpt-4o-mini` on 14 Jan 2027 (its deprecations page, checked 10 Nov; the replacement it names is `gpt-6-luna`). Whale chat and the Discord slash commands default to `gpt-4o-mini`, but first read `WHALE_CHAT_MODEL` and `RAG_CHAT_MODEL` from `.env`. Both are set; their values were not read. If either names `gpt-4o-mini`, those Discord features stop on 14 Jan (D91) | A7, or the owner changes the `.env` lines before 14 Jan 2027 | The bot still runs the old engine |
| Spix's picks (D156): the owner's open calls. Renew API-Football before about 2 Jan 2027. Lift D128's "no new markets, no player props" rule before new markets join (early January). One list replacing Most likely and Value, and `docs/identity.md` sections 5 and 10, before phase 3 (mid-January). Player prices (bet365 alone, or OddsPapi at about $50 a month) before player picks (February). The public line before launch. How a group row shows its price range, and whether Priced like this shows if its study fails, at the mockup | The owner, on the dates named | Plan approved 16 Dec; Part 1 (Priced like this) needs none of them |
| Done 3 Nov: `CLAUDE.md` corrected (saved ML R² ≈ 0 and zero ML weight; `elo_signal_weight` never read) and given a "Start here" section: reading order, current status, the stage rule, safety rules, how to work with the owner, how to run things | Done | Keep its status block current with the tracker |
| Done 17 Oct 16:28: production reads from the document store (`DOCUMENT_STORE=sqlite` in `.env`). The first 6 reads record `DOCUMENT_STORE: sqlite` and their projections equal the previous Chroma read of the same fixture and stage (7 of 7 markets each). Verification before the switch: every refresh stage completed; same 129,801 documents; all 881 recorded engine queries return the same documents in the same order; 341 documents differ only in a last floating-point digit; engine outputs on the 54 golden fixtures identical from both. Fallback: remove the line | Done | Unblocks the OddsPapi true-close capture (D16 rule 3, A1 step 4) |
| WAL mode for `platform.db` (`PRAGMA journal_mode=WAL`, so readers stop waiting on writers; the cause of the 29 Oct busy evening, see Findings). First check how the daily refresh replaces, copies or backs up the file (WAL keeps recent writes in a `-wal` file beside it), and the 23 Oct refresh failure (rollback journal, 2 s timeout) | After the 2 Nov scorecard (owner, 29 Oct) | Changes how every job writes the 9.5 GB database; not before the scorecard |
| Done 12 Nov 20:03: wins reel on the home page (D99, D101). Both branches merged, the file filled, and the website restarted (owner's go-ahead) | Done | The daily refresh's `home_wins_file` stage keeps it current |

## Decisions and deviations from the report

Newest last. Each: what changed, why (evidence), and what it affects later.

**D1 — No bookmaker trusted by default (14 Oct).** Pinnacle's collected prices are unreliable
since 23 Jul 2025 (football-data.co.uk); the anchor is a measured consensus, weights earned by
freshness and accuracy. Affects A1.4, A3.

**D2 — Historical odds from football-data.co.uk, downloaded by hand (15 Oct).** 140 CSVs, 10
leagues, 2012/13–2025/26, in `Research/football-data/raw/` (git-ignored). Importer
`Scripts/ops/football_data_import.py` builds `Index/football_data.sqlite3` (cf00af8). Betfair
history dropped; no email sent. Pinnacle closing 1X2 every season, full closing set from
2019/20; Pinnacle columns flagged `suspect` from 2025/26. No European cups on the site.
Affects A1.4 (accuracy per book), A1.6 and A3 (backtests).

**D3 — Closing price = API-Football's final pre-kickoff snapshot (15 Oct).** A true kickoff
price is not available from this provider: its last pre-match refresh lands a median 59 min
before kickoff (IQR 28–78, max 3.7 h; 2 h 32 min for the 15 Oct UEL games). The odds stay
available a few days after the match (gone by ~24 days), so they are fetched from kickoff + 2 h.
League/date and per-fixture queries return identical data; the limit is the provider's refresh
cadence, not our query. Every closing record stores `minutes_before_kickoff`. Affects every
CLV figure and A1.4. Raw post-match odds for the backfill: `Index/closing_backfill/` (local).

**D4 — Model version = deployed system version (15 Oct).** `match_reads.model_version` and
`published_recommendations.model_version` were always empty; now filled from
`prediction_system_manifest()` unless a model version is given. Changes on every code edit.

**D5 — Engine determinism fix changed live outputs (15 Oct).** Team-name variants were tried in
hash order; the same fixture could get different probabilities per process (one fixture: 4,857
values). Now a fixed priority order. Golden snapshots replay in a fresh process; bundle in
`Index/golden/` is local only.

**D6 — A1 re-ordered (15 Oct).** The report's "settlement for any selection" fixed nothing
(0 player picks, 0 picks without a period); the real blocker was handicap picks storing the team
name as the side (644 ungraded). New order: grading fix, closing prices (time-critical: odds
expire), publication reference, weights, scorecard, research baseline.

**D7 — Count selections, not publications (15 Oct).** Re-reads republish the same pick:
2,688 publications = 986 distinct selections in the measured period. Figures quoted before the
scorecard (e.g. "2,071 finished picks", "+1.6% CLV", "11.3 pts above market") counted
repeats. The scorecard counts each selection once at its first publication, plus the official
first-match-read cohort.

**D8 — Step 4 split around the weekend (15 Oct).** OddsPapi free tier (250 requests, key
`ODDSPAPI_API_KEY` in `.env`) for ~20 Pinnacle spot checks, which must run before kickoff on
17–18 Oct; freshness report rerun and weights on Mon 19 Oct.

**D12 — First-round engine variables selected (16 Oct).** From the
[variables report](https://claude.ai/artifact/KUTZD7evrLbcBM7BrHdwYV), the owner chose the market,
strength-and-form and discipline-and-set-pieces families, plus C1:
- **M1** market goal expectations per team (handicap, total, team-total prices) → A3 anchor, A8.
- **S1** opponent-adjusted, time-decayed goal ratings with per-league home advantage; **S4** promoted-team
  offset (model structure of A6).
- **S2** xG ratings (xG ~90% from 2023, so tested on 2024 onward); **S3** shots-in-box ratings (2019 onward).
- **C1** rest days and congestion, fitted (replaces the 0.85–1.15 multipliers).
- **D1** referee effect fitted and shrunk to the league; **D2** foul matchup (fouls drawn from 2021);
  **D3** corner pressure (blocked shots + shots in box) replacing the control/dominance indices.
- New inputs per model (budget ≤3): goals S2+S3+C1; SoT S2+S3+C1; cards D1+D2+C1; corners D3.
  M1 enters through A3's anchor, not as a model input.
- Second round: M2 (needs archive history), M3 (with A5). Every variable passes the gate in the
  report: ablation against the market baseline, ≥0.5% log-loss gain, interval below zero, no slice
  worse by >2%; a failure is removed and recorded here.

**D13 — A6 before A2b's legacy retirement (16 Oct).** Owner agreed. A6's fitted models use raw
stats (D12: S2, S3, D2, D3), so A2b only has to build those raw inputs with an as-of cutoff; it no longer
recomputes the legacy control, aggression and form indices. The legacy pipeline (per-league scripts,
`Output/`, normalise) keeps feeding the document store until A6 replaces the hand-set projections, then
A2b retires it. Order: A1 step 4 → A3 → A4/A5 → A6 (with the D12 variables) → A2b → A7.

**D14 — Where ML returns (16 Oct).** The old layer (58 hand-made features → LightGBM/Ridge predicting
raw totals, saved R² ≈ 0) is not revived. ML comes back as fitted models that must beat the market
baseline: A3 logistic blend of market and Spix (scikit-learn); A4 calibration (Platt, isotonic from ~1,000
settled); A6 fitted ratings with the D12 variables (penaltyblog Dixon–Coles MLE with time decay; PyMC or
NumPyro hierarchical counts); **A6c (new): a LightGBM challenger predicting the market's error (not the
total) from the D12 variables only, time-ordered cross-validation, kept only if it beats the fitted A6
model against the market baseline; built after A6's base model passes**; Part B player models (GLMs first,
boosting as challenger). `ml_edge.py` and `Index/elo_ratings.json` retire at A7.

**D15 — Step 4 evidence: accuracy is flat, freshness is the issue (16 Oct).**
- *Accuracy* (football-data closing 1X2, 2019–2025, `Research/bookmaker-accuracy-2026-10-16/`): against
  the other books' consensus, Betfair Exchange −0.10% and Pinnacle −0.08% log loss (both intervals below
  zero); Bet365, William Hill, Bet&Win, Interwetten, Coral, Ladbrokes +0.06 to +0.14% (worse). Total spread
  ≈ 0.25%, so accuracy weighting barely moves the reference price.
- *Freshness* (`Scripts/ops/pinnacle_check.py`, OddsPapi free history, 3,417 archived Pinnacle captures,
  141 fixtures, 12 billable requests): within 1 pt of Pinnacle's real price 90% when >24 h out, 72% at
  3–24 h, **43% in the last 3 h**; median age of our price in the last 3 h **130 min**. The plan's rule
  (≥90% within 1 pt) fails near kickoff: API-Football is a delayed copy (its refresh cadence), and this
  applies to every book we get from it.
- *Closing*: our API-Football "closing" vs Pinnacle's true close (OddsPapi, 95 fixtures): median gap
  0.95 pts (p90 2.7), 52% within 1 pt; ours a median 60 min before kickoff, the true close 1.6 min.
- *OddsPapi free plan*: 250 requests; historical odds free (since Jan 2026, ≤3 books per call, 5 s
  cooldown); fixture lists 1 request each; Pinnacle and all ten of our live books available.
  Key `ODDSPAPI_API_KEY`; cache `Index/oddspapi/`.

**D16 — Rules for starting A3 out of order (16 Oct).** A3 starts before A1 step 4 (weights, Monday) and the
A2a production switch (17 Oct). To keep the order break harmless:
1. *Frozen gate:* A3 is judged against `market-baseline.v1` (football-data closing history), which neither
   the bookmaker weights nor a change of closing source can move.
2. *Versioned reference:* every A3 fit records the `reference_price` method version it used and is refitted
   when that version changes (weights, OddsPapi close, a new margin-removal method).
3. *One production change at a time:* A2a switches first; A3 stays research and shadow, behind switches that
   default off, until A1's gate is closed. With the switches off, the golden snapshots must stay identical.
4. *Golden re-records:* only after a market-by-market review of the change summary, each logged here with its
   reason.

**D17 — Power margin removal (16 Oct, A3.1).** `Scripts/data_platform/devig.py` (proportional, additive,
power, Shin; written in-house, no penaltyblog dependency); `Scripts/ops/devig_comparison.py`; results in
`Research/devig-comparison-2026-10-16/`. Football-data closing history, 25,057 fixtures, 291 weeks, median
across books: 1X2 log loss vs proportional — power −0.075% (interval below zero), additive −0.074%, Shin
−0.064%; calibration error 0.0083 → 0.0036 with power (proportional overstates longshots). O/U 2.5: all
within −0.02% (power's interval touches zero). Power chosen for all markets. `reference_price` gains
`method=` with versions (`power_devig_median.v2`); default stays proportional v1 until go-live (D16).

**D18 — Closing source: OddsPapi true close (16 Oct).** Owner approved. Closing prices come from
Pinnacle's last pre-kickoff price in OddsPapi's free history (optionally two more books, ≤3 per call),
with API-Football's final snapshot as fallback when a fixture can't be matched. Budget: one fixture list per
league per week (~50 billable requests/month); historical calls confirmed free (count stayed at 14 after
~141 history calls). Monthly reset of the 250 limit is a vendor claim, unconfirmed; even without it the
remaining 236 last over four months. Built with step 4 on Monday; live after the A2a switch; CLV and
scorecard record which source each closing price came from.

**D19 — M1 beats the engine's goal means (16 Oct, A3.2).** `Scripts/data_platform/market_goals.py` solves
each team's goal mean (independent Poisson, ≤12 goals) so the model reproduces the market's fair 1X2, total
and Asian handicap probabilities (exact zero-profit fair price for quarter lines). `Scripts/ops/market_goals_study.py`,
`Research/market-goals-2026-10-16/`: on 2023 (2,783 fixtures, 41 weeks; 312 without prices, mostly European
cups), M1 from closing prices (power, median across books) scores actual home and away goals **2.27% better**
(Poisson log loss) than the frozen control's means (95% −0.078 to −0.056); median fit error 0.0004. Closing
prices are the best case: publication-time prices (A3.3) will be weaker. Dixon–Coles rho not applied (A3.6).

**D20 — The blend gate is not passed: Spix adds nothing to the market for 1X2/O/U (16 Oct, A3.3).**
`Scripts/data_platform/blend.py` (logarithmic pool, exact gradient), `Scripts/ops/blend_study.py`,
`Research/blend-2026-10-16/`. Frozen 2023 control forecasts; market at publication = football-data
pre-closing prices (power, median); time-ordered folds (fit on earlier quarters), 1,677 out-of-sample
fixtures, 29 weeks. Blend vs market alone: 1X2 +0.05% (interval includes 0), O/U 2.5 **+0.41% worse**
(interval above 0). Blend vs market with c = 0: +0.02% / +0.04% (no gain). Fitted c unstable across
folds (1X2 −0.02 → 0.19; O/U −0.09 → 0.07). Recalibrating the market alone also hurts O/U (+0.37%).
Spix alone is 4.3% / 1.8% worse than the market; closing beats the blend by 0.6–0.8%. Consequence: for
these markets the honest A3 output is the market's probability (power, c = 0); Spix's model must earn a
weight in A6, checked by rerunning this study. Corners, cards, SoT and BTTS have no historical prices;
their blends wait for our own archive.

**D21 — Interim rule for 1X2 and O/U 2.5: the market with Spix's weight at zero, until A6 (16 Oct).** Owner
decision on D20. **This applies only before A6.** When A3 goes live (after A1's gate, D16), the published
probability for 1X2 and over/under 2.5 is the market's fair probability (power margin removal, reference
consensus) with Spix's weight c = 0; Spix's own probability is still computed, stored and shown as a
disagreement where it differs (A5). At A6's gate the blend study is rerun on A6's forecasts: if Spix earns a
weight (blend beats the market alone and the c = 0 recalibration on unseen weeks), c is refitted and this rule
ends; if not, it is reviewed again with the owner. Other markets are unaffected by this rule.

**D22 — Variance: the floors are too wide; the fixed dispersion is enough (16 Oct, A3.4).**
`Scripts/data_platform/uncertainty.py` (Var = μ + μ²(α + (1+α)/(κk)), k = the engine's effective matches),
`Scripts/ops/uncertainty_study.py`, `Research/uncertainty-2026-10-16/`. Frozen control corners/SoT forecasts
joined to their snapshots; fitted on 2022 (≈3,600), evaluated on 2023 (≈3,030). Against today's floors:
fixed Phase 4 dispersion −1.03% corners, −1.41% SoT (intervals below zero, every season stage);
evidence-aware variance −0.96% / −1.38%; evidence vs fixed +0.07% / +0.04% (no difference, even at 0–7
matches; the fit sets α ≈ 0 and κ ≈ 4.6–6.7, reproducing the fixed dispersion). Decision: 3.4's evidence
term is not adopted (simplest model wins, variables-report rules); 3.5 replaces the floors with the fixed
dispersions. Means, including the n/(n+8) prior, are unchanged.

**D23 — Fixed dispersions for corners and SoT in every competition and stage (16 Oct, A3.5).**
`core/prediction_guardrails.py`: with `SPIX_COUNT_DISPERSION=fixed`, corners and SoT totals use
Var = μ + αμ² (α 0.025 / 0.01, `count-dispersion.v1`) instead of the floors; cards and goals unchanged; the
floor confidence cap no longer applies to them. Default off (D16). Scope widened beyond Phase 4's qualified
scope (five leagues, ≥8 matches) because on 2023 every competition and season stage improved or was flat
against the floors (corners −0.4 to −1.8%; SoT −0.01 to −2.9%), none worse; this is development-period
evidence, so the live scorecard confirms it after go-live. Golden preview with the switch on: only corners
(52,131 values, 59 pick-level changes) and SoT (444 values, no pick changes) differ; switched off, the
bundle is identical.

**D24 — Rho stays at −0.10 (16 Oct, A3.6).** `Scripts/data_platform/dixon_coles_rho.py` (maximum
likelihood within the valid range, same formula as `prob_models`), `Scripts/ops/rho_study.py`,
`Research/rho-2026-10-16/`. Frozen control goal means, actual scorelines; fit 2022 (3,645), test 2023
(3,095). Pooled fitted rho ≈ −0.006; per-league values −0.14 to +0.19 (noise). Against −0.10: pooled
−0.066% (interval −0.0038 to +0.00003), per league −0.009%, per league shrunk −0.052%: all below the
protocol's 0.5% bar and not reliably better; some slices slightly worse (Bundesliga +0.26%). Inconclusive,
so the control value stays. Rho can be refitted jointly with A6's ratings, where it belongs.

**D25 — Market expansion, planned after A5 (16 Oct).** Owner asked to add it. Spix publishes 7 of the
114 market types our feeds price (odds archive, last 165 fixtures). Each new market needs settlement rules
(`settlement.MARKET_KEYS`), closing capture and its own scorecard slice, and is published only after the
scorecard shows it holds up (CLV, calibration). Waves, in order:
1. **Team goal totals** (home/away; 7 books, all fixtures), **double chance** (8), **draw no bet** (6):
   from the score matrix and M1, no new modelling; settle from the final score.
2. **Team corners totals** (4 books), **corners Asian handicap** (4), corners 1X2 (3): priced on 78 of 165
   fixtures; engine already projects team corners; settle from `fixture_team_stats`.
3. **First-half goals O/U** (9 books), **first-half handicap** (7), HT/FT (5): needs a half-split model fitted
   on football-data half-time scores (25,055 linked matches); API-Football fixture payloads include the
   half-time score (verified in `raw_payload_archive`) but `fixtures` does not store it yet.
The angle: use the sharp main-market information (M1, power margin removal) to judge how soft books price
these side markets, rather than Spix's own model (D20). Not planned: exact/correct score, odd/even, minute
windows, first/last scorer team, offsides and fouls (7–13 of 165 fixtures, 1–2 books).

**D26 — A3.7 go-live: staged schedule and strict scope (16 Oct).** Owner approved.
- *Schedule* (one production change at a time, D16): Fri 17 Oct A2a switch after the 07:15 refresh check,
  package build starts; Mon 19 Oct A1 closed and package ready (each stage previewed on the golden fixtures,
  changes reviewed); **stage 1** Tue 20 Oct fixed dispersions (corners, SoT); **stage 2** Fri 23 Oct power
  margin removal in pick selection; **stage 3** Tue 27 Oct market anchor; Mon 2 Nov weekly scorecard confirms
  all three. A few days per stage is a safety check: the gains were proven on history, and a week of live picks
  (~300) can catch a fault, not prove a 1% gain. If a check fails, the following stages move back.
- *Strict scope for stage 3:* the market's fair probability with Spix's weight c = 0 (D21) replaces Spix's
  probability **only for 1X2 and over/under 2.5**, the markets history tested. Other goal lines, Asian handicap
  and BTTS keep today's behaviour until a scorecard check after stage 3; extending them through M1's score
  matrix is a separate, later decision. Spix's own probability is still stored for the disagreement view.
- *Prerequisite:* every pick records which engine switches were active, because the model version fingerprints
  code files only.

**D27 — A4 calibration: scope and timing (16 Oct).** Owner asked to start A4. Conditions so it does not
collide with A3.7:
1. *Scope:* only markets where Spix's own probability is published: corners, cards, BTTS, goal totals other
   than 2.5, Asian handicap. Not 1X2 or O/U 2.5 (market-anchored, D21; recalibrating the market hurt, D20).
   SoT has almost no priced candidates yet.
2. *Fit on the probabilities that will be live:* corners (and SoT) calibrators use probabilities recomputed
   with the fixed dispersion of stage 1 (from each result's stored mean), not today's floors.
3. *Go-live as A3.7 stage 4,* after stage 3, not before the Mon 2 Nov scorecard (one change at a time).
   (Moved to stage 5 by D29.)
Data: decision audits since the 6 Oct release hold every evaluated candidate (model probability and exact
settlement profile) for 241 fixtures; lines within a fixture are correlated, so Platt scaling per market
first; isotonic only once a market has ~1,000 settled forecasts. Expectation: the published picks'
calibration slope of 0.42 is mostly selection (winner's curse, A5's job); calibrating all candidates fixes
the model's own miscalibration, so A4 alone will not move that slope much. Phase 4's history also found
small calibration gains.

**D28 — A4.2: no calibrator adopted yet (16 Oct).** Method: Platt scaling per market on one reference
side per line (over, home team, yes; a fit on both complementary sides forces the intercept to zero and
cannot see a directional bias), corners priced with the stage 1 fixed dispersion, each kickoff day
predicted by a fit on the days before it (5 test days, ~100 fixtures), intervals resample fixtures;
isotonic as a challenger. Code `data_platform/calibration.py`, `ops/calibration_study.py`; output
`Research/calibration-2026-10-16/`. Out of sample, no market passes the D27 gate (error ≤ 3 pts, slope
0.8–1.2) after Platt:

| Market | Tested rows (fixtures) | No calibration: error / slope | Platt: error / slope | Platt log loss, 95% |
|---|---|---|---|---|
| Goals (not 2.5) | 3,128 (103) | 15.8 / 0.77 | 8.8 / 0.83 | −10.3% (−0.102 to −0.021) |
| Asian handicap | 2,939 (103) | 7.4 / 0.65 | 3.4 / 0.79 | −4.3% (−0.050 to +0.002) |
| Corners | 4,390 (99) | 5.7 / 0.65 | 5.1 / 0.68 | +0.6% (−0.013 to +0.020) |
| Cards | 1,209 (101) | 4.6 / 1.12 | 4.4 / 0.94 | +1.0% (−0.021 to +0.031) |
| BTTS | 156 (103) | 15.8 / −0.65 | 7.1 / 0.39 | −14.6% (−0.232 to +0.007) |

Isotonic is worse than Platt in every market. Decision: nothing goes live; rerun weekly and decide at
stage 4 (not before Mon 2 Nov) with at least three audited weeks. The same data show why calibration
alone cannot close the gap. On lines priced two-sided, Spix is worse than the bookmaker's de-vigged
price in every in-scope market: log loss +8.7% corners, +10.2% BTTS, +10.3% AH, +10.8% cards,
+18.2% goals. The intervals exclude 0 except AH (−0.0003 to +0.128). Spix's slopes are 0.42–0.68
against the market's 1.02–1.13 (cards 1.40, possibly because yellow + red grading differs from the
books' card rules; not verified). The selector's own picks stay badly calibrated after Platt (slopes
0.16–0.48), as D27 expected: that is selection, which is A5's job.

**D29 — Goals market anchor brought forward to stage 4 (16 Oct).** Owner decision after D28 (Spix is
18.2% worse than the market on goal lines other than 2.5, and its goal means run low). The D26
extension becomes **stage 4**, after stage 3 and ahead of any A4 calibrator. It is the market anchor for
all goal markets through M1's score matrix: O/U lines other than 2.5, Asian handicap and BTTS, with c = 0,
and Spix's own probability kept for the disagreement view.
- *Build* in the A3.7 package behind its own switch, off by default, and previewed on the golden fixtures.
  `market_goals` has 1X2, handicap and totals today; BTTS from the score matrix is added.
- *Gate before go-live.* History cannot test these markets: football-data holds only 1X2, Asian handicap
  and O/U 2.5, and M1 already takes the main handicap and O/U 2.5 prices as inputs. So the check runs
  on the audited lines (A4.1 dataset). In each market, M1's probabilities must beat Spix's on log loss,
  with the fixture-resampled interval below zero. They are also reported against the bookmaker's own
  de-vigged price on the same lines.
- *Schedule.* Stage 4 goes live earliest Tue 3 Nov, after the Mon 2 Nov scorecard confirms stages 1–3,
  and is checked at the Mon 9 Nov scorecard. If an earlier stage fails its check, stage 4 moves back with
  it (D26).
- *Effect on A4.* The calibrators become **stage 5**, earliest Tue 10 Nov. Once stage 4 is live, goal
  lines, Asian handicap and BTTS publish market-anchored probabilities and leave A4's scope, as 1X2 and
  O/U 2.5 did (D27 rule 1). A4 then covers corners and cards, plus SoT once it is priced. If stage 4 fails
  its gate, those markets return to A4's scope; the weekly A4.2 reruns keep them until then.

**D30 — A5 research plan, and A5.1: Spix's disagreement is almost all error (16 Oct).** Owner asked to
start A5 research while A3.7 rolls out. Plan:
- A5.1 (done): is Spix's disagreement with the market information or error?
- A5.2: simulate selection policies on the audited candidates.
- A5.3: evidence-based confidence labels (sample size, uncertainty width, bookmaker disagreement M3, quote
  age D15), checked against closing line value and calibration.
- A5.4: build behind a switch, live as A3.7 stage 6 (earliest Tue 17 Nov, after stage 5's scorecard).

A5.1 method (`data_platform/disagreement.py`, `ops/disagreement_study.py`, output
`Research/disagreement-2026-10-16/`): every line the engine evaluated in the latest pre-kickoff read
per fixture and stage, 16,009 lines across 160 fixtures (9–15 Oct). Each line is taken on the side Spix
prefers, and 1X2 keeps all three outcomes, with Spix's probabilities from the projection, since its
candidates store none. The market is the power-de-vigged median across bookmakers at the read; the close
is API-Football's final pre-kickoff snapshot (114 fixtures). Two side-symmetric tests, with intervals
that resample fixtures:
- *Outcomes:* the weight results give Spix's deviation from the market is c = +0.03 (95% −0.17 to
  +0.22). No market is above 0: corners +0.20, AH +0.15, 1X2 +0.05, goals −0.18, cards −0.45,
  BTTS −0.46; every interval includes 0.
- *Closing:* from pre-match reads (median 10.7 h before kickoff) the market closes k = +0.029 (+0.014 to
  +0.044) of Spix's deviation, i.e. about 3%: real but small. Lineup reads come ~20 min before kickoff
  and show no movement (k ≈ 0).

At every size of disagreement, results followed the market:

| Spix above the market by | Lines | Spix said | Market said | Happened |
|---|---|---|---|---|
| 0–2.5 pts | 3,173 | 50.0% | 48.8% | 48.7% |
| 2.5–5 pts | 2,646 | 44.5% | 40.7% | 39.3% |
| 5–10 pts | 4,020 | 47.1% | 39.8% | 36.5% |
| 10–15 pts | 2,423 | 50.4% | 38.2% | 38.1% |
| 15+ pts | 3,484 | 59.5% | 35.4% | 36.2% |

The selector's own choices (846 lines) show the same thing: above 15 pts, Spix said 75.0%, the market
49.5%, and 52.5% happened. So ranking by edge ranks the engine's error, which is the report's A5
premise, now measured live. For A5.2 this means pricing against the market consensus, showing large
disagreements as "disagreements to check" rather than picks, and allowing Spix's view at most a small
tilt (c and k ≈ 0.03) until A6. Limits: one week; returns at the best price are saved but are too
noisy to read (every line of a fixture settles on the same score).

**D31 — A5.2: price against the market, not against Spix (16 Oct).** Method
(`data_platform/selection_policies.py`, `ops/selection_study.py`, output `Research/selection-2026-10-16/`):
every policy is replayed on every side of every evaluated line in the latest pre-kickoff read per fixture
and stage (160 fixtures, 9–15 Oct). Each side gets the policy's probability; a side is a candidate when
its expected value at the best price on offer is at least 2%; one pick per market, three per fixture.
`current` replays the engine's own selector choices, ranked by Spix's expected value (the compiler's exact
order is not replayed). Pre-match reads (median 10.7 h before kickoff):

| Policy | Picks (fixtures) | Stated | Happened | Happened − stated, 95% | Value at the close, 95% |
|---|---|---|---|---|---|
| Current selector | 459 (158) | 73.3% | 59.6% | −13.6 (−18.5 to −8.8) | −1.4% (−1.9 to −0.9) |
| Spix's expected value | 478 (160) | 31.5% | 14.3% | −17.2 (−20.4 to −13.7) | −25.2% (−27.1 to −23.3) |
| Same, disagreement capped at 10 pts | 473 (160) | 33.0% | 23.7% | −9.2 (−12.6 to −5.9) | −24.1% (−26.4 to −21.6) |
| Market price (c = 0) | 300 (150) | 72.2% | 69.1% | −3.1 (−8.6 to +1.7) | **+3.5% (+2.8 to +4.3)** |
| Tilt c = 0.03 (A5.1's fit) | 303 (150) | 70.6% | 68.3% | −2.3 (−7.0 to +2.7) | +3.4% (+2.6 to +4.3) |
| Tilt c = 0.10 | 354 (154) | 57.3% | 54.6% | −2.8 (−7.8 to +2.4) | +2.1% (+1.1 to +3.1) |
| Tilt c = 0.25 | 436 (158) | 44.3% | 37.4% | −6.9 (−11.4 to −2.5) | −1.1% (−2.4 to −0.0) |

"Value at the close" is the closing consensus probability times the price taken, minus one, so it does not
depend on results. The current selector's overstatement matches the scorecard (−12.8 pts, A1). Market
pricing at a 4% minimum: 96 picks, +5.8% (+3.8 to +7.8); at 0%: 468 picks, +2.5%. On lineup reads
(~20 min before kickoff; no closing value possible) market pricing overstated by 8.4 pts (−16.1 to −1.2,
115 picks, 51 fixtures), which is noisy and must be watched.

**The value is price shopping, so A5.3 must first check that the prices were real.** For the market-price
policy, the best price came from two-sided quotes in 296 of 300 picks, mostly Betano (156) and Pinnacle
(63; our Pinnacle copy is a median 130 min stale, A1.4). At the close, the best-price book's own price was
shorter in 71 picks, the same in 77, longer in 32 and not quoted in 29. Picking the highest price
regresses under every policy (the current selector: 115 shorter, 70 longer), so "shorter" proves little,
and unchanged quotes may be stale (D15).

**Proposal for A5.4 (owner decides after A5.3).** Publish the market's consensus probability (power, median;
a tilt of at most c = 0.03 until A6 earns more). Pick where the best available price beats it by at least
2%, one per market and three per fixture. Show Spix's own view as a disagreement, not use it to pick. This
extends stages 3–4's c = 0 to every market. Spix is ≥10 pts above the market on 3.4 markets per pre-match
read, ≥20 pts on 1.4 (114 of 160 reads), ≥25 pts on 0.86 (82 reads) and ≥30 pts on 0.51 (53 reads), so how
to show it is a product decision.

**D32 — Product direction for the engine (17 Oct).** Owner and Claude agreed the offer, pinned as "What Spix
Sells" (https://claude.ai/artifact/FwVJYpWojqaGL8t7nDXG9X). The promise is "Know the real odds. Never
overpay." Members get the Daily Card (green to take, red to skip), the Match Read with Ask Spix, and Price
Check with the Ledger. The year-one goal is €5,000 a month. What it means for the engine:
- *Keep building and keep trying ML* (A6, A6c, Part B). The rule is unchanged: a model sets the published
  probability only in markets where it beats the market on the scorecard; otherwise it shows as "Spix's
  take". The likeliest edge is in thin markets: player props, corners, cards and bet builders.
- *A5 gains requirements:* best prices only from books available in the member's country; prices fresh
  enough to bet (D15); and red cards, the bets to skip, as a second output of selection.
- *New engine work after A5:* pricing bet builders and other combinations from the score model, anchored to
  the market, for Price Check and red cards. Price Check for singles and the Ledger are web-app work that
  reuses settlement and the reference prices.

**D33 — Stage 4 leaves almost no goal-market picks until A5 (17 Oct, owner to decide).** With the market's
probability in every goal market but today's selection thresholds (edge against the quoting book's own fair price of
at least 2 points, minimum probability, a minimum goal edge for handicaps), the golden preview publishes 8 goal-market
picks across 54 fixtures instead of 104; corners (33) stay on Spix's numbers. Most removed picks were short-priced
lines Spix rated far above the market (median stated probability: goals 0.79, handicap 0.81). Between stage 4
(earliest 3 Nov) and A5's selection rule (stage 6, earliest 17 Nov) the Daily Card would therefore lean on corners,
the market where Spix is least calibrated (D28). Options for the owner: (a) accept two thin weeks; (b) bring the A5.2
rule (price against the consensus at the best available price) forward to go live with stage 4, as one change; (c)
hold stage 4 until A5.4. Decide after the D29 gate and A5.3 (are the best prices real?).
**Owner decision (17 Oct): (b),** subject to A5.3 confirming the best prices were real. The A5.2 rule for the
anchored goal markets is therefore built before stage 4 and ships with it as one change; A5's other parts (labels,
bookmaker sets per country, red cards) stay at stage 6.

**D34 — D29 gate passed: M1 beats Spix in every goal market stage 4 would price (17 Oct).** Method
(`data_platform/m1_gate.py`, `ops/m1_gate_study.py`, output `Research/m1-gate-2026-10-17/`): for every audited
read (latest before kickoff, per fixture and stage; 167 fixtures, 7,927 lines), M1 is solved again from the
price lists the decision audit stored, with the engine's own `market_goal_model.solve` (solved for every read,
median fit error 4.6e-4). Each evaluated line is taken once; Spix's probability is the one the engine computed,
the market is the power-de-vigged median across books. Intervals resample fixtures.

| Market | Lines (fixtures) | Log loss Spix / M1 / market | M1 vs Spix, 95% | M1 vs market, 95% | Calibration error / slope, Spix → M1 |
|---|---|---|---|---|---|
| Goal lines other than 2.5 | 4,342 (167) | 0.547 / 0.470 / 0.475 | −14.0% (−0.117 to −0.040) | −1.1% (−0.013 to +0.002) | 13.1 / 0.75 → 5.2 / 0.93 |
| Asian handicap | 3,358 (167) | 0.610 / 0.540 / 0.541 | −11.6% (−0.128 to −0.017) | −0.2% (−0.006 to +0.003) | 13.8 / 0.82 → 1.9 / 1.06 |
| Same, without the line M1 is fitted to | 3,139 (167) | 0.597 / 0.530 / 0.531 | −11.2% (−0.123 to −0.014) | −0.3% | 13.3 / 0.83 → 1.6 / 1.06 |
| BTTS | 227 (167) | 0.755 / 0.691 / 0.691 | −8.5% (−0.110 to −0.021) | +0.0% (−0.009 to +0.008) | 13.9 / −0.17 → 6.6 / 0.22 |

Pre-match reads alone pass in every market (−12.3%, −10.6%, −7.7%); lineup reads (60 fixtures) point the same way
with wider intervals. M1 prices lines it was not fitted to as well as the bookmakers' own consensus on those
lines, so the matrix extrapolates coherently. One audited week (9–15 Oct plus fixtures finished since); rerun
before stage 4 goes live.

**D35 — Stage 4 selection rule choices, and Romania's bookmaker gap (17 Oct).** Owner chose, for the
market-priced markets in the stage 4 bundle:
1. No minimum probability, as A5.2 tested.
2. Drop the Spix-based filters: the edge against the quoting book's own fair price, and the handicap minimum goal edge.
3. Rank picks within a fixture by value against the market, and price corners against the market in the same bundle.
4. First country: **Romania**. Picks only at bookmakers a Romanian bettor can legally use; the consensus keeps
   every book (more books, sharper consensus).

Finding (ONJN register of Class I licensees, onjn.gov.ro/licentiati-clasa-i, fetched 17 Oct). Of the 10 bookmakers
in our API-Football feed, only **Betano** (ro.betano.com) and **Betfair** (betfair.ro, sportsbook and exchange) are
licensed in Romania. Bet365's rights were annulled in 2015. Pinnacle, William Hill, BetVictor, Marathonbet, 1xBet,
Dafabet and SBO are not on the register.

API-Football's catalogue includes Superbet, Unibet, NetBet and 888Sport, but none of them appeared in its odds for
our fixtures since 16 Oct (raw archive). Betano appeared for 176 and Betfair for 159 of about 335 fixtures.

OddsPapi lists Superbet RO, Fortuna RO, Casa Pariurilor RO, Betano RO (marked as a clone of Betano's feed), MaxBet
RO, WinBet RO, Mozzart, NetBet, Unibet, 888Sport and the Betfair Exchange. Its free plan (250 requests a month)
cannot feed live picks.

Consequence: until a source for Romanian bookmakers is added, Romanian members' picks can only use Betano and
Betfair. Owner decision needed: the odds source for Romanian bookmakers.

*Update, same day.* Correction: across the whole odds archive (356 fixtures since 6 Oct) Betano is present for 324
fixtures and Betfair for 306; the "about half" above came from a partial sample. The owner set the Romanian book list
to **Betano and Superbet**. Superbet has no prices in our feed: none in any archived API-Football response since
6 Oct or any closing snapshot; asking API-Football explicitly for bookmaker 34 on 10 upcoming fixtures returned
none; the last Superbet prices were in a few UCL reads on 8–9 Sep. It counts as soon as a source provides it.

*Update, evening.* **API-Football stopped sending four bookmakers on 16 Oct around 09:00–15:00 UTC.** Across all
fixtures captured from 14 Oct to 16 Oct 15:00 UTC (213 fixtures) versus since (194 fixtures), appearances fell:
Betano 3,042 → 92, Betfair 2,889 → 97, SBO 2,670 → 54, Dafabet 2,582 → 60; Bet365, Pinnacle, 1xBet, William Hill,
Marathonbet and BetVictor are unchanged. For the 54 golden fixtures Betano went 54 → 43 → 4 → 0 within six hours
and has not returned. Published picks priced at Betano fell from 62–240 a day (6–15 Oct) to 17 on 16 Oct and
fewer than 10 on 17 Oct. Superbet and Unibet also came from API-Football earlier, which its support confirmed on 18 Oct
(coverage discontinued from about September 2026); the 8 Sep Superbet quote carries our API-Football corners key
(`totals_corners_over_under`). The Odds API (added 8 Feb, removed 9 Sep 2026) is not needed to explain them. Consequences: today
the feed carries no Romanian-licensed bookmaker; the bundle preview above uses 15 Oct prices, when Betano was
present; A5.2's best prices (Betano in 156 of 300 picks) are no longer flowing. Owner actions: ask API-Football
support whether Betano, Betfair, Superbet and Unibet coverage is coming back; the second odds source (OddsPapi)
becomes a dependency for Romania, not an option.

*Update, 18 Oct.* **API-Football support confirmed** that Superbet (34) and Unibet (16) coverage was discontinued
for the /odds endpoint across all our competitions (EPL, La Liga, Serie A, Bundesliga, Ligue 1, Championship,
Eredivisie, Primeira Liga, Belgian Pro League, Süper Lig, UCL, UEL, UECL) from about September 2026; both stay listed
in /odds/bookmakers without returning fixture data. So the catalogue does not show what is actually covered, and
Superbet prices for Romania need another source (after launch, D36). Betano, Betfair, SBO and Dafabet: still absent
at 10:26 UTC on 18 Oct (Betano 0, Betfair 0 in that day's captures; 16 and 20 on 17 Oct); support's answer on
these four is pending.

**Stage 4 bundle built (17 Oct, all off).** `SPIX_MARKET_ANCHOR=full` adds corners at each line's consensus to
stage 4; `SPIX_SELECTION_POLICY=market_value` applies the A5.2 rule to market-priced lines (eligible when the line
has a two-sided market price, the bookmaker is in the active set and the value against the market is at least 2%;
best line per market by value; the compiler ranks market-priced picks first by value, Spix-priced picks after);
`SPIX_BOOKMAKER_SET=romania` (`core/bookmaker_sets.py`) publishes picks only at Betano and Superbet, while the
consensus keeps every book. Golden preview with stages 1–4 on, recommended picks across 54 fixtures:

| Market | Today | Bundle, all books | Bundle, Romania set |
|---|---|---|---|
| Goals | 38 | 9 | 2 |
| Asian handicap | 47 | 20 | 0 |
| Corners | 33 | 7 | 3 |
| BTTS | 12 | 4 | 1 |
| 1X2 | 7 | 3 | 0 |
| Total | 137 | 43 | 6 |

Betano prices every market in all 54 fixtures, so the thin Romanian card is not missing data: one soft bookmaker
rarely beats the sharp consensus by 2% after its own margin. With Betano alone, the threshold sets the volume:
6 picks on 5 fixtures at 2%, 17 on 14 at 1%, 31 on 23 at 0% ("at least a fair price"). Only the 2% rule was tested
(A5.2, all books: 0% kept +2.5% at the close on 468 picks). Owner decisions before go-live: the Romanian odds
source (more books, more value found) and the published threshold.

**D36 — Romania launches on a fair-odds card; no bookmaker prices needed (17 Oct, owner).** No paid odds source
before launch (too expensive pre-launch), and since 16 Oct API-Football sends no Romanian-licensed bookmaker
(D35). So Spix publishes the fair price instead of naming a bookmaker: for each angle the market's fair
probability, fair odds and the minimum odds worth taking (fair odds × 1.02, the 2% value threshold A5.2
tested), for example "fair 1.85; worth it at 1.89 or better". Members check their own Superbet or Betano app.
The same numbers power Price Check (a member enters the odds their app shows: good price, fair, or overpaying)
and red cards ("don't take this below 1.70"). Spix's own take is shown beside the fair price, labelled as such.
- *Engine:* the fair probabilities come from the market anchors already built (stage 3 consensus, stage 4 M1 for
  goal markets, corners at the line consensus), from every bookmaker in the feed. The bookmaker-set rule
  (`SPIX_BOOKMAKER_SET=romania`) and value-at-a-named-book picks stay built but switched off until Romanian prices
  are available (API-Football restored, or a paid source after launch); the card then adds "Superbet has it at X".
- *Build next:* the fair-price card output (per fixture, the main lines: 1X2, O/U goals, BTTS, main handicap, main
  corners line); the rule for which angles to headline, decided with the owner (without bookmaker prices value
  cannot rank them; candidates are how decisive the market is, or how far it moved since opening); Price Check
  for singles.
- *Trade-off accepted:* the card says what a bet is worth, not where to place it.
- *Free source for Romanian prices found (19 Oct).* OddsPapi's free `/v4/historical-odds` (not billed; up to 3
  bookmakers per call, 5 s cooldown) returned live Romanian prices for UCL Fenerbahçe v Slavia Prague (20 Oct):
  Superbet RO 299 markets, last change 2 min before the call; Casa Pariurilor 122 markets, 10 min; Betano RO 215
  markets, 3 h. Finding OddsPapi's fixture ids costs 1 billable request per competition and date window (14 of 250
  used), so a weekly fixture list for 12 competitions is about 50 a month. Terms (oddspapi.io/legal/terms): no resale
  or redistribution as a standalone product; access can be ended at any time without notice; nothing on free-plan
  or commercial use. The Odds API has no Romanian bookmakers in any region (checked 19 Oct). Candidate add-on to
  the card ("Superbet has it at X"), after OddsPapi confirms in writing that showing prices in Spix is allowed.

**D37 — Launch EU-wide in English; build the Romanian version alongside (19 Oct, owner).** The fair-odds card (D36)
needs no country's bookmaker prices, so Spix launches across Europe rather than in Romania alone, in the manner of
Numbers Game (English, Europe-wide, Discord, tiers), but selling the real chance and fair price with a public
calibration record instead of a hit rate.
- *Language:* English only in production. The Romanian version is built as we go (all member-facing text and card
  output written so a second language can be switched on) and released later.
- *Coverage:* our 13 competitions (top 5, Championship, Eredivisie, Primeira Liga, Belgian Pro League, Süper Lig,
  UCL, UEL, UECL); every fixture has a fair price.
- *Rules from day one, every country:* name or link no bookmaker (changed by D38: only bookmakers licensed in the
  reader's country); no affiliate deals; no hit-rate or profit claims;
  18+ and "you can lose your stake" messaging; no paid advertising aimed at Italy (Dignity Decree); UK marketing
  follows the ASA's tipster guidance; the ONJN questions stay open for the Romanian release.
- *Business:* prices in euros; EU VAT charged at each customer's country rate through the One-Stop-Shop (Stripe can
  calculate it); a lower-priced entry tier is the owner's call (Numbers Game's starts at £3.99 a month).

**D38 — Bookmaker prices shown, only from books licensed in the reader's country (20 Oct, owner).**
- *Data:* the owner confirms that API-Football's bookmaker prices may be shown to paying members. (Their terms page
  could not be read here: HTTP 403 on 20 Oct.)
- *Rule (replaces D37's "name or link no bookmaker"):* the card may show and name bookmakers' prices for a bet, but
  only bookmakers licensed in the reader's country, and only where that country's rules allow it. Never an
  unlicensed bookmaker (1xBet, Pinnacle, SBO, Dafabet are unlicensed in most of Europe). Still no affiliate links
  or deals, and no hit-rate or profit claims.
- *Per-country lists from our feed today:* UK: Bet365, William Hill, BetVictor (UKGC register, active). Spain and
  Italy: Bet365, William Hill; Germany: Bet365 (third-party lists, to confirm on each regulator's register before
  use). Romania: none (Betano and Betfair are licensed but dropped by the feed on 16 Oct). Italy: no bookmaker
  names until the Dignity Decree's reach is checked. Romania: names only after the ONJN Class II answer.
- *Conditions before prices go live:* the reader's country is known (asked at sign-up, or a Discord role); A5.3
  confirms the prices shown are current; every price carries the time it was checked.

**D39 — A1 step 4 and A5.3 part 1: true close built; half the best prices were not on offer (20 Oct).**
- *Price reality (A5.3 part 1).* Method (`ops/price_check.py`, output `Research/price-check-2026-10-20/`): every pick
  the A5.2 market-price policy (value ≥ 2%) and the current selector make on the audited reads (latest read before
  kickoff per fixture and stage; 239 fixtures 9–19 Oct, 214 matched in OddsPapi) is checked against the quoting
  bookmaker's own timestamped prices (OddsPapi's free history): at the moment of the read, was its own price at least
  the quoted one (0.5% tolerance)? Market-price policy: 632 picks, 435 checkable (BetVictor is not in OddsPapi, 142
  lines are not in the bookmaker's history there, 51 fixtures unmatched). "Value at own price" counts a withdrawn or
  suspended quote as no bet; the consensus is still the read's own (partly stale) quotes, so it is indicative. (Sample
  corrected 22 Oct, D41: 538 checkable, 53% real; the readings below stand.)

| Slice | Checked | Real | Stale (median minutes since it moved) | Suspended | Value claimed | Value at own price | Still ≥ 2% |
|---|---:|---:|---|---:|---:|---:|---:|
| All | 435 | 54% | 107 (165) | 86 | +5.1% | +3.3% | 61% |
| Pre-match reads | 298 | 58% | 66 (217) | 53 | +4.9% | +3.4% | 63% |
| Lineup reads (~20 min before kickoff) | 137 | 45% | 41 (92) | 33 | +5.4% | +3.0% | 56% |
| Last 3 h before kickoff | 287 | 47% | 77 (95) | 74 | +5.3% | +3.0% | 57% |
| Goals / cards / corners | 171 / 94 / 61 | 65% / 72% / 59% | | 24 / 2 / 15 | | +2.1% / +7.9% / +1.9% | |
| Asian handicap | 87 | 18% | 24 | 45 | +5.7% | +3.0% | 22% |
| 1X2 | 20 | 20% | 16 | 0 | +3.4% | −2.1% | 20% |
| Pinnacle | 168 | 52% | 38 (76) | 43 | +6.4% | +5.0% | 62% |
| Betano | 139 | 58% | 40 (217) | 19 | +3.7% | +1.7% | 63% |
| Bet365 (Spanish site) | 78 | 68% | 18 (302) | 1 | +3.0% | +1.2% | 72% |
| SBO and Dafabet | 23 | 0% | 7 | 16 | | | |
| Goals, cards, corners at the main books | 317 | 68% | | | | +3.8% | 76% |

  The current selector's quotes: 60% real of 639 checked. Readings: about half the best prices API-Football showed
  were no longer on offer when we read them, and many had been withdrawn (Asian handicap alternate lines, Pinnacle's
  especially); the value does not vanish at the bookmakers' real prices (+3.3%, 61% still clear 2%; totals markets at
  the main books +3.8%, 76%); SBO's and Dafabet's quotes were never real.
- *Bet365 country sites.* API-Football's Bet365 prices match Bet365's Spanish, Italian, Greek and Dutch sites, not the
  UK or German sites, which price these selections lower: 2% of the 82 checked quotes were available there.
- *Proposals (owner decides, for stage 4 and A5.4):* (a) before a value pick is published, confirm its price on the
  bookmaker's own OddsPapi history (free; 3 bookmakers per call, 5 s each; about 10–15 picks a day) and publish only
  confirmed prices with the time checked (also D38's "checked at"); (b) until (a) exists: no best prices from SBO or
  Dafabet, and Asian handicap and 1X2 value only on the main line; (c) D38's UK list cannot use API-Football's Bet365
  prices.
- *True close (D18) built.* `data_platform/oddspapi.py` (shared client, market and line mapping; the Asian handicap
  market carries the home team's line, OddsPapi's "bookings" totals match our cards lines), `services/true_close.py`
  and `ops/true_close.py`: once a match is over, Pinnacle's last pre-kickoff prices for the pick's line (margin removed,
  proportional and power) and the pick's own bookmaker's last pre-kickoff price, in `extras["true_close"]`; a line whose
  last entry before kickoff is a suspension has no close (v2: Pinnacle's live lines end a median 1.2 minutes before
  kickoff; the inactive endings were lines withdrawn ~22 days earlier). API-Football's `closing_capture` is unchanged.
  The scorecard adds value at the true close (odds × Pinnacle's closing probability, power − 1) and true price CLV.
  First capture (20 Oct, picks published since the measurement boundary): 3,385 records, 2,737 with a close, 648
  without (line not in either history), 22 fixtures unmatched; Pinnacle's close a median 1.6 minutes before kickoff
  (p90 15); it differs from API-Football's closing consensus by a median 1.1 pts (p90 3.3); own-book closes for
  2,016 (Betano 762, Pinnacle 541, 1xBet 366, Bet365 287). 26 billable requests (fixture lists, two weeks × 13
  competitions). Scorecard of 20 Oct, each selection once: **value at the true close −2.0% (−2.8 to −1.0) on 774
  picks**, true price CLV +1.5%, against price CLV +1.8% and fair CLV +0.7% from API-Football's snapshot: measured
  against the sharp close, today's selector does not beat the market (as the stage 1 replay found).
- *Bookmaker weights (the step's original task):* D15's accuracy spread is 0.25%, so weighting barely moves the
  reference price; the problem is freshness, handled by the true close (closing) and proposal (a) (publication).
  Proposal: keep the median (equal weights) and close the weights task; owner to confirm.

**D40 — Owner's decisions on D39 (20 Oct).** All four approved:
1. *Daily true close:* `com.bettingrag.true-close` installed (10:30 local; about 13 billable OddsPapi requests a week).
2. *Bookmaker weights:* none; the reference stays the median across bookmakers. A1 step 4 is closed and **A1 is done**.
3. *Price rules for stage 4 and A5.4:* (a) confirm each market-value pick's price on the bookmaker's own history before
   it is published, with the time checked; this must exist before stage 4 goes live, because the main-line rule does not
   touch 1X2, whose best prices were stale rather than withdrawn. (b) Built behind `SPIX_SELECTION_POLICY=market_value`
   (`bookmaker_sets.UNCONFIRMED`, `line_selection._main_handicap_line`): no price from SBO or Dafabet, and Asian
   handicap value only on the main line (the home line whose median fair probability is closest to even); with the
   switches off the 54 golden fixtures are unchanged. (c) D38: API-Football's Bet365 prices are not shown to UK readers.
4. *Website restarted* on today's code and `.env` (15:39 local).

**D41 — True close repaired: OddsPapi errors had been recorded as missing prices (22 Oct).**
- *What went wrong.* The OddsPapi client handed back error answers as if they were price histories, and the true close
  read them as "no price". Of the 57 fixtures affected since 20 Oct (1,188 picks; found because a successful answer is
  always cached, so a request with no cached answer had failed):
  - *Betfair, 37 fixtures.* OddsPapi gives the exchange's (`betfair-ex`) history only on its own and for one outcome per
    request; asked together with other bookmakers it answered 400, and the bookmakers in the same request were lost too.
  - *"No historical odds found" (404), 8 fixtures.* William Hill has no OddsPapi history for some fixtures (QPR v Derby
    and 5 others; a 6th likely), nor did one Betfair outcome (Hoffenheim v Beşiktaş); the 404 failed the whole fixture.
  - *21 Oct evening, 8 fixtures (UCL, LaLiga; 141 picks).* Every request failed 2.5–2.75 h after kickoff except one;
    the same requests succeed now. The answer was not kept, so the cause is open (probe, see open items).
  - *4 Serie A fixtures, 20 Oct.* Failed for a reason not kept; the same requests succeeded on 22 Oct.
  Separately, 24 fixtures (450 picks) never matched an OddsPapi fixture and were retried every hour: Turkish letters were
  dropped instead of converted (Kasımpaşa against Kasimpasa; Beşiktaş, Fenerbahçe, Başakşehir, Gençlerbirliği), short
  names share no word with the full ones (Wolves, QPR, Köln against Cologne, Rennes against Stade Rennais), and Casa Pia
  v Santa Clara was published for 14:30 UTC and played at 19:30 (the only moved match among 4,087 settled picks).
- *Fixes* (`oddspapi.py`, `services/true_close.py`, `ops/true_close.py`, `ops/price_check.py`). Any answer other than 200
  raises `OddsPapiError` (never cached; its message has the status and code, never the URL, which holds the key);
  "rate limited" waits as told and retries; an error leaves the fixture's picks due for the next hourly run, and only
  3 days after kickoff is it recorded as unavailable with the error (`--recapture` redoes such records once a cause is
  fixed). A 404 counts as "no prices from that bookmaker" once the match is 6 h past kickoff, sooner it is retried
  (provisional until the probe). Betfair is requested alone per picked outcome (`oddspapi.histories`, now shared by the
  true close and the price check, and by price confirmation later). Names are compared in plain letters, and one team
  matching word for word is enough when no other fixture at that kickoff has it (on the cached lists: 23 of the 24 now
  match, the 24th through its settled kickoff; all 177 fixtures already captured map to the same OddsPapi fixture).
  The settled kickoff replaces the published one. An unreachable account check is reported without a traceback.
- *Repair.* The 16:30 UTC run matched all 24 fixtures: 353 closes. The 57 fixtures were recaptured: of their 1,188
  picks, 990 now have a close (829 before), 834 Pinnacle's (731), 798 the own bookmaker's (418); no Pinnacle close
  already recorded changed; 198 have none (the line is priced neither by Pinnacle nor by the pick's bookmaker). All
  measured picks: 4,087 records, 3,357 with a close (Pinnacle 2,692, own bookmaker 2,802), 730 without. Scorecard of
  22 Oct: **value at the true close −2.0% (−2.8 to −1.1) on 939 picks** (774 on 20 Oct), true price CLV +1.4%; the
  conclusion of D39 stands.
- *Price check (A5.3 part 1) corrected.* The same Betfair failure and the name matching had shrunk D39's sample: rerun on
  the same 632 market-policy picks (`Research/price-check-2026-10-22/same-picks-as-20-oct/`), all 239 fixtures match
  (214) and 538 picks are checkable (435). **Real at the read 53% (54%)**; value claimed +4.8%, at the bookmakers' own
  prices +3.0% (+3.3%); 60% still clear 2% (61%). By market: Asian handicap 17% real (18%), 1X2 26% (20%), goals 61%
  (65%), cards 73% (72%), corners 64% (59%). By bookmaker: Pinnacle 53% (52%), Betano 56% (58%), Bet365's Spanish site
  61% (68%; 2% at its UK and German sites, as before), SBO and Dafabet 0%. The current selector: 60% real of 802 (639).
  D39's readings and D40's decisions stand. A rerun over everything audited to 21 Oct (259 fixtures, 713 picks,
  `Research/price-check-2026-10-22/`) gives 52% real of 572.
- *For price confirmation (D40 (a)).* OddsPapi's pre-match history is close to live for Pinnacle (latest entry 72 s old,
  2 h before Bournemouth v Milan); Betano's latest was 21 minutes old, 1xBet's 11, Bet365's 33. The history records
  changes only, so that is either an unchanged price or slower polling: to settle before confirmation relies on it.
  A request narrowed to one outcome works for up to three bookmakers (7 kB instead of 3–7 MB per request).
  Confirmation must bypass the client's permanent cache, or the true close would later read a pre-kickoff copy.

**D42 — Price confirmation built; OddsPapi's schedule and the post-match probe (23 Oct).**
- *How fresh OddsPapi is (to settle D41's question).* OddsPapi records **changes only** and checks each bookmaker on
  its own schedule. On Juventus v Rennes and Bournemouth v Milan (22 Oct), in the last 3 hours: Pinnacle every few
  seconds, 1xBet about every 3 minutes, Bet365's Spanish site about every 6, Betano every ~10; each Betano check changed
  100–200 of its ~500 prices, so its 20–56 minute gaps are checks OddsPapi missed, not prices that stood still. Across
  858 cached histories (8–22 Oct), OddsPapi had seen the bookmaker within 30 minutes of a read moment, in the last 3 h /
  6–3 h / 24–6 h before kickoff: Pinnacle 98% / 93% / 57%, Betano 73% / 66% / 34%, Bet365 (ES) 77% / 69% / 44%, 1xBet
  84% / 78% / 76%. Far from kickoff every bookmaker's records are hours apart (Pinnacle too), where prices move less,
  so a gap there does not prove a missed check (`Research/price-confirmation-2026-10-23/`).
- *Post-match probe (D41 open item).* Every 10 minutes from 16:17 UTC to 23:11 on two 22 Oct matches: no error up to
  the end, 6.4 h after Juventus v Rennes's kickoff and 4.2 h after Bournemouth v Milan's (the only failures were "rate
  limited" during our own recapture; the market counts did not change after the rewrite). About 2 h after kickoff OddsPapi rewrites the history (2 h 05 and
  2 h 01): the added markets are in-play only; Pinnacle's markets with pre-kickoff prices are unchanged (106 before,
  106 after; Bournemouth v Milan 103). The 21 Oct evening failures
  (2.5–2.75 h after kickoff) did not recur at the same point; their answers were not kept, so their cause stays
  unknown, and since D41 such an error is retried rather than recorded. `DUE_AFTER` (2 h) and `SETTLED` (6 h) stay.
  Two of 22 Oct's "No historical odds found" (William Hill on Celtic v Celta, one Betfair outcome on Juventus v Rennes)
  are re-asked to 04:00 UTC to see whether such an answer ever turns into prices. Soft bookmakers' rewritten
  histories have slightly fewer markets with pre-kickoff prices than 27 minutes before kickoff (Betano 214 against
  227): open item.
- *Built* (`oddspapi.py`, `services/price_confirmation.py`, `rendering/match_read_dispatch.py`). `OddsPapiClient.fresh`
  asks without reading or writing the cache; `oddspapi.last_seen` is a bookmaker's newest record on any line. For a
  stored read made under `market_value` (the read's own switch record decides), every recommended result is checked
  before compilation against the quoting bookmaker's full history as it is now (one request per three bookmakers per
  fixture; free; about 5 s apart): **confirmed** (its price now is at least the quote, 0.5% tolerance) keeps the quote;
  **repriced** (shorter, but the value at it still clears the selection's 2%, owner 22 Oct) publishes at the
  bookmaker's own price, with value and fair probability recomputed from its own prices now; anything else is a
  **no-bet** (price gone, line suspended or not listed, bookmaker not seen within `MAX_AGE`, bookmaker or match not in
  OddsPapi, an exchange (commission not modelled yet), or an OddsPapi error). The evidence (prices, when the price was
  set, when the bookmaker was last seen, when checked) goes to `context["price_confirmation"]`, for a "checked at" time
  on the card (D38). Fixture lists come from their own cache (`Index/oddspapi/confirmation`), so the true close keeps
  fetching its lists after the matches; one client per worker run keeps OddsPapi's 5 s cooldown across fixtures.
  Previews and shadow runs make no request. Not live: nothing changes until stage 4 sets `market_value`.
- *Replay on the price check's picks* (8–21 Oct, market policy, SBO and Dafabet left out as at stage 4: 670 picks;
  each read checked against the history as it stood then). Published (confirmed + repriced) by freshness limit:
  15 min 186 (Betano 49 of 236), 30 min 224 (69), 60 min 264 (89), no limit 339 (138). With no limit the rest are
  no-bets for price gone 100, suspended 89, not listed 75, match not in OddsPapi's lists 32, bookmaker not carried 22,
  exchange 13. Was a price confirmed from an older record real? Share still on offer at the bookmaker's next check
  after the read: OddsPapi's last check within 30 minutes 91% (190 picks), 30–60 minutes 83% (35), over an hour 86%
  (72); without confirmation about half the best prices were real at the read (D41). **Owner decides `MAX_AGE`**
  (30 minutes now): a limit trades about a third of the picks for a few points of reliability.

**D43 — API-Football's "Betfair" is Betfair's sportsbook, not the exchange; the exchange-commission step is dropped (23 Oct).**
- *Evidence.* Median 1X2 margin in our archived API-Football odds since 19 Oct: Betfair 7.1% more than 24 h before
  kickoff, 6.8% at 3–24 h, 6.9% in the last 3 h (1,383 captures); goals O/U 2.5 6.6%. Betfair Exchange's closing 1X2
  margin in football-data is 0.6% (6,876 matches; its early prices 3.7%), Betfair's sportsbook 8.1% at the close
  (5.8% early). In the 22 Oct price check, OddsPapi's exchange (`betfair-ex`) price at the read was above our Betfair
  quote on 30 of 43 picks (3 equal; median +1.9%), as an exchange beats a sportsbook before commission.
- *So.* No exchange price reaches selection, so there is no commission to model: A5.3 goes straight to evidence-based
  labels. `oddspapi.BOOKS` maps "Betfair" to `betfair-ex`, which is wrong: the true close of Betfair picks used the
  exchange's prices, the price check's Betfair rows (13 market-policy picks, 43 current) compared sportsbook quotes with
  the exchange (its "81% real" is not evidence), and price confirmation turns Betfair picks down as "exchange" (13 in
  the replay). OddsPapi lists Betfair's sportsbook only as Betfair ES and Betfair IT (`betfair.es`, `betfair.it`, both
  clones of one feed `betfair-spb`); no Romanian or UK site. Next: a free pilot, as for Bet365 (20 Oct), comparing
  API-Football's Betfair with `betfair.es` / `betfair.it` at the same moments; map to it if one matches, else mark
  Betfair not carried (price confirmation then fails closed on Betfair picks, the true close falls back to
  API-Football's snapshot). Betfair is one of the two Romanian-licensed books in the feed (D35), so this matters for
  stage 4's `romania` set.
- *23 Oct, after the pilot.* OddsPapi's Betfair sportsbook feed (`betfair-spb`, parent of Betfair ES and IT) answers
  403 RESTRICTED_ACCESS on our plan, and `betfair.es` / `betfair.it` answer 404 "No historical odds found" on Udinese v
  Lecce, Osasuna v Racing Santander and Juventus v Rennes; a clone site can have its own history (Betano RO: 264
  markets, as Betano). Nothing to compare with, so Betfair is not carried (`oddspapi.BOOKS`); the exchange code path
  stays for a future source. The scorecard's true price CLV leaves Betfair picks out (no own close).

**D44 — A5.3 confidence labels: high means the market and Spix agree; until Spix earns it, how firm the market is
(23 Oct, owner).**
- *The percentage* a member sees is the chance this bet wins in this match. It is the published fair probability,
  unchanged by this step. Calibration is the check behind it, not what it says.
- *The label* is high or low:
  - **High:** the market and Spix agree it is a good bet.
  - **Low:** still a good bet against the market's price, but less sure.
  - The label never changes which bets are published.
- *Spix's vote counts market by market,* once that market passes a check: picks where Spix agrees keep more value at
  the close and are no worse calibrated. The list of such markets starts empty and changes only by an owner-approved
  decision here. Corners (c = +0.49, 23 Oct) is the first candidate.
- *Until then, the owner chose "market firmness" labels* over no labels:
  - **High:** the bookmakers agree closely on the line (M3) and the price is fresh (price confirmation's
    `bookmaker_seen_at`, from stage 4).
  - **Low:** scattered bookmakers, or an old or unknown price.
  - Firmness cut-offs ship only if high beats low at the close on the audited picks, confirmed on a held-out week.
    If not, the result comes back to the owner.
- *Replaces* `confidence_from_edge`, whose inputs are Spix's own numbers (D30: mostly error). D30's sample size and
  uncertainty width are left out until a market earns Spix's vote.
- *Build:* behind `SPIX_CONFIDENCE_LABELS` (`edge` default, `evidence`), its own rollout stage after stage 4.
- Design: `docs/superpowers/specs/2026-10-23-a5-3-confidence-labels-design.md`.
- *Built and checked 23 Oct* (plan `docs/superpowers/plans/2026-10-23-a5-3-confidence-labels.md`): see the finding of 23 Oct.
  The Match Read compiler ranks a fixture's picks on the label an evidence label replaced (`confidence_evidence.edge_label`),
  so labels never change which three picks a read publishes (the legacy ranking puts confidence first).

**D45 — Stage 4 settings: prices up to 60 minutes old, 2% value, every bookmaker (28 Oct, owner).** The owner took
the recommendations made from the 28 Oct stage 4 replay (9–27 Oct, histories downloaded; Findings):
- *Freshness limit* (`price_confirmation.MAX_AGE`): **60 minutes**, was 30. In the replay it publishes 58 confirmed
  picks at all books against 49 at 30 minutes, worth +1.7% against +1.6% at the close. No limit (71 picks, +2.8%) was
  not taken: prices seen more than 30 minutes before the read were still on offer at the bookmaker's next check less
  often (88% against 95% for fresher ones, confidence age study of 28 Oct). That study splits at 30 minutes only, so
  the 31–60 minute prices the new limit admits are in its 88%; their own rate is not measured.
- *Value threshold* (`line_selection.MARKET_VALUE_MIN_EV`): **2%**, unchanged. It is the threshold A5.2 tested and
  the same 2% as the card's "worth it at" price (D36).
- *Bookmakers:* **every bookmaker in the feed** (about 2.6–3.7 confirmed picks a day). `SPIX_BOOKMAKER_SET=romania`
  stays off, as D36 decided, until Romanian prices exist. With it on, the replay leaves about 1 a day, Betano only.
  The stage 4 row had still listed it in the bundle. Stage 4 is therefore two lines in `.env`:
  `SPIX_MARKET_ANCHOR=full` and `SPIX_SELECTION_POLICY=market_value`.
- *OddsPapi key:* the owner rotates it before stage 4 goes live, because price confirmation depends on it (done 28 Oct). The
  match-read worker and the true-close job load `.env` on every run, so a new key needs no restart.
- *Labels:* the confidence labels' own freshness cut-off stays at 30 minutes (`confidence_labels.fresh_minutes`; the
  age study supports 30). Labels are a later stage (D44), and when they go live a price seen 31–60 minutes before
  publication is published but labelled low.

**D46 — The matchday card shows the pick first and opens the rest in place (29 Oct, owner; reverted the same day,
D47).** From three mockups
(open in place, tabs, lean card with a match page), shown again with more room and colour, the owner chose open in
place and asked for it on the local website, easy to revert, with team names opening Research and the mockup's
colours. Built in `Scripts/web_app/static/app.js` (`_createHubFixtureCard` and `hub*` helpers) and `style.css`
(`.hub-*`):
- *By default:* kickoff, both teams (each name opens the team's Research page, matched by crest file, else exact
  name; the Match Read page's title names do the same), the Spix pick with its confidence label, "worth it at" (the
  marked figure) and the best price found, add to slip, the briefing's first sentence, four tinted tiles, the status
  and "View Match Read". A no-bet card says the match was assessed and no price is worth taking.
- *Tiles, one open at a time:* Fair prices (the market's home / draw / away bar; every main line's fair odds and
  "worth it at"; Price Check on the existing endpoint, verdicts good price / fair / overpaying); Stats and form
  (projected goals, the briefing points, each team's last five at the venue, season figures per match from
  Research); Spix vs market (per line, Spix's own probability beside the market's, and the widest gap); Head to head
  (the last five meetings in league and European seasons both teams played since three seasons back, from Research
  match logs).
- *The pick's own fair price:* most picks are off the main lines, so the card selection now carries `fair_price`
  (`fair_prices.selection_fair_price`: the same stored prices, at least two bookmakers, a handicap on its own side's
  line); none for cards or shots, where the card shows the price found. Website restarted 29 Oct for it (engine
  switches unchanged: stages 1–3).
- *Colours* as approved in the mockup: section tints and red for lost form games use washes DESIGN.md reserved for
  meanings (noted there).
- *Revert:* checkpoint commit 6558b07 is the board before; `git revert` of the build commit undoes it (restart the
  website to drop `fair_price`, which the old card ignores). Meanwhile `/app?card=classic` shows the previous card.
- *Not done:* the Discord card and the Romanian text (D37), the headline rule and the Price Check band (owner, D36).

**D47 — The D46 card is reverted; the owner designs the card to ship (29 Oct, owner).** Seen in the browser, the
owner did not like how it looked and asked to go back to the previous card and for a Claude Design canvas of the
D46 card, to rework it themselves and hand back the final version to ship. The website shows the board's card as at
checkpoint 6558b07 again (website restarted; engine switches unchanged). The canvas,
https://claude.ai/artifact/42uHr5PkvDH9jxcyrvdDxP, holds the D46 card as built, with the real Saturday 31 Oct
content (Manchester City v Brighton in every state; a no-bet card): a starting point, not a decision. The build stays
in git (6e3de3c) for reuse: the pick's own fair price (`fair_prices.selection_fair_price`, a card selection's
`fair_price`), Price Check wiring, team names opening Research, the head-to-head and form helpers and their tests.
When the owner's design comes back: build it as a checkpoint commit before and one revertible commit after, with a
way to compare (D46's `/app?card=classic` pattern).

**D48 — New logo: a text-only "spix" wordmark with a football for the dot on the i (29 Oct, owner).** The owner
did not like the picture logo and asked for text only: lowercase "spix", letters of slightly mismatched height, the
dot on the i a football that will animate; playful yet trustworthy (sharp, honest, calm). Explored in
https://claude.ai/artifact/Nj3bB4vjm9pdEFmThZdVxZ (three designs × eight fonts, three rounds). Chosen for the
website: the "Landing" design (the last frame of the ball's drop: the i slightly squashed, its neighbours leaning
away) in Fraunces (144pt SuperSoft Bold, SIL OFL), a classic black-and-white football drawn round, in the Pitch
colours (white letters and ball on turf green), with the whole header turf green in both themes. The ball drops
and bobbles onto the i only when the user changes page, never on a loop, and never with reduced motion. Discord
avatar: the full name on a turf tile. Colours: `docs/brand/color-palette.md`. Built as a checkpoint commit before
and one revertible commit after, with `?logo=old` to compare.
- *Built (29 Oct):* the wordmark is fixed SVG shapes from the real Fraunces outlines (no font load), inlined in all
  five pages (`index.html`, methodology, privacy, terms, responsible gambling); `docs/brand/logo/build_logo.py`
  rebuilds it and the other files there (white and ink wordmarks, `spix-discord-avatar.png`). `logo.js` plays the
  drop on an in-app page change (`router.go` with a previous page) and on a page load that came from another Spix
  page; not on a first visit, a typed URL, a reload, with reduced motion or with the old logo
  (`Scripts/tests/test_logo_drop.js`). Header colours are `--tb-*` tokens; browser bar colour turf.
  Checked on the live site (desktop and phone, light and dark, the drop on and off as intended, no page errors).
- *Compare / revert:* `/app?logo=old` shows the old header and logo for the browser session (`?logo=new` returns);
  checkpoint 1d3215c is the site before; `git revert` of the build commit undoes it (no restart needed).
- *Not done:* the bot's Discord avatar is uploaded by the owner (Developer Portal); the favicon still has no logo
  icon (the site had none before either).

**D49 — `docs/identity.md` is the reference for what Spix is; the main selling point changes (1 Nov, owner).** The
owner felt the fair-price check had become the main selling point and was too boring for that. Their direction: Spix
is a hub that makes picking bets convenient. A casual bettor builds their own parlay from Spix's recommendations in a
few minutes, stays in charge of the choices, and does not care which bookmaker is 2% better. "Know the real odds.
Never overpay." is retired as the main selling point. The honesty rules stay, and the scorecard stays the yardstick.
- *Precedence:* `docs/identity.md` decides what Spix is, who it is for and why they pay; this tracker still decides
  the engine plan. `PRODUCT.md`, `docs/spix-overview.md`, `docs/spix-marketing-brief.md` and the "What Spix Sells"
  page are out of date on this until updated.
- *Effect on the plan:* not yet changed; the identity's open questions come first. The biggest is what counts as a
  recommendation: the stage 4 preview gives 22 picks on 54 fixtures and no Asian handicaps, and stage 3 published no
  1X2 or over/under 2.5 pick at all (585 selections to 1 Nov), so a value filter alone cannot supply several options
  per match.

**D50 — First answers to the identity's open questions (1 Nov, owner).** Recorded in `docs/identity.md`.
- *Recommendations:* two lists per match across markets, Most likely (what the engine thinks is likely to happen) and
  Value (where Spix thinks the price is good). Up to three and up to two is a working default, not the owner's number.
- *Prices:* one typical price across bookmakers, no bookmaker named, so D38's licensing rule is met by naming none.
  Agreed with the D39 finding that about half of the best prices checked were not really on offer: the median is
  steadier than the best price. It is computed from the whole feed, including books not licensed in the reader's
  country. A chooser of country and popular bookmaker may come later; it needs per-country lists (only the UK is
  done, D38) and API-Football's Bet365 prices are not the UK site's (D39).
- *Parlay screen:* the combined chance once, in plain words, no other warnings.
- *Membership:* free and paid, 25 euros a month for now. This replaces Rookie, Tipster and Whale when built.
- *Home:* the website. The Discord link is still open; the proposal is in the identity file.
- *Dropped from the launch offer:* Price Check and the Ledger, kept for serious users later.
- *Free tier (owner, same day; can change):* browse every match, plus one full Match Read with its recommendations a
  day. Paid: all recommendations and the bet builder.
- *Discord link (owner, same day):* the website is where people build bets, Discord where they talk about them. One
  account, the role follows payment (`web_app/stripe_webhooks.py` already assigns it), one-tap sharing of a bet to
  Discord, Discord posts link back to the match. Later: building bets inside Discord, and community selections.
- *Still open:* the public line (owner). The build order was not decided: stage 4 stays earliest Tue 3 Nov, subject to the Mon 2 Nov scorecard, and the recommendation layer is
  proposed to follow it.

**D51 — The bet builder allows legs from the same match (2 Nov, owner); method proposed, not built.** The owner had
wanted one leg per match because legs from one match affect each other, and accepts that the builder needs them. The
total and the combined chance must then not come from multiplying. Proposed by leg type, measured in the finding below:
- *Goal markets (result, totals, both teams to score, handicaps, correct score):* one score grid fitted to the market
  for each match, counting the scorelines where every leg wins.
- *Goals with corners or cards:* multiply, then apply a small factor measured from past matches.
- *Player legs in the same match as another leg:* no total shown until tested.
- *Legs that cannot both win:* blocked. *A leg already covered by another (Over 1.5 with Over 2.5):* counts once.

**D52 — The recommendation layer moves up to now (3 Nov, owner).** Stage 4 alone leaves most matches with no pick (13
of 18 on 3 Nov), which suits unit bets but not the casual bettor in `docs/identity.md` section 2. The owner wants
each match to be something to browse: what Spix would take in each market, with the freedom to take anything else.
Design: `docs/superpowers/specs/2026-11-03-recommendation-layer-design.md`.
- *Shape:* per match, Most likely (up to 3) and Value (up to 2, the stage 4 picks unchanged), then "Explore the
  match": Result, Goals, Both teams to score, Handicap and Corners, each with Spix's suggestion marked, a line stepper
  and Add on every priced option.
- *Numbers:* the market's fair chance and a median typical price from the stored reads (`fair_prices`, every half
  line); no engine change and no engine switch, so it can ship before the Mon 9 Nov scorecard without touching the
  stage 4 measurement. A display switch `SPIX_RECOMMENDATIONS` (off by default). Cards and shots on target are left
  out until stage 6 and the card settlement fix.
- *Measured:* the Most likely options of the last read before kickoff are logged and settled as their own cohort.
- *Open (owner):* same-match goal legs in this project or later (D51); "worth it at" in place of the typical price on
  Value picks; who designs the look (Claude Design, as D47, or mockups first). Stage 5 and 6 dates are unchanged.

**D53 — The owner approves the recommendation layer (3 Nov) with three answers.** Design as written in
`docs/superpowers/specs/2026-11-03-recommendation-layer-design.md`, plus:
- *Same-match legs:* included for goal markets only (result, goals, both teams to score, handicap), priced from the
  score grid stage 4 fits to each match's prices (D51). Corners with goals waits for D51's measured factor; until
  then a goals leg and a corners leg from one match are refused with a plain line.
- *Value picks* show "Worth it at X or better" (`fair_prices` minimum odds, no bookmaker named), not the typical
  price.
- *The look:* Claude mocks 2–3 versions side by side with real matches from stored reads; the owner picks one before
  the build. Checkpoint commit before each visual change, real-data screenshots before calling it done.

**D54 — Cards work that does not change picks starts now (3 Nov, owner).** The stage rule (D26, D29) still holds:
nothing here changes published picks before Tue 10 Nov.
- *a)* Add API-Football `/fixtures/events` to the daily refresh (agreed 24 Oct) and backfill card events from 20 Sep
  over several days, within the daily request budget.
- *b)* Settle cards the bookmakers' way (a straight red counts 2) and reapply it to all past rows so the stages stay
  comparable.
- *c)* Rerun the A4.2 calibration study this week.
- *d)* Build A5.4 (corners and cards priced against the market; the cards reference is Pinnacle alone or no cards
  picks) behind its switch, off, with a golden preview.
- *If the calibrators fail again,* stage 5 has nothing to ship and A5.4 may go live Tue 10 Nov instead of Tue 17 Nov.
  The owner decides after the rerun.

**D55 — Landing page: the sample picks are labelled "Example" (3 Nov, frontend).** Before launch, every made-up
pick on the landing preview says it is an example: the hero demo's head reads "Arsenal v Chelsea · Example", and each
of the two sample lists under "Two lists on every match" has the line "Example: Arsenal v Chelsea" (the research
sheet already said "Example match"). `landing-preview/serve.py` takes a port (`serve.py 8011` for the frontend
worktree). Revert: `git revert` of this commit; checkpoint 961c416 is the page before.
- *Found, not changed (owner):* the samples show things the recommendation layer will not have at launch: a cards
  leg and a player leg ("Under 5.5 cards", "Arsenal striker to score"; cards and players are out of v1, D52),
  Most likely at 1.20 (v1 needs a typical price of at least 1.30), and Value picks with a typical price, where v1
  shows "Worth it at X or better" (D53).

**D56 — Recommendation layer data block built, behind its display switch (3 Nov, backend branch).** Plan tasks 1–2:
`Scripts/data_platform/recommendations.py` and `fair_prices.typical_price`; the card's new `recommendations` key is
the `recommendations.v1` block when `SPIX_RECOMMENDATIONS=on`, else null. Calls the builder made (spec section 7):
- *Never the same bet twice in Most likely.* Two goal-market options that win on exactly the same scorelines (a team
  −0.5 and that team to win) count as one; the likelier stays. Found on real data: Lask Linz v Slovan listed both.
- *Handicap options say `side: "home"/"away"`,* each with its own handicap, so the slip's score grid needs no mapping.
- *The why sentences* read the card's metrics, which under stage 4 are the market's goal model; "Spix expects about
  3.3 goals" therefore states the published projection. The owner signs off the copy.
- *Real data, latest read of each 3–4 Nov UCL/UEL fixture (19):* all 18 priced fixtures get 3 Most likely options,
  with 47–57 options and 4–5 suggestions each; Viking v Sabah (no prices) gets an empty block. Villarreal v PSG:
  "Both teams to score" 71%. One Value pick (Bodo/Glimt v Lille, "Over 10" corners, worth it at 2.11). Most likely
  sits near the 1.30 price floor (Galatasaray v Stuttgart: three options at 75%, 1.30): a tuning question once the
  ledger has results. Blocks saved for the mockups in `Research/recommendations-blocks-2026-11-03/blocks.json`.

**D57 — Landing page: headline B, and sample picks that match the first version (3 Nov, owner).** From four
headlines side by side (https://claude.ai/artifact/BP7SGaHdh2oDj1f6vQfLtd) the owner chose B: "Your bet, without the
homework." (two fixed lines, "Your bet, without" / "the homework."), with the sentence "Form, team news and what Spix
recommends on every match, in one place. Keep what you like and build your own bet in minutes." The browser title and
the meta description follow it. The owner also asked for the samples to show only what v1 will have (D52, D53):
- *Numbers:* one score grid for the example match (Arsenal 1.6, Chelsea 1.3 goals, Spix's "about 2.9"); typical
  price about 5% under the fair price; "worth it at" from `fair_prices.minimum_odds` (2%) of the chance as shown (55% gives 1.86; corrected from 1.85 on 3 Nov).
- *Most likely (3, at 1.30 or more):* Arsenal +0.5 69% 1.38, Over 8.5 corners 62% 1.54, Both teams to score 58% 1.64.
  Gone: Over 1.5 goals (79% would price about 1.21, under the floor), "Arsenal or draw" (double chance is not a v1
  market; Arsenal +0.5 is the same bet), Under 5.5 cards (no cards in v1).
- *Value (2):* Over 2.5 goals 55% "Worth it at 1.86 or better", Over 9.5 corners 52% "Worth it at 1.97 or better";
  the player leg is gone.
- *The demo's bet:* Arsenal +0.5 with Both teams to score, two goal legs from one match, "about 2 in 5" from the grid
  (the legs' chances multiplied would say 40%, the grid 42%). The demo now drops the corners leg, since corners and
  goals from one match can't be combined yet. No total price: the same-match total is still open (plan task 5), so
  the slip says "Check the price for both in your bookmaker's app." The "why" drawer explains Arsenal +0.5.
- *Copy:* Most likely now reads "The bets most likely to land, at a price that still pays", not "what Spix's
  statistical models say", because v1's chance is the market's fair chance (spec section 4).
- *Revert:* `git revert` of this commit; checkpoint 1e510ef is the page before.

**D58 — A5.4 cards takes the Tue 10 Nov slot (3 Nov, owner).** The calibrators failed again (A4.2 rerun 3 Nov), so
stage 5 has nothing to ship. A5.4 goes live on Tue 10 Nov if it is built with its switch off and previewed by Sat 7
Nov, and Monday's scorecard shows no fault with stage 4; otherwise 17 Nov. Plan:
`docs/superpowers/plans/2026-11-03-cards-work.md` (6 tasks, A5.4 first). What the data showed while planning:
- *No cards pick has been published since 17 May.* Reads since 25 Oct (1,170): no profiled referee 484, no prices 472,
  conviction too thin 103, value too low 83. So A5.4 adds cards picks, and "no cards picks" (D54 d's alternative) is
  today's state. The plan prices cards from **Pinnacle alone** and does not apply the referee guardrail to a line
  priced that way (builder's calls, for the owner to confirm). Shots on target: no prices in any read.
- *Published picks already settle cards the bookmakers' way* (`yellow_1_red_2_max_3_per_player`, from player
  statistics). Only the studies count a straight red as one; they recompute on each run, so D54 (b) is a change to
  `calibration_data.fixture_outcomes`, with no stored row to re-grade.
- *Player statistics agree with the events rule* on 97.6% of 19,357 matches with card events (94.3% of the 3,427 with
  a red). The events (D54 a) are kept for checking and modelling, not needed to settle. The backfill is about 540
  requests (536 matches finished 20 Sep–3 Nov), then about one per finished match a day.
- *Migration numbers:* `0010` is the events table; the recommendation layer's ledger takes `0011`. The table is
  `fixture_match_events` (3 Nov, task 6): the player-history staging database already has a `fixture_events` of
  its own, with another layout, and is built from the platform's tables.

**D61 — A5.4 cards: the owner's three answers, and the plan revised (3 Nov, owner).** After a second read of this
tracker the cards plan (`docs/superpowers/plans/2026-11-03-cards-work.md`, now 7 tasks) goes live on 10 Nov for
cards only; the rest of A5.4 (bets to skip, labels, bookmakers by country, how Spix's own view is shown) stays at
stage 6 (D33). The owner's answers:
- *Spix's own view on cards:* as stage 4. Cards publish Pinnacle's chance; Spix's own number is kept in the data and
  nothing new is shown. How to show Spix's view when it disagrees stays open for stage 6.
- *Referees:* the profiled-referee guardrail does not apply to a cards line priced from Pinnacle, since the published
  chance is Pinnacle's, not Spix's referee-based number; the profile guardrails stay. The referee belongs in Spix's
  own model, which keeps being improved: today's referee modifier, then D1 (the fitted referee effect) in A6's cards
  model.
- *Recommendation layer:* option (b). The Value list leaves out picks from markets outside the layer (cards, shots on
  target) until cards join it. The picks are still published on the card.

Calls the builder made in the revision:
- *Price confirmation re-checks Pinnacle for a Pinnacle-priced pick* and fails closed. Our Pinnacle copy is a median
  130 min old in the last 3 h before kickoff (A1.4), and with one reference book a stale price could fake the value.
  The pick needs Pinnacle seen within 60 min and 2% value against its current fair price, which becomes the
  published chance.
- *The replay judges on price as well as results:* value at Pinnacle's closing price, the over/under split (expected
  mostly unders at the softer bookmakers, as Pinnacle also overstated overs on 9–22 Oct), and how many picks held
  against Pinnacle's real price at the read.
- *The go-live note carries A5.4's gate* (calibration error ≤ 3 pts, closing value at least neutral, over 4+ live
  matchweeks), so the first verdict is early December.
- *The events backfill* (~540 requests) fits in one quiet day, after the owner's go with the day's remaining count.

**D62 — A5.4 cards is built and ready for Tue 10 Nov, switch off (3 Nov, backend branch).** Cards plan tasks
1–5 (`docs/superpowers/plans/2026-11-03-cards-work.md`, D58, D61). What ships with the merge changes no published
pick: the switch `SPIX_CARDS_REFERENCE` defaults to `off`, and the pinned `golden_snapshots check` prints "no changes
across 54 fixtures".
- *Evidence:* the replay on stored reads (Findings, "A5.4 cards replay", 3 Nov): 165 pre-match picks from 498
  fixtures, 119 kept by the Pinnacle check, value at Pinnacle's true close +7.7% (+6.2 to +9.2); stated 62.8%, won
  60.2% (−11.1 to +5.9).
- *Golden preview* (`SPIX_CARDS_REFERENCE=pinnacle`, baseline `off`, on the live switches): no pick changes in any
  market, because the 15 Oct recording has no Pinnacle cards prices (44 of 54 fixtures have cards prices, from Betano,
  Bet365 and 1xBet only). The preview confirms the other markets do not move; the replay is the cards evidence.
- *Expected volume:* about one pre-match cards pick per four matches after the Pinnacle check (119 of 498), many more
  than stage 4's goal-market and corners value picks; the compiler ranks them with the other market-priced picks by
  value, at most three per match.
- *Go-live (owner, Tue 10 Nov, only if Monday's scorecard shows no fault with stage 4):* add
  `SPIX_CARDS_REFERENCE=pinnacle` to `.env`, then restart the website. The Match Read worker starts every 10
  minutes and loads `.env` each time. Fallback: remove the line (or set `off`) and restart.
- *Gate (A5.4, Open items):* published picks' calibration error ≤ 3 pts and value at the close at least neutral over
  4+ live matchweeks, so the first verdict is early December. The scorecard grades cards on the bookmakers' rule
  already (`settlement_policy`).
- *Watch:* the settlement rule at each quoting bookmaker (the replay grades Betano and Bet365 as yellow 1, red 2, at
  most 3; a bookmaker that counts more would make its unders look like value); the share of cards picks the Pinnacle
  check drops (`reference_*` reasons in `price_confirmation`).
- *For the merge checks:* pin `SPIX_CARDS_REFERENCE=off` with the other switches. *For the frontend:* the
  `recommendations.v1` Value list now leaves out cards and shots-on-target picks (D61); the shape is unchanged.
**D63 — The recommendation layer's look: version B, tiles (3 Nov, owner).** Plan task 3. Three layouts were mocked on
one canvas (https://claude.ai/artifact/JuLV2x1g6Qvp7aDPo1zsKF) from the stored `recommendations.v1` blocks of 3 Nov.
The matches were Bodo/Glimt v Lille (the only Value pick, 13:12 read), Villarreal v PSG (none) and Viking v Sabah FA
(no prices). Each version had the board card, the match page on a phone and on desktop, a working line stepper, and
Add into a slip. The owner chose B:
- *Most likely:* swipeable cards on a phone, a row of cards on desktop. Each card has the market, the pick, the
  chance in words with the %, the why sentence, the typical price and Add.
- *Value:* its own card, with "Worth it at X or better" as the figure.
- *Explore the match:* underline tabs. Goals, Corners and Handicap get a large − / + stepper with "Line n of m".
  Every market shows its options as tiles side by side, Spix's pick marked.
- *Board card:* the top Most likely pick first, then the teams and "N suggestions · 1 value pick".

The mockup made these calls, carried into tasks 4–5 unless the owner says otherwise:
- *One leg per market per match:* adding another line of the same market replaces the first in the slip, so
  "covered" legs never arise.
- *No total price* for legs from one match (task 5 still open), as on the landing page (D57).
- *A match with no prices:* "The bookmakers haven't priced this match yet, so there are no suggestions. They usually
  appear a day or two before kick-off." Each market says "Nothing stands out here".
- *A Value pick on a whole line* ("Over 10" corners) adds "Exactly 10 corners: you get your stake back." The block's
  value `pick` has no unit ("Over 10"), so the front end adds the market's word.

Seen in the blocks, for the backend:
- *Most likely sits at the price floor:* the top picks cluster at 1.30–1.36 and 71–75%. Galatasaray v Stuttgart's
  three are all 1.30, and Over 2.5 goals and Both teams to score there have the same chance to 16 digits, which the
  bookmakers' identical prices can explain.
- *The Value pick moved on:* the later Bodo/Glimt read has no released selection, so the mockup shows an earlier read.

**D59 — The recommendation layer's match page and board card, front end (3 Nov, frontend branch).** Plan task 4,
built to version B (D63). It shows only when the card carries the `recommendations.v1` block (`SPIX_RECOMMENDATIONS=on`).
`?recs=off` brings back the old page to compare. The checkpoint commit before it is "Checkpoint before the
recommendation layer front end".
- *Match page:* Most likely, Value, Explore the match (Result, Goals, Both teams to score, Handicap, Corners; the
  first market open), then the Match Read's research under "The Match Read". The old selection list gives way to
  Value. "Other model angles" is removed in both versions.
- *Board card:* the first Most likely pick, its chance and typical price, then the teams and "N suggestions · M value
  picks".
- *Chance in words:* the nearest of 1/10 … 9/10. Below 10% it reads "about 1 in N", and above 90% "about N−1 in N"
  (my call), so 2% is never "about 1 in 10". Long shots (under 25%) say "A long shot," once, Value included.
- *"Prices as of"* is the read's time, shown in the viewer's time. It is hidden when nothing is priced.
- *The slip* is the app's existing side panel, not the mockup's column. Task 5 reworks it.
- *Methodology page:* the section "Most likely, Value and the chance shown" (spec section 4) is held back from
  `methodology.html` until the lists go live (orchestrator review, 4 Nov). The page is live as soon as it merges,
  while the switch is still off, and its sentence on logging Most likely needs plan task 6. The draft is kept here
  for task 8, and the owner signs off the copy then:
  > Each match lists the options most likely to land and, when there are any, value picks. The chance shown is the
  > bookmakers' own view of the outcome, with their margin taken out. It is not a discovery of Spix's. Spix's work
  > is choosing which options to show, explaining them and spotting value: a value pick is one where a bookmaker's
  > price beats the fair price for its chance. "Worth it at 2.10 or better" means the bet stops being value below
  > that price.
  >
  > The price beside each option is a typical price from when the prices were checked. It is a guide, not a quote,
  > so check the price in your bookmaker's app. Most likely options are measured on their own: each one shown is
  > logged with its stated chance and settled, apart from the value picks. *(Only once task 6 ships.)*

Seen in real reads, for the backend:
- *A Value pick without figures:* AS Roma v Sassuolo (7 Nov) has the handicap pick "As Roma -1.5" with `chance` and
  `worth_it_at` both null, while its Over 3.25 pick has both. The page shows the pick without "Worth it at" rather
  than a wrong figure.
- *Value picks are written as the engine words them:* "Away", "Home", "As Roma -1.5" (team-name case, ASCII
  hyphen). The front end matches them to the market's own option for the label, side and line. Sending `side`,
  `line` and `label` on each value item would remove the guess.

**D60 — Your bet: any option, and goal legs from one match through the score grid (3 Nov, frontend branch).** Plan
task 5, built on D59.
- *Any option goes in the slip,* from Most likely, Value or Explore the match. Another line of the same market from
  one match replaces the first (D63).
- *Goal legs from one match* (Result, Goals, Both teams to score, Handicap) are combined through the block's
  `score_grid`. This is an independent Poisson score for each team, 0–12 and renormalised. The chance is the
  share of scores where every leg lands. A push, or the losing half of a quarter line, counts as not landing.
- *Matches multiply.* The chance is said once, as "about 1 in N" with the %, then "Check the price in your
  bookmaker's app before you place it." and the 18+ line.
- *Refusals* show in the slip: "Corners and goals from one match can't be combined yet.", "Combining bets from one
  match needs prices for both teams.", "These two can't both win." (three or more: "These can't all win
  together.").
- *No total price for legs from one match.* The plan's task 5 asked for "about" the fair price 1 / chance. D63,
  the owner's chosen mockup, carries "no total price", so D63 wins until the owner says otherwise. With no total
  price, the stake and potential win step aside. A value leg shows "worth it at X+" in place of a price.
- *Older flows* (the board's best pick, the `?recs=off` page) keep one selection per fixture.
- *The disabled "Parlay scoring coming soon" button* is removed. It did nothing and is not in the design.

**D64 — Match events are built and rehearsed on a copy, ready to merge (3–4 Nov, backend branch).** Cards plan
tasks 6–7 (D54 a, D58). Nothing here changes a published pick: the events are stored for checking and modelling,
and the pinned `golden_snapshots check` prints "no changes across 54 fixtures".
- *What ships:* the table `fixture_match_events` (migration `0010`); the daily refresh asks for one
  `/fixtures/events` request per finished match; the command `backfill-events` fills the older matches (Open items,
  card settlement row).
- *Builder's calls:*
  - an empty events reply leaves the stored events alone, since a finished match always has some;
  - only the daily refresh fetches events; the bootstrap and replays do not, and older matches go through the command;
  - an events failure counts as a refresh error, like a player-statistics failure: the match keeps its statistics,
    the refresh retries hourly and fetches it again. Cost: one more way a run can fail;
  - the command holds the writer gate for its whole run, so the Match Read worker sees one change, not one per match.
    Cost: the worker skips its runs for about 4 minutes during the full backfill (0.45 s a request in the
    rehearsal). Run it outside refresh hours;
  - the command stops before any request while the table is missing.
- *Order, each step on the owner's go:* the rehearsal on a copy (done 4 Nov, below); the merge; `init-db` on the real
  database; the full backfill (about 535 requests, against the day's remaining budget).
- *Rehearsal (4 Nov, on an APFS clone of `Index/platform.db`, deleted after):* `init-db` 0009 → 0010 in seconds; the
  dry run counts 554 matches (D58's 536 plus 3 Nov's late games), the same as a direct count; 20 requests in 9 s, 20
  fetched, 308 events, no errors or empty replies; a second dry run counts 534, so a stopped run resumes.
  - *Cards against the statistics, 20 matches:* reds agree in all 20 (2 reds, in the events and in the player and
    team statistics). Yellows agree in 18. In one, the events lack a yellow that both statistics have. In the other,
    the player and team statistics record a second-yellow dismissal as a red alone, so grading from the statistics
    gives that player 2 where the bookmakers' rule gives 3. The older player-history events show this is rare: of
    1,768 second yellows, the player statistics have 1,754 as 2 yellows + 1 red, 10 as a red alone and 4 as nothing;
    8 of 2,226 straight reds are missing. Settling from the events where the two disagree is possible after the
    backfill; not needed now.
  - *For the modelling:* count `Card` events only. A VAR "Card upgrade" is not always followed by a red (one of
    the two in the sample left the yellow standing). Team statistics store no red as empty, not 0.
- *For the merge checks:* needs `init-db` after the merge, with the owner's go; until then the refresh skips events.
  No `.env` line, no website restart.
- *Left for later (minor):* `--limit` accepts 0 or a negative number (a negative one drops matches from the newest
  end); one error catch in the command is redundant; A5.4's price confirmation devigs Pinnacle's prices under the
  quoting bookmaker's name (a label only, results unchanged).
- *Live 4 Nov (orchestrator, owner's go):* merged to main (478fb96); `init-db` ran 0009 → 0010 under the writer
  gate with no refresh running (an APFS clone kept as a rollback point, deleted after the checks). Backfill
  `--since 2026-09-20`: 554 matches, 554 requests, 9,464 event rows, no errors, about 4 minutes; 2,195 yellow and
  112 red card events, kickoffs 20 Sep to 3 Nov. The daily refresh saves events from its next run.

**D65 — `recommendations.v1`: handicap Value picks get their chance, and each Value item names its option (4 Nov,
backend branch).** Reported by the frontend: Valencia's "Real Madrid −1.5" and Roma's −1.5 came with `chance` and
`worth_it_at` null.
- *Cause:* stored handicap quotes name the team in `side` and never set `team` (all 3,125 stored handicap picks on
  4 Nov); `_value` read `team`, so every handicap Value pick had no chance. Not the team-name normalisation. Fixed:
  `_value` reads `side` in every market, as the publication reference already does. Valencia v Real Madrid now shows
  52.4%, worth it at 1.95; AS Roma v Sassuolo 53.2%, 1.92, the same chances as the Explore options.
- *Format change (frontend's request; fields added, so the version stays `recommendations.v1`):* each Value item
  adds `side`, `line` and `label` as the Explore options have them. `side` is home/draw/away, over/under or yes/no
  (a handicap's team becomes home or away); `line` is the picked side's own (null for result and both teams to
  score); `label` is the option's words ("Real Madrid −1.5", "Lens to win", "Over 2.5 goals"). `pick` stays. When a
  handicap names neither of the read's teams, `side` is null and `label` is the engine's `pick`.
- *For the frontend:* `(market, side, line)` finds the Value pick's Explore option only on half lines, since the
  options are half lines only; a Value pick on a whole or quarter line (Roma's "Over 3.25 goals") has no option.
- No published pick changes (the block is display-only, behind `SPIX_RECOMMENDATIONS`); the pinned golden check is
  unchanged.

**D66 — The page uses the Value items' own side, line and label (4 Nov, frontend branch).** Follows the backend's
D65. A Value item that sends `side` is shown with its own `label` ("Real Madrid −1.5", "Under 10 corners") and its
`side` and `line`, whatever the `pick` wording. On a half line that matches its Explore option exactly, so adding
either is the same leg in the slip. The old matching on the `pick` wording stays only for older blocks and for a
handicap that names neither team (`side` null). Whole and quarter lines (Everton "Under 10 corners", Mainz "Over
4.25 goals") have no Explore option and show on their own, the whole line with its "you get your stake back" line.

**D67 — Most likely is logged from now, while the display is still off (4 Nov, owner).** The recommendation plan's
task 6 ledger runs whether or not `SPIX_RECOMMENDATIONS` is on, so the scorecard has "said x%, happened y%" from
the first day the lists show. This replaces the plan's "nothing is logged while the display switch is off" and the
design's "every option shown is logged" (section 4).
- *Owner dashboard (4 Nov, owner, from mockups):* a local page for the owner only, on its own port (8300), started
  when wanted, never part of the live website. A Report page (week-by-week "said" against "hit", one tile per
  market, each market on its own, Most likely or Value) and a History page like the fixtures page (played
  matches, one line per pick with what happened: "Under 11.5 corners · 10 corners · Hit"). Most likely is also
  rebuilt for past matches with a stored read; Value is stage 4's published picks. *Owner:* no change to the
  engine or to any running job; it logs the picks and presents them. Design
  `docs/superpowers/specs/2026-11-04-owner-dashboard-design.md`, plan `docs/superpowers/plans/2026-11-04-owner-dashboard.md`.
- *Builder's calls:* the log lives in its own file, `Index/owner_dashboard.db`; `platform.db` is only read, inside
  `data_access()`, in short batches. So the recommendation plan's task 6 (a ledger table in `platform.db`,
  migration 0011, called from the measurement cycle) is replaced and needs no migration, and task 7 (a
  scorecard section) is not built unless the owner asks: the dashboard's report shows said against hit. The
  `shown` flag first proposed here is dropped: the log is built from stored reads, so the launch date will split
  the record. A match is logged once it is over, from its last read before its own kickoff, so a postponed
  match logs the read for its new date.
- *Built and first run (4 Nov, backend):* `Scripts/ops/owner_dashboard/` (store, sync, report, pages, server,
  stylesheet; 23 tests). Value picks are read through the repository on a `mode=ro` connection, like every other
  `platform.db` read here. Start with `.venv/bin/python -m Scripts.ops.owner_dashboard` from the repo root, then open
  `http://127.0.0.1:8300/`; it updates on start (`--no-update` skips that) and on "Update now". The first update, with
  no refresh running, took about 8 seconds: 675 finished matches logged (5 Sep to 3 Nov), 1,542 Most likely picks, all
  graded (1,049 hit, 493 miss, none pending), and 25 Value selections (43 published rows, amendments folded into their
  first publication: 5 hit, 5 miss, 15 pending). A second update took under a second. `platform.db`'s alembic version
  (`0010_fixture_events`) and its 48 tables were the same before and after.
  - *Finding:* the 161 September matches have reads but no Most likely picks: the layer finds no priced option in those
    early reads. So the Most likely record starts in October. From 5 Oct to 3 Nov it reads said 69%, hit 68%
    (corners 70/71, goals 69/68, handicap 69/67, both teams to score 65/58, result 68/79).
  - *Calls made while building:* the Value window starts a day before the oldest unsettled pick's publication, since
    the repository filters by prediction date, not kickoff; the history shows only matches that have kicked off; the
    chart's scale fits the data in 10% steps (0–100% when the values spread wider than 50 points); requests addressed
    to any host other than `127.0.0.1:<port>` or `localhost:<port>`, and posts from another origin, are refused (403).

**D68 — The recommendation layer is live (4 Nov, owner).** The owner added `SPIX_RECOMMENDATIONS=on` to `.env` and
asked for the restart; the website was restarted at about 19:50 local and answered within 4 seconds. The engine
switches are stage 4's, unchanged (`SPIX_CARDS_REFERENCE` still off for 10 Nov). No migration (D67).
- *Checks (backend):* the full suite on the live code (main at 8ded014) passed, 2,766 passed and 4 skipped, with
  `test_phase4_baseline_freeze.py` left out as it errors in a worktree (see "Checks from a worktree" below); the
  5 JS test files pass. Every Match Read card served carries `recommendations.v1`: 7 Champions League matches that
  night (21 Most likely, 1 Value), 17 Europa League and 18 Conference League the next day (105 Most likely, 1 Value).
  Screenshots of the board and Lens v Como, on and with `?recs=off`: on shows Most likely, Value and Explore the
  match; off shows the previous card and page.
- *Finding:* "Worth it at" can sit above the price the pick was published at. Lens v Como, Under 3.5 goals: the
  engine picked it at 1.65 (1xBet) with a 62.1% chance (`asian_equivalent_non_push`, market-probability.v2); the
  Value list takes its chance from the fair-price card, 61.5%, so it shows "Worth it at 1.66 or better". The other
  live Value pick (Over 2.5 goals, picked at 1.67, worth it at 1.65) is consistent. The cause is two chances for the
  same option; the Value item follows the spec ("the fair-price card's minimum odds") and D65's rule that a Value
  pick's chance is its Explore option's.
  - *Owner (4 Nov):* a Value item takes the chance it was picked with (the selection's `model_probability`), so its
    "Worth it at" is never above the price Spix found. A pick with no usable chance of its own falls back to its
    option's fair-card chance, as before. The cost: now and then its percentage is a point off the same option in
    Explore the match. Built on backend (`recommendations._value`, one test): Lens v Como now reads "Worth it at
    1.65 or better", and the other Value pick stays at 1.65. Golden check unchanged; display only, published picks
    unchanged. Live after the merge and a website restart.

**D69 — New cache tags on app.js and style.css (4 Nov, frontend).** After go-live the owner's browser still showed
the old page on 8000, though the server sent the current files: every page still loaded `app.js` and `style.css` as
`?v=logo-20261029a`, the tag since 29 Oct, so a browser that cached them earlier kept the old copies. Both now load as
`?v=recs-20261104a` in `index.html`, `methodology.html`, `privacy.html`, `terms.html` and `responsible-gambling.html`.
`index.html` is the only page that loads `app.js`. The app shell is served with `Cache-Control: no-cache`, so
browsers pick up the new tags on their next visit. The other assets keep their tags because they have not changed
since them (`logo.js` and `theme.js` 29 Oct, `landing.css`, `methodology.js` and `research/` early October). Rule
from now on: any commit that changes a versioned file changes its tag in the same commit. Live after the merge; no
restart needed, as the static files are read from disk.

**D70 — Started matches keep their picks from before kickoff, with a live status (4 Nov, owner).** Until now a
started match fell back to a schedule card saying "No pre-match recommendation is available for this fixture", wrong
since D68. *Owner, from selectable questions:* in each league, upcoming matches come first and started ones follow;
the card shows Most likely and Value; the live status is shown (the extra API-Football requests are accepted); no Hit
or Miss for now (a public track record is its own decision). The card's look is the frontend's, from its mockups.
- *Built (backend):* the board `/api/match-reads/{league}/{date}` gains `before_kickoff` (each entry
  `before-kickoff.v1`: fixture, logos, `read_at`, up to 3 Most likely and 2 Value as market, side, line, label and
  chance, and `status`). It carries no price, no "Worth it at" and nothing to add, and started matches stay out of
  `cards`, so nothing after kickoff reads as a bet to place now. An entry is the effective read among those evaluated
  before kickoff, and only if it passed the release check a second before kickoff: what a visitor could see then. A
  freshness check after kickoff is ignored. Behind `SPIX_BEFORE_KICKOFF` (off) and `SPIX_RECOMMENDATIONS`.
- *Live status:* `data_platform/services/live_status.py`, behind `SPIX_LIVE_STATUS` (off). The stored schedule keeps
  "NS" until the next morning's refresh on purpose: `features_from_canonical` and `events_backfill` select finished
  fixtures by that status, so writing live statuses there could move published picks (rejected). The website instead
  asks API-Football for the day's started matches in every public league: one request per 20, with no retries and
  a 10-second read limit. It asks at most every 5 minutes, never again once a match is over or called off, and at
  most 400 requests a UTC day. Statuses stay in the website's memory; nothing is written. A request never waits
  for another's provider call. The status reaches `before_kickoff[].status` and `live_status` on the schedule's rows,
  where the stored `status` string is unchanged. Expected cost: about 80 requests on a European night, 130 to 250 on a
  busy Saturday. The schedule endpoint's "cannot invoke providers" rule now has this one exception.
- *Tests:* 12 new (live-status cache, request and switch; the board's list, its release rule, and the status on
  both endpoints). `conftest.py` now pins `SPIX_RECOMMENDATIONS`, `SPIX_BEFORE_KICKOFF` and `SPIX_LIVE_STATUS` blank, so
  no test reaches API-Football whatever `.env` holds. Full suite 2,779 passed, 4 skipped (the worktree-only
  `test_phase4_baseline_freeze.py` left out); JS 5/5; pinned golden check unchanged. Checked on real data on port 8200
  at 22:27 with the list on and the status off: 14 started matches on 4 Nov (9 Champions League, 1 Europa League,
  1 Belgian, 3 Championship), each with three Most likely picks; Fenerbahçe v Liverpool also kept its Value pick.
  - *Finding:* the card shows the last read before kickoff, so a Value pick withdrawn before kickoff is not on it.
    Lens v Como's "Under 3.5 goals" was on the read of 13:44 UTC and gone from the one of 19:54 UTC.
- *Going live:* the frontend's card merged, then `SPIX_BEFORE_KICKOFF=on` and `SPIX_LIVE_STATUS=on` in `.env` and a
  website restart. No migration.

**D71 — Before-kickoff cards on the board (4 Nov, frontend; owner's choice).** For the rest of the day, a started
match keeps the picks Spix had for it before kickoff, so someone watching it can still see what Spix said. Built
against the backend's `before_kickoff` list (`before-kickoff.v1`, D70) and its `status` / `live_status` objects.
- *Owner (4 Nov, from three mockups):* version B. In each league the upcoming matches come first, then a quiet
  "Started" divider and the started ones. Live status yes; no Hit or Miss for now.
- *The card:* time, status, teams, "Most likely, before kickoff" (up to 3) and "Value, before kickoff" (up to 2),
  each with its chance in words and %, then "Last checked at HH:MM, before kickoff." It has no price, no
  "Worth it at", no Add, no slip and no link. It sits flat on the page ground, not lifted like a card you can open.
  Only labels and chances are read from an entry, so a price can never reach it.
- *Status:* 1H, 2H, ET, BT, P, INT and LIVE show Live; HT shows Half time; FT, AET and PEN show Full time;
  PST, SUSP, ABD, CANC, AWD and WO have their own words. NS or TBD after the kickoff time shows "Not started yet",
  and null, a missing key or an unknown code shows "Kicked off HH:MM". The entry's own status comes first, then
  the schedule row's `live_status`.
- *Rulings:* a started match with no picks, in a league that sent entries, also sits under "Started" in the quiet
  card, saying "Spix had no picks for this match before kickoff." That matches the chosen mockup, and it keeps
  the old raised card out of the started group. A postponed, cancelled, awarded or walkover match is not
  "started" and keeps its place. The new treatment applies per league, and only when that league's list has at
  least one usable entry. A missing or empty list, or `?recs=off`, gives exactly today's board, old sentence
  included (tested).
- *Checks:* `test_before_kickoff_web.js` covers the card, the join by event id, placement, every status, the
  switched-off board and that the card has no price or button. All 6 JS files pass; the Python suite gave 2,771
  passed with the 3 known worktree errors. Cache tags moved to `bk-20261104a` (D69 rule). Screenshots were taken
  on 8100 with the page's fetch wrapped, since the backend list was not merged yet: tomorrow's real picks were sent
  as entries for matches moved past kickoff.
- *Going live:* after the merges, the owner adds `SPIX_BEFORE_KICKOFF=on` (and `SPIX_LIVE_STATUS=on` for the
  status) to `.env`, then the website is restarted.
- *Live 4 Nov, 22:41:* the owner added `SPIX_BEFORE_KICKOFF=on` and `SPIX_LIVE_STATUS=on` to `.env` and the
  website was restarted. First board: 14 started matches with their picks (UCL 9, UEL 1, Championship 3, Belgian
  Pro League 1) and real statuses (FT, 1H, 2H, HT); no errors in the website log.

**D72 — The board's reads wait out a locked database (4 Nov, backend).** The orchestrator found a 503 in the website
log ("Stored fixture schedule failed for 2026-11-02", 21:19, "database is locked"). It was not only the schedule:
from 22 Oct to 2 Nov, 20 public requests failed this way, 18 board reads ("Match Read store failed", 14 of them on
the busy evening of 29 Oct) and 2 schedule reads; none since 2 Nov. `platform.db` is still in rollback-journal mode
(`journal_mode=delete`, checked read-only inside `data_access()` on 4 Nov), and SQLite waits 2 s
(`db.py`), so a writer holding the journal longer turns a visitor's read into an error. The writes already retry a
lock (`retry_database_busy`, three attempts); the two public reads did not.
- *Fix:* `MatchReadRepository.list_delivered_for_matchday` and `FixtureScheduleRepository.list_for_matchday` now
  use the same retry, so a read waits up to about 6 s before the page says the board is unavailable. Two tests (a
  locked first attempt, then the rows). Full suite 2,781 passed, 4 skipped (worktree-only file left out); JS 6/6;
  pinned golden check unchanged. No published pick, no write path and no job changes. Live after the merge and a
  website restart.
- *Still open:* WAL mode (open items) removes the cause, since readers then stop waiting on writers.

**D73 — Started matches move to a Live tab (5 Nov, owner; frontend).** The owner, after D71 went live: "We cannot
keep the current design for the matches that have already been played", and asked for a separate category beside
the leagues. This replaces D71's placement (B: a "Started" divider inside each league). The quiet card, its
contents and its rules stay as D71 describes.
- *What changed:* a "Live" chip sits right after "All" in the league row and shows only while the board has
  started matches. The other tabs and "All" now list only matches still to come. Opening Live loads every league
  and shows two groups: "In play" first, then "Finished" (FT, AET, PEN and ABD), each in kickoff order. A match
  whose status is unknown counts as in play. Each card names its league there ("Champions League · 22:00"), since
  the leagues are mixed. A view with nothing left to come but some started matches says "No more matches to come
  here today. Matches that have started are under Live." If Live empties (another date, `?recs=off`, the list
  switched off), the board falls back to All.
- *Owner (5 Nov):* finished matches stay under Live until the day ends, after the ones in play.
- *Ruling:* the chip carries no count. On a league tab only that league is loaded, so a count would change with
  the view (14 under All, 9 under the Champions League tab on 4 Nov).
- *Checks:* `test_before_kickoff_web.js` adds the Live tab's split, the in-play / finished groups and the league
  name on the card; a missing list still gives today's board. All 6 JS files pass; the Python suite gave 2,785
  passed with the 3 known worktree errors. Screenshots were taken on 8100 by replaying production's board data,
  saved read-only from 8000 at 23:58 on 4 Nov (1 match in play, 13 finished). Cache tags moved to `live-20261104a`.
  The checkpoint is e54f274, the commit before this one.
- *Going live:* the switches are already on, so this is live as soon as it is merged. No restart is needed, since
  the static files are read from disk.

**D74 — Live takes every started match while the list is on (5 Nov, frontend).** The orchestrator found an edge case
after D73 merged. A started match only moved to Live in a league that sent at least one before-kickoff entry, so in
a league where no started match had picks, those matches stayed under All as the old schedule card ("Match
started", "No pre-match recommendation…"). The owner asked for started matches to leave the league lists, so they
now move whenever that league's list is on.
- *How "on" is read:* the board response has the `before_kickoff` key, even empty. With `SPIX_BEFORE_KICKOFF=on`
  the backend sends `[]` for a league with nothing to send (checked on 8000, 5 Nov: EPL and UCL both `[]`). With the
  switch off the key is missing. A missing key, or `?recs=off`, still gives exactly the old board (tested). This
  refines D71's "missing or empty gives today's board", which was only needed before the switch existed.
- *Checks:* `beforeKickoffListOn` and the merge with a listed league that has no entries are tested. Two older
  harnesses (`test_fixture_schedule_web.js`, `test_frontend_interactions.js`) now pass that helper in, as they do
  the others. All 6 JS files pass; the Python suite gave 2,785 passed with the 3 known worktree errors. A replay of
  production's 4 Nov board with the Jupiler Pro League's list emptied shows Kortrijk v KV Mechelen under Live as
  "Spix had no picks for this match before kickoff", and All with nothing left to come. Cache tags moved to
  `live-20261105a`. Live on merge; no restart.

**D75 — Pick notes: one line for each pick and one against it (5 Nov, owner; fixed wording chosen; built behind
`SPIX_PICK_NOTES`, off on the live site).**
The owner asked for GPT-written notes on each pick, as BettingPros has, so the research would "seem better than it
is" and sell better. That part was declined: it fails the identity's honesty question (section 9) and the public
record would show it up. Notes that are true and specific were offered instead. From options, the owner chose:
recent form as the only outside fact; one line against each pick; notes on every Most likely and Value pick, on
the match page and the board card; and one line on the methodology page saying a language model writes them.
- *Facts per pick* (`data_platform/pick_notes.py`): why it is listed (the likeliest option in its market that still
  pays at least 1.30, or a best price above what the market's chance says it is worth), the market's chance, and
  each team's form for that exact option. Form covers full-time matches in the fixture's competition and season,
  the last 5 and the season, half lines only (`repositories/team_form.py`, read only). Every pick gets the same
  kinds of fact, so none is chosen because it flatters the pick.
- *Wording:* said from each team's side ("Brighton avoided defeat in 3 of their last 5 Premier League matches";
  "4 of Ferencvarosi TC's last 5 Europa League matches had 3 or more goals"). The for line is the form most for the
  pick, when it happened in at least half the matches; otherwise why it is listed. The against line is the form most
  against it (said as what happened in the other matches) when under half; otherwise "It still loses about 3 times
  in 10". Neither line repeats the chance, which the card shows just above (frontend, after mocking it on the real
  board, 5 Nov: the opening "At 73%, this is the likeliest…" sentence repeated down the whole list). The against
  fallback stays: swapping it for a weak count ("1 of 5 had 2 goals or fewer") would make a 71% pick look surer than
  it is. UEFA competitions take the site's short names (Champions, Europa, Conference League).
- *GPT-5.6* may word the notes, one call per match, reused while the facts are unchanged. A note is refused, and
  that pick takes the fixed wording, when it has a number not in the pick's facts, a number in words, a tipster
  word or promise, an instruction to bet, or a whole-match count given to one team.
- *Preview* (`python -m Scripts.ops.pick_notes_preview --date D [--gpt] [--limit N]`): notes for the cards the live
  site serves, written to a file, no database writes. 5 Nov: 35 matches, 107 picks, 103 with form (European
  competitions have 3–5 matches so far; the count always says how many).
- *Finding:* on 10 matches GPT passed every check in two runs (30 of 30), yet it bent the facts. The first run gave
  whole-match counts to one team ("Ferencvarosi TC had 8 or more corners") and used jargon ("the likeliest
  qualifying market option"). After a stricter instruction and a check for the first, it still cited minority
  counts as support ("4 of Anderlecht's 9 … saw both teams score" for Both teams to score; "AC Milan won 1 of 3" for
  AC Milan). The fixed wording has neither problem. **The owner chose the fixed wording (5 Nov).** So no language
  model writes the notes, and the methodology line about one is not needed. The GPT path stays in the preview only.
- *On the cards* (`services/pick_note_service.py`, hooked into `_card_from_read`): each Most likely and Value item
  gets `note: {"for", "against"}` when the display switch `SPIX_PICK_NOTES=on` (off by default and in the tests).
  It covers the board, the match page and its history; the before-kickoff list keeps its own items. Each fixture's
  form is read once an hour per website process; a failed read leaves the card as it was and is retried. Nothing is
  stored and the worker is unchanged. On 8200 with the switch on (5 Nov), the Europa League board took 2.2–2.3 s
  against 2.0 s on the live site; the Premier League board 0.3 s. On 5 Nov's 107 picks, the for line fell back to
  the reason on 18 and the against line to the loss count on 67.
- *Next:* the frontend shows it on 8100 after the merge (three layouts mocked with these real notes, with the
  owner). The live site gets it only when the owner adds `SPIX_PICK_NOTES=on` to `.env` and the website restarts.
- *Checks:* 70 new tests; full suite 2,851 passed, 4 skipped; JS 6 of 6. No engine code touched.

**D76 — Pick notes on the cards: tap to open (5 Nov, owner chose layout B; frontend).** Three layouts were mocked
with D75's real notes: A, always open; B, tap to open everywhere; C, open on the match page and a tap on the board.
The owner chose B: "lets go for tap to open. add them to staging but also prepare them for production code".
- *What it looks like:* a quiet "For and against +" under the pick. A tap opens it to a For line and an Against
  line, each with a small tag, and the + turns to −. On the match page it sits under each Most likely pick, above
  the price and Add, and under each Value pick, before "Worth it at". On the board card it sits under the first
  pick's chance. The tap on the board opens the note, not the match; anywhere else on the card still opens the
  match. On the match page a note stays open when the lists redraw (Add, the line stepper, a tab).
- *Rulings:* every note starts closed. The mockup showed the first one open only to show what opening looks like.
  A note with only one line names that line on the tap ("For" or "Against"). A note with no words shows nothing.
  Cards in the Live tab show no notes: the before-kickoff list keeps only label and chance. The backend can add
  notes there if the owner wants them. The summary keeps a 44 px tap height, so the board card is a little taller
  than in the mockup.
- *Safe to merge with the switch off:* a card without notes renders exactly as before. On 5 Nov's Europa League
  board (17 cards), the match page and the board card came out byte for byte the same as the code before this
  change, 34 of 34. A missing or null note shows nothing, and this is tested.
- *Checks:* `test_pick_notes_web.js` (new) covers the note, placement, the closed default, open state across
  redraws, the board's tap and the Live tab. All 7 JS files pass; the Python suite gave 2,855 passed with the 3
  known worktree errors. On 8100 with `SPIX_PICK_NOTES=on` on the command line, all 52 picks on the board carry a
  note. In the browser: the board's tap opened the note without opening the match. Add then Remove on the match
  page left the open notes open. Cache tags moved to `live-20261105b`. The checkpoint is 2aa8640, the commit
  before this one.
- *Going live:* merge (nothing changes while the switch is off), then the owner adds `SPIX_PICK_NOTES=on` to `.env`
  and the website is restarted.
- *On hold (5 Nov):* the owner rejected the note wording, not the layout: on one card "2 of Lillestrom's last 4
  Europa League matches had 9 or more corners" stood against "3 of Plzen's last 4 Europa League matches had 8
  corners or fewer". The notes count recent form, but picks come from bookmaker prices, so the two can disagree.
  The orchestrator holds this commit; the display waits for notes explained from the data behind the pick.
- *Off the branch (9 Nov):* the display's code was reverted on the frontend branch so the palette (D80) could go
  live without it. It stays in the history (5de398b) and comes back, adapted, with the new notes.

**D78 — League by league on the owner dashboard (7 Nov, owner; backend).** The owner asked for per-league
statistics on the owner dashboard (D67). D77 is held for the game-read engine design.
- *What changed:* the Report page has a Leagues table under the market tiles, for Most likely and for Value. It
  gives each league's settled and pending picks, said, hit, and hit minus said in points, in the live site's league
  order, with an "All leagues" row first. A league's name opens the report for that league alone: the headline, the
  chart, the market tiles and the weekly table then cover only it. The table follows the chosen market and the tiles
  follow the chosen league, so "Corners in the Premier League" is one click from either side. Value picks use their
  own league; a pick with no league stored shows as "Other". A league or market with nothing in the other's choice
  falls back to all.
- *Ruling:* the table's Settled column counts settled picks, as the tiles and the headline do (a push counts one),
  not the weighted count of the weekly table. Said and hit are weighted as before (D67).
- *First read* (the dashboard's file as updated 6 Nov 11:40; Most likely, 1,689 settled, said 69%, hit 68%): hit
  minus said runs from −9 (Champions League, 162 picks) to +12 (Jupiler Pro League, 81 picks); 10 of the 13 leagues
  are within 5 points. At 81–219 picks a league, with the three picks of one match tending to win or lose together,
  gaps of this size can come from chance. Nothing to act on yet.
- *Checks:* five new report and page tests and one route test. Full suite 2,861 passed, 4 skipped, with the 3 known
  worktree errors; pinned golden check unchanged (54 fixtures). Checked on 8200 against the dashboard's own file
  with `--no-update`: all leagues, Corners in the Premier League, and Value. No platform.db read, no engine code, no
  migration. Live once merged and the dashboard (not the website) is restarted.

**D79 — Units and ROI for Value picks on the owner dashboard (8 Nov, owner; backend).** The owner asked for a
return in units, per day and per week, Value picks only, one unit on each bet. This lifts the dashboard design's
"no money figures" non-goal (D67) for Value; Most likely keeps said against hit only.
- *What changed:* the Value report's headline gains a second line, profit in units and ROI over the units staked.
  The weekly table gains Profit (units) and ROI columns. A new Day by day table, under the weekly one, gives each
  day with a Value pick (by kickoff, the Mac's local time): settled, pending, said, hit, profit and ROI. Each day
  links to that day in History, and History's day heading gives the day's Value units and ROI. All of it follows
  the chosen market and league. Profit is green, a loss red.
- *Builder's calls:* the price is the one each pick was published at (the stored odds and bookmaker). Settlement
  is the scorecard's own flat stake (`outcomes.outcome_accounting`): a hit returns the odds; a half hit returns
  half the stake at the odds plus half the stake back; a half miss loses half the stake; a push or a void gives
  the unit back and counts as staked. ROI is profit over units staked. A pick with no valid odds is left out of
  the money; none is today.
- *Ruling:* the weekly table's Settled column and the chart readout now count settled picks, as the headline,
  tiles and league table do (D78), not the weighted count. So a week's Settled equals the units staked behind
  its ROI. Most likely is unchanged, since its options are half lines.
- *First read* (the dashboard's file as updated 8 Nov 02:35): 48 settled Value picks, −0.25 units, ROI −1%. By
  day: Tue 3 Nov −0.65 (10 picks), Wed 4 −2.00 (2), Thu 5 +3.88 (6), Fri 6 +2.21 (5), Sat 7 −3.69 (25); Sun 8 has
  16 pending. Checked by hand against the stored odds and results. 48 picks is far too few to read a return from.
- *Checks:* four new report and page tests. Full suite 2,865 passed, 4 skipped, with the 3 known worktree errors;
  pinned golden check unchanged (54 fixtures). Checked on 8200 against the dashboard's own file with
  `--no-update`. No platform.db read, no engine code, no migration. Live once merged and the dashboard (not the
  website) is restarted.

**D80 — A cobalt palette for the website, on staging (9 Nov, owner; frontend; an experiment).** The owner felt the
turf green "has too much of a tennis feel" and chose blue, for trust, with three colours: cobalt blue `#0246A4`
for the green, lime cream `#D5F097` for the yellow highlighter, and mint cream `#F2FFFA` for the rest. In the
dark theme, only the green and the highlighter change.
- *What changed (light):* every turf token is cobalt: buttons, links, selection, focus, the header bar (both
  themes) and the browser bar colour. The highlighter is lime cream. The page background is mint cream; the
  wells, quiet fills and rules keep their lightness at mint cream's hue. Ink, amber and red are unchanged.
- *Rulings:* in the dark theme, cobalt itself reads at only 2.1:1 on the dark ground, so actions use a light
  cobalt `#88B4F2` (8.7:1), as the dark theme used a light green before; buttons there are light cobalt with
  navy text. Every new text pair is 5:1 or better. The Away and "preliminary" blue (`--info`) is left as it was,
  but it now sits next to the action blue (1.3:1 light, 1.1:1 dark) in the balance bar of the match read: the
  owner's call. `DESIGN.md` and `docs/brand/color-palette.md` describe the live site, so they are updated when
  the owner settles the palette, before any merge. The landing preview (8011) and the logo files keep the green.
- *Checks:* all 7 JS files pass; no test pins a colour. Before and after on 5 Nov's real Europa League board
  replayed in the browser (there are no matches during this week's international break): board, match page,
  slip and home page, light, dark and phone. Cache tags: `live-20261109a`, theme script `palette-20261109a`.
  The checkpoint is e8e5e43, the commit before this one.
- *Chosen (9 Nov):* the owner: "add the new colours to the production website". `DESIGN.md` and
  `docs/brand/color-palette.md` now carry the cobalt palette (turf renamed cobalt, the floodlight marker renamed the
  lime marker, the top bar described as it is). D76's display was taken off the branch first, so the merge brings
  only the colours: against main, the branch changes `style.css`, `theme.js`, the five pages' browser bar colour
  and cache tags, the two docs and the tracker.
- *Going live:* merge. The website serves these files from disk with new cache tags, so a reload shows them; no
  migration and no `.env` line.

**D81 — The daily refresh stops embedding into Chroma (9 Nov, owner; backend).** Nothing running reads Chroma.
The website, the Match Reads, the recommendations, the market engine, the pick notes (D75) and the briefings all
read the SQLite document store and the platform database. The only Chroma code still reached was the write side
(`services/kb.py`, `kb/refresher.py`, the refresh's `chroma_embed` stage). No Discord bot, Streamlit app or old
engine process runs. Since the OpenAI credit ran out (findings, 9 Nov), the embed step has ended in WARN on every
refresh. The owner chose to stop it. The planned pick notes take their evidence from plain database lookups, not
from a search by meaning, so they do not need Chroma either.
- *What changed:* `refresh-season` no longer embeds by default. The plan has no `chroma_embed` stage, and
  `canonical_kb_refresh` loads with `--vector-backend sqlite` instead of `sqlite+chroma`. A new `--embed` flag
  brings both back without a revert. `--skip-embedding` is kept as a harmless compatibility flag and wins over
  `--embed`. `build_refresh_plan(embed=...)` now defaults to `False`. The launchd job is unchanged.
- *Not changed:* `Index/chroma` is left as it is (about 18 GB). Deleting it is a separate, permanent decision for
  A7, when Whale chat and `rag_cli_v2` retire. Until then the old index simply stops updating.
- *Checks:* tests for the new default (plan and CLI), for `--embed` bringing back the stage and the
  `sqlite+chroma` load, and for `--skip-embedding` still being accepted. A dry run of the scheduled job's arguments
  (`--include-europe`) lists seven stages, with no `chroma_embed`, and loads into `sqlite`. The golden check, with
  every engine switch at its default, shows no changes across 54 fixtures. Full suite: 2,868 passed, and the 3
  known worktree-only errors in `test_phase4_baseline_freeze.py`.
- *Going live:* merge. It applies from the next daily refresh. No restart, migration or `.env` line.
- *Confirmed 10 Nov (orchestrator):* the 14:15 retry ran the seven stages with no `chroma_embed`, loaded with
  `--vector-backend sqlite`, and succeeded at 15:01 (only `platform_health` warned, as on 9 Nov). The 13:15 run
  before it had failed in `platform_incremental_sync` on "database is locked" (8 fixture updates at 13:15:08),
  unrelated to D81. The cause was the measurement job's heartbeat write; fixed by D88.

**D82 — Pick evidence on the match card (9 Nov, owner; backend, then frontend).** The owner approved the second
version of the pick-notes mockup (https://claude.ai/artifact/C732K7mQTdXUxUFQ44wUez): "What should go live is
everything that is in the new match cards within the artifact. That includes How Spix reads it." It replaces D75's
for/against notes. Design: `docs/superpowers/specs/2026-11-09-pick-evidence-design.md`; plan:
`docs/superpowers/plans/2026-11-09-pick-evidence.md`.
- *What it is:* "How Spix reads it" (a lead sentence, then the chance of each result, goals and corners expected)
  and, under each Most likely pick, a verdict, one detail line and three rows of past matches at similar odds (each
  team's 12 league matches with its own win odds closest to tonight's, and the league's 40 matches with home and
  away odds closest to tonight's), each with how many the pick would have won. A tap opens the matches. Groups are
  chosen by price alone. The verdict is a rule on the counts (backs at 60%, against under 50%).
- *Builder's calls:* the mockup's words were Claude's; with the OpenAI account empty, production starts with fixed
  wording from the same facts, in the same shape (lead at most 14 words, detail at most 25). GPT can take over
  later. Domestic leagues only (the football-data history has no cups); European cards get the story only. It runs
  in the website process from a history kept for an hour (football-data 2024/25 and 2025/26, plus this season's
  finished matches with their final pre-kickoff 1X2 snapshot, since 9 Oct). No new job, table or migration.
- *Picks:* unchanged. Everything is read after the picks are made; nothing in the engine, the worker or the stored
  records changes.
- *Step 1 (pure module):* `data_platform/pick_evidence.py` with 48 tests.
- *Steps 2 and 3:* the history reader and service (10 tests) and the website wiring behind `SPIX_PICK_EVIDENCE`
  (3 tests; pinned off in the tests).
- *Real data (the mockup's four Premier League matches, 7 and 8 Nov, rebuilt with the production code):* every card
  is otherwise unchanged; counts match the mockup's or differ by one match in a group (the team groups now draw on
  all ten leagues, and this season's prices come from the final pre-kickoff snapshot instead of the reads). The
  verdict moved on 3 of 12 picks. Loading the history takes about 1 s once an hour; each card after that is
  instant. About 15 KB of evidence per card.
- *Rulings from that check:* "plenty of goals" now needs 3.4 expected in all (at 3.0, all four matches said it);
  "most goals expected from X" needs one side at 1.5 times the other's; a zero in a record reads "none"; the story's
  figures are rounded to one decimal.
- *Checks:* full suite 2,933 passed, 4 skipped, with the 3 known worktree errors. Pinned golden check: no changes
  across 54 fixtures. (A first run reported changes on all 54, on main as well. The cause was the command, not the
  code: in zsh, `env $PINS` does not split the string into words, so one bogus variable was set and the other
  switches took their live `.env` values. Write the switches out on the command line.)
- *Going live:* merge (nothing changes while the switch is off); the frontend builds the display from the mockup;
  the owner adds `SPIX_PICK_EVIDENCE=on` to `.env`; the website is restarted.
- *Follow-up (9 Nov, after the merge; the orchestrator's go-live note):* the history load must not get in the daily
  refresh's way. Every platform read of the evidence now goes through a new `refresh_coordination.read_gate`, which
  never waits and never alerts: while the refresh writes, waits to write or left its data incomplete, it refuses at
  once and the database is not touched. After a failed read the next try waits 5 minutes (before, every request
  tried again, each with up to three database retries); meanwhile the last good history is kept, or the picks show
  no evidence if none was loaded yet. The fixture's team lookup follows the same rule. Checks: 4 new tests (one
  changed: the retry now waits 5 minutes); the four real matches give the same evidence through the real gate;
  full suite 2,937 passed, 4 skipped, with the 3 known worktree errors; pinned golden check unchanged (54 fixtures).

**D83 — Pick evidence on the match page (9 Nov; frontend, from D82's data).** The display of the owner's approved
mockup ("Easier to read", https://claude.ai/artifact/C732K7mQTdXUxUFQ44wUez), built from its template and reading
`pick-evidence.v1`. Only the match page changes; the board card, Value, Explore the match and the Match Read are as
before.
- *What shows:* "How Spix reads it" above Most likely (the lead, then the chance of each result, goals and corners
  expected; a missing figure leaves out its cell). Each Most likely card with evidence shows the verdict, the detail
  line (left out when empty) and "Past matches at similar odds": a row per group with the group's price range, "won
  of N", a bar and a chevron. A tap opens a modal sheet of the group's matches: date and season (the competition
  too when it is not tonight's), the match from the group's side ("v" at home, "at" away), the team's win price or
  the league's home and away prices, the goals or corners total or the score (W/D/L from the team's side in team
  groups), and Yes or No. Close, a tap outside or Escape shuts it. Cup cards get the story only.
- *Nothing new without the data:* a card or pick without `story`/`evidence`, or whose evidence does not join up (an
  unknown group, a missing or other-version `evidence` block, counts that do not add up, results that do not match
  the group's matches), renders exactly as today, with its "why" line.
- *Rulings:* (1) Team names are shown in full, as the backend's lead and detail write them; the mockup's short names
  (Forest, Man City) were a hand-made map for four Premier League matches, and mixing short rows with full-name
  sentences would read oddly. (2) On phones (under 560px) the sheet's date moves under the match and the last column
  is headed "Won?" instead of the pick's name, so the price, score and answer stay in view; at 390px the mockup's
  table scrolled sideways and hid the answer. (3) The "Scores are from X's side" note shows only when the sheet shows
  scores, not goals or corners totals. (4) The sheet says "League matches since August 2024" for a team's group,
  since a team's matches can come from another of the ten leagues (a promoted side's Premier League season), and
  names that competition beside the season.
- *Checks:* new `Scripts/tests/test_pick_evidence_web.js` (story, rows, verdicts, the sheet for team and league
  groups and for goals, corners and score markets, escaping, and every broken-data case drawing the page as before);
  all 7 JS test files pass; Python suite 2,937 passed, 4 skipped, with the 3 known worktree errors. On 46 real
  cards from 5-8 Nov rebuilt through the router's own `_card_from_read` with
  the switch on (29 Premier League, La Liga, Serie A, Bundesliga and Championship cards with evidence on all 87
  Most likely picks, and 17 Europa League cards with the story only): with the new keys removed, all 46 draw exactly
  what main draws (Most likely, Value, Explore and the board card); the 17 cup cards are main's page with the story
  added above; all 255 sheets list as many matches and as many Yes as their row's count. Screenshots on 8100 (switch
  on its command line only) against 8000, phone and desktop, light and dark: no sideways scroll on any page or sheet.
  Cache tags `evidence-20261109a` (style.css, app.js).
- *Open for the owner:* "How Spix reads it" repeats the chance of each result and the goals that the Match Read's
  own figures panel shows further down (two decimals there, one here). The mockup left the Match Read
  unchanged, so this build does too.
- *Going live:* merge (nothing changes while `SPIX_PICK_EVIDENCE` is off); the owner adds `SPIX_PICK_EVIDENCE=on`
  to `.env`; the website is restarted (asked first).

**D84 — A sample match behind a link, so the pick evidence can be seen during the break (9 Nov; frontend).** The owner
asked for "a dummy match for today": D83 went live at 18:51, and no club match is played before 20 Nov. Opening
`/app?preview=evidence` puts one saved real card on today's board, three hours from now (rounded up to the half
hour), labelled as a sample. `?preview=off` ends it; without the link nobody sees it.
- *The card:* Brighton v Brentford, Premier League, 8 Nov (event 1557458), built by the router's own `_card_from_read`
  with the switch on, saved as `Scripts/web_app/static/preview/pick-evidence-card.json`. Its picks, prices ("Prices
  as of 15:56"), story and evidence are the real ones from before that kickoff; only the kick-off time is moved.
  It shows under All and Premier League on Today, never on other leagues or days.
- *Labelled:* a line above the board ("Preview: Brighton v Brentford, played on 8 Nov, is shown as a sample match…
  It is not a real fixture today.") and an amber note on the match page saying the same.
- *Read-only:* nothing is written anywhere. The card is a static file read by the browser; no route, API, database,
  switch or website process changes. Add puts its picks on the browser's own slip, as for any match. The flag lives
  in the tab's `sessionStorage` (`spix-preview`), because the router drops the query after the first page change.
- *Rulings:* (1) A saved past card rather than a made-up match: the live API refuses a fixture after kickoff, and
  invented picks or evidence would show something Spix never said. (2) No change on main's server: a fake fixture
  in the database or the API would reach the scorecard, the dashboard or the Discord bot.
- *Checks:* new `Scripts/tests/test_preview_match_web.js` (the flag, the moved kick-off, the note, the saved card
  drawing the story, a verdict on every pick and a sheet behind every row); all 8 JS test files pass; the 46 real
  cards still draw exactly as main. On 8100 with the real (empty) board, no replay: the sample shows on Today under
  All and Premier League, stays after a page change, is gone on La Liga and on Tomorrow, the sheet opens (Brighton's
  12 matches), `?preview=off` clears it and a plain visit never shows it; phone and desktop, light and dark, no
  sideways scroll. Cache tags `preview-20261109a` (style.css, app.js).
- *Afterwards:* the link can stay unused or the file and the few lines can be removed once club matches return.

**D85 — Cobalt night: the dark theme's greys take cobalt's hue (9 Nov; frontend, owner).** The owner asked which
dark-mode backgrounds suit the cobalt theme. Measured, the dark greys carried mint cream's tint (hue 163-166, chroma
0.015, the same as the light canvas), which reads as green at night: the old turf-green theme under a cobalt bar.
Three options were shown side by side on the real sample match (D84): today's mint night, cobalt night, and the
taste skill's true black. The owner chose cobalt night: "cobalt night is the best looking one".
- *What changes (dark theme only):* the grounds, surfaces, rules and grey text keep their lightness and take cobalt's
  hue (258) at OKLCH chroma 0.005-0.014: `--bg #111316`, `--bg2 #0C0D10`, `--surface #191C1F`, `--surface2 #202327`,
  `--surface-hover #1E2124`, `--border #303339`, `--border2 #61676F`, `--border-soft #24272B`, `--text2 #C1C5CA`,
  `--text3 #9B9FA5`, `--chart-muted #6B7076`; the cobalt washes `#1F2938`/`#2A3648`; the main text is mint cream
  `#F2FFFA`, the light theme's canvas. The cobalt bar, light cobalt, lime cream, amber, red and Away blue are
  unchanged, and so is the light theme. `theme.js`'s `?logo=old` dark chrome follows the new canvas.
- *Why not the others:* true black put pure white on black at night and lost the evidence sheet against the dimmed
  page; navy or slate is ruled out by the taste skill's app-screen rules (style `true-black-flat`, seed 1004214109,
  whose sheet names a cool near-black as the ground for a product with this temperature).
- *Checks:* every text grey 5.9:1 or better on every surface (mint cream 18.1:1 on the canvas), control rules 3.0:1,
  light cobalt 8.7:1, the same lightness steps between ground and cards as before. Before (8000) and after (8100)
  in dark: landing, board, match page, evidence sheet, slip, Research Area, methodology and the phone match page;
  no sideways scroll. All 8 JS test files pass. `DESIGN.md` and `docs/brand/color-palette.md` updated. Cache tags
  `night-20261109a` (style.css, theme.js).

**D86 — The landing page's first screen follows the app again (9 Nov; frontend, owner).** The owner asked for the
landing preview's first screen to reflect what changed since it was built: the colours (D80, D85) and how the match
cards look (D59-D63, D82-D83). Built with the taste skill's restyle path (before and after inspected into
`.taste-skill/landing-before` and `landing-after`). Landing preview only (`landing-preview/`); the website is
untouched.
- *Colours, the whole page:* turf green becomes cobalt `#0246A4` (bar, trust band, footer, active tab), neon yellow
  becomes lime cream `#D5F097` (the main button, the highlighted figure), the light ground mint cream `#F2FFFA`, and
  the night sections and the dark theme take the app's cobalt night values (`#111316`/`#191C1F`/`#202327`, light
  cobalt `#88B4F2` for actions). The secondary button uses cobalt in light and light cobalt in dark, as in the app.
  `theme-color` is cobalt.
- *The example panel is now the app in its dark theme:* the Research Area as before, then "View match" opens the match
  page with "How Spix reads it", the Most likely tiles (verdict, detail, past matches at similar odds, price, Add),
  which the hand swipes through, and the Value card ("Worth it at 1.86 or better"). It opens the evidence sheet behind
  "Arsenal's 12", adds Arsenal +0.5, Both teams to score and Over 2.5 goals with the Add buttons (the bet slip bar
  rises with the first leg), drops Over 2.5, and opens the bet slip: "Chance both land", about 2 in 5, 42%, the price
  check line and 18+. The old Chalk Match Read sheet, the "Why" drawer and the list rows with ticks are gone.
- *Figures:* one grid for the whole example (expected goals 1.6 and 1.3) run through the app's own `jointChance` and
  `chanceWords`: Arsenal 44%, draw 24%, Chelsea 31% (99 by rounding, as the app shows it), Arsenal +0.5 69%, both
  teams to score 58%, over 2.5 goals 55%, the two legs together 42%. The lead, the verdicts and the detail lines
  follow `pick_evidence.py`'s rules (favourites at a 12-point gap; a group agrees at 60%). Corners are not combined
  with goals legs, because the app's slip refuses that. The 12 matches in the sheet (6 won, 3 drawn, 3 lost; Arsenal
  scored in 10, both scored in 8) are sample rows with seasons and no dates, under the panel's "Example" label; for
  the owner to confirm or replace.
- *Today's matches* are cards with a border and "View match" in light cobalt. They still show only the fixtures,
  because the preview server reads only the schedule.
- *Checks:* desktop and phone loops (every 2.5 s through one loop), light and dark with reduced motion (the still
  panel shows the finished slip), tablet; no sideways scroll; every new text pair 6.3:1 or better. The inspector
  reports the same two page-wide findings as before (no photographs, no video), nothing new. All 8 JS test files
  pass. First-screen options shown side by side: A cobalt night with the lime cream button (built), B with a mint
  cream button, C on a cobalt field.

**D87 — The website's home page shows the D86 animation instead of the illustrative example (10 Nov; frontend,
owner).** The owner asked for the landing preview's animation on the production home page, in place of the
"Illustrative example" card (Arsenal v Chelsea, "No bet"). The headline, the line under it and the "Explore the
matchday board" button stay as they were.
- *What it is:* the same panel, scenes and figures as D86 (Research Area, match page, evidence sheet, Add, bet slip,
  "Example" label, 18+ line), always in the cobalt night colours, on the light and the dark home page alike. The old
  card's "not a live recommendation" line is replaced by the panel's "Example" label.
- *How it is kept apart from the app:* `hero-run.css` scopes every rule and colour under `.hero-run` and sizes the
  panel by its own width (container queries at 640, 520 and 340 px), so nothing reaches the app. `hero-run.js` uses
  IDs starting `hr-`. The home page and the board share one page, so the panel can start hidden: it measures again
  when its size changes and starts the first time it is seen. Reduced motion shows the finished slip, still.
- *Layout:* below 980 px the hero stacks, so the panel gets the full width. `landing.css` loses the old example's
  rules (no other page used them).
- *Cache tags:* `hero-20261110a` (landing.css, hero-run.css, hero-run.js). No migration, no `.env` line; the files
  are read from disk and the page is not cached, so the merge should need no restart.
- *Checks (8100):* desktop (panel 575 px) and phone loops; /app first, then Home starts the loop; light and dark;
  reduced motion; no script errors and no sideways scroll. All 8 JS test files and the 17 web tests pass. The 12
  sample rows in the evidence sheet are still for the owner to confirm (D86).

**D88 — The daily refresh no longer fails when the measurement job writes during it (10 Nov, owner; backend).** The
10 Nov 13:15 refresh failed in `platform_incremental_sync`: 8 fixture updates ("database is locked", `UPDATE fixtures
SET last_fetched_at`) within 20 ms, none of them waiting. The 14:15 retry passed, and the refresh finished at 15:01,
so the gate was shut for about 1 h 45 min (no matches that week). The owner approved both fixes: "Yes, both fixes".
- *Cause:* the prediction-measurement job (every minute) found the refresh holding the gate and still wrote a
  "refresh_deferred" run record to `sync_runs`. That was a write outside the gate, in the code since 25 Sep. The
  sync puts each fixture in a savepoint (`session.begin_nested()`). With pysqlite, that starts a transaction whose
  reads hold SQLite's read lock, so when the update needed the write lock the heartbeat held, SQLite refused at once
  instead of waiting, because waiting could deadlock. The failed fixture's `continue` kept that read lock, so the
  heartbeat could not commit, and every remaining fixture of that competition failed the same way until the
  competition's commit.
- *Evidence:* `sync_runs`, read inside the gate after the refresh: each burst started 6–80 ms after a heartbeat
  record:
  - 10 Nov: record 27735 at 11:15:08.264 UTC; failed updates .344–.365.
  - 4 Nov: record 23524 at 05:15:28.247; 20 failed updates, .253–.314.
  - 27 Oct: record 19393 at 05:45:34.828; 20 failed updates, .869–.911.
- *Confirmed 12 Nov (orchestrator):* the 11 and 12 Nov refreshes synced with `error_count` 0 (sync runs 28529 and
  28730), and the log has no lock errors after the 10 Nov failure. D94's `stats_questions_file` stage passed both
  days (94 s, 75 s).

  On a scratch SQLite file, the same savepoint, read and update fail in 0.001 s while another connection holds the
  write lock. Without the savepoint they wait and succeed, and a reader alone only makes them wait. Ruled out:
  - the website and the 8100 staging site, which only read `platform.db`;
  - the owner dashboard, which opens it read-only and inside the gate;
  - pick evidence (`read_gate`, reads only);
  - the Match Read worker, which writes nothing while blocked.
- *Fix (a), the sync:* `pipeline._upsert_fixture`. On a lock error with short transactions (the daily refresh), it
  ends the transaction, which releases the read lock so the other writer can finish, waits 0.1, 0.2 or 0.3 s and
  tries the fixture again, up to 3 times. Nothing uncommitted is lost, since each fixture commits on its own. A
  lock that outlasts the retries is a fixture error as before, but no read lock is kept. Without short transactions
  nothing is retried, since ending the transaction would discard the run's earlier writes. `db.database_busy` is
  the lock check, now shared with `retry_database_busy`.
- *Fix (b), the measurement job:* no write at all while the refresh holds the gate. The deferral still shows in
  its log (`prediction-measurement.stdout.log`), as the Match Read worker's does.
  - What read those records was checked. Its Telegram alerts work from the run's own result, which skips deferred
    runs and is unchanged. The refresh alerts use their files. The scorecard and the true close read only the
    control row.
  - Only `MeasurementRuntime.status()` (the health report and `measurement-status`) sees the change: during a
    refresh longer than 5 minutes it reports the job as stale rather than deferred. Both give "warn", as before, and
    no alert reads it.
- *Not changed:* the detail stages (statistics, players, events), whose failures already re-fetch the match next
  run; the bootstrap. The 19 and 26 Oct failures were a different kind: a commit that failed after the full 2 s
  wait, which is what a long read does (23 Oct finding). Their cause is still not established.
- *Checks:* 3 new tests on a scratch SQLite file (another connection holds the write lock: the sync lets it finish
  and retries; a lock that outlasts the retries fails the fixture without keeping the read lock; no retry without
  short transactions). The measurement test now checks that nothing is written while blocked. Full suite 2,940
  passed, 4 skipped, plus the 3 known worktree errors. The pinned golden check is unchanged across 54 fixtures.
- *Picks:* unchanged. No schema change, no `.env` line, no restart: the refresh and the measurement job start a
  fresh Python process each run, and the website does not run this code.

**D89 — The home page animation has a light version, and its line's dots sit on the line (10 Nov; frontend,
owner).** The owner found two faults on the live home page (D87).
- *The dots were 4 px left of the line* whenever the panel is 640 px wide or less, which is every desktop and laptop
  (575 px at 1440 and 1920, 552 at 1280). D87's narrower-panel rule moved the labels in and the dots with them, but
  not the line. The line and the dots now share one centre (`--rail-x`), and the labels move by their own amount
  (`--rail-pad`). Measured at six widths from 390 to 1920, light and dark: the dots were off by 4 px at the three
  desktop widths on the live site, and are off by 0 at all of them now. The landing preview never had that rule.
- *The panel was dark on the light page too.* Its tokens now take the app's own (`--night-2` is `--surface`,
  `--lit-2` is `--text2`, `--go` is `--accent`, and so on; chart-1 and chart-2 come straight from the app), so it is
  the app's light match page in the light theme and cobalt night, unchanged, in the dark one. Three colours that were
  fixed are now set per theme: the dim behind the evidence sheet is the app's `--overlay`; the click ring is cobalt
  in light (lime cream would vanish on mint cream) and lime cream in dark; the pointer is white with a fixed dark
  edge in both, like a real pointer (its edge was `--night`, which would turn white in light).
- *Checks (8100):* a whole light loop on desktop, the still slip, phone light and desktop dark; no script errors, no
  sideways scroll. All 8 JS test files and the 17 web tests pass. Cache tag: hero-run.css at `hero-20261110b`. No
  migration, no `.env` line, no restart.

**D90 — Tall team crests stay inside their boxes (10 Nov; frontend, owner).** The owner saw Tottenham's crest run out
of its box in the Research Area's Corners per match board.
- *Cause:* the crest boxes (`.avatar` in the Research Area, `.match-card-emblem` on match cards) are one-cell grids
  with the image at 100% height. The cell's row was sized from the image, so a crest taller than it is wide stretched
  the row beyond the box. Tottenham's crest is 82 × 150: drawn at 34 × 55 in a 34 px leader row, 64 × 104 in the
  64 px team page header, and 28 × 46 on a 28 px match card, where `overflow: hidden` hid the problem by cutting off
  the crest's lower part. Square and wide crests never stretched it, so only Tottenham showed it.
- *Fix:* both boxes get `grid-template: minmax(0, 1fr) / minmax(0, 1fr)`, one cell the size of the box, so
  `object-fit: contain` fits the whole crest in.
- *Checks:* a browser check of all three places with Tottenham's crest fails on the live site (8000) and passes on
  this branch (8100), image and box the same size. A sweep of every avatar in Players, Teams and Referees and every
  emblem on the preview board finds Tottenham as the only mismatch live, and none on this branch; photos, other
  crests and initials are unchanged. All 8 JS test files and 87 web and research tests pass. Cache tags:
  style.css at `crest-20261110a` on all five pages, research.js and research.css at `crest-20261110a`. No
  migration, no `.env` line, no restart.

**D91 — Stats questions: a design sketch (10 Nov; backend, owner asked).** The owner's idea: since the stats are in
SQL, a question box could answer with a query instead of an embedding search. Design:
`docs/superpowers/specs/2026-11-10-stats-questions-design.md`. Draft, nothing built.
- *Data checked (gated, read-only):* 32,247 finished matches in the 13 competitions since 2019/20, about 64,500
  team rows and 916,000 player rows, a referee on all but 15 matches (943 referees under 1,599 spellings).
- *Main calls:*
  - Questions never run on `platform.db`. They run on a separate `Index/stats.db` of flat, pre-joined tables, built
    by the daily refresh as a best-effort stage (exit 1 keeps yesterday's file) and swapped in whole.
  - The language model only chooses among seven tested question types and fills their checked parameters. The code
    counts, so the model writes no numbers.
  - Free-form SQL is for the owner only at first, in the owner dashboard, on `stats.db`, read-only, with a 2-second
    limit.
  - Phases: the stats file and the question types (no model), then the owner's trial, then bettors.
  - Two switches, off by default: `SPIX_STATS_STORE` and `SPIX_STATS_QUESTIONS`. No change to `platform.db`, no
    migration, no pick changes.
- *The owner's answers (10 Nov):*
  - It is tested first as a fourth tab at the top of the Research Area, not on the match page.
  - Free members get one question a day. Paid members get 50 (the owner confirmed it after the cost estimate: "75
    cents a user is fine"), and the site stops at 2,000 a day.
  - The model is the cheapest GPT model that is enough: `gpt-6-luna` ($0.10 in and $0.50 out per million tokens,
    about $0.0004 a question; OpenAI's pages, 10 Nov). `gpt-5-nano` is cheaper, but it shuts down on 11 Dec 2026.
  - Still open: OpenAI credit, needed from phase 2.
- *Cost per member (estimate, 10 Nov):* about 1 cent a month for a paid member who asks 5 questions a weekend, at
  most 1.5 cents for a free member, and at most 75 cents for a paid member at the cap every day. The whole site
  stops at about $1 a day.

**D92 — Stats questions prototype, separate from the website (10 Nov; backend, owner).** The owner approved the D91
workflow page and asked for a prototype "separately of the website, then we can decide whether to add it". It lives
in `Scripts/ops/stats_questions/`. It is not wired to the website or to any scheduled job, and changes no picks.
- *The stats file* (`store.py`): `Index/stats_questions/stats.db`, built by hand with `build()` inside
  `data_access()`. It makes three reads per season (team rows, player rows, matches) through the Research Area's
  own queries and count rules (`ResearchRepository`, `normalize_research_row`, `referee_aliases`), each in its own
  session. The first build on 10 Nov took 18.5 s and made a 128 MB file: 28,988 matches, 57,976 team rows, 650,939
  player appearances, 420 teams and 719 referees, with data up to 8 Nov. These counts are smaller than D91's
  because they follow the Research Area: comparable rounds only (no qualifiers or play-offs), and only players who
  played.
- *The seven question types* (`questions.py`) check every parameter against fixed lists, count in SQL and word the
  answer from fixed templates (`stats_answer.v1`). Names match whole words before prefixes, so "Saka" is a Saka
  and not Sakamoto. A much busier namesake (twice the minutes or matches over this season and last) wins outright,
  so "Haaland" is Erling Haaland and not M. Haaland of Brann. Otherwise the card asks "Which one?".
- *Found on real data:*
  - Anthony Taylor has no matches in 2026/27, so his card says it shows 2025/26.
  - Tottenham's home corners this season include 19–0 against Palace and 11–1 against Villa. Those are
    API-Football's own rows, not a mistake in the build.
- *The model step* (`model.py`): `gpt-6-luna` gets the seven types as strict function tools plus `decline` (asks
  for a bet / not football numbers / not covered), with `tool_choice="required"`, at most three choices, and
  `store=False`. Empty choices take the type's defaults. The code counts every answer, and a decline gets a fixed
  line (a bet request is pointed to the matches page). One follow-up: the page sends the previous question and its
  choices. About 2,500 tokens go in per question (D91 estimated 2,000), so still about $0.0004. OpenAI errors become
  a plain kind and status, never their raw text. "No credit" matches both the code `insufficient_quota` and the 9 Nov
  shape (type `insufficient_quota`, code `credit_balance_exhausted`). `STATS_QUESTIONS_MODEL` can swap the model
  for the trial.
- *Bet words are logged, not used as a gate* (my call). Whale chat's `is_betting_request` also flags "what are the
  odds Saka scores", a fair stats question. So the model decides, and the log keeps the check's answer, for the
  trial to show whether a gate would help.
- *Free SQL* (`free_sql.py`, owner only): one statement on the read-only stats file, with an authorizer allowing
  only SELECT, READ, FUNCTION and RECURSIVE. It stops at 2 s and 500 rows, and shows the SQL beside the rows. In
  words, the model writes the query (`run_sql` tool, schema in the instructions, about 700 tokens). It can also be
  typed, with no model.
- *The log* (`log.py`): `Index/stats_questions/log.db`, beside the stats file. D91 said `Index/stats_questions.db`;
  one folder keeps both files together (my call). It holds the question, choices, answers, model, time, tokens,
  cost, the bet-words flag, and the owner's Right/Wrong verdict with a note. The summary counts only questions the
  model read, since hand checks cannot be misread. The site ceiling (2,000 model questions a day, D91) is checked
  before each call. The per-member limits wait for accounts: the prototype has one user.
- *The page* (`__main__.py`, `page.html`): `python -m Scripts.ops.stats_questions serve` on 127.0.0.1:8400
  (localhost only, as the owner dashboard), with Ask, Choose it yourself (no model, no cost), Free SQL and Log tabs.
  It uses the live site's cobalt tokens, copied, and the 18+ line. `build`, `ask` and `choose` also run from the
  command line. Checked in headless Chrome at 1280 px and 390 px, light and dark, on real data, without calling
  OpenAI.
- *Checks:* 38 tests (4 on the build, 13 on the question types, 12 on free SQL, the log and the model with a
  stand-in client, 9 on the server). The full suite has 2,978 passed and the 3 known worktree-only errors in
  `test_phase4_baseline_freeze.py`. The pinned golden check is unchanged (54 fixtures). No migration, no `.env`
  line, no restart. The model step needs OpenAI credit, and no paid call has been made.
- *Follow-up (10 Nov, after the merge; found by the orchestrator's review):* a hand-typed choice missing its stat or
  name (`{"type": "team_average", "params": {"team": "Arsenal"}}` through Choose it yourself or the `choose`
  command) raised `KeyError` instead of returning a card. A value with no default that cannot be empty now gives an
  "invalid" card ("The stat is missing."). The model path could not hit it, because its tools require every value.
  1 new test, 39 in all.

**D93 — The Research Assistant tab on the website (10 Nov; frontend, owner).** Built from D94's owner request and
the design's "The website tab" section, after mockups on real answers (empty, answers, visitor, limit; desktop,
phone, dark).
- *Where:* the top bar (Fixtures · Research Area · Research Assistant · Best Bets) and the phone menu ("Ask about a
  team, player or referee"), at `/app#assistant`. The tab shows only while `/status` says the assistant is on
  (`html[data-assistant="on"]`), so it goes away if `SPIX_STATS_QUESTIONS` is turned off.
- *What it shows:*
  - one question box (300 characters) with the questions left today;
  - five example questions that only fill the box, so asking stays the member's own step;
  - each answer under its question, with "Read as:" in words, never the raw parameters (a picked name shows its
    label, not its `#id`);
  - each card's scope, headline, details, table and note (a small-sample note in amber), with "The N matches
    behind this" closed until opened;
  - "Which one?" names as buttons that send the pick to `/choose`, and a betting question pointing to Fixtures;
  - "What it can count" beside it on wide screens and below it on phones, then "Past matches, not predictions",
    18+ and GamCare at the foot.
- *Who:* visitors see "Sign in to ask the Research Assistant. Free accounts can ask one question a day." and Log in.
  At a member's limit the box greys out and says so. At the site's limit it shows the API's own message. A
  follow-up sends the last question and its calls as `previous`. Answers live in the page only: a reload or a
  sign-out clears them.
- *Found while checking:* the examples stayed on screen when a limit turned the box off. They now show only while
  the box can be typed in.
- *Checks (8100):* the page's API calls were answered in the browser from real answers, counted from the read-only
  stats file, so no question reached OpenAI or the log.
  - The visitor view used the real status call.
  - States checked: visitor, empty, six answers with a "Which one?" pick, member limit, site limit, phone, dark,
    the phone menu, switched off. No script errors and no sideways scroll.
  - New `test_research_assistant_web.js`, on real answers in `Scripts/tests/fixtures/research_assistant_answers.json`.
    All 9 JS test files and 35 web tests pass.
  - Cache tags: style.css and app.js at `assistant-20261110a` on all five pages.
  - No migration, no `.env` line, no restart (static files).
- *Still open:* the privacy line (open items). Both switches are on, so members see the tab as soon as this is merged.

**D94 — The Research Assistant on the live website (10 Nov; backend, owner).** The owner, after trying the D92
prototype: "i like it. works well. lets add it as a separate tab to the production website. the one at port 8000.
name the tab "Research Assistant"". Asked where and who:
- *Owner's choices:* its own tab in the top bar (Fixtures · Research Area · Research Assistant · Best Bets), not the
  Research Area's fourth button of D91. Signed-in members only: 1 answered question a day on a free account, 50 on a
  paid one, and 2,000 for the whole site. This skips D91's owner-only trial; the owner's questions on the local page
  were the trial. The design's new section, "The website tab", has the data format the frontend builds on.
- *Backend, built here:*
  - `Scripts/web_app/routers/research_assistant.py` (`/api/research-assistant/status`, `/ask`, `/choose`), mounted in
    `api.py` and answering only while `SPIX_STATS_QUESTIONS=on`. Members never see cost or tokens. A failed question
    says "unavailable", logs the real reason, and does not use up the member's question. `choose` takes only a pick
    from a "Which one?" card (a `#id`), so it cannot stand in for a question.
  - "Paid" means a paid tier with an active or trial subscription; cancelled or past due counts as free (my call,
    from the site's `tier` and `status`).
  - The log gains `user_id`, `plan` and `source` (added in place to the existing `log.db`). A member's count is their
    answered questions since midnight UTC. The local page's Log marks website questions.
  - `SPIX_STATS_STORE=on` adds a best-effort `stats_questions_file` stage to the daily refresh, just before its
    health check. It runs inside the refresh's own data gate (the inherited lock), so it never waits on it.
  - The stats file's module now loads the platform code only when it builds, so the website opens the file without
    it.
  - Fixed "1 goals in 7 matches", from the owner's Madueke question: a total of 1 now takes the singular.
- *Found in the owner's log:* the model read both of the owner's questions as meant. It pointed "I want to bet cards
  on the arsenal chelsea game" to the matches page, and found Noni Madueke from "Madueke". About 2,050 tokens in
  ($0.00021), then $0.00006 with the instructions cached, so cheaper than D92's estimate.
- *Frontend, to build:* the tab, from the design's section, with mockups on real answers first.
- *Before going live:* the privacy line (open items), two `.env` lines (`SPIX_STATS_STORE=on`,
  `SPIX_STATS_QUESTIONS=on`) and a website restart. All are the owner's.
- *Checks:* 14 new tests (12 on the website API, 1 on the refresh plan, 1 on the log's member counts) and 1 on the
  singular wording.
- *Held at review (orchestrator, 10 Nov), fixed the same evening:*
  - `/choose` took any `"#id"`, so a free account could get unlimited answers by calling it directly. It now
    answers only a pick from a "Which one?" card this member was shown today (`log.shown_today`): the same type and
    choices, with the card's field set to one of its options.
  - `previous` had no size limit (a crafted one put 200,093 characters into the prompt). The API now refuses one
    over 4,000 characters of JSON (422). The model step keeps only the types' own parameter names with plain values
    up to 100 characters, and caps the choices at 1,000 characters.
  - Left as is: the member limit is checked before the call and recorded after, so parallel requests could go a few
    over.
  - The orchestrator found both switches already on in `.env` (saved 19:45), so the merge needs the owner's yes.
  - 4 new tests.

**D95 — The team's next match in Research Assistant answers (10 Nov; backend, owner).** The owner: "Can we also add
something like Brentford average 3.6 corners AND they are predicted to get "n" this match?" A bettor asks to judge a
line from their betting app, and Spix already has a pick for that market in the team's next match.
- *Owner's choices:* of four subtle mockups on real data (artifact 8VvYQo5NhZimpjRGjSixAu), option B: one more row in
  the answer's table ("Spix expects v Brighton, Sun 8 Nov … 9.5") and one line under it with Spix's pick in the lime
  marker. No line ladder ("clutters the page"), so a question about a line gets the same pick, not that line's chance.
  Straight to the production website (owner: "lets go ahead and introduce it into the production website").
- *Backend, built here:* `team_average` and `line_record` cards gain `subject` (team id, name, stat, this season or
  not). `data_platform/services/next_match.py` builds `next_match` from the card the match page shows (its "Corners
  expected" or "Goals expected" and the market's suggestion in `recommendations.v1`), and
  `FixtureScheduleRepository.next_for_team` finds the team's next unplayed fixture in a league Spix reads. The website
  router adds it to `/ask` and `/choose` answers, through the match page's own actionable check, and the owner's log
  keeps it. Corners and goals only: cards and shots on target stay out of the picks (D61).
- *My calls:* the next match whatever its venue; before its read, a note saying when the read comes out (96 hours
  before kickoff); "No pick from Spix in corners for that match." when the market has none; no switch of its own,
  since it only shows a pick that is already public and the tab is behind `SPIX_STATS_QUESTIONS`.
- *Checked on real data* (gated, read-only reads): Brentford's next match today gives "Spix's read of Brentford v
  Everton (Mon 23 Nov) comes out from Thu 19 Nov." The 8 Nov read of Brighton v Brentford, rebuilt, gives 9.5
  corners expected and Over 8.5 corners (70%, 1.36), and goals 1.3 for, 1.9 against, 3.1 in the match, Over 2.5
  goals (61%, 1.57): the match page's figures.
- *Found:* 8 Nov 2026 was a Sunday; the first mockups said "Sat 8 Nov" (corrected on the canvas).
- *Frontend, to build:* the row and the pick line, from the design's new section "The team's next match".
- *Checks:* 12 new tests (6 on the service, 1 on the schedule query, 4 on the website API, 1 on the cards' subject).
  No migration, no `.env` line; a website restart after the merge.

**D96 — The team's next match on the Research Assistant's cards (10 Nov; frontend, owner).** D95's display, built
from the owner's choice on the canvas (option B, "A row in the table").
- *What it shows:*
  - `team_average`: one more row in the For / Against / In the match table, the `label` then Spix's figures. A
    missing figure is a grey dash (corners have only the match's), and only the match figure is bold. No colour.
  - Under the table: "Spix's pick for that match: **Over 8.5 corners**, about 2 in 3, at 1.36." The pick sits in the
    lime marker, as the answer's one marked thing. A "Match page" link follows.
  - `line_record` has no such table: "Spix expects **9.5** corners v Brighton, Sun 8 Nov." sits above the same pick
    line. It never shows the chance of the line that was asked (owner).
  - No pick: the backend's note in grey, still with the link. Before the read is out: only the note, in grey.
  - The footer adds "Spix's figures for Brighton v Brentford as of Sun 8 Nov, 13:56", in the viewer's clock like
    the board's prices.
  - No `next_match`: the card is as before.
- *The link:* the match page opens on the match's day of the board, then the match. The board showed only the
  selected day, so `openFixture` picks the day first. A match the board cannot show (another league chosen, or past
  its week) leaves the board open on that day.
- *Real data:*
  - Brentford's answers as they looked before Brighton v Brentford (8 Nov) were counted by the merged question code
    on a scratch copy of the stats file with nothing from 8 Nov on (deleted after use). They match the canvas: 4
    matches, 3.8 / 3.5 / 7.2, over 7.5 in 2 of 4.
  - Each answer has the `next_match` the backend's `entry()` builds from the real card.
  - The waiting case is today's real one: Brentford v Everton, read from Thu 19 Nov.
  - Kept in `Scripts/tests/fixtures/research_assistant_next_match.json`. Its no-pick case takes the pick away, as
    the backend's test does.
- *Checks (8100):* the page's API calls were answered in the browser from those answers, so nothing reached OpenAI or
  the log.
  - Views: desktop light and dark, phone light and dark, waiting and no pick. No script errors, no sideways scroll,
    and no table wider than its card (the row's label wraps on a phone).
  - "Match page" opened Brighton v Brentford, from the saved card `?preview=evidence` puts on today's board.
  - New `test_research_assistant_next_web.js`. All 10 JS test files and 45 web and next-match tests pass.
  - Cache tags: style.css and app.js at `nextmatch-20261110a` on all five pages.
  - No migration, no `.env` line. It goes live with D95's restart (static files; the field comes with the restart).

**D97 — A follow-up's "he" after a leaders answer (11 Nov; backend, owner).** The owner asked "what referee gives the
most fouls per match in the premier league" (Chris Kavanagh, 26.9), then "and how many cards does he give?", and got
the fouls table again: "Giving fouls again instead of cards." The log shows the model copied the previous choice
unchanged (leaders, referee, fouls).
- *Cause:* a follow-up sends the model the previous question and its choices, never its answer, so "he" had no name
  to point to. With nothing to point at, it kept the old choice whole, stat included.
- *Fix:* a leaders answer now carries `named`, the names it lists (a player without the club). For a follow-up,
  the code reruns the previous leaders choices on the stats file and adds "Names in its answer, in order: Chris
  Kavanagh." (at most 5) to the prompt. Two rules are added: "and cards?" changes the stat, and "he", "they" or
  "that team" mean a listed name, asked with its own type (a referee's cards take the referee type).
- *My calls:* names are recounted rather than sent by the page, so the page needs no change and cannot inject
  them; after a stats refresh between the two questions, the list can differ from the one shown (rare, harmless).
- *Checked:* on the real stats file, the owner's follow-up now builds a prompt naming Chris Kavanagh. Six real
  gpt-6-luna calls (owner's yes, $0.0006 in all) all chose right. "And how many cards does he give?" gave Chris
  Kavanagh's cards, 4.9 a match, both after a fresh first question and with the logged one. "And how many do
  they get away from home?" after the corners table gave Tottenham away. "How often does he get 2 or more?" after
  the shots on target table gave Erling Haaland, 2+ in 6 of 10. "And at home?" after Brentford's corners still
  gave Brentford at home.
- *Checks:* 3 new tests. Full suite 3012 passed, golden unchanged. No migration, no `.env` line; a website restart
  after the merge.

**D98 — The home page's first section becomes Spix's read of a match (11 Nov; frontend, owner).** The owner asked
for a home page in the style of a drinks brand's hero, with the text overlapping, built with the taste skill as a
static page first. On seeing it: "this is great, lets implement this into the production website", in place of the
first section (D87's "A clearer view of matchday" and the Arsenal v Chelsea animation).
- *What it shows:*
  - "EVERY MATCH, / READ FOR YOU", heavy then light.
  - Three tilted packs float over the end of the headline, with a shadow under them.
  - The packs are Spix's real read of Brighton v Brentford (Sun 8 Nov, prices as of 13:56): Goals, Over 2.5, about 3
    in 5, 1.57; Corners, Over 8.5, about 2 in 3, 1.36; Result, Brighton to win, about 1 in 2, 1.92. Each has the
    cobalt band, the pick in the marker, both crests, what Spix expects and the kickoff.
  - One line under the headline: "Spix reads each match with statistical models and shows the likeliest picks, each
    with its chance and a typical price. You build the bet." Then "See the matches" (to the board) and a round play
    badge.
  - The play badge steps the Corners pack through that match's real lines, 6.5 to 11.5, with each chance in words and
    each price, then back to Over 8.5 in the marker.
  - The caption says it is an example and when the prices were taken: "Browse without an account · 18+ · Betting
    involves risk. Get help from GamCare".
- *My calls:*
  - The site's cobalt top bar stays; the concept's own nav and its "Now on Spix" bar are left out (same jobs, and the
    Research Assistant needs an account).
  - The section sits on `--bg2` in the light theme so the light packs stand off it; in the dark theme it is the page.
  - Visitors who are signed in see it too, as before: `/` is one page for everyone.
- *How it is kept apart:*
  - `home-hero.css` puts every rule under `.home-hero`, and `home-hero.js` uses IDs starting `hh-`.
  - Sizes follow the content width (container units), so the overlap is the same from 1180 px to wide screens.
  - The packs keep their own colours in both themes.
  - The chances are said by the board's own `chanceWords`, so the words match the board.
  - Below 1000 px the packs sit under the headline and run into its second line. Reduced motion keeps the run but
    nothing turns, floats or rises.
- *Files:*
  - New: `home-hero.css`, `home-hero.js`, and `static/home/` (the two crests from API-Football's image server, and
    the white wordmark from `docs/brand/logo`).
  - `hero-run.css` and `hero-run.js` are deleted. `landing.css` loses the old hero's rules but keeps `.landing-primary`,
    which the methodology page's calculator uses.
  - Cache tags: `home-20261111a` (landing.css, home-hero.css, home-hero.js).
- *Checks (8100):*
  - Desktop 1440, laptop 1180, tablet 768 and phone 390, light and dark: no script errors, no sideways scroll.
  - The run ends on the pick and is announced. "See the matches" opens the board; Home brings the section back.
  - Reduced motion holds still.
  - New `test_home_hero_web.js`: the run's words and prices, the packs' printed chances against `chanceWords`, and the
    old hero gone. All 9 JS test files pass.
  - Full Python suite: 3012 passed, 4 skipped, 3 errors. The errors are all in `test_phase4_baseline_freeze.py`, and
    none comes from this change. In a worktree, `Index` is a link to the main folder's, so the replay's guard resolves
    `Index/ml_models/model_r2.json` outside the worktree and stops with `non_frozen_data`. The main folder's `Index`
    is a real folder, so the merge check should not hit it (backend's file, for them to note).
  - Compare: the checkpoint commit before this one, and before/after screenshots at each width.
  - No migration, no `.env` line, no restart (static files, page not cached).

**D100 — The landing page takes one ground, the play wheel goes, and the cards clear the headline (12 Nov; frontend,
owner).** The owner liked D98's hero and asked for four things:
1. the rest of the landing page on the hero's colour;
2. no "See how Spix reads" wheel, with the corners card running by itself;
3. the cards lower, never covering the text, especially on phones;
4. on desktop, two versions to choose from: a smaller headline, or the same headline with the cards further right
   and down. The cards' size and design stay as they are.
- *What changed:*
  - The whole landing page (`#landingPage`) sits on the hero's ground: `--bg2` in the light theme, the page's `--bg`
    in the dark. The hero has no background of its own. The line between the hero and the next section is back, since
    no colour change separates them now.
  - The play badge, its ring and its spoken status are gone. The corners card runs through 6.5 to 11.5 and back to
    Over 8.5 by itself: 0.8 s a line, 1.1 s before the pick, then the pick held for 4 s. It first runs 2.5 s after it
    comes on screen, and it runs only while it is on screen, the tab is open and no pointer rests on it. With reduced
    motion it stays on the pick. Each card is now one picture with its label (`role="img"`), so a screen reader never
    hears a line mid-run.
  - Version A (the default): the headline is 9.6 container units instead of 11.4 (123 px instead of 146 px at 1440),
    and the cards sit 40 px lower.
  - Version B (`?hero=b`, desktop only): the headline keeps its size. The cards move right into the page margin by up
    to 40 px, and down by 160 px, plus 2.5 px for every pixel of margin they could not use. On short screens the section
    grows to hold them. The caption moves under the button.
  - Tablet and phone (both versions): the cards sit a fifth of a card below the headline instead of overlapping it.
  - Where the margin is too thin for the tilted right card (1000 to 1300 px), the cards step in, so its corner is no
    longer cut by the window edge, as it was in D98.
- *Measured on 8100* (each card's tilted outline against the ink of each headline line, at the top of the float and
  also lifted straight, as on hover or mid-run; the smallest gap at any of 1920, 1440, 1366, 1280, 1180, 1024, 768,
  390 and 360 px):
  - A: 21 px on desktop, 15 px on tablet, 8 px on phone.
  - B: 10 px on desktop.
  - Live D98 overlapped by 68 px on desktop, 53 px on tablet and 21 px on phone.
- *The owner's choice (12 Nov):* "version a for sure". B's rules and the `?hero=b` switch are taken out (02447aa
  has them, to bring back for a look); the old link now shows A. Against B: on a 1366 × 768 laptop it pushed the
  cards' lower half below the first screen.
- *Files:* `home-hero.css`, `home-hero.js`, `index.html`, `landing.css` and `test_home_hero_web.js`. Cache tags are now
  `home-20261112b`.
- *Checks:*
  - No script errors and no sideways scroll, at desktop 1440, 1366 and 1180, tablet 768 and phone 390, in light and
    dark, in both versions.
  - `test_home_hero_web.js` now covers the loop with fake timers (two runs in a row, the beats, stop and restart, one
    timer at a time), and that B is gone. It also calls the page's own timers the way a browser does: an "Illegal
    invocation" in the first build was caught there. All 11 JS test files pass.
  - Full Python suite: 3012 passed, 4 skipped, and the 3 known worktree `Index`-link errors in
    `test_phase4_baseline_freeze.py` (D98).
  - The taste lint passes `home-hero.css`. `landing.css` has the same 8 flags as before, all in the older sections.
  - Compare: the checkpoint commit 13e9647, and screenshots of live D98, A and B at each width.
  - No migration, no `.env` line, no restart.

**D99 — Home page wins reel: which wins, and the data (12 Nov; backend, owner).** The owner asked for a slow, endless
reel of last week's best real wins on the home page, with cards like the match cards ("Infinite Horizontal
Marquee", staggered heights, rotations of about ±5°, a truly seamless loop). The order: sketch the cards first, then
the motion, and code nothing for production until a design is agreed. The frontend designs it with the taste skill;
the backend prepares the data. Design: `docs/superpowers/specs/2026-11-12-home-wins-reel-design.md`.
- *Owner's choices:* the highest typical prices that came in, from both lists, one per match, about 12 cards; and a
  "said vs happened" line beside the reel, so the losses are not hidden (identity.md section 7).
- *My calls:*
  - only picks the site still showed at kickoff (D70's record), from the lists' go-live on 4 Nov at 19:50;
  - won means full time on 90 minutes;
  - Value wins are priced by the same option's typical price on the card;
  - the week is the latest Monday-to-Sunday with a graded pick, kept through a break;
  - the record line covers both lists, with picks, won, lost, void, the average chance, expected wins and the share
    that came in (Value added at the frontend's request, so a Value winner never sits next to a Most likely-only
    record);
  - it will be a daily best-effort refresh stage writing `Index/home_wins.json`, served by `GET /api/home/wins`,
    built from `platform.db` and not the owner dashboard's file.
- *Real data (4–8 Nov):* 118 matches had picks at kickoff. Most likely: 353 picks, 248 won, said 69.0%, happened
  70.3%. Value: 10 picks still on the site at kickoff, 3 won, 5 lost, 2 void, about 4.5 expected. The 12
  highest-priced wins run from 4.10 (Value, Over 5.5 goals, Cambuur 2–5 PSV, given 23%) to 1.56. The
  sample went to the frontend in the proposed `home_wins.v1` shape.
- *Finding:* of 61 Value publications for those matches, only 10 were still on the site at kickoff. Later reads
  dropped the rest when the price moved: Valencia v Real Madrid had three Value picks published between 3 and 6 Nov
  and none at kickoff. The owner dashboard's Value record (D79) counts every publication, so its Value figures are
  not the same as "what a visitor saw at kickoff". Nothing changed; the owner decides whether the dashboard should
  show both.
- *Why the other 51 came off (13 Nov; the owner asked, checked read by read).* Each match is re-read about every 6–7
  hours (a median of 12 reads before kickoff), and each read checks a Value pick again from scratch. The read that
  took each pick off said:
  - 23: the edge fell under the 2% bar, because the price got shorter or Spix's chance changed (the price check
    caught 10 of these);
  - 17: the price check could not confirm the price, so the pick failed closed: OddsPapi had not seen the bookmaker
    in the last 60 minutes (9, D45), the bookmaker had suspended the line (6), or OddsPapi does not carry it (2);
  - 9: another rule said no: the chance was too thin for the line (5, four of them handicaps), or the market's best
    line had only one side priced (4);
  - 2 were still picked, but their last read was over the 120-minute limit at kickoff, so the board showed no card
    (Brest v Lyon, Freiburg v Union Berlin; next point).

  Timing: 1 of the 42 Value picks published more than 6 hours before kickoff lasted, and 9 of the 19 published
  later did. This corrects the finding above: a moving price explains about half, not all.
- *Finding: the Mac slept on both weekend mornings (13 Nov).* The lid was closed, on battery:
  - Sat 7 Nov, 05:59–12:44 UTC, in the middle of the daily refresh, which held the data until 13:31;
  - Sun 8 Nov, 02:38–13:48 and 14:53–16:26 UTC; the refresh ran 14:15–16:45.

  No match was re-read in those hours, and the board stops showing a read over 120 minutes old. So 21 of the 139
  matches with reads from 4 Nov 19:50 to 8 Nov had no card at kickoff: 7 on Saturday (Leeds v Tottenham among
  them) and 14 on Sunday (Manchester United v Aston Villa; Napoli v Lazio, read last at 02:15, so hidden from about
  04:15). The reel's record leaves them out, as the board showed nothing. A normal refresh (45–60 minutes on the
  other days) does not do this. The fix is the standing rule: mains power, lid open.
- *No code yet* (owner). No migration, no `.env` line.
- *Built 12 Nov* (the frontend reports the owner agreed the cards and the motion; the frontend's part is D101):
  - `Scripts/data_platform/services/home_wins.py` builds `home_wins.v1` from the board's own before-kickoff
    record. The board's D70 code now hands over the read it showed at kickoff (`_shown_at_kickoff`), so the board
    and the reel share one rule. Cards are built without pick notes or evidence. Scores and corners come from
    `platform.db`, one short read inside the gate, and each day's reads are taken under their own gate hold.
  - `python -m Scripts.data_platform home-wins` writes `Index/home_wins.json`. The daily refresh runs it as the
    best-effort stage `home_wins_file`, before `platform_health`, while `SPIX_RECOMMENDATIONS` is on (no lists on
    the board, no wins to show), so no new `.env` line is needed. It took 32 s on the real data.
  - `GET /api/home/wins` (public; `Scripts/web_app/routers/home.py`) serves the file and never reads
    `platform.db`. With no file, or a broken one, it returns an empty reel, and the page hides the section.
  - *My calls in the build:*
    - "The week" is the latest *full* Monday-to-Sunday week (London). Otherwise a Monday-night match would start a
      new week of one or two wins, and the section would hide until the weekend. During the 20–22 Nov weekend the
      reel still shows 4–8 Nov, and from Mon 23 Nov it shows 16–22 Nov. It looks back at most 26 weeks, never
      before go-live, and `week.from`/`to` are the first and last days with a graded pick.
    - A half won counts with the wins and a half lost with the losses; a push is void, as the owner dashboard
      shows them. Only a full win with a typical price goes on the reel. A Value pick on a whole line (Under 10
      corners) has no typical price on the card, so it stays in the record only.
    - An option in both lists counts as the Value pick it also was. `result` reads "1 goal", "7 goals" or
      "13 corners".
  - *Checked on the real data (4–8 Nov):* the same 12 wins in the same order as the agreed sample. Value is
    unchanged (10 picks, 3 won, 5 lost, 2 void). Most likely has 354 picks and 249 won: one more than the sample,
    Auxerre v Paris FC (7 Nov), Under 11.5 corners, given 74%, with 6 corners. The board showed it at kickoff, but
    the owner dashboard has no graded row for it, and the sample was graded from the dashboard.
  - Tests: `Scripts/tests/data_platform/test_home_wins.py` (26), and the refresh plan test. Golden check
    unchanged. No migration, no `.env` line. The website needs a restart for the new endpoint, after the merge.
    Until the first refresh after the merge, the endpoint returns an empty reel. Running the command once fills
    it straight away.

**D101 — The wins reel on the home page (12 Nov; frontend, owner).** The backend relayed the owner's request: last
week's best real wins as a slow, endless reel on the home page, with one plain line on what Spix said against what
happened. The owner's order was cards first (three options, with real data), then the motion, then code.
- *The owner's choices:*
  - The cards: option A, the hero's pack: "lets do option A. but remove the blue bar with the spix logo from the
    top".
  - The motion prototype: "Design looks great. Lets add it to the homepage under the "useful before you decide"
    part of the page."
  - They did not pick between Glide and Glide-and-float, or a speed, so the prototype's defaults stand: Glide, at
    28 px a second.
- *What it shows:*
  - The heading "Picks that came in, 4 to 8 Nov", with the dates taken from the feed's week.
  - The cards. The backend picks about 12: the highest typical prices that came in, from both lists, one per match.
    - Each card shows the list and the match, the market's name, the marked pick, the score between the crests,
      what happened ("7 goals"), the chance in the site's words, one typical price, the day and the league.
    - Under 25%, the chance reads "a long shot". No bookmaker is named.
    - A Value pick is the dark card.
  - Beside it, every pick of that week, losses included:
    - Most likely, with its chance and what happened: 354 picks, said about 2 in 3 (69%), and 249 came in (70%).
      These are the real builder's figures; the first sample missed one pick (Auxerre v Paris FC, Under 11.5
      corners, which came in).
    - Value, in counts only: 10 picks, about 4 or 5 expected to win, 3 came in and 2 were void.
  - Under the reel: 18+, "Past results are no guide to the next match", the GamCare line, and a Pause button.
- *How it moves:*
  - The cards glide right to left at 28 px a second on any screen: one lap takes about 115 s on desktop and 99 s on a
    phone.
  - The set is drawn twice and moved left by half the track, so the join never shows.
  - Each card keeps the tilt (−5° to 5°) and the height (±18 px) seeded from its match id.
  - With a mouse, resting the pointer on the reel holds it and straightens the card under it. The button pauses and
    plays the reel. Off screen, it rests.
  - With reduced motion, the cards sit in a still row to scroll, each one once, and the button goes.
- *When it shows:*
  - Only when `GET /api/home/wins` returns `home_wins.v1` with at least 6 wins. Otherwise, or without script, the
    section stays hidden.
  - The heading sits beside the record on desktop, and above it below 1000 px.
  - With fewer than 12 wins, the cards repeat inside each set so the loop still fills a wide screen. Screen readers
    skip the repeats.
- *Calls the frontend made:*
  - the 6-win floor: a shorter list, looped, would look like more wins than there were;
  - the 18+ line under the reel, which the prototype did not have;
  - a Pause button whose label changes (Pause, then Play), without `aria-pressed`.
- *The feed:* the backend built `GET /api/home/wins` on its branch (386eb01, 12 Nov). It is public and has the
  sample's shape.
  - It covers the latest full Mon–Sun London week with graded picks. On 20–22 Nov it still shows 4–8 Nov; from
    Mon 23 Nov it shows 16–22 Nov. This way a Monday-night match never starts a week with 1 or 2 wins.
  - Before the first file, it sends `week: null` with no wins, so the section stays hidden. A list with no graded
    picks that week has picks 0 and is left out of the record line.
  - The file is written by the daily refresh, or by hand with `python -m Scripts.data_platform home-wins`.
  - Live after both branches merge and the website restarts. Before then, the section stays hidden on the site.
- *Files:*
  - new: `home-wins.css`, `home-wins.js` and `test_home_wins_web.js`;
  - changed: `index.html`, and `landing.css` (the heading rule is shared with the other sections).
  - Cache tag: `wins-20261112a` for `landing.css`, `home-wins.css` and `home-wins.js`.
- *Checks.* Run on 8100, with the backend's 4–8 Nov sample served in place of the endpoint:
  - No script errors and no sideways scroll at 1920, 1440, 1366, 768 and 390 px, in light and dark. Every crest and
    the font load.
  - The join is off by 0.03 px, and the speed is 28 px a second. One set is half the track: 3216 px on desktop and
    2760 px on a phone. The copy is `aria-hidden` and inert.
  - Pause holds the reel (0 drift) and Play restarts it. The pointer holds it too.
  - Reduced motion: nothing runs, 12 cards show, the row scrolls, and there is no button.
  - Without the feed (8100 today): the section stays hidden, with no errors.
  - The new `test_home_wins_web.js` covers:
    - the cards, their words and escaping, and the copy rules;
    - the seeds, the week and the record;
    - the 6-win floor, the track and its repeats, and the speed;
    - the page's markup.
    All 12 JS test files pass.
  - Checked again with the backend's real 4–8 Nov file: same results, with the record at 354 and 249. The test now
    also covers the empty feed, a feed with no week, and a list with no picks.
  - Full Python suite: 3012 passed and 4 skipped, with the 3 known worktree `Index`-link errors in
    `test_phase4_baseline_freeze.py` (D98).
  - The taste lint passes `home-wins.css` and `home-wins.js`. Two lines are marked: the cards' shadow, and the
    section's top line that every landing section has.
  - Compare: the checkpoint commit f8c2cd2, and the screenshots at each width.
  - No migration, no `.env` line, no restart.
- *Live 12 Nov at 20:03 (owner, orchestrator).*
  - Merged: D101 (5d1cacf, 9674bb9) and D99 (609a8dc).
  - `home-wins` was run once by hand: 4 to 8 Nov, 12 wins (Most likely 249 of 354, Value 3 of 10).
  - Website restarted (pid 66529). `/api/home/wins` serves the file, and the page's own script accepts it.

**D102 — The wins reel's heading sits in the middle of the record (13 Nov; frontend, owner).** On a wide screen,
"Picks that came in, 4 to 8 Nov" sat level with the bottom of the record beside it. The owner asked to compare two
heading positions, moving it only up or down and leaving everything else where it was: level with the top of the
record, or in its middle. Both were rendered on the live page with the real feed. The owner chose: "yea lets do
middle".
- *The change:* the heading row centres its two items (`align-items: center` in place of `end`). The record is the
  taller of the two, so it stays put, and the heading moves up: by 40 px at 52 px type, and by 20–25 px at the
  smaller sizes near 1000 px, where the heading takes two lines. Below 1000 px the heading already sits above the
  record, so tablets and phones do not change.
- *Files:* `home-wins.css`, `index.html` (its tag is now `wins-20261113a`; `landing.css` and `home-wins.js` stay at
  `wins-20261112a`) and `test_home_wins_web.js`.
- *Checks.* Run on 8100 with the real 4–8 Nov feed, against the live site on 8000:
  - The middle of the heading's text sits within half a pixel of the record's middle at 1920, 1440, 1280, 1100 and
    1001 px, in light and dark.
  - The record, the reel and the section's height did not move at any width. At 768 and 390 px nothing moved.
  - No script errors and no sideways scroll.
  - All 12 JS test files pass, and so do the 40 home-wins and refresh Python tests. The taste lint passes
    `home-wins.css`.
  - Compare: the commit before this one (b57d132) and the screenshots of each version.
  - No migration, no `.env` line and no restart: the page and its files are read from disk on each request.

**D103 — Late-goal study: how often another goal comes after 75' (13 Nov; backend, owner via the orchestrator).**
Step 1 of a possible side project: in-play "one more goal" alerts after the 75th minute, for the owner's Telegram or
the owner's own betting. The owner sent a Bet Formula video ("75 minute strategy"): at 75', take matches whose "one
more goal" price is under 1.80, then wait for the price to drift and bet half at 1.80 and half at 3.00 if there is
still no goal. The video picks its matches with a secret filter tuned on 7 matches after the results were known, and
admits the rule on its own loses money. Steps: (1) this study, (2) paper trading with live prices, (3) a verdict after
several hundred qualifying bets. Only step 1 is approved. Measurement only: no money, no public picks, nothing on the
site, no API calls, no database writes, no switches.
- *Plan (before building).*
  - *Data, all already on disk.* The goal and red card events of about 23,000 matches in the 13 competitions:
    - 2021/22 to 2025/26 and Aug–Sep 2026, from the staged player-history download of 30 Sep
      (`Index/history_staging/player-stats-2021-2026/platform.db`, opened read-only);
    - 20 Sep to 8 Nov 2026, from the refresh's events in `platform.db`.

    Final scores, teams and kickoffs come from `platform.db` in one gated read. A goal counts for the team the event
    lists: that rebuilds the stored score of 21,244 of 21,253 staged matches with goals, own goals included. A match
    whose goals do not add up to its score is left out and counted.
  - *Minutes.* The minute the data shows. A goal shown at 75' came before the clock reached 75:00, so "after 75'"
    means shown at 76' or later, stoppage time included. Extra time is left out (settled on 90 minutes).
    - Since 2025/26 the provider logs most stoppage goals as a plain 90' (976 at 90' against 118 at 89'). So 90' and
      stoppage time are one bucket. Only 2021–2024, which record the added minute, split that bucket.
  - *Pre-match goal expectation.* Our read at kickoff (D70 record) where there is one: its goals projection. Otherwise
    the closing over/under 2.5 price from football-data (Pinnacle, or the market average), without the margin, turned
    into an expected total with a Poisson. The European cups and 2026/27 matches without a read have neither.
  - *What it reports.*
    1. The rate of another goal after 75', 77', 80' and 85', with 95% intervals.
    2. That rate split by:
       - the score at 75' (level, one apart, two or more);
       - goals so far;
       - the expectation band;
       - league;
       - a red card before 75'.
    3. The fair-price clock: the chance of another goal minute by minute from 75'. When a match priced under 1.80 at
       75' reaches a fair 1.80 and a fair 3.00, and how often each bet would fire.
    4. Whether the pre-match expectation tells a lively finish from a dead one: what it predicts against what
       happened, by band, with intervals.
    5. The live engine's timing table (`GOAL_TIME_DISTRIBUTION`, 22% of goals in 75–90) against our goals.
    6. How many matches each split holds, and the error bars that step 3 would face.

    It also takes a first look at the in-play prices in `Index/live.db` (82 matches, 4–12 Apr 2026), labelled as a
    small sample. Its snapshots without a matching score are skipped: either the score was stale or the pre-match
    fallback was used.
  - *Files.* `Scripts/ops/late_goal_study.py` with tests, and the output in `Research/late-goal-study-2026-11-13/`.
- *Results (13 Nov).* 23,123 matches, from 2021/22 to 8 Nov 2026. 17 were left out because their goals did not add up
  to the score.
  - *How often another goal comes, stoppage time included:*
    - after 75': 48.7% (48.1–49.3%), so an average match's fair "one more goal" price at 75' is about 2.05;
    - after 77': 45.3%;
    - after 80': 39.8%;
    - after 85': 29.5%.
  - *Splits after 75'.*
    - Score: level 47.0%, one apart 48.8%, two or more 50.1%.
    - Goals so far: 45% with none, 52% with four or more.
    - Pre-match expectation: 43% under 2.3 goals, 56% at 3.1 or more.
    - A red card before 75': 52% with one, 48% without.
    - League: the Championship lowest at 44%, the Bundesliga and Eredivisie highest at 54%.
    - Season: 47–50% from 2021 to 2025, and 53% (50–55%) so far in 2026/27. The 2026/27 season has also had more
      goals: 3.1 a match in the refresh's 695 matches since 20 Sep, against 2.8 in 2024/25 and 2025/26.

    The best groups only reach 55–57% (level or one apart, with 3.1 or more goals expected). That is a fair price of
    about 1.75–1.82.
  - *The clock (17,178 matches from 2021–2024, which record the added minute).*
    - A quiet spell does not make a goal due. With no goal since 75', the chance of one after 80' is 40%, and after
      85' it is 29%: the same as across all matches. So when the price drifts out, it is drifting to the right price.
    - When a match reaches a fair 1.80 and a fair 3.00 with no goal, by its fair price at 75' (with how often each
      bet fires):

      | Fair price at 75' | Reaches 1.80 | Reaches 3.00 |
      |---|---|---|
      | 1.40 | 83' (fires in 62% of such matches) | 90' (41%) |
      | 1.60 | 79' (83%) | 88' (55%) |
      | 1.70 | 77' (92%) | 87' (60%) |
    - A Poisson on the pooled clock comes within 1.5 points of what happened.
  - *The pre-match expectation.* For 17,327 domestic matches it is the market's closing total; for 495 it is our
    read.
    - By fifths, from 43% to 56% of matches had another goal, 1–2.5 points above what the expectation implied. The top
      fifth minus the bottom is +13.3 points (+11.0 to +15.6).
    - So it does tell a lively finish from a dead one, modestly. But the bookmakers price that in already: for most of
      these matches it is their own number.
    - Our 495 reads are too few to judge. Most of them come from before the full market anchor (next point).
  - *Finding: before 3 Nov, cards showed the old model's expected goals, which ran low for European cup matches.*
    - All 356 reads at kickoff before the full market anchor (3 Nov) carried only the model's projection. The card
      shows the market-anchored total where a read has one, else this projection (`match_read_metrics`).
    - 22 European cup cards in Sep–Oct showed under 2.0 expected goals, the lowest 1.17. Across the 170 European
      reads, the reads expected 2.7 goals a match and 3.3 came.
    - Since 3 Nov every card at kickoff has had the anchored total (142 of 142), so nothing shown now is affected.
  - *The live engine's timing table.*
    - It is close for 76'–90': 22.7% of our goals (22.4–23.0%), against its 22.0%.
    - But it assumes nothing is left at 90'. In fact 6.5% of goals come in second-half stoppage time, and 17% of
      matches still have a goal after 90'.
    - Elsewhere:
      - 1'–15': 12.9% of our goals, against its 14.5%;
      - 31'–45' with stoppage: 17.7%, against 16.0%;
      - 61'–75': 16.2%, against 17.5%.

    The live engine is not in use. Fix this before any late-goal alert relies on it.
  - *In-play first look* (`Index/live.db`: 82 matches, 4–12 Apr 2026). One feed, with snapshots about every 2 minutes
    at best. Pre-match fallbacks and stale scores were skipped.
    - 62 matches had a price at 75', with a median of 1.91.
    - 16 of them (26%) were under 1.80, with a median of 1.62:
      - 14 drifted to 1.80 with no goal, and 11 to 3.00 (the clock says 83% and 55%);
      - 6 had another goal, against about 60% their prices implied (interval 18–61%).
    - Across all 62: 42% (30–54%), against 51%.
    - Far too few to judge, and no sign of an edge. One price looks wrong: 1.08 at 76'.
  - *Does "under 1.80 at 75'" have anything to it on its own? No.*
    - At fair prices, waiting for the drift buys the same break-even bet at a longer price with less time left: it
      wins 55.6% at 1.80 and 33.3% at 3.00. The bookmaker's margin then makes it lose, as the video admits.
    - To win, a filter would need matches where the late goal is more likely than the price says. Nothing in the
      history points to one: the chance moves only a little with the score or the goals so far, and a quiet spell
      changes nothing. The pre-match total is the market's own number. Testing a filter against real prices needs
      step 2.
  - *Step 3's error bars* (95%, on the return per bet):
    - at 1.80: ±17.5 points over 100 bets, ±10.1 over 300, ±5.5 over 1,000;
    - at 3.00: ±27.7, ±16.0 and ±8.8.

    So a few hundred bets can only show an edge of 10 points or more. A 5-point edge needs about 1,200 bets at 1.80,
    and a 3-point edge about 3,400. About 100 matches a week, with roughly a quarter under 1.80 at 75', give about 20
    first bets a week. At that rate 300 bets take about 15 match weeks.
  - *Step 2's cost.*
    - Account-wide use since the plan became 7,500 a day (31 Oct) was 3,000–5,500 on match days: Wed 4 Nov 5,496, and
      Sat 7 Nov 4,743 with the Mac asleep that morning.
    - The busiest days of 2025/26 had about 50 matches.
    - Polling each match once a minute from 70' to the final whistle is about 30 calls a match, so 1,500 on such a day.
      That fits, but on a day like 4 Nov it leaves only about 500 spare.
    - Pricing every match once at 75' and polling only those under 1.80 costs about 300–400 a day.
    - Not checked: API-Football may answer `/odds/live` for every live match in one call (the fixture filter may be
      optional). That would bring it to about one call a minute. Confirming it needs one live call.
  - *More history.* Not needed for these questions: the overall rate is already known to within a point.
    - The 2019/20 and 2020/21 seasons (8,325 matches, the second played mostly without crowds) would cost 8,325
      requests. That is about 3 days of the spare 2,500–3,000 a day.
    - The missing piece is in-play prices, which only step 2 can collect.
  - *Checks.*
    - 29 new tests in `test_late_goal_study.py`. The full suite: 3,068 passed, plus the 3 known errors in
      `test_phase4_baseline_freeze.py`.
    - Nothing was written to any database, no API was called and no switch changed. No migration, `.env` line or
      restart is needed.
    - Step 2 waits for the owner.

**D104 — The home page's opening section no longer grows with tall windows (13 Nov; frontend, owner).** The owner
reported that after several reloads, the opening section ("Every match, read for you") grew taller and pushed its
footnote down, leaving a large empty space under the button.
- *Diagnosis:*
  - The section is always exactly one screen tall (`min-height: calc(100svh - var(--topbar-h))` on `.hh-inner`).
    The headline, text and button sit at its top, and the footnote is pinned to its bottom edge. So every extra pixel
    of window height becomes empty space above the footnote.
  - Reloads change nothing: six reloads at a fixed window size, one after scrolling down, gave the same height every
    time.
  - The owner's two screenshots match a 1493 × 809 page and a 2553 × 1343 page to the pixel (headline, button and
    footnote). The second is 2553 pixels wide, wider than the owner's 1920 external monitor, so it was taken on the
    MacBook's Retina screen. Its page is drawn at one screen pixel per page pixel, which on that screen means Chrome
    was zoomed out to 50%. Chrome keeps a site's zoom across reloads.
  - Visitors with tall windows see the same at normal zoom. The empty space above the footnote: 13" MacBook Air
    52 px, 14" MacBook Pro 123 px, 1080p monitor 202 px, 16" MacBook Pro 242 px, 1440p monitor 529 px.
- *The owner's choice:* cap the section's height, so it still fills a laptop screen but stops after its content on
  taller ones (the frontend's recommendation; the other option was centring the content in a full-screen section).
- *The change:* `.hh-inner` takes `min-height: min(calc(100svh - var(--topbar-h)), 820px)`. Windows up to 880 px
  tall (the 13" and 14" MacBooks) are unchanged. A taller window gets an 880 px opening, and the next section starts
  on the first screen. Tablets and phones are unchanged: below 1000 px the section has no minimum height.
- *Files:* `home-hero.css`, `index.html` (`home-hero.css` is now at `home-20261113a`; `home-hero.js` stays at
  `home-20261112b`) and `test_home_hero_web.js`.
- *Checks.* Run on 8100 against the live site on 8000; the empty space above the footnote, before and after:
  - 13" MacBook Air (1440 × 789): 52 px, unchanged.
  - 14" MacBook Pro (1512 × 870): 123 px, unchanged.
  - 16" MacBook Pro (1728 × 1005): 242 px, now 117 px.
  - 1080p monitor (1920 × 960): 202 px, now 122 px.
  - 1440p monitor (2560 × 1300): 529 px, now 109 px.
  - Zoomed out to 50% (2553 × 1343): 572 px, now 109 px.
  - Tablet (768) and phone (390): unchanged.
  - Nothing overlaps the footnote (the packs' shadow included). No script errors and no sideways scroll at any size.
  - All 12 JS test files pass. No Python test reads these files. The taste lint passes `home-hero.css`.
  - Compare: the checkpoint commit 9c15d37, and the before and after screenshots.
  - No migration, no `.env` line and no restart.

**D105 — A wider spread of wins on the home page reel (14 Nov; frontend and backend, owner).** The owner found the
reel repetitive: "the same ones keep showing up".
- *Why:*
  - The feed holds 12 wins, the dearest win of 12 matches (`MAX_WINS = 12`, D99). The reel loops them, so on desktop
    a card comes back about every 2 minutes.
  - They are in price order. Four of the 4–8 Nov twelve are "Both teams to score", and three of those sit together.
  - The week had far more to show: 249 Most likely and 3 Value picks came in, from at least 83 matches.
- *The owner's choice:* 30 wins ("yes, lets do 30 weins"), with the frontend's two proposals:
  - the order spread so the same market or league does not sit together;
  - a different starting card on each visit.
- *Split:*
  - The backend raises `MAX_WINS` to 30 on its branch (asked 14 Nov). Same rule otherwise: each match's dearest
    win, highest price first.
  - The frontend reorders and rotates the cards in the page. `home_wins.v1` does not change.
- *The frontend's part* (`home-wins.js`; it works with any number of wins, so it can go live before the backend's):
  - `homeWinsMix` orders the cards. Each next card is from a different market than the one before it, taken from the
    market with the most cards left. A different league wins where it can, and otherwise the dearest. The first
    card's market wins a tie, so it runs out before the loop comes back round to it.
  - `homeWinsTurn` starts the loop at a random card on each visit. Turning a loop keeps every card's neighbours.
  - The real 4–8 Nov twelve, which come in price order with three "Both teams to score" together, now read: Both
    teams to score, Goals, Both teams to score, Goals, Handicap, Goals, Both teams to score, Goals, Corners, Both
    teams to score, Handicap, Goals. No two neighbours share a market or a league.
  - A stress test of 5,971 random weeks (6 to 30 wins, 1 to 6 markets, the largest market at most half the cards):
    no two neighbouring markets alike in any of them, the join of the loop included. About 2.6% of neighbours share a
    league.
- *Files:* `home-wins.js` (now at `wins-20261114a`), `index.html` and `test_home_wins_web.js`.
- *Checks, on 8100 with the real 4–8 Nov feed (12 wins):*
  - Six loads gave five different first cards. None had two neighbours with the same market or league, and none had
    script errors.
  - The join is off by 0.03 px, the speed is still 28 px a second, and there is no sideways scroll.
  - Reduced motion: still, 12 cards, the row scrolls.
  - All 12 JS test files pass.
  - Compare: the checkpoint commit 5fded7d.
  - No migration, no `.env` line and no restart.
- *The backend's part:* the owner confirmed 30 to the backend, and `MAX_WINS = 30` is on the backend branch (4451810,
  D106).
- *Checked with the backend's real 30-win 4–8 Nov sample.* The sample has:
  - 30 wins, one per match, priced 4.10 down to 1.50: 27 Most likely and 3 Value;
  - by market: 12 goals, 7 handicap, 6 both teams to score, 4 corners and 1 result;
  - ten leagues, with names on the site for all of them (Jupiler Pro League included).

  It was served in place of the endpoint on 8100:
  - Six loads gave six different first cards. No two neighbours shared a market (one pair shared a league), and
    there were no script errors.
  - One lap is 287 s on desktop, so a card comes back about every 4 min 47 s instead of every 2 minutes. The join is
    off by 0.03 px and the speed is 28 px a second. There is no sideways scroll.
  - Reduced motion: still, 30 cards, the row scrolls.
- *Go-live:* the live file moves from 12 to 30 at the first rebuild after the backend's merge. That is the daily
  refresh, or `python -m Scripts.data_platform home-wins` by hand. Until then the mix and the random start work on the
  12.

**D106 — The wins reel holds 30 wins, not 12 (14 Nov; backend, owner).** The frontend relayed the owner's request:
the reel loops its cards, so with 12 the same card came back every 2 minutes or so on a desktop. The owner: "yes go
ahead with 30 wins". The frontend's part is D105: it mixes the order so no two neighbours share a market, and starts
each visit at a random card.
- *The change:* `home_wins.MAX_WINS` goes from 12 to 30. The rule is otherwise the same: each match's dearest win,
  highest price first. `home_wins.v1` is unchanged. A quiet week shows what it has, and the site hides the section
  below 6 wins.
- *Real data, 4–8 Nov:* 30 wins, from 4.10 down to 1.50:
  - 27 Most likely wins and 3 Value wins;
  - by market: 12 goals, 7 handicap, 6 both teams to score, 4 corners and 1 result.

  The week's record beside the reel is unchanged by the cap: Most likely 354 picks, 249 won; Value 10 picks, 3 won,
  5 lost, 2 void. The sample file was built in the session scratchpad for the frontend's screenshots.
  `Index/home_wins.json` was not written by hand. It changes at the first daily refresh after the merge, or with
  `python -m Scripts.data_platform home-wins`.
- *Files:* `services/home_wins.py`, `test_home_wins.py` (the cap test now builds 32 matches), and the reel's design
  note.
- *Checks:*
  - 26 home-wins tests pass.
  - The full suite: 3,068 passed, plus the 3 known errors in `test_phase4_baseline_freeze.py`.
  - No migration, no `.env` line and no restart: the endpoint reads the file on each request.

**D77 — The game-read engine: design approved, and the plan for phases 0–1 (drafted 6 Nov; owner 14–15 Nov;
backend).** The number was held since 7 Nov (D78).
- *What it is:* Spix's own engine, built from fitted models and tested day by day on 14 seasons of football-data
  history before it chooses anything. It is the report's A6 and A6c, widened (Elo, pi-ratings, Dixon–Coles with
  time decay, drifting ratings, then the D12 variables, boosted trees, a Bayesian model and an average). Design:
  `docs/superpowers/specs/2026-11-06-game-read-engine-design.md`.
- *The owner's answers (14 Nov):*
  - when Spix backs none of a match's options, Most likely still shows up to 3, Spix-backed first (a);
  - start with the 10 domestic leagues; the cups keep today's rule until phase 3.
- *The owner's direction (14 Nov):* "less bets but more value".
  - Most likely still leads the product, as `docs/identity.md` asks.
  - The same bench now also scores Value against today's rule: return at the price when the pick is made, and
    closing line value.
  - Every report ends with an Opportunities section: patterns no model in the design uses, found on the tuning
    seasons only, followed only through the same bench and the owner's choice.
- *A4 calibration is closed as a stage of its own (owner, 15 Nov).* The weekly A4.2 reruns stop once the bench runs.
- *Finding while planning (15 Nov).*
  - football-data has one line per market, so at most one option per market clears 50%.
  - Under (a), today's rule and the engine's would then pick the same lists, and the picks score would read zero
    whatever the engine does.
  - So the bench rebuilds the live pool from M1: goals 0.5–4.5, handicaps −2.5 to +2.5 and both teams to score.
    Lines with no history are priced from the margins of our saved reads.
  - A control line (M1 with Dixon–Coles's low-score correction) must be beaten on those derived lines, so a model
    cannot pass just by fixing Poisson's known error on low scores.
- *The market on the history.*
  - The market's chance is the power method on football-data's average price, in every market. The handicap and
    over/under 2.5 name only Bet365 and Pinnacle in most seasons, and Pinnacle is suspect from 2025/26.
  - The scoring seasons (2019/20 onward) have average prices before kickoff and at the close in all three markets:
    14,352 tuning and 10,704 locked matches with a handicap price. Of these, 3,344 and 2,523 have a main handicap
    on a half line.
- *Plan:* `docs/superpowers/plans/2026-11-15-game-read-bench-and-ratings.md`, 14 tasks:
  - the bench (tasks 1–7);
  - Elo, pi-ratings, Dixon–Coles with decay, drifting ratings and their average (8–12);
  - the phase 1 runs, one locked run and the first report to the owner (13);
  - the ClubElo yardstick, only with the owner's yes after its terms are checked (14).
- *When:* code waits for the owner to lift the code freeze of 14 Nov. Nothing in the plan changes a published
  pick, and the golden check must stay unchanged. The first report comes about two weeks after code starts.
- *Build (from 15 Nov):* the owner lifted the code freeze and asked for Task 1.
  - Each task gets a start commit and a done commit with plain names (the owner's rule, now in CLAUDE.md under
    "Large builds").
  - The plan's progress table shows each task's status, commits and tests.
  - **Task 1 done (15 Nov): the history loader** (`Scripts/data_platform/game_read/history.py`).
    - It reads every football-data match with a score, read-only, with average and best prices before kickoff and
      at the close: football-data's own from 2019/20, BetBrain's before.
    - The market's chance is the power method on the average price.
    - On the real file it loads 49,714 matches in 2.3 s:
      - warm-up 24,620, tuning 14,383, locked 10,711;
      - handicap prices on 14,352 tuning and 10,704 locked matches, with 3,344 and 2,523 on a half line;
      - closing prices on every scored season, and none in the warm-up seasons (football-data has no closing
        averages before 2019/20, and nothing is scored there);
      - 334 teams.
    - Tests: 11 new, all pass. The full suite: 3,079 passed, plus the 3 known errors in
      `test_phase4_baseline_freeze.py`. No live code changed.
  - **Task 2 done (15 Nov): the margins of our saved reads** (`Scripts/data_platform/game_read/margins.py`, table in
    `margins.json`).
    - Each line's booksum is the sum of `1 / typical price` over its two sides, with the typical price the live list
      uses. The table keeps the median over the reads the board showed at kickoff (D70), in the 10 domestic leagues.
    - It was measured on 5 Sep–14 Nov through the database gate, one hold a day, outside the refresh, in 73 s.
      There were 327 reads, 254 of them with both prices on over/under 2.5 (corrected 15 Nov; first written as 254
      reads, D108).
    - The margins run from 3.8% to 8.4%:
      - goals 0.5–4.5: 1.052–1.067;
      - both teams to score: 1.078;
      - handicaps ±0.5: 1.051–1.052, ±1.5: 1.069–1.070, ±2.5: 1.075.
    - *Ruling:* handicap ±2.5 rests on 80 and 39 reads, against the plan's 100. It is kept, because its margin
      agrees with ±3.5 and sits just above ±1.5. If wrong, the typical price on those lines is off by well under
      1%, which matters only near the 1.30 floor.
    - *Finding:* only 327 of 798 finished domestic matches had a read shown at kickoff from 5 Sep to 14 Nov. The
      cause was checked on 15 Nov (D108): mostly the Mac asleep and the refresh's gate. Phase 3, which scores the
      other markets on the saved reads, must decide which reads count, including the 73 shown reads with no
      over/under 2.5 prices.
    - Tests: 5 new, all pass. The full suite: 3,084 passed, plus the 3 known errors. No live code changed.
  - **Task 3 done (16 Nov): the rebuilt Most likely pool** (`Scripts/data_platform/game_read/pool.py`).
    - Each history match gets the 27 options the live site would show: the result; goals 0.5–4.5; both teams to
      score; handicaps −2.5…+2.5, both sides.
    - The market's real lines keep their own chance (the power method) and average price:
      - the result, over/under 2.5, and the main handicap when it is a half line (25% of matches; it is usually a
        quarter or whole line);
      - every real main line, quarter and whole included, also feeds M1.
    - The other lines are derived. The chance comes from M1's goal means, and the price comes from that chance and
      the line's margin (task 2), rounded to two decimals.
    - *Ruling:* a line whose real price is missing is derived like the others, so one missing market never
      removes the rest.
    - On 600 random matches of the 49,714:
      - 6.5 ms a match, no empty pool, a median of 5 real options a match;
      - M1 fits the real over 2.5 within 0.6 points on average and the draw within 1.4;
      - derived over 1.5 said 75.4% and won 75.8%.
    - *Finding:* without its over/under 2.5 price, M1 puts over 2.5 7.4 points below the market (the Poisson
      model's draw shortfall pulls the goals down). That applies to only 33 matches before kickoff.
    - *Finding:* closing prices are missing for 24,650 matches, about half, which matches football-data adding them
      from 2019/20. Closing pools therefore cover the tuning and locked seasons.
    - Tests: 7 new, all pass. The full suite: 3,139 passed, plus the 3 known errors. Golden unchanged; no live code
      changed.
  - **Task 4 done (16 Nov): today's rules and the engine's rules** (`Scripts/data_platform/game_read/rules.py`).
    - *Most likely:*
      - Today's list is the live `suggestion` and `most_likely`, unchanged.
      - The engine's list keeps the live floors on the market's chance and price, and the live shape: one
        suggestion a market, up to 3 that can win together and are not the same bet.
      - It changes only the order. An option the engine backs (its chance above the market's) comes first, the
        strongest first, by the edge or by the blended chance. The rest keep the live order. An option the engine
        cannot score is not backed.
    - *Value:*
      - The candidates are the lines history prices before kickoff: the result, over/under 2.5, and a half-line
        main handicap. Each comes at the average or the best price.
      - The rule is 2% value on the market's chance (today) or the engine's chance, at most 2 a match, highest first,
        able to win together.
    - On 600 random matches:
      - with the market as the engine, all 600 lists equal today's, and every match gets 3;
      - the average price gives no Value pick;
      - the best price gives 153, 136 of them on the result (the stale best prices of D39).
    - Tests: 12 new, all pass. The full suite: 3,151 passed, plus the 3 known errors. Golden unchanged; no live code
      changed.
  - **Task 5 done (16 Nov): forecasts, the day-by-day runner, and the zero and control lines**
    (`Scripts/data_platform/game_read/forecast.py`, `walkforward.py`, `models/market.py`).
    - *The runner:* each day, a model predicts every match of the day, then learns all of the day's results. The
      warm-up seasons are only learned. A tuning run is cut at 2022, so it never sees a locked season.
    - *A forecast* holds what a model can say: the result's chances, the goal difference, or a whole score matrix.
      Every option of the pool reads its chance from it.
    - *Ruling:* a forecast can also carry exact chances for named lines. Only the zero line uses this, to repeat the
      market's real over/under 2.5 and half-line handicap exactly, so it scores zero.
    - *The zero line* copies the market. On 800 tuning matches it repeats the whole pool within 1e-15.
    - *The control line* is M1 with Dixon–Coles's low-score correction. Its rho is refitted at each season start on
      every earlier match:
      - −0.051 (2019), −0.048 (2020), −0.051 (2021), −0.050 (2022): stable;
      - on the tuning seasons it said 24.0% for under 1.5 (23.7% happened) and 24.6% for a draw (24.8%
        happened).
    - Run time on the 14,383 tuning matches: 71 s for the zero line, 43 s for the control line.
    - Tests: 8 new, all pass. The full suite: 3,159 passed, plus the 3 known errors. Golden unchanged; no live code
      changed.
  - **Task 6 done (16 Nov): the scores** (`Scripts/data_platform/game_read/scores.py`).
    - *What it measures:*
      - accuracy: log loss against the market's;
      - the blend;
      - Most likely: wins minus the market's expected wins per 100 picks, today's lists against the engine's;
      - Value: return and closing line value;
      - the closing check;
      - the average price against the named books;
      - the pass rules.
    - *Intervals:* every interval resamples whole weeks, 2,000 times, seeded.
    - *Ruling:* each score sums a few numbers per match, and a resample adds up the weeks' sums. The plan had the
      statistic read rows; this way the whole set runs in seconds.
    - *Fix to task 4:* the engine now backs an option only when its chance is above the market's by more than
      1e-9.
      - A matrix's sums can differ from the pool's in the 16th decimal place. That alone made the zero line "back"
        options and change the lists.
      - No real edge is that small.
    - *Ruling:* a two-way market is scored as p and 1 − p on both sides, because the market's two chances sum to 1
      only up to float noise.
    - *Real data:* the zero and control lines on the 14,383 tuning matches (the locked seasons not touched).
      - *The zero line scores zero everywhere.* Accuracy is 0, the Most likely paired difference is exactly 0, and
        there are no Value picks at the average price. The blend gap is about 1e-14, with an interval of ±1e-9. Its
        c means nothing there, because the market goes in twice.
      - *Today's Most likely lists* make 3 picks on every match (43,057). They won 0.6 more per 100 than the
        market's chances said.
      - *Today's Value rule at the best price:* 2,750 picks, +3.0% return, closing line value +4.0% [3.6, 4.5]. That
        is the stale best price of D39. At the average price it makes no picks.
      - *The control line:*
        - result log loss worse than the market's by 0.0004 [0.0001, 0.0007];
        - Most likely −0.11 per 100 against today's [−0.44, +0.23]; derived lines −0.02;
        - 9 Value picks at the average price.
        - It passes nothing, as a control should.
      - *The average price against the named books' median:* the result's largest gap averages 0.35–0.56 points
        a season, 95th percentile 0.7–1.2 points (2012–2022).
    - Run time: about 3 minutes for the first model (building the pools), then about 10 s for each further model.
    - Tests: 10 new, 1 added to task 4's, all pass. The full suite: 3,169 passed, plus the 3 known errors. Golden
      unchanged; no live code changed.
  - **Task 7 done (16 Nov): the bench command, the report, Opportunities and the locked-run guard**
    (`Scripts/ops/game_read_bench.py`, `game_read/report.py`, `game_read/opportunities.py`).
    - *The command:*
      `python -m Scripts.ops.game_read_bench run --models market,control --block tuning --out Research/game-read-bench-<date>`.
      - It writes `summary.json` and `report.md`.
      - Every run scores the zero line first. If the zero line is not zero, the run stops with exit code 2 and
        writes nothing.
    - *The locked-run guard:*
      - a locked run must be named (`--confirm-locked`);
      - it refuses bench code that is not committed;
      - every locked run is appended to `Research/game-read-bench/locked-runs.jsonl`.
    - *Ruling:* the "by blended chance" rule uses a two-way blend fitted on every option that clears the Most likely
      floors in the tuning seasons. That is the population the rule ranks.
    - *Ruling:* in Opportunities, a return at the average price counts as a lead only above zero. A loss there is
      the bookmaker's margin.
    - **First run, tuning seasons, 16 Nov** (`Research/game-read-bench-2026-11-16/`, 341 s): the zero line passed,
      and 14,383 matches were scored.
      - *Today's Most likely lists:* 43,057 picks; 0.60 more wins per 100 than the market's chances said.
      - *Today's Value rule:*
        - no picks at the average price;
        - at the best price, 2,750 picks, +3.0% return, closing line value +4.0% [3.6, 4.5]. This is the stale
          best price of D39.
      - *The control line on derived lines,* engine minus today: −0.02 per 100 ranked by edge, +0.04 ranked by
        blended chance. That is the bar a model must clear there. On all lines: −0.11 [−0.44, +0.23] and −0.08
        [−0.27, +0.12].
      - *The average price against the named books' median:* a largest gap of 0.35–0.39 points on average, with a
        95th percentile of 0.69–0.77 (2019–2022). So the average price is a fair stand-in for the market (spec
        point 3).
      - *Opportunities:* 31 of 104 groups leave out zero (about 5 would by chance). The groups overlap, so this is
        not 31 separate findings.
        - Draws shorten into the close: +0.11 points [0.08, 0.15], and home wins drift out by −0.11.
        - The largest moves are in Belgium: home −0.64, away +0.61.
        - All of these are tiny against a margin of about 5%. Nothing to follow alone.
        - Price bands: the market's chances match how often outcomes won in every band.
        - Promoted teams (116, first 10 matches): +0.3 points [−1.9, +2.6], so no mispricing found.
    - Tests: 6 new, all pass. The full suite: 3,175 passed, plus the 3 known errors. Golden unchanged; no live code
      changed.
  - **Task 8 done (16 Nov): Elo, model 1** (`Scripts/data_platform/game_read/models/elo.py`,
    `game_read/ordered.py`; `elo` in the bench).
    - *How it works:*
      - one rating per team, from 1500; a bigger win moves it more;
      - home advantage per league, learned as it goes;
      - each summer, ratings are pulled towards the league mean;
      - win, draw or lose, and the goal difference, come from the rating gap through ordered logits, refitted
        each season.
    - *Ruling (newcomers):* a team new to a league starts at the mean of the bottom 3 of last season's table (the
      teams it replaces). A team coming down from the Premier League starts at the Championship's top 3. Who went
      up or down is known before a season starts, so this uses no future result.
    - *Ruling:* the summer step reads each team's rating as its season ended. The Championship starts a week
      earlier, and a relegated team's new Championship level must not leak into the Premier League's mean.
    - *Tuned on the tuning seasons by result log loss:* k 15, carry 0.9. The grid was k 10–40 and carry 0.6–1.0,
      and it is flat within 0.0003 around k 12–20, carry 0.8–1.0. The home step (1) and the new-team offset (0)
      are set, not tuned.
    - *Tuning seasons, 14,383 matches* (`Research/game-read-bench-2026-11-16-elo/`). It fails every score, as a
      results-only rating should against the market:
      - accuracy: result log loss 0.0157 worse than the market's [0.0126, 0.0185]; handicap 0.0144 worse;
      - blend: c = −0.07, so it adds nothing to the market;
      - Most likely: −0.33 per 100 against today's lists [−0.61, −0.04] ranked by edge, and −0.31 ranked by
        blended chance; derived lines −0.39 against the control's −0.02;
      - Value at the average price: 11,748 picks, −6.2% return, closing line value −6.6%;
      - closing check: closing prices move away from its picks (−0.05 points).
    - It runs in about 1 s for the whole history.
    - Tests: 8 new, all pass. The full suite: 3,183 passed, plus the 3 known errors. Golden unchanged; no live code
      changed.
  - **Task 9 done (16 Nov): pi-ratings, model 2** (Constantinou and Fenton 2013;
    `Scripts/data_platform/game_read/models/pi_ratings.py`; `pi` in the bench).
    - *How it works:* each team has a home and an away rating, in goals. The error against the real goal difference
      moves the venue rating, and the other rating moves by a share of that. Result and goal difference come from
      the predicted goal difference through the same ordered logits as Elo.
    - The shared part (the two ordered logits, refitted each season, with a fixed prior before 200 matches) moved
      into `ordered.Outcomes`. Elo's scores are unchanged by the move (result log loss 0.99901 before and after).
    - *Ruling:* as in the paper, a team new to a league starts at 0 and nothing is pulled back over the summer.
      The plan tunes only learning and cross.
    - *Tuned by result log loss:* learning 0.05 and cross 0.5. The grid was learning 0.02–0.1 and cross 0.2–0.9;
      it is flat within 0.0005 nearby. The paper's starting values were 0.035 and 0.7.
    - *Tuning seasons, 14,383 matches* (`Research/game-read-bench-2026-11-16-pi/`). It fails every score, and does
      worse than our Elo:
      - result log loss 0.0205 worse than the market's [0.0169, 0.0238], against Elo's 0.0157;
      - handicap 0.0218 worse;
      - blend c −0.09;
      - Most likely −0.37 per 100 against today's lists [−0.69, −0.05] ranked by edge, −0.31 ranked by blended
        chance;
      - Value at the average price: 12,426 picks, −7.5% return;
      - closing prices move away from its picks.
    - *Finding:* the paper's newcomer rule (start at 0, an average team) is a likely reason pi trails Elo, whose
      newcomers start at the level of the teams they replace. It is not worth a change now: neither model comes
      near the market.
    - Tests: 4 new, all pass. The full suite: 3,187 passed, plus the 3 known errors. Golden unchanged; no live code
      changed.
  - **Task 10 done (16 Nov): Dixon–Coles ratings with time decay, model 3**
    (`Scripts/data_platform/game_read/models/dixon_coles.py`; `dc` in the bench).
    - *How it works:*
      - each team has an attack and a defence, and each league its own goal level and home advantage;
      - one rho corrects the low scores;
      - a shared shift applies to a promoted team in its first season;
      - older matches count less; the last 4 years are used;
      - it is refitted before each match day, starting from the last fit (about 70 s for the whole history);
      - its forecast is a full score matrix, so it prices every goal line, handicap and both teams to score.
    - *Ruling (ridge):* the penalty sits on the weighted mean log-likelihood, not the sum. On the sum, the plan's
      1e-3 would shrink nobody, and the plan wants teams with little history pulled towards their league. On the
      tuning seasons 1e-3 beat 1e-4 and 1e-2 (sum of result and over 2.5 log losses: 1.6831, 1.6872, 1.7050).
    - *Ruling (promoted shift):* it applies to a team coming up, or arriving from outside the data. A team coming
      down from the Premier League keeps its ratings on the same scale, with no shift; one shift for both
      directions would mix opposite effects.
    - *Ruling (the regression check):* without decay, rho or ridge, the fitted goal means equal scikit-learn's
      `PoissonRegressor(alpha=0)`. The means are compared, not the raw ratings: without a ridge, attack and
      defence are fixed only up to a shared constant.
    - The control line's low-score correction is now shared as `market.corrected`. The control line's scores are
      unchanged (result 0.9837, over 2.5 0.6751).
    - *Half-life chosen by the sum of the result and over 2.5 log losses:* 365 days. 270 was best on the result
      alone and 540 on over 2.5 alone; 120 and 180 were worse on both.
    - *Tuning seasons, 14,383 matches* (`Research/game-read-bench-2026-11-16-dc/`). It fails every score:
      - accuracy: result 0.0165 worse than the market's [0.0136, 0.0195], handicap 0.0120 worse, over 2.5 0.0081
        worse;
      - blend: c below zero on all three markets;
      - Most likely: −0.20 per 100 against today's lists [−0.70, +0.30] ranked by edge, and −0.23 ranked by
        blended chance. Real-price lines +0.58 against the control's −0.36; derived lines −0.32 against −0.02;
      - Value at the average price: 18,535 picks, −7.2% return, closing line value −6.9%;
      - closing check: +0.01 [−0.03, +0.04]. Unlike Elo and pi, closing prices do not move away from its picks.
    - Tests: 5 new, all pass. The full suite: 3,192 passed, plus the 3 known errors. Golden unchanged; no live code
      changed.
  - **Task 11 done (16 Nov): drifting ratings, model 4** (`Scripts/data_platform/game_read/models/drifting.py`;
    `drift` in the bench).
    - *How it works:* model 3's structure, but each rating moves at its own pace.
      - It starts from model 3's fit on the first scored day.
      - After each match, every rating in a side's expected goals takes one filter step on that side's goals. The
        ratings are league level, home advantage, attack and defence; a rating with more uncertainty moves more.
      - Uncertainty grows a little each day, and more at a team's first match of a new season.
      - The whole tuning run takes about 2 s.
    - *Ruling (the filter, left to the builder):*
      - a Kalman step on the log of the expected goals, each rating's uncertainty kept on its own, without the
        links between ratings;
      - league level and home advantage are filtered too, so a change in a league's scoring is followed;
      - rho and the promoted-team shift stay at model 3's values; the shift is added once, at a promoted team's
        first match in its new division;
      - a newcomer starts with an uncertainty of 0.0625, about the spread of attack ratings within a league;
      - `gain` is the uncertainty a rating gains per day.
    - *Tuned by the sum of the result and over 2.5 log losses:* gain 3e-6 and summer widening 0.01. The grid was
      gain 1e-6 to 3e-4 and widening 0 to 0.1; it is flat within 0.0003 for gains 1e-6 to 1e-5 with a widening of
      0.003 to 0.01. The sum is 1.6826, against model 3's 1.6831.
    - *Finding:* the best settings move ratings mostly over the summer and very little within a season. A
      faster drift (gain 1e-4 or more) is clearly worse on both markets.
    - *Tuning seasons, 14,383 matches* (`Research/game-read-bench-2026-11-16-drift/`). It fails every score:
      - accuracy: result 0.0159 worse than the market's [0.0131, 0.0188], handicap 0.0126 worse, over 2.5 0.0081
        worse;
      - blend: c below zero on all three markets;
      - Most likely: −0.52 per 100 against today's lists [−0.99, −0.05] ranked by edge, and −0.47 ranked by
        blended chance. That is worse than model 3's −0.20, although its result log loss is slightly better;
      - Value at the average price: 17,993 picks, −8.3% return;
      - closing check: +0.01 [−0.04, +0.04].
    - Tests: 3 new, all pass. The full suite: 3,195 passed, plus the 3 known errors. Golden unchanged; no live code
      changed.
  - **Task 12 done (16 Nov): the average of the models, model 9, first version**
    (`Scripts/data_platform/game_read/models/average.py`; `average` in the bench).
    - *How it works:* a weighted average of the members on the log scale. The weights are never below zero, sum to
      1, and are fitted by maximum likelihood on the tuning seasons, separately for three parts:
      - the result;
      - the goal difference, which gives every handicap;
      - the score matrix, which gives every goal line and both teams to score.
      A member without a score matrix (Elo, pi) takes no part in the third.
    - The bench builds it from its members' rows in the same run, so the members are not run twice. Its weights see
      only tuning rows, even in a locked run (tested).
    - *Ruling:* the spec's model 9 averages "the models that pass". None of the four rating models passes, so this
      first version takes all four (elo, pi, dc, drift) and lets the weights decide. Asking for `average` runs and
      reports its members too.
    - *Weights on the tuning seasons:*
      - result: Elo 0.47, pi 0.05, Dixon–Coles 0.33, drifting 0.15;
      - goal difference: Elo 0.32, pi 0.00, Dixon–Coles 0.30, drifting 0.37;
      - score matrix: Dixon–Coles 0.45, drifting 0.55.
    - *Tuning seasons, 14,383 matches* (`Research/game-read-bench-2026-11-16-average/`). It fails every score.
      These scores are in-sample, because the weights were fitted on the same seasons; its fair test is the locked
      run in task 13.
      - accuracy: result 0.0134 worse than the market's [0.0107, 0.0160], the best of all the models (best single
        model: Elo, 0.0157); handicap 0.0106 worse; over 2.5 0.0077 worse;
      - blend: c below zero on all three markets;
      - Most likely: −0.48 per 100 against today's lists [−0.95, −0.00] ranked by edge, and −0.46 ranked by
        blended chance;
      - Value at the average price: 17,212 picks, −7.1% return;
      - closing check: −0.01 [−0.05, +0.03].
    - Tests: 4 new (3 for the average, 1 for the bench), all pass. The full suite: 3,199 passed, plus the 3 known
      errors. Golden unchanged; no live code changed.
  - **Task 13 done (16 Nov): phase 1 runs and the first report.** Model versions frozen at 1f665d6. One fix
    before the freeze: the report now says the average's tuning scores are in-sample (a4081ba).
    - *Tuning run* of every model at 1f665d6 (`Research/game-read-bench-2026-11-16-phase1/`): the zero line passed
      on 14,383 matches, and the scores match each task's own run.
    - *The one locked run:* ledger line 1 of `Research/game-read-bench/locked-runs.jsonl`.
      - Run at 2026-11-16 19:09 UTC on commit 1f665d6, with market, control, elo, pi, dc, drift and average.
      - 10,711 matches of 2023–2025 (`Research/game-read-bench-2026-11-16-locked/`). The zero line passed.
      - It is never to be rerun for these versions; a new version gets its own single locked run.
    - *Every model fails every score, on both blocks* (verdicts: blend, Most likely and Value all fail):

      | Model | Result log loss vs market, tuning / locked | Most likely vs today, per 100, locked (edge) | Value at the average price, locked |
      |---|---|---|---|
      | Elo | +0.0157 / +0.0181 | −0.50 [−0.83, −0.16] | 8,347 picks, −12.0% |
      | Pi-ratings | +0.0205 / +0.0215 | −0.27 [−0.62, +0.07] | 8,943 picks, −12.4% |
      | Dixon–Coles | +0.0165 / +0.0232 | −0.39 [−0.91, +0.14] | 13,385 picks, −15.2% |
      | Drifting | +0.0159 / +0.0185 | −0.48 [−1.02, +0.06] | 12,861 picks, −13.5% |
      | Average | +0.0134 / +0.0170 | −0.66 [−1.26, −0.06] | 12,294 picks, −14.1% |
      | Control | +0.0004 / +0.0008 | −0.17 [−0.56, +0.23] | 82 picks, −6.3% |

      - Over 2.5 log loss on the locked seasons: Dixon–Coles +0.0075, drifting +0.0080, average +0.0073.
      - Closing line value of the engine's Value picks: −7% to −8% for every rating model.
      - The average's tuning edge over its members (fitted in-sample) mostly holds on the locked seasons: the best
        result log loss there too (+0.0170, against +0.0181 for Elo, the best single model).
    - *Model 5 (the market blend) answered for the rating models:* none earns a weight above zero (c from −0.07 to
      −0.14). The live c of D20/D21 stays at 0. Model 8 (Bayesian) is not built: the spec builds it only if models
      3–4 add anything to the market, and they do not.
    - *Finding (a lead for phase 2, no pick change):* on the locked seasons, a blend that leans slightly away from
      the model beats the market alone for Elo (−0.00024 [−0.00047, −0.00003]), Dixon–Coles (−0.00038 [−0.00062,
      −0.00013]) and the average (−0.00036 [−0.00064, −0.00008]). Where the market has moved away from what past
      scores say, it tended to be right and could have moved a little further. The rules count it a fail (c must
      be above zero), and it is tiny next to the market's log loss of about 0.98. It is worth one test in phase 2:
      the boosted trees on the market's error (model 6) take the ratings as inputs and can find it if it is real.
    - *Today's rules on the locked seasons:*
      - Most likely: 32,132 picks, won 65.3%, +0.87 per 100 above the market's chances;
      - Value: no picks at the average price; at the best price, 673 picks, −5.0% return, closing line value
        +4.1% [3.1, 5.1]. On tuning it was +3.0% return and +4.0% closing line value.
    - *Opportunities (tuning seasons only), as in phase 0:*
      - draws shorten towards the close (+0.11 points [+0.08, +0.15]);
      - Belgian home wins drift out (−0.64) and away wins in (+0.61);
      - promoted teams' first 10 matches: +0.3 points [−1.9, +2.6].
      Every lead is far smaller than the margin, and no return group stays above zero. Nothing to follow.
    - *What phase 2 does next* (needs its own plan): D12's variables (xG, shots in the box, rest) enter models 3–4
      one at a time through the ablation gate; then model 6 (boosted trees on the market's error) and model 7
      (boosted trees on the outcome); then the average of what passes. Task 14 (ClubElo) waits for the owner's yes.
  - **Task 14 dropped (owner, 16 Nov): the ClubElo yardstick.** Past results alone do not beat the market (task
    13), so comparing our Elo with ClubElo's cannot change the conclusion. No download was made. The owner asked
    for the phase 2 plan next.
  - **Phase 2 plan written (16 Nov), waiting for the owner:** `docs/superpowers/plans/2026-11-16-game-read-phase-2.md`,
    9 tasks:
    - shot ratings (S3), then rest (C1), into models 3–4 through the ablation gate;
    - the lean-away blend (model 5b);
    - boosted trees on the market's error (model 6), and on the outcome (model 7);
    - the average of what passes;
    - the runs and the report.
    - *Finding:* our xG exists only from 2023/24, so S2 cannot be tuned without the locked seasons; the plan asks
      the owner to leave it out.
    - *Locked seasons:* phase 2's frozen versions get one locked run. Because phase 1's locked results are known,
      a new fresh block, the 2026/27 season so far, is the last check. The lean-away lead, found on the locked
      seasons, must show on tuning and on the fresh block instead.
    - Three decisions for the owner: S2, how the 2026/27 CSVs are fetched, and the fresh block.
  - **The owner's answers on the phase 2 plan (16 Nov); phase 2 may start.**
    - *xG:* real xG stays out of phase 2. Instead, a derived shot-location xG is tested in task 3, beside shots in
      the box and shots on target, behind the same 0.5% gate.
      - Its per-shot values (inside or outside the box) are fitted on the tuning seasons only, then frozen.
      - Shots on target are left out of it.
      - A gated check on 2022/23 (a tuning season) found it tracks real xG at a correlation of 0.74, with the same
        average.
      - If it passes, real xG for the top five becomes a terms check for the owner.
    - *The 2026/27 CSVs:* the backend fetches football-data.co.uk's 10 free files, each in its own new folder, read
      with `python -I`, once now and once before the final run.
    - *The fresh block:* the last check, yes.
    - The plan runs inline (executing-plans), with no subagents.
  - **Phase 2 task 1 done (16 Nov): the fresh block and its guard.**
    - Season 2026/27 on is "fresh". A fresh run needs `--confirm-locked` and committed bench code, as a locked run
      does, and goes in the same ledger with its block. A locked run now stops at 2025/26 and never sees the fresh
      block, and Opportunities refuse fresh matches.
    - Football-data's 10 files for 2026/27 were fetched once over HTTPS (16 Nov). Each went in its own new folder
      and was checked with `python -I`: right header, no formula cells.
    - 1,084 matches, 7 Aug to 8 Nov, all linked to our fixtures. All 1,084 have average result prices, and 1,083
      have over 2.5 and the handicap.
    - The files carry no Pinnacle prices, and add Paddy Power, a second Sky Bet code and xG columns (not used).
    - *Ruling:* they go in the bench's own file, `Index/game_read_history.sqlite3`, built from
      `Research/game-read-bench/raw/` (links to the shared CSVs plus the new ones). The shared
      `football_data.sqlite3` is untouched: the live pick evidence (D82) reads it from 2024/25 on and takes this
      season from our database only after the file's last season, so a 2026/27 there would freeze its evidence.
    - *Check:* every 2012–2025 match (49,714) and named price the bench reads is identical to the shared file's,
      in the same order. Match ids shift, because files load in name order.
      - In columns the bench doesn't read, 3 newly promoted teams (Bolton, Málaga, La Coruña) now have their team
        ids on 2012–2018 rows.
    - 6 new tests; suite 3,204 passed plus the 3 known worktree errors; golden check unchanged.
  - **Phase 2 task 2 done (16 Nov): match statistics, export and loader.**
    - `python -m Scripts.ops.game_read_bench export-stats` reads `platform.db` once, inside the refresh gate, and
      writes `Index/game_read_stats.sqlite3`. The bench reads only that file.
    - Per side, for each of the 50,798 bench matches:
      - shots inside and outside the box (our fixtures);
      - shots on target (football-data's own columns);
      - real xG, kept only to check the derived xG on 2022/23;
      - rest: whole days since the team's previous finished fixture in the leagues and European cups we hold.
        Domestic cups are not held, so a cup midweek counts as rest.
    - Run 16 Nov at 21:56. Share of matches with both sides' figures:
      - shots in the box: 0.93 in 2019/20 and 2020/21 (Belgium 59% over 2019–2022), 0.99–1.00 from 2021/22;
      - shots on target: 0.67–0.69 for 2012/13–2016/17 (Belgium, Netherlands, Portugal and Turkey about 30%), then
        0.99–1.00;
      - rest: 0.97 in 2019/20, then 0.99–1.00;
      - real xG: 0.27 in 2022/23, 1.00 from 2023/24.
    - Rest days: median 6; 22% under 4; 7% over 14.
    - 5 new tests; suite 3,209 passed plus the 3 known worktree errors; golden check unchanged.
  - **Phase 2 task 3 done (17 Nov): shot ratings through the ablation gate. No variant passes.**
    - Models 3–4 take variables: each adds a fitted coefficient on a side's value, known before the match, to its
      log goals.
      - A shot variable is the side's shot attack minus the opponent's shot defence, from model 3 fitted on the
        statistic instead of goals. It refits weekly and is 0 until both teams have 5 matches with it.
      - Variants are named `dc+box` and so on, and the bench gates each against its base on the tuning seasons
        (new "Ablation" section).
    - *Derived shot-location xG*, frozen in `shots.LOCATION_XG`: 0.160 goals a shot inside the box, 0.029 outside.
      - Fitted on the tuning seasons (27,748 sides).
      - On 2022/23's 1,930 sides with real xG, it tracks real xG at a correlation of 0.76 (average 1.43 against
        1.41).
    - *Ruling:* the drifting ratings take their coefficients from a model 3 fit again at each new season's first
      day, not only at their start. Shots in the box start with the first scored season, so at the start every
      value is still 0.
    - *Tuning run* (16 Nov, 904 s, 14,383 matches; `Research/game-read-bench-2026-11-16-shots/`). Change in log
      loss against the model without the variable, in %:

      | Variant | Result | Over 2.5 |
      |---|---|---|
      | dc+box | −0.39 [−0.51, −0.27] | +0.01 [−0.09, +0.10] |
      | dc+target | −0.23 [−0.35, −0.11] | +0.18 [+0.05, +0.30] |
      | dc+xg | −0.39 [−0.51, −0.26] | −0.01 [−0.10, +0.08] |
      | drift+box | −0.15 [−0.26, −0.04] | +0.11 [+0.04, +0.19] |
      | drift+target | −0.19 [−0.31, −0.07] | +0.20 [+0.07, +0.33] |
      | drift+xg | −0.15 [−0.25, −0.04] | +0.09 [+0.01, +0.17] |

    - Shots in the box and the derived xG help Dixon–Coles's result forecast in every league, but by 0.39%, short
      of the 0.5% bar. They do nothing for over 2.5. Shots on target make over 2.5 worse.
    - Against the market: dc's result log loss goes from +0.0165 to +0.0126 with shots in the box. That is still
      far from the market, and no blend shows a gain (all intervals cross zero).
    - By D12's rule, all six are removed from the next tasks. Task 4 adds rest to plain `dc` and `drift`.
    - 8 new tests; suite 3,217 passed plus the 3 known worktree errors; golden check unchanged.
  - **The derived xG is carried forward by the owner's choice, despite missing the gate (owner, 17 Nov: "use the
    derived xG, go ahead with phase 2").**
    - It missed the 0.5% bar in task 3 (−0.39% on the result, [−0.51, −0.26]). The bench did not pass it; the owner
      kept it.
    - Rest (task 4) is gated on top of `dc+xg` and `drift+xg`, and the features pass (task 5) uses them as its
      Dixon–Coles and drifting members.
    - Every run that uses it says so in its summary (`carried`) and in its report (a section, "Variables kept by
      the owner's choice").
    - Wherever practical, the plain `dc` and `drift` run beside the xG ones (a variant always runs with its bases),
      so a later gain can be traced to the xG or not.
    - The xG variants count among the variants tried.
  - **Phase 2 task 4 done (17 Nov): rest through the ablation gate. It fails.**
    - Variable `rest`: each side's `(min(days, 7) − 7) / 7`, with two coefficients shared by every league (own rest
      and the opponent's). A missing rest is 0.
    - The bench now builds any combination by name (`dc+xg+rest`), and lists the variables in its unknown-model
      message.
    - *Tuning run* (17 Nov, 719 s; `Research/game-read-bench-2026-11-17-rest/`, with plain dc and drift beside).
      Change in log loss, in %:

      | Variant | Base | Result | Over 2.5 |
      |---|---|---|---|
      | dc+xg+rest | dc+xg | +0.02 [−0.01, +0.06] | +0.06 [−0.00, +0.13] |
      | drift+xg+rest | drift+xg | +0.00 [−0.01, +0.01] | −0.00 [−0.02, +0.02] |

    - Rest adds nothing. It is removed, and models 3–4 go on as `dc+xg` and `drift+xg`.
    - Against the market, the result's log loss is +0.0165 for dc, +0.0126 for dc+xg and +0.0129 for dc+xg+rest;
      +0.0159 for drift, +0.0145 for drift+xg and +0.0145 for drift+xg+rest. No blend gains.
    - Two plain-rest runs (dc+rest, drift+rest) were stopped before scoring when the owner's decision came. They
      are not counted.
    - *Variants tried so far:* 8 (task 3: 6, xG included; task 4: 2).
    - 4 new tests (rest 2, bench 2); suite 3,221 passed plus the 3 known worktree errors; golden check unchanged.
  - **Phase 2 task 5 done (17 Nov): the features pass and the lean-away blend (model 5b). Leaning away does not help
    out of sample.**
    - *The features pass* (`game_read/features.py`) asks its rating models about every day from 2013, each day once,
      before that day's results are learned. Per match it keeps:
      - each member's chances and expected goals;
      - the market's chances and margin;
      - the market minus each member on the log scale;
      - the shot and rest variables;
      - league, month and weekday.

      A test changes a day's results and shots and checks that the day's inputs do not move. It was checked to
      catch a real leak (learning before recording).
    - *The lean-away blend* (`models/lean.py`) is D20's blend, `logit p = a + b·logit market + c·logit member`, on
      the result and over 2.5.
      - It is refitted at each season's first day on every earlier season from 2013, with c free to fall below
        zero.
      - Names: `lean-<model>`, `lean-average` (Elo, pi, dc, drift) and `lean-average+xg` (dc and drift with the
        derived xG). The average's weights are refitted on the same earlier seasons.
      - The bench saves each season's b and c.
    - *Tuning run* (17 Nov, 1,137 s; `Research/game-read-bench-2026-11-17-lean/`). Change in log loss against the
      market:

      | Model | Result | Over 2.5 |
      |---|---|---|
      | lean-elo | +0.00013 [−0.00024, +0.00052] | (Elo has no goals) |
      | lean-dc | +0.00011 [−0.00025, +0.00045] | −0.00002 [−0.00019, +0.00014] |
      | lean-dc+xg | +0.00021 [−0.00011, +0.00054] | +0.00000 [−0.00014, +0.00015] |
      | lean-average | −0.00004 [−0.00038, +0.00031] | −0.00003 [−0.00020, +0.00015] |
      | lean-average+xg | +0.00000 [−0.00033, +0.00035] | −0.00003 [−0.00020, +0.00015] |

    - *What the fits do.* Every season's fit leans away from its member, with c between −0.09 and −0.14 on the
      result and −0.05 to −0.10 on over 2.5. It also stretches the market (b 1.10–1.16 on the result, 1.05–1.09
      on over 2.5). Fitted on earlier seasons, the lean carries no gain into the next one: every interval crosses
      zero.
    - *The derived xG* (carried by the owner's choice) changes nothing here: +0.01% [−0.008, +0.029] on lean-dc and
      +0.004% [−0.002, +0.011] on lean-average.
    - *Variants tried so far:* 13 (task 3: 6, task 4: 2, task 5: 5).
    - 4 new tests (features 1, lean 2, bench 1); suite 3,225 passed plus the 3 known worktree errors; golden check
      unchanged.
  - **Phase 2 task 6 done (17 Nov): boosted trees on the market's error (model 6). No setting beats the market.**
    - *The model* (`models/trees.py`): one LightGBM model per market (the result, over 2.5 and the real half-line
      handicap).
      - It starts from the market's log chances (`init_score`) and learns only corrections.
      - It is refitted at each season start on every earlier season from 2013.
      - The number of rounds comes from early stopping on the last training season. If the trees do not beat the
        market there, the part keeps 0 rounds, which is the market itself.
      - Its inputs are the features pass's rows.
      - Only the real lines get a chance.
    - *Names:* `trees-error[-nolead]@<leaves>-<minimum leaf>-<L2>[+xg]`. A name without `@` runs the plan's grid of 8
      settings (leaves 7 or 15, minimum leaf 200 or 500, L2 1 or 10; learning rate 0.02).
      - `+xg` gives dc and drift the derived xG and adds it to the inputs.
      - It is gated against the same name without it.
      - Plain inputs carry Elo, pi, dc and drift, plus the box, target and rest variables.
      - `-nolead` leaves out the market-minus-member columns.
    - *One shared features pass* per set of inputs in a run. `Features.learn` skips learned days, and the trees pick
      matches by season. A test lets a season's own results in on purpose and checks that its forecasts change
      (verified to fail with `<=`).
    - *Tuning run* (17 Nov, 1,772 s, 32 settings; `Research/game-read-bench-2026-11-17-trees-error/`).
      - On the result, the best is `trees-error-nolead@15-500-10+xg` at −0.00015 [−0.00049, +0.00019]. Every
        setting's interval crosses zero except two that are worse than the market:
        - `trees-error@15-200-1+xg` +0.00090 [+0.00029, +0.00155];
        - `trees-error-nolead@7-500-10` +0.00050 [+0.00005, +0.00096].
      - On over 2.5, every setting is within ±0.00015, all crossing zero.
      - The best setting's handicap is +0.00088 [−0.00035, +0.00196] (3,344 real half lines), and its picks are
        +0.03 wins per 100 [−0.29, +0.36].
      - Early stopping keeps few rounds (often 0–40), so the corrections stay small.
      - The derived xG (kept by the owner's choice) moves each setting by −0.05% to +0.05%, far from the gate.
    - *For task 9's locked run:* the tuning pick is `trees-error-nolead@15-500-10+xg`, with its plain base beside it.
    - *Variants tried so far:* 45 (task 3: 6, task 4: 2, task 5: 5, task 6: 32).
    - 5 new tests (trees 3, features 1, bench 1); suite 3,230 passed plus the 3 known worktree errors; golden check
      unchanged.
  - **Phase 2 task 7 done (17 Nov): boosted trees on the outcome (model 7). No setting beats the market; 11 of 32 are
    worse on the result.**
    - *The model* (`models/trees.py`, `on="outcome"`): the same trees and inputs as model 6, but with no starting
      point from the market. The market's chances are inputs like the rest, and the trees start from the base rate.
      The same rule as model 6 applies: if the trees do not beat the market on the last training season, the part is
      the market (0 rounds).
    - *Names:* `trees-outcome[-nolead]@<leaves>-<minimum leaf>-<L2>[+xg]`, the same grid of 8.
    - *Tuning run* (17 Nov, 1,806 s, 32 settings; `Research/game-read-bench-2026-11-17-trees-outcome/`).
      - In most seasons the trees could not even match the market on their last training season, so they kept to
        it. When they did keep rounds (one season of four, 108–246 rounds), they lost out of sample.
      - Result: 21 settings equal the market exactly. The other 11 are worse, with intervals above zero, from
        +0.00059 to +0.00125 (`trees-outcome@15-500-10`).
      - Over 2.5: 19 equal the market and 13 are worse (+0.00037 to +0.00051). The handicap is worse in every
        setting (+0.00005 to +0.00334). None is better anywhere.
      - The derived xG (kept by the owner's choice): its "gains" of up to −0.13% appear only where the +xg version
        fell back to the market and its plain base did not. It adds nothing of its own.
    - *Reading:* learning the market from scratch costs more than the trees find. Model 6, which starts from the
      market, is the better of the two shapes, and it also finds nothing.
    - *Variants tried so far:* 77 (task 3: 6, task 4: 2, task 5: 5, task 6: 32, task 7: 32).
    - 1 new test, and the bench test extended; suite 3,231 passed plus the 3 known worktree errors; golden check
      unchanged.
  - **Phase 2 task 8 done (17 Nov): the average takes the members it is given (model 9, second version).**
    - `--average-of a,b,c` names the members, which can be any bench model. Without it, the average is phase 1's
      elo, pi, dc and drift. Each member's base also runs, for its gate.
    - `--average-diagnostic` labels it in the report as a diagnostic, not a candidate.
    - The weights are still fitted on the tuning seasons only, part by part. A member that gives only the result
      and lines (the lean blends, the trees) takes part in the result only, so the goal lines and handicaps come
      from the rating members.
    - *No phase 2 model passed on the tuning seasons, so task 9 runs the diagnostic.* Its members are each family's
      best on the tuning result:
      - `dc+xg` (ratings; tied with `dc+box`, and the xG is the variable the owner kept);
      - `lean-average` (model 5b);
      - `trees-error-nolead@15-500-10+xg` (model 6).
      - Model 7 is left out: its best settings are exact copies of the market.
    - 1 new test; suite 3,232 passed plus the 3 known worktree errors; golden check unchanged.
    - *Fix (17 Nov, found in task 9's tuning run):* the diagnostic average gave `dc+xg` all the weight, because a
      member took part in a part only if it gave that part on every match. The lean blends and the trees give no
      result where the market has no price, so they were left out.
      - Now a member takes part if it gives the part at all, and the weights are fitted on the matches where every
        member gives it.
      - Phase 1's average is unchanged: its members give each of their parts on every match.
      - 1 new test.
  - **Phase 2 task 9 done (17 Nov): the runs. Six frozen versions add a little to the market on the result in the
    locked seasons. None passes the owner's measure (Most likely picks) or Value. The fresh season confirms only
    some of the direction. Phase 4 has nothing to start with.**
    - *Frozen set*, with each variant's base run beside it:
      - `dc+xg` and `drift+xg` (models 3–4, xG carried by the owner's choice);
      - `lean-average` and `lean-dc+xg` (5b), plus `lean-dc`;
      - `trees-error-nolead@15-500-10+xg`, the tuning pick, and `trees-error@15-500-10+xg`, its twin with the lead's
        inputs (model 6);
      - `trees-outcome-nolead@15-200-10+xg` (model 7, its least-bad setting);
      - the average as a labelled diagnostic: `dc+xg`, `lean-average` and `trees-error-nolead@15-500-10+xg`.
    - *Tuning run (b39b5b3, 1,895 s; `Research/game-read-bench-2026-11-17-phase2-tuning/`).* The zero line passes and
      every section is filled. It was run twice. The first run (kept as `…-phase2-tuning-before-fix/`) showed the
      task 8 fault: the average was `dc+xg` alone. After the fix, the average's result weights are trees 0.63,
      `lean-average` 0.36 and `dc+xg` 0.02. Its goal lines and handicaps still come from `dc+xg` alone.
    - *Locked run (17 Nov 18:28 UTC, b39b5b3, 10,711 matches; `…-phase2-locked/`).*
      - Six pass "adds to the market" on the result, by both ranking rules: a blend fitted on the tuning seasons,
        with c above zero and an interval below zero in the locked seasons.
        - `lean-average`: −0.00044 [−0.00077, −0.00011]
        - `lean-dc`: −0.00028 [−0.00042, −0.00013]
        - `lean-dc+xg`
        - `trees-error-nolead@15-500-10`
        - `trees-error@15-500-10+xg`
        - the average: −0.00047 [−0.00088, −0.00007]
      - Accuracy on the result, against the market's log loss:
        - `lean-dc` −0.12%;
        - `lean-average` −0.107% (−0.00104 [−0.00150, −0.00059]);
        - `lean-dc+xg` −0.09%;
        - the average −0.07%;
        - the trees on the error −0.03% to −0.05%.
      - The Süper Lig gives the most (−0.25% for `lean-average`). The Championship gives nothing.
      - Over 2.5 and the handicap: no model adds anything.
      - The rating models stay 1.6–2.3% worse than the market on the result.
      - **Most likely picks: none passes.** All are 0.15 to 0.67 wins per 100 picks below today's list, and the
        intervals cross zero. **Value: none passes.**
      - Reading: every lean fit sharpens the market (b 1.14–1.18, rising each season) and leans away from the member
        (c −0.10 to −0.14). Part of the gain may be the market's own favourite-longshot lean, not Spix's read. A
        market-only sharpening model would separate the two. It would be a new version with its own locked run, so
        it is the owner's call.
    - *Fresh run (17 Nov 19:14 UTC, b39b5b3, 1,084 matches, 2026/27 to 8 Nov; `…-phase2-fresh/`).*
      - Nothing passes any score, and the intervals are wide.
      - On the result blend, the score that passed:
        - same direction: the average (−0.00036), `trees-error-nolead@15-500-10` (−0.00074) and
          `trees-error@15-500-10+xg` (−0.00042);
        - the wrong way, or level: the lean blends (`lean-average` +0.00003, `lean-dc` +0.00015, `lean-dc+xg` 0).
      - The lean blends' Most likely picks read +1.1 to +1.4 per 100 here, the opposite of the locked seasons. At
        1,084 matches that is noise.
    - *The lead's inputs (model 6):* none of its result comes from them. Without them, the trees did as well or
      better: on locked, plain −0.00047 against −0.00026 with the lead; with xG −0.00046 against −0.00033.
    - *Gate and variants:* no variable passed the 0.5% ablation gate (xG and rest). 77 variants were tried on the
      tuning seasons, plus the 16 frozen versions in each guarded run.
    - *Opportunities* (tuning seasons, market only; the same as phase 1's): home wins drift out from pick time to the
      close (−0.11 points overall; Belgian Pro League −0.64, EPL −0.22, Primeira Liga −0.24, Ligue 1 −0.19), and the
      Ligue 1 draw comes in (+0.22). About 5 of the 104 groups would show up by chance alone.
    - *Ledger:* `Research/game-read-bench/locked-runs.jsonl` holds 3 lines: phase 1 locked (16 Nov, 1f665d6), phase 2
      locked (17 Nov 18:28, b39b5b3) and fresh (17 Nov 19:14, b39b5b3).
    - *Downloads:* the 10 2026/27 files were fetched again (owner's decision 2). football-data now redirects to the
      bare domain. All 10 were byte-identical to 16 Nov's (no league match since 8 Nov), so the bench file was not
      rebuilt.
    - Suite 3,233 passed plus the 3 known worktree errors; golden check unchanged. Task 9 had no start commit (missed).
  - **The market-only check (owner, 17 Nov, through the orchestrator): phase 2 tasks 10–11, research only.** The lean
    blends' gain may be the market's own favourite-longshot lean. The "adds to the market" score compares each blend
    with a market-only recalibration fitted once on the tuning seasons, but the lean blends are refitted every season
    (b rising). So the control is a market-only blend refitted the same way.
    - *Task 10 done (17 Nov):*
      - `lean-market` (model 5c) is `logit p = a + b·logit p_market` (`blend.fit(..., use_spix=False)`), refitted at
        each season start like the other lean blends.
      - `run --against <name>` scores every other model against it, match by match (the ablation's pairing, in % of
        its log loss), and the report gains "Against <name>".
      - The lean blends are not rerun on locked or fresh: one run per version. On tuning the comparison is paired; on
        locked and fresh only `lean-market` runs, on the same 10,711 and 1,084 matches, so the gap to each lean
        blend's earlier score is exact but has no interval.
      - 2 new tests, and task 5's name test now accepts `lean-market`. Suite 3,237 passed plus the 3 known worktree
        errors; golden check unchanged.
    - *Task 11 done (17 Nov): most of the lean blends' gain is the market's own sharpening. What is left for Spix's
      models is 0.02–0.045% of log loss, unproven, and not repeated this season. Nothing changes for Most likely or
      Value, and phase 4 still has nothing to start with.*
      - Tuning run (7dd6bdb, 1,015 s; `Research/game-read-bench-2026-11-17-market-only-tuning/`), paired against
        `lean-market`:
        - `lean-average` −0.02% [−0.05, +0.01] on the result;
        - `lean-dc` −0.01% [−0.03, +0.02];
        - `lean-dc+xg` +0.00% [−0.02, +0.03];
        - over 2.5: −0.01% each, intervals across zero.
        - `lean-market`'s b is 1.03–1.04 on the result.
      - Locked run (17 Nov 20:59 UTC, 7dd6bdb, `lean-market` only, 10,711 matches; `…-market-only-locked/`):
        - On the result, −0.00072 [−0.00108, −0.00038] against the market (−0.074%). b rises to 1.045–1.049 in
          2024–2025. On over 2.5, nothing (+0.004%).
        - Against the lean blends' locked scores, on the same matches, so the gaps are exact but have no interval:
          `lean-average` −0.00104 (gap −0.033%), `lean-dc` −0.00116 (gap −0.045%), `lean-dc+xg` −0.00091 (gap
          −0.020%). The market alone gives 62–79% of their gain.
        - Most likely picks: −0.51 per 100 [−0.99, −0.05], worse than today's list. Value: none. "Adds to the
          market": fails.
      - Fresh run (17 Nov 21:09 UTC, 7dd6bdb, 1,084 matches; `…-market-only-fresh/`): result −0.00005, over 2.5
        −0.00015, intervals across zero. The lean blends' gaps to it point both ways: result −0.007% (`lean-average`),
        +0.041% (`lean-dc`), +0.013% (`lean-dc+xg`); over 2.5 −0.03% to −0.04%.
      - Reading: the lean blends' result gain in 2023–2025 is mostly the market's favourite-longshot lean, which a
        market-only refit catches and which grew in 2024–2025. A paired interval on the remaining 0.02–0.045% would
        need the lean blends rerun on the locked seasons, which the one-run rule forbids; the owner's call.
      - Ledger: lines 4–5 of `Research/game-read-bench/locked-runs.jsonl`.


**D107 — Research Area overhaul: next matches, a match view and clearer numbers (16 Nov; frontend and backend,
owner).** The owner does not use the Research Area for their own bets ("nowhere near ready for customer use"). Their
test bets (Over 2.5 cards in Chelsea's next match; a player's shots on target) took three searches and hid the line.
- *The owner's call (16 Nov):* the clickable sketch as drawn ("the sketch looks really good… you can get started on
  implementing the things in the renders"), and option C on the phone, the floating bar, over the strip the frontend
  recommended.
- *Design:* `docs/superpowers/specs/2026-11-16-research-area-overhaul-design.md`, with the sketch and its screenshots
  in `docs/superpowers/specs/assets/2026-11-16-research/`. Plan: `docs/superpowers/plans/2026-11-16-research-area-overhaul.md`
  (10 tasks, start and done commit each, one tracker line per task under D107).
- *Split:* the frontend builds the pages; the backend is asked for read-only endpoints: B1 a team's (and a
  referee's) next matches with the read's state and figures, B2 one match with both teams' last 10, the referee,
  meetings, players and the read's lines; B3 two checks (Chelsea's 2026/27 ranks "stale or missing"; Anthony Taylor
  has no 2026/27 matches while Michael Oliver's run to 8 Nov); B4 later, an all-competitions scope; B5 this season's
  ranks for players under 900 minutes. The rail, the bar and the match view stay hidden while B1 and B2 answer 404.
- *Not in it:* no paywall (the free and paid split waits for the payments work, D50); no new picks (cards and shots on
  target stay out of the lists, D61); every Spix figure comes from the match's Match Read.
- *Build (plan tasks):*
  - Task 1, 16 Nov: `insight.js` (lines, hits, the sketch's strips, labelled columns) and the number rules on today's
    pages: one decimal everywhere (the API's two-decimal values included, xG too), values written on every column,
    home and away numbers at both ends with their side's dot, a grey "Ranks are being rebuilt" note instead of the amber
    box, and one foot line ("Past matches are records, not a forecast… 18+ · GamCare") in place of three disclaimers.
    Backend reply the same day: player shots-on-target prices are Bet365 alone, matched by name, so they stay out
    (no price column or tile).
  - Task 2, 16 Nov: the team page answers first, as in the sketch. A lead from the last 10 for the market last chosen
    ("Chelsea's matches are card-heavy: 9 of their last 10 had 4 or more cards", the heavy word only from 7 in 10),
    who got the cards (opponents 3.4 a match, Chelsea 2.1), "Last 10 at a glance" (Cards, Goals, Corners: the sketch's
    rows of squares with "N of 10"), and the match totals by match with both sides stacked and the line dashed. Ranks,
    home and away, squad leaders, chances and season totals fold away underneath. The market is kept per browser.
  - Task 3, 16 Nov: the match-by-match view answers first. "Explore a threshold" and the season-average tick box are
    gone; a line picker sits under the answer at all times (a player's 1+, 2+, 3+; a referee's cards 2.5 to 5.5;
    none for per 90, percentages or xG), and the answer reads "1 or more shots on target in 7 of their last 10"
    (Palmer's real last 10). Columns that reach the line are cobalt, the rest grey, and every column's value is
    written (it used to show only on hover). The sub-line gives the competition, the dates and the starts.
  - Task 4, 16 Nov: ranks come from the page's own season only. A player under the threshold sees this season's
    values with no dots, "Ranked from 900 minutes · 888 so far" (Palmer) and a link to last season's ranks; once the
    backend's early ranks arrive (B5) the dots come back under an "Early season" chip. A team whose ranks are missing
    says so quietly (Chelsea: the backend found on 16 Nov that research ranks were last built by hand on 8 Oct and
    proposes a daily rebuild). The referee page leads with "4.3 cards a match in 2025/26, more than 59% of referees"
    and a line picker (2.5 to 5.5) over the last 10 matches; ranks, how often, competitions and season totals fold
    away. Every chart total is now written above its column without stretching the chart.
  - Task 5, 16 Nov: next matches, from the backend's B1 (6b9db1e, not merged yet). A team page gets a rail on the
    right (wider than 860 px): one card per match with the day and time in the viewer's own time, the competition,
    "v Leeds" or "at Nottingham Forest", the referee once named, the read's state ("Read ready", "Preliminary",
    "Read due Tue") and, once the read is out, Spix's expected goals, corners and cards. On phones a floating bar
    ("Next: v Leeds · Sat 21 Nov · and 2 more · Open ›") opens a sheet with the same cards; it sits 8 px above the
    slip's bar (app.js tells the research page that bar's height) and hides while the slip is open. Players get their
    club's next match in the head, referees their next appointment. A 503 while the refresh runs hides it all. The
    spec's rail breakpoint now says 860 px, as the sketch draws it. Cards open #research/matches/{id} (task 6).
  - Task 6, 16 Nov: the match view's shell, from the backend's B2 (d7d7da9, not merged yet), at
    #research/matches/{id}/{market}. The head (both crests, "Chelsea v Leeds", day and time, competition, the referee
    once named, linking to his page, and the read's state), then "How Spix reads it": the favourite ("Chelsea are
    favourites", or "No clear favourite" within 10 points), the three result chances, goals with each side's share,
    corners, cards and both teams to score, with the open market's figure marked. Before the read is out it says
    when it comes out. It opens at the market the bettor was reading (the team page's Cards, Goals or Corners; Shots
    on target from a player); the back link returns there, and the team's next matches stay on the right with this
    one marked. A 404 or 503 says so in words. The markets row shows only filled markets (tasks 7 to 9). Test
    fixtures are the backend's real 16 Nov payloads: Chelsea v Leeds (no read yet) and Atletico v Barcelona (8 Nov).
  - Task 7, 16 Nov: the match view's Cards section. A line picker (2.5 to 5.5, 3.5 first; the line stays while the
    bettor moves around), Over and Under with Spix's chance and the typical price from the read (no Add: the slip
    takes result, goals, both teams to score, handicap and corners, not cards), then how often each team's last 10,
    the referee's last 10 and the meetings since 2023/24 went over, who picks up the cards (each side's own and their
    opponents', the biggest named), the referee against the competition this season, and the players booked most this
    season. B2 counts a yellow and a red as one card each, and the page says to check the bookmaker's rule for reds.
    Without a referee or a read it says so. app.js now takes a research-add-leg event into the slip the way the match
    page's Explore options do (used by goals, corners and result in task 9). Cache tag research-20261116g.
  - Task 8, 16 Nov: the match view's Shots on target. B2's likely starters (by starts in their last 5) with their last
    10 appearances as squares against 1+ or 2+, "8 of 10", and minutes a match, most hits first; both teams or one.
    No price column: B2 carries no player prices. Under the table, what each side allows: shots on target faced a match
    this season and its league rank in words ("the 10th most of 20 in the Premier League", "the fewest of 20 in La
    Liga"). On a player's Shots, On target or Goals page, "Keep it in context" now adds the next opponent's line from
    the same figures (deferred from task 3). Cache tag research-20261116h.
  - Task 9, 16 Nov: the match view's other five markets. Goals (1.5 to 3.5) and Corners (8.5 to 11.5) work like Cards:
    Spix's chance and typical price for Over and Under, now with Add, and how often each team's last 10 (with what
    they scored or won and conceded) and the meetings went over. Result: the three chances with prices and Add, each
    side's last 10 as W, D and L squares, and the home side at home and the away side away. Head to head: who won
    how many, then each meeting with its score and cards, corners and goals. Team news: B2 has no line-ups yet, so the
    likely outfield starters with their starts in the last 5, and a line that injuries are not in Spix's data yet.
    Add goes through app.js's research-add-leg into the slip with Spix's chance, as on the match page (checked in a
    browser: Over 2.5 goals at 1.34, 72%). Cache tag research-20261116i.
  - Task 10, 16 Nov (open): the frontend's self-review fixed three things (result chances drawn as numbers only, no
    "NaN%" when a line has no chance, the shots on target team filter resets on another match; cache tag
    research-20261116j). All 16 JS test files pass. Python: 3099 passed, 3 errors, all in
    test_phase4_baseline_freeze: the replay refuses Index/ml_models/model_r2.json reached through this worktree's
    Index link (no Python changed on the branch). Still to do: every research view against the real endpoints on 8100
    once B1 and B2 (backend d7d7da9) are merged into main and here. Static files only: no migration, no .env line; the
    website needs no restart beyond the usual one after a merge.
  - Task 4 follow-up, 16 Nov: the backend's B5 (0c8e675) gives players under 900 minutes provisional ranks, but
    only among at least 10 ranked players in their position, and flags `headline.provisional`. The player page's
    opening line now adds "Early season · N minutes so far. Rates move a lot with one match." under the headline when
    that flag is true, as the rank card does. Without the flag (today's API) nothing changes. Cache tag
    research-20261116k.
  - Task 7 follow-up, 16 Nov (owner): the Cards section's likelier side reads "More likely", not "Spix leans this
    way", because cards carry no Spix suggestion (D61). Goals, corners and result keep "Spix leans this way". Cache tag
    research-20261116l.
  - Task 10 real-data pass, 16 Nov (8100, live API): a match that has kicked off promised a read that will never
    come. The API drops the read once the board does, so Atletico v Barcelona (played 8 Nov, status FT) said "Read
    not out yet" and "Spix's read comes out nearer the match". The match view now reads the fixture's status:
    "In play", "Full time", "Postponed", "Cancelled" or "Abandoned", a plain sentence in place of the read, and
    "shown before kickoff only" in the sections. A read still carried after kickoff (the board's Live tab keeps it)
    is headed "How Spix read it before kickoff" and takes no Add. Cache tag research-20261116m.
  - Task 4, from the same pass: on a referee's last-10 chart a value at the line's height (Michael Oliver's 3s at
    3.5) read as struck through by the dashed line. Each value now sits on a small patch of the card's ground above
    the line. Cache tag research-20261116n.
  - Task 4, the owner's 10-peer floor for ranked players (16 Nov, via the orchestrator): below the floor the rank card
    shows plain numbers and "Ranked once 10 Premier League midfielders qualify · 7 so far". Built against the shape
    proposed to the backend (reason too_few_peers, ranking.qualified_peers and minimum_peers); a rename on their
    side is a one-line follow-up. Only the three rebuild reasons now say "being rebuilt"; any other reason says "No
    ranks for 2026/27 yet". Cache tag research-20261116o.
  - Task 10 done, 16 Nov: the real-data pass ran on 8100 against the live API after the D110 merge. It covered
    Chelsea, Leeds, Coventry (promoted), Palmer and his shots on target, Taylor (2025/26), Oliver (2026/27), Chelsea v
    Leeds in all seven markets, Atletico v Viking (Champions League) and Atletico v Barcelona (played): 36 screenshots
    at 1440 light and 390 dark, no sideways scroll, no "NaN" or "undefined", no console errors. It found the two
    fixes above (a played match's wording, the chart labels). Static files only; no migration, no .env line.
  - Backend b880e5f (not merged) took the proposed names: too_few_peers, qualified_peers, minimum_peers, headline null.
    It also applies the floor per number in ranked profiles (rank and percentile null when fewer than 10 are ranked on
    it). The rank card already shows such a row plain; a test now pins it. The research home's Strict/Lenient tag
    already drops with a null percentile. No served file changed.

**D108 — Why cards were missing at kickoff (15 Nov; backend, read-only).** The orchestrator asked why so few
domestic matches had a card on the board at kickoff (D77, task 2). Checked on the 10 domestic leagues, 5 Sep–14 Nov,
with the board's own before-kickoff rule (D70), the worker's check ledger and its run log. Nothing was changed.
- 798 finished matches; 327 had a card shown at kickoff (41%).
  - Before 4 Nov: 248 of 699 (35%). From 4 Nov: 79 of 99 (80%).
  - By league: from 25% (Ligue 1) to 49% (Bundesliga, Championship).
  - The design's 694 finished matches with saved reads on 6 Nov agrees: by 14 Nov, 824 in all leagues, 192 of them
    in the cups.
- 166 had no saved read at all. 164 of them fall in the weeks of 31 Aug and 7 Sep, before the automatic website
  worker started (9 Sep; its log starts 14 Sep). 4 more had saved reads that were never released to the website.
- 301 had a card that was over 120 minutes old at kickoff, so it went off the board before kickoff (median age
  20 hours). In the 2 hours before kickoff:
  - 123: the worker did not run at all. It runs every 10 minutes while the Mac is awake, so the Mac was asleep or
    off.
  - 83: the worker ran but stood down, because a failed refresh had left the gate shut (4–19 Oct and 26–31 Oct).
    The refresh lock fix (D88, 10 Nov) addressed the main cause of the failed refreshes.
  - 41: the worker stood down because the daily refresh was still running. On a sleeping Mac the 07:15 refresh runs
    in slices and stretches into match hours. On 7 Nov it started at 07:18 local and ran until about 15:20; on
    8 Nov it started at 16:15 local, after the Mac woke, and ran 2 h 26 min, over the 16:15 and 16:30 UTC kickoffs.
  - 6: another worker run held the lease.
  - 45: the worker ran but did not get a fresh check of that match in time. Seen among them: checks that waited
    for line-ups, and API-Football not returning the fixture for its date. Not split further.
  - 3: before the worker's log starts.
  - In the week of 2–8 Nov, the 21 hidden cards were 8 with the Mac asleep, 12 with the refresh running and 1 other.
- The live board uses the same 120-minute rule when a member looks, so for these matches a member saw no card in
  the last minutes before kickoff.
- Still no daily wake is scheduled (`pmset -g sched`, 15 Nov). Two fixes are the owner's call; neither changes a
  pick: the daily wake with mains power and the lid open (open item, Mac awake), and stopping a late refresh from
  blocking match hours (new open item).

**D109 — A late daily refresh waits for match time (15 Nov; backend, owner via the orchestrator).** Built on the
backend branch; it goes live when merged, because the refresh job runs from main. It changes no picks.
- The rule (`services/refresh_retry.py`):
  - From an hour after 07:15, a due refresh waits while a match the worker covers (the 13 leagues, domestic and
    the cups) kicks off before the refresh's likely end plus the worker's final window. That window is the 2 hours
    before kickoff when the worker checks every 10 minutes and the board drops a card older than 2 hours.
  - It starts at the first hourly try clear of those matches, and from 23:00 it starts whatever the kickoffs, so no
    day is skipped. A waiting try is not counted against the 6 tries a day.
  - The normal 07:15 run is never held, nor a retry after a failure: with the gate shut the worker makes no cards at
    all until a refresh completes, so waiting would only make that longer.
  - *Likely run time:* the upper quartile of the last 14 completed runs, kept between 60 and 180 minutes, and 120
    minutes until 5 runs are on record. Each completed run now records its time beside the tries. Completed runs on
    2–15 Nov took about 45 minutes with the Mac awake, 97 and 150 after a weekend, and hours on a sleeping Mac; the
    upper quartile of those 14 is 110 minutes.
  - *Why 2 hours:* it is exactly the worker's final window and the board's age limit. Earlier than that, a card
    stays on the board up to 12 hours old, so a refresh then hides nothing.
  - *Kickoffs* come from the worker's own schedule reader, inside `data_access()`, only when a hold can apply. If
    they cannot be read, the refresh is not held.
  - *Alert:* a hold is quiet, except one alert a day if it is still on at 22:00 (the last kickoffs of a usual
    evening have started by then), asking to keep the Mac awake until the refresh has run.
- Replay on the real days (the refresh log's hourly tries, its run times, the real kickoffs, D108's cards):
  - From 28 Oct, when the hourly retry began, to 15 Nov it changes one day. On Sun 8 Nov the 16:15 refresh would
    have waited until 23:15 (the last holder: Primeira Liga at 22:30), keeping the 6 domestic cards that run hid
    and losing none. The 22:00 alert would have fired once. Every other day it starts when it did.
  - It cannot help when the morning run itself stretches on a sleeping Mac. On Sat 7 Nov the 07:18 run lasted until
    15:31 and hid 6 cards. From 5 to 25 Oct most morning runs took 3 to 11 hours. Those need the Mac awake.
  - So of D108's 41 cards hidden while the refresh ran, the hold would have kept 6.
- Tests: 15 new (the hold, the run-time record, the reader, the alert, the command), all pass. The full suite:
  3,099 passed, plus the 3 known errors in `test_phase4_baseline_freeze.py`. On the live database the reader found
  84 kickoffs in the next 8 days and no hold now.

**D110 — Research endpoints for the Research Area overhaul (16 Nov; backend, owner).** The frontend's overhaul
(D107, approved 16 Nov) needs the backend's data: a team's and a referee's next matches (B1), one match's research
view (B2) and this season's provisional ranks for players under 900 minutes (B5). The owner put them before
game-read task 3. Plan: `docs/superpowers/plans/2026-11-16-research-endpoints.md` (5 tasks, a start and a done
commit each). Read-only, behind the refresh gate (503 while the refresh holds it), no pick changes, no schema change.
Agreed with the frontend: no player shots-on-target prices. The only ones kept are Bet365's, in the odds archive's
raw responses, under full player names, and one bookmaker breaks the two-bookmaker rule behind every typical price.
`lineups` may be null.
- Task 1 (16 Nov): `GET /api/research/teams/{id}/upcoming?limit=3` and `GET /api/research/referees/{key}/upcoming?limit=1`
  (`research-upcoming.v1`, `services/research_upcoming.py`). Unplayed matches in every competition, kickoff order,
  each with its read's state (`ready`, `preliminary`, or `waiting` with the time it can first come out) and Spix's
  expected goals, corners and cards from the read's own figures. A withheld (stale) read counts as waiting. A
  referee spelled in a way the alias table has not seen yet still counts under his key. 6 tests; the full suite
  3,105 passed, plus the 3 known errors.
- Task 2 (16 Nov): `GET /api/research/matches/{event_id}` (`research-match.v1`, `services/research_match.py`): the
  match as one B1 match plus its status, and Spix's read: result chances, team goals, both teams to score,
  expected corners and cards, and every half line of cards, goals and corners with both sides' fair chance and
  typical price. Lines need at least 2 bookmakers on both sides, the recommendation layer's rule; the goals and
  corners lines equal its options. Cards lines never carry a suggestion (D61). The recommendations block's markets
  are passed through for Add. `lineups` is null: a read keeps only whether line-ups were confirmed, not the
  players. 5 tests, on reads built in the stored shape; the full suite 3,110 passed, plus the 3 known errors.
  On 12 real reads of 7–9 Nov: goals and corners lines in every one, cards lines (2.5–5.5) in the 6 whose league
  has 2 or more bookmakers pricing cards. One of them (Atlético Madrid v Barcelona) is kept, trimmed, as a test.
- Task 3 (16 Nov): each team in the match view. Its last 10 finished matches in every competition (cards, corners,
  goals and shots on target for and against; a missing statistics row leaves them unknown, never 0). The 5 players
  with the most cards this season. Up to 8 likely starters (most starts in the last 5, no goalkeepers), each with
  their last 10 appearances. Shots on target conceded a match in its domestic league and its rank there (1 = the
  fewest). On the live database Chelsea v Leeds (21 Nov) takes 0.39 s; Chelsea concede 5.2 a match, 17th of 20.
  4 tests; the full suite 3,114 passed, plus the 3 known errors.
- B3, checked on the live database (16 Nov):
  - *Chelsea's ranks:* the research ranks and the referee-name table were last built by hand on 8 Oct
    (`research-build`); nothing rebuilds them. Chelsea has no stored 2026/27 rank (10 EPL matches played now), and
    every team that has played since 8 Oct reads "stale or missing".
  - *Anthony Taylor:* not a name split. Both his spellings share one key, and the database has no match under any
    Taylor spelling after 24 May 2026, in any competition; all 100 finished EPL 2026/27 matches name a referee. His
    page is right. Separately, 100 of the 781 referee spellings seen this season are missing from the name table
    for the same reason as the ranks, so their matches reach no referee page or search.
  - The owner chose a daily rebuild (16 Nov): this season's ranks and the referee names become a best-effort
    refresh stage (plan task 5), tested on a copy of the database first. B5 moves to task 6.
- Task 4 (16 Nov): the match view's referee, head to head and data basis. The named referee's matches and cards a
  match this season in every competition, under any of his spellings; the match's competition's average; his last
  10 matches' cards. Null until he is named. Up to 6 meetings from 2023/24, newest first, with score, goals, cards
  and corners. `data_basis.latest_finished_kickoff` is the newest finished match the view used. A referee's key is
  now computed from any one of his names (`research_profiles.raw_referee_key`, the build's own rule), so a request
  no longer runs the name dedup or prints its log line. On the live database the whole view takes 0.2–0.4 s warm
  (Atlético v Barcelona: Javier Alberola Rojas, 7 matches, 4.9 cards a match against LaLiga's 4.7). 5 tests; the
  full suite 3,120 passed, plus the 3 known errors; the golden check shows no changes across 54 fixtures.
- Task 5 (16 Nov, B3): the daily refresh gains a best-effort `research_ranks` stage,
  `research-build --season <this season>`, after the documents and before the stats file, the wins reel and the
  health check. `research-build` now runs under the writer gate: inside the refresh it shares the refresh's gate,
  and by hand during a refresh it stops at once (exit 1, last ranks kept). Rehearsed on an APFS clone of the
  database (taken under a read lock, deleted after): 1.3 s for 14 season scopes, 9,327 rank rows and 1,698 referee
  spellings. Afterwards Chelsea, Leeds and Barcelona read ranked (before: stale or missing), and no 2026/27
  referee spelling is missing from the table (before: 100 of 781). Live once merged, from the next daily refresh;
  no `.env` line, no pick changes. 3 tests; the full suite 3,123 passed, plus the 3 known errors; the golden check
  shows no changes across 54 fixtures.
- Task 6 (16 Nov, B5): a player under 900 minutes is placed among the ranked players of the same position,
  competition and season (`ranking.provisional: true`, `peer_count` = peers + 1, `ranked` stays false, last season's
  ranks kept). The headline carries `provisional` too. A floor of 10 ranked peers (my call): on a rebuilt clone
  of the database, the Premier League had 1 ranked midfielder and no ranked forwards this season, so without it
  Cole Palmer (888 minutes) read "1st of 2, more than 75% of Premier League midfielders". Last season's full Premier
  League had 61–134 ranked players per outfield position. Ranked players have no floor yet. They sit in the same
  tiny groups early in a season (that one midfielder reads "more than 50% of Premier League midfielders"), and
  the daily rebuild (task 5) shows them every day: the owner's call. 4 tests; the full suite 3,127 passed, plus the
  3 known errors; the golden check shows no changes across 54 fixtures.
- Task 7 (16 Nov, owner through the orchestrator): the same floor for every rank. A number shows its rank only when
  at least 10 subjects are ranked on it (`MIN_RANKED_PEERS`, `research_stats.py`). Below that, the number stays
  and its rank, percentile, peer count and league average are null. A profile with no rank left reads
  `ranked: false`, `reason: "too_few_peers"`, keeps last season's ranks like a profile short on minutes or
  matches, and has no headline. Every `ranking` gains `qualified_peers` and `minimum_peers: 10` (the frontend's
  names). Players, teams and referees alike:
  - live, 47 of 259 player groups are under 10;
  - two rate numbers (conversion, shooting accuracy) can sit under 10 inside groups of 40;
  - referees have no 2026/27 ranks yet, and their first ranked weeks will be small;
  - no team group is under 10 (95).
  The season list counts a scope ranked only at the floor. The research home page's weekend referee keeps his
  card rate but drops the percentile behind "Strict/Lenient" under the floor. On a rebuilt clone: Ethan Ampadu
  (900 minutes, the one ranked Premier League midfielder) reads too few peers with last season linked, and
  Chelsea keeps all 10 ranks among 20 teams. 6 tests; small fixtures keep testing the rank arithmetic with the
  floor set to 1. The full suite 3,132 passed, plus the 3 known errors; the golden check shows no changes across
  54 fixtures.

**D111 — A Clear button for Recently viewed (16 Nov; frontend, owner).** The Research Area's home page lists the
last 6 profiles opened on each tab. A quiet "Clear" link now ends that row. It empties the list for the tab in view
only (players, teams and referees keep separate lists), the row goes back to the "Try" suggestions, and focus moves
to the first of them. The list lives in the browser's own storage, so nothing reaches the server. Cache tag
`research-20261116p`. 1 new JS test file (17 in all, all pass); checked on 8100 at 1440 and 390, light and dark.

**D112 — Loading screens (16 Nov; frontend, owner).** The site's waits showed a plain "Loading…" line. The owner
saw six options side by side (https://claude.ai/artifact/De2WiK5ZfHMYDqvaeSuf9S, private) and approved all six:
A ball drop (the app's first load), B pitch lines (the Research Area's match view), C last 10 (a profile), D price
board (Best Bets), E card outline (the matchday board), F rolling ball (the Research Area's home and start). Plan:
`docs/superpowers/plans/2026-11-16-loading-screens.md` (5 tasks). Display only; no pick, data or `.env` change.
- Task 1 (16 Nov): the kit. `static/loaders.js` (`spixLoader(kind, …)` for the six, `spixCover` for A) and
  `static/loaders.css`, linked before `app.js` and the Research Area. A loader fades in only after 300 ms, so a quick
  load shows nothing. Screen readers hear one fixed line; the stepping words are hidden from them. Reduced motion
  gets a still frame. D's prices are a shape with no team or bookmaker. The cover shows at 300 ms, holds 600 ms,
  and clears when the load ends or fails, or at 15 s. Nothing uses the kit yet. 1 new JS test file (18 in all, all pass).
- Task 2 (16 Nov): A covers the window on the app's first board load (`appModule.init()`), with the header's own
  logo, on its cobalt: "Getting today's matches ready…". A new date, league or the 90 s refresh never brings it
  back. On 8100 with the API held 2.5 s: drawn at 300 ms, gone once the board arrived, at 1440 and 390, light and
  dark, no errors. `app.js` at `loaders-20261116b`.
- Task 3 (16 Nov): the matchday board draws E (three card outlines: "Loading the fixture schedule", "Loading the
  published Match Reads", "Preparing the matchday board") and Best Bets draws D ("Ranking the clearest matchday
  opportunities") while a new date or league loads. The 90 s refresh keeps the cards on screen. The old line stays
  as the fallback. On 8100 with the API held 2.5 s (Fri 20 Nov, Sat 21 Nov): both drawn, then replaced, at 1440 and
  390, no errors. `app.js` at `loaders-20261116c`.
- Task 4 (16 Nov): the Research Area draws B on the match view ("Loading the match", "Getting both teams' last 10",
  "Fetching the head to head", all in that one request), C on a profile and F on its home page and its own start.
  Its shadow root adopts a copy of the page's `loaders.css` (already loaded), so even its first loader is styled at
  once; research.css's stroke on every SVG no longer outlines the pitch or the ball. On 8100 with the API held 2.5 s
  (Chelsea, Chelsea v Leeds, the players' home): drawn, then replaced, at 1440 and 390, no errors. Research files at
  `research-20261116q`, `loaders.css` at `loaders-20261116d`.
- Task 5 (16 Nov): the finishing pass on 8100. Reduced motion: still frames with the first line only. At normal
  speed a warm first load (0.1 s) drew nothing; a cold one (0.5 s) drew the cover, which then held to 0.9 s, as
  designed. Review (by this session; no reviewer subagent): without the adopted sheet (an older browser, or a
  failed `loaders.css`) the Research Area's loaders would draw unstyled, so they fall back to the old line there.
  Research files at `research-20261116r`. 18 JS test files pass; no Python test reads the static files.

**D113 — The Research Area's loader rolls the logo's ball through a tube (17 Nov; frontend, owner).** The owner
wanted the ball inside the bar, not on top of it. Five sketches (https://claude.ai/artifact/UGt3Yk4g9scnCR6UxGxDff,
private); the owner chose A, the tube, with the header logo's football. F is now a rounded tube: the ball rolls
through it and cobalt fills in behind, up to the ball's middle. The ball is the logo's own drawing, with its own clip
id. Its patches turn about its centre, and its shade and highlight stay put, as in the header. research.css strokes
every SVG, so the ball's SVG sets no stroke. Reduced motion: the ball rests mid-tube. `loaders.js` and
`loaders.css` at `loaders-20261117a`. 18 JS test files pass. Checked on 8100 with the API held 4 s, at 1440 light
and 390 dark, no errors.

**D114 — Research Area search bars say "Search for a …" (17 Nov; frontend, owner).** The three tabs' search bars read
"Search for a player", "Search for a team" and "Search for a referee" (were "Search a …"). The screen-reader label
follows the placeholder. Research files at `research-20261117a`. 18 JS test files pass; checked on 8100 by clicking
each tab.

**D115 — A plan to move production to an always-on server (17 Nov; backend, owner asked).**

*Why:*
- The Mac's sleep was the largest single reason a match had no fresh card at kickoff (123 of 301, D108).
- The website can only be opened on the home network.

*The request.* The owner asked for a migration plan, with how hard the move is and a monthly cost, using small
resources until there are real users: `docs/superpowers/plans/2026-11-17-always-on-server.md`.

*Findings (17 Nov):*
- **What moves as it is.** The website and 10 launchd jobs become systemd timers on Ubuntu, at the same Bucharest
  times.
- **The one real code fix.** The daily refresh runs 36 old scripts that have the Mac's home folder written in.
- **Already safe off the Mac.** The sleep check answers "awake" when it cannot read the lid, and `caffeinate` runs
  only on a Mac.
- **Data.** The live data is about 17 GB (`platform.db` 11 GB). Chroma (19 GB) and the research data stay on the Mac.

*The plan:*
- A private server, reached only through Tailscale, with 4 vCPU and 8 GB: about €10–17 a month.
- OVHcloud VPS-2 is recommended. Hetzner has limited new cloud servers since 26 Jun 2026.
- A one-runner guard, so the jobs never run on two machines.
- A nightly copy of `platform.db`, pulled to the Mac for development.
- A switch of about 30–60 minutes, in a week with no stage going live.

*Status:* not started; no code changed. Waiting for the owner's four choices: the provider, the switch week against
the next stage, the phase6-shadow job, and where the owner tools run.

*The owner's decisions (6 Dec, relayed by the orchestrator; plan section 5):*
- **Provider:** OVHcloud VPS-3 (6 vCore, 12 GB, 100 GB NVMe), Ubuntu 24.04, EU. Hetzner is not available.
- **phase6-shadow:** stopped. The orchestrator booted it out on the Mac and moved its plist to
  `Index/launchd-backup/2026-12-06/`. No server unit.
- **Owner dashboard (8300):** a service on the server, reached through Tailscale only.
- **The switch:** when the server is ready and Monday's checks on it pass (corrected 6 Dec; first planned for Tue
  8 Dec) (the suite, the golden check
  unchanged, a website-only comparison). The D128 stage week moves to 15 Dec at the earliest.
- **Push-to-deploy:** a GitHub Action on a new `production` branch, which moves only on the owner's OK (new task 10).
- **Order:** tasks 3 and 1 and the switch runbook before the switch; tasks 2, 4 and 10 the week after.

*Task 3 done (6 Dec; backend):*
- **`deploy/`:** systemd units for the website, the 9 jobs (timers at the Mac's Bucharest times, `Persistent=true` on
  the calendar ones) and the 3 long-running services: `fixtures-live`, the Telegram bot and the owner dashboard.
  Also `install.sh`, logrotate, and the switch runbook `deploy/README.md`.
- **The poller's and the bot's logs** pass through `Scripts/ops/redacted_log.py`, which takes out `apiKey=` values
  and bot tokens.
- **The owner dashboard** gained `--host`. On the server it listens on the Tailscale address only.
- **Found:** `requirements.txt` lacked 35 packages the Mac runs, among them fastapi, stripe and lightgbm. A server
  built from it would not have started the website. It now pins the Mac venv's exact set, with a test.
- **Checks:** 25 new tests; full suite 3,502 passed, 4 skipped; golden check "no changes across 54 fixtures".

*Task 1 done (6 Dec; backend):*
- **The fix.** The 36 old scripts build their paths from the repo root (`ROOT = Path(__file__).resolve().parents[N]`)
  instead of `/Users/sanduandrei/Desktop/Betting_RAG`. Two tests check this. One reads the 54 old and new path
  expressions with `ast`, never importing the scripts, and finds each points to the same place in the repo. Three
  non-Python files still name the folder: two old `.txt` notes and the Mac-only `bet_tracker.plist.template`.
- **The real check** is the next `legacy_model_refresh` on the Mac after the merge.
- **What reads the legacy step's output, live:**
  - **The referee profiles.** The step rebuilds `Index/referee_profiles.json` (`--build-referees`). The stats
    model's referee modifier (`rag_cli_v2.get_referee_modifier`) reads it in every Match Read. Cards picks are priced
    from Pinnacle (A5.4), so a stale file moves the stats model's cards figure, not a cards pick.
  - **The Output files.** The step's features in `Output/` feed the `platform_feature_snapshots` stage in
    `platform.db`.
  - ~~**Not live:** the document store the step loads (`Index/documents.sqlite3`), because `DOCUMENT_STORE=chroma`.~~
    **Corrected 6 Dec (below):** it is live. The Match Reads read team profiles from it.

  A failed legacy step no longer closes the board (D140), so it does not block the switch.
- ~~**Found: Chroma is read live.** The Match Reads worker reads team profiles from `Index/chroma`
  (`DOCUMENT_STORE=chroma`): 18 to 43 `chroma_get` calls per read in the 5 Dec logs.~~ **Wrong; corrected 6 Dec
  (below).**

*Task 2 done (6 Dec; backend):*
- **`Index/runner-host`** names the one machine that runs the jobs (`services/runner_guard.py`). On any other machine
  these stop with one line, "not the runner: <host>", and exit 0 before any API call, write or alert:
  - the 6 CLI jobs: `refresh-season`, `match-read-cycle`, `measurement-cycle`, `sync-schedule`, `fixtures-live` and
    `bet-tracker`;
  - `odds_archive --execute`, `true_close`, `bookmaker_coverage` and `scorecard --notify`.
- **No marker** keeps today's behaviour. **An empty or unreadable marker** stops the jobs.
- **Names.** A Mac goes by its LocalHostName (`sandus-macbook-pro-2`), because its network name is a DHCP address
  ("192…"). The server goes by `hostname -s`. `python -m Scripts.data_platform.services.runner_guard` says whether
  this machine runs the jobs.
- **The runbook** writes the markers at the switch and on the way back, and every `rsync` leaves them out.
- **Not guarded:** the Telegram bot (cyber's code). Telegram refuses a second reader on the same token, and the
  runbook stops it by hand.
- **Tests** never read the real marker (`SPIX_RUNNER_HOST_FILE` in conftest). 16 tests; suite 3,520 passed; golden
  check unchanged.

*Task 4 done (6 Dec; backend):*
- **The nightly copy:** `Scripts/ops/platform_backup.py`, run by `spix-backup.timer` at 04:30 Bucharest time.
  - It copies `platform.db` with SQLite's backup API inside the data gate. It takes a reader's gate, so the board
    keeps working.
  - The copy goes through a `.partial` name and must pass `quick_check`. The newest two are kept in `Index/backups/`.
  - It stands down while the refresh holds the gate.
  - It refuses, with an alert to the owner's chat, when the copy would leave under 15 GB free or fails its check.
- **The Mac's copy:** `Scripts/ops/dev_copy.py --from ubuntu@<server>`.
  - It clones the current file (APFS, no extra space) and lets rsync send only the changed blocks.
  - It checks the copy, then renames it into place in one step inside the writer's gate. A reader with the old file
    open keeps it, and a failed copy never replaces the good one.
  - It refuses while a `platform.db-journal` sits beside the file.
- **The runbook** gained section 6 and the tenth timer, and leaves `backups/` out of the copy back to the Mac.
- **Checks:** 8 new tests; suite 3,528 passed; golden check unchanged.

*Task 10 done (6 Dec; backend):*
- **The Action.** A push to `production` runs `.github/workflows/deploy.yml`, which joins the tailnet with an
  ephemeral `tag:ci` key and connects to the server as `spix`. The branch moves only on the owner's OK.
- **The key.** In `authorized_keys` it can only run `deploy/deploy.sh` (`restrict,command=`; written by
  `install.sh --deploy-key`).
- **`deploy.sh`:**
  - waits up to 90 minutes while the refresh runs or its gate marker is there;
  - fast-forwards to `origin/production`, never merging or resetting;
  - installs `requirements.txt` only when its hash changed;
  - runs `systemctl try-restart` on the website, poller, bot and dashboard, so nothing starts before the switch;
  - checks the website answers and prints the commit;
  - warns when unit files changed.
- **sudo:** `spix` may run only that one `try-restart` line (`/etc/sudoers.d/spix-deploy`, checked with `visudo`).
- **Secrets for the owner to add:** `TAILSCALE_AUTHKEY`, `DEPLOY_SSH_KEY`, `DEPLOY_KNOWN_HOSTS` and `DEPLOY_HOST`.
  Steps are in `deploy/README.md` section 7.
- **Checks:** 9 new tests, 6 of them running `deploy.sh` on a scratch clone with stubbed `systemctl`, `sudo` and
  `uv`. Suite 3,537 passed; golden check unchanged.
- **Pinned (6 Dec, orchestrator's suggestion):** the workflow uses `tailscale/github-action` at commit `6cae46e`
  (v3.3.0, where the `v3` tag pointed that day). A moved tag can no longer change what runs with the deploy key.

*Fix found on the real server (6 Dec, orchestrator; backend fix):*
- **What happened.** The first run of `install.sh` stopped at the uv step with "failed to open file
  /home/ubuntu/uv.toml: Permission denied".
- **Why.** The commands run as `spix` kept the caller's folder (`/home/ubuntu`, closed to `spix`), and uv looks for
  `uv.toml` there. Run from `/`, the same script passed.
- **The fix.** `install.sh` now starts with `cd /`, and a test checks that it comes before the first uv call as `spix`.
- **Also recorded.** The server is VPS-3 in the UK (OVH had no EU Linux stock), not the EU. Its short name for the
  runner-host marker is `vps-f4ce9903`.
- **Follow-up (orchestrator's catch).** With `cd /` first, a relative `--deploy-key some.pub` would no longer be
  found. `install.sh` now reads its options first, refuses a missing key file, and turns the key's path into a full
  path before it moves to `/`.
- **Second gap found on the server (6 Dec, orchestrator).** Plain Ubuntu 24.04 has no `libgomp1`, so
  `import lightgbm` failed ("libgomp.so.1: cannot open shared object file"). The orchestrator installed it by hand;
  `install.sh` now installs it, and a test checks the package line.

*Correction: Chroma is not read live (6 Dec; backend, on the orchestrator's evidence):*
- **What was wrong.** The 6 Dec "Chroma is read live" finding read the log label `chroma_get` as Chroma.
  `timed_call` keeps that label whatever the store. The live switch is `DOCUMENT_STORE=sqlite` (`snapshot()`, value
  only), so `team_resolution.get_collection_handle()` returns the SQLite store, `Index/documents.sqlite3`.
- **The check.** Review-only Match Reads (`persist=False`, briefing stubbed, inside `data_access()`) for the 3 Premier
  League matches of 6 Dec, under the live switches:
  - with `chromadb` blocked from importing: 3 reads, 48 document-store reads, `chromadb` never loaded;
  - with Chroma allowed: the same 5 selections, the same 48 document-store reads, and no Chroma client or
    collection call at all.
- **Every server entry point** imports with Chroma blocked: the website, the data-platform CLI (all jobs), the
  poller's match-read cycle, the scorecard, the true close, the odds archive, bookmaker coverage, the nightly copy,
  the owner dashboard and the Telegram bot. No live code calls `rag_cli_v2`'s own Chroma readers. Those serve
  the Discord bot, Streamlit and the old CLI, which do not move.
- **Not evidence.** Chroma's unchanged access time (9 Nov) proves nothing on this Mac: a test file's access time did
  not move on reads.
- **What changes.**
  - Chroma (19 GB) stays on the Mac, as the plan first said. The seed is about 21 GB, not 40 GB.
  - `documents.sqlite3` is read live and travels with `Index/`.
  - The legacy step's document-store load matters: a failed load leaves the Match Reads on yesterday's team profiles.
  - The runbook (section 2) and the plan are corrected.

*Fix: the Mac's rsync (6 Dec; found by the orchestrator during the seed):*
- **What happened.** macOS ships rsync 2.6.9 (protocol 29), which has no `--info`. The runbook's
  `--info=progress2` and `dev_copy.py`'s copy both stopped with "unknown option". The orchestrator ran the seed
  without it.
- **The fix.**
  - The runbook's single big files show `--progress`, and its folders print `--stats` at the end. Both exist in 2.6.9.
  - `dev_copy.py` takes its options from `RSYNC_OPTIONS` (`-a --inplace --no-whole-file --progress`).
- **Tests.**
  - One runs the Mac's own `/usr/bin/rsync` with those options.
  - One checks that no `rsync` line in the runbook uses `--info` or `--append-verify`.

*Fix: the server's test run (6 Dec; found by the orchestrator at 838da29):* the golden check was unchanged; the suite
had 13 failures and 10 errors, from two causes.
- **Linux-only packages.** uv resolved 132 packages on the server against the Mac's 130:
  - `greenlet` comes with SQLAlchemy on x86_64 only;
  - `watchdog` comes with streamlit on everything but macOS.

  Both are now pinned in `requirements.txt` with their markers, at the server's versions (3.5.6 and 6.0.0).
  - uv 0.8.0 resolving `requirements.txt` for x86_64 Linux and Python 3.13 gives exactly the 132 pins.
  - The requirements test reads markers.
  - A new test fails when a package needs a dependency on Linux that is not pinned.
- **The research archive.** `Research/` never goes to the server, so 10 Phase 4 test modules failed there on missing
  archive files. A shared helper (`Scripts/tests/research_archive.require`) now skips each module where its archive
  folders are absent.
  - On the Mac they run: 211 passed.
  - With `Research/` hidden, all 10 skip with no errors.
  - Runbook section 3.1 says so.

*Fix: a Mac path in the server's `.env` (6 Dec; found by the orchestrator in the website check):*
- **What happened.** `/api/health/platform` answered 500, "unable to open database file". The copied `.env`'s
  `DATABASE_URL` holds the Mac's `/Users/` path. The owner points it at `sqlite:////srv/spix/Index/platform.db`.
- **Runbook.**
  - Step 1.5 adds the one-line `sed` after the copy.
  - Step 1.6 runs `python -m Scripts.ops.env_paths_check`, which names any `.env` key whose value holds `/Users/`.
    It prints the key and the kind of value (SQLite URL, URL or path), never the value. It has 3 tests, one of which
    checks no value reaches the output.
- **No Mac fallback in the code.** With `DATABASE_URL` unset, `data_platform/config.py` uses the repo's own
  `Index/platform.db`. No other non-test code holds a `/Users/` path (task 1).

*Fix: the owner dashboard refused its Tailscale name (7 Dec, after the switch; found by the orchestrator):*
- **What happened.** `http://spix-server:8300/` answered 403, while `http://100.71.152.16:8300/` answered 200. To keep
  out DNS rebinding, the dashboard answers only to names it knows. It knew the machine's own name, `vps-f4ce9903`,
  but the server's Tailscale name, `spix-server`, is a different name.
- **Fix.** At start, the dashboard asks Tailscale once for this machine's name (`tailscale status --json`, the first
  part of `Self.DNSName`) and accepts it too, along with `spix-server.<tailnet>.ts.net`. Every other name is still
  refused.
  - If Tailscale is missing, slow (over 5 s) or answers something unreadable, only the machine's own name counts, as
    before.
  - On the Mac (loopback bind) it does not ask Tailscale at all.
  - 3 new tests (10 cases).

*Fix: a rerun of `install.sh` reopened public SSH (7 Dec; found by the orchestrator on the live server):*
- **What happened.** For push-to-deploy, the owner ran `install.sh --deploy-key …`. Its firewall step added
  `ufw allow 22/tcp` back (IPv4 and IPv6, every interface), although public SSH had been closed on 6 Dec. The
  orchestrator closed it again by hand (`ufw delete allow 22/tcp`). The deploy key itself was installed correctly.
- **Fix in the firewall step (now `firewall()`).** Public SSH is opened only while Tailscale's SSH rule does not
  exist yet: a first install, or the first run after Tailscale comes up. After that, a rerun never adds it back,
  whether or not Tailscale is up at that moment. `--close-public-ssh` closes it as before. The summary line now reads
  the actual rules, so it says "closed" when it is.
- **`--deploy-key` alone** now adds the key line and the deploy's sudo rule, then stops. It installs no packages and
  leaves the firewall, the venv and the units alone.
- **Runbook.** Steps 1.4 and 7.2 say so, and 7.2 adds a `ufw status` check.
- **Tests.** 3 new tests. They run the real firewall step against a stand-in `ufw`, and the rerun test failed on the
  old step, as on the server.

*Fix: a release went red on a healthy site behind the preview password (7 Dec; found by the orchestrator):*
- **What happened.** The first real push-to-deploy release (11e0067, 21:57) updated the code and restarted the four
  services correctly. Then `deploy.sh` checked the website with `curl -f`. With the preview password on (D147),
  every page answers 401, and `curl -f` counts that as a failure. After 30 tries the run ended "The website did not
  answer after the restart", and the Action went red. The site was healthy: no errors in its log.
- **Fix.** The check now reads the status code and counts any answer from 100 to 499 as up. It prints, for example,
  "The website answers (HTTP 401)." Still a failure:
  - no answer at all;
  - a server error (500 and up).

  The failure message gives the last code. The gate stays as it is: no route is opened to get past it.
- **Tests.** 6 new cases, run through `deploy.sh` with a stand-in curl that acts like `--fail`. 401 and 404 failed on
  the old check, as on the server.

**D116 — Research Area charts keep their numbers and goal dots inside the card (17 Nov; frontend, owner).** On
Olise's page (Bundesliga 2026/27), the shots chart's 6-shot, 3-goal match v Union Berlin drew its goal dots up into
the legend: the plot was a fixed 170 px with no room above the tallest column. A new `columnHeadroom()`
(`research/insight.js`) works out how far the tallest column's number and goal dots (at most 4) reach past the top,
and the plot reserves that much above itself. The minutes chart had the same fault: its "90"s pressed against the
card's heading. It now reserves room too. Research files at `research-20261117b`. 18 JS test files pass. Checked on
8100 on Olise's page at 1440 and 390: the highest dot now sits 16 px below the legend.

**D117 — "Home and away" draws thin connectors again (17 Nov; frontend).** Found while photographing the charts for
the owner's colour question. The bar joining each home and away dot had the class `link`, and the text-button rule
`.link` (added in D107 task 6, `min-height:44px`) also matched it, so every connector drew as a 44 px grey block
hanging below its row, in both themes. It is now `dumb-link`, a 4 px line again. Research files at
`research-20261117c`. 18 JS test files pass; checked on 8100 on Bayern's page (Bundesliga 2026/27).

**D118 — Team charts go up and down, the team in Spix cobalt (17 Nov; frontend, owner).** The owner found that no
second colour made it clear which bars were the team's and which the opponent's
(https://claude.ai/artifact/25XuS9dJ8Rp46ioRUxbnP6 tried six). From five sketches
(https://claude.ai/artifact/TVG6D6aRYHr3ABVWUWR1AQ) the owner chose "Up and down", with the team in the signature
blue. On a team page, "Cards by match" (also Goals and Corners) and "Chances by match" now draw the team's bars above a
centre line in cobalt `#0246A4` (new token `--chart-team`, the same in both themes) and the opponents' below it in grey,
with "↑ <team>" and "↓ Opponents" written on the chart. One function, `upDown()` in `research/insight.js`, draws
both. Labels read "v STU" / "at SCH" (on phones "v" or "at" takes its own line). A split column cannot carry the
dashed betting line, so each match's total now sits under its label, marked in lime when over the line (3.5 cards,
2.5 goals, 9.5 corners). In the dark theme cobalt bars measure 1.97:1 against the card (under the 3:1 usually asked of
chart marks); the owner asked for cobalt, and the "↑ team" label uses the readable light cobalt. `style.css` at
`charts-20261117a`, research files at `research-20261117f`. 18 JS test files pass; checked on 8100 on Bayern's page
at 1100 and 390, light and dark, no errors.

**Renumbered (17 Nov; frontend).** The frontend's chart entries first went out as D115–D117, but D115 on main was
already the backend's server-move plan. They are now D116 (chart headroom), D117 (home and away connectors) and D118
(up and down); commits 8b3a177, 0e08a09 and e008bb3 still carry the old numbers in their messages. Research files at
`research-20261117f` (comments only changed).

**D119 — Team bars in light cobalt in the dark theme (17 Nov; frontend, owner).** In the dark theme the up-and-down
team bars (D118) measured 1.97:1 against the card, under the usual 3:1 for chart marks. Owner: in the dark theme only,
`--chart-team` is the light cobalt `#88B4F2`, the colour of the "↑ team" label (8.03:1 on the card); the light theme
keeps Spix cobalt `#0246A4`. `style.css` at `charts-20261117b`; the research files are unchanged
(`research-20261117f`). 18 JS test files pass; checked on 8100 on Bayern's page at 1100 and 390, light and dark.

**D121 — A played match from the last 10, opened from the glance squares (17 Nov; frontend, owner).** The owner asked
to point at a square in "Last 10 at a glance" and see which match it is, then open that match's numbers and what Spix
said before it. From the renders (https://claude.ai/artifact/U5LRo9EBaPtGFjR2tTeeGf) the owner chose the hover card
leading to a full report page (panel B not chosen). Plan: `docs/superpowers/plans/2026-11-17-match-report.md`.
- Task 1 (done): the report, `research/played.js`, at `#research/played/teams/<id>/<scope>/<fixture_id>/<market>`, drawn
  in the match view with no rail. The head; the last 10 to move between (a dot where a read was kept); Cards, Goals,
  Corners; the lead against the glance's first row ("9 corners, one short of 10"); "The match in numbers" (both
  teams, bars scaled to the larger, the team's usual over its last 10); earlier and later matches. "What Spix said
  before kickoff" reads the backend's D122 field `spix_before_kickoff`: absent, the section is left out; null, it says
  no read was kept; else each pick with its chance and the backend's outcome (the site never grades a pick). Only 3 of
  Como's last 10 kept a read (24 Oct, 1 and 8 Nov).
- Research files at `research-20261117g`. 19 JS test files pass (new: `test_research_played_web.js`, Como's real last
  10). Checked on 8100 at 1280 and 390, light and dark, with D122's field filled in the browser from the kept picks
  of 1 and 8 Nov until the backend lands it.
- Task 2 (done): the team page's glance squares are buttons (same 14px squares, a taller hit area). Pointing at one,
  or focusing it from the keyboard, shows a card: when and where, the score, the market's figure split by side, and
  "Spix before kickoff: 5 of 5 picks came in" (or "no read kept"); the match is ringed in every row. A click opens the
  report where the screen can hover; on a touch screen it opens a sheet with earlier and later matches and "Open the
  match". The report opens from the profile already loaded, with no second fetch. Research files at
  `research-20261117h`. 19 JS test files pass; checked on 8100 with a real mouse at 1280 and taps at 390, light and
  dark.
- Task 3 (done): checked against D122's real field after main's merge (ab065ba), no stub: Como v Sassuolo "4 of 5
  picks came in, 1 stake back" (Sassuolo +2 at 2–0), Como v Venezia 5 of 5, Inter v Como none of 3, Bayern v Leipzig 2
  of 5, Mainz v Bayern 3 of 3; Bayern's strip holds its 9 league matches. Per the orchestrator, a pick with no outcome
  reads "Not graded" (after extra time, or corners unknown), and a missing key leaves the section out. A push's icon is
  now neutral grey, not the red of a loss. Research files at `research-20261117i`; 19 JS test files and the 125
  research Python tests pass. Needs the website restart that also brings in D122.

**D122 — A team's match log shows what Spix said before kickoff, graded (17 Nov; backend, frontend asked through the
orchestrator).** Each row of `match_log` in `GET /api/research/teams/{id}` now carries `spix_before_kickoff`:
- `null` when no read was kept for that match, otherwise `{"read_at", "most_likely": [...], "value": [...]}`. Each
  pick is `{"label", "market", "side", "line", "chance", "outcome"}`, up to 3 Most likely and 2 Value.
- The lists are the board's before-kickoff record (D70): the read a visitor could see a second before kickoff,
  through the board's own `_before_kickoff`.
- `outcome` is won, lost, push, half_won, half_lost, or null while it waits. Grading is the home page reel's
  (`home_wins.grade`, D99): `settlement.asian_outcome`, so quarter lines settle in halves, on full time only. A
  match after extra time stays null, and so does a corners pick when a team's corners are unknown. The log's
  filled-in zeros are never read as a count.
- The key is left out when the board's switch `SPIX_BEFORE_KICKOFF` is off, and while the refresh holds the gate
  for a match not yet remembered. A missing key means "not available now", never "no read".
- The lookup is read-only, runs inside `read_gate()`, and needs no migration. A started match's answer never
  changes, so the website reads each match once and remembers it (up to 5,000 matches, cleared at restart).
  - First view of a team: about 0.6 s, or 1.7 s in a fresh process. Later views: 0.01 s.
  - The rest of the profile still reads without the gate, as before D122; gating it would turn team pages into
    503s during the refresh, which is the frontend's and the owner's call.
- Players and referees: not done. Their logs would need the same lookup and a player's side of each match; ask if
  wanted.
- Checked on real data (gated, read-only): Como shows reads for 3 of its last 10.
  - Sassuolo 24 Oct (3 Most likely won; Value "Sassuolo +2" push at 2–0).
  - Venezia 1 Nov (3 Most likely and 2 Value, all won).
  - Inter 8 Nov (3 Most likely, all lost).
- 2 new tests (the service with a stand-in lookup; the route with a real saved read, remembered after the first
  view). Suite 3,235 passed plus the 3 known worktree errors; golden check unchanged. Needs a website restart.

**D124 — The board's cards name the referee (17 Nov; backend, frontend D123 asked through the orchestrator).** Each
card in `GET /api/match-reads/{league}/{date}` now carries `fixture.referee`:
- `{"name", "referee_key"}`: the Research Area's own lookup (`refs_for`), so the key opens the same referee page;
- `null` when the database knows the match and no referee is named yet;
- left out when it can't be told: the match isn't in the database, the refresh is writing (the read never waits,
  `read_gate()`), or the read fails. The frontend then keeps its current line.
- Only `cards`; the `before_kickoff` entries don't carry it.
- One short read, two queries (`ResearchRepository.referees_by_event`, `alias_rows`): 18 ms for 30 matches on real
  data. On 8 Nov all 30 matches were named (e.g. Davide Massa, `d-massa-a01d3aa4`); on 20 Nov none is named yet.
- Read-only, no pick changes, no migration. 1 new test; suite 3,238 passed plus the 3 known worktree errors; golden
  check unchanged. Needs a website restart.

**D127 — The website gzips its responses (18 Nov; backend, owner asked through the orchestrator).** Nothing was
compressed, and the owner opens the site through a VS Code dev tunnel, which is slow on busy days. `api.py` now adds
Starlette's `GZipMiddleware` (minimum 1 KB, its default level 9): a response of 1 KB or more is gzipped when the browser
asks for it (`Accept-Encoding: gzip`), and sent plain otherwise.
- Sizes on real data, Sat 21 Nov: the EPL board 198,069 → 23,570 bytes; all 13 boards and the schedule 1,405,977 →
  172,258; `app.js` 169,468 → 47,800; `style.css` 78,927 → 15,746; the app shell 42,376 → 13,043. Packing costs at
  most 5 ms a request (the Championship board, the largest); warm board answers took 0.25–0.30 s either way.
- Left alone: answers under 1 KB (an empty board), the live event stream `/api/live/stream` (`text/event-stream`,
  which Starlette 0.52 never packs, so no event is held back; a test pins it), and request bodies (the Stripe webhooks
  read theirs as before). Static files keep their ETag, Last-Modified and 304s; the app shell keeps
  `Cache-Control: no-cache`. PNG and woff2 files are packed too, for little gain; browsers keep them by ETag.
- The 90 s board refresh, checked in headless Chrome on 8200 with the real 21 Nov board: 13 board requests after
  picking the day and 13 again at the 90 s poll, all 200 (9 gzipped, the 4 empty boards plain), 50 cards before and
  after, no script errors.
- The security headers are untouched (the cyber branch's layer). No migration, no `.env` line. 3 new tests; suite
  3,241 passed plus the 3 known worktree errors; golden check unchanged. Needs a website restart.

**D128 — Spix builds bets instead of chasing an edge: the bet-building assistant (24 Nov; backend, owner).** On 18
Nov the owner asked how Spix could choose and build good bets without a model that beats the market. The answer was a
plan with two simulations (https://claude.ai/artifact/4ij8vSVmfHEpMPsZX32VN5):
- 200 bettors over 11 seasons (2012/13 to 2022/23) at real typical prices. Aimed at about 1 in 3, the builder gives
  back 96.2 of every 100 and brings a win in 84% of months. A casual four-leg slip gives back 86.1, with a win in 27%
  of months. At the same chance, the builder gives back 4.0 more than stacked Most likely picks.
- 10,000 business futures. The assistant came first in 70% of them, at about €1,447 a month by Jan 2029.

A companion page tested 12 marketing campaigns (https://claude.ai/artifact/BbNCoKwVMwx3zSNTgYvM7b). Its six choices
are still open.

On 24 Nov the owner chose all six recommendations:
1. "The bet-building assistant. Ready-made slips appear only as a starting point to edit."
2. "About 1 in 3" as the builder's starting size.
3. "A leg on every match I picked": "Off by default, one tap to turn on. The cheapest slip first."
4. "Park game-read phase 3 onwards. The bench stays as the yardstick."
5. The €5,000-a-month goal: "Set the date after 8 weekends with real members."
6. Most likely with cost in mind: "Test it on the owner dashboard first, then decide on a stage week."

**No published pick changes.** The design is `docs/superpowers/specs/2026-11-24-bet-building-assistant-design.md`,
waiting for the owner's approval before any code. It has eight parts:
- each option's cost (what the bookmaker keeps), stored and never shown;
- a score grid corrected for draws and "both teams score", fitted on 2019–2022 only;
- the slip builder;
- `POST /api/slip/build` behind `SPIX_SLIP_BUILDER` (off);
- a weekly check on history before 2023;
- the screens;
- the share card and Monday recap;
- Most likely with cost.

Only the last part changes picks. It gets its own stage week, not before Tue 8 Dec, and only on the owner's yes.

The simulation scripts sat in the session's scratch folder, which macOS cleared on 23 Nov. They are rebuilt as
`Scripts/ops/slip_builder_study.py` under the plan.

**D129 — Best bets on the match cards: the fairest bets in each payout range, behind `SPIX_BEST_BETS` (24 Nov;
backend, owner).** Built behind the switch, which is off; no published pick changes until the owner flips it.

**The problem.** Each market's suggestion is the likeliest option at 1.30 or more (D52), so every pick slides to the
price floor:
- the board card's pick averaged 1.34 and was under 1.45 on 97% of matches;
- corners were a third of all picks;
- from 5 Sep to 8 Nov the board card's pick said 72.2%, landed 69.3% and gave back −7.5 per 100 staked.

The owner asked for the best available bets per match, to take as singles or to use in a parlay. The card keeps its
design ("we are not changing the design of the match card itself. we are changing whats inside it"). The mockup on
the real 24 Nov boards: https://claude.ai/artifact/E8jykPRRawU697SsfPKU4Y.

**The rule.** Design: `docs/superpowers/specs/2026-11-24-best-bets-rule-design.md`.
- Options priced 1.30–1.99 where the bookmaker keeps at most 6 of every 100 staked.
- Three bets from three markets that can all win together: the fairest under 1.60, the fairest from 1.60, then the
  next fairest. Listed fairest first.
- Each market marks its bet among the three, or its own fairest.

**The switch.** `SPIX_BEST_BETS` is `likeliest` (the default) or `fairest`, and an unknown value reads as
`likeliest`. The rule follows the switch recorded in the read, so older reads stay `likeliest`, and cards already
shown, the before-kickoff record and the wins reel keep the bets they showed.

**Backtest.** 4–22 Nov, 128 matches, cards as shown at kickoff:
- Likeliest: price 1.40, landed 71.4% against 69.0% said, −0.2 per 100 (±6.4).
- Fairest: price 1.54, landed 64.8% against 63.5% said, −1.3 (±7.5).
- Board card bet: 1.34 → 1.45 in price, −6.2 → −5.4 per 100 (±11–12).
- Board cards led by corners: 52 → 1.
- The bookmaker keeps 3.5 of every 100 against 3.8, and 2.6 against 3.4 on the board card.

So chances stay honest and the money is the same within noise. The gain is payout and variety, not money saved.

**What was built.** In `recommendations.py`:
- `keeps`, `fair_options`, `best_bets` and `fairest_suggestion`;
- `rule`, which reads the switch the read recorded (`context.engine_switches`): no key, or an unknown value, is
  `likeliest`;
- `block()` takes the fairest path only for a read recorded as `fairest`. The block's format is unchanged
  (`recommendations.v1`, no key added).

The owner dashboard, the pick evidence, the before-kickoff record and the wins reel all build from the same
`block()`, so they follow each read's rule.

One difference from today's rule: the three are checked on one common scoreline. Today's `most_likely` checks pairs
only, and three bets can pass every pair yet never win together (over 2.5, not both teams to score, a draw).
`most_likely` is left as it is.

**Checks.**
- 14 new tests (12 in `test_recommendations.py`, 1 in `test_engine_switches.py`, 1 updated in
  `test_market_service.py`, which proves each read records the switch).
- Suite: 3,253 passed, plus the 3 known worktree errors (`test_phase4_baseline_freeze`).
- 22 JS test files pass.
- Golden check: no changes across 54 fixtures.
- Run in memory on the stored 24 Nov Champions League reads, recorded as `fairest`, the latest reads give the
  mockup's bets: Real Madrid Under 5.5 goals 1.40, Real Madrid −2.5 1.86, Over 8.5 corners 1.34.
- No migration and no `.env` line.
- The website needs a restart after the merge to load the code. Until then it ignores the recorded value and shows
  `likeliest`, which fails safe.
- Flipping the switch later needs no restart: the match-read worker loads `.env` on each run and records the value
  on new reads.

**Against D128.** This is D128's item 8 ("Most likely with cost in mind") in a new form: the fairest bet per payout
range, where D128 put the cheaper of two picks within 2 points of chance first. D128 has it tested on the owner
dashboard first, with a stage week not before Tue 8 Dec. The backtest above is a first test on real cards. Whether it
replaces the dashboard test, or the dashboard check runs first, is the owner's call, as is the stage week. No `.env`
line until then.

## Findings that shape later steps

- **The OpenAI account is out of credit; Match Read briefings have used the fixed wording since 5 Nov 18:04.** A
  GPT-5.6 call on 9 Nov (for the pick-notes mockup) failed with 429 `insufficient_quota`, code
  `credit_balance_exhausted`. Counted through the gated, read-only reader (`game_script_json` →
  `briefing.source`): the last GPT briefing was written at 18:04 on 5 Nov. Since then every read, 643 of them over
  6–8 Nov, carries `deterministic_fallback`. Before that, GPT and the fallback were mixed (85 GPT to 306 fallback on
  4 Nov). Picks are untouched, because the briefing only words the read and the fallback works as designed. Other
  OpenAI callers were not checked: the Chroma embeddings (`data_platform/kb/chroma_adapter.py`, `vectors/chroma.py`),
  the legacy engine and the Discord bot (`SPIX_PICK_NOTES` is off). Topping up is the owner's call. The
  pick-notes mockup's notes were written by Claude in session from the same facts, instructions and checks
  (artifact C732K7mQTdXUxUFQ44wUez, 9 Nov).
  *Topped up 10 Nov (owner, orchestrator):* the owner said OpenAI has credit again, before the Research Assistant
  (D94) went live. Whether briefings carry GPT wording again is checked in the next reads.
  *Chroma, checked 9 Nov (orchestrator):* the daily refresh's best-effort `chroma_embed` stage has ended in WARN
  (exit 1, 15–20 s) on each of the last four runs, after OK on the two before. The refresh's stderr log holds 738
  `insufficient_quota` lines, so Chroma has had no new documents since about 5 Nov. Nothing running reads Chroma:
  the website and the Match Read worker use `Index/documents.sqlite3` (`DOCUMENT_STORE=sqlite`), the website holds
  no Chroma file open, and the Discord bot, `rag_cli_v2` and Streamlit are neither scheduled nor running.
- **Stage 4 passes its safety check at the 9 Nov scorecard.** The scheduled run started at 08:12 local, waited for
  the day's refresh (started 13:15), and wrote `Research/scorecards/2026-11-09/` at 14:10. Stage 4's picks (anchor
  `full`, selection `market_value`, kickoffs 3–8 Nov): 72 selections, all graded (35 hit, 30 miss, 6 push, 1 half
  miss). Spix said 51.0% and won 53.4% (win minus said +2.4 pts, −9.9 to +14.7). Log-loss gap against the market
  −0.001 (−0.010 to +0.006), as an anchored price should be. Price CLV +2.0% (+0.1 to +3.8); fair CLV −1.6% (−3.3
  to +0.1); value at Pinnacle's true close −0.9% (−3.2 to +1.4) on 66 picks, the best of any stage so far (all
  picks −2.4%). Return +2.5% (−22.6 to +28.9) on 72 units. No sign of a fault, which is all a week can show (D26);
  whether the 2% value is real needs many more weeks. Over all 3,135 published picks since the week of 5 Oct, mostly
  from earlier stages, Spix said 74.8% and won 65.5% (−9.2 pts, −12.2 to −6.4); stage 4's own picks no longer show
  that overconfidence. So the cards switch (A5.4) keeps its Tue 10 Nov slot (D58). The owner dashboard's 64 Value
  picks were its update of 03:28 on 8 Nov; Sunday's later picks bring stage 4 to 72 (counted through the
  dashboard's gated, read-only reader after the refresh, 9 Nov).

- **No club matches from 9 to 19 Nov: the cards stage is first judged on Mon 23 Nov (9 Nov).** The stored fixture
  list (`fixtures`, read inside the gate) has 43 matches on 8 Nov, then none until Fri 20 Nov (3), Sat 21 (46) and
  Sun 22 (34): the international break. If `SPIX_CARDS_REFERENCE=pinnacle` goes live on Tue 10 Nov as planned, its
  first picks come from reads for 20–22 Nov once cards prices appear (usually 1–2 days before kickoff), the Mon 16 Nov
  scorecard has no new matches, and the first cards results reach the Mon 23 Nov scorecard. A change in the Tue
  17 Nov slot would share cards' first weekend and could not be told apart from it, so the next stage moves to Tue
  24 Nov at the earliest (owner to confirm). The A5.4 gate (4+ live matchweeks) gives its first verdict mid-December
  rather than early December.
  *Owner, 9 Nov:* cards still go on Tue 10 Nov as planned (the quiet week is used to check the switch is picked up),
  and the next stage is Tue 24 Nov at the earliest.
  *Live 9 Nov at 18:51 (orchestrator):* the owner added `SPIX_CARDS_REFERENCE=pinnacle` and `SPIX_PICK_EVIDENCE=on`
  to `.env` (saved 18:48) a day ahead of the slot, and the frontend restarted the website at the owner's request
  (pid 98972, health 200). `engine_switches.snapshot()` shows cards `pinnacle` and every other switch as before;
  nothing is listed as ignored. No club match is played before 20 Nov, so no published pick changes earlier than
  planned and the Mon 23 Nov scorecard still judges cards first. The newest Match Read is from 8 Nov 20:03 and records cards `off`.
  The check that new reads record `pinnacle` waits for the first 20–22 Nov reads; checks 4–7 (Pinnacle as the only
  book, price confirmation, about one cards pick per four matches, Value without cards) follow around 18–20 Nov.

- **Checks from a worktree (3 Nov, corrected).** Three pinned `golden_snapshots check` runs from the backend folder
  and a scratch copy (about 19:45–20:05 local) reported about 7,000 changed values per fixture, the same before and
  after the D56 change. They did not reproduce: the orchestrator's pinned runs in a linked scratch worktree, and the
  same command rerun in the backend folder at 20:37, print "no changes across 54 fixtures". So a worktree is not the
  cause. No shared input changed in between (`Index/ml_models` dates from 4 Sep, `.env` from 03:16), and the cause is
  not established. If it shows again, save the output with the time and run `pgrep -fl python` at that moment. Three `test_phase4_baseline_freeze.py` tests
  error in any worktree (the file passes 7/7 from main): the replay refuses `Index/` files whose real path is the main
  folder's. `engine_switches.snapshot()` returns the defaults in a bare process until `.env` is loaded with
  `load_dotenv(Path('.env').resolve())`; after that it matches production.

- **Stage 4 is live, and on its first matchday most matches have no pick, as the replay said (3 Nov).** The owner set
  `SPIX_MARKET_ANCHOR=full` and `SPIX_SELECTION_POLICY=market_value` in `.env` (saved 03:16 local); `engine_switches`
  reads `full`, `market_value`, bookmaker set `all`. The first read under them was 01:26:37 UTC. The website, running
  since 29 Oct, was restarted at 13:07 local (owner's request), as the go-live note asks. Of the 18 fixtures of 3 Nov (8 UCL, 10
  Championship), 5 have a pick and 7 picks in all; one of the 5 (Galatasaray v Stuttgart, 2 picks) is still a stage 3 read
  of 01:14 UTC. The days before had a pick on nearly every match (31 Oct: 46 of 50 fixtures, 124 picks; 1 Nov: 32 of 32,
  81). Most results are no-bets because no price clears the 2% value threshold against the market's fair price (totals
  15, spreads 15, 1X2 16, BTTS 12). 17 picks reached price confirmation: 5 confirmed, 7 not carried (all Betfair, mostly
  BTTS: OddsPapi has no Betfair history, D43), 3 price gone, 2 suspended. In line with the 24 and 28 Oct replays (225
  picks in 19 days at 2%, 58 after confirmation at 60 minutes). The surfaces still show only these picks; the Most likely
  list (D50, recommendation layer) is what gives every match options. Open: when the best price is Betfair's, selection
  could fall back to the best carried bookmaker that still clears 2% (not built; owner to decide).

- **Power is now the measurement yardstick, and the 2 Nov checks support stage 4 on Tue 3 Nov (2 Nov).**
  `reference_price.MEASUREMENT_METHOD` is `"power"`; the scorecard recomputes older rows from their stored prices. Stage 3
  on power: 447 of 701 settled, won 63.3%, Spix said 76.2%, market said 67.3%, log-loss gap +0.063, return -7.8%. The
  official cohort: 174 of 294 settled, 64.3%, 76.1%, 67.0%, +0.051, -5.8%. A few hundred picks cannot separate stages, but
  nothing there is a fault, and Spix is still about 13 points too confident. The D29 gate rerun
  (`Research/m1-gate-2026-11-02/`, 24,973 lines, 488 fixtures, M1 solved on every read) passes in every market: against
  Spix, goals other than 2.5 -8.5%, spreads -9.7%, BTTS -6.1%; against the bookmakers' own price, goals -1.4% (interval
  below zero), spreads -0.5% and BTTS -0.2% (both include zero). The A4.2 rerun (`Research/calibration-2026-11-02/`)
  still has the market ahead of Spix in all five priced markets. Recommendation: go live with stage 4 on Tue 3 Nov.

- **The 2 Nov run: refresh done on its second try, scorecard run by hand, OpenAI out of credits (2 Nov).** The Mac stayed
  asleep until 10:56, and the 10:19 tick was skipped correctly (battery, lid shut). The 11:15 try failed after 1m44s in
  `legacy_model_refresh`, with API-Football connection errors just after wake. The 12:15 retry completed at 13:07. The
  scheduled scorecard got the gate at 11:16 with the gate marker still there and stopped, so `read_rows` now keeps
  waiting through a failed try, and it was run by hand at 14:08. OpenAI returned 429 "no credits remaining" from 13:05 at
  the latest: `chroma_embed` warned and skipped documents, and Match Reads fall back to the fixed-template briefing.

- **A refresh that never got the gate no longer counts, and the Monday scorecard reads behind the gate (2 Nov).** On 1 Nov
  the 07:16 run timed out waiting for the gate at 11:33, stayed on record as an attempt, and "today's refresh already
  ran" then skipped the rest of the day. `refresh_retry.withdraw_attempt` now takes that attempt back, so the next
  hourly tick tries again; a run that started and failed still counts towards the limit of six. The scorecard read
  `platform.db` with no gate, which broke the rule set after 23 Oct, and at 08:00 it would have fired during the
  refresh. The scheduled run (`--notify`) now waits for today's refresh to start and finish, for up to 14 hours, then
  reads behind the gate, so the weekend's results are in. A run by hand is gated and does not wait. Why the 1 Nov run
  was blocked for over four hours is still unknown; the clock probably stopped while the Mac slept, which is not proven.

- **Multiplying same-match legs is badly wrong; a market-fitted score grid is close (2 Nov).** Tested on 629 fixtures
  from the odds archive, with kickoffs from 9 Oct to 8 Nov. Each match's latest pre-kickoff odds fitted one Dixon-Coles
  grid to the median 1X2 and O/U 2.5, with `rho` at the default -0.10. The answer key was the bookmakers' real combined
  markets (ids 24, 25, 49; 1 to 3 books, Bet365, Betano, William Hill). Across 12 pairs, the mean chance error fell
  from 6.1 points multiplied to 0.9 with the grid, and the mean price error from 34.1% to 5.0%, where the adjusted
  price is the multiplied typical price divided by the grid's lift. BTTS was not used in the fit and the grid still
  came within 0.4 points of the market. Over 2.5 + BTTS yes: real 2.00, multiplied 2.62, adjusted 1.90. Under 2.5 +
  BTTS yes: real 7.50, multiplied 3.60, adjusted 7.66. Worst pair: Home win + Under 2.5, adjusted 12% too high.
  On 7,557 finished matches, Over 2.5 and BTTS landed together in 43.7% against 30.3% if unrelated (lift 1.44), and
  Under 2.5 + BTTS had lift 0.45. Goals with corners or cards were close to unrelated: Over 2.5 + corners over 9.5
  0.98, BTTS + cards over 4.5 1.09, Home win + cards over 4.5 0.94, corners + cards 0.97. Not tested: goals with
  corners or cards against real prices (no such market in the archive), within-match links after allowing for each
  match's lines, three or more legs, player legs, and the margin in a bookmaker's own builder. No code fitting the
  grid to market prices turned up in a search of `Scripts/`. Script:
  session scratchpad `same_match/check_same_match.py`, read-only.

- **API-Football dropped to the Free plan on Fri 30 Oct (31 Oct).** `/status` says plan Free, 100 requests a day, 10 a
  minute. The first "Free plans do not have access to this season" came at 17:03 local on 30 Oct; that day's refresh
  had finished at 13:20. Refused: season and league calls, so `refresh-season` fails in about 6 s at
  `platform_incremental_sync`, `odds_provider` gets no odds (no Match Reads since), and the odds archive and fixture
  schedule stop. Still working: calls for one match (`/fixtures?id=`, `/odds?fixture=`). Measurement settled and
  captured closes on Free on 31 Oct until the day's first refresh attempt failed at 15:27 local and shut the gate;
  since then measurement and the true close are deferred, as the gate intends (do not delete the marker). 429s appeared
  once the worker sent up to 20 requests a cycle.
  - *Effect on the 2 Nov scorecard:* it calls no provider and takes no gate, so it runs and needs only what is already
    in the database; picks on matches from 31 Oct stay unsettled until the plan is back. The last run before the gate
    shut had `overdue_pending` 0. Results can be caught up later, and closes until `GIVE_UP_AFTER` (7 days after
    kickoff). Picks and archive snapshots missed while the plan is down cannot be recreated. Stage 4 cannot go live on
    Free. The count of stage 3 picks settled was not read: the gate is shut.
  - *How much plan Spix needs (31 Oct):* the old plan was 75,000 a day, 450 a minute. Account-wide use, read from the
    provider's headers saved in `Index/odds_archive/odds.sqlite3` (`requests.headers_json`), 6–30 Oct: usually 2,600–
    4,800 a day, highest 5,621 (23 Oct, by 22:15 UTC) and 5,116 (15 Oct, by 19:45 UTC). Each figure stops at that day's
    last reading, so the real peak is probably 6,000–6,500 (estimate). Busiest minute seen: 136 requests; the jobs pause
    0.35–0.5 s between requests. The odds archive stops itself at 1,000 left (`reserve`) and 3,600 a day. So 7,500 a day
    covers normal running; history downloads (75,000-a-day budgets) and the card events backfill would not fit in one day.
  - *To watch:* 2 of the 10 closing fetches that returned on Free ended `snapshot_after_kickoff` (3 of the 300 before),
    which is final for that fixture; few cases, cause not established.

- **Measurement "failed" alerts on a busy match evening were a slow database, not a failure (29 Oct).** From
  16:41 UTC measurement ran out of its 50 s budget before asking API-Football anything: 33 runs in a row over 113
  minutes, then 15 more (runs took 90–450 s against ~25 s normally; before 29 Oct no such spell was longer than 4
  runs). `platform.db` (9.5 GB) uses a rollback journal (`journal_mode=delete`), so the evening's writers and readers
  queue behind each other (the Match Read worker logged "database is locked" at 18:42 UTC), and every run loaded all
  7,278 prospective picks, a list that only grows. Fixes (owner, 29 Oct):
  - *Lighter runs:* `settlement_candidates(open_only=True)` leaves out picks with nothing left to do (graded, with a
    final closing price), in SQL; used by measurement only. On the live database: 748 picks in 0.8 s instead of
    7,278 in 6.0 s. Its report's "candidates" count is now the open picks. A graded pick whose close was given up
    (not "final") stays in the list, skipped by its saved state; worth a look if the list grows again.
  - *Honest alerts:* a run cut short by its deadline or lease (`DeadlineExpired`, a `BudgetExceeded`) before any
    provider request is marked `busy`. Busy runs neither count towards nor reset the 10-run failure streak; they have
    their own alert, with a sound, only after 30+ busy runs in a row lasting 3+ hours (`MEASUREMENT_BUSY`,
    `MEASUREMENT_BUSY_FOR`; tonight's 113-minute spell would not have sounded), and a quiet message when runs finish
    again. A run stopped by the request budget is not busy. `streak()` takes `lasting=`/`now=` for this.
  - *Still open:* WAL mode for `platform.db` (open items).

- **Most published picks are found at a price below their own fair price (29 Oct).** With the pick's own fair
  price (D46's `selection_fair_price`, reverted with the card in D47 and kept in git at 6e3de3c): of 41 recommended cards on the 30 Oct–1 Nov boards (top five leagues), 35 core picks have
  one and 32 of those were found below "worth it at" (fair × 1.02), mostly handicaps and alternative goal and corner
  lines (e.g. Villarreal v Espanyol, Espanyol +1 @ 2.34, worth it at 2.39). Under stages 1–3 those markets still pick
  on Spix's own probability (legacy policy). The D46 card said so in amber ("below what it is worth"); the card the
  owner designs (D47) needs an answer for it too. Stage 4's
  `market_value` policy publishes only at 2% over the market's fair price, so this should end with it: check the
  board's cards after 3 Nov.

- **Operations messages to the owner's Telegram (28 Oct; owner).** `services/ops_alerts.py`, through
  `refresh_alerts._send` (now with `silent=`: Telegram's `disable_notification`, Discord's flag 4096). Problems make
  a sound; the rest arrives quietly. Messages carry counts, match names and times only, never error text (an OddsPapi
  error can hold its key); a send that fails or a hook that breaks never fails the job. State per topic in
  `Index/ops-alerts` (`SPIX_OPS_ALERT_DIR`).
  - *With a sound:* the Match Read worker failing 2 runs in a row (14–27 Oct: 3 double failures, none longer);
    measurement failing 10 runs in a row (it runs every minute; runs of up to 9 errors are routine); the true close
    failing 3 runs in a row (unreachable, crashed, or nothing recorded on 3+ matches with errors; one match erroring
    until it is given up is normal); a failed daily refresh with the time of the next try, and once a day "stopped
    trying" after the 6th; OddsPapi at 50 requests left and at the true close's reserve (40), read from the account;
    stage 4 price confirmation unable to check most of a day's picks (at least 5; a pick the market moved away from
    is not a fault). Each failure streak sends one quiet message on recovery.
  - *Quiet:* the refresh starting (with its try number) and finishing (with its duration; it doubles as the sign
    that the Mac is awake); Match Reads published, grouped by day and league with picks and the first kickoff, at
    most one message an hour (17 Oct had 44 worker runs that published); the Monday scorecard headline (value at the
    true close overall and by stage, said against won, the market), from the scheduled job only (`--notify`).
  - Live from the first run after the files were saved (the jobs run from the working copy): the first message, a
    published Bundesliga card, went out at 16:34 local. The scorecard's schedule was reinstalled for `--notify` by
    the owner the same day (16:48 local; `launchctl print` shows the loaded job running `Scripts.ops.scorecard
    --notify`), so the Mon 2 Nov scorecard reaches the chat.
  - Tests can never reach the chat: `Scripts/tests/conftest.py` blanks the destinations that `.env` sets and sends
    alert state to a temporary folder. Found while running the suite: a confidence-age study test stalled whenever
    the suite ran between :25 and :40 past the hour (the study waits out the true close's window); the wait is now
    replaced in that test.
- **Power yardstick built; it replaces proportional at the Mon 2 Nov scorecard (28 Oct).**
  `reference_price.MEASUREMENT_METHOD` (`"proportional"` until 2 Nov) sets the margin-removal method for new
  publication references and closing consensuses. `reference_price.refair(consensus, method)` recomputes a stored
  consensus from each bookmaker's stored prices: it finds the pick's outcome by matching the stored fair probability
  under the stored method, and returns None when it cannot. The scorecard recomputes every pick with
  `--method` (default the measurement method), so after the switch the older proportional rows are scored on power
  too; a run with a method other than the default writes `scorecard-<method>.json`/`.md` beside the normal files.
  - *Check on the stored picks* (6,976 rows): recomputing with proportional gives the stored figures on all 6,976;
    power gives a market probability on the same 6,932 and fair CLV on the same 6,395. Every stored reference is
    proportional v1.
  - *What power changes, for information* (the 2,132 settled selections of the 28 Oct rerun): the market said 64.3%
    proportional, 66.3% power, against 66.2% won, so power matches the results and proportional understates the
    favourites Spix picks (as in D17). Spix's log-loss gap to the market narrows from +0.037 to +0.034; fair CLV from
    +0.32% to +0.28%. By stage, gap proportional → power: defaults +0.034 → +0.030, stage 1 +0.036 → +0.038, stages
    1+2 +0.053 → +0.049. Win rate, stated probability and value at the true close (already power) do not move.
  - *Not affected*: the CLV on the track record and in `tracking_metrics` uses odds only; the studies
    (`disagreement`, `confidence_labels`, `market_baseline`, the replays) compute their own consensus from the raw
    prices.
  - *2 Nov procedure*: run the scorecard as usual (proportional, comparable with earlier weeks) and again with
    `--method power`; then set `MEASUREMENT_METHOD = "power"` and the test that pins it
    (`test_new_publication_references_use_the_measurement_method`); weekly reruns after.
- **Stage 4 prep (28 Oct): preview on top of stages 1–3, the lopsided 2.5 line, OddsPapi's allowance.**
  - *Preview* (`Research/stage4-preview-2026-10-28/`; 54 golden fixtures, D45 settings, before price confirmation):
    picks before (stages 1–3) → after: goals 38 → 8, corners 38 → 7, BTTS 12 → 4, 1X2 0 → 3, Asian handicap 47 → 0.
    The same picks as the 17 Oct bundle preview with stages 1–3 off, so the live stages do not interact with stage 4.
    Labels unchanged.
  - *Stage 3's lopsided 2.5 gap does not reach stage 4.* Under `SPIX_MARKET_ANCHOR=full` every goal line first takes
    M1's probability and only a two-sided 2.5 line takes the direct consensus, so a 2.5 line whose favourite is below
    the 1.20 floor at every book is priced by M1, not Spix. It is also never pickable: the market-value rule needs the
    line among the two-sided prices (`priced_points`), which are formed after the floor. No fix needed; pinned by
    `test_a_lopsided_2_5_line_takes_the_goal_model_and_is_never_picked` (fails if the two-sided condition is dropped).
    Under stage 3 the gap stays a displayed number only (the line was never pickable there either).
  - *OddsPapi allowance.* Fixture lists are the only billable requests: one per competition and week, cached for good,
    the true close and price confirmation each keeping their own (13 competitions). The true close bought 64 lists in
    October, some for earlier weeks; in a steady month each needs about 56 (13 × 4.3 weeks), so about 110–115 of the
    250 a month with stage 4 live, plus the market list once. *Corrected the same day:* OddsPapi's own account counter
    shows 101 of 250 used, not the 66 of the local counter, which covers only the true close's cache (the other
    requests came from probes and studies with their own caches). The account is on the free plan, opened 14 Oct,
    and shows no renewal date, so whether the 250 renews monthly is to be confirmed with OddsPapi (the launch email). Studies never buy. A kickoff moved after a week's list was
    cached is not matched (20-minute window): that pick fails closed as `fixture_not_matched`.
- **Alerts go to Telegram (28 Oct; owner).** The owner prefers Telegram to a Discord webhook. `refresh_alerts._send`
  (the refresh watchdog and the bookmaker coverage watch both use it) now posts to a private Telegram chat through
  the Bot API when `REFRESH_ALERT_TELEGRAM_TOKEN` and `REFRESH_ALERT_TELEGRAM_CHAT_ID` are both set; the Discord
  webhook stays as an option, and with both set each gets the message. Telegram's answer must say `ok`; the token is
  in the URL, so no URL or exception text is logged. The history download's isolated runs blank the Telegram settings
  too. Set up the same day: the owner's bot (@SpixAlerts_bot) and chat are in `.env` (saved 15:30 local); a test alert
  sent through `refresh_alerts._send` was delivered.
- **Scorecard rerun of 28 Oct, after the weekend and Tuesday settled (28 Oct).** `Research/scorecards/2026-10-28/`
  (matchweeks W41–W44): 2,424 published, 2,132 settled; win rate 66.2% against 74.9% stated (−8.7 pts, −12.5 to
  −5.0); log-loss gap +0.037 (+0.012 to +0.061); value at the true close −2.3% (−3.1 to −1.7) on 1,506 picks. By
  rollout stage, value at the true close: defaults (before 20 Oct, 1,340 settled) −2.2%; stage 1 alone (521 settled)
  −3.1%; stages 1+2 (271 settled) −1.8%; stages 1–3, 128 published, none settled. The scorecard gives no interval per
  stage, and a few hundred picks cannot separate a point (D26), so this is no verdict on stage 1; the Mon 2 Nov
  scorecard is the check of stages 1–3.
- **Stage 4 replay rerun with the price histories downloaded: confirmed picks keep their value (28 Oct).**
  `ops/stage4_replay.py --from 2026-10-09 --to 2026-10-28 --confirm --fetch-histories`
  (`Research/stage4-replay-2026-10-28/`; final read per fixture, 396 fixtures; 1 pick without a history; histories are
  free, the billable count stayed at 65; the studies buy no fixture list, so 5 fixtures whose weekly list was not
  cached are left out of confirmation). Today's rule: 833 published, value at the close −1.4% (−1.8 to −1.1), stated
  75.7% / won 64.9%. Stage 4 at 2%: all books 225, +1.6% (+0.7 to +2.5), stated 48.3% / won 48.6%; Romanian books 61,
  +4.3% (+3.0 to +5.6). After price confirmation at 30 / 60 minutes / no limit: all books 49 / 58 / 71 picks, worth
  +1.6% / +1.7% / +2.8% at the close; Romanian 18 / 22 / 27, +2.6% / +1.8% / +1.9%. So over the 19 days confirmation
  keeps about 2.6–3.7 picks a day at all books and 1–1.4 at Romanian books, and what it keeps still beats the close.
  (24 Oct, with 26 picks lacking a history: 18 / 22 / 32 and 4 / 6 / 9.)
- **The bookmaker-spread label passes on its holdout for the first time; the handicap's Spix vote is not confirmed
  (28 Oct).** `ops/confidence_study.py` on 1,044 market-price picks (348 fixtures; at least 4 bookmakers; train 672,
  holdout 372): spread cut-off 0.0159, 24% of picks high; on the holdout high picks are worth +5.1% at the close
  against +3.5% (+1.6%, +0.2 to +3.1), on the training half +4.9% against +4.2% (+0.7%, −0.6 to +2.0). By market high
  is better on the handicap (+3.6%, +1.7 to +5.6) and 1X2 (+3.2%, +0.3 to +6.7) and worse on cards (−3.4%, −5.3 to
  −1.6). The Spix check passes in no market; the handicap, last week's candidate, is +1.9% (−0.0 to +4.1). The age
  check (`ops/confidence_age_study.py --fetch-histories`, 445 picks on offer at the read, 243 fixtures): a fresh price
  (seen within 30 minutes) was still there at the next check 95% of the time, an older one 88% (+7.0 pts, +0.5 to
  +14.3), value at the close +3.7% and +2.9%. One passing week on a holdout of 111 high picks; recommended: rerun next
  week before the labels use the spread (owner's call, D44).

- **Stage 3 is live and prices 1X2 and O/U 2.5 at the market (28 Oct).** The 50 reads of 23:52–23:58 UTC 27 Oct (the
  first after the gate reopened; 19 fixtures, 8 leagues) against the 33 of the 48 h before: every result records
  `fixed`, `power`, `strict` (350 of 350); every 1X2 result carries the market's probabilities, summing to one, and
  prices on them (50 of 50); 1X2 picks 9 → 0 (the preview's expectation); O/U 2.5: 661 of 666 options take the
  market's consensus exactly (median of 5–8 books' power fair prices) and keep Spix's as `_spix_prob`; BTTS, corners,
  handicap and other goal lines stay on Spix's numbers, as scoped. The other 5 options are one read (PSV v Willem II,
  1552209, 31 Oct) whose over 2.5 (1.08–1.15) is below the totals odds floor: `line_selection` forms the fair pairs
  from the options left after the floor, so the line has no pair and no anchor, and the long-shot under 2.5
  (5.5–6.0) stays on Spix's 27.3%. Not picked (the read took under 6.5 @ 1.22), but a lopsided 2.5 line's long shot
  can still be priced on Spix's number: candidate fix, form the pairs before the floor. The restarted website serves
  the stage 3 card: its 1X2 balance equals the fair-price card's (93.1 / 4.6 / 2.3%) and the briefing says "favourites
  in the market consensus"; the website labels the balance only with the fair-price card design (D36).

- **The daily refresh failed on a sleeping Mac two mornings running; it now retries hourly (28 Oct).** On 26 Oct the
  07:15 run started at 08:52 local when the Mac woke and failed at 09:10 in `platform_incremental_sync` with "database
  is locked" (the stage's own clock counted 11.7 s of those 18 minutes: the Mac slept in between). On 27 Oct it started
  at 07:17 on battery and failed at 08:16 in the same stage, after API-Football connection errors every ~15 minutes
  (the Mac's brief dark wakes) and seven "database is locked" fixture updates (43 s of process time in 59 minutes).
  Nothing reran it, so the gate stayed shut (no Match Reads, no measurement, no true close) for 8 h 22 min on 26 Oct (rerun 16:26,
  done 17:15) and 18 h 27 min on 27–28 Oct (rerun 01:02, done 01:44). Neither alert reached Discord
  (`notification_delivered: False`, no webhook). Both failures ran while the Mac slept. What held the lock was
  established on 10 Nov (D88) for 27 Oct: the prediction-measurement job's "refresh_deferred" run record, written at
  05:45:34.828 UTC, 41 ms before the 20 failed fixture updates in that run's report. The 26 Oct failure is a
  different kind: a commit that failed after the full 2 s wait, which is what a long read does (23 Oct). Its cause
  is still not established. Built (`services/refresh_retry.py`, `refresh-season --if-due`): the job fires at a quarter past every
  hour; from 07:15 local it runs when no run has started since 07:15 that day or the last full refresh did not
  complete; an hour is skipped, and not counted, when the Mac is on battery with its lid shut or API-Football's host
  does not resolve; at most 6 started runs a day; nothing before 07:15; the gate is unchanged. Installed 28 Oct 01:45
  (`ops/upstream_refresh_launchd.py install --job data`); a manual start at 01:45 skipped ("before the daily refresh
  time"), exit 0, gate untouched. A kickstart of the job now follows the same rule; to force a run, use
  `caffeinate -i -s .venv/bin/python -m Scripts.data_platform refresh-season --include-europe` (no `--if-due`).
- **OddsPapi's post-match rewrite keeps the pre-kickoff prices (28 Oct).** The weekend capture
  (`ops/history_rewrite_check.py`, `Research/history-rewrite-2026-10-24/report.json`) saved 56 of its 73 fixtures of
  23–25 Oct twice, 2–100 minutes after kickoff and 3–12 h after (13 missed the first save and 2 the second, while the
  Mac slept or was offline). For Pinnacle, Betano, 1xBet, Bet365 (ES) and Marathonbet every last pre-kickoff price was
  the same in both saves (1xBet 33,323 lines, Betano 24,941, Pinnacle 14,551; none changed, dropped or added; the same
  markets had a close); William Hill had no history. Every pick's true close was the same wherever either save had one
  (Pinnacle 745, own bookmaker 858; 510 and 397 had none in either). So own-bookmaker closes (`same_book`) taken from
  the rewritten history stand. The 22 Oct difference (Betano 227 → 214 markets) compared a save 27 minutes before
  kickoff, not at kickoff; its cause is not established.

- **Fair-price card numbers and Price Check built as data and an API (24 Oct; D36).** `data_platform/fair_prices.py`:
  per read, the main line of 1X2, goals, BTTS, the handicap and corners (the line most bookmakers price on every
  side, then the most balanced; at least two bookmakers), each outcome's fair probability (median across bookmakers of
  each one's power-devigged price, 1X2 rescaled to one), fair odds, minimum odds worth taking (fair odds × 1.02,
  rounded up to the cent: D36's "fair 1.85; worth it at 1.89 or better") and Spix's own probability beside it. The
  Match Read card carries it as `fair_prices` (no bookmaker named); `GET /api/match-reads/fixtures/{id}/price-check
  ?market=&side=&line=&odds=` rates a member's odds against the effective read's fair price for any priced outcome:
  good price from +2% value, overpaying from −2%, fair between (`FAIR_BAND`, **owner to confirm the band**), 410
  once the read is no longer actionable, as the card. On the 249 reads since 18 Oct every card has all five lines
  (about 9 ms per card). Not built: the card's design, the headline rule (owner, D36), a Discord command, the
  Romanian text.

- **A5.4 cards replay: Pinnacle-priced cards picks hold their value to the close (3 Nov; cards plan task 4).**
  `Scripts/ops/cards_reference_replay.py` reruns the cards selector, as live under `SPIX_CARDS_REFERENCE=pinnacle`
  with stage 4's switches, on the stored reads with kickoffs 9 Oct–2 Nov (`Research/cards-reference-2026-11-03/`,
  and `-pinnacle-then/` with Pinnacle's OddsPapi prices, all already downloaded, no billable request). Graded on the
  bookmakers' card count; the three-picks-per-match limit is not applied.
  - *Pre-match reads (latest per fixture), 498:* cards prices in 477, Pinnacle's in 307. **165 picks (one fixture in
    three)**, median odds 1.73: Pinnacle's stated 63.3%, won 63.7% (won − stated +0.4, −7.0 to +7.0); value at the
    read +7.9%, at Pinnacle's close in API-Football's last snapshot +7.7% (+6.6 to +8.8), at Pinnacle's true close
    (OddsPapi, last price before kickoff) +6.2% (+4.9 to +7.7, 149 picks). Bookmakers: Betano 89, Bet365 69, 1xBet 7.
  - *Sides:* 113 unders (value at the true close +7.1%), 52 overs (+4.3%), mostly under 4.5 (62) and over 3.5 (27);
    unders lead, as the 24 Oct finding suggested, but overs carry value too.
  - *Price confirmation's Pinnacle check (D61) at the read* keeps 119 of the 165 (dropped: Pinnacle not seen within
    60 min 22, Pinnacle moved 15, line not listed 7; unknown 2). The kept picks: stated 62.8%, won 60.2% (−2.6, −11.1
    to +5.9); value at the true close **+7.7% (+6.2 to +9.2, 116 picks)**, higher than without the check, so the
    check removes mostly stale-reference picks.
  - *Lineup reads (238):* 95 picks, 78 kept; stated 63.1%, won 68.4%; no value at the close (the reads can postdate
    Pinnacle's last move).
  - *Reading it:* Pinnacle's chance matches what happened on these picks, and the softer books' prices beat it on
    one match in three by about 8% at the read and still about 8% at Pinnacle's true close. The result rests on
    Betano and Bet365 settling cards as graded here (yellow 1, red 2, at most 3; their rules were read from guides and
    help pages, 24 Oct). A book that counts more (1xBet may count coaches) would make its unders look like value they
    are not; 1xBet has 7 picks. Results alone (±7 pts) cannot pass or fail the 3-point gate yet.

- **Card settlement: the bookmakers count a straight red as two (24 Oct; before stage 5).** The four bookmakers that
  price cards in our reads are Betano (422 of 556 reads since 9 Oct), Bet365 (385), 1xBet (379) and Pinnacle (366).
  Their rules: yellow 1, red 2, a second yellow ignored (at most 3 per player), regulation time only, cards to
  non-players not counted. Bet365 (help centre, card markets) and Pinnacle (betting rules) from their own pages as
  quoted by search; Betano from Romanian guides quoting its regulation (2022–24); 1xBet not confirmed (one
  third-party page says it counts cards to players and coaches). The pages could not be opened here (a self-signed
  certificate intercepts HTTPS on this machine).
  - *Our count* is the team statistics' yellows + reds, which count both yellows of a two-yellow sending-off (1,752
    of 1,811 cases agree with the events), so it equals the bookmakers' rule except that a straight red counts 1, not
    2. On the 2021–2026 card events (20,030 fixtures, `Research/card-settlement-2026-10-24/measure.py`): +0.113 cards
    per match, totals differ in 10.4% of matches, the chance of an over rises by 0.4 (2.5) to 2.0 points (5.5).
  - *It does not explain the cards miscalibration.* On the 133 market-price cards picks of 9–22 Oct (104 overs,
    mostly over 4.5 and 3.5; consensus stated 45.3%, won 32.3%) the bookmakers' rule would add under a point to
    "won". On the same picks every bookmaker's own fair price overstated them: Pinnacle 39.4% (won 31.8%), Betano
    44.8%, Bet365 46.1%, 1xBet 46.0%. 113 of the 133 picks took Pinnacle's price: the rule picks overs where Pinnacle
    is longest against a median that the three softer books pull towards overs. For A5.4 and stage 5, the cards
    reference price should not be the four-book median (Pinnacle alone, or no cards picks); decide with A5.4.
  - *To settle and model cards by the bookmakers' rule* the engine needs to know straight reds, which only the
    events feed gives: card events stop at 20 Sep (the 30 Sep history download), and the daily refresh fetches
    `/fixtures/players` and `/fixtures/statistics` but not `/fixtures/events`. **Owner:** add `/fixtures/events` to
    the daily refresh (one API-Football request per finished match, as the player statistics) and backfill from 20
    Sep; then the cards outcome becomes yellows + reds + straight reds, and A4's cards calibrator and A6's cards
    model use it.

- **penaltyblog checked for A6 (24 Oct).** Version 1.13.1 (5 Oct), MIT licence, wheels for Python 3.13 on macOS
  arm64 and Linux; checked in a throwaway environment (`Research/penaltyblog-check-2026-10-24/`), the project's
  untouched. Against the tracker's four needs:
  - *Time decay:* yes. Every model takes `weights`; `dixon_coles_weights(dates, xi, base_date)` gives exp(−xi · days).
  - *Per-league home advantage:* only as one fit per league; a model has a single home-advantage parameter, so a
    joint fit across leagues (needed for the European cups: 149–286 teams with few matches each per competition, and
    for connecting leagues) cannot give each league its own. Fitted per competition (since 1 Jul 2024, xi 0.0018),
    home advantage ranges from 0.10 (Serie A) to 0.29 (LaLiga), so per-league values matter.
  - *Promoted-team offset:* none (no mention anywhere in the package); the hierarchical Bayesian model only pulls
    thin-data teams to the league average.
  - *Clean install:* the full install is 83 packages, 535 MB (plotly, kaleido, matplotlib, scrapers, statsbombpy,
    pulp), and `import penaltyblog` fails without them; the models alone run on numpy, scipy and pandas only by
    bypassing the package's `__init__`.
  - *Correctness:* its Poisson fit matches an in-house weighted maximum-likelihood fit to 0.0008 goals and 0.0002
    in 1X2 probability (EPL, 830 matches). Its Dixon–Coles fit does not: the analytic gradient is wrong (at the
    optimum it reads −1.22 for home advantage where the true slope is −0.003; the same without weights), so the
    default `fit()` stops early (log-likelihood 1184.92 against 1184.90; expected goals off by up to 0.034, 1X2 by
    up to 0.7 points). With `fit(use_gradient=False)` it reaches the in-house optimum exactly. Worth reporting
    upstream (owner's call: an issue on github.com/martineastwood/penaltyblog).
  - *Decision under the open item's rule:* it does not cover them, so A6 fits in-house (scipy, ~0.1–0.2 s per
    league with numerical gradients), with per-league home advantage, a promoted-team offset and a joint fit
    across leagues, and is validated against penaltyblog's Poisson fit and its Dixon–Coles fit with
    `use_gradient=False`, in a separate test environment rather than as a project dependency.

- **Stage 4 replay on two weeks: price confirmation leaves few picks (24 Oct).** `ops/stage4_replay.py`
  (`Research/stage4-replay-2026-10-24/`) re-runs the engine's own selectors on the prices stored by each fixture's final
  read (307 fixtures, kickoffs 9–23 Oct) under the bundle's switches, honours each read's stored guardrail verdict,
  and publishes at most three compatible picks per Match Read by the compiler's rule. Checked against the engine on
  the 54 golden fixtures: 28 of 28 picks identical (the 17 Oct preview's 22 at all books and 6 Romanian). Published
  picks, value at the close at the published price:
  - *Today's rule:* 608 picks (225 fixtures), stated 75.3%, won 63.8%, value at the close −1.4% (−1.8 to −1.0).
  - *Stage 4 before confirmation,* value threshold 1 / 2 / 3 / 5%: all books 287 / 159 / 102 / 43 picks, value at
    the close +0.9 / +2.2 / +2.8 / +3.7% (2%: +1.0 to +3.5; stated 48.9%, won 49.8%); Romanian books (Betano only:
    the feed has no Superbet) 77 / 40 / 28 / 14, +2.8 / +5.5 / +6.2 / +7.1%. Shots on target produced no pick;
    cards are blocked by the guardrail in every read.
  - *After price confirmation at the read* (the quoting bookmaker's OddsPapi history as it stood then; downloaded
    histories only, 0 requests: billable 61 and 1,243 cache files before and after), at 2%: all books 159 → 18 at
    30 minutes, 22 at 60, 32 with no limit (26 without a downloaded history); Romanian 40 → 4, 6, 9 (7 unknown). Of
    the 33 Romanian picks with a history, 18 were already shorter at Betano at the read and 6 suspended; at all
    books 37 of 159 were at bookmakers OddsPapi does not carry (confirmation fails closed).
  - *Reading:* the rule picks the largest gaps to the market, and those are mostly API-Football's lagging copies of
    prices the bookmaker had already moved: 27% of the Romanian picks with a history were confirmed with no limit,
    against 58% of D42's Betano picks (a broader set). As built, stage 4 with confirmation publishes about 2 picks
    a day at all books and under 1 a day at Betano (no limit; fewer at 30 minutes). The threshold and `MAX_AGE`
    decisions should weigh this; taking the selection's prices from a fresher source (OddsPapi's own Betano prices
    rather than API-Football's copy) would change the picture and is not built. Rerun Mon 26 Oct with `--confirm
    --fetch-histories` once the history-rewrite capture is idle (free requests for the 26 missing histories); the
    rewrite compare that day also says whether histories cut at the read can be trusted.

- **A5.3 checks, first run (23 Oct; D44).** On the market-price policy's picks of 9–22 Oct (824 picks, 274
  fixtures; the earlier week chooses, the last week confirms):
  - *Bookmaker spread: not yet.* The best cut-off on the first week (interquartile range 0.0157, 25% of picks high)
    kept +2.2% more value at the close there (+0.7 to +3.7), but only +0.4% on the held-out week (−1.5 to +2.1). So
    `CUTOFFS.max_spread` stays unset and every label would be low. By market it points the right way for the handicap
    (+3.3%, +0.9 to +5.2 over both weeks), 1X2 and goals, and the wrong way for cards (−3.3%, −6.0 to −0.4).
    Per-market cut-offs chosen and checked the same way (`per_market_exploratory.json`, exploratory only): only 1X2
    passes, on 24 held-out picks.
  - *Price age: supported* (`ops/confidence_age_study.py`, 297 picks whose quoted price was on offer at the read,
    8–21 Oct, cached OddsPapi histories, no billable request). Prices whose bookmaker OddsPapi had seen within 30
    minutes were still there at its next check 95% of the time, older ones 85%: +9.5 pts (+1.0 to +18.5). Value at
    the close: +4.9% against +2.9%. `fresh_minutes` stays 30. Rerun the same evening to 23 Oct from downloaded data
    only (fixture lists from the true close's weekly ones; billable count and cache unchanged): 308 picks, 177
    fixtures, 95% against 85%, +9.8 pts (+1.8 to +18.7). Most later histories were downloaded several bookmakers to a
    request, so `--fetch-histories` (free requests) would add them; run it when the weekend capture is idle.
  - *Spix check:* the handicap passes (Spix agreeing +2.2% at the close, +0.2 to +4.8; calibration not worse).
    Goals (+0.1%), corners (+1.1%) and cards (−0.8%) do not; 1X2 and BTTS have too few picks. It is one pass in four
    tested markets, so a candidate for the owner after a confirming week, not a vote yet (`SPIX_VOTE_MARKETS` stays
    empty).
  - *For the owner:* the age part of the label only matters if price confirmation's `MAX_AGE` is no limit (Claude's
    recommendation). At 30 minutes every published pick is fresh by definition.
  - Output: `Research/confidence-2026-10-23/`, `Research/confidence-age-2026-10-23/`.
- **Fixed 23 Oct: the fixture lookup used by the price check, the Pinnacle check and the age check**
  (`pinnacle_check.our_fixtures`) read `platform.db` outside the refresh gate and never closed its connection. It
  now takes the gate itself, and its callers read their audited lines first through `price_check.load_inputs`, so
  the gate is never taken twice. A nested gate fails when the refresh is waiting.
- **`golden_snapshots check` reads the live `.env` (23 Oct).** A plain `check` inherits the switches saved in `.env`
  (stages 1–2 since 20 and 23 Oct), so it reports thousands of changed values with no code change (2,530 on the first
  fixture). Run it with every switch at its default, e.g. `SPIX_COUNT_DISPERSION=floors SPIX_DEVIG_METHOD=proportional
  SPIX_MARKET_ANCHOR=off SPIX_CONFIDENCE_LABELS=edge python -m Scripts.ops.golden_snapshots check`. On 23 Oct that
  gives no changes across 54 fixtures. (Earlier notes saying the check forces the switches off were wrong.)
- **Spix's corner disagreements now carry information, but tilting toward them adds no value at the close (23 Oct).**
  A5.1 rerun on two weeks (295 fixtures, 9–22 Oct; stage 1's fixed dispersions live since 20 Oct): the weight results
  give Spix's deviation from the market is c = +0.14 overall (−0.01 to +0.31), and **corners +0.49 (+0.18 to +0.80)**,
  the first market whose interval excludes zero (BTTS −0.42, cards −0.15, goals −0.13, 1X2 +0.12, handicap +0.10, all
  including zero). The market still barely moves toward Spix before kickoff (k = +0.01). The A5.2 selection study,
  rerun and split by market (`Research/selection-2026-10-23/`, pre-match reads, 2% minimum): pricing against the
  market keeps the most value at the close in every market. Corners: market +3.7% (+2.6 to +5.0), tilt c = 0.10
  +3.3%, c = 0.25 −0.6%, the current selector −2.5%. Overall: market +2.9% at 0%, +7.3% at 4%; current −1.6%. One
  more caution: in cards the market price policy states 45.1% and wins 33.7% (−11.3 pts, −21.6 to −1.3) on the
  yellow + red grading, which the card settlement definition must qualify first. A5.4's proposal (D31) stands;
  corners' c is one to watch at each rerun.
- **The research studies read `platform.db` in short statements behind the refresh gate (23 Oct).** The A4.2, A5.1
  and D29 studies (`calibration_study`, `disagreement_study`, `m1_gate_study`; also `selection_study`, `stage1_replay`) each selected every match read's JSON
  in one statement: 3,335 reads of about 0.75 MB each (about 2.5 GB), which would hold the database's read lock far
  past the jobs' 2 s busy timeout. They now page through the reads' other columns 500 rows at a time, pick the latest
  read per fixture and stage, and fetch each chosen read's JSON alone (`calibration_data.latest_read_rows`); the
  closing snapshots likewise (`disagreement.closing_snapshots`). Each study's reads run inside `data_access()`.
- **The odds archive pauses while the Mac sleeps (23 Oct).** Its 3-hourly job (`StartInterval` 10800) last captured
  at 23:16 UTC on 22 Oct; launchd's interval timer does not count sleep (asleep 23:51–07:10 UTC), so the next run
  came about 3 awake hours later. Line movement (M2) and the coverage watch both read this archive: one more reason
  for the scheduled wake or a server.
- **The 23 Oct daily refresh failed because of an ungated read (23 Oct).** `canonical_kb_refresh` failed at 07:43 UTC
  with "database is locked" while a working session read all 5,681 published picks from `Index/platform.db` outside
  the refresh gate (4.0 s; the database is in rollback-journal mode with a 2 s busy timeout, so a reader blocks a
  writer's commit). The gate stayed closed (no Match Reads, no measurement) until the job was rerun at 07:48 UTC.
  Rule: ad-hoc reads of `platform.db` go through `data_access()`. The 19 Oct refresh also failed with "database is
  locked" (in `incremental_refresh`); its cause is not known.
- **The dropped bookmakers are back in API-Football (20 Oct).** Fixtures priced per day in our raw `/odds` responses
  (odds archive): Betano 189 of 191 on 14 Oct, 134 of 165 on 16 Oct, 4 of 188 and 4 of 158 on 17–18 Oct, 96 of 174
  on 19 Oct, 187 of 193 on 20 Oct; Betfair, SBO and Dafabet the same pattern. Superbet and Unibet stay at 0. So the
  16 Oct drop lasted about two days, and Betano (licensed in Romania) is again in the feed we pay for. (The archive's
  per-quote table stops at 6 Oct; coverage has to be counted from the raw bodies.)
- **The website process has run since 8 Oct (20 Oct).** `com.bettingrag.website` (uvicorn, PID started 8 Oct
  16:54) has not reloaded code or `.env` since, so its on-demand `/api/fixtures` and `/api/best-bets` predictions
  run 8 Oct code with Chroma and no engine switches. Published picks are unaffected (the Match Read worker starts
  a fresh process every 10 minutes). Restart with the owner.
- **Alternatives to OddsPapi for Romanian bookmakers (20 Oct; vendor pages, not tested).** Odds-API.io lists
  Superbet RO, Betano RO, Fortuna RO, Mr Bit RO and Casa Pariurilor (no country given); plans £49 a month for 2
  bookmakers, £99 for 5, £179 for 10, no free tier; Superbet page names match result, handicap, totals and BTTS,
  not corners. Sportmonks' premium odds feed: only Betano.de found, no Romanian bookmaker confirmed (EUR 129–199 a
  month, second-hand figure). OpticOdds: Betano listed, no published prices (sales call). The Odds API and
  API-Football: none (19 Oct, 16 Oct). Apify scrapers: Superbet (RO, PL, RS, HR; match result only; 1 user; from
  $1 per 1,000 results) and Betano (13 countries incl. Romania, all markets; $0.0015 a call or $3 a day); both
  scrape the bookmakers' sites and leave compliance with the bookmakers' terms to the user; none found for Fortuna
  or Casa Pariurilor. Superbet and Betano publish no odds API of their own. OddsPapi stays the cheapest for the
  same bookmakers.
- **OddsPapi's paid plans are priced per bookmaker; the smallest Romanian plan is $15 a month (20 Oct).** Their plan
  calculator (oddspapi.io/en/pricing; quotes from `api.oddspapi.io/checkout/calculate-price` with our key, nothing
  bought): monthly price = (chosen bookmakers + sports) × request tier. Football $5. Tiers: Normal ×1 (about 5,000
  requests a month), Dev ×2 (100,000), Pro ×5 (500,000), Ultra ×10 (1,500,000); 10% off from 10 bookmakers.
  Bookmakers a month: Superbet RO, Fortuna RO (efortuna.ro), MaxBet RO, WinBet RO, NetBet $10 each; Betano RO,
  Unibet, William Hill $20; Casa Pariurilor RO, Bet365, Betfair exchange $30. BetVictor is not carried; Pinnacle is
  not sold separately (price −1 in their list). Quotes for football, pre-match, Normal tier, in USD: Superbet RO 15;
  plus Fortuna RO 25; plus Betano RO 45; plus Casa Pariurilor 75; Superbet RO with live odds 25; Bet365 + William
  Hill 55. All nine Romanian bookmakers on our list 135 (no volume discount below 10 books); three of them (Unibet,
  NetBet, Mozzart) are international feeds, not Romanian sites. Romanian-site feeds: Superbet, Fortuna, MaxBet,
  WinBet $10; Betano, 888sport, Mr Bit, PokerStars $20; Casa Pariurilor $30. Still open: whether about 5,000 requests a month cover our refreshes (untested on a paid plan),
  OddsPapi's written OK to show prices in Spix (their terms bar resale or redistribution as a standalone product),
  and the ONJN answer before naming Romanian bookmakers (D38).
- **Switching launch country does not fix the bookmaker gap (19 Oct).** Stage 4 bundle on the 54 golden fixtures
  (15 Oct prices), value picks with only each country's licensed bookmakers from our feed: Romania today 0, Romania
  if Betano returns 6, UK (Bet365, William Hill, BetVictor; all active on the UKGC register, accounts 55148, 39225,
  39576) 5, Spain or Italy (Bet365, William Hill; third-party lists) 5, Germany (Bet365; third-party) 5, every book
  43. All five UK picks are at Bet365. The 43 come from 1xBet 17, Pinnacle 13, Betano 6, Betfair 3, SBO 2,
  Bet365 2. Since the 16 Oct drop all 204 fixtures have at least two bookmakers (median six, Pinnacle in 177), so a
  fair price is always available. Italy's Dignity Decree bans nearly all gambling advertising. Romania: affiliates
  need an ONJN Class II licence (ONJN filed a criminal complaint against one in March 2026), and a Senate-passed bill
  would ban online gambling-promoting content from 06:00 to 24:00 (Chamber status unknown). Report:
  https://claude.ai/artifact/PjF3wM3TvL1G4nPoe3tjRy. It confirms D36.

- **Goal means run low (16 Oct).** Spix projected 2.82 goals per match against 3.16 scored over 321
  finished fixtures since 5 Sep, and 2.68 against 3.28 in the audited week of 9–15 Oct. That week was
  high-scoring and the market under-read it too (O/U 2.5 overs: market 0.581, Spix 0.489, scored
  0.662), but Spix sits about 10 pts below the market on overs on average (other goal lines 0.384 vs
  0.481). This strengthens the case for extending the market anchor to all goal lines (D26 open item)
  and for A6's fitted goal model; a Platt intercept corrects it only in part (D28).

- **Fixed corner dispersion holds on live data (16 Oct).** On the full corner-count distribution, the
  stage 1 fixed dispersion beats the floors on the live engine's means: 317 finished fixtures (5 Sep
  to 15 Oct), −0.020 nats per fixture (95% −0.045 to +0.008), consistent with A3.4. On the audited
  lines alone (156 fixtures, 9–15 Oct), the floors score better (line log loss 0.564 vs 0.573,
  interval −0.003 to +0.024, includes 0); cause not established. Not a reason to move stage 1.
  The corner mean barely tracks the actual count (correlation 0.09–0.12).

- **Unused signals (16 Oct).** `get_elo_edge` is imported by `core/projections.py` but never called; the
  58-feature ML regressions have saved validation R² ≈ 0 (goals 0.018, corners −0.010, cards 0.006,
  SoT 0.027) and blend weight 0. More features alone did not help; new variables follow the gate in the
  variables report (fitted, ablated against the market, ≤3 per model per round).

- **The engine has never beaten the market (D9, 15 Oct).** On 2023 (2,783 fixtures, 41 weeks) the
  frozen control is 4.4% worse than the closing market on 1X2 log loss and 2.1% worse on over/under
  2.5; the Phase 4 finalists that "qualified" against the control are still 1.4–3.7% worse.

- **First scorecard (15 Oct, each selection once, 571 settled):** won 61.2% vs Spix said 74.0%
  (−12.8 pts, 95% −19.6 to −6.5); market said 62.8%. Log-loss gap +0.052 (Spix worse than the
  market, interval excludes 0). Calibration slope 0.42 (strongly overconfident). Fair CLV
  +0.9% (+0.1 to +1.8): the market moves toward Spix's picks after publication, a small signal
  A3's blend can use. Goals most overconfident (said 81.5%, won 62.9%).
- Pinnacle on API-Football moves with the market (1X2 100%, AH 93%, O/U 84% of moves) and
  changes price most often; accuracy not yet measurable (14 Oct freshness study).

**D9 — Market baseline added to the research protocol (15 Oct).** Amendment
`docs/phase4-market-baseline-amendment-2026-10-15.md` (`market-baseline.v1`): every research
comparison also scores the candidate against the closing market (football-data history, 1X2 and
over/under 2.5, same reference-price method, paired week bootstrap). Corners/SoT/BTTS have no market
price in the history; handicap compared in a later version. A3 must beat the market alone; A6 keeps
only components that improve the gap to the market. Code: `features/market_baseline.py`,
`ops/market_baseline_report.py`.

**D10 — A2 in two stages (16 Oct).** The report assumed one database source; the engine actually
reads a mix: of 18,878 team-match documents in the golden reads, 9,595 come from the legacy
pipeline (per-league scripts → `Output/` CSVs → `Index/normalized_*.json`, most of the 2025/26 and
2026/27 seasons) and 9,283 from the platform's `kb_documents`. Legacy rows carry fields the
platform docs lack (control/aggression/form indices; corners, shots, SoT conceded). No match is
counted twice. Replaying the 881 recorded queries on `kb_documents` alone: 210 team-match and 72
profile queries return fewer documents than Chroma. Hence:
- **A2a:** serve the engine's exact documents from SQLite (`kb_documents` + `normalized_*.json`),
  switch by flag, golden snapshots must be identical; then drop the embedding step from the daily
  refresh (removes OpenAI from the prediction path). Chroma stays only for semantic-search features
  (Whale chat, `rag_cli_v2`) until A7.
- **A2b:** database-only feature builder recomputing the legacy-only fields; every golden difference
  explained; then retire the per-league scripts, `Output/` and the normalise step.
Owner also asked (16 Oct) for a report on candidate new variables; selection happens before A2b/A6.

**D11 — A2a: SQLite document store (16 Oct).** `Scripts/data_platform/vectors/document_store.py`,
`Index/documents.sqlite3` (186 MB; Chroma is 18 GB): Chroma's 129,677 documents exported without
embeddings, in Chroma's order. Parity: all 881 recorded engine queries return identical results
from the store and live Chroma; on the same data the engine's outputs for all 54 golden fixtures are
identical on both. `DOCUMENT_STORE=sqlite` switches the engine's two lookups
(`team_resolution.get_collection_handle`, `lineup_context._get_chroma_collection`). The daily refresh
now writes the store as a required step (legacy `pull_season --load-documents` with the embed's skip
rules; `kb-refresh --vector-backend sqlite+chroma`, store first, Chroma best effort) and embeds into
Chroma as a separate stage whose failure is a warning. Finding: Chroma's result order is not
guaranteed (20–22 of 881 queries came back in a different order in two runs with no writes, 0 in
three later runs; cause not established); the store's order is fixed.

**D123 — The referee on the board cards (17 Nov; frontend, owner).** The owner asked for the referee on the board's
match cards, in place of the "n suggestions" line at the bottom left, with TBD while none is named. From the mockups on
real 7–8 Nov cards (https://claude.ai/artifact/Ei3VKaLRtHftCBz42qY7Ki) the owner chose a whistle, then the referee's
name, then the match's value picks ("Clement Turpin · 1 value pick"); no referee: the whistle and TBD. When the line
runs short only the name shortens; the value-pick count always shows in full. Screen readers hear "Referee".
- Reads `card.fixture.referee` (`{name, referee_key}` or null), the backend's D124 field on the Match Read cards. A
  missing key keeps the old count line, so no card reads TBD before D124 is live. Upcoming cards only; the Live tab's
  cards do not change.
- `app.js` and `style.css` at `referee-20261117a`. 19 JS test files pass (`test_recommendations_web.js`: the line, TBD,
  plural value picks, an unpriced match, escaping, the normaliser's missing key). Checked on 8100 with the real board code
  on 7–8 Nov cards and their real referees, at 1440 (light, dark) and 390: one name shortens on desktop (Claudio
  Giuseppe Allegretta), two on a phone; no value count is cut; a card without the key keeps "5 suggestions".

**D125 — The odds tile on the board cards (17 Nov; frontend, owner).** The owner asked to highlight the price on the
board's match cards. From mockups on real cards (https://claude.ai/artifact/SAhVfhtW4z1ujiEb2qnnFV) the owner chose the
lime-marker tile, then asked for smaller sizes, and chose "one line, 18px": the word "Odds" and the price on one line,
the price at 18 px, at the right end of the chance line. A pick with no price shows no tile.
- The price is the Most likely pick's `typical_price`, as the card already showed it; nothing new from the backend.
  Upcoming cards only; the Live tab's cards do not change.
- `app.js` and `style.css` at `odds-20261117a`. 20 JS test files pass (`test_recommendations_web.js`: the tile's markup
  and text, no tile without a price). Checked on 8100 with the real 21 Nov Premier League board at 1440 (light, dark) and
  390 (light, dark): 6 tiles, Manchester City v Fulham with its price removed in the test browser shows none; the Live tab
  (real 8 Nov before-kickoff cards replayed as today) shows no tile; no sideways scroll, no console errors.

**D126 — Fixture search on the Matchday board (18 Nov; frontend, owner).** The owner asked for a search bar so people
can find the match they want to bet on. From the mockups on the real 20–24 Nov schedule
(https://claude.ai/artifact/BMkBHCwngTsHuQ7roLgUuH) the owner chose option A: a box above the date strip with a list
that drops over the board.
- It searches every match in the next 7 days, in every league, that has not started. Each typed word must start a word
  of the teams' or the league's name; accents and case do not matter ("genc" finds Gençlerbirliği). Results are grouped
  by day with crests, league and kick-off; the typed starts are in bold (not lime, which marks the odds). At most 20
  show, with a count. Arrow keys, Enter and Escape work; screen readers get a combobox and a count.
- A pick moves the board to the match's day and league in one load. A match with a Match Read opens as "View match"
  does; one without is scrolled to and outlined in cobalt for 2.4 s.
- Load: the existing schedule route, 7 requests the first time the box is used, kept 10 minutes (1 minute if a day
  failed). The 90 s board refresh never calls it (a test checks this).
- `app.js` and `style.css` at `search-20261118a`. 21 JS test files pass (new `test_fixture_search_web.js`: matching,
  the list, escaping, the 20 cap, the loader's cache). Checked on 8100 with real data at 1440 (light, dark) and 390
  (light, dark): "man", "real", "celtic" (none), "a" (20 of 28); Enter on Newcastle v Arsenal opened its match page on
  Sat 21 Nov; Manchester City v Napoli (no read yet) was outlined on Tue 24 Nov, Champions League; no sideways scroll,
  no console errors. The mockups said matches in play would stay in; the build leaves them out, because a started
  match sits in the Live tab, not in its league.

**D130 — Board names open their Research Area profiles (24 Nov; frontend, owner).** The owner asked for the teams and
the referee on the match cards to open their Research Area profiles.
- A team name links to `#research/teams/<id>` and the referee to `#research/referees/<key>`. A name is a link only when
  the board's data names its profile; otherwise it stays plain text. "TBD", a referee with no key, a board with no
  referee field (the refresh holds the gate) and a team without an id are never links. The board's data does not carry
  the Research Area team ids yet: the backend adds `fixture.home_team_id` and `away_team_id` (D131). Until then only the
  referee links. A missing key and null read the same.
- Upcoming cards (teams and referee), the Live tab's cards (teams) and schedule-only cards (teams). A tap on a name opens
  the profile in place, Back returns to the board, and a modified click opens a new tab. A tap anywhere else still opens
  the match. The names keep their look, with a faint underline that turns cobalt on hover, and a wider tap area.
- `app.js` and `style.css` at `links-20261124a`. 22 JS test files pass (new `test_board_links_web.js`: routes, links,
  plain names without ids, TBD, escaping, the normalisers, the card's click guard; the D123 referee markup test updated).
  Checked on 8100 with the real 25 Nov Champions League board at 1440 (light, dark) and 390 (light, dark), as today's
  data has it (only the referee links) and with the real ids injected in the test browser the way D131 will send them.
  Nick Walsh opened his referee profile; Barcelona and Sabah FA opened their team profiles; Back returned to the board;
  a tap on the pick opened the match page. No sideways scroll and no console errors.

**D131 — The board's data carries the Research Area team ids (24 Nov; backend, for D130).** Done.
- `fixture.home_team_id` and `fixture.away_team_id` sit on each card of `/api/match-reads/{league}/{date}`, on each
  `before_kickoff` entry, and on each row of `/api/match-reads/schedule/{date}`. They are the internal ids that
  `/api/research/teams/{id}` takes (Barcelona 21, not API-Football's 529).
- A team gets null when it has no finished match in comparable rounds, because its page would not open (404). This is
  the same test `select_scope` makes.
- The keys are left out for a match the database does not know, and for every card while the refresh holds the gate
  (`read_gate()`, as D124 does for the referee) or the read fails. Nothing is guessed, and no stored read is rewritten.
- Code: `ResearchRepository.teams_by_event` and `teams_with_profiles`, `research_upcoming.board_team_ids`, and
  `_attach_team_ids` in `routers/match_reads.py`.
- Checks:
  - 2 new tests (`test_board_team_ids.py`). One card's id opens `/api/research/teams/{id}`, and a null team's id
    answers 404. Before-kickoff entries, schedule rows and the refresh gate are covered too.
  - The schedule's pinned keys test now lists the two ids.
  - Suite: 3,255 passed, plus the 3 known worktree errors. 23 JS test files pass.
  - Golden check: no changes across 54 fixtures.
  - On the real database, gated: Saturday 28 Nov's 43 matches in 20 ms, with every team found. Sabah FA v Barcelona
    (1635718) gives 210 and 21, as the frontend expected.
- No migration and no `.env` line. The website needs a restart to serve the ids.

**D132 — No empty board before the first-load cover (24 Nov; frontend, owner).** The owner kept seeing the matchday
board for a split second, then the loading screen, when opening the site in a new tab and pressing Explore matchday.
- Cause: D112's first-load cover waits 300 ms before it draws (so a quick load never shows a loader), but the board's
  frame (heading, search, date chips, league tabs) showed at once. A cold load takes about 2.5–3.5 s, so the cover
  nearly always came, and the empty board showed for about 200 ms under it every time. Frames on a cold browser: board
  at 116 ms, cover at 319 ms. A cold load straight to `/app#fixtures` did the same (board 84 ms, cover 373 ms).
- Fix: through the first load only, the board's and Best Bets' content is hidden (`body.ld-hold`, opacity 0; the
  header stays). `spixCover` gains `onReveal`, run once: at the end of a load that beat the cover, as the cover starts to
  fade, or when it gives up at 15 s. The class is set only when the loader kit is there to clear it. D112's rules hold:
  nothing shows under 300 ms, the 90 s refresh and later loads never hide anything or draw the cover, and reduced motion
  is unchanged.
- After, on a cold browser: landing to board, cover at 324 ms with no board before it, board with 15 cards at 2.5 s;
  `/app#fixtures` cold, cover at 386 ms, nothing before it; Back and Forward between home and board show the board at
  once with no cover, as before.
- `app.js` and `style.css` at `cover-20261124a`, `loaders.js` and `loaders.css` at `loaders-20261124a`. 22 JS test
  files pass (`test_loaders_web.js`: the reveal on a quick load, a slow load (with the fade, never before), a quick and a
  slow failure, the 15 s give-up, once only, the app's wiring and the CSS rule).

**D133 — Back to Matchday on a profile opened from the board (24 Nov; frontend, owner).** The owner asked for a back
button on a team or referee profile reached from a board card's name (D130) that returns to where the user was.
- The profile's back button reads "Back to Matchday" and runs the browser's own Back, so the board returns with its
  date, league tab, search text and scroll. A profile reached any other way (a direct link, the Research Area's search,
  a link inside the area) keeps "Find another team/referee". The mark lives in the history entry (`fromBoard`, as the
  match page's back already did), so Back and Forward bring it back with the page; `router.backToBoard()` covers both.
- `app.js` and `style.css` at `back-20261124a`; the Research Area's files at `research-20261124a`. 23 JS test files
  pass (new `test_board_back_web.js`: the wiring, and the router's back step on a fake history). Checked on 8100 with
  the real 25 Nov board at 1440 (light, dark) and 390: Tomorrow, Champions League, "barc" in the search, scrolled; Viking
  opened with "Back to Matchday"; the button and the browser's Back both returned to the same date, league, search text
  and scroll (121 px desktop, 606 px phone); Forward showed the button again; a direct visit to Barcelona's profile
  shows "Find another team".

**D134 — Line-ups on the match page and in Team news (25 Nov; frontend, owner).** The owner asked for a line-ups
section inside the Match Read, and chose version A (a pitch) from mockups on Crystal Palace v Real Sociedad's real
match page. The data is the backend's D135 (the `lineups` block of `/api/research/matches/{event_id}`, on demand,
behind `SPIX_LINEUPS`); API-Football has no predicted line-ups.
- A section "Line-ups" under the Match Read (`static/lineups.js` and `lineups.css`, at `lineups-20261125d`). A named
  eleven is drawn on a pitch in its formation, keeper at the foot (API-Football's grid when every starter has one,
  else by position), with shirt numbers, coach, formation and bench. Until a team names its eleven, each team's
  players with most starts in the last 5 (the block's `likely` list, or the 8 outfield shooters without one), labelled
  "a record of past starts, not a prediction". States: confirmed, one named, not out yet, switch off (`lineups` null:
  no promise that they will show), unavailable, and a match under way or over without elevens. A player's name opens
  the profile with Back to Matchday (D130, D133), which returns to the match page.
- The match page asks the light route `/api/research/matches/{event_id}/lineups` (`research-lineups.v1`, the block
  alone; the team names and kickoff come from the board's card) when it opens, shows nothing on an error or for a
  preview card, and asks again every 5 minutes while an eleven may still come (75 minutes before kickoff to 15 after).
  The card carries no match status, so with the switch off the clock says whether the match began; with it on, the
  backend's "unavailable" covers a closed window. The block's shape follows the backend's D135 (ad0c1a7): `player_id`
  is the Research Area id or null, `grid` on starters, `likely` (keeper and 10 outfield) whatever the status.
- The Research Area's Team news draws the same section (its shadow root adopts a copy of `lineups.css`, as of
  `loaders.css`); a name there opens the profile inside the area.
- Found on the way, sent to the backend as D136: since about September 2026 `fixture_player_stats.substitute` is 0 for
  nearly every substitute (19.2 "starters" per team per match since 1 Oct, against 11), so every "starts" count has
  counted appearances. The past-starts list waits for that fix: merge D134 after D136, and with D135 to show elevens.
- `app.js` at `lineups-20261125d`; the Research Area's files at `research-20261125a`. 24 JS test files pass (new
  `test_lineups_web.js`: the states, the pitch rows, the short names, the links, when to ask again, the match page's
  loading and the Research Area's wiring). Checked on 8100 on 26 Nov's board at 1440 (light, dark) and 390, with the
  block filled in the browser from the two teams' real players (no numbers or grid yet): pitch and past starts as
  mocked; Henderson's name opened his profile with Back to Matchday, which returned to the match page at the same
  scroll; Team news shows the same elevens.
- After D135 and D136 reached main (25 Nov): on the pitch, a name with a word over 9 letters is set smaller and ends in
  an ellipsis rather than breaking mid-word (the full name is the item's title and the link's label). Re-checked on
  8100 on Sabah FA v Barcelona (25 Nov; Crystal Palace v Real Sociedad had lost its card): the "not out yet" state as
  served, with D135's `likely` lists (keeper and 10, D136's corrected starts); the confirmed state from both teams' last
  real elevens and benches filled in the browser (no numbers or grid; no announced eleven before 17:00 UTC).

**D135 — Confirmed line-ups for the match page, on demand (25 Nov; backend, for the frontend's D134; owner chose the
plan).** Built behind `SPIX_LINEUPS`, off. It was parked for D136 (owner: fix the substitute flag first, because
the likely elevens count starts); D136's code is in, so the likely elevens are right once its re-mark runs. To turn it
on, the owner adds `SPIX_LINEUPS=on` to `.env` and the website restarts. No migration, no job, and no pick, stored read
or golden fixture changes. Suite: 3,270 passed, plus the 3 known worktree errors (D136's run). The frontend built to
this shape (D134, e2ba598 on frontend).
- One trial request (25 Nov, Sabah FA v Barcelona) confirmed that `/fixtures?ids=` returns a `lineups` key, empty
  before release. A saved `/fixtures/lineups` reply gave the shape: formation, coach, 11 starters with id, name,
  number, position and grid, and the bench.
- Built so far, behind `SPIX_LINEUPS` (off):
  - `services/lineups.py`: in memory, asked only for matches someone opens. It asks from 60 minutes before kickoff,
    every 5 minutes until both elevens are out, once at kickoff, then every 30 minutes up to 150 minutes after.
    Up to 20 matches share a request, with a cap of 400 requests a UTC day.
  - `GET /api/research/matches/{event_id}/lineups`, and the same block in the full match view.
  - The provider call runs between two short gated reads, never inside the gate.
  - The block: `status` (confirmed, not_out_yet or unavailable), `checked_at`, `home` and `away` (each with the
    formation, coach, `start_xi` and `bench`, and each player's Research Area id or null, plus name, number,
    position and grid), and `likely` (each team's keeper plus ten outfield players with most starts in the last 5).
  - 11 tests (`test_lineups.py`).

**D136 — Who started comes from the substitution events (25 Nov; backend, owner; found by the frontend).**
- **The cause is upstream.** Since mid-August 2026, API-Football's own `/fixtures/players` reply says
  `games.substitute: false` for most players who came on: a saved 24 Nov reply flags players with 5, 12 and 20
  minutes as starters. The sync copied the field faithfully.
- **How bad.** Matches with a team showing more than 11 "starters": 1 of 42 in the week of 4 Aug, 26 of 113 by
  31 Aug, 98 of 134 in the week of 14 Sep, and about 75–80% since. Starts counted appearances in:
  - the likely starters and shooters;
  - the "from the bench" marks;
  - player roles and anything else that counts starts.

  No pick reads the flag (only `research.py` and `research_profiles.py` do).
- **The fix.** A substitution event names the player going off as `player` and the one coming on as `assist`. On the
  stored data, the `assist`'s minutes match 90 minus the substitution minute to within 0.4 minutes on average. So:
  - `upserts.mark_substitutes`: a player who came on, or never played, is a substitute; every other player who
    played started. A match with no stored events keeps the provider's flag.
  - The refresh runs it after saving each match's events.
  - `remark-substitutes --since` fixes the stored rows from the stored events, with no provider call.
- **Coverage.** Every finished match of October and November has its events stored. In August and September, 206
  broken matches have none (41 in August, 165 in September): fixing them needs the events fetched (`backfill-events`,
  one request a match), on the owner's yes.
- **A fallback for provider gaps.** On the copy, 59 team-matches in October and November still showed more than 11
  starters. 62 of the 63 extra starters came from substitutions whose `assist` was empty (28) or named a player the
  match's rows lack (34). For those, the player who came on is the team's played starter whose minutes fit the
  match's length less the substitution minute, within 5 minutes, and never the player who went off.
- **On a copy of the database (25 Nov, 00:51), from 1 Aug.** The re-mark covered 785 matches with events and
  changed 12,834 rows (12,776, then 58 more with the fallback). No provider call.

  | Month | Matches | Starters per team, before | Starters per team, after | Subs per team, after | Teams over 11, before → after |
  |---|---|---|---|---|---|
  | May (reference) | 336 | 11.0 | 11.0 | 10.1 | 0 → 0 |
  | Jul | 38 | 14.3 | 14.3 (no events) | 7.0 | 27 → 27 |
  | Aug | 326 | 11.2 | 11.2 (no events) | 10.4 | 22 → 22 |
  | Sep | 364 | 16.2 | 15.4 (11.0 where events exist) | 6.0 | 383 → 325 |
  | Oct | 457 | 19.2 | 11.0 | 10.4 | 717 → 4 |
  | Nov | 289 | 19.1 | 11.0 | 10.3 | 450 → 2 |

- **On the real database (25 Nov, owner: "you can go ahead").** No refresh was running, and each step ran under
  `data_access(writer=True)`.
  - 01:00: `remark-substitutes --since 2026-08-01` changed 12,796 rows in 785 matches in 1.6 s, the same result as
    the copy.
  - Then `backfill-events --since 2026-08-01` made 756 requests and fetched 756 matches (12,425 event rows), with no
    errors and no empty replies.
  - 01:05: `remark-substitutes` again changed 3,330 rows in 193 of 1,541 matches.
  - Starters per team per match: Aug 11.2 → 11.0, Sep 16.2 → 11.0, Oct 19.2 → 11.0, Nov 19.1 → 11.0. Teams over 11:
    Aug 22 → 20, Sep 383 → 32, Oct 717 → 4, Nov 450 → 2 (substitutions the provider records with no player coming on
    who fits).
  - July (38 matches, 14.3 starters per team, mostly qualifiers) is left as it was: it would take about 210 more
    requests, on the owner's call.
- **The 21 Sep–8 Oct "gap" is a break, not lost data (25 Nov, owner approved the check).** The database has no
  fixtures in that window, and the refresh gate was blocked from about 30 Sep to 8 Oct. API-Football agrees, though:
  `/fixtures?league=…&season=2026&from=2026-09-21&to=2026-10-08` returned 0 matches for all 13 covered competitions
  (HTTP 200, no errors). A control week (Premier League, 14–20 Sep) returned 11. There is nothing to fill in. It cost
  15 requests.
- **Nothing to rebuild.** The ranks don't use starts; profiles, match views and likely starters count them live from
  the rows; the stats-questions store doesn't read the flag.
- 4 new tests (`test_substitutes.py`). Suite: 3,270 passed, plus the 3 known worktree errors. 24 JS test files
  pass. Golden check: no changes across 54 fixtures.

**D137 — Why the refresh gate blocked the site on 26–28 Nov and 1 Dec (1 Dec; backend, asked by the orchestrator).**
Findings only; nothing changed. Each fix below is the owner's call.
- **The old pipeline downloads the whole season again on every run.** `legacy_model_refresh` (`pull_season.py`, the
  8 legacy competitions) asks `/fixtures/statistics` and `/fixtures/players` for every finished match of the season,
  every day, with no reuse of what it already has. On 1 Dec that was 120–302 matches per competition: about 2,450
  requests a run (2 per finished match, plus 16 fixture lists). It grows all season, to about 5,500 by May. The
  platform's own incremental sync already stores each finished match's statistics, players and events once
  (12 detail calls on 1 Dec), so these downloads are duplicates. The stage also stops at the first failed fixture
  ("never save a partial season"): one network error among 2,450 requests failed the 26 Nov refresh (UCL
  `/fixtures/statistics`, ConnectionError after 3 attempts).
- **The plan's limit is 7,500 a day** (`x-ratelimit-requests-limit`, from the odds archive's saved headers), not a
  normal day's use. Measured from those headers: a refresh run takes about 2,500 (28 Nov 14:00–15:00 UTC: 7,499 →
  4,974; 30 Nov 20:00–20:32 UTC: 7,031 → 5,752 with the stage still running); a whole Sunday with the Mac awake
  (29 Nov, 07–19 UTC) about 2,000 including the archive's own 1,170. Per job: odds archive 195 a run, every 3 hours
  while the Mac is awake; worker one fixture list per league and day, plus one odds call per match and the
  standings; fixture schedule 13 a run, at most every 6 hours; measurement at most 20 a run (3,307 in its whole
  log); website live status and line-ups at most 400 each a UTC day; phase6-shadow none (failing on "Python
  environment changed"); true close uses OddsPapi.
- **1 Dec: the limit was reached at 14:45 UTC.** That run had used about 2,050 requests (sync about 25, then EPL to
  UEL in full, then UECL team stats to 172 of 302), so about 5,400 had been used since 00:00 UTC. No local log
  accounts for them: the Mac slept for most of the day, the worker ran only around 01:50 UTC and from 13:36 UTC,
  the odds archive did not run at all, and the 30 Nov run's downloads ended by 21:35 UTC on 30 Nov. The owner
  should check the API-Football dashboard (requests by day) and whether the key is used anywhere else. Nothing on
  this Mac counts requests per job; a per-process tally from the remaining-requests header in `football_http`
  would answer this next time.
- **27 Nov: a measurement step cut short by sleep failed a refresh that had finished its data.** The incremental
  sync runs a settlement measurement at its end (`cli.py`, after `refresh`). The Mac slept, the measurement's
  50-second deadline ran out before it asked the provider anything, and it was saved as `partial` with
  `error: DeadlineExpired, busy: True`. `MeasurementRuntime.status()` maps any latest `partial` to `error`,
  `platform_health` passes that on, exits 2, and the refresh accepts only 0 or 1. So the whole refresh failed and
  the marker stayed for about 51 hours. The measurement's own code already calls `busy` "a slow database, not a
  failure" (ops alerts treat it so); health does not.
- **The 55-minute hold.** `refresh-season` holds the exclusive gate, and the marker, for the whole run. The 37
  minutes of `legacy_model_refresh` write only `Output/` and the referee files, not `platform.db`. The worker reads
  team profiles from the document store that `canonical_kb_refresh` rebuilds, and the legacy features through the
  feature snapshots. A read made before those stages finish uses yesterday's profiles, as every read before the
  refresh already does, so it is staler but not wrong. Nothing in the website or the worker needs either stage
  before reads can resume.
- **Ipswich v Aston Villa (28 Nov): the corners figure is from another model than the chance.** A corners option's
  chance is the bookmakers' consensus (`fair_prices._entry`, devigged median), but "Spix expects about X corners"
  (`recommendations.why`) and `story.corners_expected` (`pick_evidence_service._corners`) read the corners
  projection of the read (`results["corners"]["projection"]["value"]`), the statistical model, which is not
  anchored to the market. Goals are consistent: both their chance and their figure come from the market goal model.
  At 7.9 corners expected, Over 7.5 would be about a coin flip, not 72%. The engine stores no market-implied corners
  average today, so the line needs one derived from the corners lines or different wording.
- **Proposals, for the owner:**
  1. *Budget (largest effect):* build the legacy per-match files from the platform's stored statistics, or fetch
     only matches not already in `Output/`. That takes the refresh from about 2,500 requests to under 100, and one
     network error no longer fails it.
  2. *Measurement:* a `partial` run with `busy: True` counts as `warn` in `MeasurementRuntime.status()`, so it
     cannot fail the refresh. A real provider or database error still does.
  3. *Hold:* run `legacy_model_refresh` outside the exclusive lock (it does not touch `platform.db`), keeping the
     gate and the marker for the stages that write the database. That cuts the hold from about 55 to about 18
     minutes. Clearing the marker earlier would need the later stages to run as their own gated steps.
  4. *Corners:* use a market-implied corners figure in the "why" line and the story, or drop the number for corners.
  5. *Count requests:* keep a per-job daily tally from the remaining-requests header.
- **2 Dec (orchestrator): the 1 Dec limit was most likely the plan lapsing, not 5,400 unknown requests.** From 1 Dec
  17:15 local (15:15 UTC), every refresh try was refused at `/fixtures` with "Free plans do not have access to this
  season, try from 2022 to 2024": the account had fallen to the free plan, which allows 100 requests a day. The
  14:45 UTC "request limit" answer is what that limit gives after a run's 2,050 requests, so the count of 5,400
  unexplained requests, worked out against 7,500, no longer holds. `.env` last changed on 25 Nov, so the key was the
  same. The same free-plan answers appear in the worker and refresh logs on 30–31 Oct, so the plan does not renew
  by itself.
  - The Mac then slept on battery with its lid shut (the charger was not detected) and skipped the 07:15 run and the
    hourly tries. The first try with the lid open, at 13:27, failed on the free plan again.
  - The owner renewed the plan and plugged in on 2 Dec. The refresh ran 13:37–14:09 local and succeeded (31
    minutes), clearing the marker after about 46 hours (from 1 Dec 16:15).
  - D138's first run (backend's count): the legacy step took 423 s (about 2,190 s before) and about 410 requests
    (about 2,450 before). 364 of its 389 match downloads were European matches the provider has no statistics for,
    asked once and stored as empty.
  - If the plan is monthly, the next lapse is about 2 Jan 2027.
  - Proposal, for the owner: the refresh's Telegram alert names a free-plan or request-limit answer in plain words,
    so a lapsed plan is seen at once.

**D139 — A measurement run cut short by sleep is a warning (1 Dec; backend, owner approved D137's proposal 2).**
`MeasurementRuntime.status()` now reads a latest `partial` run whose report says `busy: True` (out of time before any
provider call: the Mac slept or the database was slow) as `warn`, not `error`. `platform_health` therefore returns 1,
which the refresh accepts, instead of 2, which failed the 27 Nov refresh after all its data stages had finished. A
partial run with a real error (provider, budget, database) still reads as `error`. 2 new tests in
`test_measurement_cycle.py`. Suite: 3,272 passed, plus the 3 known worktree errors. Golden check: no changes across
54 fixtures.

**Note (1 Dec, low priority, backend): phase6-shadow is failing.** Every run since at least late November ends with
`{"status": "failed", "reason": "Python environment changed; review before further capture"}`. It makes no
API-Football calls and nothing live reads it. Not fixed: waiting for the owner's OK.

**D138 — The legacy season scripts download only what they don't already have (1 Dec; backend, owner approved D137's
proposal 1).** All 16 legacy collectors (team and player stats, the 8 legacy competitions) now go through
`Scripts/legacy_fixture_cache.py`. Each keeps the rows it built for each match in `.fixture_cache_<team|player>_<season>.json`
beside its outputs and downloads only: a match it has never stored; a match stored within 48 hours of kickoff, once
more after that (the provider corrects statistics, player ids and minutes after the final whistle); and a match the
provider had no statistics for, while it is under 14 days old. Rows come back in the fixture list's order, so the
saved files are the same as a full download's.
- *One failed match no longer fails the step.* It keeps the rows already held, or is left out and tried again next
  run. After the daily request limit, nothing more is asked in that run. Each script prints `[legacy cache] <league>
  <kind>: N downloaded, N reused, N failed [ids], N without statistics` and writes the same to
  `.fixture_cache_<kind>_<season>.status.json`. The fixture list itself (1 request per script) still fails the
  script when it cannot be fetched. `preserve_fixture_coverage` is unchanged.
- *The switch costs no season download.* The first run seeds the cache from the season's saved per-match file. Player
  rows carry only the match name, so a name used twice in a season is not seeded (none today). Seeding rebuilds team
  figures from the provider evidence each row carries, and gives player whole numbers back their int type, because the
  saved table loses both ("-0.00" came back as 0.0, and 14 as 14.0).
- *Proof on a copy, no downloads:* the 80 files of this season's legacy outputs were copied, and all 16 scripts were
  run on the copy with every download refused and the fixture list taken from the saved files. All 80 files came out
  byte for byte identical. The 135 refused downloads are what the first real run will ask once: 132 European
  qualifiers the provider has no player statistics for, plus 3 matches inside their 48 hours.
- *Requests:* about 16 fixture lists plus 2 per new match and 2 per match settling: roughly 70 a day on average, up to
  about 130 on the day after a full weekend (Saturday's re-check plus Sunday's new matches), against about 2,450
  before. The first run adds the 132 one-off qualifiers. Lowering the settling re-check would keep every day under 100
  but miss late provider corrections; the owner can choose.
- 12 new tests (`test_legacy_fixture_cache.py`); `test_refresh_safety.py`'s collector test now checks that all 16
  scripts skip a failed match and save the rest (it used to check that they stopped). Suite: 3,284 passed, plus the 3
  known worktree errors. Golden check: no changes across 54 fixtures.

**D140 — The legacy step runs before the refresh takes the board's gate (1 Dec; backend, owner approved D137's
proposal 3).** refresh-season now runs `legacy_model_refresh` first, with the board open, and only then takes the
board's gate and its marker for the stages that write the platform database: sync, feature snapshots, canonical
documents, research ranks, the stats file, home wins, health. The legacy step downloads from the provider itself and
never opens the platform database (checked: no script in its chain imports the platform code). On 1 Dec it took
about 37 of the gate's 55 minutes, but most of that was the season download that D138 removes, so the shorter hold
mostly arrives with D138 anyway. What D140 adds for good is robustness: a failed legacy step no longer closes the
board, and a heavy download day (the first run after D138, a long weekend) no longer lengthens the hold.
- *One run at a time.* A new lock (`platform.db.season-refresh.lock`, never waits) covers both phases, so a second
  refresh-season stops at once instead of starting a legacy step beside the first. The `--if-due` attempt is given
  back, as when the gate is busy.
- *A failed legacy step no longer closes the board.* The database stages still run (the feature snapshots then import
  the previous Output/ files, as before the run). The run still reports a failure, so the hourly retry and the
  Telegram alert happen as today, but the marker is cleared. A failed database stage keeps the marker, as before,
  also when the legacy step failed too (decided from the database stages' own results; orchestrator review).
- *What could read half-written legacy files while the board is open:*
  - the referee files (`referee_profiles.json`, `fixture_referee_map.json`, `fixture_referee_detail.json`): the
    Match Read worker reads them for the referee adjustment, and a half-written file read as "no profiles" without
    an error. They are now written to a temporary file and swapped in whole;
  - the document store (`Index/documents.sqlite3`): loaded in transactions of 1,000 documents. A read during the
    load can take one team's profile from today and the other's from yesterday; each document is whole, and played
    matches' documents are never rewritten. Accepted: the load takes seconds, and the next cycle reads again;
  - Output/ and `Index/normalized_*.json`: nothing live reads them. Only the legacy chain itself and the gated
    `build-features` stage, which runs after it, do.
- Order change: the plan now lists the legacy step before the platform sync. Neither uses the other's output.
- 9 new tests (`test_refresh_outside_gate.py`); the plan-order test is updated. Suite: 3,293 passed, plus the 3
  known worktree errors. Golden check: no changes across 54 fixtures. No migration, no `.env` line, no website
  restart: the next scheduled refresh picks it up.

**D141 — The corners figure comes from the bookmakers' lines, as goals do (1 Dec; backend, owner approved D137's
proposal 4).** The Most likely corners "why" line, the story's `corners_expected` and the match figures (`metrics.corners`,
the Research Area's match view) showed Spix's statistical corners number, which is not anchored to the market. They now
show the average the bookmakers' corners lines imply. Display only: no pick, chance or price changes (golden check
unchanged).
- *How:* under the full market anchor (live since 3 Nov), each corners read stores every half line's consensus fair
  chance of Over (`context.market_anchor.lines`, D35). `match_read_metrics.market_corners` finds the average whose count
  distribution, with the read's own spread (its variance over its mean), comes closest to those chances (4 ms a read).
  `metrics.corners` then says `"source": "market"`, as goals do.
- *Which case applies:* the market figure whenever the read holds at least one priced half line. Spix's statistical
  number stays only where none exists: reads made before 3 Nov, and reads made before the bookmakers open corners
  (usually 1–2 days before kickoff). Those keep the old figure, with its season and recent baselines and no `source`.
- *Before/after on real prices:* the 54 golden fixtures (17–18 Oct), replayed under today's live switches without the
  database. All 54 have lines. The market figure averages 0.23 corners above the statistical one, with large single
  gaps: Eredivisie 1552191 6.8 → 10.7; SuperLig 1584430 6.8 → 9.1; LaLiga 1570416 7.5 → 9.3; Championship 1563207
  12.9 → 11.0; EPL 1557430 10.5 → 10.2. Ipswich v Aston Villa (28 Nov) and recent reads wait for the gate to reopen
  (marker since 1 Dec 16:15).
- The briefing's fact pack gets the market figure too, without the season and recent baselines, as for goals.
- Cards are built when served, so after the merge every stored read shows the new figure once the website restarts.
  Before-kickoff copies already saved keep theirs.
- *Speed (orchestrator review):* a served board card asks for the figure three times (the metrics panel twice, the
  block once), about 12 ms a card. Each set of lines is now fitted once per website process and kept (up to 4,096).
  On the 54 golden cards: 231 ms the first time a board is served, then 5 ms a refresh. New reads are fitted as they
  arrive. The board's real endpoint is to be timed on 28 Nov once the gate reopens.
- 6 new tests (`test_corners_market_figure.py`). Suite: 3,299 passed, plus the 3 known worktree errors. Golden check:
  no changes across 54 fixtures.

**D142 — No Value pick published since 18 Nov: the price check fails (2 Dec; orchestrator finding, backend to
diagnose).** Found while checking why the 30 Nov scorecard (run by hand on 2 Dec) is identical to 23 Nov's.
- `published_recommendations`: the last release was on 18 Nov. From 19 Nov every Match Read is `no_bet`, about 1,300
  reads, against 29 of 254 `recommended` on 17–18 Nov. Most likely is not affected; the Value list has been empty.
- The selector still chooses picks (105 times in 120 reads from 28 Nov to 1 Dec). Each one then fails the price
  check before publication (`context.price_confirmation`: `not_confirmed`, reason `history_error`), which fails
  closed.
- Price checks by day: 34 confirmed on 17–18 Nov, and the first `history_error` on 18 Nov 04:12 UTC. From 20 Nov
  none was confirmed: 802 `history_error`, 147 `bookmaker_not_carried`. Still failing on 1 Dec at 14:09 UTC, after
  the 1st, when the quota is thought to reset.
- No alert fired (`Index/ops-alerts/oddspapi.json` has sent nothing). The scorecard showed it only as no new picks.
- The backend diagnoses it read-only: what the error wraps; whether it is OddsPapi's quota, plan, key or API; the
  smallest fix; and whether that fix changes published picks under the stage rule. No OddsPapi call without the
  owner's OK.
- *Backend diagnosis (2 Dec, read-only, no OddsPapi call):*
  - `history_error` is any `OddsPapiError` from `/v4/historical-odds` other than `NOT_FOUND`: an HTTP status other
    than 200 or 429, a 429 still there after 3 tries, or a network error (`ConnectionError`, `ReadTimeout`). The
    price check keeps only the reason, and nothing is logged, so which of these it was is not recorded anywhere.
  - Not the quota, the key or the network. `/v4/historical-odds` is free and never counted. The price check's
    billable `/v4/fixtures` lists kept succeeding through 30 Nov 21:34 (its cache), with the same key. The true close
    read `/v4/historical-odds` successfully until 22 Nov 19:46 (Pinnacle and 1xbet, after kickoff), and its last run
    shows 250 requests left: the free plan's 250 a month, reset on the 1st.
  - What differs: the price check asks for the history before kickoff, with `fresh`; the true close asks after it. No
    code change touched either path between 10 and 25 Nov. The likeliest cause is that OddsPapi changed what
    `/v4/historical-odds` serves for matches not yet played, or rate-limits it, from about 18 Nov. Not yet proved.
  - The alert stayed silent because it needs at least 5 faults in one day that are also most of that day's checks,
    and its state keeps only today (3 so far). Whether earlier days tried to send is not recorded.
- *To settle it:* (a) record the error's code and HTTP status in `price_confirmation` (a code change; no extra
  request, since the worker makes these calls anyway, and no pick changes), or (b) one free `/v4/historical-odds`
  call for an upcoming match, owner's OK (0 of the quota).
- *(a) built (2 Dec, backend; the orchestrator approved it, no pick changes):* a failed OddsPapi request now leaves
  `error: {kind, status, code}` on the pick's `price_confirmation` record (`history_error` and `fixture_list_error`),
  plus one warning line in the worker's log. Only the error's class name, HTTP status and OddsPapi code are kept, never
  its text, because a `requests` error's text holds the URL and so the key. A code that is not a plain word is
  dropped. `_histories` now also catches `BudgetExceeded`, so it reads as `history_error` instead of breaking the read.
  6 new tests, including that a key in the error's text never reaches the record or the log.
- *The alert did not stay silent (2 Dec).* `Index/ops-alerts/oddspapi.json` is the OddsPapi quota alert. The price
  check's alert is `price-confirmation.json`, which keeps only today. In the stored reads the rule (at least 5 faults,
  and most of the day's checks) held every day from 21 Nov (for example 24 Nov: 133 of 151; 29 Nov: 220 of 275).
  Replayed in a scratch folder, the hook tries to send from the 5th fault. Today's state reads `"alerted": true` at
  14:23 (23 checks, 21 `history_error`). The worker's log shows no failed delivery since 3 Nov. So one message a day
  most likely reached the owner's Telegram from 21 Nov; there is no record to prove it for earlier days. Not a bug.
- *The code (2 Dec, 15:05, first check after the merge):* `OddsPapiError status 403 code RESTRICTED_ACCESS` on
  `/v4/historical-odds` (fixture 1584489, both requests). OddsPapi refuses our key the price history; it is not a
  rate limit or a timeout. Their terms allow ending access at any time without notice (tracker, 19 Oct). The true
  close reads the same endpoint, and its last stored success is 22 Nov 19:46, so Pinnacle's true close has most
  likely not been recorded since.
  - No code-only fix brings it back. Live odds (billable) would need one request per match with a pick: 513
    matches over 21 active days since 3 Nov, about 24 a day, so about 730 a month against the free 250 (about 50
    of which go to fixture lists). They do not fit.
  - Options: (1) the owner checks the OddsPapi account and asks them why, optionally after one free
    `/v4/account` call (0 quota, owner's OK); (2) a paid plan (Normal tier about 5,000 requests a month, priced
    per bookmaker, tracker 20 Oct); (3) confirm the price from API-Football's own odds at the 60-minute read
    instead. (1) and (2) restore stage 4 as approved. (3) changes how Value picks are checked, so it is a change
    to published picks and needs its own stage week.

**D143 — Bet tracker on Telegram: backend build (2 Dec; owner asked for it, D-number from the orchestrator).**
The frontend's plan (1 Dec, https://claude.ai/artifact/KTVRQbk6N1ZJ3vcS8nDfz4): a member saves a bet, Spix follows its
matches live and Telegram tells them when a leg is won or lost. Backend plan:
`docs/superpowers/plans/2026-12-02-bet-tracker-backend.md`. Changes no published pick; `SPIX_BET_TRACKER` off; messages
go to an outbox and the log only (no Telegram send, no launchd install, no restart). Cyber builds the bot and is on
hold until the owner says go; the frontend starts with mockups.
- **The owner's decisions (2 Dec evening, through the orchestrator):**
  1. Spix's markets only.
  2. A free account tracks 1 bet at a time; paid is unlimited.
  3. Decisions only by default. "Every update" is on only when a member turns it on.
  4. The bot is named SpixTracker. Its username must end in "bot", e.g. `@SpixTrackerBot`; the owner creates it with
     BotFather later.
  5. 2,000 API-Football requests a day for now, with an alert at 80%. The cap is the setting
     `SPIX_BET_TRACKER_DAILY_CAP`, not a constant, and it will change as Spix scales.
  6. The owner alone on the Mac for now; members after the server move.
- *Task 1, leg rules (`services/bet_tracker_rules.py`).* Counted from scratch on each `/fixtures` answer: 90-minute
  goals (`score.fulltime` once extra time starts), cards on Spix's count from the events (yellow 1, red 2, at most 3
  per player, players only, minutes up to 90 with stoppage time, a cancelled red taken off), corners from the
  statistics (unknown without them or after extra time). An Over is won early and an Under lost early only once
  `asian_outcome` says so outright; a half win at a quarter line waits. Both teams to score is decided when both
  have scored; result and handicap only at full time. Corners wait for settled statistics. Postponed waits; called
  off is void, with the owner's note "Called off: most bookmakers void this leg." (2 Dec, replacing "check your
  bookmaker"). 22 tests.
- *Task 2, the store (`services/bet_tracker_store.py`).* `Index/bet_tracker.db` (WAL; `SPIX_BET_TRACKER_DB` overrides
  the path, and the tests point it at a temporary folder). Bets and legs read back as `bet-tracker.v1`, only for their
  own account. The outbox has a unique key per change, so the same change seen twice is queued once. Of a bet's live
  messages only the newest is handed out. Held messages (mute, pause, quiet hours) wait for one summary. A failure is
  recorded as a short code, never as text. Settings default to decisions only. The tests pin `SPIX_BET_TRACKER` off.
  9 tests.
- *Task 3, messages (`services/bet_tracker_messages.py`).* Between two readings of a bet:
  - **Decisions only (the default):** a leg won or lost early ("won whatever happens next"), full time with that
    match's legs and the bet's record, the bet finished, a correction when a decided leg reopens, and "can't follow"
    once.
  - **Every update:** adds progress ("3 of 4. 1 more needed.", or the score) and a correction when a count goes down.
  - **One poll, one notification:** a poll's pings for one bet go out as one message. The live message lists every
    leg, kickoffs in London time, and gets a new key only when its text changes.
  - **Held pings:** pause and quiet hours hold them, then one summary follows.
  - **Wording:** cards say "on Spix's count". A test checks that no message mentions odds, prices, cash-out,
    bookmakers or "unlucky".

  9 tests.
- *Task 4, the tracker job (`services/bet_tracker.py`, `python -m Scripts.data_platform bet-tracker`).*
  - **What it asks:** a cycle every 30 s. A match is followed from 5 minutes before kickoff while one of its legs is
    undecided, at most once a minute, 20 matches to a `/fixtures?ids=` request (the live status's own request).
  - **Grading:** corners are graded once two polls after full time agree. A match with no answer 6 hours after
    kickoff is closed as "Spix lost track of this match".
  - **Cap:** its own, `SPIX_BET_TRACKER_DAILY_CAP` (default 2,000). The owner is told at 80% and at the cap.
  - **Delivery:** a muted bet gets only its silent live message. A blocked bot (`stop_delivery`) drops whatever was
    waiting. Every queued message is also written to the log. Errors are logged by type only.
  - **Off by default:** with `SPIX_BET_TRACKER` off the command exits at once. `--db <file>` runs it on a scratch
    file for a dry run.
  - **launchd:** `Scripts/ops/bet_tracker.plist.template` (under `caffeinate -i`, restarted only after a crash) is
    not installed.

  12 tests.
- *Task 5, routes (`web_app/routers/bets.py`, mounted in `api.py`).* 404 while `SPIX_BET_TRACKER` is off; signing in
  is required.
  - **The routes:** `POST /api/bets` saves the slip's legs, and `GET /api/bets` lists bets (`?status=`).
    `GET/PATCH/DELETE /api/bets/{id}` reads, renames, mutes or stops one bet. `GET/PUT /api/bets/settings` holds the
    member's settings.
  - **Refused:** legs Spix can't follow, a duplicate leg, an unknown match and a finished match.
  - **The match's details:** copied from the stored schedule inside `read_gate()`. While the refresh writes, the
    slip's own details are used.
  - **Free and paid:** a free account follows 1 bet at a time, a paid one any number (owner to confirm).
  - **Updates:** a bet's page lists its messages so far, the frontend's "Updates so far" (asked 2 Dec).
  - **Ownership:** bets are visible only to their own account.
  - **Note:** the stored schedule says "NS" until the next morning, so a match finished today is still accepted and
    is graded on the tracker's first answer.

  10 tests.
- *Task 6, replay (`Scripts/ops/bet_tracker_replay.py`).* The method:
  - **What it replays:** the 20 latest finished domestic matches with stored events (29 Nov to 1 Dec), fed minute
    by minute through the real tracker on a scratch file.
  - **Legs:** 13 per match, every update on.
  - **Corners:** spread evenly over the minutes, because live corners are not stored.
  - **Reference:** final grades are checked against `home_wins.grade` on the stored full-time score and corners.
  - **Database:** it reads `platform.db` once, inside `data_access()`.

  **Result: 220 of 220 graded legs agree.** Cards have no stored reference on Spix's count. Own goals: the event's
  team is the team the goal counts for, which matches the stored scores. Two fixes came out of it, each with a test
  that failed first:
  - a handicap or result leg whose margin fell when the other side scored got a "correction" (Ipswich +0.25 at
    Coventry). Corrections on a falling count are now for goals, cards, corners and both teams to score only;
  - the feed booked a player with no id (Espanyol v Getafe, 11'). Such a card now counts as its own player, where it
    used to be skipped.

  The report is written to the folder given with `--out`, never committed. 2 replay tests (they passed at once: they
  pin the tool, not new behaviour).
- *Fixes after the owner picked the screens (2 Dec).*
  - **The slip's switch:** it turns tracking on and off before a bet is placed (option B), so `DELETE` now removes a
    bet none of whose matches has kicked off, with its messages, and answers `{id, deleted: true}`. Once a match
    has started, the bet is stopped and kept, as before.
  - **The live message:** it starts at the first kickoff, as the plan says, instead of when the bet is saved.
  - **Naming:** members name their bet when tracking starts; an empty name falls back to the day (frontend), so the
    optional `name` covers it.
  - **Awarded matches:** an awarded match (AWD, WO) reads the owner's wording "Awarded without a full match: Spix
    can't settle this leg."
  - **Corners before the statistics arrive (found in the live dry run, 2 Dec):** in Real Sociedad v Real Madrid,
    `/fixtures?ids=` carried the events from kickoff but no statistics until about 15'. The tracker had told the
    member "Spix can't count corners for this match" at 5' and then counted them anyway. Missing statistics now mean
    "not yet" until 45'; only at half time or later is a corners leg one Spix can't count. 2 tests.
- *Live dry run, 2 Dec (10 matches, 18:00–22:29 UTC, scratch file, log only).* The setup: one bet per match with
  6 legs (cards, corners, goals, both teams to score, result, handicap), every update on.
  - **Outcome:** all 10 bets finished: 31 legs won, 5 half won, 24 lost, none left open. 408 API-Football requests
    in total, one per minute for each batch of matches in play. No request failed.
  - **Phase-0 check:** one `/fixtures?ids=` answer carries the events and the statistics together. The statistics
    can start late, about 15' in Real Sociedad v Real Madrid (fixed above).
  - **How far corners run behind:** this cannot be measured from the feed alone. Every match's corners were settled
    within 2 polls after full time.
  - **The feed's corners can go back down:** Man City v Leeds went 8 to 7 at 21:03 and 7 to 6 at 21:12 (UTC). A
    corners leg is now decided early only when two answers in a row agree, so a "won" cannot be followed by a
    correction. That costs about a minute. 1 test. The replay still agrees on 220 of 220 legs.
  - **The other corrections** were a goal taken back in Aston Villa v Everton (29'), sent to every-update members
    only.
  - **The live message** is edited about once a minute per bet while a match is on (876 edits for 10 bets).
- *The owner's own bets, 2 Dec (real tracker and bot, switched on by the owner in the evening).* Bet 1 ("2.8", 4
  legs) and bet 2 ("Tonight test", 4 legs, added by the backend through the Store on the orchestrator's request)
  both finished with every leg won. Telegram got 3 "won", 2 full time, 2 finished and 287 live edits, all sent,
  none failed. 163 requests.

  2 tests.

**D143 phase 3 (bot, cyber) — the SpixTracker bot (owner said go on 2 Dec; logged under D143 by the orchestrator).**
Plan: `docs/superpowers/plans/2026-12-02-bet-tracker-bot.md` (6 tasks). The bot links a member's Telegram chat to their
account and delivers the tracker's outbox. `SPIX_TELEGRAM_BOT` off; nothing sent to Telegram, no launchd install, no
restart. The owner still has to create the bot with BotFather and add `SPIX_TELEGRAM_BOT_TOKEN=<token>` to `.env`.
- *Task 1, link store (`web_app/telegram_links.py`).* Its own file, `Index/telegram_bot.db` (WAL;
  `SPIX_TELEGRAM_BOT_DB` overrides it, and conftest points it at a temporary folder). One-time codes are random,
  stored only as SHA-256, last 10 minutes and work once; a new code cancels the account's earlier ones, at most 5 an
  hour. One chat per account and one account per chat: a chat already linked elsewhere is refused, and linking from a
  new chat moves the link. Unlinking deletes the chat id and its live-message ids. Conftest starts
  `SPIX_TELEGRAM_BOT` and `SPIX_TELEGRAM_BOT_TOKEN` empty. 10 tests.
- *Task 2, link routes (`web_app/routers/telegram.py`, mounted in `api.py` beside the bets routes).* 404 while
  `SPIX_TELEGRAM_BOT` is off; signing in is required. `GET /api/telegram` says whether the account is linked and since
  when, never the chat id. `POST /api/telegram/link` gives a `https://t.me/<bot>?start=<code>` link that lasts 10
  minutes, with the privacy line; a sixth code within the hour is a 429. `DELETE /api/telegram/link` deletes the link
  and calls the tracker's `stop_delivery`. The bot's username is `SPIX_TELEGRAM_BOT_USERNAME` (not a secret; default
  `SpixTrackerBot`). 6 tests.
- *Task 3, Telegram client (`web_app/telegram_bot/client.py`).* httpx, plain text, link previews off. A failure is a
  `TelegramError` with a short kind (blocked, chat gone, rate limited with Telegram's wait, not modified, message
  gone, bad request, unauthorized, server, network) and no chained exception, since every request URL holds the
  token. httpx logs each URL at INFO, so its loggers are held at WARNING; a test checks no log line carries the token.
  7 tests.
- *Task 4, commands and buttons (`web_app/telegram_bot/commands.py`).* `/start <code>` links the chat and calls the
  tracker's `start_delivery`; a bad code says why (expired, used, unknown, or the chat is on another account: "/unlink
  first"). `/bets` sends each tracked bet's legs (the tracker's own live lines) with a Mute or Unmute button,
  `/settings` switches decisions only or every update and quiet hours 23:00–08:00 with buttons, `/pause` holds
  messages for 2 hours, until 08:00 London or until `/resume`, and `/unlink` deletes the link and stops delivery.
  `/help` names Spix's card count, the privacy line, 18+ and GamCare. An unlinked chat gets one line pointing to My
  bets; a group gets a refusal. A button acts only on the pressing chat's own account, and a mute only on its own
  bet. A test checks no reply mentions odds, prices, cash-out, bookmakers or "unlucky". "Open in Spix" waits for a
  public address. 15 tests.
- *Task 5, sender (`web_app/telegram_bot/sender.py`).* Reads the outbox only through the tracker's store. A ping is a
  new message with sound. A bet's first live message is sent silently with a Mute (or Unmute) button and its id kept
  in `telegram_bot.db`; later ones edit it, an unchanged edit counts as sent, and a live message that is gone is sent
  again. No linked chat: failed `not_linked`. Blocked bot or deleted chat: failed `blocked`, the link removed,
  `stop_delivery` called, and the member's other messages that round left dropped. A refused message: failed
  `bad_request`, and the round goes on. Rate limit, network, server or a refused token: the message stays queued and
  the round ends, with Telegram's wait. Pacing: 1.1 s between messages to one chat, at most 20 a second. 13 tests.
- *Task 6, the bot job (`web_app/telegram_bot/runner.py`; `PYTHONPATH=Scripts .venv/bin/python -m web_app.telegram_bot
  [--once | --check]`).* Off unless `SPIX_TELEGRAM_BOT` is on (exits 0). No token: exits 2 naming the setting, never a
  value. Each cycle long-polls Telegram for up to 5 s, answers the commands, then sends one round of the outbox. The
  update offset is saved after each update, so a failing one is skipped, not repeated. Rate limited: waits Telegram's
  time; network or server trouble: 2, 4, 8… up to 60 s; a refused token stops the job (exit 3). `--check` makes one
  `getMe` call and prints only the bot's name, for the owner once the token is in `.env`. No launchd file: the
  orchestrator adds one when the owner says so. 8 tests.
  - **Still to do before members:** the owner creates the bot with BotFather and adds `SPIX_TELEGRAM_BOT_TOKEN=<token>`
    (and, if the username is not `SpixTrackerBot`, `SPIX_TELEGRAM_BOT_USERNAME=<name>`) to `.env`; a launchd job;
    "Open in Spix" buttons once the site has a public address; the privacy policy (cyber's GDPR work) names the chat id.

**D143 follow-up (30 Dec; owner; frontend): the Tracked tab is called "Tracking"** in the top bar, the phone menu, the page's
title and the slip's two lines. Words only: the address `#tracked` and the code's names stay. app.js `tracking-20261230a`.

**D143 phase 4 (frontend): the slip's switch and the Tracked page (owner said go on 2 Dec).**
The owner chose from the mockups (https://claude.ai/artifact/9xHwbHpaEreXiddNytZvyh, version 7):
- the switch at the top of the slip (option B);
- legs open with meters (option A);
- the tab named "Tracked";
- the member names the bet; if left empty, it gets the day ("Wednesday night").

Plan: `docs/superpowers/plans/2026-12-02-bet-tracker-frontend.md`. The Telegram connect and settings screens wait for
their own go. No published pick changes. Hidden while `SPIX_BET_TRACKER` is off.
- *Task 1, helpers (`app.js`, pure render helpers).* Drawn from `bet-tracker.v1`:
  - a leg's chip, meter and line in each state, including a live leg with no count yet (greyed boxes, "Waiting for
    the first corners figures", never 0) and the server's notes as they come;
  - the bet's summary;
  - the default name (London day, "night" from 17:00);
  - the API's errors;
  - the slip's legs as the POST body (none from the older lists);
  - the slip's row, a bet, the list, the detail with updates newest first, and the empty states.

  No price, payout or bookmaker link. `test_bet_tracker_web.js`.
- *Task 2, the slip's switch.* "Follow these legs" under the slip's title, shown while `/api/bets` answers.
  - Signed out, tapping it opens sign-in. On, it posts the slip's legs with their match details and the day as the
    name; the name field renames the bet.
  - A leg added or removed before kickoff replaces the bet. After a kickoff, or when the slip is cleared, the bet stays
    followed.
  - The free limit and other refusals show the server's words. Legs from the older lists can't be followed.

  Checked on staging (8100) with throwaway users and tracker files, on Spurs v Fulham, Bayern v Paderborn and
  Bologna v Roma.
- *Task 3, the Tracked page.* A "Tracked" tab (with the count of live bets) and a menu entry, `#tracked`, shown while
  `/api/bets` answers.
  - Live and Finished. Desktop: the list beside the chosen bet; phone: every bet open.
  - Rename in place (empty falls back to the day), Mute only with Telegram linked, and Stop following with an in-page
    Stop or Keep. The page reloads every 60 s while it is open and a bet is live.
  - A leg decided before full time says its minute ("3 goals by 66'", "1–1 at 18'"), never "at full time".
  - Checked on staging with last weekend's real matches (Everton v Liverpool, Sunderland v Spurs, Arsenal v City, Leeds
    v Coventry, Ipswich v Villa) replayed through the real tracker into a scratch file.

  Nothing shows on the live site until the owner adds `SPIX_BET_TRACKER=on`; no restart is needed for this merge.

## How to resume in a new session

1. Read this file, then `git log --oneline` since the last commit listed above.
2. Check the open-items table before starting any step it names.
3. When a finding changes the plan: add a D-entry, move items in the tables, commit with the work.

**Top bar: "Fixtures" renamed "Matchday" (3 Dec; frontend, owner).** Only the label changes: the desktop tab and the
phone menu entry read "Matchday" (the menu line under it now reads "Every match on the board, with its Match Read").
The view's id, `#fixtures` and the routing stay as they were, so old links still open the board. `index.html` only, so
no cache tag moves. JS tests pass. No published pick changes.

**D144. Fixtures tab: every match by day, with a panel in tabs (3 Dec; frontend and backend, owner).** The owner
approved option A (https://claude.ai/artifact/SjD6iD1BNTetfWYnyVozdZ, every row state at
https://claude.ai/artifact/CSKRp9BEwDtoP2QKGCkd4z) and the match panel (https://claude.ai/artifact/SjvesxzBG62prtacqBYqcG)
and asked for it on the website. Their choices: free accounts see everything; the live minute moves every minute (the
backend raises the live cap to about 1,000 requests a day); the day strip runs 7 days back, today and 7 ahead. The
backend builds `/api/fixtures-tab/day/{date}` and `/api/fixtures-tab/match/{event_id}` behind `SPIX_FIXTURES_TAB`; the tab stays
hidden while the day route answers 404. Plan: `docs/superpowers/plans/2026-12-03-fixtures-tab.md` (6 tasks). The new
tab's key is `scores` at `/app#fixtures`, since `fixtures` is the Matchday board's internal key (nothing links to
`#fixtures` today; the board's own url is `/app`). No published pick changes.
- Task 1 (frontend): `fixtures-tab.js` and `.css` draw a row in every state (not started, line-ups named, live with
  the minute and stoppage time, half time, full time with the winner, the price that came in and picks won, red cards,
  interrupted, called off), the day strip, league groups, search, the empty day and the merge of a live poll. Not
  loaded by any page yet. `test_fixtures_tab_web.js`; all JS tests pass.
- Task 2 (frontend): the "Fixtures" tab after Matchday (desktop and the phone menu) at `/app#fixtures`, hidden while
  `/api/fixtures-tab/day/{date}` answers 404 (`data-fixtures` on the page). The day strip (7 back, today, 7 ahead), the
  leagues beside the list (a select on narrower screens), team search, and the rows. Polls every minute with `?live=1`
  on today while a match is live or due within 15 minutes (the whole day every fifth time), every 5 minutes otherwise,
  never on another tab or a hidden page; a goal flashes its row for 4 s; a failed poll or a refresh hold keeps the list
  with "Updated HH:MM". Cache tags: `app.js` and the new files at `fixtab-20261203a`. Checked on staging with a
  stand-in route serving the mockup's real 2 Dec matches; the backend's routes are not merged yet.
- Task 3 (frontend): a tapped row opens the match panel, beside the list from 1100 px (the league list gives way to the
  select) and as a full sheet below it, where Back closes it. Its head (league, day, score or kickoff), the called-off,
  stopped and moved notes, and tabs by state. Summary after kickoff: goals and cards by minute, Spix's picks graded with
  the reason in one line ("13 corners", "Palace lost by 1"), the referee, and line-ups only while they are news. Spix's
  read before kickoff: the chances, the goals, both-score, corners and cards figures, the Most likely picks with their
  verdict and Add (the board's leg payload, so "Follow these legs" works), and "Open the Match Read". An open live
  match refreshes with the list. Zoneless backend times are read as UTC. New token `--card-yellow` in `style.css`
  (cache tag `fixtab-20261203b`). Checked on staging against the backend's real samples (backend 5b29d2b).
- Task 4 (frontend): the Stats tab (possession, expected goals, shots, on target, in the box, corners, fouls, yellow
  cards, offsides, saves as two-sided bars; a row both sides lack is left out) and the Prices tab (the result prices over
  time on a log scale, then result, goals, both-score and corners with the first price seen, the price before kickoff
  or now, and the move: ▼ shortened, ▲ drifted, worked out on the two-place prices shown; after full time the outcome
  that came in is marked). Cache tag `fixtab-20261203c`.
- Task 5 (frontend): the Form tab (each team's last 10 before this match as a W/D/L tally and the last 5 as rows, @ for
  away; head to head since 2023 counted from the panel's home side, with each meeting's corners and cards) and the
  Line-ups tab (the shared line-ups section of the match page and Team news, so most starts over the last 5 until the
  elevens are named), both from `/api/research/matches/{event_id}`, with a loading line and a plain line when it is
  missing. Dates use fixed month names ("1 Sep 24"). Cache tag `fixtab-20261203d`.
- Task 6 fix (frontend): times follow the reader's own time zone, as Matchday and the match page show kickoffs (the
  end-to-end check found Spurs v Fulham at 20:00 in the tab and 22:00 on the match page for a reader in Bucharest).
  Days are still the backend's UTC days, so a kickoff after local midnight sits on the day before. Cache tag
  `fixtab-20261203e`.
- Task 6 (frontend): end to end on the real website (8100, switch set inline) with the backend's routes: Sat 5 Dec's
  45 matches (45 reads out), Chelsea v Liverpool's read with Add, Chelsea v Palace's Summary, Open the Match Read
  lands on the match page; with the switch off the route answers 404 and the tab stays hidden. The frontend build is
  done. To go live: merge, restart the website; `SPIX_FIXTURES_TAB=on` is already in `.env` (checked set and on,
  not read). Live minutes need the `fixtures-live` job running (no launchd file yet); without it the rows keep the
  stored values until the morning refresh.
- Owner, 3 Dec (after go-live): Fixtures sits before Matchday in the header and the phone menu. The app still opens on
  Matchday.
- Owner, 3 Dec: line-ups on one pitch, as on Sofascore (mockup https://claude.ai/artifact/3fD9KXZYHctX9az2mDEMQy,
  approved). The shared line-ups section (`lineups.js`/`.css`, so the Fixtures panel, the match page and Team news)
  draws both named elevens on one vertical pitch: home at the top in cobalt discs, away at the foot in white ones,
  placed by API-Football's grid (home columns right to left, away mirrored), surname under each disc, team, coach and
  formation above and below. The Fixtures panel passes the match's events, so yellow and red cards and goals show on
  the discs (own goals left off; a surname two team-mates share gets none). Benches by number, name and line under the
  pitch, beside it when the section is 720 px or wider (a container query, so the 420 px panel gets the narrow
  layout). One team named: its half of the pitch, the other half says it is not named yet, and that team's past starts
  sit beside the bench. Before the elevens: past starts by line (keeper, defence, midfield, attack) with five dots,
  two teams side by side. Surnames on the pitch and the list ("J. van Hecke": "van Hecke"). Substitutions are not in
  the events, so the pitch keeps the starting eleven. Cache tags `lineups-20261203a`, `fixtab-20261203f`.
- Fix, 3 Dec (owner found it): the Fixtures tab reused seven class names that Matchday's fixture search (D126) already
  had (`fx-search`, `fx-row`, `fx-day`, `fx-teams`, `fx-meta`, `fx-main`, `fx-empty`). `fixtures-tab.css` loads after
  `style.css`, so from the D144 go-live Matchday's search box had a second outline and sat on the right, and its
  results list was squeezed into a narrow column (on phones the team names broke mid-word); Matchday's rules also
  reached into the new tab. The tab's names are now its own (`fx-find`, `fx-match`, `fx-daybtn`, `fx-pair`,
  `fx-pmeta`, `fx-listcol`, `fx-nomatch`), and `test_fixtures_tab_web.js` fails if any fx- class the tab styles
  appears in another stylesheet or in app.js. Research Area's search sits in a shadow root and was never touched.
  Cache tag `fixtab-20261203g`.
- Fix, 4 Dec (owner: "the search inside of Matchday still has a double outline"): the double outline was the focus
  style, not the class clash. Matchday's search drew a pale 3px ring outside its cobalt border (since D126), and the
  Fixtures search an outline 1px away from its border. Both now do what the Research Area's search does: the border
  turns cobalt with a 1px outline right on it, one 2px line. `test_fixture_search_web.js` checks both rules. Cache
  tags `search-20261204a` (style.css, fixtures-tab.css).

**D145. Timetable controls: one square look for every row you choose from (4 Dec; frontend, owner).** The owner
found the rounded boxes "give off a vibe of unprofessionalism" and chose, from three rounds of mockups, the timetable
look on every page (https://claude.ai/artifact/BwtUWhN1mhS8QhtrsZTgx5, state "D4 + D5"): day strips become large date
numbers with the weekday under them, grouped into Monday-to-Sunday weeks ("Last week", "This week", "Next week"); every
tab, filter and toggle becomes small capitals with one cobalt bar under the chosen item; no rounded boxes. Display
only. Plan: `docs/superpowers/plans/2026-12-04-timetable-controls.md` (5 tasks).
- Task 1, 4 Dec: the shared pieces. Tokens `--tt-size`, `--tt-weight`, `--tt-track`, `--tt-bar` in `style.css` (they
  inherit into the Research Area's shadow root); `timetable.js` (`ttWeekName`, `ttWeeks`, `ttDayCell`, `ttStrip`;
  every day button gets a spoken label such as "Today, Fri 4 Dec") and `timetable.css`, prefix `tt-` (unused before).
  `test_timetable_web.js`. Nothing draws them yet. Cache tags `tt-20261204a`.
- Task 2, 4 Dec: Matchday and Best Bets. Their shared date strip draws today and the next 6 days as timetable weeks
  (Fri 4 Dec: "This week" 4-6, "Next week" 7-10) and keeps the chosen day in view on a phone (the strip scrolls, not
  the page). The league filter is small capitals with square crests; the match page's market tabs (preview data) the
  same tab look; the search box and its results square. `.date-chip` keeps its class and JS hooks but has no box rule
  left. Cache tags `style.css` and `app.js` `tt-20261204b`.
- Task 3, 4 Dec: Fixtures. The 15-day strip as timetable weeks (27 Nov-11 Dec: last week 27-29, this week 30-6,
  next week 7-11), centred on the chosen day without moving the page; a week's name sticks to the strip's left edge
  while its days are on screen (shared, so Matchday has it too). The league list is square rows on thin rules with a
  cobalt edge on the chosen league; the match panel's tabs (Spix's read, Prices, Form, Line-ups) small capitals with
  the bar; the search and league picker square. Cache tags `fixtures-tab.js`/`.css` `tt-20261204a`, `timetable.css`
  `tt-20261204b`.
- Task 4, 4 Dec: the Research Area. Section tabs (Players, Teams, Referees), the competition filter, season-leader and
  statistic tabs, "Last 10 at a glance", the match view's and the played report's market tabs and the period, venue
  and count toggles are all small capitals with the 3px cobalt bar, no trays or boxes. The line (2.5, 3.5...) is large
  condensed numbers; the played report's ten-match strip square cells on one rule; "Try" names plain underlined links;
  the search square. Checked on Sassuolo's page, Venezia v Sassuolo (7 Dec) and Sassuolo 3-2 Juventus. Research cache
  tag `research-20261204a` on all its files.
- Task 5, 4 Dec: the Tracked page's Live and Finished tabs in the tab look (no tray). The page itself stays hidden while
  `/api/bets` answers 404. `style.css` `tt-20261204c`. D145 done: no rounded tab, filter or toggle is left on Matchday,
  Best Bets, Fixtures, the Research Area or Tracked. Still rounded on purpose: odds tiles, the Read button, badges and
  cards.

**D144 — Fixtures tab: backend (3 Dec; owner approved option A, D-number from the orchestrator).** The data behind
the frontend's Fixtures tab (mockup: https://claude.ai/artifact/CSKRp9BEwDtoP2QKGCkd4z). Owner's choices: free accounts
see everything; the live minute moves every minute; 7 days back, today and 7 days ahead; the live cap rises from 400
to about 1,000 a day with one poller shared with the bet tracker. Plan: `docs/superpowers/plans/2026-12-03-fixtures-tab-backend.md`.
Everything sits behind `SPIX_FIXTURES_TAB` (off). No published pick changes.
- *Task 1, prices.* `services/fixture_prices.py` reads the odds archive read-only: a row's result prices are the middle
  (median) and best across bookmakers at the last update before kickoff, `frozen` once the match has kicked off. The
  panel adds goals 2.5, both teams to score and the main corners line (the line most bookmakers quote), each outcome's
  first archived price, and up to 10 points of history. Chelsea v Palace (2 Dec): home 1.60 middle, 1.65 best, 9
  bookmakers, as of 18:00:15, 90 minutes before kickoff. 5 tests.
- *Task 2, one live poller.* `services/live_feed.py` and the `fixtures-live` command (behind `SPIX_FIXTURES_TAB`): the
  public leagues' matches from kickoff −60 min every 5 minutes until both elevens are named, then every minute from
  kickoff to a final status, never after 6 hours; 20 matches a request; cap `SPIX_FIXTURES_LIVE_DAILY_CAP` (default
  1,000) with alerts at 80% and at the cap. Answers, trimmed of player ratings, go to their own file
  `Index/live_feed.db` (kept 10 days), so a final score survives a website restart until the refresh stores it.
  The same job runs the bet tracker after the poller; the tracker takes an answer under 55 s old from the feed and
  counts a request only when it asks itself. The board's live status (D70) takes an answer under 5 minutes old from the
  feed and asks only for the rest. With the switch off all three behave as before and no file is made. While it runs,
  `fixtures-live` replaces `bet-tracker` (not both). Requests a match day, simulated on the stored schedule (line-ups
  30 min before kickoff, full time 115 min after): Wed 2 Dec 10 matches 273; Sat 5 Dec 45 matches 725; Sun 6 Dec 29
  matches 726 (spread over the day). The tracker adds nearly nothing, since its matches are the poller's. 15 tests.
- *Task 3, the day route.* `GET /api/fixtures-tab/day/{date}` (public; 404 while the switch is off; 7 days back to 7
  ahead, plus the adjoining UTC day): every public-league match of the UTC day as `fixtures-tab.v1`, with the frontend's
  field names (status, elapsed, extra, goals, red cards, line-ups named, read out/waiting/none with when it opens, the
  result prices before kickoff, and Most likely's tally once graded as the reel grades it). A stored final row wins;
  until then the live poller's answer gives the live fields. `?live=1` gives the live fields alone (7 KB for Saturday
  5 Dec). The stored part is read inside `read_gate()` and kept a minute (ten for days further than one away); while
  the refresh writes, the last one is served with `stale: true`, else 503. The tab needs only which reads are shown,
  so the board's release check moved into `match_reads._current_reads`, which `_effective_cards` now uses (no change
  to the board). Real data: 2 Dec 10 matches, all priced, 22 of 30 picks won; Sat 5 Dec 45 matches, all with a read
  and prices; a cold read of a busy day takes 2–3 s, then the cache answers. 12 tests (6 rows, 6 route).
  `test_phase4_baseline_freeze.py` fails in the backend worktree only (its replay guard resolves the linked `Index`
  outside the worktree); the rest of the suite passes (3,462).
- *Task 4, the match route.* `GET /api/fixtures-tab/match/{event_id}`: the day entry plus `events` (goals, own goals,
  penalties, missed penalties, yellow, red, second yellow; an own goal sits with the team it counts for, as
  API-Football files it: 11 of 11 stored matches agree), `stats` per side (possession as a share, xG, shots, on target,
  inside the box, corners, fouls, cards, offsides, saves; null before kickoff), `picks` (Most likely as the board showed
  it at kickoff, or the current read's, with side, line, chance, the price shown, the evidence verdict and the reel's
  grade once over), `read` (the research view's figures) and `prices` (four markets with first prices, and up to 10
  points of history). Before the refresh stores the match, events and statistics come from the live poller. 404 for a
  match Spix does not know or outside the tab's days; 503 while the refresh writes. Real data: Chelsea v Palace 2–1,
  8 events, picks lost/won/won; Spurs v Fulham with its preliminary read and three ungraded picks. One known limit:
  a finished match's verdicts are worked out again when the panel opens, so they can differ a little from the ones
  shown at kickoff. 11 route tests and 9 row and panel tests; suite 3,470 passed.

**D146 — The true close is not refused: it has had nothing to measure since 22 Nov (4 Dec; backend, owner's request
via the orchestrator).** The owner asked to fix the true-close job, thought to be refused by OddsPapi since 22 Nov, and
to backfill the missed closing prices.
- The job (`Scripts/ops/true_close.py`, hourly at :30) measures only published picks in the measured cohort, and
  asks OddsPapi from kickoff + 2 hours (`DUE_AFTER`), never before kickoff. Every run since 22 Nov logged
  `"due": 0`, no errors, with 245 requests left. Its last captures were on 22 Nov at 17:46 UTC.
- No published pick has a kickoff after 22 Nov, because no Value pick has been published since the 18 Nov release
  (D142). The 20–22 Nov picks all have a `final` true close (7, 24 and 5). Nothing was missed, so there is nothing to
  backfill and no code to change. No OddsPapi request was made.
- The 403 `RESTRICTED_ACCESS` is the price check's (D142), which asks before kickoff. The orchestrator's test on
  4 Dec agrees: history for a finished match is still served, so the true close will work again as soon as a Value
  pick is published.
- What is not measured: Most likely picks have never had a true close (the job and the owner dashboard read only
  published Value picks), and the selector's Value choices that failed the price check since 18 Nov were never stored
  as picks. Measuring either would be a new measurement, the owner's call; neither changes published picks.
- *Costed (4 Dec, owner asked via the orchestrator; read-only, no OddsPapi request, nothing built):*
  - **Pinnacle's close for Most likely picks.** The owner dashboard has logged them since 9 Oct: 2,721 picks on 907
    matches in 13 leagues, about 100–170 matches (250–500 picks) a week. Every market (corners, goals, spreads, BTTS,
    result) is one the true close already reads. Going forward: about 56 counted fixture lists a month (13 leagues a
    week), inside the free plan's 250 less the reserve of 40; about 450–700 uncounted history calls a month, one per
    match for Pinnacle alone, about 10–15 minutes a week at the 5 s cooldown. Going back to 9 Oct would cost about 100
    more lists, if OddsPapi still holds October, so it would be spread over two months. Build: about 3 tasks (a
    Pinnacle-only close for the dashboard's rows kept in `owner_dashboard.db`, the hourly job running it, and the
    dashboard showing the price shown against Pinnacle's fair close, by pick and by week). Free plan: yes.
  - **Pinnacle's close for the Value choices that failed the price check.** Recoverable from the stored reads: each
    keeps the choice's line, side, bookmaker, price, chance and, for most, OddsPapi's own match id. Since 18 Nov: 485
    choices on 209 matches; 351 on 145 matches have been played (kickoffs 20 Nov to 3 Dec), and 292 of those carry the
    match id, so they need no counted request. The other 59 need about 15–25 fixture lists. About 145 history calls,
    about 12 minutes. A one-off study (about 1–2 tasks, a Research report) answers "would they have beaten Pinnacle's
    close?" the way the scorecard does, with the caveat that some would have failed the price check for other
    reasons anyway (D99: 23 of 61 lost the 2% edge before kickoff). Free plan: yes, if OddsPapi still holds 20 Nov.
  - Neither changes a published pick or writes `platform.db`.
- *Study run (5 Dec, owner's yes): the blocked Value choices against Pinnacle's close.* `Scripts/ops/blocked_value_study.py`
  (7 tests), report in `Research/blocked-value-close-2026-12-05/`. 351 choices on 145 played matches (20 Nov–3 Dec),
  each as the last blocked read before kickoff quoted it; 314 measured. 8 counted fixture lists (234 left this month)
  and about 145 free history calls. OddsPapi still serves the history of finished matches back to 20 Nov.
  - **Value at Pinnacle's close +2.7%** (range +1.8% to +3.6%, by match), 188 of 314 beating it; still chosen at the
    last read +3.2% (178), dropped before kickoff +2.0% (136).
  - **The market did not move toward them.** Against Pinnacle's real price at the moment of the read the same prices
    were already +2.6%, and Pinnacle's chance moved −0.1 points by kickoff (−0.5 to +0.2; 100 toward, 89 away). So
    the value is the soft bookmakers pricing above Pinnacle (Betano +7.1% at the read, Bet365 +5.1%, 1xBet +4.3%),
    not Spix foreseeing a move. It is worth something only where that price was really on offer, which is what the
    price check confirms; the study cannot (it needs the bookmakers' own pre-match histories).
  - Where Spix quoted Pinnacle itself, the choices were −5.0% against Pinnacle's real price at the read: Spix's copy
    of Pinnacle was out of date (A1.4), and the "value" was the stale copy.
  - Won–lost on the full-time score (cards not graded): 109–148, 6 void, −17.7% at one unit a pick. Two weeks, so
    noisy, but no sign of hidden profit.
  - Reading for the paid-plan question: a paid plan would bring back the price check, and with it the choices whose
    soft-bookmaker price was real. Whether enough were real is the open question; it could be answered by the
    same study reading each choice's own bookmaker's history at the read (free history calls, about 25 minutes).
    Nothing was published or changed; `platform.db` was only read.

**D147 — A preview password in front of the whole website (7 Dec; cyber, owner's request through the orchestrator).**
The site is public through Tailscale Funnel for friends, and ts.net names show up in public certificate logs, so bots
will find it. `Scripts/web_app/preview_gate.py`, mounted in `api.py` outside every other middleware.
- **Off unless `SPIX_PREVIEW_PASSWORD` is set** (the tests' default). On, every route answers with a small password
  page (Spix colours, 18+ and GamCare, nothing else, `noindex`); `/api/`, `/auth/` and `/webhooks/` answer 401 JSON
  `{"detail": "preview_password_required"}`. Static files, `/api/health/platform`, the Research Assistant and
  line-ups are all behind it. `/robots.txt` answers "Disallow: /". Websockets are closed without the cookie.
- **Let through:** only `POST /webhooks/stripe` (server to server, checks its own signature). The Telegram bot polls,
  so it has no callback; Discord's sign-in callback comes through the visitor's own browser, which has the cookie.
- **The cookie** `spix_preview`: an expiry and an HMAC of it under a key derived from `JWT_SECRET` and the password,
  30 days, HttpOnly, SameSite=Lax, Path=/, Secure on https. Changing the password or `JWT_SECRET` signs everyone out.
  Plain http on the tailnet (`http://spix-server:8000`) gets the cookie without Secure, since a browser drops a
  Secure cookie there. Constant-time compares; the password and the cookie are never logged.
- **Throttle:** 5 wrong passwords a minute per visitor and 30 across the site; then "Too many tries. Try again in a
  minute." (429), even for the right password.
- **The visitor's address behind Funnel:** tailscaled's proxy (`ipn/ipnlocal/serve.go`) replaces X-Forwarded-For with
  the visitor's address (from the ingress's `Tailscale-Ingress-Src`), sets X-Forwarded-Proto to https on TLS, adds
  `Tailscale-Funnel-Request: ?1` on Funnel and Tailscale-User-* on the tailnet, and strips visitors' copies of the
  Tailscale-* headers. uvicorn 0.38 already trusts X-Forwarded-For and -Proto from 127.0.0.1 by default
  (`proxy_headers=True`, `forwarded_allow_ips=127.0.0.1`), so `request.client` is already the real visitor; the gate
  also reads the last X-Forwarded-For entry itself, only when the direct peer is loopback. No unit change is needed;
  writing `--proxy-headers --forwarded-allow-ips=127.0.0.1` into `spix-website.service` would only make it explicit.
- **Security headers on every answer, gate on or off:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Content-Security-Policy: frame-ancestors 'none'` (nothing else: the frontend's inline scripts rule out a fuller
  CSP for now), `Referrer-Policy: strict-origin-when-cross-origin`, and HSTS (180 days, no subdomains) on https only.
  Every static file's type was checked against nosniff.
- Tests: `test_preview_gate.py` (22). Full suite 3,583 passed with the 3 known baseline-freeze errors; JS tests pass;
  golden check unchanged across 54 fixtures. Needs `SPIX_PREVIEW_PASSWORD=<password>` in the server's `.env` and a
  website restart. No migration. No published pick changes.

**D115 follow-up — SSH by key only on the server (7 Dec; cyber, security review, through the orchestrator).** `sudo
sshd -T` on spix-server showed `passwordauthentication yes` (most likely cloud-init's `50-cloud-init.conf`). Port 22
is open on `tailscale0` only, so this was reachable from the tailnet alone, and every login now uses a key (the owner as
`ubuntu`, the orchestrator, and GitHub's forced-command key for `spix`). `install.sh --ssh-keys-only` writes
`/etc/ssh/sshd_config.d/05-spix-keys-only.conf`: `PasswordAuthentication no`, `KbdInteractiveAuthentication no`,
`PermitRootLogin no`. The name sorts before cloud-init's file, and sshd keeps the first value it reads.
- It stops before changing anything unless the account running it (`SUDO_USER`, not root) has a key in its
  `authorized_keys`. It runs `sshd -t` and removes the file if refused, then `systemctl try-reload-or-restart ssh`
  (open sessions stay up), then warns if `sshd -T` still reports other values.
- Rollout (`deploy/README.md`, install step 4): keep one session open, run it, test a new login from a second
  terminal. Undo: remove the file and `systemctl reload ssh`. Not applied: the owner decides.
- `install.sh` is backend's file: the change is one `ssh_keys_only` function. Given alone (or with `--deploy-key`),
  `--ssh-keys-only` runs only that and stops, like `--deploy-key` alone since 0ac8b6f: no packages, firewall, venv or
  units, since the owner runs it on the live server. With `--close-public-ssh` it runs after the firewall. 5 tests in
  `test_deploy_files.py` run the function with `sshd`, `systemctl` and `getent` stubbed. No pick, website or `.env`
  change.

**D148 — The board loads only the reads it shows (10–11 Dec; backend, owner approved, D-number from the orchestrator).**
**Status: done (11 Dec), not yet released.** The website on the server is slow at times, and it peaked at 9.4 GB of the server's 11 GB
(no swap) on 10 Dec at 23:36, when the board was opened. The cause: every board request loads every stored version of
every read for that league and day, and unpacks each one's JSON. That is about 13 versions per match, each about
0.9 MB; Sat 5 Dec had 591 versions and 510 MB. The board then uses only the newest read and the one shown at kickoff.
`/best` loads all 13 leagues a second time. On the Mac's copy, one Sunday board load (6 Dec) took 7–17 s of work. Not
the cause: CPU (6 cores, load about 1), traffic (a few thousand requests in all), disk (57% full).
- **The fix:** `_load_matchday_reads` lists each version's light columns first (`list_delivered_heads_for_matchday`:
  id, fixture, kickoff, stage, version, evaluated and created times; no JSON). It runs the board's own chooser on them
  and unpacks only the chosen versions (`get_many`). Per match those are the effective read, the effective one among
  reads made before kickoff, and the first listed version when no kept version shares its kickoff: `_shown_at_kickoff`
  takes the kickoff from that one, so a match moved to a new time still reads as before. Every caller (league boards,
  `/best`, the Fixtures tab, the home page's wins, the margins study) goes through it unchanged.
- **Same answers:** on the Mac's copy, the Sat 5 Dec board (13 leagues, `/best`, the Fixtures tab day) answered
  identically before and after, apart from the Fixtures tab's `generated_at` timestamp. That covers 44 kickoff entries
  on the Live tab, and no current cards, since all 5 Dec matches had started. Golden check unchanged across 54
  fixtures; no published pick changes.
- **Faster:** the same load, 6 requests at a time like a browser: 21.2 s → 3.9 s, peak memory 1,714 MB → 490 MB.
  `/best` alone 13.1 s → 1.5 s, the Fixtures tab day 14.0 s → 1.8 s, EPL 7.1 s → 2.1 s.
- **Not done:** sharing loaded reads between `/best` and the league boards. With `/best` down to 0.5–0.9 s on its own,
  a cache's memory and staleness rules aren't worth it now.
- Tests: `test_board_loads_only_shown_reads.py` (9). They check which versions get unpacked, the order, that each read
  is whole, identical league, LaLiga and `/best` answers, and what shows now and at kickoff at three times. Without the
  moved-kickoff rule, 4 of them fail. Full suite: 3,602 passed. The 2 failures in `test_ops_alerts.py` also fail without
  this change: the Mac's clock is on CET and they expect Bucharest time. Needs a website restart; no migration and no
  `.env` change.
- **Follow-up (11 Dec, orchestrator's review): the alert tests no longer depend on the machine's time zone.** The
  messages give times in the machine's zone, so with the Mac set to Berlin the two tests read 07:15 instead of 08:15.
  `test_ops_alerts.py`'s `sent` fixture now pins the process to UTC+2 (`Etc/GMT-2`), as its `TZ` constant already
  assumed, and restores the real zone afterwards. 31 of 31 pass with the machine set to its own zone, New York, Tokyo or
  Bucharest; full suite 3,604 passed, none failed. Test-only.

**D149 — Why the server's database grows, and a staging site (12–13 Dec; backend, plan only, D-number from the orchestrator).**
**Status: plan written, waiting for the owner.** Plan: `docs/superpowers/plans/2026-12-12-database-growth-and-staging.md`.
Read-only on the server: the nightly copies opened with `immutable=1`, at the lowest disk priority.
- **What grows:** `match_reads`, 322.8 of the 335.6 MB added between the 11 and 12 Dec copies (616 new versions).
  It holds 8.2 GB of the 16.3 GB: 11,108 versions of 1,336 matches, about 0.85 MB each, of which 701 KB is the
  per-market `decision_audit` block. Free pages: none, so a VACUUM saves nothing. Pace 0.33–0.39 GB a day on 9–11 Dec.
- **When:** at that pace the nightly copy refuses for low disk around 31 Dec–4 Jan (an alert; the site carries on).
  The disk itself would not fill until the live file reaches about 64 GB (around April).
- **Options:** A, compress the nightly copies with zstd (16.3 → 0.96 GB each, measured; frees about 31 GB; release
  only). C, store the read JSON compressed (8.2 → about 0.7 GB, measured 11.6×; growth to about 0.05 GB a day; a
  rewrite on a copy, then a swap with the jobs paused and a website restart). D, slimming old versions, saves less and
  loses study data. E, a bigger disk, costs money. Recommended: A now, then C.
- **Staging sketch:** its own user and checkout (`/srv/spix-staging`, `staging` branch), port 8001 on Tailscale only,
  a copy rebuilt nightly from the nightly copy, a `.env` built from an allow-list with no keys, line-ups and live
  status off, and no jobs. A release pushes one hash to staging, then the same hash to production. A has to come
  first: without it, two full copies plus a staging copy would fill the disk in late December.
- **Review follow-up (13 Dec, orchestrator and cyber):**
  - **Accounts live in `platform.db`.** `PLATFORM_ENABLED` is set, so `users.py` uses `UserRepository`. The 12 Dec
    copy has `app_users` 5, `trial_users` 2, `trial_parlays` 16, `parlay_sessions` 45, and no referrals or
    subscription events (counts only).
  - **Staging keeps `PLATFORM_ENABLED` (agreed with cyber).** The 04:20 rebuild runs as root in a 700 folder and
    scrubs the six member tables with `secure_delete` on. It puts back only staging's own test accounts (from a 600
    file), checks the counts, and only then hands the file to `spix-staging`. A start-up guard refuses unknown
    accounts.
  - **The preview cookie clash** (cookies ignore ports) is cyber's to fix with `SPIX_PREVIEW_COOKIE`. The owner
    dashboard sets no cookies.
  - **Option A gains** a `zstd -t` test before the older copy goes, copies made 600, an alert line that follows the
    database size (the larger of 15 GiB and the size plus 2 GiB), and a `dev_copy` free-space check with zstd by full
    path. With that line, A moves the refusal only to 10–16 Jan, so C is needed by early January.
  - **C's direct readers are listed:** 10 files reading the raw column, plus the model, repository and service.
- **Second follow-up (13 Dec, orchestrator and cyber):** before a `spix-staging` user exists, the live side is closed
  to other users. Today `/srv/spix`, `Index/` and `platform.db` are readable by all.
  - A one-off `chmod 750 /srv/spix`, with `Index/` 750, `platform.db` 640, the copies 600 and `.venv` 755. This is a
    server change needing the owner's OK.
  - `UMask=0027` in the units and `umask 027` in `deploy.sh`.
  - `install.sh`'s two `install -d … 755` lines become 750, with a test.
  - The staging guard refuses to start if it can open the live database, see inside `/srv/spix`, or is in the `spix`
    group.
- **Test fix (13 Dec, D-none note under D149; cyber found it, orchestrator checked).** Three
  `test_phase4_baseline_freeze.py` replay tests errored in every worktree with `non_frozen_data:…/model_r2.json`.
  `phase4_baseline_replay.install_guard` resolved the opened path but compared it with the unresolved
  `source/'Index/ml_models'`, and in a worktree `Index` is a symlink to the main folder's. The prefix is now resolved
  once, outside the hook, and the guard is as strict as before. A new test runs the guard through a symlinked
  `Index`: the frozen models load and other `Index` data is still refused. Full suite 3,613 passed, none failed.
  Test environment only; no pick, website or `.env` change.
- **Staging's own preview cookie (13 Dec, cyber; owner approved staging 13 Dec).** Browsers keep cookies per host,
  not per port, so staging (8001) and production (8000) on `spix-server` would overwrite each other's `spix_preview`.
  `SPIX_PREVIEW_COOKIE` now names the preview password's cookie: letters, digits and `_`, up to 40, and anything else
  falls back to `spix_preview`. Production sets nothing and keeps `spix_preview`, so the live site is unchanged.
  Staging's `.env` builder (backend, task 3) sets its own name, e.g. `SPIX_PREVIEW_COOKIE=spix_preview_staging`.
  8 new tests (a second site keeps its own cookie; bad names fall back). No website restart or `.env` change needed.
- **Approved (13 Dec, owner, through the orchestrator):** task 1 (A) now, then the staging tasks 3–6. Task 2 (C) is
  not approved yet. The owner also asked for good version control and a clear way back, so the plan gains section 6
  ("Versions and rollback") and task 7: a `prod-…`/`staging-…` tag made by the workflow after each successful deploy,
  and `deploy/rollback.sh <tag>` for an emergency return to a version that already ran. Build order 1, 7, 4, 3, 5, 6,
  one start and one done commit per task (`D149 task N`). Each release, the one-off chmod and the first staging setup
  still wait for the owner's OK.
- **Task 1 done (13 Dec): the nightly copies are compressed.** `platform_backup` makes the plain copy and checks it
  with `quick_check` as before, then compresses it with `zstd -3 -T2` into `platform-YYYY-MM-DD.db.zst` and tests that
  with `zstd -t`. Only then does the older copy go; the newest two are kept, the plain copies from before counted with
  them. Copies are created 600. A crashed night's partials are cleared. The refusal line is now the larger of 15 GB
  and the database size plus 2 GB (room to unpack a copy for a restore). It also refuses, with an alert, when zstd is
  missing or `zstd -t` fails, always keeping yesterday's copy. `dev_copy` lists and fetches as `spix` (the copies are
  600), checks the Mac's room before fetching and again from the `.zst` header before unpacking (status `no_room`,
  nothing changed), and unpacks with zstd found by full path. The runbook gains the restore and the undo. 20 tests in
  `test_platform_backup.py`; full suite 3,624 passed, 4 skipped. Needs a release only: no restart, no unit change,
  no `.env` line. The unit file's comment still says `.db`; task 4 updates it with the unit changes, so this release
  asks for no `install.sh` run.
- **Task 7 done (13 Dec): release tags and an emergency way back.** `deploy.yml` gains a `tag` job that runs only
  after the deploy job succeeds. It alone has `contents: write`, runs no third-party action, and makes an annotated
  tag `prod-YYYY-MM-DD-HHMM` (UTC) on the deployed commit through GitHub's API with the run's own token. If the
  repository refuses that, the tag job fails, the deploy stays green, and the orchestrator tags by hand.
  `deploy/rollback.sh <tag>`, run on `main` in the Mac's main folder, makes one commit with exactly the tag's files and
  `HEAD` as parent, checks it against the tag, and prints the push commands without pushing. It refuses on another
  branch, with uncommitted changes, with an unknown or badly named tag, or when `origin/production` has commits
  `main` lacks. Runbook section 7 gains the tags and both ways back. 8 tests in `test_rollback_script.py` (on a
  throwaway repo, including the server's fast-forward) and 2 in `test_deploy_files.py`; full suite 3,634 passed,
  4 skipped. Needs a release only; the first release with it should end with a new `prod-…` tag.
  - **Fix (13 Dec, orchestrator's review):** the Mac's main folder always carries tracked changes that aren't ours
    (`Index/normalized_*_2024_25.json`, `Index/referee_profiles.json`, `Index/variable_dictionary.txt`, `README.md`),
    so "refuse on any uncommitted change" would have stopped every real rollback. It now refuses only when an
    uncommitted or staged change touches a file the rollback would change, and names those files; other changes stay
    as they were. 3 more tests (10 in `test_rollback_script.py`), and a dry run on a scratch clone of this repo back
    to `prod-2026-12-10-2233` with such changes: one commit, the tag's tree, a fast-forward from `production`.
- **Task 4 done in code (13 Dec): the live side closes to other users.** Every `spix-*` unit has `UMask=0027` and
  `deploy.sh` sets `umask 027` (it runs as the SSH forced command, outside the units), so new files are closed to
  other users. `install.sh` makes `/srv/spix`, `Index` and `Index/logs` 750 instead of resetting them to 755 on every
  run. 3 tests in `test_deploy_files.py`, including one that fails if any `install -d` opens `$APP`, `Index`,
  `Index/logs` or `Output` to others; full suite 3,646 passed, 4 skipped. Runbook section 8 has the one-off: read the
  modes, run `install.sh` (units plus the 750s), `platform.db` 640, the copies 600, `.venv` 755, then check with
  `sudo -u nobody`. It also has the undo back to today's modes (755/644/775, `.env` stays 600). The one-off is a
  server change and waits for the owner's OK, after a release that carries this task. That release changes unit
  files, so `deploy.sh` will ask for the `install.sh` run, which is step 2 of the one-off. No restart is needed: the
  four services take the UMask at their next restart.
- **Task 3 done (13 Dec): the staging `.env` builder and the start-up guard.** `Scripts.ops.staging_env` (run as root
  on the server) copies only the switches in its allow-list: the engine switches, `DOCUMENT_STORE`,
  `PLATFORM_ENABLED` and the named `SPIX_*` feature switches. It sets staging's own `SPIX_ROLE=staging`,
  `DATABASE_URL`, `SPIX_PREVIEW_COOKIE=spix_preview_staging`, and `SPIX_LINEUPS`/`SPIX_LIVE_STATUS` off. It makes a
  new `JWT_SECRET` and asks for staging's own preview password (not echoed), keeping both on later rebuilds. It
  writes the file 600 and prints names only. A test fails when a `SPIX_*` name in the code has no decision.
  `Scripts.ops.staging_guard` runs in `api.py` before the app is built (one line, before any other import) and as
  a CLI. It does nothing without `SPIX_ROLE=staging`. On staging it refuses to start, naming each reason and never a
  value, when:
  - the database is outside `/srv/spix-staging`;
  - any key, token, secret or password other than staging's own is set;
  - the preview cookie is missing or production's, or there is no preview password;
  - line-ups or live status are on;
  - it runs from `/srv/spix`;
  - it can open the live database or list `/srv/spix`, or it is in the `spix` group (each tested apart, cyber's
    review);
  - `app_users` holds an account from before the last rebuild that `staging_accounts.json` doesn't name (a count,
    never an address). Accounts made on staging after the rebuild are fine.
  Runbook section 8 also sets the other member files (`telegram_bot.db`, `bet_tracker.db`, `live_feed.db`,
  `predictions.db`, `stats_questions/log.db`) to 640, with the undo to 644 (cyber's review). 26 tests in
  `test_staging_env.py`; full suite 3,672 passed, 4 skipped. Production is unchanged: no `.env` line, no restart
  needed for it.
- **Fix to section 8 (13 Dec):** `bet_tracker.db`, `telegram_bot.db` and `live_feed.db` run in WAL mode on the
  server, and their `-wal` and `-shm` files are 644. SQLite gives those files the database's mode only when it makes
  them, so the one-off and the undo now set `-wal`, `-shm` and `-journal` beside each member file. Docs only.
- **Task 5 done (13 Dec): the staging site's units, nightly rebuild, installer and workflow.** Nothing is installed
  or started; the first setup waits for the owner (task 6's runbook).
  - `Scripts.ops.staging_refresh`, the 04:20 rebuild, runs as root from production's code in `/srv/spix`, never the
    staging branch's. It stops the staging website and saves its own accounts to `staging_accounts.json` (600; from
    the saved file when a failed night left no copy). It deletes the old staging copy before the 04:30 nightly copy,
    waits up to 90 minutes for tonight's copy (else the newest), unpacks it in root's 700 folder and checks it. It
    scrubs with `secure_delete` on (the six member tables emptied, only staging's accounts put back), checks the
    six tables, and only then hands the file to spix-staging. It copies the website's other data by allow-list
    (never the member files or production's own) and starts the site. Any failure leaves staging down, empties the
    work folder and alerts. It logs counts only. The tests check that no deleted member's bytes remain in the file.
  - `deploy/staging/systemd/`: `spix-staging-website` (spix-staging, port 8001, `SPIX_ROLE=staging`, the guard as
    `ExecStartPre`, `InaccessiblePaths=/srv/spix`, `NoNewPrivileges`, no restart loop after a refusal),
    `spix-staging-refresh.service` (root, oneshot) and `.timer` (04:20). `install.sh` never installs them.
  - `deploy/install-staging.sh` (a ruling: its own script, so production's installer is untouched) stops unless
    `/srv/spix` is closed to others. It makes the spix-staging user (never in the spix group), `/srv/spix-staging`
    750, root's work folder 700, its GitHub key, ufw 8001 on `tailscale0`, a sudo rule for restarting the staging
    website only, and, with `--deploy-key`, a forced command running staging's `deploy.sh` with staging's settings.
    After the clone it adds the venv, the log files and the units (not enabled).
  - `deploy.sh` takes `SPIX_BRANCH`, `SPIX_SERVICES`, `SPIX_WEBSITE` and `SPIX_PORT` (production's values by
    default); only production waits for the daily refresh.
  - `.github/workflows/deploy-staging.yml`: a push to `staging` deploys as spix-staging and tags `staging-…`.
  - 20 new tests; full suite 3,692 passed, 4 skipped. Production is unchanged apart from `deploy.sh` reading its
    defaults; the deploy tests pass as before.
  - Disk: as the plan says, the staging copy is gone during the 04:30 peak, so with A the nightly copy still refuses
    around 5–10 Jan. During the day it takes another copy's worth (about 17 GB today). C is still needed by early
    January.
- **Fix to task 5 (13 Dec): no root in the nightly rebuild (orchestrator's review, cyber's design notes).** As first
  built, root ran `/srv/spix`'s code and venv at 04:20, and spix can write both: whoever took over spix would have got
  root. The orchestrator held 3e53f7f. Now there are three oneshot units, chained with `OnSuccess=`, and none runs as
  root:
  - `spix-staging-release` (spix-staging, 04:20) saves its own accounts to its own 600 file and deletes its copy;
  - `spix-staging-export` (spix, production's code) waits for the nightly copy, unpacks, checks and scrubs it in
    `/srv/spix-handoff/work` (spix:spix 700) until all six member tables hold 0, and copies the allow-listed data
    beside it. It then hands it all into `/srv/spix-handoff/copy` (spix:spix-feed 2770) by rename only, `READY` last;
  - `spix-staging-pull` (spix-staging) renames the database into its own folder, puts back its saved accounts and
    checks them, and takes the data across with `rsync --remove-source-files`;
  - `spix-staging-alert@` (spix) sends fixed words naming the step that failed.
  - Trust only goes downward: spix reads nothing staging wrote. Staging can write in `copy/`, so spix never opens or
    copies into anything there. It removes leftovers without following links, and stops if the two folders are not
    on one disk or a live folder has group spix-feed. A test plants links at `platform.db`, `READY`,
    `data-<tonight>` and inside an old data folder, all aimed at the live database; its bytes, inode and the live
    tree stay as they were.
  - Group spix-feed has no members: the export, pull and staging website hold it for their run
    (`SupplementaryGroups`). The website's stop and start are fixed `+/usr/bin/systemctl` lines in the root-owned
    units, so the nightly path needs no sudo. Release and pull get `InaccessiblePaths=/srv/spix` and
    `NoNewPrivileges`.
  - The database in `/srv/spix-staging/Index` stays spix's (660, group spix-feed), with no second 16 GB copy. That is
    safe only while `/srv/spix-staging` is 750 spix-staging and never opened to spix.
  - `install-staging.sh` makes the group and the hand-off folders. It refuses if anything under `/srv/spix` has group
    spix-feed or the group has members. Everything inside a user's own folders (ssh keys, known_hosts,
    authorized_keys, venv, logs) is now made by that user, so root follows no link a user planted (cyber's item 7).
  - **Still to come before merge:** `install-staging.sh` must run only from the root-owned copy that cyber's D150
    pushes, and refuse a source spix or spix-staging can write. It will reuse D150's check once that is merged.
  - 29 tests in the three staging test files; full suite 3,699 passed, 4 skipped.
- **Cyber's review of the fix (13 Dec): the nightly path approved.** Two small changes made:
  - `install-staging.sh` prints a clone command with the repository's address written into the script. It no
    longer reads the address from spix's own git settings, which a compromised spix could point elsewhere;
  - a hand-over blocked by something staging put in `copy/` now ends as `handover_failed`: the work folder is
    emptied, an alert goes out, and no `READY` is written, so pull takes nothing.
  - The pushed-copy rule from D150 is still to come, once D150 is merged.
- **Fix to task 5 (13 Dec): the staging installer runs only from the pushed copy (D150's rule).** After D150's merge,
  `install-staging.sh` carries install.sh's `owned_safely` and `trusted_copy` word for word (a test holds the two
  texts equal). It stops, changing nothing, unless it and every folder above it are owned by root or the owner, are not
  links and are not writable by group or others. It never runs as spix or spix-staging, and it checks the units again
  just before it installs them. It runs through `deploy/push-install.sh --staging` from the Mac, never from
  `/srv/spix`; `deploy.sh`'s staging warning says so. Task 5 is complete with this fix.
- **Fix to task 3 (13 Dec): staging's `.env` is built with no root (D150's rule).** The first version ran as root
  from `/srv/spix`'s venv, which spix can edit. It now has two halves joined by a pipe:
  - `staging_env export`, as spix, reads its own `.env` and prints only the allow-listed switches;
  - `staging_env write`, as spix-staging, keeps only those names again (anything else that arrives is dropped,
    tested), then writes its own `.env` (600) and keeps its sign-in secret and preview password.
  - Both refuse to run as root and print names only. The `--owner` chown is gone. 3 tests replace 1; 30 in
    `test_staging_env.py`.
- **Task 6 done (13 Dec): the staging runbook, `deploy/README.md` section 9.** Nothing changes on the server until the
  owner says so.
  - How the three-step rebuild works and where its logs are.
  - Security notes: never open `/srv/spix-staging` to spix; the staging website holds spix-feed, so a compromised
    staging site could write into the hand-off, which is accepted because spix treats it as hostile (orchestrator's
    note); nothing under `/srv/spix` ever has group spix-feed.
  - The first setup, run from the Mac through `push-install.sh --staging`, with what only the owner can do at each
    step:
    - the OK for the server change and for pushes to `staging`;
    - the staging server's read-only GitHub deploy key. No new Actions secret: the staging workflow reuses
      production's four, and the same push-to-deploy key is allowed to run only staging's deploy as spix-staging;
    - staging's preview password, typed at the hidden prompt, never in a chat.
  - A firewall check: `ufw status` shows 8000 and 8001 open on `tailscale0` only, and from the Mac with Tailscale off
    neither answers on the public address.
  - The release checklist, the one command that stops every staging unit (a test keeps it in step with the units),
    and the full removal.
  - The rollback rehearsal: the tag job made one `staging-…` tag per release; `rollback.sh` to the one before gives a
    matching tree, staging runs it, and main is put back by a revert.
  - The rehearsal itself runs on the server after the first setup, with the owner's OK.
- **Task 2 done in code (13 Dec): the stored reads can be packed (C).** Approved by the owner on 13 Dec evening, code
  only.
  - **The codec.** `read_json_codec` stores a read's JSON either as plain text, as today, or packed: `\x00z` followed
    by the zlib of the exact text, so unpacking gives back the same characters. It is about 11.7 times smaller on 300
    synthetic reads. A value in any other form is refused, not guessed.
  - **Who reads it.** `MatchRead.read_json` gets a column type (`ReadJSON` in `models/json_type.py`) that reads both
    forms; on PostgreSQL it stays JSONB, untouched.
    - `latest_read_rows` hands on JSON text, so its five callers are unchanged.
    - The other raw readers call the codec: `disagreement`, `m1_gate`, `blocked_value_study`, `calibration_study`,
      `stage1_replay`, `stage4_replay`, `owner_dashboard/sync`, `phase6_shadow` and `prediction_baseline`.
    - A guard test fails on any new non-test file that selects `read_json` from `match_reads`, or parses a
      `["read_json"]` value, without the codec.
  - **Writing packed is a switch.** It needs `SPIX_READ_JSON_STORE=zlib` and is off by default.
    - The release changes nothing on the site, and can be reverted until the window.
    - Staging copies the switch.
    - The tests pin it off.
  - **The rewrite.** `python -m Scripts.ops.compress_reads --source <db> --out <slim db>` (`--unpack` for the reverse)
    never writes to the source.
    - It copies the source with SQLite's backup, packs the copy in batches and makes the slim file with
      `VACUUM INTO`.
    - Before naming the slim file it checks `quick_check`, the schema, `user_version`, every table's row count, and
      every read: the same rowids and other columns, and the same text once unpacked.
    - It refuses while the gate marker is beside the source, and without room for twice the source plus 2 GB.
    - `--newest N` shows the form of the newest reads, inside the refresh gate.
    - On the Mac it ran at about 11 seconds a GB.
  - **The runbook,** `deploy/README.md` section 10:
    - release, then a rehearsal on last night's unpacked copy, which times the window;
    - the window: jobs and website stopped, the rewrite, the swap keeping `platform.db.pre-compress`, the owner's
      `.env` line, start, checks;
    - going back. Before anything starts, swap back. After the jobs have run, remove the `.env` line, or unpack
      before reverting the code.
    - The pre-swap file goes only when the owner confirms.
  - **WAL: a separate window,** at least a day later, so each change is judged alone. WAL also touches the gate's
    locks, read-only openers and the nightly copy, each to be checked first.
  - 7 tests in `test_read_json_codec.py` and 7 in `test_compress_reads.py`. Full suite 3,739 passed, 5 skipped;
    golden unchanged across 54 fixtures.
  - Needs a release (no restart beyond the deploy's own, no `.env` line yet). The rehearsal and the window are server
    changes and wait for the owner.
- **Task 2's window ran 15 Dec (owner); runbook fixed the same day (backend, docs only).**
  - How it went: stopped 11:34 EET; `compress_reads` ok, 11,850 of 11,850 reads in 10.6 minutes, 15.77 → 8.27 GB;
    swapped 11:47, `quick_check` ok; the owner added `SPIX_READ_JSON_STORE=zlib` and everything started at 14:07.
    The newest 50 reads are packed and decode, with no website errors. `platform.db.pre-compress` (16.9 GB) stays
    until the owner confirms after a good 04:30 copy. The rehearsal on the 15 Dec copy took 10.7 minutes at nice 19.
  - The problem: the runbook put the owner's `.env` line after the swap, so the site stayed stopped about 2 h 20 min
    for a 13-minute job.
  - The fix, `deploy/README.md` section 10:
    - the owner adds the line while the rewrite runs (step 3), and step 5 checks it with the dotenv set/not-set
      command before anything starts. Safe because nothing runs while stopped, `packing()` reads the environment on
      each call, and every reader takes both forms; the line only decides how new reads are written;
    - if the rewrite fails, the owner may remove the line before the start (optional, it keeps things plain);
    - a general rule for every window with an owner step (the WAL window next): do it inside the longest step, never
      after it, and list the owner's steps at the top of the window;
    - the real timings.

**D150 — Root never runs or follows what spix controls (13 Dec; cyber, D-number from the orchestrator).**
Found in the D149 task 5 review. The owner ran `sudo bash /srv/spix/deploy/install.sh`, and `spix` can edit that script,
the units and the logrotate file root copies into `/etc`, so taking over the website's user meant root at the owner's
next run (the task 4 one-off is one). As root, install.sh also chowned `known_hosts` and `authorized_keys` and ran
`install -o` on `.ssh`, `Index`, `Index/logs` and the log files, following any link spix had planted there.
- `install.sh` stops, changing nothing, unless it, its units, its logrotate file and every folder above it are owned
  by root or the sudo user, aren't links, and aren't writable by group or others; and never run as `spix`. It takes
  the units and the logrotate file from its own copy, never from `/srv/spix`.
- Every step on `spix`'s own files runs as `spix` (`.ssh`, `known_hosts`, `authorized_keys`, `Index`, `Index/logs`,
  the log files, the requirements hash). Root makes only `/srv/spix` itself, after checking it is a folder, not a
  link (`/srv` is root's, so it can't be swapped after the check).
- `deploy/push-install.sh` (on the Mac) fetches `origin/production`, prints its hash, copies `deploy/` at that hash to
  `~/spix-deploy` on the server (700, no group or world write) and runs it there with sudo. Every runbook command,
  including the task 4 one-off and its undo, and `deploy.sh`'s unit-change warning now name it. The deploy key now
  goes to ubuntu's home, not `/tmp`.
- Tests: links planted at `authorized_keys`, `known_hosts`, `.ssh`, `Index`, `Index/logs` and a log file, each aimed
  at a stand-in for a root file, leave it unchanged (the old lines fail them); a link for `/srv/spix` stops the run;
  a group-writable script or unit, a linked logrotate file or a world-writable folder above stops it; a clean run
  twice still does what it did. D150 must be released before the task 4 one-off runs. No pick, website or `.env` change.

**D151 — The app's header: a masthead and a section row on wide screens, the menu below 820 px (13 Dec; frontend,
owner, D-number from the orchestrator).** The owner disliked the header's filled rounded box on hover and on the open
section, and chose from a canvas of six options (https://claude.ai/artifact/B945T6gJ2Y7c3AMRfMcXbq) option 2, "masthead
and section row", for wide screens only, keeping today's pop-up menu on phones. Owner, 13 Dec: the switch at 820 px,
the header stays fixed when the page scrolls, and nothing below the header changes. Display only; the home page and
the info pages keep their header.
- From 820 px, the app only (`body[data-page="app"]`): a 56 px cobalt masthead (logo at 38 px, theme switch, "Bet
  slip" with its count) over a 48 px section row on the surface colour, in small capitals (13 px, the timetable's
  tracking). A pointer rolls a name over into cobalt (its copy is a text shadow one line below, inside an 18 px window);
  reduced motion only turns it cobalt. The open section is full ink over the timetable's 3 px cobalt bar; keyboard
  focus a square cobalt outline. No filled box anywhere. The slip is an outline while empty and mint cream once it holds
  a bet (`has-legs`, set by `slip._update`). "‹ Home" is gone: the logo leads home. `--topbar-h` becomes 105 px, so
  the page and its sticky parts start below the row. At 820 px (gaps 24 px up to 979 px) the six names take 729 of the
  row's 757 px, 28 px to spare.
- Below 820 px (was 640 px for the menu): the row and the slip button give way to the menu button, the pop-up menu and
  the slip bar, as on phones today. In the menu the open section is full ink over the cobalt bar instead of a pale
  rounded box, and a touch turns a name cobalt.
- Tests: `test_header_web.js` (fails on the old files); `test_bet_tracker_web.js` and `test_loaders_web.js` pin the
  new markup and cache tag. Cache tags `style.css` and `app.js` `hdr-20261213a`.

**D152 — The header's speed: no blur behind a solid header, a quicker roll (14 Dec; frontend, owner through the
orchestrator, D-number from the orchestrator).** The owner found the D151 header sluggish on hover. Display only;
nothing on the page looks different.
- The header no longer blurs what lies behind it. Its grounds are solid (cobalt, and the section row on the surface
  colour), so the blur showed nothing; it only made the browser repaint the strip under the fixed header on every hover
  and scroll. Only the `?logo=old` header, whose ground is see-through, keeps it (and still drops it under reduced
  transparency). Checked in Chrome at 1440 px light and dark, at 390 px and on the home page, scrolled so the page sits
  under the header: the header's pixels are identical with and without the blur.
- The section row's roll takes .15 s instead of .26 s, with the same curve. Reduced motion is unchanged (colour only).
- Tests: `test_header_web.js` checks that the header's grounds are solid, that only the old header blurs, and the
  .15 s roll; it fails on the D151 files. Cache tag `style.css` `hdr-20261214a`, now on the four info pages too (they
  were still on `back-20261124a`). `app.js` stays at `hdr-20261213a`.

**D153 — The Fixtures tab is always part of the site; `SPIX_FIXTURES_TAB` pauses only the live job (14 Dec; backend
and frontend, owner through the frontend, to be confirmed by the orchestrator before release; D-number from the
orchestrator).** The page hid the tab until `/api/fixtures-tab/day` answered and never asked again after a failed
fetch, so after a refresh the tab could vanish for the rest of the visit. The frontend shows the tab from the first
paint; the backend's routes answer whatever the switch says.
- Backend: `/api/fixtures-tab/day/{date}` and `/api/fixtures-tab/match/{event_id}` no longer check the switch. The
  `read_gate()` holds, the minute's cache, the stale day while the refresh writes and the 503 are unchanged.
- `SPIX_FIXTURES_TAB` keeps its name, so `.env` needn't change, but is now only the live job's switch (owner): off
  pauses all live API-Football spending, i.e. the `fixtures-live` poller's live minutes, the tracked bets it settles and
  the board taking its answers (`board_feed`). While it is off the tab shows the stored matches and the poller's last
  answers. The docstrings, the `api.py` comment, the `cli.py` help and `deploy/README.md`'s unit table say so.
- Staging: the builder used to copy production's value (on). It now sets `SPIX_FIXTURES_TAB=off` on staging, beside
  `SPIX_LINEUPS` and `SPIX_LIVE_STATUS`, so staging can never spend live requests; it runs no poller, and its tab
  answers from stored data.
- Tests: the day route answers with the switch unset, off and on; it still gives 503 under the gate with the switch
  off; the match route answers with it unset and on; the staging builder sets it off; the job still exits while off
  (`test_switch_and_job`, unchanged). No pick, migration or `.env` change. The website needs a restart after the release.
**D153 — The Fixtures tab is a permanent part of the site (14 Dec; owner; frontend half, the backend logs its own).**
The tab started hidden on every page load and appeared only once `/api/fixtures-tab/day` answered, a leftover from
its launch behind `SPIX_FIXTURES_TAB` (D144). That request was asked once: if it failed (a network blip, the website
restarting for a release) the tab stayed hidden until the next refresh and a reader on `#fixtures` was sent to
Matchday; while it was slow (about 1 s cold on the Mac) the tab was missing. The live log held 358 answers to the
route, all 200, so the switch itself never hid it. Owner, 14 Dec: the tab becomes permanent; the `fixtures-live` job
keeps its off switch, one place to pause the live API spending (live minutes, tracked bets settling, the board's live
status).
- Frontend: the tab shows from the first paint. No asking first, no `data-fixtures` hiding rule, no sending the reader
  away; a failed day shows the tab's own error. Checked in Chrome at 1440 px (the row) and 390 px (the menu), 250 ms
  after load. Works with today's backend while the switch is on, so the two halves can be released in either order.
- Tests: `test_fixtures_tab_web.js` checks there is no hiding rule, no probe and no redirect (fails on the D144
  files). Cache tags `fixtures-tab.js` and `.css` `fx-20261214a`.

**D154 — The live job asks for its live matches together (14 Dec; backend, orchestrator from the D153 cap check;
D-number from the orchestrator).** The `fixtures-live` job reached its 1,000-request daily cap on 12 Dec (about 21:30
UTC) and 13 Dec (20:46 UTC), so 10 evening matches had no live minutes and their tracked bets settled only at 00:00 UTC.
- The cause (read-only check of the server's `live_feed.db`, through a copy): the job loops about every 30.7 s and
  asks a live match again after 60 s, so every second loop. Which loop a match first lands on depends on its kickoff,
  so overlapping kickoffs settled on alternate loops and each group cost its own request a minute. Weekends have about
  15 kickoff times from 10:30 to 20:30 UTC, so this doubled most of the day. One match (1552257, 13 Dec 16:00) still
  answered NS at 20:46 and was asked every minute.
- The fix, in `live_feed.Poller.due`: when any match is due, every live match asked a loop or more ago (25 s) rides in
  the same request, oldest first, but only in the room left in the last batch of 20, so a rider never costs a request.
  A match still NS 30 minutes after kickoff is asked every 5 minutes, as before kickoff, and never rides.
- Replay of the real poller, before and after, on the kept matches' real kickoffs and end times (30.7 s loops, no cap;
  real counts in brackets): 8 Dec 263 → 261 (275), 9 Dec 264 → 257 (303), 10 Dec 366 → 362 (372), 11 Dec 421 → 291
  (394), 12 Dec 1,107 → 720 (1,000, capped), 13 Dec 1,322 → 740 (1,000, capped).
- Tests: overlapping kickoffs, the second first asked on an odd loop, give one request a minute with both matches in it
  (60 before); a match still NS half an hour after kickoff is asked 5–6 times in the next half hour (28 before) while
  the live match beside it stays at every minute. The cap (`SPIX_FIXTURES_LIVE_DAILY_CAP`, default 1,000) is the
  owner's call; `.env` is unchanged. No pick change; only `spix-fixtures-live` needs a restart after the release.

**D155 — The ubuntu user can become root with no password (15 Dec; cyber, found by the orchestrator; D-number from
the orchestrator).** On spix-server, `sudo -n -l` as ubuntu shows `(ALL) NOPASSWD: ALL`. The 7 Dec note said sudo still
asked for the password; it never did (CLAUDE.md corrected in 4b0a75f). Read-only checks only; nothing on the server
changed.
- The source: `/etc/sudoers.d/90-cloud-init-users` (`ubuntu ALL=(ALL) NOPASSWD:ALL`, dated 1 Aug, the image's build),
  written by cloud-init from the `default_user` `sudo:` line in `/etc/cloud/cloud.cfg`. cloud-init writes it once per
  instance, so a reboot does not bring it back; a rebuilt instance or reinstalled image would.
- It is ubuntu's only sudo rule: ubuntu is not in the `sudo` group. Removing the file alone leaves no sudo at all, and
  only OVH's console gets back in. It must be replaced, never just deleted.
- ubuntu has a password (set 6 Dec); nothing has needed it so far.
- Push-to-deploy does not use ubuntu: the workflows log in as `spix` and `spix-staging` with forced commands, and the
  only root step is the narrow `spix-deploy` rule (`systemctl try-restart` of four services). It stays as it is.
- Recommended (cyber), waiting for the owner: root asks for ubuntu's password, while running as spix stays
  passwordless, in a new `/etc/sudoers.d/91-ubuntu` that replaces the cloud-init file:
  `ubuntu ALL=(ALL:ALL) ALL` then `ubuntu ALL=(spix) NOPASSWD: ALL` (the last matching rule wins).
  `deploy/push-install.sh` already asks for the password (`ssh -t`). `dev_copy` and read-only checks keep working
  through `sudo -n -u spix`. Window steps that run as root (`systemctl stop/start`, moving `platform.db`) become
  owner-typed (`ssh -t ... 'sudo -v && ...'`). Add `spix-staging` to the second rule once that user exists.
- Before the change, the owner confirms they know ubuntu's password. Apply it from a temp file checked with
  `visudo -cf`, with a second SSH session left open. Then check: `sudo -k; sudo -n true` fails, and
  `sudo -n -u spix true` works.
- After the owner approves: `install.sh` writes the 91-ubuntu rule, so a reinstall reproduces it. No pick, website or
  `.env` change.
- **Applied 15 Dec about 23:30 EET (owner).** `91-ubuntu` holds the two lines and `90-cloud-init-users` is gone.
  `sudo -n true` now asks for the password, `sudo true` with it works, and `sudo -n -u spix true` works. The owner also
  added ubuntu to `systemd-journal`, so it reads the logs without sudo and still has no root.
- **In `install.sh` (cyber, 16 Dec):** a full run (`deploy/push-install.sh` with no options) now does the same in
  `admin_sudo`, right after `deploy_access`:
  - it adds ubuntu to `systemd-journal`;
  - it writes the rule to a dot-named temp file in `sudoers.d`, which sudo skips, at 440;
  - it checks the rule with `visudo -cf`, renames it into place, then checks the whole set-up with `visudo -cq`;
  - only then does it remove `90-cloud-init-users`. A refused rule changes nothing. If the whole set-up stops
    parsing, the rule is taken back out and the cloud-init file stays.
  - It leaves ubuntu's sudo alone while ubuntu has no password (`passwd -S` not `P`, as on a fresh instance), so a
    reinstall can't lock root away. It also skips a server with no ubuntu user.
  - On today's server a rerun writes the same file and changes nothing.
- The `--deploy-key` and `--ssh-keys-only` runs don't touch it, nor does `install-staging.sh`. Adding `spix-staging` to
  the rule, once that user exists, is a separate change.
- Tests: 7 new (the rule and its mode, both `visudo` checks and their order, the refusal, the roll-back, no password
  `L` and `NP`, no ubuntu user, full run only), and the clean-tree run now ends with only `91-ubuntu` and `spix-deploy`
  in `sudoers.d`; `test_deploy_files.py` and `test_deploy_script.py` 81 passed, 1 skipped.
- 16 Dec (backend, asked by the orchestrator from cyber's finding): `deploy/README.md` now uses `ssh -t` wherever root
  sudo runs over SSH (the first install, the `sshd -T` check with its `grep` moved inside the quotes so the prompt
  shows, the `.env` install, and the staging start and enable steps). The three `sudo -u spix-staging` commands get it
  too, because only `sudo -u spix` stays passwordless. It also notes that `journalctl -u spix-…` needs no sudo once the
  next push-install has added ubuntu to `systemd-journal`, and drops `sudo` from the README's journalctl lines. Docs only.

**D156 — Spix's picks: the plan, and its first build "Priced like this" (16 Dec; owner; backend, D-number from the
orchestrator).** The owner approved the plan page "Spix's picks" (https://claude.ai/artifact/MbauoNs8RdrbEtNCCBnQUq,
version 3) on 16 Dec as the engine work that replaces game-read phase 3. It is written down as a design,
`docs/superpowers/specs/2026-12-16-spix-picks-design.md`, with the first build's plan in
`docs/superpowers/plans/2026-12-16-priced-like-this.md` (7 tasks). Docs only: no code, no pick change and no `.env`
line yet.
- The owner's two launch priorities: an engine of Spix's own that decides whether Spix agrees with a bet (Most likely
  becomes "Spix's picks"), and more market variety. The engine never claims to beat the market (D77, D128 stand).
- Decided 16 Dec:
  - **2 or 3 picks on every match** with prices (the card's row holds 3). Since 21 Sep all 907 finished matches in the
    owner dashboard's log had 3 options past the floors, so 2 can always be filled.
  - **The groups check (D82) grows into "Priced like this".** It is the owner's favourite feature ("a good indicator of
    whether the bet is good or not"). Each pick's groups become each team's own matches, and the league's, where the
    same bet was priced like tonight. The rows fit the market: the referee's matches for cards, the player's own for
    player bets.
  - **A group agrees** when the bet came in more often than its price said, by more than luck explains for a group
    that size (a Poisson-binomial tail, `ALPHA` 0.10 to start, chosen on tuning seasons only). Today's fixed 6 in 10
    mostly repeats the price: with an honest 70% price, two of three groups reach it about 90% of the time. The
    middle verdict becomes "In line with the price".
  - **In the picker** all the groups add up to one reading, with bigger groups counting more. Price movement sits
    beside them. "Teams like these, priced like this" is to be tested as the third row in phase 2.
  - **Dropped:** win-odds groups with only a new bar, beating the price by any amount, the last 10 matches and head to
    head. Spix's own record on bets like this comes later.
  - **The price archive may be used for building and testing.** Its contract of 6 Oct said "prospective quote
    observation only, training not authorised" (`archive_metadata`). The owner lifted that for this work. The
    archive file is not changed.
- Part 1 changes no pick. It goes behind `SPIX_PICK_EVIDENCE=priced`, with `on` keeping today's groups. The plan:
  - goal bets get their past chances from the market's goal model on football-data's 14 seasons (44,456 matches with
    team ids; BetBrain average to 2018/19, then the market average) and this season's final snapshots;
  - corners get theirs from the archive since 6 Oct;
  - the history lives in its own file, `Index/priced_history.sqlite3`;
  - a study (tuning 2013–2022, locked 2023–2025 once, this season as the last check) shows the owner whether the
    groups mean anything before any switch is offered;
  - then real cards for the frontend's mockup.
- Open with the owner: see "Open items with a destination".
- Build (native, owner 16 Dec), task 1 done: `Scripts/data_platform/priced_history.py` gives a past match's chance for
  any pick, from its goal means (a Poisson grid graded by `recommendations.wins`) or its corners prices (the median of
  each bookmaker's fair chance at that exact line, at least 2 books), plus the fit with the 0.005 cut-off and the
  log-odds distance. 6 tests; suite 3,758 passed, 5 skipped. Nothing live imports it.
- Task 2 done: `Scripts/data_platform/priced_groups.py` builds `pick-evidence.v2`. Each pick gets its own home, away
  and league groups chosen by that bet's chance, each judged by an exact Poisson-binomial tail (`ALPHA` 0.10 for now:
  at 12 bets priced 70%, 11 or more agree and 5 or fewer lean against), with D82's sentences and "In line with the
  price." in the middle, plus the combined reading (each match once). `team_group` takes the group's side as `view`
  (a ruling: the plan's signature lacked it). 14 tests; suite 3,772 passed, 5 skipped. Nothing live imports it.
- Task 3 done: `services/priced_history_store.py` writes `Index/priced_history.sqlite3` whole and swaps it in, and
  `python -m Scripts.data_platform priced-history` builds it. Football-data's part is refitted only when that file or
  the margin method changes. On the Mac: 44,456 matches 2012/13–2025/26, 44,331 fitted and 125 left out (0.3%; the
  0.005 cut-off stands), in 3 min 51 s. The fitted goal means average 1.55 home and 1.22 away against 1.54 and 1.23
  scored. 6 tests; suite 3,778 passed, 5 skipped.
- Task 4 done: `Scripts/ops/priced_groups_study.py`, the card's groups rebuilt for every past goal bet Most likely
  could pick (a chance from 50% to 77%), from earlier matches only. **Every bet beats its price by about 0.4–0.7
  points whatever the groups say** (the bookmakers' averages lean against likely outcomes), so the pass rule was
  changed before the locked run (a ruling): agreeing verdicts must beat their price by more than every bet does.
  - Tuning 2013–2022 (184,227 bets): alpha 0.20 chosen (now `priced_groups.ALPHA`); agreeing group verdicts +0.1
    points over all bets (−0.3 to +0.5), leaning against −0.2.
  - **Locked 2023–2025, run once (62,917 bets): failed.** Agreeing group verdicts beat their price by 0.7 points,
    only 0.1 more than every bet (−0.6 to +0.8); leaning against −0.3 (−1.0 to +0.4). The home team's group alone
    reads +1.1 (+0.1 to +2.1), but the away team's points the other way (−0.5), so it is not taken as a finding. The
    combined reading: −0.2 (−1.2 to +0.7).
  - So on goal bets, the groups tell the bettor what happened in matches priced like this, but not more than the
    price already says. Under the design (section 5.5) the owner decides whether the card shows Priced like this
    anyway; it gets no say in the picker. Corners are untested (prices only since 6 Oct). Report:
    `Research/priced-groups-2026-12-16/report.md`. 8 tests; suite 3,786 passed, 5 skipped.
  - Owner, 16 Dec, after the locked run: build Priced like this as planned, verdicts included.
- Task 5 done: `priced-history` adds this season from `platform.db` (read inside `read_gate()`): each finished
  domestic match, M1 fitted from its final pre-kickoff snapshot exactly as the engine fits a read, and each corners
  line's over chance from the price archive up to kickoff. The daily refresh rebuilds the file (best effort,
  `priced_history_file`, before `platform_health`) while `SPIX_PICK_EVIDENCE` is `on` or `priced`, so it is ready
  before the switch. On the Mac's copy (to 7 Dec): 1,372 matches this season, 416 with goal means, because the final
  snapshots only start in October and November lost days to sleep and the refresh blocks (every stored snapshot
  fitted); 9,723 corners lines from 9 Oct; built in 12 s. The groups still fill: the window reaches back to August
  2024. 6 tests; suite 3,792 passed, 5 skipped.
- Task 6 done: `SPIX_PICK_EVIDENCE=priced` puts Priced like this (`pick-evidence.v2`) on the board and the match
  page; `on` keeps D82's groups, and anything else is off. The website reads only the past-prices file, again when
  it changes (checked at most once an hour), and keeps its last good rows if a reload fails; with no file the card
  keeps its story and shows no groups. Team ids still come through the gate. Real card, Tottenham v Arsenal (6 Dec,
  the Mac's copy): Under 3.5 goals "Only one group clearly agrees." (league 33 of 40, priced for 28.6), Under 11.5
  corners the same (league 31 of 40, 28.0), both teams to score "In line with the price.". Off by default; no `.env`
  change. 5 tests; suite 3,797 passed, 5 skipped; golden unchanged.
- Task 7 done: `python -m Scripts.ops.priced_groups_study cards` writes real cards with today's evidence (D82) and
  Priced like this side by side. Seven from the Mac's copy, for the mockup: Brighton v Brentford (8 Nov), Brentford v
  Arsenal (2 Dec; Brentford v Newcastle is not on the copy), Tottenham v Arsenal, Juventus v Udinese, Tottenham v
  Ipswich, Dortmund v Leverkusen and Villarreal v Getafe, in `Research/priced-groups-cards-2026-12-16/`. Today's
  card often says "All three groups agree." where Priced like this says "In line with the price."; corners picks
  before mid-November have no groups yet (prices from 9 Oct).
  - **Fresh season (2026/27 so far, 2,437 bets, alpha 0.20): failed, the same way as the locked seasons.** Agreeing
    group verdicts −0.2 points over all bets (−3.4 to +2.7), leaning against −1.2 (−4.9 to +2.6). Only 416 of this
    season's matches have goal means on the copy, so this check is thin.
  - Ready to merge: no migration, no `.env` line, no restart while `SPIX_PICK_EVIDENCE` stays `on`. The frontend
    builds the mockup and display from `pick-evidence.v2` (spec 5.6); the switch to `priced` waits for the owner,
    after the frontend ships. 1 test; suite 3,798 passed, 5 skipped.
- Final review (a self-review; no subagents): the card and the study agree on 1,710 checked groups; the refresh
  step passes the gate through the refresh's own lock. Fixed: the website kept all 14 seasons of the file (about
  90 MB, 45,828 rows) although a card reaches back only to its window; it now keeps 12,075, and the real card is
  unchanged. Left for later: about 9 ms a card on each board build, and a 2 s reload once a day. 1 test; suite
  3,799 passed, 5 skipped.
- **Owner, 16 Dec: D128's "no new markets" rule is lifted**, so cards, team goal totals, team corners, double
  chance and draw no bet can join the options. Player markets stay out of sight until the player-prices choice
  (February); phase 0 collects and grades them only. The owner asked to deliver fast, start phase 0 now, and
  document progress and outcomes so anything can be reverted. Plan: `docs/superpowers/plans/2026-12-16-spix-picks-phase-0.md`
  (6 tasks; each writes only its own new file, never `platform.db`; a revert table in the plan).
- Phase 0 task 1 done: the live job (`fixtures-live`) keeps every named line-up in `Index/lineups.sqlite3`
  (`lineup_archive`): a version each time both elevens are named and differ from the last (starters, bench,
  formation, coach), with when it was seen and the match status. No extra API-Football request: the job already
  asks every public-league match from an hour before kickoff. A failure there never stops the poller or the bet
  tracker. Starts after a release and a restart of `spix-fixtures-live`; `SPIX_LINEUPS_ARCHIVE=off` stops it
  without a release. 8 tests. The done commit's suite had one failure (staging's settings list lacked the two new
  names; fixed in the next commit); suite 3,807 passed, 5 skipped.
- Phase 0 task 2 done: `python -m Scripts.data_platform price-table` writes `Index/price_table.sqlite3`: for each
  match that kicked off, every bookmaker's price at the last archived update before kickoff, for every bet (182 bets,
  player bets included, players by the bookmaker's spelling). Values are parsed into selection, line and player. A
  match is written once, so the daily refresh's new best-effort step `price_table_file` (before `research_ranks`)
  only adds the newest. Reads only the odds archive. Mac copy: 1,165 matches, 4.3 million prices, 246 MB (about
  4 MB a day, so about 1.5 GB a year on the server), 10 s. 6 tests; suite 3,813 passed, 5 skipped.
- Phase 0 task 3 done: `python -m Scripts.data_platform market-results` grades every option in the price table
  once its match has finished (table `results`: won, lost, push, half won, half lost, void or unknown), reading the
  platform database briefly inside the gate; a new best-effort refresh step `market_results_file` follows
  `price_table_file`. About 60 bets: results, double chance, draw no bet, goals and team goals by half, both teams to
  score, Asian and European handicap, correct score, combinations, corners, cards (Spix's count: yellow 1, red 2, at
  most 3 per player), scorers, player shots, shots on target and fouls. Anything it cannot know stays unknown: a
  player who did not play, extra time, first-half corners. Mac copy: 1,002 matches, 2.27 million results, 70% of
  non-player rows and about 60% of player rows graded. Against the reel's grader, 144,891 overlapping grades agree
  and 0 differ. 13 tests; suite 3,824 passed, 5 skipped.
- Phase 0 task 4 done: `python -m Scripts.data_platform match-before-kickoff` keeps each kicked-off match as it
  stood (table `matches` in the price table's file): league, teams, referee, the line-ups named before kickoff (from
  task 1's archive) and the read the board showed at kickoff (D70's rule) with its figures, Most likely, Value and
  every market's options. A read evaluated after kickoff is never kept. A new best-effort refresh step
  `match_before_kickoff_file` follows `market_results_file`. Mac copy: 1,165 matches in 38 s, 589 with the read
  shown at kickoff. In the domestic leagues that is 38% in October and 58% in November, because of the Mac's sleeps
  and blocks (D108, D137); the server should keep more. 7 tests; suite 3,831 passed, 5 skipped.
- Phase 0 task 5 done: `python -m Scripts.data_platform shadow-picks` records, for each read kept before kickoff,
  what each candidate Most likely rule would have picked: today's `likeliest` and D129's `fairest`, shown nowhere
  (`Index/shadow_picks.sqlite3`). A rule added later is recorded for every read already kept. A new best-effort
  refresh step `shadow_picks_file` follows `match_before_kickoff_file`. Scratch copy: 589 reads, 3,513 picks in
  0.3 s; the shadow's `likeliest` equals the Most likely the board showed on 589 of 589 reads. 5 tests; suite
  3,836 passed, 5 skipped.
- Phase 0 task 6 done: `python -m Scripts.ops.picks_test run --rule <name> --block tuning|locked|fresh --out
  Research/picks-test-<date>` scores a Most likely rule with `likeliest` and `fairest` beside it. It reports picks
  per match, hit against the chance it said, what the bookmaker keeps and the return at one unit, with matchday
  intervals. Locked and fresh run once per rule version. Past seasons offer only football-data's pre-kickoff
  result, goals 2.5 and main half-line handicap, so the two rules nearly coincide there. This season offers the
  read shown at kickoff's own options.
  - Tuning (35,503 matches): both rules hit 57.5% against 57.4% said; the bookmaker keeps 4.0%; return −3.8%
    (−4.5 to −3.0).
  - Locked (10,711 matches, run once for `likeliest` v1): `likeliest` hit 58.0% against 57.8%, return −4.0%;
    `fairest` hit 58.2% against 58.2%, return −3.9%.
  - A preview of this season on the Mac copy (589 reads; not a fresh run): `likeliest` hit 67.7% against 68.9%,
    return −5.4% (−8.9 to −2.4); `fairest` hit 62.8% against 63.7%, return −4.9%. Both lose about what the
    bookmaker keeps.
  - The real fresh run waits for the server's tables. 5 tests; suite 3,841 passed, 5 skipped.
- Phase 0 final review (self-review): a match moved to a later date would have kept its old kickoff's prices; the
  price table now takes the newest snapshot's kickoff (1 test; no match on the Mac copy changed). Suite 3,842
  passed, 5 skipped; golden "no changes across 54 fixtures". On the server, the four new refresh steps add about
  2 minutes to the first refresh (built from 6 Oct) and seconds after; the files grow about 2–2.5 GB a year.
- Server check, 19 Dec: line-ups saved for 66 matches since 17 Dec (18 Conference League matches that night), each
  first version from before kickoff. 104 more versions came after kickoff: 69 the same players reordered (API-Football
  reorders the lists in play), 35 changed in play. Refreshes on 18 and 19 Dec took 13 minutes, as before phase 0; the
  five new steps about 39 s together (`priced_history_file` 32 s; its first build on 17 Dec took 12.9 minutes).
- Fix phase-0 task 1 (19 Dec, the orchestrator's go): versions are compared as sets of players, and once a match has
  started only a first sighting is kept. 3 tests; suite 3,845 passed, 5 skipped. Rides with the next release; no `.env`
  line; `spix-fixtures-live` restarts with the release.

**D157 — Plain wording for chances and past-match verdicts (17 Dec; owner; frontend, D-number from the
orchestrator).** Members said they don't understand chances written as fractions ("about 3 in 4") or the verdicts
about "groups" ("Only one group clearly agrees"). The owner chose from the "Plain Wording" mockup
(https://claude.ai/artifact/GYUm3ewYT9atEcbRPB821q, real Priced like this cards):
- **Chances** read "64% chance" everywhere the fraction is shown today. On the match page's Most likely and Value
  cards, an "i" explains where the chance comes from: "This is the bookmakers' view, with their margin taken out.
  Out of 100 matches like this one, about 64 would go this way."
- **Verdicts** say what past matches did ("Past matches back this bet.", "Past matches point both ways."), and rows
  are named for their matches ("Brighton's past matches", "Similar Premier League matches"). The frontend maps the
  backend's sentences, so the backend and the payloads are unchanged. The Priced like this (v2) wording is agreed with
  the backend before its display is built.

Design: `docs/superpowers/specs/2026-12-17-plain-wording-design.md`. Display only: no pick, number or `.env`
change. The owner approved the design on 17 Dec. Plan: `docs/superpowers/plans/2026-12-17-plain-wording.md` (4
tasks: chances, the "i", verdicts and rows, the home page). The home page was shown side by side in the same mockup
(section 4); the owner approved it on 17 Dec, with the week's record line in counts ("expected about 176 to come in.
179 did."), as the Value line already reads.
- Task 1 done: chances read "64% chance" on the match page, Explore the match, the board, the Live tab, the slip
  (one figure: "Chance both land 48%"), the Fixtures tab and the Research Assistant; a long shot reads "A long shot: 17%
  chance". Tags `plain-20261217a` (app.js, fixtures-tab.js, style.css). 28 JS test files pass.
- Task 2 done: an "i" beside the chance on the match page's Most likely and Value cards opens one line inside the card
  ("This is the bookmakers' view, with their margin taken out. Out of 100 matches like this one, about 73 would go this
  way.") and closes on a second tap; a real button with `aria-expanded`. Not on the board, Explore, the slip or other
  tabs. Tags `plain-20261217b` (app.js, style.css). 28 JS test files pass.
- Task 3 done: the frontend shows the backend's verdicts in plain words ("Past matches back this bet.", "Most past
  matches back this bet.", "Some past matches back this bet.", "Past matches point both ways.", "Past matches don't
  settle it.", and for the three "lean against" sentences the design missed, "Past matches went against this bet." and
  "Most past matches went against this bet."); an unknown sentence shows as it comes. Rows read "Brighton's past
  matches · 12 matches, win odds 1.85–1.99" and "Similar Premier League matches · 40 matches, closest home and away
  odds"; the sheet reads "This bet won 10 times out of 12". The Fixtures tab uses the same map. Tags
  `plain-20261217c` (app.js, fixtures-tab.js, style.css). 28 JS test files pass; suite 3,842 passed, 5 skipped.
- Task 4 done: the home page's example cards read "61% / 70% / 51%" with "chance" under each (the corners card's run
  too: 92%, 82%, 70%…), the reel's cards "54%" (a long shot keeps "chance: a long shot"), and the week's record counts
  picks: "made 255 Most likely picks and expected about 176 to come in. 179 did." (from `expected_wins`, or `said ×
  picks` when it is missing). `chanceWords` is gone from the site; `landing-preview/` (not served) is left as it is.
  Tags `plain-20261217d` (app.js), `home-20261217a` (home-hero.js), `wins-20261217a` (home-wins.js). 28 JS test files
  pass; suite 3,842 passed, 5 skipped. Ready to merge: no migration, no `.env` line; the website restarts with the
  release.

**D159 — The stage rule is dropped (17 Dec; owner; orchestrator).** The owner, relayed by the backend and confirmed
to the orchestrator the same day: "let's remove stage weeks. I want to move much faster ... let's just do it all at
once. If it doesn't work out, we can just go back to the version that was before this." D26's and D29's one change
that alters published picks a week, judged at the Monday scorecard, no longer applies. Pick changes may go live
together, still each with the owner's OK on the release and on any switch change, and each with its way back written
down first: the release tag and the switches it ran with. For the new markets and the fairest rule (D158) that is
main a396c95, release fe89520 (`prod-2026-12-17-0100`) and `SPIX_BEST_BETS=likeliest`. The scorecard keeps running.
CLAUDE.md's "The stage rule" section is replaced by "Releasing pick changes".

**D158 — New markets and the fairest picks: design (17 Dec; owner; backend).** Design
`docs/superpowers/specs/2026-12-17-new-markets-design.md`, waiting for the owner's approval before any code. Revert
point written first (D159): main a396c95, release fe89520 (`prod-2026-12-17-0100`), `SPIX_BEST_BETS=likeliest`.
- The owner's choices: every market looked at on 17 Dec joins the options except draw no bet ("that one I don't
  want"): total cards, team goals, team corners, the corners handicap, first- and second-half goals, result and both
  teams to score, the first-half handicap, team goals per half and the highest-scoring half. Double chance replaces the
  ±0.5 handicap ("It's the same bet"); the other handicap lines stay. The fairest rule (D129) goes live over the wider
  list. All in one release (D159).
- Measured on phase 0's price table (1,165 matches, Oct–Dec): first-half goals 100% of matches, 9 bookmakers, 6.7%
  kept; team goals 100%, 7, 7.1%; team corners 94%, 5, 8.6%; total cards 60%, 4, 6.9%. Double chance's bookmakers keep a
  median 6.1% against 5.2% on the ±0.5 handicap (open point). Team cards, clean sheet and win to nil have 1–2
  bookmakers and stay out.
- Built behind a new `SPIX_NEW_MARKETS` (off): the read keeps the new bet ids from the odds call it already makes (no
  extra requests), each priced by the bookmakers' consensus with no Spix projection; "Explore the match" shows them
  with "More likely" (as cards, D61). The golden check stays unchanged with the switches off.
- The ±0.5 handicap is 14% of Most likely's shadow picks and 18% of the fairest rule's (754 reads on the server), so
  the swap changes real picks.
- Beside it, no live change: an OddsPapi backfill from 1 Jan 2026 (their history starts there on every plan, per
  their documentation; a Feb 2024 lookup found no fixture and used 1 of December's 250 requests), Priced like this for
  the new markets, and a model bench fitted on football-data's 2012–2024 half-time, corners and cards results and judged
  against the bookmakers on 2026.
- Owner approved the design 17 Dec ("then you start working"). Double chance is priced from its own market (bet 12),
  as the design says. Plan: `docs/superpowers/plans/2026-12-17-new-markets.md`, 9 tasks. The new bets travel on the
  event apart from the bookmakers list today's extractors read, and the read keeps them in one priced-only result, so
  nothing current can pick them up. The two `.env` lines wait for release day, on the server.
- 18 Dec, the owner asked for the three pieces beside it to be planned before building: the OddsPapi backfill
  (`docs/superpowers/plans/2026-12-18-oddspapi-history-backfill.md`, 4 tasks; OddsPapi carries every new market,
  halves as `p1`/`p2`; one probe call decides 130 or about 480 billable requests; raw histories never cached),
  Priced like this for the new markets (`2026-12-18-priced-like-this-new-markets.md`, 4 tasks; past chances from real
  prices of the same bet, about a year of history) and the model bench (`2026-12-18-new-markets-bench.md`, 5 tasks;
  half-split, market-split and team-counts models, D77's pass mark, judged once on 2026). All four plans and the
  revert point are in the "Spix New Markets Plans" doc (https://claude.ai/artifact/EWPbwqGbaTDZzSV86x2Vwy).
- 19 Dec, the frontend's reading of `pick-evidence.v2` checked with the backend before it builds the approved display:
  confirmed, with corners prices from 9 Oct (not 6 Oct; 902 matches on the server to 18 Dec) and the window start
  shown from the value (2024-08-01 this season). For the new markets, a pick will carry its own `since` and no stat
  (plan `2026-12-18-priced-like-this-new-markets.md` task 3 updated).
- New-markets build started 19 Dec (owner's go), inline. Task 1 done: `Scripts/data_platform/new_markets.py` holds the
  catalogue (19 markets on 19 API-Football bet ids, six families), raw selections to sides and back to the bet the
  price table stores (away handicap flipped as for bet 4), and plain-word labels. `SPIX_NEW_MARKETS` (off, on;
  default off) joins `engine_switches`, so every read records it. Nothing reads the catalogue yet. 26 tests; suite
  3,871 passed, 5 skipped.
- OddsPapi backfill task 1 done (built before new-markets task 2, so the listing can use December's quota):
  `services/oddspapi_history.py` turns a match's price history into the price table's rows, each bookmaker's last
  active price before kickoff, in API-Football's bet ids and words. On OddsPapi's own market list it reaches all 24
  bets (the 19 new ones plus today's five; 509 markets). No request made. 5 tests; suite 3,876 passed, 5 skipped.
- OddsPapi backfill task 2 done: its own file (`Index/oddspapi_history.sqlite3`: matches, windows, prices, done,
  billable), our finished fixtures read inside `data_access()`, and the match listing: one `/v4/fixtures` list per
  competition and window not listed before, counted against the month's cap before it is asked; a fixture is
  matched only on exactly one hit. Tested with a fake client; no request made. 6 tests; suite 3,882 passed, 5 skipped.
- OddsPapi backfill task 3 done: `python -m Scripts.data_platform oddspapi-history --since 2026-01-01 --cap <n>`
  lists, then fetches each match's history with `fresh` (never cached), saving its rows and its done line together;
  a rerun repeats no billable call; "no history" is recorded, any other error stops the run after what is saved.
  The key is loaded from `.env` by the command and never printed (tested). It needs a cached `/v4/markets` answer
  and never buys one. Not run: the probe and the run wait for the owner's OK. 5 tests; suite 3,887 passed, 5 skipped.
- 20 Dec, the owner's OK: `/v4/account` (free) showed 38 of 250 used in December; one `/v4/fixtures` probe for the
  Premier League over 31 days was accepted (57 matches), so `--window-days 31` lists 2026 in about 150 requests;
  39 of 250 used after. Fix found with it: a window still running is now listed only once it is over, so its later
  matches are not left out. 1 test; suite 3,888 passed, 5 skipped.
- New-markets task 2 done: with `SPIX_NEW_MARKETS=on`, the odds call (and its re-fetch) keeps the 19 new bets
  on the event as plain rows (`extra_markets`: bookmaker, bet id, selection, line, price), split by the price
  table's parser. `bookmakers` is untouched, so every extractor and the legacy candidate builder give the same
  output on and off (tested). Off, the event is exactly as before. No new request. 4 tests; suite 3,892 passed.
- New-markets task 3 done: with the switch on, a read keeps the event's new-market prices as one extra result
  (`priced_markets`, no projection, "unavailable", the rows in its context). It is added after the statistical
  cache check, so it never clears the cache; the compiler never selects it and the card builds with it (tested).
  Off, or no rows, the read is as before. 5 tests; suite 3,897 passed; golden no changes across 54 fixtures.
- New-markets task 4 done: `new_markets.options` turns the prices into options in today's shape (chance from each
  bookmaker's sides devigged together by the power method, median across bookmakers, 2 for double chance; today's
  typical price; half lines only; a line needs 2 bookmakers pricing every side). On the 20 latest matches of a copy
  of the price table, every new market gives options on all 20, cards on 5 (its prices come late). Not shown
  anywhere yet. 9 tests; suite 3,906 passed.
- New-markets task 5 done: a read that recorded `SPIX_NEW_MARKETS=on` gets the wide list in its
  `recommendations.v1` block (`options_list: wide.v1`, version unchanged): the new markets beside today's five,
  double chance in the ±0.5 handicap's place, new markets marked "More likely" (`spix_leans` false). Likeliest
  still picks from today's five plus double chance; fairest picks from every market, one bet a family, checked on
  first-half and second-half scores. Older reads get exactly today's block (tested). 17 tests; suite 3,923
  passed; golden no changes across 54 fixtures.
- New-markets task 6 done: the shadow recording gains `fairest-wide` (every market the read stored, one bet a
  family); `fairest` stays on today's five markets, so the two differ from the release on. The picks test gains
  rule `fairest-wide` (version 1): its fresh block adds each match's new markets from the price table's prices
  before kickoff, graded with the price table's results, beside likeliest and fairest. No run on the Mac; the
  fresh run is the release check, on the server. 4 tests; suite 3,927 passed.
- New-markets task 7 done: the home page reel grades a new market's pick as the price table settles its bet, with
  the half-time score and cards now loaded from the match's events in the same gated read; today's five markets
  grade as before. The owner dashboard names every new market in plain words and grades double chance and team
  goals; first-half, second-half, new corners and cards picks wait there with a reason, because the dashboard
  keeps no half-time score or cards yet (open item). 6 tests; suite 3,933 passed.
- New-markets task 8 done: the bet tracker follows every new market. A first-half leg is decided at half time
  (`score.halftime`), a second-half leg counts only the goals after it, a team's total counts that team, and double
  chance and the highest-scoring half settle at full time; an Over already won is decided early, as today. The
  replay tool follows one leg of each new market and agrees with the price table's grading on all 18 (test match).
  7 tests; suite 3,940 passed.
- New-markets task 9 done: `python -m Scripts.ops.new_markets_check` evaluates stored matches with the switch off and
  on (set inline, never `.env`). On the 54 golden matches with that day's prices: each read version grows about
  4.6 KB packed (median 62.2 to 66.8 KB) and the card builds in about 16 ms instead of 13; every new market had
  options on all 54, cards on 40. The design gains section 7.5.1, the exact block fields for the frontend, with a
  real wide block beside it. 2 tests; suite 3,942 passed; golden unchanged with the switches off.
- New-markets final review (self-review, 21 Dec): one fix. A team's corners leg (home, away, corners handicap)
  in the bet tracker could be decided early on one feed answer; the guard that waits for two agreeing answers
  (Man City v Leeds, 2 Dec) now covers every corners market. Suite 3,943 passed. Noted, not changed: a read made
  with the switch on but without new-market prices drops the ±0.5 handicap with no double chance in its place.
- Priced-markets task 1 done (plan 2026-12-18-priced-like-this-new-markets): `new_markets.flip` and `from_view`
  read tonight's bet from the other team's side (a team's goals or corners become the other side's, double chance
  and handicaps swap sides, a handicap keeps its side's line; shared markets stay). 22 tests; suite 3,965 passed.
- Priced-markets task 2 done: `services/priced_markets_store.py` builds `Index/priced_markets.sqlite3`, one row per
  finished past match and new-market bet with its chance from that bet's prices (two bookmakers at least) and its
  graded result; the price table wins over the OddsPapi backfill; built whole and swapped in. A scratch build on 20
  Dec's copies: 1,487 matches, 108,362 rows, from 13 Jan 2026, 7 s. Open item: the backfill's Jan-Feb matches can't
  be graded on half-time markets or cards (no half-time score stored before 20 Sep 2026); football-data's half-time
  goals could fill it. 6 tests; suite 3,971 passed.
- Priced-markets task 3 done: with `SPIX_PICK_EVIDENCE=priced`, a Most likely pick in a new market gets its groups
  (the home team's 12, the away team's 12, the league's 40) from the past-chances file, each past match read from
  the team's own side; a match without that bet or a void one is left out; at least two groups, as today. The pick
  carries its own `since` (the file's start); the card's window and the five markets are unchanged. Groups carry no
  means or detail line. 6 tests; suite 3,977 passed; golden unchanged.
- Priced-markets task 4 done: a best-effort refresh step `priced_markets_file` (`python -m Scripts.data_platform
  priced-markets`) rebuilds `Index/priced_markets.sqlite3` each morning while `SPIX_PICK_EVIDENCE` is on or priced, after
  the results are graded; a failure is a warning. `python -m Scripts.ops.priced_markets_check --out Research/<folder>`
  reports, per new market on Oct–Dec 2026, how many stand-in picks got groups and, per verdict, how many came in against
  the chance said (41 s on a copy of the real file; a report, not a gate). Needs a release, no `.env` line. 3 tests;
  suite 3,980 passed; golden unchanged.
- Priced-markets final review (self-review): the check now counts only the domestic leagues, as cards do. 1 test; suite
  3,981 passed.
- Priced-markets: the `priced_markets_file` refresh step now also waits for `SPIX_NEW_MARKETS=on` (orchestrator, 20 Dec):
  nothing reads its file before, and it stays clear of the OddsPapi backfill's writes. 1 test; suite 3,982 passed.
- OddsPapi history task 4 done: `python -m Scripts.ops.oddspapi_history_report --out Research/<folder>` reports the
  backfill's coverage by league and month and by bet, and on the matches the price table also holds, how far the two
  files' chances sit apart (cards alone). On 20 Dec's copy (488 priced matches, 1 Jan – 11 Feb 2026): the result, goals,
  both teams to score and team goals have 2+ bookmakers on every match, first-half markets on 59–97%; second-half goals
  and second-half btts come from William Hill alone, cards from Pinnacle alone, and corners have two bookmakers on the
  same line on only 12 matches, so the backfill adds little there. Bet365 (ES) returns nothing. No overlap with the
  price table yet (it starts 6 Oct). 2 tests; suite 3,985 passed.
- New-markets bench (plan 2026-12-18-new-markets-bench; owner, 20 Dec: build now, run once the backfill has landed).
  Task 1 done: `game_read/new_markets_data.py` gives every 2026 bench match's new-market bets with the market's chance
  (price table first, OddsPapi after) and the result graded on football-data's own score, half-time score, corners and
  cards (yellow 1, red 2). On 20 Dec's copies: 62,050 bets on 913 matches; football-data's grades agree with the price
  table's on 47,377 of 47,503 (every goals and half market; corners 10 differ; cards 116 of 1,684, so cards are
  reported apart). The bench's football-data file stops at 8 Nov 2026 and needs its 2026/27 files refreshed before the
  run. 3 tests; suite 3,988 passed.
- New-markets bench task 2 done: `game_read/half_shares.json` (committed), each league's first-half goal share (home and
  away, 2019–2024: 0.43–0.46 everywhere) and the extra spread of one team's corners and cards around its own mean
  (2017–2024; corners alpha 0.06–0.09, cards 0 in the Premier League and Championship, up to 0.11 in the Eredivisie).
  3 tests; suite 3,991 passed.
- New-markets bench task 3 done: three models in `game_read/models/`: `half-split.v1` (the bench's Dixon–Coles
  ratings, full-time goal means split by each league's first-half shares), `market-split.v1` (the market's own
  full-time goal model from football-data's prices, split the same way) and `team-counts.v1` (each team's corners and
  cards for and against, weighted to recent matches, negative binomial). Each walks forward day by day and prices any
  line its market offered. Not scored on 2026 yet: that year is kept for the one named run. 4 tests; suite 3,995
  passed.
- New-markets bench task 4 done: `python -m Scripts.ops.game_read_bench new-markets --models
  market,half-split,market-split,team-counts --confirm-locked --out Research/new-markets-bench-<date>` scores each
  model against the bookmakers on 2026, market by market: log loss against the market's on the same bets with its
  interval, D77's verdict (none under 300 bets), the Most likely hit rate against the chance said, the value return,
  and an Opportunities table. It refuses to run unnamed, on uncommitted code, or for a version already scored on 2026,
  and stops if the market against itself does not score zero. 4 tests; suite 3,999 passed. Task 5 (the one run)
  waits for the backfill and a refreshed football-data file.
- New-markets bench final review (self-review): the run now requires `--price-table` and `--oddspapi`, fresh copies of
  the server's two price files, so it can never read the Mac's stale ones. 1 test; suite 4,000 passed.
- Backfill speed (owner asked, 20 Dec): `oddspapi-history` gains `--books answering` (the six bookmakers that answered on
  the first 488 priced matches, three a request: 2 requests a match instead of 4; Bet365 (ES) and Marathonbet returned
  nothing) and `--leagues` (only those competitions; the UEFA cups' 543 matches before 6 Oct serve neither the bench
  nor Priced like this, which are domestic only). From 6 Oct the price table covers the bench, so `--until` can stop at
  a short overlap for the agreement check. 2 tests; suite 4,002 passed. Needs a release before the server can use it.
- Football-data 2026/27 refreshed (owner's OK, 20 Dec): the 10 files fetched again into
  `Research/game-read-bench/downloads/2026-12-20/`, now to 14 Dec. The bench file was rebuilt against the server's
  finished fixtures (exported read-only inside the gate): 1,484 of 1,485 matches this season linked (was 1,084, to
  8 Nov); older seasons unchanged (49,714 matches, 3,041,084 prices). Refetch once more just before the one run.
- Backfill paused 21 Dec 00:14 CET: after the release (25eda1c) a 5-match test and a 600 slice (owner's OK) priced 85
  matches with the six answering bookmakers, then OddsPapi answered `/v4/historical-odds` with 403 RESTRICTED_ACCESS
  (not a 429; the code of D142). Done 699 of 4,044 (571 priced, 128 no history); billable 118. The daily slice is
  cancelled until the owner decides. Not checked whether the account is restricted (a `/v4/account` call needs the
  owner's OK). If finished-match history is refused too, the true close (D146) cannot measure; no Value pick is waiting.
- **Market list changed (owner, 21 Dec, relayed by the orchestrator).** Out: team goals by half (105–108), highest half
  (11), both teams to score in each half (34, 35) and the first-half handicap (19). In, cards family: cards handicap
  (bet 81, 3 books, 1,197 of 1,268 matches) and home and away team cards (82, 83, 2 books each); bet 79 (European
  handicap, 1 book) stays out. Both teams to score in any half was looked at and dropped. Result: 14 new markets.
  Priced like this for 81–83 rests on the price table only (from 6 Oct): OddsPapi carried cards from Pinnacle alone.
  The bench's one 2026 run waits for this change. Plan: `docs/superpowers/plans/2026-12-21-new-markets-list-change.md`
  (6 tasks, behind `SPIX_NEW_MARKETS`, golden unchanged).
- List change task 1 done: the catalogue now holds the 14 new markets (cards handicap 81, home and away team cards 82
  and 83 in; the 8 out moved to a retired list so a read or a tracked leg from before still grades). Bet 81 is graded
  like the corners handicap (the home side's line, whole lines push). Suite 3,997 passed; golden unchanged.
  - **How a red card counts (plain words).** Spix counts a yellow as 1 card and a red as 2, and a second yellow that
    leads to a red is not counted again, so one player gives at most 3 cards (D61). The published rules of several
    sportsbooks settle card markets the same way. I could not read Bet365's, Pinnacle's or Betano's own rule pages
    (Bet365's refused the fetch), and a few books count differently (some count a second yellow and its red as 3).
    The data agree where they can: in matches without a red card, the bookmakers' fair chance for team cards Over
    and what came in on Spix's count are within 1–3 points (82: 42.5% said, 41.6% came in; 83: 44.6% and 41.2%). In
    matches with a red, Overs came in about 83% of the time against about 45% said, which any counting rule would
    give, so the data cannot tell the rules apart. Bets 81–83 are therefore graded on Spix's count, as bet 80 is.
- List change task 2 done: the wide list shows the cards family as total, handicap, home and away, and a match with
  only home team cards shows that market alone. The goal rules that keep picks winnable together drop the 8 markets.
  Suite 3,998 passed; golden unchanged.
- List change task 3 done: the bet tracker follows team cards and the card handicap on Spix's card count. A team's
  Over is decided once it passes the line; its Under and the handicap wait for full time, since a late red can still
  come. Before this fix they would have settled on goals. The owner dashboard no longer crashes on a pick in a retired
  market (it waits with a reason), and the reel grades 81–83 and old retired picks. Suite 4,002 passed; golden unchanged.
- List change task 4 done: Priced like this works for the card handicap and team cards from the price table, and a
  card pick says its history starts on 6 Oct (each new-market pick now gives its own market's start, not the file's).
  The OddsPapi backfill no longer keeps the 8 retired markets; rows it already fetched keep their names in its report.
  Suite 4,006 passed; golden unchanged.
- List change task 5 done: the bench's half-split and market-split price only the 7 goal and result markets left, and
  team-counts adds the card handicap and team cards (each team's cards on its own negative binomial, as its corners).
  Version names stay v1: no version has had its one 2026 run. Suite 4,008 passed; golden unchanged.
- List change task 6 done: the frontend's sample block (Everton v Chelsea) lists the 19 markets of the new list, and
  a second sample shows the four card markets for Fulham v Brentford (12 Dec). Spec sections 2, 6 and 7.5.1 follow the
  list. How often the new card markets can show (two bookmakers on a half line, price table of 21 Dec): the cards
  handicap on 66% of matches, each team's cards on 60%. The cards handicap reads the other way round from goals
  ("Fulham −0.5 cards" wins when Fulham get more cards), which the screens may need to say. Suite 4,009 passed;
  golden unchanged.
- OddsPapi one-match test (22 Dec, the owner's plan of 21 Dec): refused again, 403 RESTRICTED_ACCESS on
  `/v4/historical-odds` at the first call. No backfill was running before it; afterwards still 699 done, 571 priced,
  and no new log lines. No more OddsPapi history calls. The OddsPapi file stays at 571 priced matches (January to
  October 2026). The bench's one 2026 run can now go ahead on that file plus the price table, once the owner or the
  orchestrator says go.
- **New-markets bench, the one 2026 run (Plan 4 task 5, 22 Dec, orchestrator's go after the refused test).** Run
  09:02 UTC on 546fe2b (`--confirm-locked`, never rerun for these versions): 83,740 bets on 1,476 matches, with the
  price table (from 6 Oct) and OddsPapi's 571 matches (January to October); football-data refetched 22 Dec (to 21 Dec;
  the site now redirects to the address without "www"), the bench file rebuilt against the server's finished fixtures
  (1,569 of 1,570 linked). The zero line scored exactly zero. **In plain words: no model beats the bookmakers on any of
  the 14 new markets.** market-split comes closest: within ±0.25% of the market's log loss on all seven goals and
  result markets (best h1 goals −0.12%, interval −0.72% to +0.48%), so it adds nothing. half-split is worse on all
  seven (+0.6% to +2.6%). team-counts is worse on all seven corners and cards markets (+0.3% away corners to +3.8%
  home cards; cards total +3.0%, cards handicap +1.8%). Value bets lose on 20 of 21 rows; the one positive
  (team-counts away corners, +1.5% on 1,298 bets) sits inside a log loss that does not beat the market. Most likely
  picks come in below what they said in most rows (team-counts by 3–8 points, half-split by up to 6; market-split
  within about 2.5). So on these 14 markets no Spix model adds anything to the bookmakers' own chances.
  Report: `Research/new-markets-bench-2026-12-22/report.md`. Nothing changes live.
- Spec wording fixed (23 Dec, found by the frontend): "Brentford +0.5 cards" wins when Brentford get as many cards as
  Fulham or more, not "as many or fewer". The cards handicap is graded exactly like goals (market_results and the
  tracker's rules both); only the sides' meaning differs (−0.5 is the team expected to get more cards), so "reads the
  other way round" above means that and nothing more. No member-facing text used the slip: the tracker's messages
  name a leg by its label.
- Card messages for the new card bets (owner, 23 Dec: "yes sure"). The tracker now says "on Spix's count" on every
  card leg, not only total cards. Team cards name the team and its own count ("Everton 2 cards on Spix's count. 1 more
  needed."); the cards handicap shows both teams' counts with nothing needed ("Everton 3, Chelsea 2 cards on Spix's
  count."), from the followed match the tracker already saves (no new column). The other team's card is news, not a
  correction; a count going down is a correction. Total cards messages are unchanged (pinned by a test). Replay: 20
  matches, 480 of 480 legs agree. 4 tests; suite 4,013 passed. Found on the way, not changed: `/api/bets` accepts
  new-market legs while `SPIX_NEW_MARKETS` is off (it checks only `supported()`); the site never offers them, so none
  has been tracked.
- Tracking lock (owner, 23 Dec: "Yes, add the lock"). `POST /api/bets` now refuses a leg in a new market while
  `SPIX_NEW_MARKETS` is off, and a leg in a retired market always (Spix no longer offers those, switch on or off), with
  "Spix doesn't offer this market." (kind `market_not_offered`). Total cards is today's market and is not affected. A
  bet already saved is still graded and messaged whatever the switch says. `bet_tracker_rules.offered()`; 2 tests
  (the third case, a saved bet settling while off, already held and is now pinned); suite 4,015 passed.
- Most likely from every market (owner, 23 Dec: "every new market to be eligible for being picked inside most likely";
  chose the likeliest rule over the fairest one). On a wide read (`SPIX_NEW_MARKETS=on`) the likeliest rule now draws
  from all 19 markets, not today's five plus double chance: the likeliest bets at 50% or more and priced 1.30 or more,
  one bet per family, all able to win together on first-half and second-half scores. Off, nothing changes (golden
  unchanged). A pick's "why" names only a figure that fits: corners markets the match's corners, none for cards or
  one half. On the 54 golden matches with the switch on inline and their own price-table rows, Most likely changes on
  41; 51 picks come from markets the old pool did not have (first-half goals 12, corners handicap 17,
  home or away goals 14, second-half goals 6, away corners 1, second-half result 1) and 18 are double chance. The
  new picks are often a team to score or a corners handicap at +1.5, priced near the 1.30 floor. The sample block
  and card (Everton v Chelsea) now show first-half over 0.5 goals, corners over 8.5 and Chelsea or draw, with no
  Priced like this rows (those markets' history starts 6 Oct). `shadow_picks` keeps recording the old pool as
  `likeliest`. 3 tests (one replaced); suite 4,017 passed. **`SPIX_NEW_MARKETS` has been on in the server's `.env`
  since 23 Dec 01:40 EET (owner), so releasing this changes Most likely on new reads at once, with no further switch
  step.** Way back: release 32b6ab3 (tag `prod-2026-12-22-2329`), or `SPIX_NEW_MARKETS=off` and a website restart.
  The frontend's `static/preview/new-markets-card.json` is copied from the regenerated card, identical (its test
  checks it byte for byte).
- Priced like this for the new-market picks, measured 23 Dec on copies of the server's price table and
  `priced_markets.sqlite3` (built 23 Dec 07:27 UTC), each match's history cut at its kickoff: on the 87 domestic
  matches of 18–22 Dec, the all-markets rule gives 132 new-market Most likely picks, and 113 would show rows. All
  double chance (40), team goals (29), second-half goals (12) and half results (7) picks would; first-half goals 16 of
  17, team corners 2 of 3, the corners handicap 7 of 24. A team row needs 6 past matches with the same handicap line,
  priced only from 6 Oct; +1.5 works, lines like +3.5 or +6.5 rarely repeat. Of the 19 without rows, 15 had 1 of the
  3 rows, 4 none. Fills in by itself week by week. Nothing changed; no requests.

- 27 Dec, backend (owner: "some like cards, goals in a half, are not being tracked"): cards and half-time picks now
  settle everywhere. **Cause:** those markets are graded on the match's cards and half-time score, which come from its
  events. The Fixtures tab and the Research Area's played-match report handed the grader only the score and corners, so
  the picks waited for ever, and one waiting pick hid the match's whole tally. The owner dashboard left every new
  market that needs them waiting on purpose. The home page's reel and tracked bets already had both. **Fix:** one
  helper (`market_results.half_time_and_cards`) reads both from the stored events, or from the live answer before the
  refresh; the dashboard file gains four columns by itself. A match whose events do not add up to its score still
  waits. On the server all 79 finished matches of 19-22 Dec have both, so past picks settle after the release with no
  backfill, API request, migration or `.env` line. To go live: a release, a website restart and an owner dashboard
  restart. Python 4,044 passed, 5 skipped; golden no changes across 54 fixtures.
- 27 Dec, found on the way: `test_new_markets_display_web.js` passes only with the clock in the Paris time zone (its
  saved hashes hold a clock time), so it fails on a Mac set to Bucharest; the frontend's to fix. With
  `TZ=Europe/Paris` all 32 JS files pass. The Fixtures tab's "why" line (`fxWhy`) has no wording for the new markets;
  also the frontend's.
- 27 Dec, frontend: both findings above fixed. `test_new_markets_display_web.js` pins its own time zone (checked on
  Bucharest, Paris, UTC and New York). The Fixtures tab's "why" line now words the 14 new markets, e.g. "Palace had 1
  corner", "Chelsea won the second half 2–1", "5 cards on Spix's count"; a total of 1 reads "1 goal". Double chance,
  team goals and the corners markets show it now. **Half-time and cards lines stay empty until the match route sends
  two fields:** `half_time: {home, away}` and `cards: {home, away}` (Spix's count), the facts the picks were graded on;
  the frontend does not recount them, because the panel's events leave out reds cancelled by VAR. For the backend.
  fixtures-tab.js `why-20261227a`. 32 JS files pass; Python 4,044 passed, 5 skipped.
- 27 Dec, backend: `/api/fixtures-tab/match/{event_id}` now sends `half_time` and `cards`, the same facts its picks are
  graded on. Each is null until the match is finished, or when its events do not give it, so the frontend's half-time
  and cards lines fill in. Goes live with the same release. Python 4,045 passed, 5 skipped; golden no changes; 32 JS
  files pass.

### D162: Most likely only with Priced like this (owner, 26 Dec 2026)

"lets keep gathering and saving data for each market that we are currently using, but do not recommend picks that
cannot display priced liked this". The owner's answers: a bet without rows gives way to the next likeliest; no Most
likely in the European cups; every pick, today's five markets too. Data for all 19 markets keeps being saved daily.
Design `docs/superpowers/specs/2026-12-26-most-likely-priced-only-design.md` (owner approved 26 Dec), plan
`docs/superpowers/plans/2026-12-26-most-likely-priced-only.md`.
- Task 1 (done): engine switch `SPIX_MOST_LIKELY_PRICED` (off; recorded on each read, pinned off in the tests).
  `most_likely` and `best_bets` take a `keep` check, asked only about a bet that fits; `block` takes it for a read
  that recorded the switch, fails closed without one, and an empty list carries `most_likely_gap` (`not_domestic`,
  `no_priced_rows`, `unavailable`). 8 tests; suite 4,025 passed; golden unchanged.
- Task 2 (done): `priced_groups.pick_evidence_v2` is one bet's Priced like this, taken out of `build_v2` unchanged, so
  the check and the evidence shown are the same function. `PricedPickEvidence.check_for(fixture, now=)` gives a card's
  check (answers cached per bet), or `not_domestic`, or `unavailable` (no teams, the past-prices file not read, the
  database busy). `build_match_read_card(read, priced_check=)` passes it to the block; every website card (board, match
  page, Live tab, Fixtures tab) gives the priced service's, whatever `SPIX_PICK_EVIDENCE` shows. 7 tests; suite 4,032
  passed; golden unchanged.
- Task 3 (done): `home_wins.shown_at_kickoff` (the wins reel and the before-kickoff file) gives every card the same
  check, its database reads inside the gate the loader already holds; the owner dashboard's `log_most_likely` checks
  a priced read's match with the website's service. So the reel and the dashboard grade the Most likely the site
  showed. 3 tests; suite 4,035 passed; golden unchanged.
- Task 4 (done): measured on the 87 domestic matches of 18–22 Dec with copies of the server's past-prices files and
  the website's check: every match keeps 3 picks; Most likely changes on 19 (corners handicaps give way 17 times,
  mostly to total corners). The check takes about 16 ms a card the first time and 0.1 ms after: its answers are kept
  until the past-prices files change (1 test). Suite 4,036 passed; golden unchanged; JS 32 of 32.
- **Off until the owner says (released or not).** To turn on: release, then `SPIX_MOST_LIKELY_PRICED=on` in the
  server's `.env` and a website restart; reads made from then on follow the rule (a match more than 2 hours away gets
  a new read about every 6 hours). **Way back:** `SPIX_MOST_LIKELY_PRICED=off` and a website restart (reads made while
  on keep their list); or the release before this one. The frontend needs `most_likely_gap` (`not_domestic`,
  `no_priced_rows`, `unavailable`) for an empty list's words.
- Correction (26 Dec, the orchestrator's note): the check runs when a card is served, so before kickoff day a read's
  Most likely can change after a daily refresh, as a bet gains or loses rows. Only matches dated before kickoff day
  count, so after the kickoff-day refresh it holds (unless the match kicks off before that refresh finishes). The
  design said the list "stays put"; fixed there.
- 27 Dec, fixed before the switch: the Fixtures tab's tally, the Research Area and the Research Assistant built their
  cards without the Priced like this check, so with the switch on they would have shown no Most likely (it fails
  closed). All three now use the match page's (`match_reads.priced_check`). Nothing changes while the switch is off.
- 27 Dec, frontend: an empty list says why (owner approved the words on 27 Dec, mockup
  https://claude.ai/artifact/9DSbiqtPEK99H84UVne7n3). With `most_likely_gap` on a priced match, the match page's section
  and the board card each carry their own sentence for `not_domestic`, `no_priced_rows` and `unavailable`; Value and
  "Explore the match" stay. Without the key nothing changes, so it is safe with the switch off. app.js
  `picks-20261227a`. 32 JS files pass.

**D163 — Most likely is called Spix's picks (27 Dec; owner: "lets swap the most likely branding into spix's picks";
frontend, D-number from the orchestrator).** The name changes wherever the site shows it: the match page, the board
card ("Spix's pick", one bet), a started match's kept picks, the Fixtures panel (its empty line reads "No Spix's picks
for this match."), the played-match report and the home page's reel and record ("Spix made 353 picks … It also made 10
Value picks"). Value keeps its name, and the data still calls the list `most_likely`. The owner dashboard and the
landing-page preview keep the old name. Display only. app.js `picks-20261227b`, fixtures-tab.js `picks-20261227a`,
home-wins.js `wins-20261227a`, the research files `research-20261227a`. 32 JS files pass.

**D164 — "Spix's pick" in Explore the match only on the bets listed at the top (27 Dec; owner: "lets go with your
recommendation"; frontend, D-number from the orchestrator).** A market's suggestion used to read "Spix's pick" for
today's five markets even when the list above did not hold it, so one match page could show five picks for a list of
three. Now only a bet under Spix's picks carries the mark, in any market, and its market opens on that bet's line;
every other suggestion reads "More likely". The board's "N suggestions" counts the listed picks and value picks. This
replaces the 23 and 24 Dec rules (D161). Display only: the data is untouched (`spix_leans` is no longer read). app.js
`picks-20261227c`. 32 JS files pass.

**D165 — Matchday redesign (27 Dec; owner picked the tinted version from the mockups; frontend, D-number from the
orchestrator).** The card swaps its halves: the match on top (two stacked teams with crests, the time on the right), the
bet below on a tint (Spix's pick, its chance and the odds tile), then the referee and "View match". Dates, league filters
and cards are rounded, on Matchday only (owner): Best Bets, Fixtures, the Research Area and Tracked keep D145's square
look. Leagues playing on the chosen day come first, each with its number of matches to come (started matches are counted
under Live); the board now asks the schedule for the whole day to know this, and keeps the usual order when that fails.
The loading outline has the new card's shape. Display only. Checked on real cards for 27 and 29 Dec: desktop, tablet,
phone, dark. style.css and app.js `matchday-20261227a`, loaders `loaders-20261227a`. 32 JS files pass.

### D175

**D175 — The Parlays tab (30 Dec; owner chose "One at a time" of three mockups: "You will build one at a time";
frontend).** Spec `docs/superpowers/specs/2026-12-30-parlays-tab-design.md`; the parlays are D171's and the days D178's,
and it needs D178 to show anything. Its own tab after Matchday (`#parlays`): today and the 14 days before it, the day's list,
one parlay in full with its reasons as bars. **The owner's record decision:** it starts on 16 December and is a moving
window ("not keep showcasing the older bets, as the model behind it might change when we find new edge"). Backend and
frontend had advised starting on 30 December, because 16 to 29 December are a replay on matches that helped choose the
rules. They show without a label (owner, through the orchestrator: no real users yet, and the last of them leaves the window
on 13 January), but never add to the page's win count, and the page cannot browse outside the window. **If members get in
before 13 January, the label question comes back to the owner.** Inside the window every parlay shows, won or lost. One tap puts the whole parlay in the slip, all of it or none (`slip.addAll`); a slip with other bets is
asked about first: a new slip, or add to it (owner). Seven tab names fit one row from 820px. New files `parlays.js`,
`parlays.css` (`parlays-20261230b`); app.js and style.css are `parlays-20261230a`. The match page's parlays come later (owner). Checked
on the replay's days: desktop, tablet, phone, light, dark, every state, the slip. Then against backend's D178 (e2442f6)
on six dates from 30 December to 13 January: 128 views, none broken, and on the 13th no replayed day is left.
**Follow-up, 30 Dec (owner asked backend for quicker results):** finished bets are marked while a parlay still runs, "1 of 3
bets in so far"; a lost bet says the parlay cannot win; a `provisional` result says the morning confirms it. The page asks
every minute while a parlay runs. `parlays.js` is `parlays-20261230c`. Works with today's data too.

### D180

**D180 — Words for the parlays' new reasons (30 Dec; backend's request for D179; frontend).** Seven new kinds of reason on the
Parlays tab, in the spec's table (`docs/superpowers/specs/2026-12-30-parlays-tab-design.md`). The heading is worked out from
the bet and the numbers together, so it cannot read against the bet. Only the strongest reason shows, not `also`. Checked on the
499 bets of D179's replay: each has a reason, none broken. Days picked by version 1 read as before, so it works with today's data;
**to be released together with D179**, which would otherwise show bets without a reason. `parlays.js` and `parlays.css`
are `parlays-20261230d`. The owner approved the wording on mockups (30 Dec), as built.

### D176

**D176 — Fixtures tab: the Prices tab with every market (30 Dec; owner approved the mockup: "dropdown version looks
good, go ahead and build it"; frontend).** Spec `docs/superpowers/specs/2026-12-30-fixture-prices-design.md`; the data is
D177's and both must be released together, since the old four-market tables are gone. 19 markets and about 200 prices in
place of 9: one chart that opens on the match's biggest move and follows any tapped price, six rows that open (Result,
Goals, Both teams score, Handicap, Corners, Cards) with a menu for their versions, and every price at any moment before
kickoff by dragging along the chart or with Replay. Bets the score has decided are marked, goals during the match, corners
and cards at full time; nothing in or after extra time, which the old tab marked wrongly after 120 minutes. The history is
asked only when the tab is opened, once after kickoff. A live refresh leaves an open menu and the reader's place alone.
New file `fixture-prices.js`, `prices-20261230a` with fixtures-tab.js and .css. Display only. Checked on Tottenham v
Brighton, Manchester United v Sunderland and v Nottingham Forest from the server's archive (desktop, phone, dark, drag,
replay, menu), and on 91 matches of 13 competitions through backend's D177 (0eaff27): 37,926 states, none broken.
37 JS files pass.

### D173

**D173 — Research Area: sixteen more statistics, no new block (29 Dec; owner approved the renders: "LGTM lets go. start
building"; frontend).** Spec and progress `docs/superpowers/specs/2026-12-29-research-statistics-design.md`; the data is
D174's, and each part hides without it. The minutes sit inside the chart (owner), not in a block of their own.
Task 1, the team page: goals and cards by half, with Spix's first-half and second-half chance and price for the match's
goals; Clean sheet and Failed to score beside Both score; Win or draw and Win by 2+ beside Win, with their chances; the
chart by minute, with who scored first and how those matches ended; the expected goals fold answers before it is opened
(its chart by match stays inside); "Short rest" on the next match, only for a team with three days or fewer, because Spix
does not store every cup. In a half, the tapped match and the second bet still speak of the whole match. Checked on
Manchester United's real season (D174's fields filled by a local stand-in): desktop, phone, dark. Display only.
Task 2, the player and goalkeeper page: facts under the name (starts out of the club's matches, usual minutes, penalties,
share of the team's shots at 10% or more) in place of the two old chips; goals, assists and bookings by minute, penalties
marked P; Passes as a new bet, ten at a time; goalkeepers open on Saves. A match whose minutes disagree with the player's
own numbers (Bruno Fernandes has one such assist) is left out of the minutes. Dragging checked in a real browser.
Task 3, the referee page: fouls per card and penalties given under the name; cards, and each side's cards, by half and by
minute. Last season has no minutes, so those views say "Matches since August 2026 only".
Task 4, checked against backend's D174 code (876bea5) on the Mac's records of 7 Dec: ten teams, ten players, one referee;
26,256 page states drawn, no gap or contradiction, and every half adds up to the total beside it. Tidied from it: a player
who usually lasts 85 minutes or more "plays the full match"; "Takes the penalties" needs two taken; a second yellow that
comes as two cards stays in the bookings chart. Research files `research-20261229e`. 36 JS files pass; suite 4,135 passed.

### D170

**D170 — Matchday fills rows, and the main tabs stay still (29 Dec; owner approved the mockup: "Looks good. Lets push
this to prod"; frontend).** The all-leagues board gave each league its own column, so one league left two thirds of the page
empty; 31 of 104 matchdays since 14 Aug had one or two leagues. Now `boardRows` (app.js) places matches left to right: a
big league uses the full width, short leagues share a row and never split, a longer one may start beside a short one and
carry on below, with its name again in grey. 17 Dec (18 Conference League matches) goes from 5.2 screens to 1.8. Leagues
keep their order, except that a short one may come forward to fill a gap. With too few matches for one row (one or two on
the full page) the cards widen and show all of Spix's picks. The same rows serve a single league; phones and the Live tab
look as before. Places are worked out again when the width changes (window, slip), without redrawing. The tabs' names no
longer roll under the pointer: they turn accent, and a test keeps later tabs still. Display only. Checked on the server's
matchdays of 29 Dec to 4 Jan: desktop, tablet, phone, light, dark, Live, slip open, search, filters, open and back.
style.css and app.js `matchday-20261229a`. 35 JS files pass.

### D179

**D179 — Parlays, version 2: the strongest signals decide (30 Dec; owner asked for more signals and chose the direction;
backend).** Design `docs/superpowers/specs/2026-12-30-parlays-v2-design.md`, approved by the owner 30 Dec ("i agree, build it"). Plan
`docs/superpowers/plans/2026-12-30-parlays-v2.md`. `parlays.v1` keeps its daily run. The research is under D171.
- One pool of cards, goals, results, double chance and handicaps, at most one card bet a parlay. Doubles by value, trebles by
  chance. Referees as today; eleven signals of the odds overreacting to form replace the single scoring run.
- With the final weights (2013–2022 only): the gain on unseen seasons 2016–2022 is +22.4 in log-likelihood (+10.0 for the scoring
  run), t = 6.9, slope 0.79. This season: 127 doubles at 3.06, 43.3% won, expected +9.4%, +30.4% [+1.2, +58.8]; 82 trebles at
  3.39, 36.6% won, expected +6.1%, +8.7% [−26.2, +44.6].
- **Corrected while planning, after the approval:** that test counted rest in hours, not calendar days as the weights were learned,
  let in bets Pinnacle does not price, and used card bets from before D172. Tested as designed: 123 doubles at 3.06, 39.8% won,
  expected +8.8%, returned +19.4% [−5.5, +46.3]; 83 trebles at 3.43, 37.3% won, expected +5.9%, +12.7% [−21.2, +46.6]. The design's words stand, not the better returns.
- **Built, task 1:** `services/mixed_parlays_v2.py`, sharing version 1's odds, scorelines and card bets; version 1's picks do not
  move (172 of 172). On 2013–2022 all 71,002 sides × 11 signals equal the research's.
- **The exam passed (30 Dec, once).** Seasons 2023–2025, 21,422 sides: the model's move turned up with slope 0.91 [0.54, 1.27];
  2023 0.78, 2024 1.10, 2025 0.84, each above zero. Version 1's: 1.00 [0.43, 1.56], a smaller move.
  - **Shown beside it, not deciding: its single bets at the average odds did not make money there.** Best bet a match, 1.25 to 2.60:
    from −1% value 1,788 bets +0.0% [−4.2, +4.5] (expected +0.8%); from 0% 1,049 bets −3.7% [−9.1, +1.9] (+1.8%); from +2% 354
    bets +0.2% [−9.0, +9.3] (+3.7%). No Pinnacle, no team goals and no cards there, so fewer good bets than Spix sees; but the
    signals are right about goals more surely than they are worth money.
- **The replay matches.** All 123 doubles are the same and 2 more are made; 82 of 83 trebles are the same and one differs. Two matches
  explain it: 1575540 was moved a day (the test kept the old day), and 1575529 (the outsider's odds are 21% above Pinnacle's, which
  made the test skip the whole match and not only that bet).
- **Reviewed by a fresh reviewer; two faults in the reasons fixed, no pick moved:** a team with under ten matches gave "form" with no
  points as a reason (now never named), and on one side's goals `raises` spoke of the whole match (now of that side: 470 reasons in
  the replay, none against its bet).
- **Known limit, as in version 1:** a match that went to extra time is not stored with 90-minute numbers, so rest and runs skip
  it. It matters from the spring knock-outs: a side that played 120 minutes on Thursday does not count as short of rest.
- **The page needs the frontend's new reasons first:** today it shows none for the new kinds. Release both together.
- **Both versions are recorded in one run and one transaction, and a day shows its newest.** Version 1's picks are never shown or
  counted on the page. A day that has a record already is left alone, so a midday release changes nothing members have seen;
  version 2 starts the next morning. The report reads the versions apart. `season` (a domestic league's own rounds) comes from `day_inputs`.
- **Finding (30 Dec, owner asked whether 4.9 cards against 4.7 is worth a stake): it is not.** The rules set no lowest strictness, so a
  card bet can clear break-even mostly on the +0.1321 every card bet gets, and still say "strict referee". Both versions.
  - 23,139 matches, 2019–2026, no odds: strictness 0 to 0.10 gave +0.02 cards above the league [−0.07, +0.11], 0.10 to 0.25 +0.13, 0.25 to
    0.40 +0.33, above that +0.35. This season's odds (980 matches): Over won 50.0% at 0 to 0.10 (market 48.9%), about 60% from 0.10 up.
  - Cut-offs fixed before looking, version 2 replayed on 9 Oct–28 Dec: from 0.25 (about 0.35 cards a match after 60 matches) 171 card bets
    of 379, +10.4% [−1.1, +20.8] against +6.9% [−0.1, +13.9]; 195 parlays of 208, +25.9% [+1.1, +51.4] against +19.1% [−5.0, +43.8].
    Within luck: the money does not separate the cut-offs. 0.25 rests on the seven seasons of cards.
  - Waits for the owner. Nothing changed. Script and output: `Research/card-referee-cutoff-2026-12-30/`.

### D184: How many matches there were to pick from (1 Jan; the owner approved the frontend's words; backend)

On a day without football the Parlays tab said "Nothing was good enough", as on 31 December. Each day of `/api/parlays` and
`/api/parlays/recent` now carries `matches`: the matches still to start, with time enough before kickoff, when the day was
picked. 0 means there was nothing to pick from (no football, or only early kickoffs); null means unknown: not picked yet,
no record, a replayed day, or a missed day, whose row stores 0 though nobody looked. Read from the `days` table as stored:
no pick, schema, switch or `.env` change. The frontend's words change only on 0. Suite 4,293 passed, 5 skipped.

**1 January findings, read on the server.** Version 3's first day was recorded at 11:19 with versions 1 and 2 beside it: 2
doubles and 1 treble from 13 matches. The lowest strictness dropped three referees version 2 used (about 0.02, 0.16 and 0.20)
and kept two (about 0.28 and 0.31). All eight of its other bets gave rest days as their first reason, in a week when teams play
every three days: look again on normal weeks, for D181 too (rest was the reason for 32 of 106 picks on 31 December).

### D182: Parlays, version 3: a card bet needs a clearly strict referee (31 Dec; owner: "yes to both"; backend)

- Version 2 with one change: strictness above 0.25 (about 0.35 cards a match above the league). The evidence is under D179's finding of
  30 Dec: under 0.10 nothing, 0.10 to 0.25 +0.13 cards, from 0.25 +0.33 and more, over 23,139 matches.
- `services/mixed_parlays_v3.py`; everything else is version 2's own functions. Versions 2 and 1 are still recorded beside it and
  shown nowhere. Starts with the first morning run after a release; days already recorded stay. No schema, `.env` or wording change.
- The production code gives the test's own numbers on 9 Oct–28 Dec: 171 card bets (version 2: 379), 116 doubles (125), 79 trebles (83).
- 8 tests; suite 4,247 passed, 5 skipped. Version 1's replay 172 of 172. Golden unchanged. Not released: waits for the owner's OK.
- **Way back: not the release before it once a day is recorded.** That release shows a day's newest version and has no minimum for
  `parlays.v3`, so the page would fail while such a parlay is still open (`MINIMUM` in `mixed_parlays_view.py`). Take `mixed_parlays_v3` out of `RULES` in a
  small release instead; days recorded keep version 3. Before the first morning run, the release before it is safe.

### D185: The new top of the match page (2 Jan; owner: "do option a, you can build it and send it to the orchestrator"; frontend)

The "How Spix reads it" panel is gone; its figures are the headline, with more stats (owner: "lets add more stats to it"). Mockup, option A:
https://claude.ai/artifact/VB6hSbeFGimKtw8hhYL814; looks in DESIGN.md, "The top of the match page". The page before it is the start commit.
- **From the card, at once:** each team's chance and goals expected, the draw, the lead sentence, over 2.5 goals, both teams to score,
  corners. The day reads "Fri 1 Jan", also on the plain headline that matches without the chances keep.
- **From `/api/research/matches/{id}`, a moment later (about 0.5 s on the server, 3 s for the first match):** last five results, expected
  cards, the referee's cards a match beside the competition's average (from 5 matches), averages of the last ten matches (from 3) and
  the last meeting, named by its competition because Spix does not store every cup. An error, or the refresh's 503, leaves them out.
  No new route, no paid request: the line-ups in that answer are the ones the page already asks for.
- Display only: no pick, schema or `.env` change. `app.js` and `style.css` are `match-20270102a`. New test `test_match_top_web.js`. Way
  back: the release before it.
- Checked in the app on Brighton v Brentford (8 Nov) and Everton v Chelsea (17 Oct) with their stats from the Mac's copy: desktop, phone,
  light, dark, open, waiting (the picks do not move), failed, the longest names. Not yet checked against the server's data in the built page.
- **Found, not fixed:** in Line-ups, "Most starts, last 5" beside a long team name makes the page wider than a phone (Mönchengladbach).
- The mockup's Matchday part (a day bar and time filters) is not decided.

### D183: The short card for Spix's picks, with the reason (1 Jan; owner: "the new design looks good. go ahead and build it"; frontend)

The words for D181, on a card that is easier to read on a phone (owner, 31 Dec: "make the text less hard on the eyes").
Mockup approved 1 Jan: https://claude.ai/artifact/S88PCieJs6vy5Nhnx97hwX. Looks in DESIGN.md, "The short card".
- **On every Priced like this read, so members see the new card at the release, before the switch.** Reads without D181's
  `reason` show the same card without that part; their detail line moves inside the past matches. Older and unpriced reads
  draw as before. With the switch on, each pick says why: the Parlays tab's headings (`plyReason`, so the two cannot drift
  apart) and a new whole sentence under them. A reason not known yet, or without its figures, is left out. Only the
  strongest reason shows, not `also`; no referee is named, so a missing name is no problem.
- **Gone from these cards, as in the mockup:** the market label, the "i" that explains the chance (Value keeps it), "As
  priced", the odds range and "price said 5.5" (both in the sheet behind each row), and the legend over the strip.
- **New empty case `no_candidate`:** "None of the likely bets has odds Spix would pick", on the match page and the board.
- A pick's past matches stay open, and the strip stays where it was swiped to, when a bet is added.
- Display only. **Must be live before `SPIX_BEST_BETS=reasoned`.** Way back: the release before it, with the switch on
  `likeliest`. `app.js` and `style.css` are `picks-20270101a`. New test `test_short_picks_web.js`.
- Checked in the app on real December matches: phone, tablet, desktop, light, dark, with and without a reason, adding a bet,
  opening a row. All eight kinds of reason are tested; the real records so far hold two of them (22 bets, none broken).
- **With the backend's D184, its frontend part (owner approved the words, 1 Jan):** on a day whose `matches` is 0 the Parlays tab
  says "No parlays today. There were no matches to pick from in the leagues Spix covers." Any other count, null or no count keeps
  "Nothing was good enough", so it works before D184 too. `parlays.js` is `parlays-20270101a`; `parlays.css` is unchanged.

### D181: Spix's picks chosen by price, with a reason (31 Dec; owner: "run it", then "write the design"; backend)

Design `docs/superpowers/specs/2026-12-31-spix-picks-selection-design.md`, approved 31 Dec without the lowest odds on each pick ("yes to all except
nr 4"). Plan `docs/superpowers/plans/2026-12-31-spix-picks-selection.md`, all tasks done. **Built, not released; the switch stays `likeliest`.**
- `SPIX_BEST_BETS=reasoned`: the best-priced likely bets (50% or more, 1.30 to 1.90), two always, a third only from 2% below break-even, each
  with a `reason` in the parlays' kinds and `why` null (`reasoned_picks.py`). Priced like this stays a condition (D162).
- `Index/pick_signals.sqlite3`: the next five days' signals, after each hourly schedule sync (about 1 s); each read keeps its match's.
- Hidden record from the first release: today's rule and this one from the read shown at kickoff, under the same check (`hidden_picks` in the
  price table's file; `shadow_picks` rules `likeliest-priced` and `reasoned`). It goes on after the switch.
- The production rule makes 2,083 of the replay's 2,093 picks. The rest: total cards without a Pinnacle price take the parlays' way of removing
  the margin (7 matches), and bets the test could not grade or the card does not offer (4 matches). No reason speaks against its Over or Under.
- With the card's own bets (no 0.5 handicap): the site today −5.5% [−7.6, −3.4], this rule −2.4% [−6.9, +1.7], +3.0 points [−1.8, +7.5]. Two or
  more picks on 66% of matches in October, 100% in December. On the server's 53 current reads every match has at least two picks (without the
  Priced like this check) and the card takes 5.5 ms more.
- **A fresh reviewer found no critical fault; four important ones fixed test-first:** the signals' build time made every match a new read each
  hour; the signals went half an hour before kickoff; a new column would have stopped the release before this one writing the before-kickoff file
  after a rollback; the hidden record would have lost today's rule after the switch. Also fixed: damaged data could cost a card its picks.
- 44 new tests; suite 4,291 passed, 5 skipped; golden unchanged; parlay versions 1, 2 and 3 replay as before.
- **Before the switch:** the frontend's words for the reasons and for the new gap `no_candidate`. `SPIX_PICK_NOTES` must stay off (its notes say
  "the likeliest option"). Way back: `SPIX_BEST_BETS=likeliest` and a restart; the code itself can be rolled back freely.
- Known limits: rest counts matches played, so a match four days ahead does not know of one in between until it is played. In 1.6% of picks
  the card shows a chance just under 50%, because the rule's own chance is not shown.

Rules fixed before looking; this season's 1,020 domestic matches (9 Oct–28 Dec), odds as the morning had them, cards settled as since D172.
Script, output and picks: `Research/picks-signals-2026-12-31/`. "Today" is the likeliest rule without the Priced like this check.

| Rule | A match | 2 or more | Won | Odds | Return |
|---|---|---|---|---|---|
| Today, likeliest from 1.30 | 3.00 | 100% | 68.8% | 1.36 | −6.7% [−8.9, −4.4] |
| Fairest against Pinnacle, from −4%, 1.30–1.90 | 2.50 | 91% | 62.1% | 1.57 | −3.6% [−6.5, −0.9] |
| The same with the parlays' signals and the referee limit (0.25), market middle | 2.38 | 91% | 62.9% | 1.56 | −3.3% [−7.5, +0.5] |
| Signals, two always, a third only from −2% | 2.06 | 99% | 63.6% | 1.55 | −2.5% [−6.5, +1.6] |
| Signals, only bets from −2%, likeliest first | 1.14 | 35% | 64.9% | 1.55 | −0.8% [−6.2, +4.1] |

- **The 29 Dec figure for the fairest rule (−0.9%) does not hold on morning odds:** it used the last odds before kickoff and card results
  from before D172. On the same all-leagues footing it is −2.7% [−5.6, +0.1].
- **The signals do not measurably raise the return at 2–3 picks a match:** +0.1 points [−3.6, +3.7] over the fairest rule. They point the
  right way (bets they raise beat the market's chance, in all four groups), but move a chance by 1 point on average, less than the margin.
- Two always against today: +4.1 points [−0.5, +8.5]. No rule here is above break-even. Waits for the owner; nothing changed.
- **Corrected while writing the design: with Priced like this required (D162), as the site does, most of the gain goes.** The site's rule
  returns −4.8% [−6.8, −2.9] (not −6.7%), two always −3.4% [−7.5, +0.3]: +1.4 points [−3.2, +5.7]. The odds give up 3.6% against 4.3%.
  The fairly priced picks returned −2.8% [−8.8, +2.9], so the "Spix's strongest" mark offered to the owner is dropped.

### D178

**D178 — The parlays tab's two weeks (30 Dec; owner's decisions through the frontend and the orchestrator; backend, for the
frontend's D175).** `GET /api/parlays/recent` (`parlays-recent.v1`): today and the 14 days before it, oldest first, each a
`parlays.v1` answer plus `replayed`. No rule, live record, switch or `.env` change.
- **The record on the page starts on 16 December (owner).** 16 to 29 December are not live: the released rules run afterwards on
  the odds archived by 11:30 each day, with each referee assumed named by then. They sit in
  `services/mixed_parlays_replayed.json` with parlay ids below zero. They never enter `mixed_parlays.sqlite3`, its eight-week
  report, the wins reel or the scorecard, and `/api/parlays` (`date`, `event_id`, `previous`, `next`) does not know them.
- **No label on those days (owner, 30 Dec):** there are no real users yet, and the window drops them before members arrive.
  Backend and frontend had both advised starting on 30 December: the rules were chosen, and the card weights fitted, on matches
  up to 28 December, so these days look better than new ones will. The page leaves them out of its win count (`replayed`).
  **The last replayed day leaves the page on 13 January 2027** (tested); opening to members before then would show them.
- **Results as the matches end (30 Dec; owner: "go ahead").** A parlay's bets are graded from the live poller's last answer once
  their match is over, by the record's own grader, when the page is read; the parlay follows when all its matches have ended.
  It is `provisional` and nothing is stored: the morning's record has the last word. As in the Fixtures tab, the feed does not
  say whether a booked substitute played, so a card result can change once. Tried on 29 December's four matches. 6 tests; suite
  4,194 passed, 5 skipped. The daily run, the rules and the record are unchanged. Reverses "results the next morning" (29 Dec).
- Each bet, here and in `/api/parlays`, now also has `chance`, `score` and `cards` (null until stored, or after extra time).
- 29 December was missed live (the release came after 14:00), so its replay stands in. Its results (one double won, one
  double and the treble lost) were graded from the live feed on 30 December and confirmed by the stored matches that
  morning: all 14 replayed days rerun with the same picks, results, scores and cards.
- 10 tests; suite 4,188 passed, 5 skipped; golden unchanged.

### D177

**D177 — Every archived price for the Prices tab (29 Dec; owner approved the mockup; backend, for the frontend's D176).** Spec
`docs/superpowers/specs/2026-12-30-fixture-prices-design.md` (frontend's branch), its section "Data". Read only over the odds
archive: no pick, schema, switch, `.env` change or API request.
- **`GET /api/fixtures-tab/match/{event_id}/prices`** (`fixture-prices.v1`, `fixture_prices.Archive.every_price`): every archived
  update up to kickoff and all 19 markets, half lines and a handicap's 0, each side as its changes only `[time index, middle,
  lowest, highest, bookmakers]`. A bookmaker counts where it prices every side. Handicaps go by the home side's line. 404 as
  the match route; 503 while the refresh writes unless the kickoff is known, and when the archive cannot be read.
- **Kept in memory** per match until a new update comes (100 matches); a match that has kicked off gets no more. On the Mac's
  copy (22 to 23 updates): 0.11 to 0.13 s the first time, 1 ms after, 31 to 44 kB, about 7 kB gzipped.
- **No match waits for another** (follow-up the same day, orchestrator): kept answers come at once, each match has its own
  lock, and one match asked twice at the same time is worked out once. 2 more tests; suite 4,180 passed, 5 skipped.
- **`half_time`** on the match route now also shows from half-time on while the match goes on, from the live answer.
- `prices.markets` and `prices.history` stay until the frontend's page no longer uses them.
- 13 tests; suite 4,178 passed, 5 skipped; golden unchanged.

### D174

**D174 — The data for sixteen more Research statistics (29 Dec; owner approved the renders; backend, for the frontend's
D173).** Spec `docs/superpowers/specs/2026-12-29-research-statistics-design.md` (frontend's branch), its section "Data". Additive
and read only: no pick, schema, switch or `.env` change.
- **`events`** on every `match_log` entry of the team, player and referee profiles and on the match page's `last_matches`:
  goals, missed penalties and cards with minute, side and player (`services/research_events.py`). Null without stored events
  or when the goals do not give the score. Checked on the server: 2,103 of 2,315 matches since 1 Jul have events (the first on
  4 Aug), and the goals give the score in 2,092; an own goal is filed under the side it counted for.
- **Cards follow the page's own totals**, not Spix's count for bets (D172), so the halves add up to the match beside them.
  API-Football's team totals count a second yellow's sending-off as two cards or three, without a rule, so the list is the
  reading that gives the total; cards alone are null when none does. On the Mac's copy, 917 of 932 match entries had
  everything, 7 had no card list and 8 no events.
- **`saves`** for goalkeepers: the players' stored statistics have none, only the team's total, so it is given when one keeper
  played the match (185 of 187). **`team_shots`**, **`club_matches`** and **`rest`** as asked; rest counts a match still to be
  played before the one shown, and leaves out matches called off.
- Cost on real data: 1 to 2 ms and about 10 kB a profile (medians 7 to 11 ms). 13 tests; suite 4,165 passed, 5 skipped; golden unchanged.

### D172

**D172 — Cards count only people who played (29 Dec; owner approved the fix through the orchestrator; backend).** Kept
apart from D171, so it can be merged and undone on its own.
- **What was wrong.** `_card_points` counted every booking in the match events, coaches and unused substitutes included.
  Bookmakers settle on players who played (D171). 109 of 1,308 matches since 6 Oct had too many cards, none too few. All 9
  card picks shown before kickoff were graded correctly.
- **The rule.** A booking with a player id counts unless the statistics list that player without a minute and no
  substitution names them. A booking without an id is nearly always a coach's (132 of about 153): it counts only while the
  team's own yellow or red total holds more than the bookings with ids, which keeps the real players the feed cannot name
  (Espanyol v Getafe, 30 Nov, D143). About three coaches in 1,308 matches are in the team totals and still count. Yellow 1, red 2,
  at most 3 a player are unchanged.
- **Where.** Every place that counts cards: the bet tracker, the Fixtures tab, the wins reel, the team pages' picks, the
  owner dashboard, the price table's grading and the tracker replay. While a match is live the Fixtures tab's kept answer
  has no player minutes, so an unused substitute's card comes off only when the match is stored.
- **Stored results.** `market-results --regrade-cards` grades the price table's existing card results again and touches
  nothing else. On a copy of the server's results (2,940,173 rows): 36,212 checked in 1,234 matches, **502 changed (1.4%) in
  92 matches**: total cards 340, home 92, away 70, handicap 0; a second run changes 0. It has **not** run on the server: that
  waits for the owner's OK. Priced like this picks it up at the next daily rebuild. Way back: the nightly backup.
- **Found on the way.** 8,328 card handicap bets from before 21 Dec were never graded (`unknown`) and stay so: filling them
  in would add Priced like this history, which is a different decision.
- 4 new tests; suite 4,070 passed, 5 skipped; golden no changes across 54 fixtures. No migration, switch or `.env` line. Needs a release,
  which restarts the website, the bot and the dashboard.

### D171

**D171 — Mixed parlays (29 Dec; owner asked for a parlays tab, no bookmaker named, not cards only; backend).** Design
`docs/superpowers/specs/2026-12-29-mixed-parlays-design.md`, approved by the owner 29 Dec; nothing built, no pick,
switch or `.env` change. Doubles and trebles from different matches: one Over cards bet with a strict referee, and goals,
result or handicap bets against scoring runs. Findings behind it (throwaway tests, 1,310 matches since 9 Oct, archived
morning odds; seasons 2023–2025 untouched):
- At typical odds nothing ordinary reaches break-even: the best regular supply is 1.5–2.5% below it, one or two days early
  or on the day, and past odds movement says nothing about the next move.
- Beating Pinnacle and the other bookmakers at one bookmaker holds to kickoff (doubles +2.9% [+2.2, +3.6]), but in 98% of
  doubles only one bookmaker paid enough. Rejected by the owner: Spix names no bookmaker.
- **Referees are underpriced:** strictness adds to typical card odds (t = 3.6, 1,002 matches) and to Pinnacle's (t = 2.1).
  Over cards picked by it: 347 bets, 64.6% won at 1.68, +8.3% [+0.3, +16.7].
- **Scoring runs are overpriced:** learned on 2012–2022 (t = −5.4), tried once on this season: 254 bets, +3.0%
  [−4.1, +10.7]. The shots-only idea failed on 33,000 older matches.
- Together: 103 doubles, 48.5% won at 2.29, +9.7% [−9.5, +28.1] (expected +5.4%); 62 trebles +27.5% [−15.1, +73.6]
  (expected +6.1%). Not proven, so it runs hidden first.
- Combined same-match prices return −6% at the best one per match.
- **Approved 29 Dec (owner).** Plan `docs/superpowers/plans/2026-12-29-mixed-parlays.md`.
- **Card count checked the same day (read only, 1,308 matches).** Neither count was right. Match events
  (`_card_points`, used by `from_events` and the bet tracker) include staff and unused substitutes: 125 matches too high.
  Player statistics leave out the yellow before a second-yellow red: 86 matches too low. Right: events, for players who
  played. Betano, Superbet and Unibet count that way (yellow 1, red 2, at most 3 a player). All 9 card picks shown before
  kickoff were graded correctly; 1.1–1.5% of the graded card bets in the price table (bets 80, 82, 83), which feed
  Priced like this, flip. **The fix waits for the owner.**
- With the right count: referees t = 3.8 (Pinnacle t = 2.2), 368 card bets 63.3% won at 1.68, +6.3% [−0.8, +14.2];
  106 doubles 50.0% won, +12.2% [−8.3, +33.1]; 63 trebles 38.1% won, +24.5% [−16.6, +71.9]. The figures above used the
  player statistics.
- **Build, task 1 done (29 Dec).** The rules, `services/mixed_parlays.py` (24 tests): strictness and runs from past matches,
  the card and other bets, the parlays and their "Good at". Pure and called by nothing yet.
- **Task 2 done (29 Dec): the exam passed.** Seasons 2023–2025, never used before, opened once by
  `ops/mixed_parlays_exam.py` after its code was committed (1b57af1): the goals run's effect on log goals beyond the average
  odds is **−0.0644 [−0.1033, −0.0254]** on 21,422 sides (2012–2022 again with the production rules: −0.0590 [−0.0799,
  −0.0381]). The bar was a range wholly below zero. The seasons are now used for this question; the command refuses a
  second run. The card rule has no such exam: there are no older card odds.
- **Task 3 done (29 Dec): the replay matches.** `ops/mixed_parlays_replay.py` gives the production rules the test's stored
  odds and statistics: **all 172 parlays are the same** (107 doubles, 65 trebles). Chances differ by at most 0.0002 (matches
  that kick off together are read in another order). 255 of 255 other bets and 377 card bets are the same; the three
  differences are one match moved from 7 to 8 Nov (one missing, one extra) and one whose own card statistics were never
  stored, which the test needed and the rules do not.
  The test was first run again with what the build settled: D172's card count, the Research Area's referee key, Romanian
  days and averages from earlier days only. Its result then: 107 doubles, 53.3% won at 2.26, +18.1% [−2.0, +38.7]
  (expected +5.5%); 65 trebles, 41.5% won at 3.32, +36.4% [−6.0, +84.1] (expected +6.2%); 378 card bets, 64.0% won,
  +7.2% [+0.2, +14.1]. The expected returns are still the ones to plan on. The approved weights stay as they are.
- **Task 4 done (29 Dec).** `services/mixed_parlays_store.py` and `mixed-parlays-day` (10 tests): one transaction a day in
  `Index/mixed_parlays.sqlite3`, 11:00 to 14:00 Romanian time, "missed" after that. Odds archived more than 12 hours before
  the run are not used (the archive runs every 3 hours, so older means it has stopped).
- **Task 5 done (29 Dec).** The morning run follows `sync-schedule` once its lock is released and never changes that job's
  answer. The daily refresh's `mixed_parlays_file` step (`mixed-parlays-settle`) grades the bets with the price table's
  grader (D172's card count) and notes the typical odds three hours on and at the first kickoff. A match that went to extra
  time leaves its parlay "ungraded": the platform holds no 90-minute score. 12 tests; suite 4,121 passed, 5 skipped; golden
  unchanged.
- **Task 6 done (29 Dec).** `python -m Scripts.ops.mixed_parlays_report` reads the hidden run against the design's bars (4
  tests; suite 4,125 passed, 5 skipped). A dry run on the Mac's old copy (7 Dec) held the database's gate for 0.2 s and the
  whole run took 0.6 s.
- **Final review done (29 Dec, one fresh reviewer): nothing critical, seven faults fixed, each with a test that failed
  first.** (1) A match moved to another Romanian day is void: before, a new date hid the postponement and the bet was graded
  on the replayed match. (2) The later odds use only odds archived since publishing (up to four hours on, as a cycle takes a
  little over three); a match not seen again is noted and left out of the bar, which could otherwise pass on the morning's own
  odds. (3) No bar has a verdict before eight weeks and 200 card bets. Also: a price with no readable line no longer stops the
  day; a half-made file no longer blocks the morning; a failed write is an error, not a finished day; a parlay with an
  extra-time match is left out whether the rest won or lost. `stored_matches` now also gives the kickoff.
- **Left open:** `Index/mixed_parlays.sqlite3` is not in the nightly backup, which covers `platform.db`. The record of what was
  picked cannot be rebuilt if the server's disk is lost.
- **Ready to release (needs the owner's OK).** Suite 4,135 passed, 5 skipped; golden unchanged; the replay still gives all 172
  parlays. No migration, switch, `.env` line or new server unit. Way back: revert the merge and release; nothing else reads
  the file. After the release, check the first `days` row past 11:00.
- **Changed by the owner (29 Dec, through the orchestrator): no hidden trial, no eight-week wait.** The recording was released
  at d6ea3de on 29 Dec; its first full day is 30 Dec. Members see the tab (D175) as soon as the frontend has built it, without
  trial wording. The bars stay as a check the owner gets after eight weeks and 200 card bets. Design and plan updated.
- **Task 7 (29 Dec): the nightly copy.** The 04:30 job first copies `Index/mixed_parlays.sqlite3` to `Index/backups/`, checked,
  the newest seven kept, also on nights the big copy stands down. 4 tests. No root or `/etc` step.
- **Task 8 (29 Dec): `GET /api/parlays` (`parlays.v1`)**, `services/mixed_parlays_view.py` and `routers/parlays.py`: a day's
  parlays, or those one match is in, with names, reasons, the odds as last seen and the results. Public, like the match cards'
  picks; no switch. 13 tests, and tried end to end on the Mac's 7 Dec copy (sample
  `docs/superpowers/specs/2026-12-29-mixed-parlays-sample.json`). The reasons had stored the referee's key instead of the
  name; fixed, and rows from before the fix read "A Karaoglan". Results arrive with the next morning's refresh, not at full
  time. Suite 4,152 passed, 5 skipped; golden unchanged; replay unchanged.
- **More indicators explored (30 Dec; owner: the parlays "are kind of trivial"; research only, nothing changed).** Scripts and
  data in `Research/parlay-indicators-2026-12-30/`; seasons 2023–2025 not used.
  - 96 football reasons against the average odds' expected goals, 2012–2022 (77,940 sides): the ones that stand out all say the
    odds overreact to form: finishing beyond the shots (t = −5.3), points over 15 matches (−5.2), goals scored (−5.0), scoreless
    runs (+4.5), winning streaks (−4.4), and an opponent on three days' rest or fewer (−3.0).
  - Ten of them together, each season judged on the ones before: 987 bets at 1.25–1.90 and break-even or better, against 245 for
    today's goals run, +3.0% [−2.5, +8.3]; to 2.60, 2,446 bets, +4.8% [+0.8, +8.6]. All 90 or so together did worse than the
    odds. The ten were chosen on these same seasons.
  - Learned on 2013–2022 and tried on this season's morning odds: error 0.64450 against 0.64493 today and 0.64505 for the odds;
    408 bets against 254, +4.8% [−2.7, +11.6]; result bets 54 against 17.
  - Cards: the teams' own cards and fouls add nothing to the referee (t = 3.1 against 3.4). Corners: a model of the counts adds to
    the odds (t = 2.5) but its bets do not pay (−1.8% on 456).
  - Parlays by shape, this season: winner or handicap + cards, 118 doubles at 2.62, expected +5.6%, +11.7% [−10.2, +36.1];
    winner + winner, 48 at 3.01, expected +3.2%, +40.7% [+3.9, +77.4]; today's shape with the new model, 123 at 2.27, expected
    +5.5%, +9.3% [−11.0, +30.0].
  - One open pool, no fixed shape, at most one card bet a parlay (owner's idea). Ranked by value: 126 doubles at 3.04, 40.5%
    won, expected +9.3%, +24.4% [−4.5, +53.4], 74 of them winner + cards; 76 trebles at 5.45, 22.4% won, longest losing run 13.
    Ranked by chance: 133 doubles at 2.36, 47.4% won, expected +5.4%, +5.7% [−12.2, +24.4]; 81 trebles at 3.49, 37.0% won,
    expected +6.4%, +14.9% [−19.4, +54.1].
  - A second list, 35 signals (2013–2022), once the ten are in: **a mid-table side with nothing to play for** (places 35–70%, last
    15% of the season) scores more than the odds expect (t = +4.8; both halves of the seasons, +2.3 and +4.4); fewer goals in
    winter (−3.1, only since 2018) and after a heavy loss (−3.0) are weaker. Nothing from head-to-heads, table place, promoted
    sides, a big win, favourites, home form, the referee's goals (England) or the holidays. This season: regulars who missed the
    last match say little (−2.4 on match goals), nor does a cup match in midweek (+2.4 on home goals only, of 30 checks).
  - The signals do not help both teams to score (no bet good enough), second-half goals or second-half results; half-time
    results give 7 bets.

### D168

**D168 — Research Area: the team and referee pages (29 Dec; owner approved the mockup: "looks good. go ahead"; frontend).**
Spec and progress `docs/superpowers/specs/2026-12-29-research-team-referee-design.md`; the data is D169's.
Task 1, the team page: the next three matches with Spix's picks, one bet at a time on a dragged line (goals, both score,
win, corners, cards, on target; the match, the team or the opponent), Spix's chance and price for the line, the next
opponent on the same bet, two bets together, season so far; squad leaders and expected goals fold at the bottom. League
ranks, the lead sentence, the glance squares and the phone's next-match bar are gone from it; a tapped match still opens
its report (D121). It covers every competition of the season. Lines stop at what has happened. `line.js` holds the line
for this page and the player's. Card lines carry no Add unless the read lists cards as a market (D61). The old page's
pure helpers in insight.js, played.js and upcoming.js stay for now, unused.
Task 2, the referee page: the next match with Spix's card lines, one bet at a time on a chart of the cards shown (cards,
home team, away team, red card, fouls; last 5, 10 or 20 over this season and last; by competition), the players booked
most often in the next match, the two teams' cards, and season by season. Ranks are gone from it. Both pages checked on
real data of 7 Dec with the backend's D169 (ee6016c): desktop, phone, dark, drag, Add, the match report, an older season.
Without D169 the team page shows what Spix expects in place of its picks, and the booked list and opponent's fouls hide.
Display only. Research files `research-20261229a`. 34 JS files pass.

### D166

**D166 — Research Area redesign: the next bet first (28 Dec; owner approved the mockup: "looks good, lets implement
this"; frontend).** Spec `docs/superpowers/specs/2026-12-28-research-area-redesign-design.md`; the data is D167's.
Main page: "Playing this weekend" and "Appointed this weekend" become "Next matches" and "Referees for the next matches",
grouped by the viewer's day; Matchday's search box (48px, 560px, radius 14); round league and bet buttons; "Top leagues"
adds the Champions League; "Most often lately" shows last-10 runs; season leaders fold away. Player page: the next match
with Spix's picks and Add, then one bet at a time on a chart whose line drags (last 5, last 10, season; home, away), the
tapped match, starts against the next opponent as faces, two bets together, the referee for fouls and cards, and season
totals at the bottom. It covers every competition of the season, one profile request each. The ranks against players in
the same position are gone from it. Old links to a player's statistic still open the previous chart. Each part that needs
D167 hides without it, and "Top leagues" falls back to the top five. Display only. Checked on real data of 7 Dec
(D167's fields filled by a local stand-in, not the backend's code): desktop, phone, dark, pointer, keyboard, Add to the
slip. Research files `research-20261228b` (28 Dec, after checking against D167 91b8ba3: the booking marks, long face
rows cut at 24, and the lists asked for again after a refresh). 33 JS files pass.

**D166 follow-up, 28 Dec (owner: "make the line draggable", and lines that ran to over 70.5 in the team mockup).** Player
page: the whole line drags, not only its handle; it follows the pointer and settles on the line, and a tap on it still
picks the match beneath. Lines stop at the player's best this season (at least 2+), for the drag, the keys and the line
buttons (up to four, moving one along at the ends). Display only. The team and referee pages are still a mockup
(version 2: same line, lines within what the team or referee has reached, squad leaders and expected goals folded at the
bottom, league ranks gone); they wait for the owner. 33 JS files pass.
Main page, Teams: the next-match card named each team twice (owner: "a bad look"); now one row a team with its over 2.5
goals count and a bar beside the name. In Players, a team with no player to show is left out of the lower part for the
same reason. Research files `research-20261228d`. 33 JS files pass.

**D169 — Data for the team and referee pages (29 Dec; owner approved the mockup, D168 is the frontend's part; backend,
D-number from the orchestrator).** Contract: the "Data" section of the frontend's
`2026-12-29-research-team-referee-design.md`. Additive and read-only: no pick, schema, index or `.env` change.
- `GET /api/research/matches/{id}`: `read.picks`, the read's own Spix's picks as the player page gets them, `[]` when
  none; `read` itself stays null while no read is out.
- Same route: `teams.home|away.booked_lately`, up to 6 players by matches booked in their last 10 for the team this
  season, then by fouls in those 10. Comparable rounds only, as the profile pages count, so its totals can differ from
  the older `booked`, which counts every round. "The last 21 days" also accepts the team's latest match, as D167 does,
  or a winter break would empty every list; for a past match both count back from its kickoff.
- `GET /api/research/teams/{id}`: `match_log[].values.opponent_fouls`, null when unknown.
- Mac copy, 7 Dec, 25 matches: the match route takes 0.06 to 0.10 s once the file is warm, the new list about 3 ms a
  team. 11 of 50 lists were empty: clubs from leagues Spix does not store (Slavia Praha, Bodo/Glimt), with 5 European
  matches so far against the 6 needed. Suite 4,066 passed, 5 skipped.

**D167 — Data for the Research Area redesign (28 Dec; owner approved the redesign, D166 is the frontend's part;
backend, D-number from the orchestrator).** Contract: the "Data" section of the frontend's
`2026-12-28-research-area-redesign-design.md`. Additive and read-only: no pick, schema or `.env` change.
- New `GET /api/research/players/{id}/next` (`research_next.py`), 503 while the refresh writes: the club's next match,
  the read's own Spix's picks (same Priced like this check), same-position starts of 45 minutes or more against the
  opponent this season, the referee's last 10 card totals. A player last seen two or more seasons ago has no club, so no
  match.
- `GET /api/research/home`: `league=top` (top five and the Champions League), `event_id`, `on_target`, `over_2_5`,
  `referee.last` and `runs` (`research_runs.py`). The new counts read inside the refresh gate; while it is shut the page
  still answers, `runs` is null and that answer is kept 1 minute, not 10.
- Runs count comparable rounds only, as the profile pages do. "Played in the last 10 days" also accepts the club's latest
  match, or a winter or international break would empty every list.
- 28 Dec, asked by the frontend: `weekend.fixtures` holds every match of the first 3 UTC days that have one, up to 40
  (it stopped at 12, partway through a busy Saturday). Same for every league and type.
- Mac copy, 7 Dec: the players page takes 1 to 2 seconds uncached (0.2 to 0.3 before), teams and referees 0.1 to 0.2, the
  next match 0.02 without its read. The first version took 6 seconds: two queries walked each club's whole player history.
- Released 28 Dec, 15:44 EET (1780963). On the server the uncached players page took 2.94 s, teams 0.19, referees 0.12
  (orchestrator). Follow-up, only if the owner asks: nearly all of it is `season_player_rows`, about 22,000 rows for some
  1,900 players on the Mac copy. Ideas, not tested: first drop players without 8 starts this season, or keep one
  pool for every league filter instead of reading it again for each.
- Speed-up built (28 Dec, owner's go: "yes, have the backend speed up the players list"). `season_player_rows` sent some
  1,900 player ids to SQLite, which looked each one up in every match. It now reads the season once, only the numbers
  the runs count, and matches the players in Python. No player is dropped and the output is the same: 68 pages on the
  Mac copy (17 league filters, 4 dates) and `top` and `all` on the server. Uncached, on the server (28 Dec, read-only):
  `top` 2.8–2.9 s to 1.5–1.7, `all` 4.9 to 2.4–2.6. Mac copy: 0.9 to 0.5 and 1.9 to 0.75; with nothing in the disk
  cache only 3.9 to 3.6 and 6.1 to 5.0. The two earlier ideas were not needed. Suite 4,063 passed, 5 skipped.

**D160 — Priced like this display, frontend (19 Dec; owner; frontend, D-number from the orchestrator).** Step 5 of
D156's rollout (spec `2026-12-16-spix-picks-design.md` 5.5–5.6). The owner approved the look on 19 Dec ("a ok, good. i
approve this") from the "Priced Like This" mockup (https://claude.ai/artifact/C49zmehUx9vGmYFuCnzC3X, version 2, in
the plain-wording look of D157): each Most likely pick's own rows of past matches where the same bet was priced like
tonight, each tagged "Backs it", "As priced" or "Against it" against what the price said, one plain sentence built from
those tags ("Past matches went about as the price said."), row ranges as chances ("12 matches at 69–71%", the
design's default; the owner did not choose odds), and a sheet with each match's chance. Backend confirmed the
`pick-evidence.v2` reading on 19 Dec (corners history from 9 Oct; a new-market pick may carry its own `since` and null
`detail`/`means`). Design: `docs/superpowers/specs/2026-12-19-priced-like-this-display-design.md`; plan:
`docs/superpowers/plans/2026-12-19-priced-like-this-display.md` (3 tasks). Built behind `SPIX_PICK_EVIDENCE=priced`;
live stays `on` and its card is unchanged. A link-only `?preview=priced` sample (like D84) shows backend's real v2
card for Brighton v Brentford (8 Nov). Release and the `.env` line each need the owner's own OK.
- Task 1 done (20 Dec, owner's go): with `pick-evidence.v2` each Most likely pick shows its own rows, tagged Backs it
  / As priced / Against it, "12 matches at 69–71%", the count with "price said 8.4" and the price's mark on the bar,
  one sentence from the tags, and the legend under the heading; a pick without rows reads "Not enough past matches
  priced like this yet." (corners add "Corners prices go back only to 9 Oct."). A row that does not add up shows the
  note. v1 cards unchanged (their test passes; "In line with the price." now reads "Past matches went about as the
  price said."). app.js and style.css at `priced-20261219a`. 31 JS files pass; suite 3,943 passed, 5 skipped.
- Task 2 done: a Priced like this row opens its sheet: "<row name> at this price", which matches and since when
  ("Villarreal's league matches since August 2024 where this bet was priced closest to this match's chance of 70%"),
  the tally with what the price said, one line by tag, and each match with its chance, the foot adding them up ("12
  matches · said 8.4 · 9 came in"). A pick's own `since` wins over the card's; corners start no earlier than 9 Oct
  2026 ("since 9 Oct 2026"); a market outside today's five has no number column. app.js at `priced-20261219b`,
  style.css at `priced-20261219b`. 31 JS files pass; suite 3,943 passed, 5 skipped.
- Task 3 done: `/app?preview=priced` puts backend's real v2 card (Brighton v Brentford, 8 Nov, written with
  `SPIX_PICK_EVIDENCE=priced`; copied to `static/preview/pick-evidence-priced-card.json`) on today's board, labelled
  as a preview, as `?preview=evidence` does with the v1 card; the query wins over the session, `?preview=off` ends
  either. Screenshots on 8100 at 1440 light and dark and 390 (no sideways scroll), port stopped after. Live unchanged:
  the v1 card, its board card and all 9 sheets render byte-identical HTML on main and on this branch; style.css only
  adds rules. app.js at `priced-20261219c`. 31 JS files pass; suite 3,943 passed, 5 skipped.
- Final review (self-review, no subagents): no fixes needed. Three minors deferred: (1) the class modifier
  `is-priced` serves both the v2 row and the "As priced" tag (no clash, only harder to read); (2) the sheet trusts each
  match's goals and corners fields, so a null goal count would show 0 (backend always sends them); (3) the corners
  note ("Corners prices go back only to 9 Oct.") covers the `corners` market only, and D158's `home_corners`,
  `away_corners` and `corners_spreads` are to get it when the new-markets display is built (orchestrator, 20 Dec).
  Merged 20 Dec (94e8530); release and the switch to `priced` wait for the owner.
- Wording (owner, 20 Dec; backend): on `pick-evidence.v2` cards the detail line says "at this price", as the rows do
  ("Aston Villa won 10, drew none and lost 2 of their 12 matches at this price."; a draw pick's "league matches at this
  price were drawn"). v1 keeps "at similar odds". The saved preview card
  (`static/preview/pick-evidence-priced-card.json`) still has the old words until the frontend refreshes it. 1 test;
  suite 3,983 passed; golden unchanged.
- 20 Dec, frontend: the saved preview card (`static/preview/pick-evidence-priced-card.json`) now says "at this price"
  in its one detail line, as the live v2 cards do. That text only; the file has no cache tag.

**D161 — New-markets display (23 Dec; owner chose option A; frontend; backend's part).**
- 23 Dec, backend: a full saved card for the display, `docs/superpowers/specs/2026-12-17-new-markets-sample-card.json`
  (the `match-read-card.v2` shape of `static/preview/pick-evidence-priced-card.json`). Everton v Chelsea (17 Oct),
  built as the sample block was: the golden read replayed with `SPIX_NEW_MARKETS=on` set inline, then the website's own
  `_card_from_read` with `SPIX_RECOMMENDATIONS=on` and `SPIX_PICK_EVIDENCE=priced` inline. Priced like this reads
  copies of the server's files. 16 markets in the list, the recommendations block the same as the sample block's apart
  from Priced like this, which shows on the goals pick only; the corners and double chance picks have no rows (that
  history starts 6 and 9 Oct). No `.env` change, no requests, nothing written under `Index/`.
- 23 Dec, frontend: the design and plan. Explore the match draws a `wide.v1` block as families (Result, Goals, Both
  teams to score, Handicap, Corners, Cards), then the market; refers back to D158. Rounded corners only inside Explore
  (owner); a block without `options_list` draws exactly as today. New markets read "More likely", never "Spix's pick",
  in line with the 22 Dec bench. Shown with `/app?preview=markets` on the card above; `SPIX_NEW_MARKETS` stays off.
  Design `docs/superpowers/specs/2026-12-23-new-markets-display-design.md` (owner approved 23 Dec); plan
  `docs/superpowers/plans/2026-12-23-new-markets-display.md` (3 tasks).
- 23 Dec, frontend: the cards handicap is graded exactly as the goals handicap, with cards counted
  (`bet_tracker_rules.py`): "Brentford +0.5 cards" wins when Brentford get as many cards as Fulham or more. D158's
  7.5.1 says "or fewer", which is wrong; the canvas had the same slip (fixed). Sent to the backend through the
  orchestrator.
- 23 Dec, frontend, task 1 (plan `2026-12-23-new-markets-display.md`): the 19 markets have names in Most likely and
  the slip ("Double chance", "Team goals", "Cards handicap"), headings with the team names ("Everton's goals"), the
  six families with only the markets a read lists, the line stepper on the corners and cards handicaps, and plain
  notes (both handicap sides, true to the grading; team corners and cards; how cards are counted). Nothing else on
  screen changes: a narrow block's Most likely, Value, Explore and board card are byte-identical to main (checked by
  hash). app.js at `markets-20261223a`. 1 new test file; 32 JS files pass; Python 4,009 passed, 5 skipped.
- 23 Dec, frontend, task 2: Explore the match draws a `wide.v1` block as families, then the family's markets (a tray,
  only when a family has more than one), then the market: heading with the team names, the summary ("More likely" for
  new markets, "Spix's pick here" only where `spix_leans`), the plain note, the line stepper on every line market,
  tiles with a chance bar, and one row per option for three-option markets. A family remembers its open market while
  the page is open. Rounded corners, pills and the spacing of option A sit under `.recs-wide` only; a narrow block is
  byte-identical to main. app.js `markets-20261223b`, style.css `markets-20261223a`. 32 JS files pass; Python 4,009
  passed, 5 skipped.
- 23 Dec, frontend, task 3: `/app?preview=markets` puts backend's real Everton v Chelsea card
  (`static/preview/new-markets-card.json`, the spec file byte for byte) on today's board for that browser tab; the
  board's line and the match page's note now name each sample's own match and date ("played on 17 Oct … the wider
  list of markets"). From the screenshots: the families wrap onto a second line on a phone, so Corners and Cards are
  never hidden off to the side (the canvas scrolled them); the "More likely" mark no longer stretches across a row;
  two tiles' labels line up. app.js `markets-20261223d`, style.css `markets-20261223b`. 32 JS files pass; Python
  4,009 passed, 5 skipped; golden no changes across 54 fixtures.
- 23 Dec, frontend (owner: "count only spix's picks"): the board card's "N suggestions" counts only Spix's picks;
  a new market's "More likely" mark is not counted (`spix_leans` false). The preview card reads "3 suggestions" (goals,
  BTTS, corners) instead of 12; a narrow block is unchanged (hash check). app.js `markets-20261223e`. 32 JS files
  pass; Python 4,013 passed, 5 skipped.
- 24 Dec, frontend (owner, through the orchestrator): a new market's option that is one of Most likely's picks
  (same market, side and line) reads "Spix's pick" in Explore the match, with "Spix's pick here" above, and the
  stepper opens on its line; the market's other options keep "More likely", and a new market outside Most likely is
  unchanged. The board's "N suggestions" counts those markets too: the preview card reads "5 suggestions" (goals,
  BTTS, corners, first-half goals, double chance). Frontend only, from `most_likely`; a narrow block is unchanged
  (hash check). app.js `markets-20261224a`. 32 JS files pass; Python 4,017 passed, 5 skipped.
