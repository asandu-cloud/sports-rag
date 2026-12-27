# Status history (3 Nov to 27 Dec 2026)

The "Current status" block of CLAUDE.md as it stood on 27 Dec 2026, moved here word for word when CLAUDE.md was trimmed (owner, 27 Dec). The tracker (`docs/rework-tracker.md`) stays the source of truth; CLAUDE.md keeps a short current status.

### Current status (as of 2 Dec 2026; the tracker is newer if it disagrees)
- **Engine stages 1–4 live.** Stage 4 went live 3 Nov: `SPIX_MARKET_ANCHOR=full` and
  `SPIX_SELECTION_POLICY=market_value`, every bookmaker, 2% value threshold, price confirmation at 60 minutes,
  failing closed. Value picks are rare by design: 5 of 18 matches on 3 Nov.
  - Passed its safety check at the 9 Nov scorecard: 72 picks (3–8 Nov), said 51.0%, won 53.4%, log-loss gap
    −0.001 against the market, price CLV +2.0%, value at Pinnacle's true close −0.9%. One week shows only that
    nothing is broken (D26).
- **Recommendation layer live 4 Nov (D52, approved D53, live D68).**
  - Each match gets Most likely (up to 3) and Value (up to 2) lists, plus "Explore the match": every market with
    Spix's suggestion marked, a line stepper, and Add on any option.
  - Same-match goal legs are included. Value picks show "Worth it at X or better". Mockups with real matches come
    before any front-end change.
  - Design: `docs/superpowers/specs/2026-11-03-recommendation-layer-design.md`.
  - Plan: `docs/superpowers/plans/2026-11-03-recommendation-layer.md` (8 tasks, the data block first).
  - Built and merged 4 Nov: the `recommendations.v1` block (D56, Value fix D65), the look (version B, tiles, D63),
    the match page, board card and slip (D59, D60). The owner added `SPIX_RECOMMENDATIONS=on` and the website was
    restarted on 4 Nov (D68). `?recs=off` shows the previous card.
  - Task 6 became the owner dashboard (D67): Most likely and Value picks logged from now, said against hit, local
    only. Start it with `.venv/bin/python -m Scripts.ops.owner_dashboard` (http://127.0.0.1:8300/). Since 7 Nov
    it also shows each league, and a league can be opened alone (D78); since 8 Nov, Value picks also show profit
    in units and ROI, day by day and week by week, at one unit a pick (D79). Task 7 (a scorecard section) is dropped,
    and no migration 0011 is needed.
  - "Worth it at" uses the chance a Value pick was made with (D68, live 4 Nov).
  - Started matches keep their picks from before kickoff, with a live status (D70, D71): live 4 Nov at 22:41
    (`SPIX_BEFORE_KICKOFF=on`, `SPIX_LIVE_STATUS=on`; the status costs at most 400 API-Football requests a day).
    Since 5 Nov they sit in their own Live tab, in play first, then finished (D73).
  - Pick notes (D75): merged 5 Nov behind `SPIX_PICK_NOTES` (off). The owner rejected the for/against wording on
    5 Nov (the two lines can contradict each other); a new approach that explains the pick from the data is being
    worked out. The frontend's display (D76) was taken off its branch on 9 Nov and waits for it. Keep the switch
    off.
  - Pick evidence live 9 Nov at 18:51 (D82, D83, `SPIX_PICK_EVIDENCE=on`). "How Spix reads it" sits above
    Most likely. Each Most likely pick in the domestic leagues gets a verdict, a detail line and past matches at
    similar odds, with a sheet of those matches (the owner's "Easier to read" card). Match page only. Open for
    the owner: "How Spix reads it" repeats the chances and goals of the Match Read's figures panel further down.
    `/app?preview=evidence` puts a saved real card (Brighton v Brentford, 8 Nov) on today's board for that
    browser tab, labelled as a preview; `?preview=off` ends it (D84, link only, writes nothing).
- **Cobalt palette live 9 Nov (D80).** Cobalt `#0246A4` replaced the turf green, lime cream `#D5F097` the
  highlighter, and mint cream `#F2FFFA` is the light ground; the dark theme uses a light cobalt `#88B4F2`. Since
  9 Nov evening the dark theme is "cobalt night" (D85): near-black greys with a faint cobalt tint (`--bg #111316`)
  and mint cream text. Cache tags are `markets-20261223b` (style.css; D161), `markets-20261224a` (app.js; D161), `why-20261227a` (fixtures-tab.js; D158, D161), `home-20261217a` (home-hero.js), `wins-20261217a` (home-wins.js), `tt-20261204b` (timetable.css; D145), `tt-20261204a` (timetable.js, fixtures-tab.css; D145), `lineups-20261203a` (lineups.js/.css; D134, one pitch D144),
  `research-20261204a` (the research files; D145, D107, D111, D112, D114, D116–D118, D121, D133, D134), `loaders-20261124a` (loaders.js/.css; D112, D113, D132) and `night-20261109a` (theme.js). Open for the owner: the steel blue of the Away segment and the "preliminary" label now sits close to
  the cobalt.
- **Home page opening live 11 Nov (D98, owner).** "Every match, read for you", with three tilted packs from the
  real read of Brighton v Brentford (8 Nov, labelled Example). It replaced D87's Arsenal v Chelsea animation
  (`hero-run.*`, deleted). Since 12 Nov (D100, owner's version A) the whole landing page sits on the hero's ground,
  the play wheel is gone, the corners card runs through its lines by itself, and the cards clear the headline. The
  intro sentence is the owner's own wording (12 Nov). Since 13 Nov (D104, owner) the opening fills one screen only up
  to an 880 px window, so the footnote stays close on tall windows. Files: `home-hero.js` and `static/home/` at tag
  `home-20261112b`, and `home-hero.css` at `home-20261113a`.
- **Wins reel on the home page live 12 Nov at 20:03 (D99, D101, owner; website restarted, pid 66529).** It sits
  under "Useful before you decide": last full week's best wins as the board showed them at kickoff, at most 30, one
  per match (12 until 15 Nov, D106). The week's whole record sits beside them, losses included, with 18+, GamCare and
  a Pause button. Since 15 Nov (D105) the page mixes the cards so no two neighbours share a market, and each visit
  starts at a random card.
  - The data: the daily refresh's best-effort `home_wins_file` stage (while `SPIX_RECOMMENDATIONS` is on) writes
    `Index/home_wins.json`, which the public `GET /api/home/wins` serves. To fill it by hand, run
    `python -m Scripts.data_platform home-wins`.
  - The section hides with no file or fewer than 6 wins. It shows 4–8 Nov until Mon 23 Nov.
  - Files: `landing.css` at tag `wins-20261112a`, `home-wins.css` at `wins-20261113a` (D102, 13 Nov: the heading
    sits in the middle of the record), and `home-wins.js` at `wins-20261114a` (D105).
  - Open for the owner: only 10 of the 61 Value publications for 4–8 Nov were still on the site at kickoff, but
    the owner dashboard counts all 61 (D99). A later read took the rest off: 23 lost the 2% edge, 17 failed the
    price check, 9 met another rule, and 2 fell to the Mac's sleep. 1 of the 42 published over 6 hours before
    kickoff lasted, against 9 of the 19 published later.
- **OpenAI credit topped up 10 Nov (owner)**, after running out on 5 Nov 18:04. Match Read briefings go back to the
  model's wording; they cost roughly $5–10 a week at the 3–5 Nov pace. Picks never depended on it.
  OpenAI shuts down `gpt-4o-mini` on 14 Jan 2027: Whale chat and the Discord slash commands fall back to it when
  `WHALE_CHAT_MODEL` or `RAG_CHAT_MODEL` is empty (both are set; their values are the owner's to check, D91).
- **Stats questions prototype (D91 design, D92 build, merged 10 Nov).** A local page where a bettor's question about
  past numbers is turned by gpt-6-luna into one of seven tested question types, and code counts the answer. The owner
  also gets read-only free SQL. Separate from the website and the jobs (owner): start it with
  `python -m Scripts.ops.stats_questions serve` (http://127.0.0.1:8400/). It reads its own stats file
  (`Index/stats_questions/stats.db`) and needs OpenAI credit for the model step.
- **Research Assistant backend live 10 Nov at 20:37 (D94, owner).** `/api/research-assistant/{status,ask,choose}`
  for signed-in members: free accounts 1 answered question a day, paid 50, the site 2,000. A pick answers only a
  "Which one?" card the member was shown that day. `SPIX_STATS_QUESTIONS=on` and `SPIX_STATS_STORE=on` are in
  `.env`; the second adds a best-effort `stats_questions_file` stage (about 20 s) to the daily refresh, before
  `platform_health`. The tab (D93, live 10 Nov) sits after Research Area at `/app#assistant` and shows only while
  the status says enabled. Since 11 Nov at 00:23 (D95, D96, owner), a team's corners or goals answer also shows the
  team's next match: what Spix expects in it and Spix's pick in that market, or when its read comes out. Since
  00:33 (D97, owner; website restarted, pid 40461), a follow-up's "he" or "they" points to the first name the
  previous leaders answer listed.
  Open before real users: the privacy line (questions are logged with the account id), and auth and security (the
  owner will discuss them separately). The website listens on the home network only.
- **Research Area overhaul live 16 Nov at 15:27 (D107 frontend, D110 backend; owner; website restarted, pid 34028).**
  - Answer-first team, player and referee pages; a match view (cards, shots on target, goals, corners, result, head
    to head, team news) with Add into the slip; a team's next three matches beside it (a floating bar on phones).
  - Three public, read-only routes, each behind `read_gate()` (503 while the refresh writes):
    `/api/research/teams/{id}/upcoming`, `/api/research/referees/{key}/upcoming`, `/api/research/matches/{event_id}`.
  - Ranks (owner, 16 Nov): a number shows its rank only when at least 10 players, teams or referees are ranked on
    it; below that, plain numbers and how many qualify so far. Players under 900 minutes get early-season ranks on
    the same floor.
  - The daily refresh now rebuilds this season's ranks and referee names (best-effort stage `research_ranks`; last
    built by hand on 8 Oct). Confirmed on the 17 Nov refresh (6 s, exit 0): Chelsea ranked among 20 teams;
    Bellingham ranked among 12 LaLiga midfielders; Pedri early-season among 12; Ampadu "too few peers" (1 Premier
    League midfielder at 900 minutes) with 2025/26 linked. Many groups stay below the floor until about December.
  - Owner, 16 Nov: the cards lines' likelier side reads "More likely" (cards carry no Spix suggestion, D61); goals,
    corners and result keep "Spix leans this way".
  - A match that has kicked off shows its status instead of a read; a read kept after kickoff is headed "How Spix
    read it before kickoff" and takes no Add.
  - Played-match report live 17 Nov (D121 frontend, D122 backend; owner; website restarted, pid 91212). On a team
    page, a "Last 10 at a glance" square shows its match on hover (a bottom sheet on phones), and a click opens a
    report: the match's numbers and what Spix showed before kickoff, each pick graded as the home page's reel grades
    it (quarter lines in halves; a push reads "Stake back"). Each match_log row carries `spix_before_kickoff`
    (null when no read was kept; missing while `SPIX_BEFORE_KICKOFF` is off or the refresh holds the gate). Teams
    only; players and referees not built. The team profile's other reads stay ungated (owner, 17 Nov: statements
    take about 0.01 s; WAL mode is the real fix, with the server move).
- **Referee on the board cards live 17 Nov (D123 frontend, D124 backend; owner; website restarted, pid 95950).** An
  upcoming card's bottom line is a whistle, the referee's name (as the Research Area names them) and the value-pick
  count, or "TBD" until one is named. The line falls back to the suggestion count while the refresh writes. The Live
  tab is unchanged.
  - Since 24 Nov (D130, owner) the referee's name and the team names open their Research Area profiles. A name is a
    link only when the board's data names the profile: the referee key now, the team ids since 24 Nov 21:17
    (D131: `home_team_id`/`away_team_id` on cards, before-kickoff entries and schedule rows, looked up inside
    `read_gate()`, left out while the refresh writes, null for a team with no profile; website restarted, pid 65002).
    Since 25 Nov (D133, owner) a profile opened from a board name shows "Back to Matchday", which returns to the same
    date, league, search and scroll.
- **Line-ups live 25 Nov at 12:58 (D134 frontend, D135 backend; owner; `SPIX_LINEUPS=on`, website restarted, pid
  78848).** The match page and Team news show each team's most-started players over the last 5 ("a record of past
  starts, not a prediction") until the elevens are named, then the confirmed elevens on a pitch with the bench.
  The website asks API-Football only for matches someone opens, from kickoff −60 min, kept in memory, at most 400
  requests a UTC day. No table, no job.
- **Starters fixed (D136, owner, 25 Nov).** API-Football's `games.substitute` has said False for most players who came
  on since mid-August, so the Research Area counted appearances as starts. The refresh now marks substitutes from
  each match's substitution events; `remark-substitutes --since` fixes stored rows. Run on the real database 25 Nov
  01:00 after 756 requests of August–September events: 11.0 starters per team per match in Aug–Nov (was up to
  19.2). July's 38 matches are left (about 210 requests, the owner's call).
- **Board odds tile (D125), Matchday fixture search (D126) and compression (D127) live 18 Nov (owner).** The website
  gzips responses over 1 KB when the browser asks (the live event stream never); a Saturday's boards drop from about
  1.4 MB to 172 KB. Website restarted 18 Nov 15:00 after the refresh (pid 10091).
- **Loading screens live 16 Nov (D112, owner).** Six loaders: a ball drop over the app's first load, card outlines
  on the board, a price board on Best Bets, and pitch lines, last 10 and a rolling ball in the Research Area.
  Nothing shows under 300 ms; the 90 s board refresh never draws one; reduced motion gets still frames.
  Since 24 Nov (D132, owner) the board's and Best Bets' content stays hidden through the first load until the
  cover fades or the load ends, so the empty board no longer flashes before the cover.
- **No more Chroma updates (D81, owner, 9 Nov).** The daily refresh no longer embeds into Chroma, because nothing
  was thought to read it; `refresh-season --embed` brings the step back. `Index/chroma` (19 GB) stays on the Mac until
  A7. Nothing live reads it: with `DOCUMENT_STORE=sqlite`, Match Reads read `Index/documents.sqlite3`, which the
  daily refresh's legacy step loads (D115, confirmed 6 Dec; the "chroma_get" timing label is only a name).
  Confirmed on the 10 Nov refresh.
- **Refresh lock fix (D88, owner, 10 Nov).** The refresh failures of 27 Oct, 4 Nov and 10 Nov 13:15 were the
  measurement job's heartbeat write landing under the sync's fixture updates. The sync now ends a fixture's
  transaction on a lock and retries up to 3 times, and measurement writes nothing while the refresh holds the gate.
  Confirmed on the 11 and 12 Nov refreshes: both synced with no errors.
- **Cards work that does not change picks (D54):**
  - add the events to the refresh and backfill them from 20 Sep (done 4 Nov: migration 0010, 554 matches
    backfilled, the refresh saves events from now on, D64);
  - count a straight red as two cards (done 3 Nov in the studies: yellow 1, red 2, at most 3 per player);
  - rerun the calibration study (done 3 Nov: no calibrator passes in corners or cards, so stage 5 has nothing to
    ship);
  - build A5.4 behind an off switch (merged 4 Nov: `SPIX_CARDS_REFERENCE`; cards priced from Pinnacle when on,
    D61, D62).
- **Cards stage (A5.4) live 9 Nov at 18:51**, a day ahead of its Tue 10 Nov slot (owner): `SPIX_CARDS_REFERENCE=pinnacle`.
  No club match is played before 20 Nov, so no pick changed early.
- **Next engine step: the game-read engine (A6, D77).** The owner approved the design on 14–15 Nov:
  `docs/superpowers/specs/2026-11-06-game-read-engine-design.md`. The plan for phases 0–1 (the bench and the ratings,
  14 tasks) is `docs/superpowers/plans/2026-11-15-game-read-bench-and-ratings.md`.
  - It is fitted models tested day by day on 14 seasons of history before they choose anything, starting with the 10
    domestic leagues.
  - Most likely still shows up to 3, Spix-backed first. Value is scored on the same bench, and every report ends
    with an Opportunities section.
  - A4 calibration is closed as a stage of its own; its weekly reruns stop once the bench runs.
  - Code started 15 Nov (owner lifted the freeze). Phases 0–1 (tasks 1–13) are merged, 16 Nov: the history loader,
    the bench (`Scripts/ops/game_read_bench.py`), Elo, pi-ratings, Dixon–Coles, drifting ratings and their average
    (`Scripts/data_platform/game_read/`; read-only, nothing live imports it). Nothing in the plan changes a
    published pick. Progress: the plan's table.
  - The one locked run (16 Nov, 1f665d6, 2023–2025, 10,711 matches; never rerun for these versions): every rating
    model fails every score, as on the tuning seasons. None beats the market or earns a blend weight above zero.
    Report: `Research/game-read-bench-2026-11-16-locked/report.md`.
  - Owner, 16 Nov: task 14 (the ClubElo yardstick) is dropped. Phase 2 approved
    (`docs/superpowers/plans/2026-11-16-game-read-phase-2.md`, 9 tasks, about two weeks, no pick changes):
    - real xG stays out; a home-made shot xG (inside and outside the box, weights fitted on tuning seasons only)
      was tested beside shots in the box and on target. None passed the 0.5% gate (task 3: −0.39% on the result);
      the owner kept the home-made xG in the models anyway (17 Nov), and the report says so;
    - the backend fetches football-data's 10 files for 2026/27;
    - this season so far is the last check: a model that passes on 2023–2025 must point the same way there.
  - Phase 2 done, merged 17 Nov (locked run 18:28 UTC and fresh run 19:14 UTC, both on b39b5b3). Six versions add a
    little to the market on the result in 2023–2025 (at best 0.12% of log loss): the three lean blends, the trees on
    the market's error and the average. None passes the owner's measure (Most likely picks) or Value, and on this
    season only the trees and the average point the same way. Part of the gain may be the market's own
    favourite-longshot lean; a market-only check would be a new version (owner said yes on 17 Nov). Done the same day (tasks 10–11, locked and fresh runs on 7dd6bdb): the market alone (lean-market) gives 62–79% of the lean blends' gain; Spix's own share is small and unproven. Phase 4 has nothing to start
    with, so Most likely and Value stay as they are. Report: the D77 entry in the tracker.
- **Cards missing at kickoff (D108, 15 Nov).** From 5 Sep to 14 Nov, 327 of 798 finished domestic matches had a card
  at kickoff: 35% before 4 Nov, 80% from 4 Nov.
  - 166 had no read at all, almost all from before the website worker started on 9 Sep.
  - 301 had a card over 120 minutes old at kickoff. In the 2 hours before kickoff:
    - the worker did not run, because the Mac was asleep (123);
    - it stood down behind a failed refresh's gate (83; D88 fixed the main cause);
    - it stood down while a late daily refresh was still running (41);
    - other reasons (54).
  - The release check hid only 4.
  - Since 15 Nov (D109, owner) a late daily refresh waits for match time (`services/refresh_retry.py`).
    - From 08:15 local, a due run waits while a covered match kicks off within its likely run time plus the
      worker's 120-minute final window. It starts at the first clear hourly try, and from 23:00 whatever the
      kickoffs.
    - One Telegram alert comes if it is still waiting at 22:00.
    - The 07:15 run and retries after a failure are never held, and it changes no pick.
    - The rest needs the Mac awake: plugged in, lid open.
- **Bet-building assistant chosen (D128, owner, 24 Nov).** Spix builds good bets instead of chasing an edge over the
  market. The owner took all six recommendations of the 18 Nov plan: the builder starts at about 1 in 3; "a leg on
  every match I picked" is off by default; game-read phase 3 onwards is parked, with the bench kept as the yardstick;
  the €5,000-a-month date is set after 8 weekends with real members; Most likely with cost in mind is tested on the
  owner dashboard before any stage week (not before Tue 8 Dec). Design:
  `docs/superpowers/specs/2026-11-24-bet-building-assistant-design.md`, waiting for the owner's approval before any
  code. No published pick changes.
- **Fairest Most likely rule built, off (D129, owner, 24 Nov; website restarted, pid 63135).** With
  `SPIX_BEST_BETS=fairest`, Most likely becomes the fairest bets priced 1.30 to under 2.00 where the bookmaker keeps
  at most 6 of every 100. Default `likeliest` is today's behaviour; each read records the switch, so a card already
  shown keeps its bets. Turning it on is its own stage week, on the owner's call. Design:
  `docs/superpowers/specs/2026-11-24-best-bets-rule-design.md`.
- **The Mac's lost week (19–24 Nov).** It ran on battery with the lid shut, so the daily refresh skipped every day
  until 24 Nov (13:15–14:03, succeeded). The 23 Nov scorecard came out on 24 Nov at 14:07 with only 18 new picks, and
  10 of 87 finished matches on 20–23 Nov had a card at kickoff (backend's count). Cards' first weekend was lost.
- **Refresh blocks, 26–28 Nov and 1–2 Dec (D137).**
  - **26–28 Nov:** the refresh gate held the board and the Research Area for about 51 hours from 26 Nov 14:15.
    - That day's run failed on one network error in the legacy downloads.
    - On 27 Nov the Mac slept mid-run. A measurement step ran out of time, and the health check then failed a
      refresh whose data had all landed.
    - The owner's rerun on 28 Nov (16:05–17:02) cleared it. Friday's and Saturday afternoon's matches got no reads.
  - **1–2 Dec:** about 46 hours, from 1 Dec 16:15.
    - The run failed at 16:45 because the API-Football plan had lapsed to the free plan (100 requests a day, no
      current season), as it also did on 30–31 Oct. Most likely there were no 5,400 unknown requests.
    - The Mac then slept on battery with the lid shut, because the charger was not detected.
    - The owner renewed the plan and plugged in on 2 Dec. The refresh ran 13:37–14:09 (31 minutes, succeeded).
  - **Fixes, owner approved 1 Dec:**
    - a measurement cut short by sleep is a warning, not a failure (D139, merged 1 Dec);
    - the legacy step downloads only new matches (D138, merged 1 Dec). Its first run on 2 Dec took 7 minutes and
      about 410 requests, against about 37 minutes and 2,450 before. A normal day (3 Dec) downloaded 26 matches;
    - the legacy step runs before the gate is taken, and a failed legacy step no longer closes the board (D140,
      merged 2 Dec). Confirmed 3 Dec: legacy done before the gate, refresh 09:15–09:37 UTC, succeeded. That run
      started late, at 11:15 local, because the Mac was on battery with the lid shut all morning;
    - the corners figure uses the bookmakers' average, as goals do (D141, live 2 Dec at 15:14, owner; website
      restarted, pid 68490). For example, Ipswich v Villa (28 Nov) reads 9.4 corners instead of the stats model's 7.9.
- **No Value pick published since 18 Nov (D142, found 2 Dec).** Every pick the selector chose from 20 Nov failed the
  price check before publication, and the check fails closed. Most likely is not affected. The daily Telegram alert
  went out and reached the owner.
  - The cause: OddsPapi answers `/v4/historical-odds` with 403 `RESTRICTED_ACCESS`, recorded from 2 Dec 15:05. Most
    likely the free plan lost the price history around 18 Nov.
  - The account looks healthy: free plan, active, 2 of 250 requests used in December, no restriction flagged
    (one free `/v4/account` call, owner's OK). `/v4/fixtures` kept working.
  - The true close is not refused (D146, 4 Dec): it measures only published picks, from kickoff + 2 h, and the
    free plan still serves finished matches. The last picks (20–22 Nov) all have their close; it resumes by itself
    when Value picks return. Only history for matches not yet started is refused (orchestrator's test, 4 Dec).
  - Owner, 2 Dec: check the account first. The owner checks the OddsPapi dashboard and email and asks their support.
    If access comes back, Value returns as approved on 3 Nov with no code change.
  - Other options, still open: a paid OddsPapi plan, or checking prices against API-Football's own odds. The second
    is a new rule and needs its own stage week. Live odds on the free plan would need about 730 requests a month
    against 250.
- **Telegram bet tracker (D143, owner, 2 Dec).** Plan: the "Spix Bet Tracker Plan" artifact. A member tracks a bet
  built from Spix's markets and hears on Telegram as its legs are decided.
  - The owner's decisions: Spix markets only; free accounts track 1 bet at a time, paid unlimited; decisions only by
    default ("every update" only when a member turns it on); the bot is SpixTracker (username like @SpixTrackerBot,
    made with BotFather later); a cap of 2,000 API-Football requests a day (`SPIX_BET_TRACKER_DAILY_CAP`), alert at
    80%, raised as Spix scales; the owner alone on the Mac until the server move.
  - Backend merged 2 Dec (287af8d): leg rules, `Index/bet_tracker.db` (its own file, never platform.db), messages,
    the tracker job (`python -m Scripts.data_platform bet-tracker`), `/api/bets`, and a replay tool that agrees with
    the reel's grades on 220 of 220 legs. Off: `SPIX_BET_TRACKER` unset, so the routes answer 404 and the job exits.
    `Scripts/ops/bet_tracker.plist.template` is not installed. Messages go to a log only.
  - Bot merged 2 Dec (cyber a8be482, phase 3): Telegram linking with hashed one-time codes in
    `Index/telegram_bot.db`, `/api/telegram` routes, the commands, and a sender that reads the tracker's outbox through
    its Store. Off: `SPIX_TELEGRAM_BOT` unset. The token is never logged. Before a real test, the owner creates the
    bot with BotFather and adds `SPIX_TELEGRAM_BOT_TOKEN=<token>` to `.env`. Check it with
    `PYTHONPATH=Scripts .venv/bin/python -m web_app.telegram_bot --check`. No launchd file yet.
  - Owner's screen choices (2 Dec): a switch in the slip, the "Tracked" tab with legs open and meters, an optional
    name (empty falls back to the day), and the void note "Called off: most bookmakers void this leg."
  - Screens merged 2 Dec (frontend 1346a53, phase 4): the slip's "Follow these legs" switch and the Tracked page. They
    stay hidden while `/api/bets` answers 404, so nothing shows until the tracker is on and the website is restarted.
    Still to build: the Telegram connect and settings screens.
  - First live test, 2 Dec evening: the bot ran from the orchestrator's session and the tracker from the backend's,
    both on scratch files with the switches set inline, on a 4-leg test bet. The live site is unchanged.
  - Plans: `docs/superpowers/plans/2026-12-02-bet-tracker-{backend,bot,frontend}.md`.
- **Fixtures tab (D144, owner approved 3 Dec).** Every match from 7 days back to 7 ahead, a live minute every
  minute, free accounts see everything. Backend merged 3 Dec (5b29d2b): `/api/fixtures-tab/day/{date}` and
  `/api/fixtures-tab/match/{event_id}` (always answering since D153; `SPIX_FIXTURES_TAB` is now only the live job's switch), prices from the odds archive, and one
  poller (`python -m Scripts.data_platform fixtures-live`, its own `Index/live_feed.db`) that also runs the bet tracker
  and feeds the board's live status. Cap `SPIX_FIXTURES_LIVE_DAILY_CAP` (default 1,000); simulated 273–726 requests a
  match day. While it runs it replaces `bet-tracker` (stop the tracker first: two on one file send duplicates). No
  launchd file. Frontend merged 3 Dec (e603b58): the "Fixtures" tab after Matchday (`/app#fixtures`) with a day strip
  and a match panel, hidden while the day route answers 404. Live 3 Dec evening (owner; website restarted, pid 16502).
  Without `fixtures-live` running, live minutes keep the stored values until the morning refresh.
- **Timetable style live 4 Dec (D145, owner).** Tabs, filters and toggles across Matchday, Best Bets, Fixtures, the
  Research Area and Tracked are square, in small capitals, with a cobalt bar; date strips are big date numbers grouped
  by week (`timetable.css/.js`). Odds tiles, the Read button, badges and cards stay rounded. Display only.
- **Server move under way (D115, owner 5–6 Dec).** OVHcloud VPS-3 (6 vCore, 12 GB, 100 GB) in the United Kingdom
  (no EU Linux stock on 6 Dec), Ubuntu 24.04, Tailscale name `spix-server` (`hostname -s` is `vps-f4ce9903`), reached
  through Tailscale only until the security review. Plan page: the "Spix Cloud Move" artifact.
  - Merged 6 Dec: the systemd units for the website, 9 jobs, fixtures-live, the Telegram bot and the owner dashboard
    (8300, Tailscale only), `deploy/install.sh`, the switch runbook `deploy/README.md`, the full pinned
    `requirements.txt`, no Mac home folder in the 36 legacy scripts (3a702cd); the one-runner guard (08c898b); the
    nightly copy and the Mac's dev copy (0569b5c); push-to-deploy from a `production` branch (0569b5c, 8a5baa3);
    install fixes found on the real server (096a661, c40e4e3, 42bf168). phase6-shadow is stopped (plist in
    `Index/launchd-backup/2026-12-06/`).
  - Server, 6 Dec: installed, code cloned, venv built, units installed and none enabled, public SSH closed, `.env`
    copied by the owner, switches checked equal to the Mac's.
  - Chroma is not read live (corrected 6 Dec), so it stays on the Mac and the seed is about 21 GB.
  - Seeded and checked 6 Dec: platform.db copy (15:29, quick_check ok), Index and Output; on the server the suite
    passes (3,339, the research-archive tests skip), golden "no changes across 54 fixtures", and the website alone
    served the same pages as the Mac's apart from the copy's age. `.env`'s `DATABASE_URL` had a Mac path; the
    owner fixed it on the server (`Scripts.ops.env_paths_check` now reports none).
  - **Switched Mon 7 Dec 11:24–11:29 (owner's go).** The server now runs the website (`http://spix-server:8000/`,
    Tailscale only), the 9 timers plus the 04:30 backup, fixtures-live, the Telegram bot and the owner dashboard
    (`http://100.71.152.16:8300/` until it accepts the Tailscale name). The Mac's plists are in
    `Index/launchd-backup/2026-12-07/` and its `Index/runner-host` names `vps-f4ce9903`; going back is section 5 of
    `deploy/README.md`. The first runs all exited 0. **The live data is on the server now: check it there**, with
    `ssh ubuntu@spix-server` and `sudo -u spix` inside `/srv/spix`; the Mac's `platform.db` is a stale copy. The
    "Running things" table below still names launchd: on the server each job is `spix-<job>` in systemd.
  - Funnel on since 7 Dec: `https://spix-server.tail37d9b8.ts.net/` is public behind the preview password (D147,
    `SPIX_PREVIEW_PASSWORD` in the server's `.env`; website restarted 7 Dec). The server's `.env` is the one that
    counts now; edit it with `ssh -t ubuntu@spix-server 'sudo -u spix nano /srv/spix/.env'`.
  - **Push-to-deploy works since 7 Dec 21:55.** The server runs the `production` branch. To release, push a
    checked main commit with the owner's OK: `git push origin <hash>:production` (or Actions → Run workflow). The
    first run, at 114aad3, ended green with nothing restarted. The Tailscale key (`tag:ci`, ephemeral) expires
    after 90 days: renew it by early March 2027. An install.sh rerun reopened public SSH twice on 7 Dec (closed both
    times); fixed since the e84afc0 release (7 Dec 22:34), which also made a release behind the preview password
    go green. SSH is key only since 7 Dec 23:30 (`install.sh --ssh-keys-only`, cyber): no passwords, no root login;
    `sudo` to root asks for the ubuntu password since 15 Dec (D155, owner; `/etc/sudoers.d/91-ubuntu` replaced
    cloud-init's passwordless `90-cloud-init-users`); `sudo -n -u spix` stays passwordless, so releases and checks run
    as spix, and root steps (service stops, `/etc` edits) need the owner; ubuntu reads the journal without sudo (in `systemd-journal` since 15 Dec). A full `push-install.sh` run keeps this set-up (cyber, merged 16 Dec). OVH's web console is the way in if the Mac's key is lost.
  - Still to do: the domain and public HTTPS after the security review.
- **Board load fix live 10 Dec at 23:33 CET (D148, backend; released at f5db43c, owner).** The board unpacked every stored version of
  every read (about 13 a match, 0.9 MB each) to show one or two; it now loads only the versions it can show. Same
  answers, golden unchanged. A Saturday board plus /best and the Fixtures tab went from 21.2 s and 1.7 GB to 3.9 s and
  0.5 GB; the server's website had peaked at 9.4 of 11 GB, with no swap. After the release it used 260 MB.
  - A 4 GB swap file is on since 12 Dec (owner; `/swapfile`, in `/etc/fstab`, swappiness 10). Open: "database is locked" in prediction-measurement (12 of 4,973
    runs, 7–10 Dec) and fixture-schedule (2 of 87), both fine on the next run, with platform.db still in
    rollback-journal mode.
- **Server disk and staging (D149, plan only, merged 13 Dec; waiting for the owner).** `platform.db` grows about
  0.33–0.39 GB a day, 96% of it new `match_reads` versions (8.2 of 16.3 GB on 12 Dec). At that pace the 04:30 nightly
  copy refuses for low disk (with an alert) around 31 Dec–4 Jan; the site carries on. Plan:
  `docs/superpowers/plans/2026-12-12-database-growth-and-staging.md`. Recommended: A (zstd the nightly copies, about
  31 GB freed, a release only) now, then C (compressed read JSON, a jobs-paused window and a website restart) by early
  January, then staging (port 8001, Tailscale only, member rows scrubbed). The live `platform.db` and `Index/` are
  world-readable (644/755); harmless with today's users, but to be tightened before a staging user exists.
  - Owner approved the build 13 Dec (A, then staging; C not yet). Merged, not released: task 1 (A), task 7 (the deploy
    workflow tags each release `prod-YYYY-MM-DD-HHMM` UTC; past releases tagged by hand; `deploy/rollback.sh <tag>`),
    task 4 (UMask 0027, 750 folders; the one-off chmod in `deploy/README.md` section 8 needs the owner's OK) and task 3
    (staging `.env` builder and start-up guard, a no-op on production) and task 5 (the no-root nightly staging rebuild:
    release, export, pull; staging units; `install-staging.sh` via `push-install.sh --staging`; nothing installed) and
    task 6 (the staging runbook, `deploy/README.md` section 9: setup, the release checklist, the firewall check, the
    one-command stop and the rollback rehearsal; staging's `.env` is built with no root). **Released 13 Dec 22:33 EET at
    bf8b1a6** (owner), with D150 and D151; the workflow tagged it `prod-2026-12-13-2033`. Owner approved C (task 2)
    the same day, code only. The compressed 04:30 copies work: 14 Dec 0.92 GB (status ok, zstd -t ok); restore test 15 Dec on that night's
    copy unpacked in 17 s, `integrity_check` ok in 253 s, spare deleted; 64 GB free. C rehearsal 15 Dec 11:18 on that night's copy: status ok, 11,826 of 11,826 reads checked, read JSON 8.73 to 0.78 GB,
    database 15.75 to 8.26 GB, rewrite 10.7 minutes at low priority; files removed. **C done 15 Dec** (owner): jobs and website stopped 11:34 EET, `compress_reads` ok (11,850 of 11,850 reads, 10.6 minutes),
    swapped (platform.db 15.77 to 8.27 GB, 640; quick_check ok), owner added `SPIX_READ_JSON_STORE=zlib`, everything
    started 14:07 (the wait was for the `.env` line). New reads are stored packed. `Index/platform.db.pre-compress`
    (16.9 GB) is kept until the owner confirms, at the earliest after a good 04:30 copy. Still waiting: the task 4 one-off, the first
    staging setup and the rehearsal, and C's swap window.
- **Install only through `deploy/push-install.sh` from the Mac (D150, cyber, merged 13 Dec).** Root never runs
  `/srv/spix/deploy/install.sh`, which spix can edit: the script refuses any copy spix could change. `push-install.sh`
  archives `deploy/` at `origin/production`, copies it to `~ubuntu/spix-deploy` and runs it with sudo (`--staging` for
  `install-staging.sh`). Release D150 before anyone runs install again.
- **Header speed live 14 Dec 12:44 EET (D152, frontend; released at 7c85b74, tag `prod-2026-12-14-1045`, owner).** No blur
  behind the solid cobalt header (only `?logo=old` keeps it) and a .15 s tab roll; style.css at `hdr-20261214a`. The
  release also carried D149 task 2's code, off (`SPIX_READ_JSON_STORE` not set on the server).
- **Fixtures tab permanent (D153, owner 14 Dec; live 14 Dec 13:18 EET at 4f85910, tag `prod-2026-12-14-1119`).** The tab shows from the first paint and its
  routes always answer (read_gate/503 kept). `SPIX_FIXTURES_TAB` keeps its name but only pauses the `fixtures-live` job:
  live minutes, tracked bets settling and the board's live answers. Staging sets it off. No `.env` change; the website
  restarts with the release.
- **Live job in one group (D154, backend; live 14 Dec 13:18 EET with D153; owner set `SPIX_FIXTURES_LIVE_DAILY_CAP=1500`).** When any match is due,
  every live match asked a loop ago rides in the same request; a match still NS 30 minutes after kickoff is asked every
  5 minutes. The 12–13 Dec weekend replays at 720 and 740 requests a day (was about 1,100 and 1,320 against the 1,000
  cap). Only `spix-fixtures-live` needs a restart.
- **Spix's picks and Priced like this (D156, owner 16 Dec; released 16 Dec 22:39 EET at 1cd5cef, tag
  `prod-2026-12-16-2039`).** Phase 0 started (owner lifted D128's no-new-markets rule; plan
  `docs/superpowers/plans/2026-12-16-spix-picks-phase-0.md`, revert table inside). Task 1 live with the release:
  fixtures-live keeps every named line-up in `Index/lineups.sqlite3` (no new requests; `SPIX_LINEUPS_ARCHIVE=off`
  stops it). Tasks 2–6 released 16 Dec 23:21 EET at ffd057b (tag `prod-2026-12-16-2121`): four best-effort refresh
  steps, each in its own file under `Index/`, shown nowhere, no API requests (`price_table_file`,
  `market_results_file`, `match_before_kickoff_file`, `shadow_picks_file`; first run about 2 minutes, about
  2–2.5 GB a year, which D149's disk plan should count), and `Scripts/ops/picks_test.py` run by hand. The plan that replaces
  game-read phase 3: 2–3 picks a match, and D82's groups grown into "Priced like this" (past matches where the same
  bet was priced like tonight). Built behind `SPIX_PICK_EVIDENCE=priced` (live stays `on`, unchanged); the study
  failed on 2023–2025 and this season, and the owner chose to build it anyway. A best-effort refresh step writes
  `Index/priced_history.sqlite3` (first run about 4 minutes, then about 12 s). Waiting for the owner:
  the frontend's v2 display (spec 5.6), then the switch.
- **Plain wording live 17 Dec 03:00 EET (D157, owner; frontend; released at fe89520, tag `prod-2026-12-17-0100`).**
  Chances read "64% chance" across the app, with an "i" on the match page's Most likely and Value cards that says
  where the chance comes from. The past-match verdicts read as plain sentences ("Past matches back this bet."), with
  rows named like "Brighton's past matches". The home page shows percentages, and the week's record in counts. Display
  only; pick-evidence.v2 is untouched.
- **New markets under way (D158, owner approved the design 17 Dec; released 20 Dec 01:16 EET at 5371c0c, tag
  `prod-2026-12-19-2316`).** The release carries new-markets task 1 (`new_markets.py`, 19 markets, nothing imports it;
  switch `SPIX_NEW_MARKETS`, off) and the OddsPapi price backfill (`oddspapi-history`, run by hand only, its own file
  `Index/oddspapi_history.sqlite3`). The owner OK'd one backfill run on the server before 31 Dec (cap 170 of
  December's 250 requests, then about 20 hours of free fetching). It also carries the line-up archive fix (sets of
  players, one sighting after kickoff). Way back for D158: release fe89520, tag `prod-2026-12-17-0100`,
  `SPIX_BEST_BETS=likeliest`. Priced like this display (D160, frontend; owner approved the mockup 19 Dec) merged
  20 Dec (94e8530), not released: v2 cards get rows tagged Backs it / As priced / Against it with a sheet per row;
  v1 cards are unchanged; `/app?preview=priced` shows a real v2 card. **Released 20 Dec at e838bd7 (tag
  `prod-2026-12-20-1825`); the owner set `SPIX_PICK_EVIDENCE=priced` and restarted the website at 22:27 EET.**
  Checked on the server: the EPL and LaLiga cards for 21 Dec carry `pick-evidence.v2`, every Most likely pick with
  rows. Way back: `SPIX_PICK_EVIDENCE=on` and a website restart. Released 20 Dec 22:47 EET at ac63ffd (tag
  `prod-2026-12-20-2047`, owner): D158 Plan 3 (Priced like this for the new markets; its refresh step runs only with
  `SPIX_NEW_MARKETS=on`) and v2's detail line saying "at this price" (owner, 20 Dec; v1 keeps "at similar odds").
  Tasks 2–9 merged 20 Dec (06b7577), not released, all off: the wide list, the fairest-wide shadow rule, and the
  reel and tracker grading the new markets; a read grows about 4.6 KB packed. The backfill's first run stopped at
  04:18 EET on a 429 after 489 of 4,044 matches (361 priced); OddsPapi's history starts 13 Jan 2026, so this season
  only. A rerun was limited again (616 of 4,044 done, 488 priced): OddsPapi's free plan looks capped at a few thousand
  history calls a day. Owner, 20 Dec: fetch the rest 300 matches a day with all books (`--limit 300`, by hand as
  spix, about 12 days, no release). No history at all for the highest-scoring half or second-half team goals.
  Owner, 20 Dec: faster run released at 25eda1c (tag `prod-2026-12-20-2252`): the 6 answering bookmakers in 2
  requests a match, the 10 domestic leagues, up to 19 Oct (the price table covers later), 600 matches a day, done
  about 24 Dec. Football-data's 2026/27 files were fetched 20 Dec (owner's OK to the backend) for the new-markets
  bench (Plan 4, tasks 1–4 merged; its one 2026 run waits for the backfill). Paused 21 Dec 01:13 EET: OddsPapi
  answered history with 403 RESTRICTED_ACCESS after 699 matches (571 priced); the account is active, free, 158 of 250,
  no restriction flag. Owner's plan: one 1-match test on 22 Dec about 11:07 EET; if refused, no more OddsPapi history
  calls and the bench's one run goes ahead on what is there (1,391 matches, 103,685 bets, about 17 weeks).
  Owner, 21 Dec: the market list changed (merged aa1955e, not released, off): team goals by half, highest-scoring half,
  BTTS by half and the first-half handicap are retired; the cards handicap (bet 81) and team cards (82, 83) are in;
  19 markets, 14 new. Cards count yellow 1, red 2 (at most 3 a player), as most books do.
  The 22 Dec one-match test was refused again (403): no more OddsPapi history calls; the file stays at 699 matches,
  571 priced. The bench's one 2026 run (22 Dec 09:02 UTC on 546fe2b, merged 8ffb769; 83,740 bets on 1,476 matches):
  **no model beats the bookmakers on any of the 14 new markets.** market-split matches the market on the goals and
  result markets (within ±0.25%) and adds nothing; half-split and team-counts are worse. Value bets lose on 20 of 21
  rows. Report: `Research/new-markets-bench-2026-12-22/report.md`. Nothing changes live.
  Released 23 Dec 01:29 EET at 32b6ab3 (tag `prod-2026-12-22-2329`, owner; way back 25eda1c, tag
  `prod-2026-12-20-2252`), all off (`SPIX_NEW_MARKETS` not set on the server): the cards handicap sentence in the spec fixed (as many cards or more wins for
  +0.5; graded like goals); the tracker's Telegram messages give the new card bets the live count and "on Spix's
  count" (owner); and the new-markets display (D161, frontend 3e44cdc, owner approved option A): a wide read's
  Explore the match draws families, then markets, then the market, with plain handicap and cards notes; new markets
  read "More likely", never "Spix's pick"; narrow cards unchanged; `/app?preview=markets` shows the real Everton v
  Chelsea card (17 Oct). A board card counts only Spix's picks in "N suggestions" (owner). Owner, 23 Dec: lock
  `/api/bets` against new-market legs while the switch is off; merged 23 Dec (retired markets always refused; saved
  bets still settle), not released.
  **Switched on 23 Dec 01:40 EET (owner): `SPIX_NEW_MARKETS=on` in the server's `.env`, website restarted.** Way back
  (D159): `SPIX_NEW_MARKETS=off` and a website restart; reads made while on keep their wide list. Reads already made
  stay narrow; matches more than 2 hours away get a new read about every 6 hours (`MATCH_READ_EARLY_REFRESH_MINUTES`,
  360), so the wide list fills in over the next hours.
  Owner, 23 Dec: Most likely draws from every market on a wide read (the likeliest rule over all 19, at least 50%
  and priced 1.30 or more, one bet a family, able to win together on half scores); merged 23 Dec (abae33f). On the 54
  golden matches it changed 41, often a team to score or a corners handicap at +1.5 near the 1.30 floor. Owner, 24 Dec:
  a new-market option in Most likely reads as Spix's pick in Explore the match and counts in the board's
  "N suggestions" (frontend 1c8d27e). **Both released together at 49998ec (tag `prod-2026-12-24-1621`, owner); pushed 24 Dec 01:56 EET, but the
  server took it only at 18:21 EET (cause not yet checked; GitHub was unreachable from the Mac).** Checked 24 Dec
  18:45 EET: all 10 EPL reads for 26–27 Dec are `wide.v1` with 19 markets, Most likely drawn from all of them (cards,
  team goals, double chance, first-half goals among them; Most likely is rebuilt when served, so older wide reads show
  it too). Way back: release 32b6ab3 (tag `prod-2026-12-22-2329`), or `SPIX_NEW_MARKETS=off` and a website restart.
- **Most likely only with Priced like this (D162, owner approved the design 26 Dec; merged 26 Dec at 7f0234f, not
  released).** With `SPIX_MOST_LIKELY_PRICED=on`, Most likely keeps only bets Priced like this can back, the next
  likeliest backed bet filling a gap, every market included; no Most likely in the European cups. Only reads that
  recorded the switch follow it (a read made before keeps its list). The website's cards, the wins reel, the
  before-kickoff file and the owner dashboard use the same check. An empty list carries `most_likely_gap`
  (`not_domestic`, `no_priced_rows`, `unavailable`); the frontend's wording for it comes before the switch goes on.
  On 18–22 Dec's 87 domestic matches: 3 picks on every match, 19 changed (17 corners handicaps gave way). To go live:
  release, then the owner adds `SPIX_MOST_LIKELY_PRICED=on` and restarts the website. Way back: `=off` and a restart.
  Merged 27 Dec (61dec0d), not released: the Fixtures tab, Research Area and Research Assistant cards take the same
  check (needed before the switch), and cards and half-time picks now settle in the Fixtures tab, the played-match
  report and the owner dashboard (D158 fix, owner 27 Dec; the dashboard's own file gains 4 columns on start), with the
  Fixtures tab's "why" line for the new markets (frontend 5097abd) and the half-time score and cards in its match route
  (backend 5bb9edc). **Released 27 Dec 03:08 EET at 58cad6b (tag `prod-2026-12-27-0108`, owner)**; landed in about a
  minute, website and dashboard restarted, 0 failed units. Way back: release 49998ec (tag `prod-2026-12-24-1621`).
  `SPIX_MOST_LIKELY_PRICED` stays off until the empty-list wording (mockup with the owner) is built and released.
- **Next dates.**
  - Cards' first test weekend (27–29 Nov) was cut short by the block. Check that new reads record `pinnacle`, and
    ask the backend for checks 4–7 (tracker, 9 Nov).
  - Keep the Mac on mains with the lid open. On 7 and 8 Nov, 19–24 Nov, 27 Nov and 30 Nov–2 Dec it slept on battery
    with the lid closed, and the board lost its reads (D99).
  - The 30 Nov scorecard was run by hand on 2 Dec after the refresh (owner). It is identical to 23 Nov's, because
    nothing was published from 19 Nov (D142).
  - API-Football: if the plan is monthly, it lapses again about 2 Jan 2027. Renew before then.
  - Tue 8 Dec: earliest stage week for Most likely with cost in mind (D128), on the owner's yes.
- **Update this block** in the same commit as the tracker whenever a stage goes live or the current project
  changes.
