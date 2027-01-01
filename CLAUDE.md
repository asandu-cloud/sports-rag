# Betting RAG — Project Guide

## Start here (every session)

### Read these before working
1. **`docs/identity.md`**: what Spix is, who it is for, why they pay. Spix is the one place football bettors go to
   build a good bet without the homework: a hub where a casual bettor (the "Sunday on the couch" picture, section 2)
   browses Spix's recommendations and builds their own bet. Spix recommends; the bettor decides. Section 9's five
   questions gate every feature. Only the owner changes this file.
2. **`docs/rework-tracker.md`**: the source of truth for the engine plan, status and decisions (D1…D52 and on), and the
   "Open items with a destination" table. Where it disagrees with this file or the Engine Rework report, the tracker
   wins. **Log every finding or plan change there in the same commit as the work.**
3. **`DESIGN.md`** and **`docs/brand/`** (incl. `color-palette.md`, `logo/`): how it looks. `PRODUCT.md`,
   `docs/spix-overview.md` and `docs/spix-marketing-brief.md` are out of date where they disagree with the identity.
4. **Specs and plans**: `docs/superpowers/specs/` (designs) and `docs/superpowers/plans/` (implementation plans).

The **legacy** engine (`rag_cli_v2.py`, Chroma, Discord bot, SpixLive) is described in `docs/legacy-engine.md`. The
**new engine** is the Match Read pipeline in `Scripts/data_platform/` and `Scripts/rag_ingest/core/`
(`market_service.py`, `line_selection.py`, `market_goal_model.py`), staged behind switches (below). The website runs
on it. The Discord bot still runs the old engine until A7.

### Current status (27 Dec 2026; the tracker is newer if it disagrees)
The full status history from 3 Nov to 27 Dec, word for word, is in `docs/status-history.md`. Read the entry there or
in the tracker before touching an older piece of work.

- **Where it runs.** Everything live runs on the server since 7 Dec (D115): OVHcloud VPS in the UK, Tailscale name
  `spix-server`. `ssh ubuntu@spix-server`; data and jobs live in `/srv/spix` as user `spix` (`sudo -n -u spix` is
  passwordless; root `sudo` asks for the ubuntu password, so service stops and `/etc` edits need the owner). Each job is
  `spix-<job>` in systemd (the website, 9 timers, the 04:30 backup, `spix-fixtures-live`, `spix-telegram-bot`,
  `spix-owner-dashboard` on `http://100.71.152.16:8300/`). The Mac's `platform.db` is a stale copy: **check live data
  on the server.** The public address `https://spix-server.tail37d9b8.ts.net/` sits behind the preview password
  (D147). The server's `.env` is the one that counts: the owner edits it with
  `ssh -t ubuntu@spix-server 'sudo -u spix nano /srv/spix/.env'`. Install only through `deploy/push-install.sh` from
  the Mac (D150). Runbook: `deploy/README.md`.
- **Releasing.** The server runs the `production` branch. With the owner's OK, push a checked main commit:
  `git push origin <hash>:refs/heads/production`. The workflow waits up to 90 minutes for the daily refresh, tags the
  release `prod-YYYY-MM-DD-HHMM` (UTC) and restarts the website, fixtures-live, the bot and the dashboard. Confirm on
  the server that it landed (git reflog time, unit restart times); on 24 Dec a release landed 16 hours late. Roll back
  with `deploy/rollback.sh <tag>`. The Tailscale CI key expires early March 2027.
- **Latest release:** ad31cce, tag `prod-2027-01-01-1842` (1 Jan 20:42 EET; D183 Spix's picks short card and
  D184 the parlays days' match count, display only). Way back for these: 6587a2a / `prod-2026-12-31-1003` while the
  switch is `likeliest`. For parlays version 3: a small release taking `mixed_parlays_v3` out of `RULES`, not 76ef846.
- **Live switches** (server, 27 Dec): `SPIX_MARKET_ANCHOR=full`, `SPIX_SELECTION_POLICY=market_value` (every
  bookmaker, 2% value threshold, price confirmation failing closed), `SPIX_CARDS_REFERENCE=pinnacle`,
  `SPIX_BEST_BETS=likeliest`, `SPIX_NEW_MARKETS=on` (since 23 Dec), `SPIX_PICK_EVIDENCE=priced`,
  `SPIX_RECOMMENDATIONS`, `SPIX_BEFORE_KICKOFF`, `SPIX_LIVE_STATUS` and `SPIX_LINEUPS` on, `SPIX_STATS_QUESTIONS` and
  `SPIX_STATS_STORE` on, `SPIX_READ_JSON_STORE=zlib`, `SPIX_FIXTURES_LIVE_DAILY_CAP=1500`,
  `SPIX_MOST_LIKELY_PRICED=on` (since 27 Dec 13:02 EET). Off: `SPIX_PICK_NOTES`. Check with `engine_switches.snapshot()` on the server, never by reading `.env`.
- **What members see.** Every match gets a Match Read with Most likely (up to 3, the likeliest bets at 50% or more and
  priced 1.30 or more, drawn from all 19 markets on a wide read, one per family; D158), Value (up to 2) and Explore the
  match (19 markets in families; D161). Most likely picks carry "Priced like this" rows (D156, D160). Also live: the
  Fixtures tab (D144, D153), the Live tab, line-ups (D134), the Research Area (D107, D110), the Research Assistant
  (D94), the home page's wins reel (D99), the referee on board cards (D123), the Telegram bet tracker (D143), plain
  wording (D157). Cards and half bets settle in the Fixtures tab, the played-match report and the owner dashboard since
  27 Dec. The owner dashboard has no scheduled sync: it updates on start or when the owner presses Update.
- **Value picks:** none published since 18 Nov (D142). OddsPapi refuses price history for matches not yet started on
  the free plan (403), so every pick fails the price check, which fails closed. The bench found no model that beats
  the bookmakers on any new market (22 Dec), and none on the result (D77, game-read engine parked).
- **In progress.**
  - D162 (owner, 26 Dec): `SPIX_MOST_LIKELY_PRICED=on` keeps Most likely to bets Priced like this can back, no Most
    likely in the European cups. **Switched on 27 Dec 13:02 EET (owner)**, after the wording's release; reads made
    before keep their list. Way back: `SPIX_MOST_LIKELY_PRICED=off` and a website restart.
  - Frontend, approved by the owner 27 Dec, released 27 Dec 12:53 EET at 68a37b9: D162's empty-list wording, D163
    "Most likely" renamed "Spix's picks" in what members see (the data key stays `most_likely`), D164 only the listed
    bets marked "Spix's pick" in Explore (the board counts those), D165 the Matchday redesign (checkpoint eee93be).
  - D166 Research Area redesign (owner approved the mockup 28 Dec) and its data D167: **released 28 Dec 15:44 EET**
    at 1780963. Display and read-only data only: no pick, schema or `.env` change. On the server the Research main
    page's players data takes about 1.7 s uncached since the 18:39 speed-up (2.9 s before; teams and referees 0.2 s),
    then is kept 10 minutes.
  - D168 team and referee pages with their data D169, and D170 (Matchday fills rows, the main tabs no longer move):
    **released together 29 Dec 12:46 EET** (owner). Display and read-only data only: no pick, schema or `.env` change.
  - D171 mixed parlays (owner approved the design 29 Dec, merged at 3f648eb, docs only): doubles and trebles across
    matches, one strict-referee Over cards bet plus goals, result or handicap bets. The build runs hidden first, with
    no switch or `.env` change until a release.
  - D172 cards count only people who played: **released 29 Dec 15:38 EET**, and the past card results were
    re-settled on the server at 16:41 EET (502 of 36,212 changed, in 92 matches). Way back: the copy
    `Index/price_table.sqlite3.pre-d172` on the server, and tag `prod-2026-12-29-1046`.
  - D171 parlays: the daily pick and record (`Index/mixed_parlays.sqlite3`) merged at ef7bab9, released with the
    owner's OK 29 Dec. Owner, 29 Dec: no hidden trial; members see the tab once it is built, with no trial wording.
    The frontend waits for the owner's instructions before building it (the tab is D175). `GET /api/parlays` and the
    record's nightly copy (inside the 04:30 job, newest seven kept) were released 29 Dec 17:35 EET. Results settle the
    next morning (owner: fine).
  - D173 sixteen more Research statistics (owner approved the renders 29 Dec) and their data D174: **released 29 Dec 17:40 EET**
    (owner). Display and read-only data only.
  - D176 Prices tab in the Fixtures panel (owner approved the mockup and build 29 Dec) and its data D177: **released
    29 Dec 23:29 EET** (owner); a match's history takes 0.1–0.3 s on the server, then is kept. They go out and roll back together: without D177 the tab says
    "Prices could not load". Read only over the odds archive, no new API requests.
  - D175 Parlays tab (owner's instructions 30 Dec) with its data D178 `/api/parlays/recent`: **released 30 Dec 01:45 EET**
    (owner); they go out and roll back together. 30 Dec is the first live day. Results show soon after full time,
    provisional until the morning's record (owner; released 30 Dec 02:14 EET). 16–29 Dec are replayed, unlabelled (owner: no members before
    they leave the window on **13 Jan**; ask again if members get in sooner), and kept out of every count.
  - D179 parlays version 2 (owner approved the design and the build 30 Dec, in the backend's session): eleven form
    signals plus the strict referees, one pool, up to 3 doubles and 2 trebles; exam on 2023–2025 passed (slope 0.91
    [0.54, 1.27]). **Released 30 Dec 20:00 EET** (owner), with D180; version 2 picks from 31 Dec. Each morning both versions are recorded; the page shows the
    newest. It goes out only together with the frontend's reason wording (D180, owner approved the words 30 Dec,
    merged with parlays.js/.css at `parlays-20261230d`), with the owner's OK; a day already
    recorded keeps its version. Way back: the release before it (days recorded in between then show version 1).
  - D182 parlays version 3 (owner said yes in the backend's session 30 Dec): version 2 plus a lowest referee
    strictness of 0.25 for card bets. **Released 31 Dec 12:03 EET** (owner); first pick 1 Jan (2 doubles, 1 treble; v1 and v2 recorded beside). Way back: once a day is recorded as version 3, do NOT
    roll back to 76ef846 (its page fails while a version 3 parlay is open); take `mixed_parlays_v3` out of `RULES` in a
    small release instead (tracker D182).
  - D181 Spix's picks chosen by price, with a reason (owner approved the design 31 Dec without the lowest odds, in
    the backend's session): **released 31 Dec 12:03 EET** (owner), hidden. Behind `SPIX_BEST_BETS=reasoned`; the switch stays `likeliest`
    and changes only with a later owner OK after the frontend's words (D183) are live; `SPIX_PICK_NOTES` stays off. A
    release starts `Index/pick_signals.sqlite3` after each hourly sync and a hidden comparison table `hidden_picks` in
    `Index/price_table.sqlite3`; no paid calls. Way back: any earlier release.
  - D183 Spix's picks short card with the reason and no_candidate words (owner approved the design and build 1 Jan,
    frontend) and D184 each parlays day's `matches` count with the words for a day without matches (backend and
    frontend): **released 1 Jan 20:42 EET** (owner). Display and read-only data only. D183 must be live before
    `SPIX_BEST_BETS=reasoned`. Way back: the release before them, while the switch is `likeliest`.
  - D185 the match page's top, option A (owner approved design and build 2 Jan, frontend): "How Spix reads it" goes;
    teams, chances, goals and form lead, referee and last-ten comparison behind a tap. **Merged, not released.**
    Display only; opening a match also calls the existing `/api/research/matches/{id}` (about 0.5 s, 3 s first).
    Way back: `prod-2027-01-01-1842`. Known, live already: Line-ups' "Most starts, last 5" beside a long team name
    makes the page wider than a phone (frontend to fix).
  - D149 staging (merged, not set up): the task 4 one-off chmod, the first staging set-up and the rollback rehearsal
    wait for the owner; cyber's `spix-staging` sudo follow-up is held.
- **Owner's open calls.** Delete `Index/platform.db.pre-compress` (16.9 GB, kept since the 15 Dec compression)? OddsPapi:
  a paid plan or checking prices against API-Football's own odds (a new rule)?
- **Next dates.** API-Football: renew before about 2 Jan 2027, or the daily refresh fails on the free plan (as on
  30 Oct and 1 Dec). OpenAI shuts down `gpt-4o-mini` on 14 Jan 2027 (fallback model for Whale chat and the Discord
  commands). The Monday scorecard reports each week.
- **Cache tags.** Cache tags are `match-20270102a` (style.css, app.js; D185), `parlays-20270101a` (parlays.js; D184), `parlays-20261230d` (parlays.css; D180), `home-20261217a` (home-hero.js), `wins-20261227a` (home-wins.js; D163), `tt-20261204b` (timetable.css; D145), `tt-20261204a` (timetable.js; D145), `prices-20261230a` (fixture-prices.js, fixtures-tab.js, fixtures-tab.css; D176), `lineups-20261203a` (lineups.js/.css; D134, one pitch D144), `research-20261229e` (the research files; D173), `loaders-20261227a` (loaders.js/.css; D165) and `night-20261109a` (theme.js).. Bump the `?v=` tag in every commit that changes a served file.
- **Update this block** in the same commit as the tracker whenever a stage goes live or the current project
  changes. Keep it short: move finished detail to `docs/status-history.md`.

### Releasing pick changes (D159; the stage rule D26, D29 was dropped by the owner on 17 Dec)
The owner, 17 Dec: "let's remove stage weeks. I want to move much faster ... let's just do it all at once. If it
doesn't work out, we can just go back to the version that was before this." Changes that alter published picks may
go live together, but still only with the owner's OK on each release and each switch change. Before such a release,
write down the way back: the release tag and the switches it ran with (for D158: release fe89520, tag
`prod-2026-12-17-0100`, `SPIX_BEST_BETS=likeliest`). The Monday scorecard still reports each week.

Check the switches with `Scripts.rag_ingest.core.engine_switches.snapshot()`:
- `DOCUMENT_STORE`
- `SPIX_COUNT_DISPERSION`
- `SPIX_DEVIG_METHOD`
- `SPIX_MARKET_ANCHOR`
- `SPIX_SELECTION_POLICY`
- `SPIX_BOOKMAKER_SET`
- `SPIX_CONFIDENCE_LABELS`
- `SPIX_CARDS_REFERENCE`
- `SPIX_BEST_BETS`
- `SPIX_NEW_MARKETS` (D158; off by default, on adds the wider list of markets)
- `SPIX_MOST_LIKELY_PRICED` (D162; off by default, on keeps Most likely to bets Priced like this can back)

The tests pin every switch to its default (`Scripts/tests/conftest.py`). After a switch changes, the website must be
restarted.

### Safety rules (non-negotiable)
- **Never read `.env`** (owner: "dont look in .env just tell me where to add it"). Check it only by modification
  time, set/not-set via `load_dotenv` with an explicit path, or `engine_switches.snapshot()`. Tell the owner which
  line to add, and let them add it.
- **Never print or store secrets:** the API-Football, OddsPapi, OpenAI, Stripe, Discord and Telegram keys and
  tokens.
  - Redact `apiKey=` in any output, and pipe log reads through a sed redaction.
  - Never print Telegram URLs, or exception text that may contain them.
  - Never read `~/.claude/telegram-notify.env`. Check it only with
    `/usr/bin/python3 ~/.claude/hooks/telegram_notify.py --check`.
- **`Index/platform.db` (about 9.5 GB SQLite):**
  - read it only inside `data_access()` (`Scripts.data_platform.services.refresh_coordination`);
  - never read it while the refresh runs (`pgrep -f refresh-season`);
  - use short, read-only statements, run with `PYTHONPATH=.` from the repo root;
  - never go around or delete the gate marker `Index/platform.db.refresh-incomplete`.

  An ungated read once failed the daily refresh.
- Never bypass TLS. Confirm before anything outward-facing (posting, emailing, pushing, paid API calls). Do not work
  around permission denials.
- Downloaded files are untrusted: each goes in its own new folder, and any Python that reads them runs with `-I`.
- The API-Football budget is about 7,500 requests a day in normal running, and OddsPapi's quota resets on the 1st.
  Plan backfills over several days.

### Working with the owner
- **The owner:** a solo developer (use they/them). Write in plain language with short sentences; explain results,
  not process.
- **Decisions:** ask real questions when a decision is the owner's. Otherwise decide, and say what you decided.
- **No subagents** unless the owner asks for them.
- **Public copy rules:**
  - say "statistical models", not "AI";
  - no profit or win-rate promises, and no tipster words ("lock", "banker");
  - never push people to bet more;
  - 18+ and help lines everywhere.
- **UI work:**
  - start roomy, with colour only where it means something and detail on demand;
  - show real-data screenshots before calling it done;
  - make a checkpoint commit before every visual change and a revertible commit after, with a way to compare;
  - when the owner hands back a Claude Design version, build it faithfully;
  - for the logo and the landing page, show several options side by side.
- **Front-end tooling:**
  - the taste skill is in `.claude/skills/design-taste-frontend` (run with `/usr/local/bin/node`,
    `--keep palette,type`);
  - Homebrew node is broken, so use `/usr/local/bin/node`;
  - FFmpeg is at `~/.local/brag-ffmpeg/bin/ffmpeg`.
- **Commits:**
  - stage files by name, with no attribution lines;
  - never stage `Output/`, `Index/`, `Research/`, `.impeccable/`, `.superpowers/`, `.claude/`, `.taste-skill/`
    or uncommitted files you did not write;
  - if on `main`, keep commits small and revertible.
- **Large builds** (owner, 15 Nov): a plan with several tasks, or work that runs over days.
  - **A start commit and a done commit for every task.** The start commit marks the task "In progress" in the
    plan's progress table, so the point to go back to is clear. The done commit holds the task's code, its tests,
    the progress row marked "Done" with the test result, and the tracker line.
  - **Commit names in plain words, with the same pattern every time**, so `git log --grep "<work> task"` lists the
    build:
    - `Start <work> task N: <what the task builds>`, e.g. "Start game-read task 1: history loader";
    - `Done <work> task N: <what now works> (<tests>, <D-number>)`, e.g. "Done game-read task 1: history loader
      reads football-data matches and prices (9 tests, D77)";
    - a fix inside a task: `Fix <work> task N: <what was wrong>`.
  - **One task per pair of commits**, never two tasks in one. Any task can then be undone alone with
    `git revert <its done commit>`, which keeps the history. Never rewrite pushed or merged history.
  - **Progress is kept in three places:**
    - the plan's progress table (status, commits, test result per task);
    - the tracker line in each done commit;
    - the local ledger in `.superpowers/sdd/<plan>/progress.md` (git-ignored).
- **Scratch files** go in the session scratchpad, not `/tmp` or the repo.

### Running things
Since 7 Dec these run on the server as `spix-<job>` systemd units (restart through a release, or ask the owner for a root step). The launchd names below are the Mac's old set-up, kept as the way back (`deploy/README.md` section 5). Commands such as the tests, golden check and studies run the same anywhere.

| What | How |
|---|---|
| Website (port 8000) | launchd `com.bettingrag.website` (`uvicorn Scripts.web_app.api:app`); restart with `launchctl kickstart -k gui/$(id -u)/com.bettingrag.website` |
| Daily refresh | launchd `com.bettingrag.daily-data-refresh` (`python -m Scripts.data_platform refresh-season --include-europe --if-due`, retries hourly) |
| Match Reads | launchd `com.bettingrag.match-read-worker` (`python -m Scripts.data_platform match-read-cycle --once --mode website`) |
| Weekly scorecard | launchd `com.bettingrag.scorecard`, Mondays 08:00 (`python -m Scripts.ops.scorecard --notify`) |
| Other jobs | `com.bettingrag.{true-close,prediction-measurement,odds-archive,odds-archive-near-kickoff,fixture-schedule,bookmaker-coverage}` in `~/Library/LaunchAgents` |
| Tests | `.venv/bin/python -m pytest Scripts/tests` |
| Stage previews | `python -m Scripts.ops.golden_snapshots preview --baseline SWITCH=VALUE` |
| Weekly studies | `Scripts.ops.calibration_study`, `disagreement_study`, `confidence_study`, `confidence_age_study`, `m1_gate_study` (each `--out Research/<name>-<date>`) |
| Landing page (staging) | `landing-preview/`; build `.venv/bin/python -B landing-preview/src/build_page.py`, serve `.venv/bin/python -B landing-preview/serve.py` (port 8010) |

The Mac must stay on mains power with the lid open for the scheduled jobs. Refresh failures alert to Telegram.

### Parallel sessions (set up 3 Nov 2026)
The owner runs up to four Claude instances at once. Each one has its own folder, and there is only ever one
instance per folder.

| Folder | Branch | Port to test on | Owns |
|---|---|---|---|
| `~/Desktop/Betting_RAG` | `main` | 8000 is the live website | **Production.** Every scheduled job and the website run from here. Nobody develops here; only merge here, then run the tests and restart the website if what it serves changed |
| `~/Desktop/Betting_RAG-backend` | `backend` | 8200 | `Scripts/data_platform`, `Scripts/rag_ingest/core`, `Scripts/ops`, tests, engine switches, the cards work (D54), the `recommendations.v1` data format |
| `~/Desktop/Betting_RAG-frontend` | `frontend` | 8100 (app), 8011 (landing preview) | `Scripts/web_app/static`, `landing-preview/`, `website/`, `DESIGN.md`, `docs/brand/` |
| `~/Desktop/Betting_RAG-cyber` | `cyber` | 8500 | Sign-in, accounts, security and payments (owner, 17 Nov): `Scripts/web_app/auth.py`, `users.py`, `stripe_webhooks.py`, `discord_roles.py`, the user, subscription and referral tables, and the security layer (rate limits, headers, access). It defines the account API; the frontend builds the screens |
| `~/Desktop/Spix-Content` | its own repo | none | Content creation. Not part of this repo, and never writes to it |

- **Which folder am I in?** Run `git branch --show-current`. On `main`, only merge.
- **Shared things.** The worktrees link back to the main folder's `.env`, `.venv`, `Index/` (including
  `platform.db`), `Output/`, `Research/` and `.claude/`. `Index/` is left out of their checkout (sparse checkout),
  so the link is not seen as a change. Data, settings and switches are therefore shared with production: a switch
  changed from any folder changes the live site.
- **Staying current.** At the start of each session, and after anything is merged into main, run `git merge main`
  in the worktree. To merge a branch, run `git merge backend` (or `frontend`) in the main folder.
- **Data rules.**
  1. Frontend and content never write to the database. Content takes its figures from the website.
  2. Backend bulk writes (backfills, re-grading) run first on a copy: point the command at it with
     `DATABASE_URL=sqlite:///<copy>` on the command line, never in `.env`. Only then run it on the real database,
     inside `data_access()` and outside refresh hours. Disk space is tight (about 36 GB free on 3 Nov), so delete
     copies after use.
  3. No schema change to the shared database before its code is merged to main. New tables are fine; renaming or
     dropping waits for the merge.
- **The tracker.** Each branch logs its own work. D-numbers get settled at merge: if two branches took the same
  number, renumber the second. In a tracker merge conflict, keep both entries.
- **This status block** is only updated on main.
- **The data format between them.** `recommendations.v1` changes only on the backend branch; the frontend asks
  for changes there.

#### Committing and merging
- **Backend, frontend and cyber** commit only on their own branch, in small steps, each with a clear message and its
  tracker entry in the same commit. They never commit on `main` and never merge into it. When a piece is ready,
  they tell the owner in one short message: what changed, the test results (and screenshots for the frontend),
  and whether it needs a migration, a new `.env` line or a website restart.
- **The orchestrator** is the only instance in `~/Desktop/Betting_RAG`, and the only one that merges into `main`.
  It reviews with `git log main..<branch>` and `git diff --stat main...<branch>`, then reads the diffs that
  matter. It does not write product code, and it never edits files in the worktrees: it writes problems down for
  that branch's instance.
- **Checks before every merge** (on a trial merge):
  - the branch merges cleanly;
  - the full Python suite and the JS tests pass;
  - `python -m Scripts.ops.golden_snapshots check` is unchanged, so no published pick moves with the switches off;
  - none of the never-stage folders are in the branch;
  - no tracker D-number clashes;
  - no rename or drop of anything the live code uses.
- **The merge itself:** `git merge --no-ff <branch>`, so each merge can be reverted in one step. Ask the owner
  before each merge until they say merges that pass the checks may go ahead. Always ask before restarting the
  website or running a migration.
- **After a merge:** the orchestrator updates the status block above and the tracker status if needed, and tells
  the other branch to run `git merge main`.
- **Docs-only changes on `main`** (this file, the tracker status) are made by the orchestrator and committed
  directly, small and revertible.
- **Content** commits in its own repo and never in this one.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, use the graph before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. For a precise structural lookup, run a terse `file:line` command — `graphify def NAME`, `graphify callers NAME` / `graphify callees NAME` (add `--depth 3` for callers of callers), `graphify chain FROM TO`, `graphify importers FILE`, `graphify tests NAME`, or `graphify outline FILE`; `callers` already cross-checks with rg, so do not grep again to confirm. Use `graphify query "<question>"` for a broad question about how a feature spans files. Read raw files only for the lines these commands point to. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. When the answer is under a Markdown heading, `graphify section "<heading>"` prints that section's text, so the .md need not be opened. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
- Spix setup (owner, 15 Dec): code only, built on the Mac with no AI calls; never run `/graphify` or `graphify extract` (they send docs to a model). Each folder keeps its own `graphify-out/` (git-ignored; `.graphifyignore` keeps Index/, Output/, Research/ and data out), so run `GRAPHIFY_BACKEND=none graphify update .` after `git merge main` too. The CLI lives in `~/.local/graphify-venv` (0.9.130), linked from `~/.local/bin`; the hooks are in the shared `.claude/settings.json` and only nudge, never block.
