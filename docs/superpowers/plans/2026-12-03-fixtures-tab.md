# Fixtures tab: every match by day, with a panel in tabs (D144, frontend)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.
> Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a new "Fixtures" tab lists every match in Spix's leagues by day, like Flashscore or Sofascore. It shows the
live minute, the score, the result prices and Spix's layer, and a tap opens a panel in tabs. It is built as in the
owner's approved mockups.

**Architecture:** one new classic script and stylesheet, `fixtures-tab.js` and `fixtures-tab.css`, loaded after
`app.js`, as `lineups.js` is. Pure render helpers sit at the top of the file and are tested in node. One `fixturesTab`
object owns fetching, polling and events, and the router in `app.js` shows it as tab `scores`, at hash `#fixtures`.
The key is `scores` because `fixtures` is already the internal key of the Matchday board. The tab stays hidden while
`GET /api/fixtures-tab/day/{date}` answers 404, as the Tracked tab does with `/api/bets`.

**Tech stack:** vanilla JS and CSS. Tests run under `/usr/local/bin/node` with `node:assert`.

**Spec:**
- **The rows:** option A, https://claude.ai/artifact/SjD6iD1BNTetfWYnyVozdZ, with every row state at
  https://claude.ai/artifact/CSKRp9BEwDtoP2QKGCkd4z.
- **The panel:** https://claude.ai/artifact/SjvesxzBG62prtacqBYqcG.
- **The data:** the request sent to the backend on 3 Dec, summarised under "Data" below.
- **The mockups' source**, to copy CSS from: `rows-template.html` and `panel-template.html` in the session scratchpad
  (`.../scratchpad/fixtab/`).

**Owner, 3 Dec:** "lets implement this new page into the production website". Their choices:
- free accounts see everything;
- the live minute updates every minute;
- the day strip shows 7 days back, today and 7 days ahead.

The frontend's choices, as drawn in the mockups:
- Summary opens first after full time, and Spix's read opens first before kickoff;
- "Open the Match Read" stays.

## Data (the backend's, confirmed 3 Dec)

- Switch `SPIX_FIXTURES_TAB=on` (404 while off); the live poller is the backend's `fixtures-live` command.
- `GET /api/fixtures-tab/day/{YYYY-MM-DD}` → `{schema_version: "fixtures-tab.v1", date, generated_at, live_count, stale,
  matches: [entry]}`. `stale` is true while the refresh holds the database (the last read is served, live fields fresh).
  Entry: `event_id, league, kickoff, home/away {name, team_id, logo}, status, elapsed, extra, goals {home, away},
  red_cards {home, away}, lineups_confirmed` (true, false, or null before the poller asked), `read {status:
  out|waiting|none, opens_at}`, `prices.result {home, draw, away: {middle, best, books}, as_of, frozen}` or null,
  `picks {won, half, total}` or null.
- `?live=1` → `{schema_version, date, generated_at, live_count, matches: [{event_id, status, elapsed, extra, goals,
  red_cards, lineups_confirmed}]}` for every match of the day: partial entries, merged field by field into the list.
- `GET /api/fixtures-tab/match/{event_id}` → the entry plus `events`, `stats`, `picks[]`, `read`, and `prices {markets,
  history, as_of, frozen}`, in the names of the request (backend task 4; sample JSON comes with its commits).
- Form, head to head, referee and line-ups: the existing `GET /api/research/matches/{event_id}`.
- End-to-end checks (task 6) wait until the backend's routes are merged to main and merged here.

## Global constraints

- **Copy:**
  - "Price before kickoff", never "closing odds";
  - "statistical models", never "AI";
  - no tipster words, and nothing that pushes betting;
  - "18+ · Spix's chances come from statistical models, not certainties · GamCare 0808 8020 133" under the list and
    in the panel.
- **Grades:** `hit` = Won, `miss` = Lost, `half_hit` = Half won, `half_miss` = Half lost, `push` = Stake back. A
  `null` result shows no grade.
- **Picks:** Most likely only; no Value picks are shown (D142).
- **Called off:** a postponed, called-off or abandoned match (`PST`, `CANC`, `ABD`) says "Called off: most bookmakers
  void this bet." An interrupted one (`INT`, `SUSP`) says "Play stopped. Bets stand while it can resume."
- **Writes:** none, to any database. GETs only.
- **Look:** colour tokens only, from `style.css`. Both themes (light mint and cobalt, and "cobalt night").
- **Polling:**
  - every 60 s with `?live=1` while the strip shows today and a match is live or kicks off within 15 minutes;
  - otherwise every 5 minutes;
  - none while `document.hidden`, or while another tab is shown.
- **Cache tags:**
  - `fixtures-tab.js` and `.css` at `fixtab-20261203a`, with the letter bumped on every commit that changes a served
    file;
  - `app.js`, `style.css` and `index.html` move from `tracker-20261202c` to `fixtab-20261203a` when they change.
- **Commits:** a start and a done commit per task; files staged by name; the tracker line under D144 in each done
  commit.
- **JS tests:** `for f in Scripts/tests/*_web.js; do /usr/local/bin/node "$f" || echo "FAIL $f"; done` prints no
  FAIL.

## Review focus

1. **A day with no matches** (an international break, or Christmas Day): the list says "No matches in Spix's leagues
   on this day", and the strip still works. Tested in task 1 (`fxEmpty`).
2. **A live match whose `elapsed` is null** (the feed lags at kickoff): the chip reads "Live", never "null'" or
   "0'". Tested in task 1.
3. **A match with no prices** (`prices.result` null, which happens for cup ties and late fixtures): the three price
   cells show "–" and the row keeps its width. Tested in task 1.
4. **A panel opened on a match the day route drops** (moved to another date): the panel shows "This match moved to
   {day}" from the match route's `kickoff`, or "Not found" on 404. Tested in task 3.
5. **The poll answers 503 while the refresh writes** (`read_gate`): the list keeps the last good data with "Updated
   HH:MM" and tries again at the next tick. It never blanks. Tested in task 2 (`fxMerge` keeps the old entries when
   the new list is null).

---

## Tasks

| # | Task | Status | Commits | Tests |
|---|------|--------|---------|-------|
| 1 | Row helpers and row CSS: clock, row in every state, day strip, league groups, empty state | Done | 10be8c8, this | test_fixtures_tab_web.js passes; all 25 JS test files pass |
| 2 | The tab: nav entry, router, hidden on 404, day strip, league sidebar, search, list, polling, goal flash | Done | c5ac387, this | all 25 JS test files pass; staging 8100: route off hides the tab and #fixtures opens Matchday; with a stand-in route on the mockup's 2 Dec data: rows, live chips, days, search, league filter, empty day, desktop and phone (390 px, no overflow), light and dark |
| 3 | The panel: shell and tabs, desktop side panel, phone sheet, Summary, Spix's read with Add, called-off note | Done | 8128b16, this | all 26 JS test files pass; staging 8100 with the backend's real samples (5b29d2b): Chelsea v Palace Summary (desktop light, phone dark), Spurs v Fulham Spix's read, Add puts the leg in the slip with market, side, line and chance; the phone sheet adds a history entry |
| 4 | Stats and Prices tabs: two-sided bars, price movement, result-price chart | Done | 277055a, this | all 26 JS test files pass; staging with the backend's real Chelsea v Palace sample: Prices on desktop (light), Stats on phone (dark) |
| 5 | Form and Line-ups tabs, from the Research match route | Done | bf8ee99, this | all 26 JS test files pass; staging: Chelsea v Palace Form and head to head from the real Research route (desktop light), Spurs v Fulham Line-ups (phone dark, page 390 px wide) |
| 6 | End to end on 8100 with the backend's routes: real-data screenshots, desktop and phone, light and dark | Done | 8bfe83b, f605d64, this | all 26 JS test files pass; real website on 8100 with the switch inline: Sat 5 Dec 45 matches and Chelsea v Liverpool's read (desktop dark), Chelsea v Palace Summary (phone light, 390 px), Open the Match Read lands on the match page; switch off: 404, tab hidden, `#fixtures` falls back to Matchday |

### Task 1: row helpers and row CSS

**Files:**
- Create: `Scripts/web_app/static/fixtures-tab.js` (the helpers block only)
- Create: `Scripts/web_app/static/fixtures-tab.css` (the row, strip, group and chip rules, from `rows-template.html`)
- Test: `Scripts/tests/test_fixtures_tab_web.js`

**Interfaces (produced, all pure, with no DOM and no fetch):**
- `fxPhase(entry) -> 'NS'|'LU'|'LIVE'|'HT'|'FT'|'STOP'|'OFF'`:
  - `LU` is NS with `lineups_confirmed`;
  - `LIVE` covers `1H`, `2H`, `ET`, `BT`, `P` and `LIVE`;
  - `FT` covers `FT`, `AET`, `PEN`, `AWD` and `WO`;
  - `STOP` covers `INT` and `SUSP`;
  - `OFF` covers `PST`, `CANC` and `ABD`.
- `fxClock(entry, tz = 'Europe/London') -> string`:
  - `"20:00"` before kickoff;
  - `"67'"` live, `"45+2'"` and `"90+4'"` in stoppage time, `"Live"` when `elapsed` is null;
  - `"HT"`, `"FT"`, `"AET"`, `"Pens"`;
  - `"Stopped"` and `"Called off"`.
- `fxRow(entry, {selected = false, flash = false} = {}) -> string`: an HTML `<button class="fx-row" data-event="{id}">`
  with:
  - the time or clock chip;
  - the crests (`logo`) and names; the winner in bold at FT; one red-card mark per red;
  - the score once kicked off;
  - three price cells. At FT, the cell that came in has class `won`. Live, they have class `dim`. At STOP or OFF,
    they have class `struck`. A missing price shows `–`;
  - the right cell:
    - `"{won}/{total}"` over "picks won" at FT when `picks.total`;
    - a "Read" chip when `read.status === 'out'`;
    - "Line-ups" under the time at LU;
    - a "Stopped" or "Called off" tag.
- `fxDays(todayISO) -> [{date, label, short}]`: 15 entries from −7 to +7. The labels are "Yesterday", "Today" and
  "Tomorrow", and the rest read like "Wed 2" (London calendar days).
- `fxGroups(matches, {league = 'all', query = ''}) -> [{league, name, country, matches}]`:
  - leagues in the order of `LEAGUE_ORDER` (EPL, Championship, LaLiga, SerieA, Bundesliga, Ligue1, Eredivisie,
    PrimeiraLiga, SuperLig, UCL, UEL, UECL);
  - within a league, by kickoff, then home name;
  - `query` matches either team, case- and accent-insensitive.
- `fxEmpty(dayLabel) -> string`: "No matches in Spix's leagues on {dayLabel}."
- `fxNote(matches, past) -> string`:
  - "{n} live" when any match is live;
  - otherwise "{n} finished" for a past day;
  - otherwise "{r} of {n} reads out".
- `fxMerge(oldMatches, liveMatches) -> matches`: merges the live poll's fields into each entry by `event_id` (task 2), and keeps the old list when
  `liveMatches` is null.
- `fxGoals(oldMatches, newMatches) -> Set<event_id>`: the matches whose total goals went up. This drives the flash.

- [ ] **Step 1:** Write the start commit: the plan's progress row 1 says "In progress".
  `git commit -m "Start fixtures-tab task 1: row helpers"`
- [ ] **Step 2: Write the failing test.** Load the file with
  `Function(source + 'return { fxPhase, fxClock, fxRow, fxDays, fxGroups, fxEmpty, fxNote, fxMerge, fxGoals };')()`,
  using entries built from the real 2 Dec matches in the mockup. Assertions:
  - Chelsea v Palace (`1557490`), FT 2–1: `fxClock` is `"FT"`; the row's text holds "2", "1" and "2/3 picks won";
    the home price cell has `won`; "Chelsea" is bold.
  - The same match live, at `elapsed: 90, extra: 4`, gives `"90+4'"`. At `elapsed: null, status: '1H'` it gives
    `"Live"`.
  - Hull v Forest at `status: 'HT'` gives `"HT"`, and the prices have `dim`.
  - Sunderland v Tottenham with `red_cards {home: 1, away: 0}` has exactly one red mark, beside Sunderland.
  - Rayo v Athletic at `status: 'INT'` has the "Stopped" tag and `struck` prices. `PST` reads "Called off".
  - Tottenham v Fulham, NS 20:00 with the read out, shows `"20:00"` and the "Read" chip. With `lineups_confirmed`,
    `fxPhase` is `'LU'` and the row says "Line-ups".
  - `prices.result: null` gives three "–" cells.
  - `fxDays('2026-12-03')` has 15 entries; [6] is "Yesterday" / `2026-12-02`, [7] "Today", [8] "Tomorrow", and
    [0] is `2026-11-26`.
  - `fxGroups`: EPL comes before LaLiga; `query: 'palace'` keeps one match; `query: 'atletico'` finds "Atlético
    Madrid".
  - `fxEmpty('Fri 25')` is the exact sentence.
  - `fxMerge(old, null) === old`, and `fxGoals` finds a match that went from 1–1 to 2–1.
- [ ] **Step 3:** Run `/usr/local/bin/node Scripts/tests/test_fixtures_tab_web.js`. It is expected to fail: the file
  is missing.
- [ ] **Step 4: Implement the helpers in `fixtures-tab.js`.**
  - Name helpers `fx*`; escape with its own `fxEsc`.
  - Copy the row, strip, group, chip and flash rules from `rows-template.html` into `fixtures-tab.css`, with the
    classes prefixed `fx-` and colours from tokens only.
- [ ] **Step 5:** Run the test and the whole JS suite. Both pass.
- [ ] **Step 6:** Write the done commit: the plan's row is "Done" with the test result; the tracker line goes under
  D144. `git commit -m "Done fixtures-tab task 1: rows draw every state from the day route's entries (N tests, D144)"`

### Task 2: the tab

**Files:**
- Modify: `Scripts/web_app/static/index.html`:
  - the nav button after Matchday, `data-view="scores"`, labelled "Fixtures";
  - the phone menu link, "Fixtures" with "Every match by day, live scores and results";
  - `<section class="app-view hidden" id="viewScores" aria-label="Fixtures">`;
  - the link and script tags at `fixtab-20261203a`, the script after `app.js`.
- Modify: `Scripts/web_app/static/app.js`, the router (about lines 1270–1300 and 3727–3731):
  - tab `scores` shows `viewScores` and calls `window.spixFixtures.show()`;
  - its url is `/app#fixtures`;
  - `#fixtures` on load opens it.
- Modify: `fixtures-tab.js`, adding the `fixturesTab` object, exposed as `window.spixFixtures`.
- Test: `test_fixtures_tab_web.js`, plus `fxPollDelay`.

**Interfaces:**
- Consumes: task 1's helpers.
- Produces:
  - `window.spixFixtures.show() -> Promise`;
  - `.probe() -> Promise<boolean>`, which sets `document.documentElement.dataset.fixtures = 'on'|'off'`. CSS hides
    `[data-view="scores"]` while it is off;
  - `.open(eventId)`, used by task 3;
  - `fxPollDelay(day, todayISO, now) -> ms`: 60 000 when today has a live match or a kickoff within 15 minutes, else
    300 000.

- [ ] **Step 1:** Write the start commit. `Start fixtures-tab task 2: the tab, day strip and polling`
- [ ] **Step 2: Write the failing test** for `fxPollDelay`:
  - a 2 Dec day viewed on 3 Dec gives 300 000;
  - today with one `2H` match gives 60 000;
  - today with an NS match kicking off in 10 minutes gives 60 000;
  - kicking off in 40 minutes gives 300 000.
- [ ] **Step 3:** Run it and watch it fail.
- [ ] **Step 4: Implement `fxPollDelay` and `fixturesTab`.**
  - The tab's layout: a day strip on top, a league sidebar of at least 1024 px (a select on phones), a search box, the
    list, and the care line.
  - The selected day goes in the url as `#fixtures` only (the day is kept in the page).
  - A 503 keeps the last list and shows "Updated HH:MM".
  - A row whose goals went up gets `flash` for 4 s.
  - `probe()` runs at app start, next to `tracker.refresh()`.
- [ ] **Step 5:** Run all JS tests. Then restart staging 8100 from this worktree. While the route is missing, the nav
  shows no Fixtures entry and `/app#fixtures` falls back to Matchday. Stop 8100 afterwards.
- [ ] **Step 6:** Write the done commit.
  `Done fixtures-tab task 2: the Fixtures tab lists a day's matches and polls while matches are live (N tests, D144)`

### Task 3: the panel, Summary and Spix's read

**Files:**
- Modify: `fixtures-tab.js` (the panel helpers and `open`) and `fixtures-tab.css` (the panel rules, from
  `panel-template.html`)
- Test: `test_fixtures_tab_web.js`

**Interfaces:**
- Consumes: the match route's detail, and the global `chanceWords(p)` from `app.js`. In the test, inject it from
  `app.js`'s pure-helpers block, as `test_bet_tracker_web.js` does with its helpers.
- Produces:
  - `fxTabs(detail) -> string[]`:
    - `['Summary','Stats','Prices','Form','Line-ups']` once kicked off;
    - `["Spix's read",'Prices','Form','Line-ups']` before;
    - `['Summary','Form']` at OFF.
  - `fxPanel(detail, tab, research, {added}) -> string`: the panel's head (league, day, score or kickoff, crests), the
    tab bar, and the tab's body.
  - `fxWhy(pick, detail) -> string`: "13 corners", "3 goals", "Palace lost by 1", "Both scored" (as in the mockup's
    `why`).
  - `fxSummary(detail, research)` and `fxRead(detail, research, added:Set<number>)`.
- Layout:
  - **Desktop** (≥ 1024 px): the list narrows and the panel sits beside it at 420 px, sticky to the viewport.
  - **Phone:** a full-height sheet over the list with "‹ Fixtures", closed by Back. `history.pushState`, so the
    phone's back gesture closes it.
- **Add:** calls `slip.add(`${home} vs ${away}`, pick.label, pick.price_shown, recsMarketName(pick.market), {fixtureId,
  leg: {market, side, line, chance}, match: {home, away, kickoff, league}})`. This is the same payload as
  `_recsAdd`, so "Follow these legs" works.

- [ ] **Step 1:** Write the start commit. `Start fixtures-tab task 3: the panel, Summary and Spix's read`
- [ ] **Step 2: Write the failing tests**, with Chelsea v Palace and Tottenham v Fulham details built from the
  mockup's real values.
  - `fxTabs` returns each of the three lists.
  - Summary's text:
    - "90+6'" before "49'" (newest first);
    - "Lost Under 11.5 corners 13 corners";
    - "Won Over 2.5 goals 3 goals";
    - "Won Crystal Palace +1.5 Palace lost by 1";
    - "Thomas Kirk";
    - "Named 19:16".
  - Spix's read's text:
    - "Tottenham 55%", "Draw 25%", "Fulham 20%";
    - "2.7" goals; "10.7" corners; "4.1" cards;
    - three Add buttons, with `data-add="0..2"`;
    - "Two of the three groups agree." on the first pick.
  - `added = new Set([1])` makes button 1 read "Added ✓" and shows the slip note naming "Follow these legs".
  - An OFF detail holds "Called off: most bookmakers void this bet."
  - Review focus 4: a detail whose kickoff is on another date holds "This match moved to Sat 5 Dec".
  - A pick with `result: null` shows no grade.
- [ ] **Step 3:** Run it and watch it fail.
- [ ] **Step 4: Implement the helpers and `fixturesTab.open(eventId)`.**
  - `open` fetches the match route and, in parallel, the research route.
  - The panel draws as soon as the first arrives; the research parts show the loaders' quiet state until then.
  - A 404 gives "Not found".
- [ ] **Step 5:** Run all JS tests.
- [ ] **Step 6:** Write the done commit.
  `Done fixtures-tab task 3: a tapped match opens its panel, with Summary or Spix's read and Add (N tests, D144)`

### Task 4: Stats and Prices tabs

**Files:** `fixtures-tab.js`, `fixtures-tab.css` and the test.

**Interfaces (produced):**
- `fxStats(stats, home, away) -> string`: the rows, in this order:
  1. Possession (as %);
  2. Expected goals (2 decimals);
  3. Shots;
  4. Shots on target;
  5. Shots in the box;
  6. Corners;
  7. Fouls;
  8. Yellow cards;
  9. Offsides;
  10. Goalkeeper saves.

  A row whose two values are both null is left out. The caption reads "{home} left, {away} right."
- `fxMove(first, now) -> {cls: 'dn'|'up'|'eq', text}`: a gap under 0.005 is "no change"; otherwise "▼ 0.04" or
  "▲ 0.40".
- `fxPriceTable(markets, {finished, won})`: the "First", "Before KO" (or "Now") and "Move" columns. At FT, the
  outcome that came in is marked with a ✓.
- `fxSpark(history, home, away) -> string`: an SVG on a log scale, with the home, draw and away lines in
  `--line-h`, `--line-d` and `--line-a`. With fewer than 2 points it returns "" and the chart block is left out.
- The caption: "The middle price across {books} bookmakers. First seen {d} at {t}; last update before kickoff {d} at
  {t}." followed by the ▼ and ▲ meaning, as in the mockup.

- [ ] **Step 1:** Write the start commit.
- [ ] **Step 2: Write the failing tests** with Chelsea v Palace's real values:
  - possession "73%" and "27%";
  - xG "1.87" and "1.20";
  - `fxMove(1.64, 1.60)` is `{cls: 'dn', text: '▼ 0.04'}`;
  - `fxMove(4.60, 5.00)` is `up`, "▲ 0.40";
  - the Chelsea row has `won` at FT;
  - `fxSpark` with 1 point returns "";
  - stats with `offsides: [null, null]` leave that row out.
- [ ] **Steps 3–6:** Watch it fail, implement, run all JS tests, then write the done commit.
  `Done fixtures-tab task 4: Stats and Prices tabs show the match's numbers and how its prices moved (N tests, D144)`

### Task 5: Form and Line-ups tabs

**Files:** `fixtures-tab.js`, `fixtures-tab.css` and the test.

**Interfaces:**
- Consumes:
  - the research route's `teams.home/away.last_matches`, `h2h`, `referee` and `lineups`;
  - `window.spixLineups` from `lineups.js`, for the Line-ups tab. Its pitch and "a record of past starts, not a
    prediction" wording are reused, not redrawn.
- Produces:
  - `fxForm(research, home, away) -> string`: the last 5 before kickoff, newest first, as W/D/L chips, with
    "Last 10: 5W 3D 2L";
  - `fxH2H(research, home, away) -> string`: the last 6 meetings, the tally line, and the corners and cards caption.

- [ ] **Step 1:** Write the start commit.
- [ ] **Step 2: Write the failing tests**, with research JSON trimmed from the real 2 Dec Chelsea v Palace route
  response (`research-1557490.json` in the scratchpad):
  - five chips, the newest first;
  - the tally adds up to 6;
  - a team with 3 matches shows 3 chips and "Last 3";
  - no `lineups` block gives the "Line-ups come about an hour before kickoff" line, not an error.
- [ ] **Steps 3–6:** Watch it fail, implement, run all JS tests, then write the done commit.
  `Done fixtures-tab task 5: Form and Line-ups tabs from the Research match route (N tests, D144)`

### Task 6: end to end with the backend's routes

Waits for the backend's D144 routes to be merged to main and for `git merge main` here.

- [ ] **Step 1:** Write the start commit.
- [ ] **Step 2:** Run staging 8100 from this worktree, with the backend's switch set inline on the command line (never
  in `.env`). Open the day strip on yesterday, today and a weekend day.
- [ ] **Step 3: Take headless Chrome screenshots** at 1440 and 390 px, light and dark, of:
  - a finished match's Summary, Stats and Prices;
  - an upcoming match's Spix's read and Line-ups;
  - a live match, if one is on.
- [ ] **Step 4:** Check the fields against the backend's final shape. Fix any field read; tests follow the real shape.
- [ ] **Step 5: The checks:**
  - Add puts a pick in the slip with "Follow these legs" offered;
  - the phone sheet closes on Back;
  - a 503 keeps the list;
  - no console errors.

  Then stop 8100.
- [ ] **Step 6:** Write the done commit, with the screenshots shown to the owner, and report to the orchestrator:
  - the commits;
  - the backend commit the screens rely on;
  - the tests;
  - that it needs a website restart and the backend's switch.
