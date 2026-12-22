# New markets display Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Explore the match draws a `wide.v1` block as families, then the market (option A, rounded inside Explore
only), while every block without `options_list` draws exactly as today; `/app?preview=markets` shows it on a saved
real card.

**Architecture:** New pure helpers in `app.js`'s pure-render block (names, families, line pairs, explainer notes, the
wide explorer). `renderMarketExplorer` hands a wide block to `renderWideExplorer`; the narrow path is not edited apart
from the shared stepper pairs. The match page's click handler learns one new control (`data-recs-fam`). Styles live
under `.recs-wide`, so nothing outside the wide Explore changes. The preview reuses D84's mechanism.

**Tech Stack:** plain JS (no build), CSS, Node assert tests run with `/usr/local/bin/node`.

**Spec:** `docs/superpowers/specs/2026-12-23-new-markets-display-design.md` (D161; owner approved 23 Dec). Data:
`docs/superpowers/specs/2026-12-17-new-markets-design.md` section 7.5.1 (D158). Look: board A of
https://claude.ai/artifact/UP6TBfhqHJMjTZu4Hgk6kG.

## Global Constraints

- Frontend only: `Scripts/web_app/static/{app.js,style.css,index.html}`, `static/preview/`, `Scripts/tests/`. No
  payload change, no `.env` change, `SPIX_NEW_MARKETS` stays off.
- A block without `options_list: "wide.v1"` renders byte-for-byte as on `main` (Explore, Most likely, Value, board
  card). Checked by a test that compares today's test fixture output before and after.
- New markets never read "Spix's pick" or "Spix leans": only markets with `spix_leans: true` do. No copy may suggest
  Spix reads the new markets better than the bookmakers (22 Dec bench). Public copy rules: no promises, no tipster
  words, "statistical models" not "AI".
- Rounded look only inside `.recs-wide`; DESIGN.md unchanged; D145 tabs elsewhere untouched.
- Every commit that changes a served file bumps its cache tag: `app.js?v=markets-20261223a`, then `b`, `c`…;
  `style.css?v=markets-20261223a`, then `b`…; update the pins in `test_loaders_web.js` (app.js) and
  `test_header_web.js` (style.css).
- New class names grepped first across every stylesheet and every `static/**/*.js` (D144 lesson). Checked 23 Dec:
  `recs-wide`, `recs-fams`, `recs-fam`, `recs-mkts`, `recs-mkt`, `recs-explain`, `recs-bar`, `recs-rows` are free
  (`recs-market` exists and is kept).
- A start commit and a done commit per task: `Start new-markets-display task N: …` / `Done new-markets-display task
  N: … (<tests>, D161)`; the progress table and the tracker line (D161 entry, referring back to D158) in the done
  commit. The task 2 start commit is the checkpoint before the visual change.
- Tests per task: every `Scripts/tests/*.js` with `/usr/local/bin/node` (loop prints `all-ok` only when all pass;
  31 files today, 32 after task 1), the Python suite once per task
  (`.venv/bin/python -m pytest Scripts/tests -q`), and test and commit in separate calls (memory, 13 and 16 Dec).
- 8100 only while showing the owner; stopped afterwards.

## Review Focus

1. A wide block whose family has no markets on this match (no card lines at all; `spreads` empty after ±0.5 left):
   the family pill is not drawn; a family left with one market shows no tray. (Task 2 test.)
2. `view.open` naming a market that is not in the block (a stale open from another match, or a key the frontend does
   not know): the open family's first market shows, never an empty section. (Task 2 test.)
3. A market key not in the name map (a future backend market): it is left out of the wide Explore, so no raw key
   shows; Most likely's label falls back to `marketLabel` as today. (Task 1 and 2 tests.)
4. A handicap where a home line has no away partner, or a total with only one side at a line: the line still shows
   its one option as a single row, no `undefined`. (Task 1 test.)
5. Switching family then back returns to the market last open in that family; the line asked for in a market is kept
   per market, as today. (Task 2 test.)

## Progress

| Task | Status | Start | Done | Tests |
|---|---|---|---|---|
| 1. Names, families, lines and notes | Done | 76cfbe0 | (this commit) | 32 JS files pass; Python 4,009 passed, 5 skipped |
| 2. The wide Explore | Done | 7423059 | (this commit) | 32 JS files pass; Python 4,009 passed, 5 skipped |
| 3. The preview and the screenshots | Done | 412684c | (this commit) | 32 JS files pass; Python 4,009 passed, 5 skipped; golden no changes across 54 fixtures; 13 real-data screenshots on 8100 |

---

### Task 1: Names, families, lines and notes

Pure helpers only; nothing on screen changes except Most likely and the slip naming a new market properly.

**Files:**
- Modify: `Scripts/web_app/static/app.js` (pure block, lines ~99–240: `RECS_MARKETS`, `RECS_UNITS`,
  `recsStepperPairs`; new helpers next to them); `_recsStep` (~3734) returns when the market has no line pairs.
- Create: `Scripts/tests/test_new_markets_display_web.js` (loads the pure block as `test_recommendations_web.js` does).
- Modify: `Scripts/web_app/static/index.html` (app.js tag), `Scripts/tests/test_loaders_web.js` (pin).

**Interfaces:**
- Produces:
  - `RECS_MARKETS` gains short names for the slip and Most likely labels (my call; the heading is separate):
    `double_chance 'Double chance'`, `home_goals`/`away_goals 'Team goals'`, `h1_goals 'First-half goals'`,
    `h2_goals 'Second-half goals'`, `h1_moneyline 'First-half result'`, `h2_moneyline 'Second-half result'`,
    `home_corners`/`away_corners 'Team corners'`, `corners_spreads 'Corners handicap'`, `cards 'Cards'`,
    `cards_spreads 'Cards handicap'`, `home_cards`/`away_cards 'Team cards'`.
  - `RECS_UNITS` gains `cards ' cards'`, the team and half goals `' goals'`, team corners `' corners'`, team cards
    `' cards'`. Handicaps take no unit (their line text is the home option's label).
  - `RECS_HANDICAPS = new Set(['spreads', 'corners_spreads', 'cards_spreads'])`; `recsStepperPairs` pairs each of
    them by the home side's line (today only `spreads`). Narrow output unchanged.
  - `recsMarketHeading(market: string, home: string, away: string) -> string`: 7.5.1's headings
    ("Everton's goals", "Goals in the first half", "Cards handicap"); today's five keep `RECS_MARKETS`' names.
  - `RECS_FAMILIES`: `[{id, name, markets: [[key, choice]]}]` with ids `result, goals, btts, handicap, corners, cards`,
    names "Result", "Goals", "Both teams to score", "Handicap", "Corners", "Cards", and choices per the spec
    (`'{home}'`/`'{away}'` placeholders for team markets).
  - `recsFamilies(block, home: string, away: string) -> [{id, name, markets: [{key, choice}]}]`: only markets present
    in `block.markets` with options (today's five also when empty, as the block lists them), in `RECS_FAMILIES`
    order; families with none dropped; placeholders filled with the team names.
  - `recsExplainNote(marketKey: string, homeOption, home: string, away: string) -> string`: the spec's sentences;
    `''` for markets with no note. `homeOption` is the home side of the line shown (null for totals).

- [ ] **Step 1: Write the failing tests** in `test_new_markets_display_web.js`, using the real sample block
  (`docs/superpowers/specs/2026-12-17-new-markets-sample-block.json`, Everton v Chelsea) and the cards sample
  (`…-sample-cards.json`, Fulham v Brentford):

```js
assert.equal(h.recsMarketHeading('home_goals', 'Everton', 'Chelsea'), "Everton's goals");
assert.equal(h.recsMarketHeading('h1_moneyline', 'Everton', 'Chelsea'), 'First-half result');
assert.equal(h.recsMarketHeading('goals', 'Everton', 'Chelsea'), 'Goals');
const fams = h.recsFamilies(wide, 'Everton', 'Chelsea');
assert.deepEqual(fams.map(f => f.id), ['result', 'goals', 'btts', 'handicap', 'corners', 'cards']);
assert.deepEqual(fams[1].markets.map(m => m.choice), ['Match', 'Everton', 'Chelsea', 'First half', 'Second half']);
assert.deepEqual(fams[5].markets.map(m => m.key), ['cards']);           // 17 Oct: total cards only
assert.equal(h.recsFamilies({ markets: [{ market: 'future_key', options: [o] }] }, 'A', 'B').length, 0);
const cs = h.recsStepperPairs(cornersSpreads);                        // pairs by home line
assert.deepEqual(cs.map(p => p.text), ['Everton −1.5 corners', 'Everton +0.5 corners', 'Everton +1.5 corners']);
assert.equal(h.recsStepperPairs({ market: 'cards_spreads', options: [homeOnly] })[0].options.length, 1);
assert.equal(h.recsExplainNote('cards_spreads', { line: -0.5 }, 'Fulham', 'Brentford'),
  'Fulham −0.5 wins if Fulham get more cards than Brentford. Brentford +0.5 wins if Brentford get as many cards as Fulham or more. A yellow card counts 1 and a red 2, at most 3 a player. Most bookmakers count the same way; check yours.');
assert.equal(h.recsExplainNote('corners_spreads', { line: -1.5 }, 'Everton', 'Chelsea'),
  'Everton −1.5 wins if Everton get at least 2 more corners than Chelsea. Chelsea +1.5 wins if Everton get no more than 1 more corner than Chelsea.');
assert.equal(h.recsExplainNote('corners_spreads', { line: 1.5 }, 'Everton', 'Chelsea'),
  'Everton +1.5 wins if Chelsea get no more than 1 more corner than Everton. Chelsea −1.5 wins if Chelsea get at least 2 more corners than Everton.');
assert.equal(h.recsExplainNote('home_corners', null, 'Everton', 'Chelsea'), "Only Everton's corners count.");
assert.equal(h.recsExplainNote('goals', null, 'Everton', 'Chelsea'), '');
assert.equal(h.recsMarketName('double_chance'), 'Double chance');
```

  Also: `renderRecommendations` and `renderMarketExplorer` of `test_recommendations_web.js`'s narrow fixture equal a
  saved copy taken from `main` before this task (write the copy as a constant in the new test file in this step).

- [ ] **Step 2: Run** `/usr/local/bin/node Scripts/tests/test_new_markets_display_web.js`. Expected: FAIL on
  `recsMarketHeading is not defined` (the narrow-equality check passes already).
- [ ] **Step 3: Implement** the Interfaces above. Both handicaps grade as goals do: a side with line L wins when its
  count + L > the other's (`bet_tracker_rules.py`, cards and corners in place of goals). One sentence per side, home
  side first; n = |L| − 0.5. Minus side: "{team} −L wins if {team} get more {unit} than {opp}." (n = 0), else "… get
  at least n+1 more {unit} than {opp}." Plus side: "{team} +L wins if {team} get as many {unit} as {opp} or more."
  (n = 0), else "{team} +L wins if {opp} get no more than n more {unit-singular when n = 1} than {team}." Cards notes
  end with the count sentence. `_recsStep` returns when
  `recsStepperPairs(market)` is empty (double chance and the half results have no lines).
- [ ] **Step 4: Run** the new test, then the whole JS loop and the Python suite. Expected: `all-ok` (32 files);
  Python passed, same skips as before.
- [ ] **Step 5: Commit** app.js, index.html (`app.js?v=markets-20261223a`), the two test files, the plan row; message
  `Done new-markets-display task 1: market names, families, handicap lines and plain notes for the 19 markets (32 JS
  files, D161)`, with the D161 tracker entry.

### Task 2: The wide Explore

**Files:**
- Modify: `Scripts/web_app/static/app.js`: new `renderWideExplorer(f, view)` in the pure block, called from the top
  of `renderMarketExplorer` when `block.options_list === 'wide.v1'`; the match page's click handler (~3671) and
  `_paintRecommendations` focus keys (~3720); `_recsView` gains `fam: null, famOpen: {}`.
- Modify: `Scripts/web_app/static/style.css` (new rules under `.recs-wide`, next to the Explore rules ~1390).
- Modify: `Scripts/web_app/static/index.html` (both tags), `test_loaders_web.js`, `test_header_web.js`,
  `test_new_markets_display_web.js`.

**Interfaces:**
- Consumes: Task 1's `recsFamilies`, `recsMarketHeading`, `recsExplainNote`, `RECS_HANDICAPS`,
  `recsStepperPairs`, `recsLineIndex`, `recsAddButton`, `recsChance`, `recsPrice`, `chanceText`.
- Produces: `renderWideExplorer(f, view: {open, fam, famOpen, line, added}) -> string`. Markup contract (tests and
  CSS rely on it): section `recs-section recs-explore recs-wide`; family pills `button.recs-fam[data-recs-fam=id]`
  with `aria-pressed`; tray `div.recs-mkts` holding `button.recs-mkt[data-recs-tab=key]`; the heading `h3.recs-h`
  ("Everton's goals"); the summary `p.recs-summary`; note `p.recs-explain`; today's stepper markup
  (`data-recs-step`, `data-recs-swipe`); options in `div.recs-grid` (two options) or `div.recs-grid.recs-rows`
  (three); each tile today's `recs-tile` with a `span.recs-bar > i` whose `style="width:N%"` is the rounded chance;
  Add is today's `recsAddButton` with ref `opt:<market>:<index>`.

- [ ] **Step 1: Start commit** (the checkpoint): plan row "In progress", message `Start new-markets-display task 2:
  the wide Explore (checkpoint before the visual change)`.
- [ ] **Step 2: Write the failing tests** (in the same new test file), on the real sample block:

```js
const page = h.renderMarketExplorer(fx, { open: null, line: {} });
assert.match(page, /class="recs-section recs-explore recs-wide"/);
assert.equal(count(page, 'data-recs-fam='), 6);
assert.match(page, /data-recs-fam="result"[^>]*aria-pressed="true"/);           // first family open by default
assert.equal(count(page, 'data-recs-tab='), 4);                                   // Full time, Double chance, First half, Second half
assert.match(text(h.renderMarketExplorer(fx, { open: 'double_chance', line: {} })), /More likely: Chelsea or draw, 68% chance\./);
assert.doesNotMatch(h.renderMarketExplorer(fx, { open: 'double_chance', line: {} }), /Spix's pick|Spix leans/);
assert.match(text(h.renderMarketExplorer(fx, { open: 'goals', line: {} })), /Spix's pick here: Under 3\.5 goals, 66% chance\./);
assert.match(h.renderMarketExplorer(fx, { open: 'double_chance', line: {} }), /class="recs-grid recs-rows"/);
assert.match(text(h.renderMarketExplorer(fx, { open: 'corners_spreads', line: {} })), /Corners handicap .* Everton −1\.5 corners Line 1 of 3/   // the suggestion, Chelsea +1.5, pairs with Everton −1.5);
assert.match(h.renderMarketExplorer(fx, { open: 'home_corners', line: {} }), /<p class="recs-explain">Only Everton's corners count\.<\/p>/);
assert.match(h.renderMarketExplorer(fx, { open: 'cards', line: {} }), /data-recs-fam="cards"[^>]*aria-pressed="true"/);
assert.equal(count(h.renderMarketExplorer(fx, { open: 'btts', line: {} }), 'data-recs-tab='), 0);    // one market: no tray
assert.match(h.renderMarketExplorer(fx, { open: 'nope', line: {} }), /data-recs-fam="result"[^>]*aria-pressed="true"/);
assert.match(h.renderMarketExplorer(fx, { fam: 'goals', famOpen: { goals: 'h2_goals' }, open: 'h2_goals', line: {} }), /Goals in the second half/);
assert.match(h.renderMarketExplorer(fx, { open: 'goals', line: {} }), /<span class="recs-bar"[^>]*><i style="width:\s*66%"/);
// the narrow block is untouched
assert.equal(h.renderMarketExplorer(narrowFixture, { open: 'goals' }), SAVED_NARROW_GOALS);
```

  Plus a cards-handicap case built from the cards sample spliced into a copy of the wide block (Fulham v Brentford
  names): the note matches Task 1's cards sentence and the line reads "Fulham +0.5 cards" when that is the
  suggested line.
- [ ] **Step 3: Run** the new test. Expected: FAIL on the `recs-wide` match.
- [ ] **Step 4: Implement** `renderWideExplorer` to the contract. The open family is `view.fam` when it has markets,
  else the family of `view.open`, else the first; the open market is `view.open` when it belongs to the open
  family, else `view.famOpen[fam]`, else the family's first. Wording by `spix_leans`: true → "Spix's pick here: …"
  and mark "Spix's pick"; false → "More likely: …" and mark "More likely"; no suggestion → "Nothing stands out here.
  Every option can still be added." Then the handler: a `data-recs-fam` click sets `view.fam` and
  `view.open = view.famOpen[fam] || null`; a `data-recs-tab` click also writes `view.famOpen[view.fam] = key`;
  `'recsFam'` joins the focus keys. CSS under `.recs-wide` with today's tokens (both themes): family pills 44 px,
  radius 999, solid accent when on; tray radius 24 on `--surface2` with 40 px pills, the open one on `--surface`
  with a 1 px `--border` ring; text `--text2`, open and hover `--text`; heading 19 px/800 with 28 px above and 6 px
  under the summary; note radius 12; stepper − / + round 44 px; tiles radius 16, 10 px gap, `.recs-rows` one column
  with label left and price + Add right; `.recs-bar` 4 px pill, accent fill; Add pill radius 999. Spacing 16 / 12 /
  28 / 6 / 20 / 16 / 10 as the spec lists.
- [ ] **Step 5: Run** the new test, the JS loop and Python. Expected: `all-ok`; Python unchanged.
- [ ] **Step 6: Commit** app.js, style.css, index.html (`app.js?v=markets-20261223b`, `style.css?v=markets-20261223a`),
  the tests, the plan row; `Done new-markets-display task 2: Explore the match draws the wide list as families then
  markets, rounded, with notes and chance bars (32 JS files, D161)`.

### Task 3: The preview and the screenshots

**Files:**
- Create: `Scripts/web_app/static/preview/new-markets-card.json` (copied unchanged from the backend's
  `docs/superpowers/specs/2026-12-17-new-markets-sample-card.json` once it is on `main`; until then this task waits).
- Modify: `app.js` (`PREVIEW_CARDS.markets`, `renderPreviewNote(f, mode)`, `_previewFixture` passes the mode on the
  fixture as `previewMode`), `index.html`, `test_preview_match_web.js`, `test_loaders_web.js`.

**Interfaces:**
- Consumes: Task 2's wide Explore (the card's block carries `options_list: "wide.v1"`).
- Produces: `PREVIEW_NOTES = { evidence: {played: '8 Nov', shows: 'the pick evidence'}, priced: {played: '8 Nov',
  shows: 'the pick evidence'}, markets: {played: '17 Oct', shows: 'the wider list of markets'} }`;
  `renderPreviewNote(f, mode = 'evidence') -> string`.

- [ ] **Step 1: Start commit**, plan row "In progress".
- [ ] **Step 2: Write the failing tests** in `test_preview_match_web.js`:

```js
assert.equal(h.previewMode('?preview=markets', null), 'markets');
assert.equal(h.previewMode('', 'markets'), 'markets');
assert.equal(text(h.renderPreviewNote({ home: 'Everton', away: 'Chelsea' }, 'markets')),
  'Preview. Everton v Chelsea was played on 17 Oct. It is shown here as a sample match so the wider list of markets can be seen while no club matches are on. It is not a real fixture today.');
assert.equal(text(h.renderPreviewNote({ home: 'Brighton', away: 'Brentford' })), /* today's 8 Nov sentence, unchanged */);
const card = JSON.parse(fs.readFileSync(path.join(__dirname, '../web_app/static/preview/new-markets-card.json'), 'utf8'));
assert.equal(card.recommendations.options_list, 'wide.v1');
assert.equal(card.fixture.home_team, 'Everton');
assert.equal(card.recommendations.markets.length, 16);
```

- [ ] **Step 3: Run.** Expected: FAIL on `previewMode('?preview=markets')` returning null.
- [ ] **Step 4: Implement** the Interfaces; copy the card byte-for-byte (`cmp` against the spec file). If the backend
  card cannot be had, assemble it from the golden Everton v Chelsea card and the sample block, and say so in the
  tracker line (the spec's fallback).
- [ ] **Step 5: Run** the JS loop and Python. Expected: `all-ok`; Python unchanged. Also the golden check from the
  main folder's rule (switches written out inline): "no changes across 54 fixtures".
- [ ] **Step 6: Screenshots:** start 8100 from this folder, open `/app?preview=markets`, the Everton v Chelsea
  match page; capture phone (390 px) and desktop, Chalk and Floodlit, for Result (rows), Goals (stepper), Corners
  handicap (note), Cards; plus an ordinary match page without the preview to show nothing else moved. Stop 8100.
- [ ] **Step 7: Commit** app.js, index.html (`app.js?v=markets-20261223c`), the card, tests, plan row; `Done
  new-markets-display task 3: ?preview=markets shows the wide Explore on the real Everton v Chelsea card (32 JS
  files, D161)`. Send the orchestrator the hash, suite, golden and JS results and the screenshots.
