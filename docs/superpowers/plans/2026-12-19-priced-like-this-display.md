# Priced like this display Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The match page draws `pick-evidence.v2` (Priced like this) as the owner approved it, while a v1 card (the
live switch `on`) stays exactly as it is.

**Architecture:** New pure helpers in `app.js`'s pure-render block read v2 per pick, build the sentence from the rows'
states, draw the rows and the sheet. `renderRecsPickNote` and `renderEvidenceSheet` pick the v1 or v2 path by
`block.evidence.version`; the v1 functions are not edited. A link-only `?preview=priced` sample (like D84's) shows a
real v2 card written by backend's production code.

**Tech Stack:** plain JS (no build), CSS, Node assert tests run with `/usr/local/bin/node`.

**Spec:** `docs/superpowers/specs/2026-12-19-priced-like-this-display-design.md` (D160); payload in
`docs/superpowers/specs/2026-12-16-spix-picks-design.md` section 5.6 (D156); words in
`docs/superpowers/specs/2026-12-17-plain-wording-design.md` (D157).

## Global Constraints

- Frontend only: `Scripts/web_app/static/{app.js,style.css,index.html}`, `static/preview/`, tests. No payload change.
- v1 untouched: `recsPickEvidence`, `recsEvidenceRow`, today's sheet body and their output stay byte-for-byte.
- Words exactly as the spec lists them; public copy rules (no promises, no tipster words).
- Every commit that changes a served file bumps its cache tag (`app.js?v=priced-20261219a`, then `b`, `c`;
  `style.css?v=priced-20261219a`, then `b`); update the pins in `test_loaders_web.js` (app.js) and
  `test_header_web.js` (style.css).
- New class names grepped first across every stylesheet and `app.js`/`*.js` (memory: Fixtures tab clash, 3 Dec).
- A start commit and a done commit per task; names `Start priced-display task N: …` / `Done priced-display task N:
  … (<tests>, D160)`; plan table and tracker line in the done commit.
- Whole JS suite: `scratchpad/plain/jsall.sh` is gone; run every `Scripts/tests/*_web.js` with `/usr/local/bin/node`
  (a loop that prints `all-ok` only when all pass), and the Python suite once per task.

## Review Focus

1. A v2 group that does not add up (`won > of`, `of` 0, `matches.length !== of`, `expected` not a number): that pick
   shows the "not enough past matches" note, never a broken row. (Task 1 test.)
2. `detail` or `means` null (new markets) or "": the line is hidden, the sheet's tally ends after "out of 12". (Tasks
   1 and 2 tests.)
3. A pick's own `evidence.since` (new markets) wins over the card's; a corners pick starts no earlier than 9 Oct 2026.
   (Task 2 test.)
4. A card whose `competition` is missing: rows read "Similar league matches", the sheet "League matches since …".
   (Tasks 1 and 2 tests.)
5. A v1 card renders the same HTML after every task (the existing `test_pick_evidence_web.js` and
   `test_preview_match_web.js` pass unchanged, plus an assertion that v1 shows no "How often it came in").

---

## Progress

| Task | Status | Start | Done | Tests |
|---|---|---|---|---|
| 1. The card | Done | cf254d5 | (this commit) | 31 JS files pass; Python 3,943 passed, 5 skipped |
| 2. The sheet | Done | 919344a | (this commit) | 31 JS files pass; Python 3,943 passed, 5 skipped |
| 3. The sample and the screenshots | Done | 11abc85 | (this commit) | 31 JS files pass; Python 3,943 passed, 5 skipped; v1 card, board card and 9 sheets byte-identical to main |

### Task 1: The card reads v2

**Files:**
- Modify: `Scripts/web_app/static/app.js` (pure-render block near `recsPickEvidence`, line ~280; `renderRecsPickNote`
  ~316; `renderRecommendations` ~405; `PLAIN_VERDICTS`)
- Modify: `Scripts/web_app/static/style.css` (after `.recs-ev-bar i`, ~1293), `Scripts/web_app/static/index.html`
  (tags)
- Create: `Scripts/tests/test_priced_evidence_web.js`
- Modify: `Scripts/tests/test_pick_evidence_web.js` (one `plainVerdict` line), tag pins

**Interfaces:**
- Produces:
  - `PRICED_TAGS = { agrees: 'Backs it', in_line: 'As priced', leans_against: 'Against it' }`
  - `recsPricedEvidence(block, item) -> { verdict: string, detail: string, since: string|null, rows: Row[] } | null`,
    null unless `block.evidence.version === 'pick-evidence.v2'` and every group adds up (Review Focus 1).
    `Row` is the group as sent. `since` is `item.evidence.since` when a string, else null.
  - `recsPricedWaiting(block, item) -> boolean`: a v2 card and `recsPricedEvidence` null.
  - `recsPricedName(row, league) -> string`: "<team>'s past matches" / "Similar <league> matches" / "Similar league
    matches".
  - `recsPricedRange(from, to) -> string`: "60–68%", or "70%" when both round the same (uses `chancePercent`).
  - `pricedVerdict(rows, league, fallback) -> string`: the spec's table.
  - Rows are `<button class="recs-ev-row" data-recs-evidence="<i>:<key>">`, so today's click handler opens the sheet.

- [ ] **Step 1: Write the failing test** `Scripts/tests/test_priced_evidence_web.js`, slicing the pure-render block as
  `test_pick_evidence_web.js` does and returning `renderRecommendations, pricedVerdict, recsPricedEvidence,
  recsPricedRange, plainVerdict`. Build a v2 block from Villarreal v Getafe (mockup data): picks Under 11.5 corners
  (no evidence), Under 3.5 goals (groups home in_line 9/12 exp 8.4 range 0.69–0.71, away agrees 11/12 exp 8.6
  0.60–0.77, league agrees 31/40 exp 27.9 0.69–0.71), Villarreal to win. Assert:

```js
const states = (...s) => s.map((state, i) => ({ key: ['home', 'away', 'league'][i], team: i < 2 ? ['Villarreal', 'Getafe'][i] : null, state }));
assert.equal(h.pricedVerdict(states('agrees', 'agrees', 'agrees'), 'LaLiga', 'x'), 'Past matches back this bet.');
assert.equal(h.pricedVerdict(states('leans_against', 'leans_against'), 'LaLiga', 'x'), 'Past matches went against this bet.');
assert.equal(h.pricedVerdict(states('in_line', 'in_line', 'in_line'), 'LaLiga', 'x'), 'Past matches went about as the price said.');
assert.equal(h.pricedVerdict(states('in_line', 'agrees', 'in_line'), 'LaLiga', 'x'), "Getafe's past matches back this bet.");
assert.equal(h.pricedVerdict(states('in_line', 'in_line', 'leans_against'), 'LaLiga', 'x'), 'Similar LaLiga matches went against this bet.');
assert.equal(h.pricedVerdict(states('in_line', 'agrees', 'agrees'), 'LaLiga', 'x'), 'Most past matches back this bet.');
assert.equal(h.pricedVerdict(states('leans_against', 'leans_against', 'agrees'), 'LaLiga', 'x'), 'Most past matches went against this bet.');
assert.equal(h.pricedVerdict(states('agrees', 'leans_against', 'in_line'), 'LaLiga', 'x'), 'Past matches point both ways.');
assert.equal(h.pricedVerdict(states('agrees', 'mystery'), 'LaLiga', 'Backend words.'), 'Backend words.');
assert.equal(h.recsPricedRange(0.69, 0.71), '69–71%');
assert.equal(h.recsPricedRange(0.704, 0.701), '70%');
assert.equal(h.plainVerdict('In line with the price.'), 'Past matches went about as the price said.');
```

  and on `text(renderRecommendations(fixture(v2), { leagueName }))`: contains "How often it came in at this price",
  "Most past matches back this bet.", "Villarreal's past matches As priced 12 matches at 69–71% 9 of 12 price said
  8.4", "Similar LaLiga matches Backs it 40 matches at 69–71% 31 of 40 price said 27.9", the legend's four parts once,
  and for the corners pick "Not enough past matches priced like this yet. Corners prices go back only to 9 Oct."; a
  non-corners pick without rows has the first sentence only. The bar's mark sits at `left:70.0%` for 8.4 of 12.
  Review Focus 1: a copy where one group has `won: 13, of: 12` (and one with `matches.length` 11, one with
  `expected: null`) makes that pick show the note. Review Focus 2: `detail: null` and `detail: ''` show no
  `recs-detail`. Review Focus 4: without `competition` the league row reads "Similar league matches". Review Focus 5:
  the v1 fixture from `test_pick_evidence_web.js` shows no "How often it came in" and no legend.

- [ ] **Step 2: Run it to see it fail**

Run: `/usr/local/bin/node Scripts/tests/test_priced_evidence_web.js`
Expected: FAIL, `h.pricedVerdict is not a function`.

- [ ] **Step 3: Implement** the helpers above beside `recsPickEvidence`; `renderRecsPickNote` returns the v2 note
  (verdict, detail, `.recs-ev` with the new heading and rows) when `recsPricedEvidence` is set, the waiting note when
  `recsPricedWaiting`, else today's v1 path unchanged. `renderRecommendations` adds the legend under the Most likely
  heading when any pick has v2 rows. Add `'In line with the price.': 'Past matches went about as the price said.'` to
  `PLAIN_VERDICTS`. CSS: the tag (`--marker`/`--on-marker`; `--amber-dim`/`--amber`; quiet `--text3` for As priced),
  "price said" small `--text3` under the count, the bar's mark (2px, `--text`, the v2 bar without `overflow: hidden`),
  the legend, the waiting note (`--text3`, 14px). Bump the tags.

- [ ] **Step 4: Run it and the whole JS suite**

Run: the new test, then every `Scripts/tests/*_web.js`.
Expected: new test PASS; all files pass (`test_pick_evidence_web.js` and `test_preview_match_web.js` unchanged).

- [ ] **Step 5: Python suite, screenshots** of a v2 card at 1440 light and dark and 390, using a local fixture page
  (or the task 3 sample once it exists), no sideways scroll.

- [ ] **Step 6: Commit** `Done priced-display task 1: the match page draws Priced like this rows and sentences (<N> JS
  files, D160)`, with the plan row and the tracker line.

### Task 2: The sheet reads v2

**Files:**
- Modify: `Scripts/web_app/static/app.js` (`renderEvidenceSheet` ~330: a v2 branch at its top), `style.css` if the
  footer needs a rule, `index.html` (tag)
- Modify: `Scripts/tests/test_priced_evidence_web.js`, tag pins

**Interfaces:**
- Consumes: `recsPricedEvidence`, `recsPricedName`, `recsPricedRange` (task 1).
- Produces: `pricedSinceText(block, item) -> string`: "since August 2024" from `item.evidence.since` or
  `block.evidence.since` (1st of a month: month and year); for a corners pick the later of that and 2026-10-09,
  shown with the day ("since 9 Oct 2026"); '' when no valid date. `renderEvidenceSheet(f, ref, options)` keeps its
  signature and returns the v2 sheet for a v2 card.

- [ ] **Step 1: Failing test.** On the Villarreal block, `renderEvidenceSheet(f, '1:home', { leagueName })` text
  contains, in order: "Evidence for Under 3.5 goals", "Villarreal's past matches at this price", "Villarreal's league
  matches since August 2024 where this bet was priced closest to this match's chance of 70%. In these matches it was
  priced at 69–71%.", "This bet came in 9 times out of 12: the match had 3 or fewer goals. The price said about 8.4.",
  "That is about what the price said."; the table header "Date Match Chance Goals Under 3.5?"; a home row "v Celta …
  71% 3 Yes"; the footer "12 matches said 8.4 9 came in". `'1:league'` reads "LaLiga matches since August 2024 …" and
  "That is more than the price said, by more than luck explains for 40 matches."; a `leans_against` row reads "That
  is fewer than the price said, by more than luck explains for …". A result pick shows "W 2–1" from the team's side
  and the "Scores are from Villarreal's side" line. Review Focus 2: `means: null` ends the tally at "out of 12. The
  price said about 8.4." Review Focus 3: `item.evidence.since: '2026-01-01'` gives "since January 2026"; a corners
  pick with card since 2024-08-01 gives "since 9 Oct 2026". Review Focus 4: no competition gives "League matches since
  …". A market outside the five (`market: 'cards'`) has no number column and no "Scores are from" line. The v1 sheet
  test in `test_pick_evidence_web.js` passes unchanged.

- [ ] **Step 2: Run it to see it fail.** Expected: FAIL on "at this price".

- [ ] **Step 3: Implement** the v2 branch and `pricedSinceText`; reuse the v1 sheet's markup classes
  (`recs-sheet-top`, `recs-sheet-table`, `recs-sheet-yn`, the date and short "Came in?" header) so phone layout carries
  over. Bump the app.js tag.

- [ ] **Step 4: Run it and the whole JS suite.** Expected: all pass.

- [ ] **Step 5: Python suite; screenshots** of the sheet at 1440 and 390.

- [ ] **Step 6: Commit** `Done priced-display task 2: a Priced like this row opens its matches with their chances
  (<N> JS files, D160)`.

### Task 3: The sample (`?preview=priced`) and the screenshots

**Files:**
- Create: `Scripts/web_app/static/preview/pick-evidence-priced-card.json` (copied from backend's file; read it first)
- Modify: `Scripts/web_app/static/app.js` (`previewMode`, `_previewOn`, `_previewFixture`), `index.html` (tag)
- Modify: `Scripts/tests/test_preview_match_web.js`, tag pins

**Interfaces:**
- Produces: `previewMode(search, stored) -> 'evidence' | 'priced' | null` (query wins, then session; `off` clears);
  `_previewFixture` fetches `pick-evidence-card.json` for `evidence` and `pick-evidence-priced-card.json` for
  `priced`, cached per mode.

- [ ] **Step 1: Failing test** in `test_preview_match_web.js`: `previewMode('?preview=priced', null) === 'priced'`,
  `previewMode('', 'priced') === 'priced'`, `previewMode('?preview=evidence', 'priced') === 'evidence'`,
  `previewMode('?preview=off', 'priced') === null`; the saved priced card renders "How often it came in at this price"
  through `renderRecommendations` and its block's `evidence.version` is `pick-evidence.v2`.

- [ ] **Step 2: Run it to see it fail.** Expected: FAIL, `null !== 'priced'`.

- [ ] **Step 3: Implement**, copy the JSON (backend writes it with `SPIX_PICK_EVIDENCE=priced` through
  `priced_groups.build_v2`), bump the app.js tag.

- [ ] **Step 4: Whole JS suite and Python suite.** Expected: all pass.

- [ ] **Step 5: Screenshots for the orchestrator and the owner** on port 8100: `/app?preview=priced` (match page,
  an opened i, a sheet) and `/app?preview=evidence` (today's live look, unchanged), each at 1440 light and dark and
  390; no sideways scroll. Stop 8100 afterwards.

- [ ] **Step 6: Commit** `Done priced-display task 3: ?preview=priced shows a real Priced like this card before the
  switch (<N> JS files, D160)`.
