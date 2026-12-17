# Plain Wording Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Chances read "64% chance" (with an "i" on the match page cards), and today's past-match verdicts and rows
read in plain words, across the app (D157).

**Architecture:** Three small pure helpers in `app.js`'s pure-render block (`chanceText`, `recsChance`,
`plainVerdict`) replace the fraction and translate the backend's verdict sentences at render time. `fixtures-tab.js`
loads after `app.js` and uses the same helpers. The backend, the payloads and every number stay as they are.

**Tech Stack:** plain JS and CSS in `Scripts/web_app/static`; JS tests in `Scripts/tests/test_*_web.js`, run with
`/usr/local/bin/node`.

**Spec:** `docs/superpowers/specs/2026-12-17-plain-wording-design.md` (owner approved 17 Dec).

## Progress

| Task | Status | Start | Done | Tests |
|---|---|---|---|---|
| 1. Chances as "64% chance" | Done | 02b6063 | 0d2683f | 28 JS files pass |
| 2. The "i" on the match page cards | Done | 4272f57 | 2285e81 | 28 JS files pass |
| 3. Plain verdicts and row names | Done | f71cf5d | 32d522f | 28 JS files; suite 3,842 passed |
| 4. The home page | Done | c423010 | (this commit) | 28 JS files; suite 3,842 passed |

## Global Constraints

- Display only: no number, pick, payload, backend or `.env` change.
- Public copy rules: no win promises, no tipster words, "statistical models" not "AI".
- The home page changes too (Task 4): the owner approved it from the mockup's section 4 on 17 Dec, with the record
  line in counts (option B). `chanceWords()` is removed in Task 4, once nothing calls it.
- `landing-preview/` (the old landing staging copy, not served by the website) is left as it is.
- Every commit that changes a served file bumps its cache tag. This build's tags: `app.js?v=plain-20261217a`,
  `style.css?v=plain-20261217a`, `fixtures-tab.js?v=plain-20261217a` (then `…b`, `…c` per later commit).
- Each task has a start commit ("Start plain-wording task N: …", progress row "In progress") and a done commit
  ("Done plain-wording task N: … (<tests>, D157)", progress row "Done", tracker line).
- Test runs: every `Scripts/tests/test_*_web.js` with `/usr/local/bin/node`; chains use `set -euo pipefail`.
- Screenshots with real data (local site on 8100, `?preview=evidence`, desktop 1440 and phone 390, light and dark)
  before each done commit; port 8100 stopped afterwards.

## Review Focus

1. A chance of 0.004 or 0.999 must read "1% chance" / "99% chance", as `chancePercent` clamps; Task 1 tests both.
2. A verdict sentence the map doesn't know (a future backend sentence, or a v2 sentence reaching v1 code) must show
   unchanged, never blank; Task 3 tests "In line with the price." passes through.
3. Two "i" buttons on one page must open only their own text (ids unique per card); Task 2 tests two cards.
4. A Value pick that is a long shot must read "A long shot: 17% chance", and say "long shot" once; Task 1 tests it.
5. The Fixtures tab must show a pick's chance once ("64% chance · verdict"), not "64% chance · 64%"; Task 1 tests it.
6. A week's record with no `expected_wins` must still read sensibly (from `said × picks`); Task 4 tests it.

---

### Task 1: Chances as "64% chance"

**Files:**
- Modify: `Scripts/web_app/static/app.js` (helpers near `chancePercent` at line 120; `recsWords` at 125; uses at
  392, 414, 442, 464, 588, 649, 784, 1697)
- Modify: `Scripts/web_app/static/fixtures-tab.js:312,328,333`
- Modify: `Scripts/web_app/static/index.html` (slip at line 339–342; cache tags at 447–448)
- Test: `Scripts/tests/test_recommendations_web.js`, `test_before_kickoff_web.js`, `test_research_assistant_next_web.js`,
  `test_pick_evidence_web.js`, `test_fixtures_panel_web.js`

**Interfaces:**
- Produces: `chanceText(p: number) -> string` ("64% chance"); `recsChance(option: {chance, long_shot?}) -> string`
  ("64% chance", or "A long shot: 17% chance" when `long_shot` is true or, without it, chance < 0.25). `recsWords`
  is removed; `chanceWords` stays for the home page.

- [ ] **Step 1: Write the failing tests** (change today's wording assertions, add the new ones)

```js
// test_recommendations_web.js — export chanceText and recsChance with the helpers
assert.equal(h.chanceText(0.64), '64% chance');
assert.equal(h.chanceText(0.004), '1% chance');
assert.equal(h.chanceText(0.999), '99% chance');
assert.equal(h.recsChance({ chance: 0.17, long_shot: true }), 'A long shot: 17% chance');
assert.equal(h.recsChance({ chance: 0.2 }), 'A long shot: 20% chance');
assert.match(text(page), /Under 11\.5 corners 72% chance/);
assert.match(text(longValue), /A long shot: 16% chance/);
assert.equal(count(text(result).toLowerCase(), 'a long shot'), 1);
assert.doesNotMatch(page, /about \d+ in \d+/);
// test_before_kickoff_web.js
assert.match(words, /Most likely, before kickoff Over 8\.5 corners 72% chance/);
assert.match(words, /Value, before kickoff Over 2\.5 goals 62% chance/);
// test_research_assistant_next_web.js
assert.match(text(corners), /Spix's pick for that match: Over 8\.5 corners, 66% chance, at 1\.36\. Match page/);
// test_fixtures_panel_web.js
assert.match(read, /Under 12\.5 corners 73% chance · Two of the three groups agree\. 1\.30 Add/);
assert.doesNotMatch(read, /73% chance · 73%/);
// index.html: the slip shows one figure
assert.doesNotMatch(html, /id="slipChancePct"/);
```

(Use each test's existing fixture chances; the figures above are those fixtures' rounded values. Fix any figure
that differs by reading the fixture, not by changing the helper. The Fixtures verdict text changes again in Task 3.)

- [ ] **Step 2: Run them to make sure they fail**

Run: `for f in Scripts/tests/test_{recommendations,before_kickoff,research_assistant_next,pick_evidence,fixtures_panel}_web.js; do /usr/local/bin/node "$f" || echo "FAIL $f"; done`
Expected: FAIL on each changed file (`chanceText is not a function` or the old "about … in …" text).

- [ ] **Step 3: Implement**
  - `chanceText` and `recsChance` beside `chancePercent`; delete `recsWords`.
  - Most likely card (line 392): `<p class="recs-chance"><span class="recs-chance-figure">${esc(recsChance(o))}</span></p>`
    (the `.recs-words`/`.recs-pct` pair goes; Task 2 adds the "i" here).
  - Value card (414), Explore option (464), board card (588, the `<b>` holds `recsChance(first)`, no separate
    pct), Best Bets list (649): one figure each, from `recsChance` / `chanceText`.
  - Explore summary (442): `Spix's pick here: ${label}, ${chanceText(chance)}.`
  - Research Assistant (784): `, ${pick.chance < 0.25 ? 'a long shot: ' : ''}${chanceText(pick.chance)}`.
  - Slip: the `<mark id="slipChanceWords">` shows `chancePercent(chance)`; remove `#slipChancePct` from
    `index.html` and its line in `app.js`; the label ("Chance both land") stays.
  - `fixtures-tab.js`: 312 `${chanceText(p.chance)} before kickoff`; 328 the third cell `'chance both teams score'`;
    333 `chanceText(p.chance)` alone before the verdict.
  - Bump `app.js` and `fixtures-tab.js` tags in `index.html` to `plain-20261217a`.

- [ ] **Step 4: Run all JS tests**

Run: `set -euo pipefail; for f in Scripts/tests/test_*_web.js; do /usr/local/bin/node "$f" >/dev/null; done; echo all-ok`
Expected: `all-ok`

- [ ] **Step 5: Screenshots, then commit** (match page, board, slip with two legs, Fixtures tab; 1440 and 390)

```bash
git add Scripts/web_app/static/app.js Scripts/web_app/static/fixtures-tab.js Scripts/web_app/static/index.html \
  Scripts/tests/test_{recommendations,before_kickoff,research_assistant_next,pick_evidence,fixtures_panel}_web.js \
  docs/superpowers/plans/2026-12-17-plain-wording.md docs/rework-tracker.md
git commit -m "Done plain-wording task 1: chances read \"64% chance\" across the app (<n> JS files, D157)"
```

### Task 2: The "i" on the match page cards

**Files:**
- Modify: `Scripts/web_app/static/app.js` (Most likely card ~392, Value card ~414, recs click handler ~3473)
- Modify: `Scripts/web_app/static/style.css` (after `.recs-chance` at line 1244)
- Modify: `Scripts/web_app/static/index.html` (style and app tags)
- Test: `Scripts/tests/test_recommendations_web.js`

**Interfaces:**
- Consumes: `recsChance`, `chancePercent` (Task 1).
- Produces: `recsChanceInfo(option, id: string) -> string`: a `<button type="button" class="recs-info"
  data-recs-info="<id>" aria-expanded="false" aria-controls="<id>" aria-label="What this chance means">i</button>`
  and, after the chance line, `<p class="recs-info-text" id="<id>" hidden>…</p>`. Ids: `recsInfo-ml-<i>`,
  `recsInfo-value-<i>`.

- [ ] **Step 1: Write the failing test**

```js
const ml = h.renderRecommendations(withPicks, {});
assert.match(ml, /data-recs-info="recsInfo-ml-0"[^>]*aria-controls="recsInfo-ml-0"/);
assert.match(ml, /<p class="recs-info-text" id="recsInfo-ml-1" hidden>This is the bookmakers' view, with their margin taken out\. Out of 100 matches like this one, about 66 would go this way\.<\/p>/);
assert.equal(count(ml, 'class="recs-info"'), withPicks.recommendations.most_likely.length + withPicks.recommendations.value.length);
assert.doesNotMatch(h.renderRecsBoardCard(card, '', ''), /recs-info/);
```

(The "66" is that fixture's `Math.round(chance * 100)` clamped as `chancePercent` clamps.)

- [ ] **Step 2: Run it to make sure it fails**

Run: `/usr/local/bin/node Scripts/tests/test_recommendations_web.js`
Expected: FAIL (no `data-recs-info`).

- [ ] **Step 3: Implement**
  - Start commit first: `Start plain-wording task 2: an "i" explains the chance on the match page cards` (the
    checkpoint before the visual change).
  - `recsChanceInfo` in the pure-render block; the Most likely and Value cards put the button after the figure.
  - In the recs click handler, `[data-recs-info]` toggles `hidden` on its target and `aria-expanded` on itself,
    without repainting. A repaint (the 90 s refresh) may close it; that is fine.
  - CSS: `.recs-info` a 24 px round button (44 px hit area through padding), `--border` ring, `--text2` letter,
    `--accent` on hover and when expanded, `:focus-visible` ring; `.recs-info-text` 14 px `--text2` on `--surface2`,
    8 px radius, 10px 12px padding. Both themes come from the tokens.
  - Bump `style.css` and `app.js` tags to `plain-20261217b`.

- [ ] **Step 4: Run all JS tests** (as Task 1 Step 4). Expected: `all-ok`.

- [ ] **Step 5: Screenshots (the "i" closed and open, 1440 and 390, light and dark), then commit**

```bash
git add Scripts/web_app/static/app.js Scripts/web_app/static/style.css Scripts/web_app/static/index.html \
  Scripts/tests/test_recommendations_web.js docs/superpowers/plans/2026-12-17-plain-wording.md docs/rework-tracker.md
git commit -m "Done plain-wording task 2: an \"i\" on the Most likely and Value cards says where the chance comes from (<n> JS files, D157)"
```

### Task 3: Plain verdicts and row names

**Files:**
- Modify: `Scripts/web_app/static/app.js` (`renderRecsPickNote` ~294, `recsEvidenceRow` ~280, `renderEvidenceSheet`
  ~306, `renderRecommendations` ~381, `_paintRecommendations` ~3518)
- Modify: `Scripts/web_app/static/fixtures-tab.js:333`
- Modify: `Scripts/web_app/static/index.html` (tags)
- Test: `Scripts/tests/test_pick_evidence_web.js`, `Scripts/tests/test_fixtures_panel_web.js`

**Interfaces:**
- Produces: `plainVerdict(sentence: string) -> string`, exactly the spec's v1 table:

| In | Out |
|---|---|
| All three groups agree. / Both groups agree. | Past matches back this bet. |
| Two of the three groups agree. | Most past matches back this bet. |
| Only one group clearly agrees. | Some past matches back this bet. |
| The groups are split. | Past matches point both ways. |
| The groups don't settle it. | Past matches don't settle it. |
| anything else | unchanged |

- `renderRecommendations(f, view)` reads `view.leagueName` (a code → name function, default identity), and
  `_paintRecommendations` passes the same function `_openEvidenceSheet` passes today.

- [ ] **Step 1: Write the failing tests**

```js
// test_pick_evidence_web.js — export plainVerdict with the helpers
assert.equal(h.plainVerdict('All three groups agree.'), 'Past matches back this bet.');
assert.equal(h.plainVerdict('Both groups agree.'), 'Past matches back this bet.');
assert.equal(h.plainVerdict('Only one group clearly agrees.'), 'Some past matches back this bet.');
assert.equal(h.plainVerdict("The groups don't settle it."), "Past matches don't settle it.");
assert.equal(h.plainVerdict('In line with the price.'), 'In line with the price.');
const page = h.renderRecommendations(withEvidence, { leagueName: c => (c === 'EPL' ? 'Premier League' : c) });
assert.match(text(page), /Past matches back this bet\. Brentford won 4, drew 1 and lost 7/);
assert.match(text(page), /Brighton's past matches 12 matches, win odds 1\.85–1\.99 10 of 12/);
assert.match(text(page), /Similar Premier League matches 40 matches, closest home and away odds/);
assert.doesNotMatch(page, /groups? (agree|are split)|Brighton's 12\b/);
const sheet = h.renderEvidenceSheet(withEvidence, '0:home', { leagueName: c => c });
assert.match(text(sheet), /Brighton's past matches at similar odds/);
assert.match(text(sheet), /It won 10 times out of 12/);
// test_fixtures_panel_web.js
assert.match(read, /Under 12\.5 corners 73% chance · Most past matches back this bet\. 1\.30 Add/);
```

(Row figures are the existing fixture's; keep its numbers.)

- [ ] **Step 2: Run them to make sure they fail**

Run: `/usr/local/bin/node Scripts/tests/test_pick_evidence_web.js; /usr/local/bin/node Scripts/tests/test_fixtures_panel_web.js`
Expected: FAIL (`plainVerdict is not a function`).

- [ ] **Step 3: Implement**
  - `plainVerdict` in the pure-render block; `renderRecsPickNote` shows `plainVerdict(evidence.verdict)`.
  - `recsEvidenceRow`: name `${team}'s past matches` or `Similar ${leagueName(competition)} matches`; the line
    under it `${of} matches, win odds a–b` or `${of} matches, closest home and away odds`. The heading stays "Past
    matches at similar odds"; the "Won" cap stays.
  - Sheet: title `${team}'s past matches at similar odds` / `Similar ${league} matches at similar odds`; tally
    `It won ${won} times out of ${of}` followed by the row's `means`.
  - `fixtures-tab.js:333`: `plainVerdict(p.verdict || '')`.
  - Bump `app.js` and `fixtures-tab.js` tags to `plain-20261217c`.
  - The v2 wording (spec section 2, second table) is not built here: it waits for the Priced like this display and
    backend's agreement on reading `pick-evidence.v2`.

- [ ] **Step 4: Run all JS tests and the Python suite**

Run: `set -euo pipefail; for f in Scripts/tests/test_*_web.js; do /usr/local/bin/node "$f" >/dev/null; done; echo all-ok; .venv/bin/python -m pytest Scripts/tests -q -p no:cacheprovider | tail -2`
Expected: `all-ok`, then `… passed, … skipped` with no failures.

- [ ] **Step 5: Screenshots (match page with `?preview=evidence`, the sheet, the Fixtures tab read; 1440 and 390,
  light and dark), update the plan's table and the D157 tracker entry, then commit and report**

```bash
git add Scripts/web_app/static/app.js Scripts/web_app/static/fixtures-tab.js Scripts/web_app/static/index.html \
  Scripts/tests/test_pick_evidence_web.js Scripts/tests/test_fixtures_panel_web.js \
  docs/superpowers/plans/2026-12-17-plain-wording.md docs/rework-tracker.md
git commit -m "Done plain-wording task 3: past-match verdicts and rows in plain words (<n> JS files, D157)"
```


### Task 4: The home page

**Files:**
- Modify: `Scripts/web_app/static/index.html:91-133` (the three example cards: text and aria-labels), tags at 449–450
- Modify: `Scripts/web_app/static/home-hero.js:61` (the page passes `chancePercent`), comment at 1–4
- Modify: `Scripts/web_app/static/home-wins.js` (`homeWinsRecord`, `homeWinsCard`, `homeWinsShow`)
- Modify: `Scripts/web_app/static/app.js` (remove `chanceWords`)
- Test: `Scripts/tests/test_home_hero_web.js`, `test_home_wins_web.js`, `test_recommendations_web.js`,
  `test_fixtures_panel_web.js`

**Interfaces:**
- Consumes: `chancePercent` (exists), `chanceText` (Task 1).
- Produces: `homeWinsShow`'s helper object `h` with `percent` only (no `words`); `homeWinsRecord`'s Most likely
  sentence: `made <b>N Most likely picks</b> and expected about E to come in. <b>W did</b>.`

- [ ] **Step 1: Write the failing tests**

```js
// test_home_hero_web.js: the run shows percentages
const steps = hero.homeHeroSteps(chancePercent);
assert.deepEqual(steps.map(s => s.chance), ['92%', '82%', '70%', '58%', '45%', '33%', '70%']);
assert.match(html, /<b data-chance="0\.6116">61%<\/b><span>chance<\/span>/);
assert.match(html, /aria-label="Corners: Over 8\.5 corners, 70% chance, typical price 1\.36"/);
assert.doesNotMatch(html, /about \d+ in \d+/);
// test_home_wins_web.js
assert.match(record, /made <b>353 Most likely picks<\/b> and expected about \d+ to come in\. <b>\d+ did<\/b>\./);
assert.match(value, /<b>\d+%<\/b><span>chance: a long shot<\/span>/);
assert.match(value, /Over 5\.5 goals, a long shot, \d+% chance, typical price/);
assert.match(likely, /<b>\d+%<\/b><span>chance<\/span>/);
// a record without expected_wins: 10 picks said at 0.65 gives 6.5, read "about 6 or 7"
assert.match(record10, /expected about 6 or 7 to come in/);
// test_recommendations_web.js and test_fixtures_panel_web.js: chanceWords is gone
assert.ok(!source.includes('function chanceWords'));
```

(Use each fixture's real figures.)

- [ ] **Step 2: Run them to make sure they fail**

Run: `for f in Scripts/tests/test_home_{hero,wins}_web.js; do /usr/local/bin/node "$f" || echo "FAIL $f"; done`
Expected: FAIL on both.

- [ ] **Step 3: Implement**
  - `index.html`: each card's `<b>` reads its `data-chance` as a percentage (61%, 70%, 51%); aria-labels
    "…, 61% chance, typical price 1.57" (and 70%, 51%).
  - `home-hero.js`: the page's loop gets `chancePercent`.
  - `home-wins.js`: `homeWinsShow` drops `words`; cards show `h.percent(p.chance)`; the aria-label says
    `${longShot ? 'a long shot, ' : ''}${h.percent(p.chance)} chance`; the record line uses `expected_wins`, falling
    back to `said × picks`, through `homeWinsAbout`.
  - `app.js`: delete `chanceWords`; the tests that imported it import `chancePercent` or `chanceText`.
  - Bump `home-hero.js` to `home-20261217a`, `home-wins.js` to `wins-20261217a`, `app.js` to `plain-20261217d`.

- [ ] **Step 4: Run all JS tests and the Python suite** (as Task 3 Step 4). Expected: `all-ok`, suite passes.

- [ ] **Step 5: Screenshots (hero and reel, 1440 and 390, light and dark), then commit and report**

```bash
git add Scripts/web_app/static/index.html Scripts/web_app/static/home-hero.js Scripts/web_app/static/home-wins.js \
  Scripts/web_app/static/app.js Scripts/tests/test_home_{hero,wins}_web.js Scripts/tests/test_recommendations_web.js \
  Scripts/tests/test_fixtures_panel_web.js docs/superpowers/plans/2026-12-17-plain-wording.md docs/rework-tracker.md
git commit -m "Done plain-wording task 4: the home page reads chances as percentages, the record in counts (<n> JS files, D157)"
```

Report to the owner (screenshots, tests, "no migration, no `.env` line, the website restarts with the release")
and tell the orchestrator the branch is ready to merge.
