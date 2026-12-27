// The recommendation layer's match page and board card (design B, tiles; D63), rendered from app.js's pure
// helpers with a synthetic recommendations.v1 block. No browser, network or database.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../web_app/static/app.js'), 'utf8');
const esc = value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const helpersStart = source.indexOf('// ----- Pure render helpers');
const helpersEnd = source.indexOf('// ----- End of pure render helpers -----');
assert.ok(helpersStart >= 0 && helpersEnd > helpersStart);
const h = Function('esc', source.slice(helpersStart, helpersEnd)
  + 'return { chanceText, recsChance, renderRecommendations, renderMarketExplorer, renderRecsBoardCard, recsValueLeg, recsStepperPairs, recommendationsFor };')(esc);
const text = html => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
const count = (haystack, needle) => haystack.split(needle).length - 1;

assert.ok(!source.includes('function chanceWords'), 'no fraction wording is left (D157)');
// A chance is one figure with its name (D157): "64% chance", 1% to 99%; a long shot says so first.
assert.equal(h.chanceText(0.64), '64% chance');
assert.equal(h.chanceText(0.004), '1% chance');
assert.equal(h.chanceText(0.999), '99% chance');
assert.equal(h.recsChance({ chance: 0.17, long_shot: true }), 'A long shot: 17% chance');
assert.equal(h.recsChance({ chance: 0.2 }), 'A long shot: 20% chance');
assert.equal(h.recsChance({ chance: 0.3, long_shot: false }), '30% chance');

const option = (market, side, line, label, chance, price) => ({ market, side, line, label, chance, typical_price: price, long_shot: chance < 0.25 });
const over25 = option('goals', 'over', 2.5, 'Over 2.5 goals', 0.661, 1.46);
const bttsYes = option('btts', 'yes', null, 'Both teams to score', 0.58, 1.6);
const block = {
  version: 'recommendations.v1',
  prices_as_of: '2026-11-03T11:12:58',
  most_likely: [
    { ...option('corners', 'under', 11.5, 'Under 11.5 corners', 0.722, 1.32), why: 'Spix expects about 8.7 corners.' },
    { ...option('spreads', 'away', 1.5, 'Lille +1.5', 0.673, 1.45), why: 'Spix expects Bodo/Glimt about 2.1 goals and Lille about 1.3.' },
    { ...over25, why: 'Spix expects about 3.4 goals.' },
  ],
  value: [{ position: 1, market: 'corners', pick: 'Over 10', chance: 0.484, worth_it_at: 2.1, published_recommendation_id: 9078 }],
  markets: [
    { market: 'moneyline', suggestion: null, options: [
      option('moneyline', 'home', null, 'Bodo/Glimt to win', 0.5, 1.9),
      option('moneyline', 'draw', null, 'Draw', 0.2, 4.5),
      option('moneyline', 'away', null, 'Lille to win', 0.3, 3.1)] },
    { market: 'goals', suggestion: over25, options: [
      option('goals', 'over', 1.5, 'Over 1.5 goals', 0.86, 1.12), option('goals', 'under', 1.5, 'Under 1.5 goals', 0.14, 6.1),
      over25, option('goals', 'under', 2.5, 'Under 2.5 goals', 0.339, 2.8),
      option('goals', 'over', 3.5, 'Over 3.5 goals', 0.44, 2.2), option('goals', 'under', 3.5, 'Under 3.5 goals', 0.56, 1.7)] },
    { market: 'btts', suggestion: bttsYes, options: [bttsYes, option('btts', 'no', null, 'No', 0.42, 2.3)] },
    { market: 'spreads', suggestion: null, options: [
      option('spreads', 'home', -1.5, 'Bodo/Glimt −1.5', 0.327, 2.78), option('spreads', 'away', 1.5, 'Lille +1.5', 0.673, 1.45),
      option('spreads', 'home', -0.5, 'Bodo/Glimt −0.5', 0.5, 1.9), option('spreads', 'away', 0.5, 'Lille +0.5', 0.5, 1.9)] },
    { market: 'corners', suggestion: null, options: [] },
  ],
  score_grid: { home: 2.09, away: 1.29 },
};
const fixture = { id: '77', home: 'Bodo/Glimt', away: 'Lille', time: '22:00', recommendations: block };
const page = h.renderRecommendations(fixture);

// Spix's picks (D163; the data still calls the list most_likely): label, chance in words with the percentage beside it, the typical price, the why, Add.
assert.match(page, /<h2 class="recs-title" id="recsMostLikely">Spix's picks<\/h2>/);
assert.doesNotMatch(page, /Most likely/);
assert.match(page, /Prices as of \d\d:\d\d/);
assert.match(text(page), /Under 11\.5 corners 72% chance/);
assert.doesNotMatch(page, /about \d+ in \d+|recs-pct/);
// The "i" (D157): on each of Spix's picks and each Value card, a button that opens one line on where the chance comes from.
assert.match(page, /<button type="button" class="recs-info" data-recs-info="recsInfo-ml-0" aria-expanded="false" aria-controls="recsInfo-ml-0" aria-label="What this chance means">i<\/button>/);
assert.match(page, /<p class="recs-info-text" id="recsInfo-ml-1" hidden>This is the bookmakers' view, with their margin taken out\. Out of 100 matches like this one, about 67 would go this way\.<\/p>/);
assert.match(page, /id="recsInfo-value-0" hidden>[^<]*about 48 would go this way/);
assert.equal(count(page, 'class="recs-info"'), block.most_likely.length + block.value.length);
assert.equal(new Set(page.match(/id="recsInfo-[a-z]+-\d+"/g)).size, block.most_likely.length + block.value.length, 'one id per card');
assert.doesNotMatch(h.renderRecsBoardCard(fixture, '', ''), /recs-info/, 'no i on the board');
assert.doesNotMatch(h.renderMarketExplorer(fixture, { open: 'goals' }), /recs-info/, 'no i in Explore');
assert.match(page, />1\.32</);
assert.match(page, /Spix expects about 8\.7 corners\./);
assert.ok(count(page, 'data-recs-add=') >= 4, 'every pick has an Add button');

// Value: the unit is added to the pick, the price floor is shown, no bookmaker is named.
assert.match(text(page), /Over 10 corners/);
assert.match(text(page), /Worth it at 2\.10 or better/);
assert.match(text(page), /Exactly 10 corners: you get your stake back\./);
// Only the "i" line (D157, owner) names the bookmakers.
assert.doesNotMatch(page.replace(/<p class="recs-info-text"[^>]*>[^<]*<\/p>/g, ''), /bookmaker/i);
assert.deepEqual(h.recsValueLeg(block.value[0], block),
  { market: 'corners', side: 'over', line: 10, label: 'Over 10 corners', chance: 0.484, worth: 2.1, whole: true });

// Value picks as the engine writes them: "Away", a team name in other case with a hyphen, a missing price floor.
assert.deepEqual(h.recsValueLeg({ market: 'moneyline', pick: 'Away', chance: 0.3, worth_it_at: 3.4 }, block),
  { market: 'moneyline', side: 'away', line: null, label: 'Lille to win', chance: 0.3, worth: 3.4, whole: false });
assert.equal(h.recsValueLeg({ market: 'spreads', pick: 'BODO/GLIMT -1.5', chance: 0.33, worth_it_at: 3.1 }, block).label, 'Bodo/Glimt −1.5');
// Since D65 a value item carries side, line and label; they are used as sent, whatever the pick's wording.
assert.deepEqual(h.recsValueLeg({ market: 'spreads', side: 'away', line: 1.5, label: 'Lille +1.5', pick: 'L +1,5', chance: 0.67, worth_it_at: 1.5 }, block),
  { market: 'spreads', side: 'away', line: 1.5, label: 'Lille +1.5', chance: 0.67, worth: 1.5, whole: false });
assert.deepEqual(h.recsValueLeg({ market: 'corners', side: 'under', line: 10, label: 'Under 10 corners', pick: 'Under 10', chance: 0.62, worth_it_at: 1.65 }, block),
  { market: 'corners', side: 'under', line: 10, label: 'Under 10 corners', chance: 0.62, worth: 1.65, whole: true });
// A handicap naming neither team comes with side null and label = pick: the old matching still applies.
assert.equal(h.recsValueLeg({ market: 'spreads', side: null, line: null, label: 'BODO/GLIMT -1.5', pick: 'BODO/GLIMT -1.5', chance: 0.33, worth_it_at: 3.1 }, block).side, 'home');
const unpricedValue = h.renderRecommendations({ ...fixture, recommendations: { ...block,
  value: [{ position: 1, market: 'spreads', pick: 'Bodo/Glimt -1.5', chance: null, worth_it_at: null }] } });
assert.match(text(unpricedValue), /Bodo\/Glimt −1\.5/);
assert.doesNotMatch(unpricedValue, /0\.00|or better|1 in 200/);
const longValue = h.renderRecommendations({ ...fixture, recommendations: { ...block,
  value: [{ position: 1, market: 'moneyline', pick: 'Home', chance: 0.155, worth_it_at: 6.59 }] } });
assert.match(text(longValue), /A long shot: 16% chance/);

const noValue = h.renderRecommendations({ ...fixture, recommendations: { ...block, value: [] } });
assert.match(noValue, /No value picks on this match today\. The prices are about right\./);

// Explore the match: Result as three tiles, a long shot said once.
const result = h.renderMarketExplorer(fixture, { open: 'moneyline' });
for (const chip of ['Result', 'Goals', 'Both teams to score', 'Handicap', 'Corners']) assert.match(result, new RegExp(`>${chip}<`));
assert.equal(count(result, 'class="recs-tile'), 3);
assert.equal(count(text(result).toLowerCase(), 'a long shot'), 1);
assert.match(text(result), /A long shot: \d+% chance/);
assert.doesNotMatch(text(result), /% chance · \d+%/);
assert.match(result, /Nothing stands out here\. Every option can still be added\./);

// Goals open on the line of the bet listed under Spix's picks, with it marked; the stepper moves along the lines.
const goals = h.renderMarketExplorer(fixture, { open: 'goals' });
assert.match(text(goals), /Spix's pick here: Over 2\.5 goals, 66% chance\./);
assert.match(text(goals), /2\.5 goals Line 2 of 3/);
assert.equal(count(goals, 'recs-pickmark'), 1);
assert.equal(count(goals, 'data-recs-add='), 2);
assert.match(text(h.renderMarketExplorer(fixture, { open: 'goals', line: { goals: 2 } })), /3\.5 goals Line 3 of 3/);
assert.match(h.renderMarketExplorer(fixture, { open: 'goals', line: { goals: 2 } }), /data-recs-step="1"[^>]*disabled/);

// Only a bet listed at the top reads "Spix's pick" (owner, 27 Dec, D164): a market's own suggestion reads
// "More likely", and a listed bet is marked even where the market suggests nothing.
const bttsOpen = h.renderMarketExplorer(fixture, { open: 'btts' });
assert.match(text(bttsOpen), /More likely: Both teams to score, 58% chance\./);
assert.match(bttsOpen, /<span class="recs-pickmark">More likely<\/span>/);
assert.doesNotMatch(bttsOpen, /Spix's pick/);
const spreadsOpen = h.renderMarketExplorer(fixture, { open: 'spreads' });
assert.match(text(spreadsOpen), /Spix's pick here: Lille \+1\.5, 67% chance\./);
assert.equal(count(spreadsOpen, "<span class=\"recs-pickmark\">Spix's pick</span>"), 1);
assert.doesNotMatch(h.renderMarketExplorer({ ...fixture, recommendations: { ...block, most_likely: [] } }, { open: 'goals' }), /Spix's pick/,
  'with no list, nothing in Explore the match reads as a pick');

// Handicap lines pair the home side with the away side's opposite line.
const pairs = h.recsStepperPairs(block.markets[3]);
assert.deepEqual(pairs.map(pair => [pair.text, pair.options.map(o => o.label)]),
  [['Bodo/Glimt −1.5', ['Bodo/Glimt −1.5', 'Lille +1.5']], ['Bodo/Glimt −0.5', ['Bodo/Glimt −0.5', 'Lille +0.5']]]);

// A market nobody prices: "Nothing stands out here" and no Add buttons, whichever chip is open.
const empty = { ...fixture, recommendations: { ...block, most_likely: [], value: [], markets: block.markets.map(m => ({ ...m, suggestion: null, options: [] })), score_grid: null } };
for (const m of block.markets) {
  const html = h.renderMarketExplorer(empty, { open: m.market });
  assert.match(html, /Nothing stands out here\./);
  assert.doesNotMatch(html, /data-recs-add=/);
}
const unpriced = h.renderRecommendations(empty);
assert.match(unpriced, /The bookmakers haven't priced this match yet, so there are no suggestions\. They usually appear a day or two before kick-off\./);
assert.doesNotMatch(unpriced, />Value</);
assert.doesNotMatch(unpriced, /data-recs-add=/);

// D162: a priced match whose list is empty because of Priced like this says why, on the match page and the card; the
// Value section and the explorer stay. Without the key (or with one we do not know) nothing extra is said.
const gapFixture = gap => ({ ...fixture, recommendations: { ...block, most_likely: [], most_likely_gap: gap } });
const GAP_WORDS = {
  not_domestic: ["There are no Spix's picks in the European cups. Each one is checked against past matches at a similar price, and Spix only has those for the domestic leagues. You can still explore every market below.",
    "No Spix's picks in the European cups. You can still explore every market."],
  no_priced_rows: ["No Spix's picks on this match. None of the likely bets has enough past matches at a similar price to check it against. You can still explore every market below.",
    'No pick here: too few past matches at a similar price. You can still explore every market.'],
  unavailable: ["Spix can't check its picks right now, so none are shown. Please look again later. You can still explore every market below.",
    "Spix can't check its picks right now. Please look again later."],
};
for (const [gap, [onPage, onCard]] of Object.entries(GAP_WORDS)) {
  const html = h.renderRecommendations(gapFixture(gap));
  assert.ok(text(html).includes(onPage), gap);
  assert.match(html, />Value</);
  assert.doesNotMatch(html, /recs-strip/);
  const card = text(h.renderRecsBoardCard(gapFixture(gap), '', ''));
  assert.ok(card.includes(onCard), gap);
  assert.match(card, /Explore the match/);
  assert.doesNotMatch(card, /Nothing stands out here/);
}
for (const gap of [undefined, 'something_new', 'constructor']) {
  assert.match(text(h.renderRecsBoardCard(gapFixture(gap), '', '')), /Nothing stands out here\. Every option can still be added\./);
  assert.doesNotMatch(h.renderRecommendations(gapFixture(gap)), /recs-gap|undefined/);
}

// Added state comes from the caller.
const added = h.renderRecommendations(fixture, { added: leg => leg.label === 'Lille +1.5' });
assert.equal(count(added, 'recs-add added'), 1);

// Text from the block is escaped.
const hostile = { ...fixture, recommendations: { ...block, most_likely: [{ ...block.most_likely[0], why: '<script>x</script>' }] } };
assert.doesNotMatch(h.renderRecommendations(hostile), /<script>/);

// The board card: the first of Spix's picks, and the count of suggestions (Spix's picks and value picks, D164).
const board = h.renderRecsBoardCard(fixture, '', '');
assert.match(board, /<span class="recs-label">Spix's pick<\/span>/);
assert.doesNotMatch(board, /Most likely/);
assert.match(text(board), /Under 11\.5 corners 72% chance Odds 1\.32/);
// The odds tile (D125): one line, the word and the price; no price, no tile.
assert.match(board, /<span class="recs-odds"><span class="recs-odds-l">Odds<\/span><span class="recs-fig">1\.32<\/span><\/span>/);
// D165: the match first (each team on its own row, then the kickoff time), Spix's pick in the tinted half under it.
{
  const at = part => { const i = board.indexOf(part); assert.ok(i >= 0, part); return i; };
  assert.ok(at('class="recs-board-match"') < at('class="recs-board-teams"'));
  assert.ok(at('class="recs-board-teams"') < at('class="match-card-time"'));
  assert.ok(at('class="match-card-time"') < at('class="recs-board-bet"'));
  assert.ok(at('class="recs-board-bet"') < at('class="recs-board-pick"'));
  assert.ok(at('class="recs-board-pick"') < at('class="recs-board-row"'));
  assert.equal((board.match(/class="recs-board-team"/g) || []).length, 2);
  assert.match(board, /<p class="recs-board-chance"><b>72%<\/b> chance<\/p>/, 'only the number is bold');
}
const noPriceCard = h.renderRecsBoardCard({ ...fixture, recommendations: { ...block, most_likely: [{ ...block.most_likely[0], typical_price: null }] } }, '', '');
assert.doesNotMatch(noPriceCard, /recs-odds/);
assert.match(text(board), /4 suggestions · 1 value pick/);
assert.match(text(h.renderRecsBoardCard(empty, '', '')), /Not priced yet/);

// D123: once the board's data carries the referee key, the line names the referee (a whistle, then the name, then the
// value picks); null reads TBD; a missing key keeps the count above, so nothing reads TBD before the field exists.
const oliver = h.renderRecsBoardCard({ ...fixture, referee: { name: 'Michael Oliver', key: 'm-oliver' } }, '', '');
assert.doesNotMatch(oliver, /suggestions/);
assert.match(oliver, /<span class="recs-board-count"><span class="recs-ref"><svg class="recs-ref-icon"[^>]*aria-hidden="true">/);
// D130: a named referee with a key links to their Research Area profile.
assert.match(oliver, /<span class="sr-only">Referee <\/span><a class="board-profile-link" href="\/app#research\/referees\/m-oliver" data-research-route="referees\/m-oliver" aria-label="Michael Oliver: Research Area profile"><span class="recs-ref-name">Michael Oliver<\/span><\/a><span class="recs-ref-v">· 1 value pick<\/span>/);
assert.match(text(oliver), /Referee Michael Oliver · 1 value pick View match/);
const noValueCard = { ...fixture, recommendations: { ...block, value: [] } };
assert.match(text(h.renderRecsBoardCard({ ...noValueCard, referee: null }, '', '')), /Referee TBD View match/);
assert.match(h.renderRecsBoardCard({ ...noValueCard, referee: null }, '', ''), /<span class="recs-ref-tbd">TBD<\/span><\/span><\/span>/);
assert.match(text(h.renderRecsBoardCard({ ...fixture, recommendations: { ...block, value: [block.value[0], block.value[0]] }, referee: null }, '', '')), /Referee TBD · 2 value picks/);
assert.match(text(h.renderRecsBoardCard({ ...empty, referee: { name: 'Felix Zwayer', key: 'f' } }, '', '')), /Not priced yet[\s\S]*Referee Felix Zwayer View match/, 'an unpriced match still names its referee');
assert.doesNotMatch(h.renderRecsBoardCard({ ...fixture, referee: { name: '<b>x</b>', key: 'x' } }, '', ''), /<b>x/);

// ?recs=off hides the block, so the page falls back to the old summary for comparison.
assert.equal(h.recommendationsFor({ recommendations: block }, '?recs=off'), null);
assert.equal(h.recommendationsFor({ recommendations: block }, ''), block);
assert.equal(h.recommendationsFor({}, ''), null);
const from = source.indexOf('  _normaliseMatchReadCard(card, leagueId) {');
const to = source.indexOf('\n  _indexFixtures(fixtures)', from);
assert.ok(from >= 0 && to > from);
const normaliser = Function('briefingFigures', 'recommendationsFor', 'window', `return ({${source.slice(from, to)}})`)(
  () => ({ projectedTotal: null, teamGoals: { home: null, away: null }, resultBalance: null }), h.recommendationsFor,
  { location: { search: '?recs=off' } });
Object.assign(normaliser, { _formatMatchReadSelection: () => '', _formatFixtureTime: () => '22:00' });
assert.equal(normaliser._normaliseMatchReadCard({ id: 1, status: 'no_bet', recommendations: block }, 'UCL').recommendations, null);
// D123: the board's referee, kept apart from a missing key.
const withRef = referee => normaliser._normaliseMatchReadCard({ id: 2, status: 'no_bet', fixture: { event_id: '9', referee } }, 'EPL').referee;
assert.deepEqual(withRef({ name: 'Michael Oliver', referee_key: 'm-oliver-9b083744' }), { name: 'Michael Oliver', key: 'm-oliver-9b083744' });
assert.equal(withRef(null), null);
assert.equal(withRef({ name: '' }), null);
assert.equal(normaliser._normaliseMatchReadCard({ id: 3, status: 'no_bet', fixture: { event_id: '10' } }, 'EPL').referee, undefined);

console.log('Recommendation layer page, explorer, board card and ?recs=off checks passed.');

// ----- Task 5: the slip. Joint chances of goal legs from one match, through the score grid. -----
const j = Function('esc', source.slice(helpersStart, helpersEnd) + 'return { jointChance, slipChance };')(esc);
const grid = { home: 1.4, away: 1.1 };
const over25leg = { market: 'goals', side: 'over', line: 2.5 }, over15leg = { market: 'goals', side: 'over', line: 1.5 };
assert.ok(Math.abs(j.jointChance([over25leg], grid) - 0.4562) < 1e-4);
assert.ok(Math.abs(j.jointChance([over25leg, { market: 'btts', side: 'yes', line: null }], grid) - 0.3762) < 1e-4);
assert.ok(Math.abs(j.jointChance([{ market: 'moneyline', side: 'home', line: null }, { market: 'goals', side: 'under', line: 1.5 }], grid) - 0.1149) < 1e-4);
assert.ok(Math.abs(j.jointChance([over15leg, over25leg], grid) - 0.4562) < 1e-4, 'a covered leg counts once');
assert.equal(j.jointChance([over25leg], null), null);
assert.equal(j.jointChance([{ market: 'corners', side: 'over', line: 9.5 }], grid), null, 'corners are not in the goal grid');
// Handicap: side and line are that side's own; Lille +1.5 is the away side not losing by two or more.
assert.ok(Math.abs(j.jointChance([{ market: 'spreads', side: 'away', line: 1.5 }], grid)
  - (1 - j.jointChance([{ market: 'spreads', side: 'home', line: -1.5 }], grid))) < 1e-9);

// The slip itself, on a minimal DOM.
const elements = new Map();
const el = id => {
  if (!elements.has(id)) {
    const classes = new Set(['hidden']);
    elements.set(id, { id, innerHTML: '', textContent: '', value: '', classList: {
      add: c => classes.add(c), remove: c => classes.delete(c), contains: c => classes.has(c),
      toggle: (c, on) => (on ?? !classes.has(c)) ? classes.add(c) : classes.delete(c) } });
  }
  return elements.get(id);
};
const toasts = [];
const slipFrom = source.indexOf('const slip = {');
const slipTo = source.indexOf('\n// ----- Mobile section menu', slipFrom);
assert.ok(slipFrom >= 0 && slipTo > slipFrom);
const makeSlip = () => Function('esc', 'document', 'showToast', 'ui',
  source.slice(helpersStart, helpersEnd) + source.slice(slipFrom, slipTo) + '\nreturn slip;')(
  esc, { getElementById: el, querySelectorAll: () => [] }, message => toasts.push(message), { overlay() {} });
const s = makeSlip();
const goalLeg = (side, line, chance) => ({ market: 'goals', side, line, chance });
const addGoal = (side, line, chance, g = grid, fixtureId = 'A') =>
  s.add(`Match ${fixtureId}`, `${side} ${line} goals`, 1.5, 'Goals', { fixtureId, leg: goalLeg(side, line, chance), grid: g });

assert.equal(addGoal('over', 2.5, 0.46), true);
assert.equal(s.add('Match A', 'Over 9.5 corners', 1.8, 'Corners', { fixtureId: 'A', leg: { market: 'corners', side: 'over', line: 9.5, chance: 0.5 }, grid }), null);
assert.match(el('slipNotice').textContent, /Corners and goals from one match can't be combined yet\./);
s.clear();
assert.equal(addGoal('over', 2.5, 0.46, null), true);
assert.equal(s.add('Match A', 'Both teams to score', 1.7, 'Both teams to score', { fixtureId: 'A', leg: { market: 'btts', side: 'yes', line: null, chance: 0.5 }, grid: null }), null);
assert.match(el('slipNotice').textContent, /Combining bets from one match needs prices for both teams\./);
// A draw with goals means both teams scored, so draw + over 0.5 + BTTS no cannot all happen.
s.clear();
assert.equal(s.add('Match A', 'Draw', 4, 'Result', { fixtureId: 'A', leg: { market: 'moneyline', side: 'draw', line: null, chance: 0.25 }, grid }), true);
assert.equal(s.add('Match A', 'Over 0.5 goals', 1.05, 'Goals', { fixtureId: 'A', leg: goalLeg('over', 0.5, 0.92), grid }), true);
assert.equal(s.add('Match A', 'Both teams to score: No', 1.9, 'Both teams to score', { fixtureId: 'A', leg: { market: 'btts', side: 'no', line: null, chance: 0.5 }, grid }), null);
assert.match(el('slipNotice').textContent, /These can't all win together\./);
assert.equal(s.legs.length, 2, 'a refused leg changes nothing');
s.clear();
assert.equal(addGoal('under', 1.5, 0.29), true);
assert.equal(s.add('Match A', 'Bodo −1.5', 3, 'Handicap', { fixtureId: 'A', leg: { market: 'spreads', side: 'home', line: -1.5, chance: 0.3 }, grid }), null);
assert.match(el('slipNotice').textContent, /These two can't both win\./);

// One leg per market per match: another goals line replaces the first.
s.clear();
addGoal('over', 2.5, 0.46);
addGoal('over', 1.5, 0.71);
assert.deepEqual(s.legs.map(l => l.pick), ['over 1.5 goals']);

// Different matches multiply; one match's goal legs use the grid; the chance is said once.
s.clear();
addGoal('over', 2.5, 0.3);
s.add('Match B', 'Draw', 4, 'Result', { fixtureId: 'B', leg: { market: 'moneyline', side: 'draw', line: null, chance: 0.2 }, grid });
assert.ok(Math.abs(j.slipChance(s.legs) - 0.06) < 1e-9);
assert.equal(el('slipChanceWords').textContent, '6%');
assert.doesNotMatch(fs.readFileSync(path.join(__dirname, '../web_app/static/index.html'), 'utf8'), /slipChancePct/, 'the slip says the chance once');
assert.equal(el('slipChanceLabel').textContent, 'Chance both land');
assert.equal(el('slipOdds').textContent, '6.00', 'one leg per match: the prices multiply');
assert.equal(el('slipFoot').classList.contains('no-total'), false);
s.clear();
addGoal('over', 2.5, 0.46);
s.add('Match A', 'Both teams to score', 1.7, 'Both teams to score', { fixtureId: 'A', leg: { market: 'btts', side: 'yes', line: null, chance: 0.5 }, grid });
assert.ok(Math.abs(j.slipChance(s.legs) - 0.3762) < 1e-4);
assert.equal(el('slipOdds').textContent, '--', 'no total price for legs from one match (D63)');
assert.equal(el('slipFoot').classList.contains('no-total'), true, 'the stake area hides when there is no total price');
assert.match(el('slipCheck').textContent, /Check the price in your bookmaker's app before you place it\./);
assert.equal(el('slipCheck').classList.contains('hidden'), false);

// Legs from older flows (no leg) keep the one-per-fixture rule.
s.clear(); toasts.length = 0;
s.add('Match C', 'Over 2.5', 2, 'Match Read', { fixtureId: 'C' });
assert.equal(s.add('Match C', 'BTTS Yes', 2, 'Match Read', { fixtureId: 'C' }), null);
assert.equal(toasts.length, 1);
console.log('Slip joint chance, refusals, replacement and display checks passed.');
