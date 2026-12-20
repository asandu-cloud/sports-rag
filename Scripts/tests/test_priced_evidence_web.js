// Priced like this (D160): with pick-evidence.v2 each Most likely pick has its own rows of past matches where the
// same bet was priced like tonight, each tagged against what the price said, and one sentence built from the tags.
// A v1 card (the live switch `on`) renders as before. Built from the owner's approved mockup (19 Dec).
// No browser or network.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../web_app/static/app.js'), 'utf8');
const esc = value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const helpersStart = source.indexOf('// ----- Pure render helpers');
const helpersEnd = source.indexOf('// ----- End of pure render helpers -----');
assert.ok(helpersStart >= 0 && helpersEnd > helpersStart);
const h = Function('esc', source.slice(helpersStart, helpersEnd)
  + 'return { renderRecommendations, pricedVerdict, recsPricedEvidence, recsPricedRange, recsPricedWaiting, plainVerdict };')(esc);
const text = html => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
const count = (haystack, needle) => haystack.split(needle).length - 1;
const LEAGUES = { EPL: 'Premier League', LaLiga: 'LaLiga' };
const leagueName = code => LEAGUES[code] || code;

// Villarreal v Getafe, as in the mockup: the corners pick has no rows yet, Under 3.5 goals has three.
const day = i => new Date(Date.UTC(2026, 9, 28) - i * 7 * 864e5).toISOString().slice(0, 10);
const OPPONENTS = ['Celta', 'Osasuna', 'Alaves', 'Betis', 'Mallorca', 'Girona', 'Sevilla', 'Valencia', 'Rayo Vallecano', 'Espanyol', 'Leganes', 'Elche'];
// The first `wins` matches came in (2–1, 3 goals); the rest did not (3–2).
const teamMatches = (team, chances, wins) => chances.map((chance, i) => {
  const won = i < wins;
  const atHome = i % 2 === 0;
  const [hg, ag] = won ? [2, 1] : [3, 2];
  return {
    date: day(i), season: '2026/27', competition: 'LaLiga',
    home: atHome ? team : OPPONENTS[i], away: atHome ? OPPONENTS[i] : team,
    home_goals: hg, away_goals: ag, corners: 9, venue: atHome ? 'H' : 'A', chance, won,
  };
});
const leagueMatches = (chances, wins) => chances.map((chance, i) => {
  const won = i < wins;
  const [hg, ag] = won ? [1, 1] : [3, 1];
  return { date: day(i), season: i < 20 ? '2026/27' : '2025/26', competition: 'LaLiga', home: OPPONENTS[i % 12], away: OPPONENTS[(i + 5) % 12], home_goals: hg, away_goals: ag, corners: 10, chance, won };
});
const fill = (n, first, total) => [...first, ...Array(n - first.length).fill((total - first.reduce((a, b) => a + b, 0)) / (n - first.length))];
const groups = [
  { key: 'home', team: 'Villarreal', won: 9, of: 12, expected: 8.4, state: 'in_line', chance_from: 0.69, chance_to: 0.71,
    means: 'the match had 3 or fewer goals', matches: teamMatches('Villarreal', fill(12, [0.71, 0.69], 8.4), 9) },
  { key: 'away', team: 'Getafe', won: 11, of: 12, expected: 8.6, state: 'agrees', chance_from: 0.6, chance_to: 0.77,
    means: 'the match had 3 or fewer goals', matches: teamMatches('Getafe', fill(12, [0.77, 0.6], 8.6), 11) },
  { key: 'league', team: null, won: 31, of: 40, expected: 27.9, state: 'agrees', chance_from: 0.69, chance_to: 0.71,
    means: 'the match had 3 or fewer goals', matches: leagueMatches(fill(40, [0.71, 0.69], 27.9), 31) },
];
const pick = (market, side, line, label, chance, price, extra = {}) => ({ market, side, line, label, chance, typical_price: price, long_shot: false, why: 'Old why line.', ...extra });
const v2 = {
  version: 'recommendations.v1',
  prices_as_of: '2026-11-08T13:58:37',
  evidence: { version: 'pick-evidence.v2', since: '2024-08-01', competition: 'LaLiga', alpha: 0.05 },
  most_likely: [
    pick('corners', 'under', 11.5, 'Under 11.5 corners', 0.74, 1.3),
    pick('goals', 'under', 3.5, 'Under 3.5 goals', 0.7, 1.38, { evidence: {
      verdict: 'Two of the three groups agree.', detail: 'Similar matches averaged 2.4 to 2.6 goals.', groups, combined: { won: 51, of: 64 },
    } }),
    pick('moneyline', 'home', null, 'Villarreal to win', 0.52, 1.85),
  ],
  value: [],
  markets: [],
  score_grid: null,
};
const fixture = block => ({ id: '1', league: 'LaLiga', home: 'Villarreal', away: 'Getafe', time: '20:00', recommendations: block });
const withGroups = (block, change) => ({ ...block, most_likely: block.most_likely.map((item, i) => i === 1 ? { ...item, evidence: change(item.evidence) } : item) });

// The sentence comes from the rows' tags, in the design's order.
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
assert.equal(h.pricedVerdict(states('in_line', 'in_line', 'leans_against'), '', 'x'), 'Similar league matches went against this bet.');
assert.equal(h.recsPricedRange(0.69, 0.71), '69–71%');
assert.equal(h.recsPricedRange(0.704, 0.701), '70%');
assert.equal(h.plainVerdict('In line with the price.'), 'Past matches went about as the price said.');

// The card: the heading, the sentence, each row with its tag, range, count and what the price said.
const html = h.renderRecommendations(fixture(v2), { leagueName });
const page = text(html);
assert.ok(page.includes('How often it came in at this price Came in'), page);
assert.ok(page.includes('Most past matches back this bet. Similar matches averaged 2.4 to 2.6 goals.'));
assert.ok(page.includes("Villarreal's past matches As priced 12 matches at 69–71% 9 of 12 price said 8.4"), page);
assert.ok(page.includes("Getafe's past matches Backs it 12 matches at 60–77% 11 of 12 price said 8.6"));
assert.ok(page.includes('Similar LaLiga matches Backs it 40 matches at 69–71% 31 of 40 price said 27.9'));
assert.equal(count(html, 'class="recs-ev-tag is-backs"'), 2 + 1, 'two rows and the legend');
assert.equal(count(html, 'class="recs-ev-tag is-priced"'), 1);
assert.equal(count(html, 'data-recs-evidence="1:home"'), 1);
assert.equal(count(html, 'data-recs-evidence="1:league"'), 1);
assert.match(html, /data-recs-evidence="1:home"[^>]*aria-label="Villarreal's past matches: came in 9 of 12, the price said 8\.4\. As priced\. See the matches"/);
// The bar: what came in, and a short upright mark where the price said (8.4 of 12).
assert.match(html, /<i style="width:75\.0%"><\/i><span class="recs-ev-mark" style="left:70\.0%"><\/span>/);
assert.equal(count(html, 'Old why line.'), 0);
// The legend under the heading, once.
assert.equal(count(html, 'class="recs-legend"'), 1);
assert.ok(page.includes('Most likely Prices as of'));
for (const part of ['came in', 'what the price said', 'Backs it beat the price by more than luck', 'Against it fell short by more than luck']) {
  assert.ok(page.includes(part), part);
}
assert.ok(html.indexOf('class="recs-legend"') < html.indexOf('class="recs-strip"'));
// Picks without rows: the note, and for corners why there are none yet.
assert.equal(count(page, 'Not enough past matches priced like this yet.'), 2);
assert.equal(count(page, 'Corners prices go back only to 9 Oct.'), 1);
assert.ok(page.includes('Under 11.5 corners 74% chance'));
assert.ok(page.indexOf('Not enough past matches priced like this yet. Corners prices go back only to 9 Oct.') < page.indexOf('Under 3.5 goals'));

// Review Focus 1: a group that does not add up makes that pick show the note, never a broken row.
const broken = [
  e => ({ ...e, groups: e.groups.map((g, i) => i === 0 ? { ...g, won: 13 } : g) }),
  e => ({ ...e, groups: e.groups.map((g, i) => i === 0 ? { ...g, of: 0, won: 0 } : g) }),
  e => ({ ...e, groups: e.groups.map((g, i) => i === 1 ? { ...g, matches: g.matches.slice(1) } : g) }),
  e => ({ ...e, groups: e.groups.map((g, i) => i === 2 ? { ...g, expected: null } : g) }),
  e => ({ ...e, groups: [] }),
];
for (const change of broken) {
  const out = text(h.renderRecommendations(fixture(withGroups(v2, change)), { leagueName }));
  assert.equal(count(out, 'Not enough past matches priced like this yet.'), 3, change.toString());
  assert.ok(!out.includes('How often it came in'));
  assert.ok(!out.includes('beat the price by more than luck'), 'no legend without rows');
}
assert.equal(h.recsPricedEvidence(v2, v2.most_likely[0]), null);
assert.equal(h.recsPricedWaiting(v2, v2.most_likely[0]), true);
assert.equal(h.recsPricedWaiting(v2, v2.most_likely[1]), false);
assert.equal(h.recsPricedWaiting({ ...v2, evidence: { version: "pick-evidence.v1" } }, v2.most_likely[0]), false);
assert.equal(h.recsPricedEvidence(v2, v2.most_likely[1]).rows.length, 3);
assert.equal(h.recsPricedEvidence(v2, v2.most_likely[1]).since, null);
assert.equal(h.recsPricedEvidence(v2, withGroups(v2, e => ({ ...e, since: '2026-01-01' })).most_likely[1]).since, '2026-01-01');

// Review Focus 2: no detail line when it is null or empty.
for (const detail of [null, '']) {
  const out = h.renderRecommendations(fixture(withGroups(v2, e => ({ ...e, detail }))), { leagueName });
  assert.equal(count(out, 'recs-detail'), 0);
  assert.ok(text(out).includes('Most past matches back this bet. How often it came in'));
}

// Review Focus 4: without a competition the league row is "Similar league matches".
const noLeague = text(h.renderRecommendations(fixture({ ...v2, evidence: { ...v2.evidence, competition: null } }), { leagueName }));
assert.ok(noLeague.includes('Similar league matches Backs it 40 matches'));

// Escaped: a team name cannot add markup.
const hostile = h.renderRecommendations(fixture(withGroups(v2, e => ({ ...e, groups: e.groups.map((g, i) => i === 0 ? { ...g, team: '<b>X</b>' } : g) }))), { leagueName });
assert.doesNotMatch(hostile, /<b>X<\/b>/);

// Review Focus 5: a v1 card shows today's rows, without the new heading or legend.
const v1 = {
  ...v2,
  evidence: { version: 'pick-evidence.v1', since: '2024-08-01', competition: 'EPL', tonight: { home: 1.92, draw: 3.9, away: 3.75 },
    groups: [{ key: 'home', team: 'Brighton', price_from: 1.85, price_to: 1.99, matches: [{ date: '2026-05-24', season: '2025/26', competition: 'EPL', home: 'Brighton', away: 'Fulham', home_price: 1.9, draw_price: 3.8, away_price: 4, home_goals: 1, away_goals: 0, corners: 8, venue: 'H' }] }] },
  most_likely: v2.most_likely.map(item => ({ ...item, evidence: { verdict: 'Both groups agree.', detail: '', groups: [{ key: 'home', won: 1, of: 1, means: 'x', results: [true] }] } })),
};
const old = h.renderRecommendations(fixture(v1), { leagueName });
assert.ok(text(old).includes('Past matches at similar odds Won'));
assert.equal(count(old, 'How often it came in'), 0);
assert.equal(count(old, 'recs-legend'), 0);
assert.equal(count(old, 'recs-ev-tag'), 0);
assert.equal(count(old, 'Not enough past matches priced like this yet.'), 0);
// A card without evidence keeps its why lines.
const plainCard = h.renderRecommendations(fixture({ ...v2, evidence: undefined, most_likely: v2.most_likely.map(({ evidence, ...item }) => item) }), { leagueName });
assert.equal(count(plainCard, 'Old why line.'), 3);
assert.equal(count(plainCard, 'Not enough past matches'), 0);

console.log('priced evidence card: ok');
