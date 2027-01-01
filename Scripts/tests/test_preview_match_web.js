// The sample match (D84): with ?preview=evidence a saved real card (Brighton v Brentford, 8 Nov, built by the
// production pick-evidence code) joins today's board three hours from now, labelled as a preview, so the pick evidence
// can be seen while no club matches are on. ?preview=off ends it. Nothing is written anywhere. No browser or network.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../web_app/static/app.js'), 'utf8');
const esc = value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const helpersStart = source.indexOf('// ----- Pure render helpers');
const helpersEnd = source.indexOf('// ----- End of pure render helpers -----');
assert.ok(helpersStart >= 0 && helpersEnd > helpersStart);
const h = Function('esc', source.slice(helpersStart, helpersEnd)
  + 'return { previewMode, previewMatchCard, previewBoardNotice, renderPreviewNote, renderRecommendations, renderEvidenceSheet, recommendationsFor };')(esc);
const text = html => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
const count = (haystack, needle) => haystack.split(needle).length - 1;

// On for the browser session once asked; off when asked; nothing else turns it on.
assert.equal(h.previewMode('?preview=evidence', null), 'evidence');
assert.equal(h.previewMode('', 'evidence'), 'evidence');
assert.equal(h.previewMode('?preview=off', 'evidence'), null);
assert.equal(h.previewMode('', null), null);
assert.equal(h.previewMode('?preview=yes', null), null);
assert.equal(h.previewMode('?preview=1', 'other'), null);

// The saved card is the real one: Brighton v Brentford on 8 Nov, with the story and evidence on every pick.
const saved = JSON.parse(fs.readFileSync(path.join(__dirname, '../web_app/static/preview/pick-evidence-card.json'), 'utf8'));
assert.equal(saved.fixture.home_team, 'Brighton');
assert.equal(saved.fixture.away_team, 'Brentford');
assert.equal(saved.fixture.league, 'EPL');
assert.match(saved.fixture.kickoff, /^2026-11-08T/);
assert.equal(saved.recommendations.version, 'recommendations.v1');
assert.equal(saved.recommendations.evidence.version, 'pick-evidence.v1');
assert.ok(saved.recommendations.story.lead);
assert.ok(saved.recommendations.most_likely.length >= 1 && saved.recommendations.most_likely.every(item => item.evidence?.verdict));

// Moved to three hours from now, on the half hour; the saved card itself is left as it was.
const now = new Date('2026-11-09T17:10:00Z');
const moved = h.previewMatchCard(saved, now);
assert.equal(moved.fixture.kickoff, '2026-11-09T20:30:00Z');
assert.equal(moved.preview, true);
assert.match(saved.fixture.kickoff, /^2026-11-08T/);
assert.equal(saved.preview, undefined);
assert.equal(h.previewMatchCard(saved, new Date('2026-11-09T17:30:00Z')).fixture.kickoff, '2026-11-09T20:30:00Z');
assert.equal(h.previewMatchCard(saved, new Date('2026-11-09T17:31:00Z')).fixture.kickoff, '2026-11-09T21:00:00Z');
assert.equal(moved.recommendations, saved.recommendations, 'the picks and evidence are the saved ones');
for (const bad of [null, undefined, {}, { fixture: null }, 'x']) assert.equal(h.previewMatchCard(bad, now), null);

// The note says what it is, on the board and on the match page.
const note = h.renderPreviewNote({ home: 'Brighton', away: 'Brentford' });
assert.match(note, /^<p class="preview-note">/);
assert.equal(text(note), 'Preview. Brighton v Brentford was played on 8 Nov. It is shown here as a sample match so the pick evidence can be seen while no club matches are on. It is not a real fixture today.');
assert.doesNotMatch(h.renderPreviewNote({ home: '<b>A</b>', away: 'B' }), /<b>A<\/b>/);

// The saved card draws the whole feature with the current helpers: the story, a verdict and rows on every pick, and
// a sheet behind every row.
const f = { id: moved.fixture.event_id, league: 'EPL', home: 'Brighton', away: 'Brentford', recommendations: h.recommendationsFor(moved, '') };
const page = h.renderRecommendations(f);
assert.equal(count(page, 'class="recs-story"'), 1);
assert.equal(count(page, 'class="recs-verdict"'), saved.recommendations.most_likely.length);
saved.recommendations.most_likely.forEach((item, i) => item.evidence.groups.forEach(group => {
  assert.notEqual(h.renderEvidenceSheet(f, `${i}:${group.key}`), '', `${i}:${group.key}`);
}));

// ?preview=priced (D160): the same match as Priced like this would draw it, before the switch. The query wins over
// the session; off clears either.
assert.equal(h.previewMode('?preview=priced', null), 'priced');
assert.equal(h.previewMode('', 'priced'), 'priced');
assert.equal(h.previewMode('?preview=evidence', 'priced'), 'evidence');
assert.equal(h.previewMode('?preview=priced', 'evidence'), 'priced');
assert.equal(h.previewMode('?preview=off', 'priced'), null);

// Its saved card is backend's real v2 card for the same match, written by the production code.
const pricedSaved = JSON.parse(fs.readFileSync(path.join(__dirname, '../web_app/static/preview/pick-evidence-priced-card.json'), 'utf8'));
assert.equal(pricedSaved.fixture.home_team, 'Brighton');
assert.equal(pricedSaved.fixture.away_team, 'Brentford');
assert.equal(pricedSaved.recommendations.evidence.version, 'pick-evidence.v2');
const pricedMoved = h.previewMatchCard(pricedSaved, now);
const pf = { id: pricedMoved.fixture.event_id, league: 'EPL', home: 'Brighton', away: 'Brentford', recommendations: h.recommendationsFor(pricedMoved, '') };
const pricedPage = h.renderRecommendations(pf, { leagueName: code => ({ EPL: 'Premier League' })[code] || code });
assert.ok(text(pricedPage).includes('came in what the price said Brighton 10 of 12'));
assert.equal(count(pricedPage, 'class="recs-past-key"'), 2, 'the key once in each pick that has rows');
assert.ok(text(pricedPage).includes('Not enough past matches priced like this yet. Corners prices go back only to 9 Oct.'));
pricedSaved.recommendations.most_likely.forEach((item, i) => (item.evidence?.groups || []).forEach(group => {
  assert.notEqual(h.renderEvidenceSheet(pf, `${i}:${group.key}`), '', `priced ${i}:${group.key}`);
}));

console.log('preview match web: ok');

// ?preview=markets (D161): the wider list of markets (D158) on backend's real Everton v Chelsea card, before the
// switch. Its note names its own match and date.
assert.equal(h.previewMode('?preview=markets', null), 'markets');
assert.equal(h.previewMode('', 'markets'), 'markets');
assert.equal(h.previewMode('?preview=off', 'markets'), null);
assert.equal(text(h.renderPreviewNote({ home: 'Everton', away: 'Chelsea' }, 'markets')),
  'Preview. Everton v Chelsea was played on 17 Oct. It is shown here as a sample match so the wider list of markets can be seen while no club matches are on. It is not a real fixture today.');
assert.equal(h.renderPreviewNote({ home: 'Brighton', away: 'Brentford' }, 'priced'), note, 'priced keeps the 8 Nov note');
const marketsSaved = JSON.parse(fs.readFileSync(path.join(__dirname, '../web_app/static/preview/new-markets-card.json'), 'utf8'));
assert.equal(marketsSaved.fixture.home_team, 'Everton');
assert.equal(marketsSaved.fixture.away_team, 'Chelsea');
assert.match(marketsSaved.fixture.kickoff, /^2026-10-17T/);
assert.equal(marketsSaved.recommendations.options_list, 'wide.v1');
assert.equal(marketsSaved.recommendations.markets.length, 16);
assert.deepEqual(marketsSaved, JSON.parse(fs.readFileSync(path.join(__dirname, '../../docs/superpowers/specs/2026-12-17-new-markets-sample-card.json'), 'utf8')),
  "the backend's card, unchanged");
// The board's line above the sample says the same, for its own match.
assert.equal(h.previewBoardNotice({ home: 'Everton', away: 'Chelsea' }, 'markets'),
  'Preview: Everton v Chelsea, played on 17 Oct, is shown as a sample match so the wider list of markets can be seen. It is not a real fixture today.');
assert.equal(h.previewBoardNotice({ home: 'Brighton', away: 'Brentford' }, 'evidence'),
  'Preview: Brighton v Brentford, played on 8 Nov, is shown as a sample match so the pick evidence can be seen. It is not a real fixture today.');
