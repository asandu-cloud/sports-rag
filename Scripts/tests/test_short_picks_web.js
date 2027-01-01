// The short card of Spix's picks (D183, from the owner's approved mockup): the bet, its chance, the reason (D181's
// `reason`), one sentence on past matches that opens their bars, the odds and Add to slip. No browser or network.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const read = name => fs.readFileSync(path.join(__dirname, '../web_app/static', name), 'utf8');
const source = read('app.js');
const esc = value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const helpers = source.slice(source.indexOf('// ----- Pure render helpers'), source.indexOf('// ----- End of pure render helpers -----'));
// The headings are the Parlays tab's own (parlays.js), so both files load, as on the page.
const h = Function('esc', `${read('timetable.js')}\n${helpers}\n${read('parlays.js')}\nreturn { renderRecommendations, renderRecsBoardCard, recsReason };`)(esc);
const text = html => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
const count = (haystack, needle) => haystack.split(needle).length - 1;

const match = { home: 'Fulham', away: 'Brighton' };
const bet = (reason, over = {}) => ({ market: 'goals', side: 'under', line: 2.5, label: 'Under 2.5 goals', chance: 0.56, typical_price: 1.72, long_shot: false, why: null, reason, ...over });
const said = (reason, over) => { const r = h.recsReason(bet(reason, over), match); return r && `${r.title} | ${r.line}`; };

// Every kind: the approved heading, then one whole sentence.
const referee = { kind: 'strict_referee', referee: 'Elliot Bell', average: 5.21, league_average: 4.68, matches: 26 };
assert.equal(said(referee, { market: 'cards', side: 'over' }), 'Strict referee | This referee shows 5.2 cards a match. The league average is 4.7.');
assert.equal(said({ ...referee, referee: null }, { market: 'cards' }), 'Strict referee | This referee shows 5.2 cards a match. The league average is 4.7.', 'no name needed');
const shots = { team: 'home', raises: 'fewer_goals', goals: 10, usual_goals: 7.02, matches: 5 };
assert.equal(said({ kind: 'keeping', ...shots }), 'Leaky run, likely to tighten | Fulham let in 10 goals in 5 matches. Shots like those usually bring about 7.');
assert.equal(said({ kind: 'finishing', ...shots, team: 'away', goals: 26, usual_goals: 17.1, matches: 15 }), 'Sharp finishing, likely to cool | Brighton scored 26 goals in 15 matches. Shots like theirs usually bring about 17.');
assert.equal(said({ kind: 'finishing', ...shots, raises: 'goals', goals: 1, usual_goals: 3.4, matches: 1 }), 'Poor finishing, likely to pick up | Fulham scored 1 goal in 1 match. Shots like theirs usually bring about 3.');
assert.match(said({ kind: 'keeping', ...shots, goals: 7, usual_goals: 6.6 }), /usually bring about 6\.6\.$/, 'rounding never makes the two figures the same');
assert.equal(said({ kind: 'scoreless', team: 'home', raises: 'goals', matches_without_goal: 2 }), 'Few goals lately, likely to pick up | Fulham have gone 2 matches without a goal.');
assert.equal(said({ kind: 'rest', team: 'away', raises: 'fewer_goals', days: 3 }), 'Short rest counts less than the odds say | Brighton played 3 days before this match.');
assert.equal(said({ kind: 'nothing_to_play_for', team: 'home', raises: 'goals', place: 12, teams: 20 }), 'Little to play for, likely to score more | Fulham are 12th of 20, late in the season.');
assert.equal(said({ kind: 'price' }), 'Picked on the odds alone | There is no run or trend behind this one.');
const form = { kind: 'form', team: 'away', raises: 'goals', points: 0.73, usual_points: 1.38, matches: 15, win_streak: 0 };
assert.equal(said(form), 'Poor run, likely to score more | Brighton took 0.7 points a match over 15 matches. The usual is 1.4.');
assert.equal(said({ ...form, points: 1.1, win_streak: 4 }, { market: 'double_chance', side: 'home_draw' }), 'Winning run, likely to cool | Brighton have won their last 4 matches.');
// Nothing to say: no reason, a kind not known yet, a figure missing.
for (const reason of [undefined, null, { kind: 'moon' }, { kind: 'rest', team: 'home' }, { kind: 'finishing', team: 'home', goals: 3 }, { kind: 'strict_referee', referee: 'X' }]) assert.equal(h.recsReason(bet(reason), match), null);

// The card.
const group = (key, team, won, of, expected, state) => ({ key, team, won, of, expected, state, chance_from: 0.55, chance_to: 0.58, means: 'x', matches: Array(of).fill({}) });
const evidence = { verdict: 'x', detail: 'Similar matches averaged 2.4 goals.', groups: [group('home', 'Fulham', 6, 10, 5.5, 'in_line'), group('away', 'Brighton', 8, 10, 5.5, 'agrees'), group('league', null, 15, 40, 22, 'leans_against')] };
const block = { version: 'recommendations.v1', prices_as_of: '2026-12-31T08:00:00', evidence: { version: 'pick-evidence.v2', competition: 'EPL' }, most_likely: [bet({ kind: 'keeping', ...shots }, { evidence }), bet({ kind: 'price' }, { label: 'Over 8.5 corners', market: 'corners' })], value: [], markets: [], score_grid: null };
const fixture = b => ({ id: '1', league: 'EPL', ...match, time: '20:00', recommendations: b });
const leagueName = () => 'Premier League';
const html = h.renderRecommendations(fixture(block), { leagueName });
const cards = html.split('<article').slice(1);
assert.equal(text(`<article${cards[0]}`), 'Under 2.5 goals 56% chance Leaky run, likely to tighten Fulham let in 10 goals in 5 matches. Shots like those usually bring about 7. '
  + 'Past matches point both ways. came in what the price said Fulham 6 of 10 Brighton 8 of 10 Backs it Premier League 15 of 40 Against it 1.72 Add to slip');
assert.equal(count(html, '<details class="recs-past" data-recs-past='), 1, 'closed at first');
assert.match(cards[0], /data-recs-evidence="0:home"[^>]*aria-label="Fulham's past matches: came in 6 of 10, the price said 5\.5\. As priced\. See the matches"/);
assert.match(cards[0], /<i style="width:60\.0%"><\/i><span class="recs-ev-mark" style="left:55\.0%">/);
assert.equal(count(html, 'recs-legend'), 0);
assert.match(text(cards[1]), /There is no run or trend behind this one\. Not enough past matches priced like this yet\. Corners prices go back only to 9 Oct\./);
// An opened card stays open when the lists are drawn again (adding a bet does that).
const again = h.renderRecommendations(fixture(block), { leagueName, past: { 0: true }, added: () => true });
assert.match(again, /<details class="recs-past" data-recs-past="0" open>/);
assert.match(again, /<span>Added<\/span>/);
// Reads made before the switch have no reason: the same card without it, its detail line inside the open part.
const before = h.renderRecommendations(fixture({ ...block, most_likely: block.most_likely.map(({ reason, ...o }) => ({ ...o, why: 'Old why.' })) }), { leagueName });
assert.equal(count(before, 'recs-reason'), 0);
assert.doesNotMatch(before, /Old why/);
assert.ok(before.indexOf('Similar matches averaged 2.4 goals.') > before.indexOf('</summary>'));
// Escaped.
assert.doesNotMatch(h.renderRecommendations({ ...fixture(block), home: '<b>X</b>' }, { leagueName }), /<b>X<\/b>/);

// No bet fits (D181's no_candidate): the match page's words, then the board card's.
const none = { ...block, most_likely: [], most_likely_gap: 'no_candidate', markets: [{ market: 'goals', options: [bet(null)] }] };
assert.ok(text(h.renderRecommendations(fixture(none))).includes("No Spix's picks on this match. None of the likely bets has odds Spix would pick. You can still explore every market below."));
assert.ok(text(h.renderRecsBoardCard(fixture(none), '', '')).includes('No pick here: none of the likely bets has odds Spix would pick. You can still explore every market.'));

console.log('short picks web: ok');
