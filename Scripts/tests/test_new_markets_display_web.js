// The new markets in Explore the match (D161, on D158's wide.v1 list), rendered from app.js's pure helpers with the
// real sample block (Everton v Chelsea, 17 Oct) and the cards sample (Fulham v Brentford, 12 Dec). No browser,
// network or database.
const assert = require('node:assert/strict');
// The saved hashes hold a clock time ("Prices as of"), taken in Paris; the page shows the reader's own.
process.env.TZ = 'Europe/Paris';
const crypto = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../web_app/static/app.js'), 'utf8');
const esc = value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const helpersStart = source.indexOf('// ----- Pure render helpers');
const helpersEnd = source.indexOf('// ----- End of pure render helpers -----');
assert.ok(helpersStart >= 0 && helpersEnd > helpersStart);
const h = Function('esc', source.slice(helpersStart, helpersEnd)
  + 'return { recsMarketName, recsMarketHeading, recsFamilies, recsStepperPairs, recsLineIndex, recsMostLikelyOption, recsExplainNote, renderRecommendations, renderMarketExplorer, renderRecsBoardCard };')(esc);
const spec = name => JSON.parse(fs.readFileSync(path.join(__dirname, '../../docs/superpowers/specs', name), 'utf8'));
const sha = value => crypto.createHash('sha256').update(value).digest('hex');

const wide = spec('2026-12-17-new-markets-sample-block.json');
const cardsSample = spec('2026-12-17-new-markets-sample-cards.json');
const wideMarket = key => wide.markets.find(m => m.market === key);

// ----- A narrow block (every read today) draws exactly as on main before D161 -----
const option = (market, side, line, label, chance, price) => ({ market, side, line, label, chance, typical_price: price, long_shot: chance < 0.25 });
const over25 = option('goals', 'over', 2.5, 'Over 2.5 goals', 0.661, 1.46);
const bttsYes = option('btts', 'yes', null, 'Both teams to score', 0.58, 1.6);
const narrow = {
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
const narrowFixture = { id: '77', home: 'Bodo/Glimt', away: 'Lille', time: '22:00', recommendations: narrow };
// sha256 of each output taken from main at 1f3fff8 (before D161) with this same fixture;
// recommendations and board again at D163 (the list's new name), spreads and board at D164 (the listed handicap is
// marked and opens on its line, and the board counts the listed bets), board at D165 (the match above the bet; same words).
const NARROW = {
  recommendations: '70d308f2ae2c3e0441db6f5f4da687f0f110a5a5ed118c71f584337f35165bb6',
  moneyline: '381ccde3a8606dda2ec30ee1d1cf4a3c8744bdb594200e6a187ddc3c9beed5bd',
  goals: '2e154ac88b2b02252b4a36c1a384cfa4fe5f237a94e505d401262e886f4739fd',
  goalsLine2: 'cf68f2a9988708f040c3b1de8287f0141d309966cd4fe57dc979988a5bb8c51f',
  spreads: '2ad6b295ad6bc1c231c78410308527d17447bcd7c165aedd42994ab728ce284b',
  board: 'fb19727bc32f281c787d8db2e7520b204f16c538160101ee5df5ea02e913829a',
};
const narrowOut = {
  recommendations: h.renderRecommendations(narrowFixture),
  moneyline: h.renderMarketExplorer(narrowFixture, { open: 'moneyline' }),
  goals: h.renderMarketExplorer(narrowFixture, { open: 'goals' }),
  goalsLine2: h.renderMarketExplorer(narrowFixture, { open: 'goals', line: { goals: 2 } }),
  spreads: h.renderMarketExplorer(narrowFixture, { open: 'spreads' }),
  board: h.renderRecsBoardCard(narrowFixture, '', ''),
};
if (process.env.PRINT_NARROW) { console.log(JSON.stringify(Object.fromEntries(Object.entries(narrowOut).map(([k, v]) => [k, sha(v)])), null, 2)); process.exit(0); }
for (const [key, html] of Object.entries(narrowOut)) assert.equal(sha(html), NARROW[key], `narrow ${key} unchanged`);

// ----- Names -----
assert.equal(h.recsMarketName('double_chance'), 'Double chance');
assert.equal(h.recsMarketName('home_goals'), 'Team goals');
assert.equal(h.recsMarketName('cards_spreads'), 'Cards handicap');
assert.equal(h.recsMarketName('goals'), 'Goals');
assert.equal(h.recsMarketName('sot'), 'Shots on target', 'a market outside the list falls back as today');
assert.equal(h.recsMarketHeading('home_goals', 'Everton', 'Chelsea'), "Everton's goals");
assert.equal(h.recsMarketHeading('away_cards', 'Fulham', 'Brentford'), "Brentford's cards");
assert.equal(h.recsMarketHeading('h1_goals', 'Everton', 'Chelsea'), 'Goals in the first half');
assert.equal(h.recsMarketHeading('h1_moneyline', 'Everton', 'Chelsea'), 'First-half result');
assert.equal(h.recsMarketHeading('goals', 'Everton', 'Chelsea'), 'Goals');
assert.equal(h.recsMarketHeading('moneyline', 'Everton', 'Chelsea'), 'Result');

// ----- Families: only markets on this match, in the families' order -----
const fams = h.recsFamilies(wide, 'Everton', 'Chelsea');
assert.deepEqual(fams.map(f => f.id), ['result', 'goals', 'btts', 'handicap', 'corners', 'cards']);
assert.deepEqual(fams.map(f => f.name), ['Result', 'Goals', 'Both teams to score', 'Handicap', 'Corners', 'Cards']);
assert.deepEqual(fams[0].markets.map(m => m.choice), ['Full time', 'Double chance', 'First half', 'Second half']);
assert.deepEqual(fams[1].markets.map(m => m.choice), ['Match', 'Everton', 'Chelsea', 'First half', 'Second half']);
assert.deepEqual(fams[1].markets.map(m => m.key), ['goals', 'home_goals', 'away_goals', 'h1_goals', 'h2_goals']);
assert.deepEqual(fams[4].markets.map(m => m.choice), ['Match', 'Everton', 'Chelsea', 'Handicap']);
assert.deepEqual(fams[5].markets.map(m => m.key), ['cards'], '17 Oct: total cards only');
const withCards = { ...wide, markets: [...wide.markets.filter(m => m.market !== 'cards'), ...cardsSample.markets] };
assert.deepEqual(h.recsFamilies(withCards, 'Fulham', 'Brentford')[5].markets.map(m => m.choice), ['Match', 'Handicap', 'Fulham', 'Brentford']);
const anyOption = wideMarket('goals').options[0];
assert.equal(h.recsFamilies({ markets: [{ market: 'future_key', suggestion: null, options: [anyOption] }] }, 'A', 'B').length, 0, 'an unknown market is left out');
assert.deepEqual(h.recsFamilies({ markets: [{ market: 'home_goals', suggestion: null, options: [] }, { market: 'goals', suggestion: null, options: [anyOption] }] }, 'A', 'B')
  .map(f => f.markets.map(m => m.key)), [['goals']], 'a new market with no options is left out');
assert.deepEqual(h.recsFamilies({ markets: [{ market: 'spreads', suggestion: null, options: [] }] }, 'A', 'B').map(f => f.id), ['handicap'],
  "today's five stay listed even when empty, as now");

// ----- Lines: all three handicaps pair by the home side's line -----
const cs = h.recsStepperPairs(wideMarket('corners_spreads'));
assert.deepEqual(cs.map(p => p.text), ['Everton −1.5 corners', 'Everton +0.5 corners', 'Everton +1.5 corners']);
assert.deepEqual(cs[0].options.map(o => o.label), ['Everton −1.5 corners', 'Chelsea +1.5 corners']);
const cards = cardsSample.markets.find(m => m.market === 'cards_spreads');
assert.deepEqual(h.recsStepperPairs(cards).map(p => p.text), ['Fulham −0.5 cards', 'Fulham +0.5 cards']);
const homeOnly = { market: 'cards_spreads', options: [cards.options.find(o => o.side === 'home')] };
assert.equal(h.recsStepperPairs(homeOnly)[0].options.length, 1, 'a home line with no away partner keeps its one option');
assert.deepEqual(h.recsStepperPairs(wideMarket('home_goals')).map(p => p.text), ['0.5 goals', '1.5 goals', '2.5 goals']);
assert.deepEqual(h.recsStepperPairs(cardsSample.markets.find(m => m.market === 'home_cards')).map(p => p.text), ['1.5 cards', '2.5 cards']);
assert.deepEqual(h.recsStepperPairs(wideMarket('double_chance')), [], 'double chance has no lines');

// ----- Plain notes, true to the grading (a side with line L wins when its count + L beats the other's) -----
const COUNT = ' A yellow card counts 1 and a red 2, at most 3 a player. Most bookmakers count the same way; check yours.';
assert.equal(h.recsExplainNote('cards_spreads', { line: -0.5 }, 'Fulham', 'Brentford'),
  'Fulham −0.5 wins if Fulham get more cards than Brentford. Brentford +0.5 wins if Brentford get as many cards as Fulham or more.' + COUNT);
assert.equal(h.recsExplainNote('cards_spreads', { line: 0.5 }, 'Fulham', 'Brentford'),
  'Fulham +0.5 wins if Fulham get as many cards as Brentford or more. Brentford −0.5 wins if Brentford get more cards than Fulham.' + COUNT);
assert.equal(h.recsExplainNote('corners_spreads', { line: -1.5 }, 'Everton', 'Chelsea'),
  'Everton −1.5 wins if Everton get at least 2 more corners than Chelsea. Chelsea +1.5 wins if Everton get no more than 1 more corner than Chelsea.');
assert.equal(h.recsExplainNote('corners_spreads', { line: 1.5 }, 'Everton', 'Chelsea'),
  'Everton +1.5 wins if Chelsea get no more than 1 more corner than Everton. Chelsea −1.5 wins if Chelsea get at least 2 more corners than Everton.');
assert.equal(h.recsExplainNote('corners_spreads', { line: -2.5 }, 'Everton', 'Chelsea'),
  'Everton −2.5 wins if Everton get at least 3 more corners than Chelsea. Chelsea +2.5 wins if Everton get no more than 2 more corners than Chelsea.');
assert.equal(h.recsExplainNote('home_corners', null, 'Everton', 'Chelsea'), "Only Everton's corners count.");
assert.equal(h.recsExplainNote('away_corners', null, 'Everton', 'Chelsea'), "Only Chelsea's corners count.");
assert.equal(h.recsExplainNote('home_cards', null, 'Fulham', 'Brentford'), "Only Fulham's cards count." + COUNT);
assert.equal(h.recsExplainNote('cards', null, 'Fulham', 'Brentford'), COUNT.trim());
assert.equal(h.recsExplainNote('goals', null, 'Everton', 'Chelsea'), '');
assert.equal(h.recsExplainNote('spreads', { line: -1.5 }, 'Everton', 'Chelsea'), '', 'the goals handicap keeps no note, as today');

// ----- The wide Explore (task 2): families, then the market, rounded inside Explore only -----
const text = html => html.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
const count = (haystack, needle) => haystack.split(needle).length - 1;
const fx = { id: '1', home: 'Everton', away: 'Chelsea', recommendations: wide };
const explore = view => h.renderMarketExplorer(fx, { line: {}, ...view });

const page = explore({ open: null });
assert.match(page, /class="recs-section recs-explore recs-wide"/);
assert.equal(count(page, 'data-recs-fam='), 6);
assert.match(page, /data-recs-fam="result"[^>]*aria-pressed="true"/, 'the first family is open by default');
assert.equal(count(page, 'data-recs-fam="goals" aria-pressed="false"'), 1);
assert.equal(count(page, 'data-recs-tab='), 4, 'Full time, Double chance, First half, Second half');
assert.match(page, /data-recs-tab="moneyline"[^>]*aria-pressed="true"/);
assert.match(text(page), /Result Nothing stands out here\. Every option can still be added\./);
assert.match(page, /class="recs-grid recs-rows"/, 'three options sit in rows');

// An option that is one of the picks at the top reads as Spix's pick, in any market (D164); the rest read "More
// likely". Double chance, first-half goals and corners are in this card's list.
const dc = explore({ open: 'double_chance' });
assert.match(text(dc), /Double chance Spix's pick here: Chelsea or draw, 68% chance\./);
assert.match(dc, /<span class="recs-pickmark">Spix's pick<\/span>/);
assert.doesNotMatch(dc, /More likely/);
assert.doesNotMatch(dc, /data-recs-step/, 'no stepper without lines');
const h1 = explore({ open: 'h1_goals' });
assert.match(text(h1), /Spix's pick here: Over 0\.5 goals in the first half, 75% chance\./);
assert.equal(count(h1, '<span class="recs-pickmark">Spix\'s pick</span>'), 1);
assert.doesNotMatch(explore({ open: 'h2_goals' }), /Spix's pick/, 'a market outside the list reads "More likely"');

// A listed pick on another line than the market's likelier side: the pick reads Spix's pick, the stepper opens
// on its line, and the likelier side keeps "More likely" on its own line.
const h2 = wideMarket('h2_goals');
const h2pick = h2.options.find(o => o.side === 'over' && o.line !== h2.suggestion.line);
const movedFx = { ...fx, recommendations: { ...wide, most_likely: [{ ...h2pick, why: null }] } };
const moved = h.renderMarketExplorer(movedFx, { open: 'h2_goals', line: {} });
assert.match(text(moved), new RegExp(`Spix's pick here: ${h2pick.label.replace('.', '\\.')}`));
assert.equal(count(moved, '<span class="recs-pickmark">Spix\'s pick</span>'), 1);
assert.match(text(moved), new RegExp(`${String(h2pick.line).replace('.', '\\.')} goals .*Line`), 'the stepper opens on the pick');
assert.equal(h.recsLineIndex(h2, undefined, h.recsMostLikelyOption(movedFx.recommendations, h2)),
  h.recsStepperPairs(h2).findIndex(p => p.options.some(o => o.line === h2pick.line)), 'the stepper steps from the line shown');
const suggestedLine = h.recsStepperPairs(h2).findIndex(p => p.options.some(o => o.line === h2.suggestion.line));
const other = h.renderMarketExplorer(movedFx, { open: 'h2_goals', line: { h2_goals: suggestedLine } });
assert.match(other, /<span class="recs-pickmark">More likely<\/span>/, 'the likelier side keeps its mark');
assert.doesNotMatch(other, /<span class="recs-pickmark">Spix's pick<\/span>/);
const offLine = { ...fx, recommendations: { ...wide, most_likely: [{ ...h2pick, line: 9.5 }] } };
assert.doesNotMatch(h.renderMarketExplorer(offLine, { open: 'h2_goals', line: {} }), /Spix's pick/, 'side and line must both match');

const goals = explore({ open: 'goals' });
assert.match(text(goals), /Goals More likely: Under 3\.5 goals, 66% chance\./);
assert.match(goals, /<span class="recs-pickmark">More likely<\/span>/);
assert.doesNotMatch(goals, /Spix's pick/, "one of today's five outside the list is not Spix's pick (D164)");
assert.match(text(explore({ open: 'corners' })), /Spix's pick here: Over 8\.5 corners/);
assert.match(text(goals), /3\.5 goals Line 4 of 7/);
assert.match(goals, /data-recs-fam="goals"[^>]*aria-pressed="true"/, 'the open market picks its family');
assert.equal(count(goals, 'data-recs-tab='), 5);
assert.match(goals, /<span class="recs-bar" aria-hidden="true"><i style="width: 66%"><\/i><\/span>/);
assert.match(goals, /class="recs-grid"/);
assert.doesNotMatch(goals, /recs-explain/, 'goals carry no note');
assert.match(goals, /data-recs-add="opt:goals:7"/, 'Add keeps the option index in the block');

const hg = explore({ open: 'home_goals' });
assert.match(text(hg), /Everton's goals More likely: Everton under 1\.5 goals, 59% chance\./);
assert.match(hg, /data-recs-tab="home_goals"[^>]*>Everton</);

const csp = explore({ open: 'corners_spreads' });
assert.match(text(csp), /Corners handicap More likely: Chelsea \+1\.5 corners, 65% chance\./);
assert.match(text(csp), /Everton −1\.5 corners Line 1 of 3/, 'the suggestion, Chelsea +1.5, pairs with Everton −1.5');
assert.match(csp, /<p class="recs-explain">Everton −1\.5 wins if Everton get at least 2 more corners than Chelsea\. Chelsea \+1\.5 wins if Everton get no more than 1 more corner than Chelsea\.<\/p>/);
assert.match(text(explore({ open: 'corners_spreads', line: { corners_spreads: 2 } })), /Everton \+1\.5 wins if Chelsea get no more than 1 more corner than Everton\./, 'the note follows the line shown');
assert.match(explore({ open: 'home_corners' }), /<p class="recs-explain">Only Everton's corners count\.<\/p>/);

const cardsPage = explore({ open: 'cards' });
assert.match(cardsPage, /data-recs-fam="cards"[^>]*aria-pressed="true"/);
assert.equal(count(cardsPage, 'data-recs-tab='), 0, 'a family with one market shows no tray');
assert.match(text(cardsPage), /A yellow card counts 1 and a red 2/);
assert.equal(count(explore({ open: 'btts' }), 'data-recs-tab='), 0);

assert.match(explore({ open: 'nope' }), /data-recs-fam="result"[^>]*aria-pressed="true"/, 'an unknown open market falls back to the first family');
assert.match(explore({ open: 'nope' }), /data-recs-tab="moneyline"[^>]*aria-pressed="true"/);
assert.match(text(explore({ fam: 'goals', famOpen: { goals: 'h2_goals' }, open: null })), /Goals in the second half/, 'a family remembers its market');
assert.match(text(explore({ fam: 'goals', famOpen: {}, open: 'corners' })), /^Explore the match .* Goals More likely: Under 3\.5/, 'an open market outside the family gives way to the family');
assert.match(explore({ fam: 'cards', open: null }), /data-recs-fam="cards"[^>]*aria-pressed="true"/);
assert.match(explore({ fam: 'nope', open: null }), /data-recs-fam="result"[^>]*aria-pressed="true"/);

// Cards with all four markets (Fulham v Brentford, 12 Dec)
const fb = { id: '2', home: 'Fulham', away: 'Brentford', recommendations: withCards };
const fbc = h.renderMarketExplorer(fb, { open: 'cards_spreads', line: {} });
assert.equal(count(fbc, 'data-recs-tab='), 4);
assert.match(text(fbc), /Cards handicap More likely: Brentford \+0\.5 cards, 64% chance\./);
assert.match(text(fbc), /Fulham −0\.5 cards Line 1 of 2/);
assert.match(fbc, /<p class="recs-explain">Fulham −0\.5 wins if Fulham get more cards than Brentford\. Brentford \+0\.5 wins if Brentford get as many cards as Fulham or more\. A yellow/);
assert.match(h.renderMarketExplorer(fb, { open: 'away_cards', line: {} }), /data-recs-tab="away_cards"[^>]*>Brentford</);

// Team names are escaped where they are drawn
const odd = { id: '3', home: '<b>A</b>', away: 'B', recommendations: wide };
assert.doesNotMatch(h.renderMarketExplorer(odd, { open: 'home_corners', line: {} }), /<b>A<\/b>/);

// The board card and Most likely of a wide read keep their look; Most likely names the new market
const ml = h.renderRecommendations(fx);
assert.match(text(ml), /Double chance Chelsea or draw/);
assert.doesNotMatch(ml, /double_chance</);

// The board counts the bets listed at the top: Spix's picks and value picks (D164).
const boardWide = text(h.renderRecsBoardCard(fx, "", ""));
assert.match(boardWide, /\b3 suggestions\b/, "first-half goals, corners and double chance");
const noNewInMl = { ...fx, recommendations: { ...wide, most_likely: wide.most_likely.filter(o => o.market === 'corners') } };
assert.match(text(h.renderRecsBoardCard(noNewInMl, "", "")), /\b1 suggestion\b/, "a More likely mark is not a suggestion");

console.log('test_new_markets_display_web: ok');
