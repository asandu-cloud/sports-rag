// The Fixtures tab's panel (D144): what opens when a match is tapped. Its tabs by the match's state; Summary after
// kickoff (goals and cards by minute, Spix's picks graded with the reason in one line, the referee and line-ups);
// Spix's read before kickoff (chances, figures, Spix's picks with their verdict and Add); the called-off and
// moved notes. Chelsea 2–1 Crystal Palace (2 Dec) and Tottenham v Fulham (3 Dec) are real, from the approved mockup.
const assert = require('node:assert/strict');
// The tab shows the reader's own time; these tests read it as a reader in London would.
process.env.TZ = 'Europe/London';
const fs = require('node:fs');
const path = require('node:path');
const STATIC = path.join(__dirname, '../web_app/static');
const app = fs.readFileSync(path.join(STATIC, 'app.js'), 'utf8');
// The chance and verdict wording lives in app.js, which loads first on the page.
const words = app.slice(app.indexOf('function chancePercent'), app.indexOf('// A long shot says so once'));
assert.ok(words.includes('function chanceText'));
const source = fs.readFileSync(path.join(STATIC, 'fixtures-tab.js'), 'utf8');
const load = spixLineups => Function('spixLineups', words + source
  + 'return { fxTabs, fxWhy, fxSummary, fxRead, fxPanel, fxShort, fxStats, fxMove, fxPrices, fxSpark, fxForm, fxH2H, FX_TAB_BODIES };')(spixLineups);
const fx = load(undefined);
const text = html => html.replace(/<[^>]+>/g, ' ').replace(/&#39;/g, "'").replace(/&amp;/g, '&').replace(/&quot;/g, '"')
  .replace(/\s+/g, ' ').trim();

const ev = (minute, extra, type, side, player) => ({ minute, extra, type, side, player });
const chelsea = {
  event_id: '1557490', league: 'EPL', kickoff: '2026-12-02T19:30:00+00:00',
  home: { name: 'Chelsea', team_id: 49, logo: null }, away: { name: 'Crystal Palace', team_id: 52, logo: null },
  status: 'FT', elapsed: 90, extra: null, goals: { home: 2, away: 1 }, red_cards: { home: 0, away: 0 }, lineups_confirmed: true,
  read: null, picks: [
    { label: 'Under 11.5 corners', market: 'corners', side: 'under', line: 11.5, chance: 0.69, price_shown: 1.37, verdict: null, result: 'miss' },
    { label: 'Over 2.5 goals', market: 'goals', side: 'over', line: 2.5, chance: 0.64, price_shown: 1.5, verdict: null, result: 'hit' },
    { label: 'Crystal Palace +1.5', market: 'spreads', side: 'away', line: 1.5, chance: 0.64, price_shown: 1.5, verdict: null, result: 'hit' }],
  events: [ev(28, null, 'yellow', 'a', 'Adam Wharton'), ev(43, null, 'yellow', 'a', 'Chris Richards'), ev(49, null, 'goal', 'a', 'Jean-Philippe Mateta'),
    ev(68, null, 'yellow', 'h', 'Moisés Caicedo'), ev(86, null, 'yellow', 'a', 'Ben Chilwell'), ev(90, null, 'yellow', 'a', 'Jørgen Strand Larsen'),
    ev(90, 4, 'goal', 'h', 'Levi Colwill'), ev(90, 6, 'goal', 'h', 'Estêvão')],
  stats: { home: { possession: 0.73, xg: 1.87, shots: 24, shots_on: 10, shots_inside_box: 14, corners: 12, fouls: 4, yellow: 1, red: 0, offsides: 2, saves: 1 },
    away: { possession: 0.27, xg: 1.2, shots: 9, shots_on: 2, shots_inside_box: 5, corners: 1, fouls: 12, yellow: 4, red: 0, offsides: 2, saves: 8 } },
  prices: { markets: null, history: [], as_of: null, frozen: true },
};
const research = { referee: { name: 'Thomas Kirk', matches: 7, cards_per_match: 4.4, league_cards_per_match: 4.2 },
  lineups: { status: 'confirmed', checked_at: '2026-12-02T19:16:19+00:00' } };

const spurs = {
  ...chelsea, event_id: '1557496', kickoff: '2026-12-03T20:00:00+00:00', home: { name: 'Tottenham', team_id: 47, logo: null },
  away: { name: 'Fulham', team_id: 36, logo: null }, status: 'NS', elapsed: null, goals: { home: null, away: null }, lineups_confirmed: false,
  events: [], stats: null,
  read: { read_at: '2026-12-03T08:53:11+00:00', status: 'preliminary', result: { home: 0.5498, draw: 0.2516, away: 0.1986 },
    goals: { home: 1.7, away: 1.0, total: 2.7 }, btts_yes: 0.5019, corners_expected: 10.7, cards_expected: 4.1 },
  picks: [
    { label: 'Under 12.5 corners', market: 'corners', side: 'under', line: 12.5, chance: 0.73, price_shown: 1.3, verdict: 'Two of the three groups agree.', result: null },
    { label: 'Under 3.5 goals', market: 'goals', side: 'under', line: 3.5, chance: 0.72, price_shown: 1.35, verdict: 'All three groups agree.', result: null },
    { label: 'Fulham +1.5', market: 'spreads', side: 'away', line: 1.5, chance: 0.71, price_shown: 1.39, verdict: 'All three groups agree.', result: null }],
};
const spursResearch = { referee: { name: 'Paul Tierney', matches: 8, cards_per_match: 3.9, league_cards_per_match: 4.2 },
  lineups: { status: 'not_out_yet', checked_at: null } };

// The tabs by state.
assert.deepEqual(fx.fxTabs(chelsea), ['Summary', 'Stats', 'Prices', 'Form', 'Line-ups']);
assert.deepEqual(fx.fxTabs({ ...chelsea, status: '2H', elapsed: 60 }), ['Summary', 'Stats', 'Prices', 'Form', 'Line-ups']);
assert.deepEqual(fx.fxTabs(spurs), ["Spix's read", 'Prices', 'Form', 'Line-ups']);
assert.deepEqual(fx.fxTabs({ ...spurs, status: 'PST' }), ['Summary', 'Form']);

// Why a pick won or lost, in one line.
assert.equal(fx.fxWhy(chelsea.picks[0], chelsea), '13 corners');
assert.equal(fx.fxWhy(chelsea.picks[1], chelsea), '3 goals');
assert.equal(fx.fxWhy(chelsea.picks[2], chelsea), 'Palace lost by 1');
assert.equal(fx.fxWhy({ label: 'Chelsea -1.5', market: 'spreads', side: 'home', line: -1.5 }, chelsea), 'Chelsea won by 1');
assert.equal(fx.fxWhy({ label: 'Both teams to score', market: 'btts', side: 'yes' }, chelsea), 'Both scored');
assert.equal(fx.fxWhy({ label: 'Chelsea', market: 'moneyline', side: 'home' }, chelsea), 'Chelsea won 2–1');
assert.equal(fx.fxWhy(chelsea.picks[0], { ...chelsea, stats: null }), '', 'no corners figure, no line');
assert.equal(fx.fxWhy(chelsea.picks[1], { ...chelsea, goals: { home: 1, away: 0 } }), '1 goal');
// The new markets (D158): the same facts the pick was graded on. The half-time score and the cards come from the
// payload's own fields, since the panel's events leave out reds cancelled by VAR; without them, no line.
const facts = { ...chelsea, half_time: { home: 0, away: 0 }, cards: { home: 1, away: 4 } };
const why = (market, detail = facts) => fx.fxWhy({ market, side: 'home', line: 0.5 }, detail);
assert.equal(why('double_chance'), 'Chelsea won 2–1');
assert.equal(why('home_goals'), 'Chelsea scored 2');
assert.equal(why('away_goals', { ...facts, goals: { home: 2, away: 0 } }), "Palace didn't score");
assert.equal(why('home_corners'), 'Chelsea had 12 corners');
assert.equal(why('away_corners'), 'Palace had 1 corner');
assert.equal(why('corners_spreads'), 'Corners: Chelsea 12, Palace 1');
assert.equal(why('h1_goals'), 'No first-half goals');
assert.equal(why('h2_goals'), '3 second-half goals');
assert.equal(why('h1_goals', { ...facts, half_time: { home: 1, away: 0 } }), '1 first-half goal');
assert.equal(why('h1_moneyline'), 'First half drawn 0–0');
assert.equal(why('h2_moneyline'), 'Chelsea won the second half 2–1');
assert.equal(why('h1_moneyline', { ...facts, half_time: { home: 0, away: 1 } }), 'Palace won the first half 0–1', 'home goals first, as at full time');
assert.equal(why('cards'), "5 cards on Spix's count");
assert.equal(why('home_cards'), "Chelsea had 1 card on Spix's count");
assert.equal(why('away_cards'), "Palace had 4 cards on Spix's count");
assert.equal(why('cards_spreads'), "Cards on Spix's count: Chelsea 1, Palace 4");
for (const market of ['h1_goals', 'h2_goals', 'h1_moneyline', 'h2_moneyline', 'cards', 'home_cards', 'away_cards', 'cards_spreads'])
  assert.equal(why(market, chelsea), '', `${market}: no figure in the payload, no line`);
for (const market of ['home_corners', 'away_corners', 'corners_spreads']) assert.equal(why(market, { ...facts, stats: null }), '');
assert.equal(fx.fxShort('Manchester United'), 'Man United');

// Summary after full time: newest first, the picks graded with their reason, the referee and line-ups.
const summary = text(fx.fxSummary(chelsea, research));
assert.ok(summary.indexOf("90+6'") < summary.indexOf("49'"), 'newest first');
assert.match(summary, /Estêvão/);
assert.match(summary, /Colwill/, 'a surname for a long name');
assert.match(summary, /Lost Under 11\.5 corners 13 corners/);
assert.match(summary, /Won Over 2\.5 goals 3 goals/);
assert.match(summary, /Won Crystal Palace \+1\.5 Palace lost by 1/);
assert.match(summary, /2 of 3 won/);
assert.match(summary, /\d+% chance before kickoff/);
assert.doesNotMatch(summary, /about \d+ in \d+/);
assert.match(summary, /Thomas Kirk 4\.4 cards a match in 7; league 4\.2/);
assert.match(summary, /Confirmed 19:16/);
// After kickoff, line-ups that never came are left out rather than "not named yet".
assert.doesNotMatch(text(fx.fxSummary(chelsea, { ...research, lineups: { status: 'unavailable', checked_at: null } })), /Line-ups/);
// Half grades and a push use the board's words; a pick not graded yet shows no grade.
const graded = text(fx.fxSummary({ ...chelsea, picks: [{ ...chelsea.picks[0], result: 'half_hit' }, { ...chelsea.picks[1], result: 'push' },
  { ...chelsea.picks[2], result: null }] }, research));
assert.match(graded, /Half won Under 11\.5/);
assert.match(graded, /Stake back Over 2\.5/);
assert.doesNotMatch(graded, /(Won|Lost) Crystal Palace/);
// Live, before any event; and without research data.
assert.match(text(fx.fxSummary({ ...chelsea, status: '1H', elapsed: 9, goals: { home: 0, away: 0 }, events: [], picks: chelsea.picks.map(p => ({ ...p, result: null })) }, null)),
  /No goals or cards yet\./);

// Spix's read before kickoff: chances, figures, picks with verdicts and Add.
const readHtml = fx.fxRead(spurs, spursResearch, new Set());
const read = text(readHtml);
assert.match(read, /Tottenham 55% Draw 25% Fulham 20%/);
assert.match(read, /Goals expected 2\.7 Tottenham 1\.7, Fulham 1\.0/);
assert.match(read, /Both teams score 50% chance Corners/);
assert.match(read, /Corners expected 10\.7/);
assert.match(read, /Cards expected 4\.1 referee Paul Tierney/);
assert.match(read, /Under 12\.5 corners 73% chance · Most past matches back this bet\. 1\.30 Add/);
assert.match(read, /Under 3\.5 goals 72% chance · Past matches back this bet\./);
assert.doesNotMatch(read, /% chance · \d+%/);
assert.equal((readHtml.match(/data-fx-add="\d"/g) || []).length, 3);
assert.match(read, /Preliminary read, 08:53/);
// The backend's read time has no zone and is UTC: a July read at 14:05 UTC is 15:05 in London.
assert.match(text(fx.fxRead({ ...spurs, read: { ...spurs.read, read_at: '2026-07-03T14:05:00.123' } }, spursResearch, new Set())), /Preliminary read, 15:05/);
assert.match(read, /Line-ups Not named yet/);
// The list's name (D163), and the line when there is none.
assert.match(readHtml, /<h5>Spix's picks<\/h5>/);
assert.match(text(fx.fxRead({ ...spurs, picks: [] }, spursResearch, new Set())), /Spix's picks No Spix's picks for this match\./);
const added = fx.fxRead(spurs, spursResearch, new Set([1]));
assert.match(added, /data-fx-add="1"[^>]*>Added ✓/);
assert.match(text(added), /1 in your slip\. Switch on "Follow these legs" there/);
assert.match(text(fx.fxRead({ ...spurs, read: null, picks: [] }, spursResearch, new Set())), /Spix's read for this match is not out yet\./);

// The whole panel: head, tab bar with the chosen tab, body; the called-off and moved notes; escaping.
const panel = fx.fxPanel(spurs, "Spix's read", spursResearch, { added: new Set(), day: '2026-12-03' });
assert.match(text(panel), /^Premier League · Thu 3 Dec Tottenham 20:00 Fulham Spix's read Prices Form Line-ups/);
assert.match(panel, /role="tab" aria-selected="true"[^>]*data-fx-tab="Spix's read"/);
const ft = fx.fxPanel(chelsea, 'Summary', research, { added: new Set(), day: '2026-12-02' });
assert.match(text(ft), /^Premier League · Wed 2 Dec · Full time Chelsea 2 – 1 Crystal Palace Summary/);
const off = text(fx.fxPanel({ ...spurs, status: 'PST' }, 'Summary', spursResearch, { added: new Set(), day: '2026-12-03' }));
assert.match(off, /Called off: most bookmakers void this bet\./);
assert.match(text(fx.fxPanel({ ...chelsea, status: 'INT', elapsed: 40 }, 'Summary', research, { added: new Set(), day: '2026-12-02' })),
  /Play stopped\. Bets stand while it can resume\./);
assert.match(text(fx.fxPanel({ ...spurs, kickoff: '2026-12-05T15:00:00+00:00' }, "Spix's read", spursResearch, { added: new Set(), day: '2026-12-03' })),
  /This match moved to Sat 5 Dec\./);
assert.match(fx.fxPanel({ ...spurs, home: { name: 'A<b>' } }, 'Prices', null, { added: new Set(), day: '2026-12-03' }), /A&lt;b&gt;/);

// ----- Stats and Prices (task 4) -----
const o = (middle, first, books = 9) => ({ middle, best: middle, books, first, first_at: '2026-11-23T16:20:16+00:00' });
const chelseaPrices = { result: { home: { middle: 1.6, best: 1.65, books: 9 }, draw: { middle: 4.4, best: 4.67, books: 9 }, away: { middle: 5.0, best: 5.29, books: 9 } },
  markets: { result: { home: o(1.6, 1.635), draw: o(4.4, 4.295), away: o(5.0, 4.6) },
    goals: { line: 2.5, over: o(1.52, 1.5, 7), under: o(2.54, 2.55, 7) }, btts: { yes: o(1.55, 1.52, 7), no: o(2.3, 2.4, 7) },
    corners: { line: 9.5, over: o(1.76, 1.76, 6), under: o(2.01, 2.01, 6) } },
  history: [{ at: '2026-11-23T16:20:16+00:00', home: 1.635, draw: 4.295, away: 4.6 }, { at: '2026-11-28T09:00:00+00:00', home: 1.62, draw: 4.35, away: 4.8 },
    { at: '2026-12-02T18:00:15+00:00', home: 1.6, draw: 4.4, away: 5.0 }],
  as_of: '2026-12-02T18:00:15+00:00', frozen: true };
const che = { ...chelsea, prices: chelseaPrices };

// Stats: two-sided rows in a fixed order; possession as a percentage, xG to two places; a row both sides lack is left out.
const stats = text(fx.fxStats(che.stats, 'Chelsea', 'Crystal Palace'));
assert.match(stats, /^Match stats 73% Possession 27% 1\.87 Expected goals 1\.20 24 Shots 9 10 Shots on target 2 14 Shots in the box 5 12 Corners 1 4 Fouls 12 1 Yellow cards 4 2 Offsides 2 1 Goalkeeper saves 8/);
assert.match(stats, /Chelsea left, Crystal Palace right\./);
assert.doesNotMatch(text(fx.fxStats({ home: { ...che.stats.home, offsides: null }, away: { ...che.stats.away, offsides: null } }, 'A', 'B')), /Offsides/);
assert.match(text(fx.fxStats(null, 'A', 'B')), /Stats appear here once the match starts\./);
assert.match(fx.fxStats(che.stats, 'Chelsea', 'Crystal Palace'), /style="--v:73\.0%"/);

// A price's move: shortened (down), drifted (up), or no change under half a cent.
assert.deepEqual(fx.fxMove(1.64, 1.60), { cls: 'dn', text: '▼ 0.04' });
assert.deepEqual(fx.fxMove(4.60, 5.00), { cls: 'up', text: '▲ 0.40' });
assert.deepEqual(fx.fxMove(1.76, 1.762), { cls: 'eq', text: 'no change' });
assert.deepEqual(fx.fxMove(null, 1.5), { cls: 'eq', text: '' });

// Prices after full time: the price before kickoff, the first seen, the move, and the outcome that came in marked.
const prices = fx.fxPrices(che);
const pt = text(prices);
assert.match(pt, /Result First Before KO Move ✓ Chelsea 1\.64 1\.60 ▼ 0\.04 Draw 4\.29 4\.40 ▲ 0\.11 Crystal Palace 4\.60 5\.00 ▲ 0\.40/);
assert.match(pt, /Goals 2\.5 First Before KO Move ✓ Over 2\.5 1\.50 1\.52 ▲ 0\.02 Under 2\.5 2\.55 2\.54 ▼ 0\.01/);
assert.match(pt, /Both teams to score First Before KO Move ✓ Yes/);
assert.match(pt, /Corners 9\.5 First Before KO Move ✓ Over 9\.5 1\.76 1\.76 no change/, '13 corners: over 9.5 came in');
assert.equal((prices.match(/class="fx-mv-row won"/g) || []).length, 4);
assert.match(pt, /The middle price across 9 bookmakers\. First seen 23 Nov at 16:20; last update before kickoff 2 Dec at 18:00\./);
assert.match(pt, /▼ shortened: the bookmakers think it more likely\. ▲ drifted: less likely\./);
assert.doesNotMatch(pt, /closing/i);
// Before kickoff: "Now", the latest update, nothing marked.
const spursP = text(fx.fxPrices({ ...spurs, prices: { ...chelseaPrices, frozen: false, as_of: '2026-12-03T12:19:17+00:00' } }));
assert.match(spursP, /Result First Now Move Tottenham 1\.64 1\.60/);
assert.match(spursP, /latest 3 Dec at 12:19\./);
assert.doesNotMatch(spursP, /✓/);
// A market the bookmakers have not priced is left out; no prices at all says so.
assert.doesNotMatch(text(fx.fxPrices({ ...che, prices: { ...chelseaPrices, markets: { ...chelseaPrices.markets, corners: null } } })), /Corners/);
assert.match(text(fx.fxPrices({ ...che, prices: { result: null, markets: null, history: [], as_of: null, frozen: false } })), /No prices for this match yet\./);

// The result-price chart: one line per outcome; nothing with under two points.
const spark = fx.fxSpark(chelseaPrices.history, 'Chelsea', 'Crystal Palace');
assert.equal((spark.match(/<polyline/g) || []).length, 3);
assert.match(text(spark), /Chelsea Draw Palace/);
assert.equal(fx.fxSpark(chelseaPrices.history.slice(0, 1), 'A', 'B'), '');
assert.equal(fx.fxSpark([], 'A', 'B'), '');
// The panel's tabs draw them.
assert.match(text(fx.fxPanel(che, 'Stats', research, { day: '2026-12-02' })), /73% Possession 27%/);
assert.match(text(fx.fxPanel(che, 'Prices', research, { day: '2026-12-02' })), /Result prices over time/);

// ----- Form and Line-ups (task 5), from the Research Area's match route (real values, 2 Dec) -----
const lm = (date, venue, name, gf, ga) => ({ date: `${date}T15:00:00+00:00`, venue, opponent: { name }, goals_for: gf, goals_against: ga });
const form = {
  teams: {
    home: { last_matches: [lm('2026-09-06', 'away', 'Arsenal', 1, 2), lm('2026-09-12', 'home', 'Hull City', 2, 2), lm('2026-09-18', 'away', 'Brentford', 0, 3),
      lm('2026-10-10', 'home', 'Bournemouth', 5, 1), lm('2026-10-17', 'away', 'Everton', 2, 0), lm('2026-10-24', 'home', 'Tottenham', 0, 2),
      lm('2026-10-31', 'home', 'Manchester United', 2, 0), lm('2026-11-08', 'away', 'Sunderland', 0, 1), lm('2026-11-21', 'home', 'Leeds', 1, 4),
      lm('2026-11-27', 'away', 'Nottingham Forest', 2, 3), lm('2026-12-02', 'home', 'Crystal Palace', 2, 1)] },
    away: { last_matches: [lm('2026-11-21', 'away', 'Coventry', 2, 3), lm('2026-11-26', 'home', 'Real Sociedad', 2, 1), lm('2026-11-29', 'home', 'Hull City', 2, 3)] },
  },
  h2h: [
    { date: '2026-01-25T15:00:00+00:00', home: { name: 'Crystal Palace' }, away: { name: 'Chelsea' }, score: { home: 1, away: 3 }, corners: 9, cards: 7 },
    { date: '2025-08-17T15:00:00+00:00', home: { name: 'Chelsea' }, away: { name: 'Crystal Palace' }, score: { home: 0, away: 0 }, corners: 13, cards: 5 },
    { date: '2025-01-04T15:00:00+00:00', home: { name: 'Crystal Palace' }, away: { name: 'Chelsea' }, score: { home: 1, away: 1 }, corners: 12, cards: 2 },
    { date: '2024-09-01T15:00:00+00:00', home: { name: 'Chelsea' }, away: { name: 'Crystal Palace' }, score: { home: 1, away: 1 }, corners: 8, cards: 6 },
    { date: '2024-02-12T15:00:00+00:00', home: { name: 'Crystal Palace' }, away: { name: 'Chelsea' }, score: { home: 1, away: 3 }, corners: 8, cards: 4 },
    { date: '2023-12-27T15:00:00+00:00', home: { name: 'Chelsea' }, away: { name: 'Crystal Palace' }, score: { home: 2, away: 1 }, corners: 7, cards: 5 }],
};
// Form going in: the match itself is left out; newest first; the last 10's tally.
const formText = text(fx.fxForm(form, che));
assert.match(formText, /Chelsea Last 10: 3W 1D 6L L @ Nott'm Forest 2–3 L Leeds 1–4 L @ Sunderland 0–1 W Man United 2–0 L Tottenham 0–2/);
assert.doesNotMatch(formText, /Crystal Palace 2–1/, 'the match itself is not form going in');
assert.match(formText, /Crystal Palace Last 3: 1W 0D 2L L Hull City 2–3 W Real Sociedad 2–1 L @ Coventry 2–3/);
assert.equal((fx.fxForm(form, che).match(/class="r [WDL]"/g) || []).length, 8, '5 chips and 3 chips');
// Head to head: the meetings, the tally from the panel's home side, corners and cards.
const h2h = text(fx.fxH2H(form, che));
assert.match(h2h, /Head to head · Chelsea 3, Palace 0, 3 drawn/);
assert.match(h2h, /25 Jan 26 Palace 1–3 Chelsea/);
assert.match(h2h, /1 Sep 24 Chelsea 1–1 Palace/, 'fixed month names, not the browser\'s "Sept"');
assert.match(h2h, /Corners in these meetings: 9, 13, 12, 8, 8, 7\. Cards: 7, 5, 2, 6, 4, 5\./);
assert.match(text(fx.fxH2H({ ...form, h2h: [] }, che)), /No meetings since 2023\./);
// The Form tab while the research data loads, and when it is not there.
assert.match(text(fx.FX_TAB_BODIES.Form(che, undefined)), /Loading form and head to head…/);
assert.match(text(fx.FX_TAB_BODIES.Form(che, null)), /Form and head to head are not available for this match\./);
// Line-ups: the shared line-ups section (lineups.js) draws them; without it, or without a block, one plain line.
assert.match(text(fx.FX_TAB_BODIES['Line-ups'](che, { lineups: null })), /Line-ups come about an hour before kickoff\./);
const seen = [];
const withLu = load((match, opts) => { seen.push([match, opts]); return '<div class="lu">eleven</div>'; });
assert.equal(withLu.FX_TAB_BODIES['Line-ups'](che, research), '<div class="lu">eleven</div>');
assert.equal(seen[0][0], research);
assert.deepEqual(seen[0][1], { events: che.events }, "the match's goals and cards go on the players' discs");

console.log('fixtures tab panel: ok');
