// The Fixtures tab's Prices (D176, owner 30 Dec): 19 markets and their lines, one chart, drop-downs, and every price at any
// moment before kickoff. The real archive of Tottenham v Brighton (29 Dec), Manchester United v Sunderland (30 Dec, still
// to come) and Manchester United v Nottingham Forest (27 Dec, 2–0, corners 7–2, cards 2–2), in D177's shape.
const assert = require('node:assert/strict');
process.env.TZ = 'Europe/Bucharest';
const fs = require('node:fs');
const path = require('node:path');
const STATIC = path.join(__dirname, '../web_app/static'), read = file => fs.readFileSync(path.join(STATIC, file), 'utf8');
const fp = Function('window', `${read('fixture-prices.js')}${read('fixtures-tab.js')}
  return { fpBook, fpFirst, fpMainLine, fpMainBet, fpBiggest, fpDecided, fpName, fpAt, fpChart, fpScale, fpNearest, fpFresh, fpTab, fpLines, fpControl, fpSides, FP_MARKETS, fixturesTab };`)({ innerHeight: 500 });
const text = html => html.replace(/<[^>]+>/g, ' ').replace(/&#39;/g, "'").replace(/&amp;/g, '&').replace(/\s+/g, ' ').replace(/ ([.,:])/g, '$1').trim();
const answers = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures/fixture_prices.json'), 'utf8'));
const team = name => ({ name }), books = Object.fromEntries(Object.entries(answers).map(([k, v]) => [k, fp.fpBook(v)]));
const live = { status: '2H', home: team('Tottenham'), away: team('Brighton'), goals: { home: 1, away: 1 }, half_time: { home: 1, away: 0 } };
const done = { status: 'FT', home: team('Manchester United'), away: team('Nottingham Forest'), goals: { home: 2, away: 0 }, half_time: { home: 0, away: 0 }, stats: { home: { corners: 7 }, away: { corners: 2 } }, cards: { home: 2, away: 2 } };
const next = { status: 'NS', home: team('Manchester United'), away: team('Sunderland'), goals: { home: null, away: null } };

// A list holds changes only: the last entry stands until the next, and nothing stands before the first.
const small = fp.fpBook({ times: ['a', 'b', 'c', 'd'], markets: { btts: { '': { yes: [[1, 1.8, 1.7, 1.9, 2], [3, 1.6, 1.5, 1.7, 5]], no: [[1, 2, 1.9, 2.1, 2]] } }, goals: { 2.5: { over: [[0, 2, 2, 2, 1]] } }, unknown: { '': {} } } });
assert.deepEqual(small.markets.btts[''].yes, [null, [1.8, 1.7, 1.9, 2], [1.8, 1.7, 1.9, 2], [1.6, 1.5, 1.7, 5]]);
assert.deepEqual(Object.keys(small.markets), ['btts'], 'a line with one side missing, and a market the page does not know, are left out');
assert.deepEqual(fp.fpBook(null), { times: [], markets: {}, kickoff: undefined, frozen: false });
// The first price waits for three bookmakers, or as many as ever priced the bet.
assert.equal(fp.fpFirst(small.markets.btts[''].yes).i, 3); assert.equal(fp.fpFirst(small.markets.btts[''].no).i, 1);
assert.equal(fp.fpAt(small.markets.btts[''].yes, 1), null, 'no price before the first one');
assert.deepEqual([fp.fpAt(books.live.markets.moneyline[''].away, 34).first, fp.fpAt(books.live.markets.moneyline[''].away, 34).move], [2.62, 'down']);
assert.equal(fp.fpAt([[1.751, 1, 2, 5], [1.749, 1, 2, 5]], 1).move, '', 'a move the reader cannot see is none');

// All 19 markets of the three matches, each with a main line two sides of which are close.
for (const [key, book] of Object.entries(books)) {
  assert.equal(Object.keys(book.markets).length, 19, key); assert.ok(book.times.length >= 27);
  for (const market of fp.FP_MARKETS) assert.ok(book.markets[market][fp.fpMainLine(book, market)], `${key} ${market}`);
}
assert.equal(fp.fpMainLine(books.live, 'goals'), '2.5'); assert.deepEqual(fp.fpLines(books.live, 'spreads'), ['-2.5', '-1.5', '-0.5', '0', '0.5', '1.5', '2.5']);
assert.equal(fp.fpMainBet(books.live, 'moneyline').side, 'away', 'the side that shortened most');
assert.equal(fp.fpName(live, fp.fpBiggest(books.live)), 'Brighton over 1.5 goals'); assert.equal(fp.fpBiggest(fp.fpBook({})), null);

// The bets in words.
const name = (market, line, side) => fp.fpName(done, { market, line, side });
assert.deepEqual([name('goals', '2.5', 'over'), name('h1_goals', '0.5', 'under'), name('home_corners', '4.5', 'over'), name('spreads', '-1.5', 'home'), name('spreads', '-1.5', 'away'), name('spreads', '0', 'away'), name('cards_spreads', '0.5', 'away'), name('h2_moneyline', '', 'draw'), name('double_chance', '', 'draw_away'), name('btts', '', 'no')],
  ['Over 2.5 goals', 'Under 0.5 goals in the 1st half', 'Man United over 4.5 corners', 'Man United −1.5', "Nott'm Forest +1.5", "Nott'm Forest, draw no bet", "Nott'm Forest −0.5 cards", 'Draw in the 2nd half', "Nott'm Forest or draw", 'Not both teams to score']);

// What the score has decided. During the match: goals only, and only what can no longer change.
const at = (detail, market, line, side) => fp.fpDecided(detail, market, line, side);
assert.deepEqual([at(live, 'goals', '1.5', 'over'), at(live, 'goals', '1.5', 'under'), at(live, 'goals', '2.5', 'over'), at(live, 'goals', '2.5', 'under')], ['in', 'out', null, null]);
assert.deepEqual([at(live, 'btts', '', 'yes'), at(live, 'btts', '', 'no'), at(live, 'moneyline', '', 'draw'), at(live, 'spreads', '0.5', 'home')], ['in', 'out', null, null]);
assert.deepEqual([at(live, 'h1_goals', '0.5', 'over'), at(live, 'h1_goals', '1.5', 'under'), at(live, 'h1_moneyline', '', 'home'), at(live, 'h2_goals', '0.5', 'over'), at(live, 'h2_goals', '1.5', 'under')], ['in', 'in', 'in', 'in', null]);
assert.equal(at({ ...live, half_time: null }, 'h1_goals', '0.5', 'over'), null, 'an unknown half-time score marks nothing');
const early = { ...live, status: '1H', half_time: null }; assert.deepEqual([at(early, 'h1_goals', '1.5', 'over'), at(early, 'h1_goals', '2.5', 'under'), at(early, 'h2_goals', '0.5', 'over')], ['in', null, null]);
const pause = { ...early, status: 'HT' }; assert.deepEqual([at(pause, 'h1_goals', '2.5', 'under'), at(pause, 'h1_moneyline', '', 'draw'), at(pause, 'h2_goals', '0.5', 'over')], ['in', 'in', null]);
assert.equal(at({ ...live, stats: done.stats }, 'corners', '4.5', 'over'), null, 'corners wait for full time');
// At full time everything known; a handicap of 0 is neither when level; unknown corners or cards stay open.
assert.deepEqual([at(done, 'moneyline', '', 'home'), at(done, 'double_chance', '', 'draw_away'), at(done, 'spreads', '-1.5', 'home'), at(done, 'spreads', '-1.5', 'away'), at(done, 'spreads', '-2.5', 'home'), at(done, 'spreads', '-2.5', 'away')], ['in', 'out', 'in', 'out', 'out', 'in']);
assert.deepEqual([at(done, 'corners', '8.5', 'over'), at(done, 'corners', '9.5', 'over'), at(done, 'away_corners', '1.5', 'over'), at(done, 'corners_spreads', '-4.5', 'home'), at(done, 'cards', '3.5', 'over'), at(done, 'cards_spreads', '0', 'home')], ['in', 'out', 'in', 'in', 'in', null]);
assert.equal(at({ ...done, stats: null, cards: null }, 'corners', '8.5', 'over'), null); assert.equal(at({ ...done, cards: null }, 'cards', '3.5', 'over'), null);
// Bets settle on 90 minutes: nothing is marked in or after extra time, nor before kickoff.
for (const status of ['ET', 'BT', 'P', 'AET', 'PEN', 'NS', 'PST', 'SUSP', 'AWD']) assert.equal(at({ ...done, status }, 'goals', '1.5', 'over'), null, status);
// Never both sides in, and each two-sided bet has a winner once it is decided.
for (const market of fp.FP_MARKETS) for (const line of fp.fpLines(books.done, market)) {
  const states = fp.fpSides(market).map(side => at(done, market, line, side)), won = states.filter(s => s === 'in').length;
  assert.equal(won, states.includes(null) ? 0 : market === 'double_chance' ? 2 : 1, `${market} ${line} ${states}`);
}

// The tab: the biggest move charted, six closed rows, then one open at a time.
const tab = (detail, book, more) => { const view = { ...fp.fpFresh(book), ...more }; return fp.fpTab(detail, { book, view }); };
const shut = tab(live, books.live), words = text(shut);
assert.match(words, /^Brighton over 1\.5 goals shortened 2\.35 to 2\.00 Biggest move\. Middle of 7 bookmakers, 1\.95 to 2\.09 /);
assert.match(words, /Kickoff 2\.00 Prices before kickoff Tue 29 Dec, 20:00 Replay Result Brighton to win 2\.62 2\.35 Goals Over 2\.5 goals 1\.91 1\.7\d Both teams score Yes .* Handicap Brighton, draw no bet .* Corners .* Cards /);
assert.equal((shut.match(/class="fp-head"/g) || []).length, 6); assert.doesNotMatch(shut, /fp-cell|<select/); assert.match(words, /Already in\. Shortened: more likely\. Drifted: less likely\.$/);
const goals = tab(live, books.live, { open: 'goals' });
assert.deepEqual([...goals.matchAll(/class="li">([\d.]+)</g)].map(m => m[1]), ['0.5', '1.5', '2.5', '3.5', '4.5'], 'five lines around the main one');
assert.match(goals, /Show all 8 lines/); assert.equal((goals.match(/<option/g) || []).length, 5); assert.match(goals, /<option value="home_goals">Tottenham</);
assert.equal((tab(live, books.live, { open: 'goals', all: { goals: true } }).match(/class="li"/g) || []).length, 8);
assert.equal((goals.match(/fp-cell in"/g) || []).length, 2); assert.equal((goals.match(/fp-cell out"/g) || []).length, 2);
assert.match(text(tab(next, books.next, { open: 'handicap' })), /Prices now .* Man United Sunderland −2\.5 .* \+2\.5 /); assert.doesNotMatch(tab(next, books.next), /Already in|Came in|<select/);
assert.match(text(tab(done, books.done, { open: 'result' })), /Full match Double chance 1st half 2nd half Man United 2\.10 1\.98 Draw .* Came in\./);
// Another moment: every price is the one of then, and a way back.
const back = tab(live, books.live, { at: 0, open: 'result', bet: { market: 'moneyline', line: '', side: 'away' }, biggest: false });
assert.match(text(back), /^Brighton to win unchanged at 2\.62 .* Sun 20 Dec, 06:10 Back to kickoff Replay .* Tottenham 2\.62 2\.62 Draw 3\.30 3\.30 Brighton 2\.62 2\.62 /);
assert.match(text(tab(live, books.live, { at: 0, open: 'cards' })), /Cards .* – /, 'cards had no price then');
// The chart: one line and its band, a result's other two behind it, a slider for the moment.
const chart = (bet, i) => fp.fpChart(live, books.live, bet, i), result = chart({ market: 'moneyline', line: '', side: 'away' }, 34);
assert.equal((result.match(/class="oth"/g) || []).length, 2); assert.equal((chart({ market: 'goals', line: '2.5', side: 'over' }, 34).match(/class="oth"/g) || []).length, 0);
assert.match(result, /role="slider"[^>]*aria-valuemax="34" aria-valuenow="34" aria-valuetext="Tue 29 Dec, 20:00"/);
for (const [key, book] of Object.entries(books)) for (const market of fp.FP_MARKETS) for (const line of fp.fpLines(book, market)) for (const side of fp.fpSides(market)) for (const i of [0, 9, book.times.length - 1]) {
  assert.doesNotMatch(fp.fpChart({ live, done, next }[key], book, { market, line, side }, i), /NaN|undefined|Infinity/, `${key} ${market} ${line} ${side} ${i}`);
}
const X = fp.fpScale(books.live); assert.equal(fp.fpNearest(books.live, 0), 0); assert.equal(fp.fpNearest(books.live, 400), 34); assert.equal(fp.fpNearest(books.live, X(new Date(books.live.times[12]).getTime())), 12);
// One update only: no replay and no slider, but the prices show.
const one = fp.fpBook({ ...answers.next, times: answers.next.times.slice(0, 1) }); assert.doesNotMatch(tab(next, one), /data-fp-play|role="slider"|NaN/);
// Loading, failed, and a match nothing is archived for.
assert.match(fp.fpTab(live, undefined), /Loading prices/); assert.match(fp.fpTab(live, null), /could not load.*data-fp-retry/); assert.match(tab(live, fp.fpBook({ times: [], markets: {} })), /No prices for this match yet/);
assert.doesNotMatch(tab({ ...live, away: team('<b>x') }, books.live, { open: 'goals' }), /<b>x/);

// The clicks: opening a row charts its main bet; a menu and a price change the chart; the last update is "now".
const state = { book: books.live, view: fp.fpFresh(books.live) }, drawn = [], scrolls = [];
global.getComputedStyle = () => ({ position: 'sticky' });
// A 600px panel at 100, partly below a 500px window; the chart (230) sticks under the tabs (44); the opened row is 480 to 900.
const el = { getBoundingClientRect: () => ({ top: 100, bottom: 700 }), scrollBy: o => scrolls.push(o.top), querySelector: q => (q === '.fp-fam.on' ? { getBoundingClientRect: () => ({ top: 480, bottom: 900 }) } : { offsetHeight: q === '.fx-tabs' ? 44 : 230 }) };
const host = { el, prices: () => state, draw: focus => drawn.push(focus), retry: () => drawn.push('retry') }, click = dataset => fp.fpControl.click({ target: { closest: () => ({ dataset }) } }, host);
click({ fpFamily: 'corners' }); assert.equal(state.view.open, 'corners'); assert.equal(state.view.bet.market, 'corners'); assert.equal(state.view.biggest, false);
assert.deepEqual(scrolls, [480 - (100 + 44 + 230)], 'as far up as the chart allows');
fp.fpControl.change({ target: { dataset: { fpVersion: 'corners' }, value: 'home_corners' } }, host); assert.equal(state.view.bet.market, 'home_corners'); assert.equal(state.view.versions.corners, 'home_corners');
click({ fpBet: 'home_corners|5.5|under' }); assert.deepEqual(state.view.bet, { market: 'home_corners', line: '5.5', side: 'under' });
const key = k => fp.fpControl.key({ key: k, target: { closest: () => true }, preventDefault() {} }, host);
key('ArrowLeft'); assert.equal(state.view.at, 33); key('ArrowRight'); assert.equal(state.view.at, null); key('Home'); assert.equal(state.view.at, 0); key('a'); assert.equal(state.view.at, 0); click({ fpLast: '' }); assert.equal(state.view.at, null);
click({ fpFamily: 'corners' }); assert.equal(state.view.open, null); click({ fpRetry: '' }); assert.equal(drawn.at(-1), 'retry');
assert.equal(fp.fpControl.click({ target: { closest: () => null } }, host), false);

// The page: the file loads before the tab that uses it, and today's four-market tables are gone.
const html = read('index.html'); assert.ok(html.indexOf('fixture-prices.js?v=') > 0 && html.indexOf('fixture-prices.js?v=') < html.indexOf('fixtures-tab.js?v='));
assert.doesNotMatch(read('fixtures-tab.js'), /fxPrices|fxSpark|prices\?\.markets/); assert.match(read('fixtures-tab.css'), /\.fp-hero \{ position: sticky/);

// Asked only while the tab is open; once after kickoff; a failed refresh keeps what is on screen.
(async () => {
  let asked = 0, ok = true;
  global.fetch = async url => { asked++; assert.equal(url, '/api/fixtures-tab/match/7/prices'); return { ok, status: ok ? 200 : 503, json: async () => answers.live }; };
  global.document = { querySelector: () => null };
  const page = fp.fixturesTab; page.panel = { id: '7', detail: live, tab: 'Stats', prices: undefined };
  await page._loadPrices(); assert.equal(asked, 0); page.panel.tab = 'Prices'; await Promise.all([page._loadPrices(), page._loadPrices()]); assert.equal(asked, 1);
  page.panel.prices.view.open = 'goals'; await page._loadPrices(); assert.equal(asked, 1, 'prices before kickoff never change again');
  page.panel.prices.book.frozen = false; page.panel.pricesAt = 0; await page._loadPrices(); assert.equal(asked, 2); assert.equal(page.panel.prices.view.open, 'goals', 'the reader keeps their place');
  page.panel.prices.book.frozen = false; page.panel.pricesAt = 0; ok = false; await page._loadPrices(); assert.equal(asked, 3); assert.ok(page.panel.prices.book);
  page.panel.prices = undefined; await page._loadPrices(); assert.equal(page.panel.prices, null);
  console.log('test_fixture_prices_web: ok');
})().catch(error => { console.error(error); process.exit(1); });
