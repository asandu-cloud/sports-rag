// The Fixtures tab (D144, owner 3 Dec): every match in Spix's leagues by day, like Flashscore, with Spix's layer on
// top. Rows in every state from the day route's entries (/api/fixtures/day/{date}); the day strip, league groups,
// search, empty day and the merge of a live poll. The matches are the real ones of 2 and 3 Dec from the approved
// mockups; Rayo v Athletic (10 Oct) is the real interrupted match, the postponed one is a test value.
const assert = require('node:assert/strict');
// The tab shows the reader's own time; these tests read it as a reader in London would.
process.env.TZ = 'Europe/London';
const fs = require('node:fs');
const path = require('node:path');
const STATIC = path.join(__dirname, '../web_app/static');
const source = fs.readFileSync(path.join(STATIC, 'fixtures-tab.js'), 'utf8');
const css = fs.readFileSync(path.join(STATIC, 'fixtures-tab.css'), 'utf8');
const fx = Function(source + 'return { fxPhase, fxClock, fxRow, fxDays, fxGroups, fxEmpty, fxNote, fxMerge, fxGoals, fxPollDelay, fxUpdated, fxLeagueHead, fxLeagueCounts };')();
const text = html => html.replace(/<[^>]+>/g, ' ').replace(/&#39;/g, "'").replace(/&amp;/g, '&').replace(/\s+/g, ' ').trim();
const count = (html, re) => (html.match(re) || []).length;

const price = (h, d, a) => ({ home: { middle: h, best: h, books: 12 }, draw: { middle: d, best: d, books: 12 }, away: { middle: a, best: a, books: 12 } });
const E = over => ({
  event_id: '1557490', league: 'EPL', kickoff: '2026-12-02T19:30:00+00:00',
  home: { name: 'Chelsea', team_id: 49, logo: '/static/crests/49.png' }, away: { name: 'Crystal Palace', team_id: 52, logo: '/static/crests/52.png' },
  status: 'FT', elapsed: 90, extra: null, goals: { home: 2, away: 1 }, red_cards: { home: 0, away: 0 }, lineups_confirmed: true,
  read: { status: 'out', opens_at: null }, prices: { result: price(1.60, 4.40, 5.00), as_of: '2026-12-02T18:00:00+00:00', frozen: true },
  picks: { won: 2, half: 0, total: 3 }, ...over });

// Full time: FT, the score, the winner in bold, the price that came in marked, picks won.
const chelsea = E({});
assert.equal(fx.fxPhase(chelsea), 'FT');
assert.equal(fx.fxClock(chelsea), 'FT');
const ftRow = fx.fxRow(chelsea);
assert.match(ftRow, /^<button[^>]*class="fx-match[^"]*"[^>]*data-event="1557490"/);
assert.match(text(ftRow), /Chelsea Crystal Palace 2 1 1\.60 4\.40 5\.00 2\/3 picks won/);
const bold = (row, name) => new RegExp(`class="fx-tm w">(?:<img[^>]*>|<span class="fx-crest"></span>)<span class="fx-n">${name}<`).test(row);
assert.ok(bold(ftRow, 'Chelsea'));
assert.ok(!bold(ftRow, 'Crystal Palace'));
assert.match(ftRow, /class="fx-px won">1\.60/);
assert.equal(count(ftRow, /fx-px won/g), 1);
assert.equal(fx.fxClock(E({ status: 'AET' })), 'AET');
assert.equal(fx.fxClock(E({ status: 'PEN' })), 'Pens');
// A draw marks the draw price.
assert.match(fx.fxRow(E({ event_id: '1557488', goals: { home: 0, away: 0 }, prices: { result: price(2.12, 3.50, 3.30) } })), /class="fx-px won">3\.50/);

// Live: the minute in its chip, stoppage time as 90+4', "Live" while the feed has no minute yet, prices dimmed.
const live = E({ status: '2H', elapsed: 90, extra: 4, goals: { home: 1, away: 1 }, picks: { won: 0, half: 0, total: 3 } });
assert.equal(fx.fxPhase(live), 'LIVE');
assert.equal(fx.fxClock(live), "90+4'");
assert.equal(fx.fxClock(E({ status: '1H', elapsed: 45, extra: 2 })), "45+2'");
assert.equal(fx.fxClock(E({ status: '2H', elapsed: 67, extra: null })), "67'");
assert.equal(fx.fxClock(E({ status: '1H', elapsed: null, extra: null, goals: { home: 0, away: 0 } })), 'Live');
assert.doesNotMatch(fx.fxRow(E({ status: '1H', elapsed: null, goals: { home: 0, away: 0 } })), /null|0'/);
const liveRow = fx.fxRow(live);
assert.match(liveRow, /fx-min[^>]*>[^]*90\+4'/);
assert.equal(count(liveRow, /fx-px dim/g), 3);
assert.doesNotMatch(liveRow, /fx-tm w/, 'no winner while live');
assert.doesNotMatch(text(liveRow), /picks won/);

// Half time.
const hull = E({ event_id: '1557492', home: { name: 'Hull City', team_id: 64, logo: null }, away: { name: 'Nottingham Forest', team_id: 65, logo: null },
  status: 'HT', elapsed: 45, goals: { home: 1, away: 1 } });
assert.equal(fx.fxPhase(hull), 'HT');
assert.equal(fx.fxClock(hull), 'HT');
assert.equal(count(fx.fxRow(hull), /fx-px dim/g), 3);

// A red card: one mark per player sent off, beside that team.
const sund = E({ event_id: '1557477', home: { name: 'Sunderland', team_id: 746, logo: null }, away: { name: 'Tottenham', team_id: 47, logo: null },
  status: '1H', elapsed: 30, goals: { home: 0, away: 0 }, red_cards: { home: 1, away: 0 } });
const sundRow = fx.fxRow(sund);
assert.equal(count(sundRow, /class="fx-rc"/g), 1);
assert.match(sundRow, /Sunderland<\/span><span class="fx-rc"/);

// Interrupted and called off: greyed, prices struck through, a tag.
const rayo = E({ event_id: '1390952', league: 'LaLiga', home: { name: 'Rayo Vallecano', team_id: 728, logo: null },
  away: { name: 'Athletic Club', team_id: 531, logo: null }, status: 'INT', elapsed: 40, goals: { home: 0, away: 0 }, picks: { won: 0, half: 0, total: 3 } });
assert.equal(fx.fxPhase(rayo), 'STOP');
assert.equal(fx.fxClock(rayo), 'Stopped');
assert.match(text(fx.fxRow(rayo)), /Stopped/);
assert.equal(count(fx.fxRow(rayo), /fx-px struck/g), 3);
const pst = E({ status: 'PST', elapsed: null, goals: { home: null, away: null } });
assert.equal(fx.fxPhase(pst), 'OFF');
assert.equal(fx.fxClock(pst), 'Called off');
assert.match(text(fx.fxRow(pst)), /Called off/);
assert.equal(fx.fxPhase(E({ status: 'CANC' })), 'OFF');
assert.equal(fx.fxPhase(E({ status: 'ABD' })), 'OFF');

// Not started: the local time and a Read chip; line-ups named; a read not out yet says when it comes.
const spurs = E({ event_id: '1557496', kickoff: '2026-12-03T20:00:00+00:00', home: { name: 'Tottenham', team_id: 47, logo: null },
  away: { name: 'Fulham', team_id: 36, logo: null }, status: 'NS', elapsed: null, goals: { home: null, away: null },
  lineups_confirmed: false, prices: { result: price(1.75, 3.75, 4.75), frozen: false }, picks: { won: 0, half: 0, total: 0 } });
assert.equal(fx.fxPhase(spurs), 'NS');
assert.equal(fx.fxClock(spurs), '20:00');
assert.match(text(fx.fxRow(spurs)), /^20:00 Tottenham Fulham 1\.75 3\.75 4\.75 Read$/);
assert.equal(fx.fxPhase({ ...spurs, lineups_confirmed: true }), 'LU');
assert.match(text(fx.fxRow({ ...spurs, lineups_confirmed: true })), /^20:00 Line-ups Tottenham/);
const sevilla = { ...spurs, event_id: '1570570', league: 'LaLiga', kickoff: '2026-12-07T20:00:00+00:00',
  read: { status: 'waiting', opens_at: '2026-12-03T20:00:00+00:00' } };
assert.match(text(fx.fxRow(sevilla)), /Read Thu 20:00$/);
// Summer time: a London kickoff of 17:30 in October is 16:30 UTC.
assert.equal(fx.fxClock({ ...spurs, kickoff: '2026-10-04T16:30:00+00:00' }), '17:30');

// No prices: three dashes, the row keeps its cells.
const bare = fx.fxRow({ ...spurs, prices: { result: null } });
assert.equal(count(bare, /class="fx-px na">–/g), 3);
// A selected row and a goal flash.
assert.match(fx.fxRow(chelsea, { selected: true }), /class="fx-match[^"]*\bsel\b/);
assert.match(fx.fxRow(chelsea, { flash: true }), /class="fx-match[^"]*\bgoal\b/);
// Names are escaped.
assert.match(fx.fxRow(E({ home: { name: 'A<b>', team_id: 1, logo: null } })), /A&lt;b&gt;/);

// The day strip: 7 back, today, 7 ahead, London calendar days.
const days = fx.fxDays('2026-12-03');
assert.equal(days.length, 15);
assert.deepEqual(days[0], { date: '2026-11-26', label: 'Thu 26', short: 'Thu' });
assert.deepEqual(days[6], { date: '2026-12-02', label: 'Yesterday', short: 'Wed' });
assert.equal(days[7].label, 'Today');
assert.equal(days[8].label, 'Tomorrow');
assert.equal(days[14].date, '2026-12-10');
assert.equal(fx.fxDays('2027-01-01')[0].date, '2026-12-25', 'across the year end');

// League groups: the board's league order, kickoff then home name inside a league, search on either team.
const atleti = E({ event_id: '1570555', league: 'LaLiga', kickoff: '2026-12-02T20:00:00+00:00', home: { name: 'Barcelona', team_id: 529, logo: null },
  away: { name: 'Atlético Madrid', team_id: 530, logo: null } });
const early = E({ event_id: '1557489', kickoff: '2026-12-02T19:30:00+00:00', home: { name: 'Brentford', team_id: 55, logo: null },
  away: { name: 'Arsenal', team_id: 42, logo: null } });
const groups = fx.fxGroups([atleti, chelsea, early], {});
assert.deepEqual(groups.map(g => g.league), ['EPL', 'LaLiga']);
assert.equal(groups[0].name, 'Premier League');
assert.equal(groups[0].country, 'England');
assert.deepEqual(groups[0].matches.map(m => m.home.name), ['Brentford', 'Chelsea']);
assert.equal(fx.fxGroups([atleti, chelsea, early], { query: 'palace' }).flatMap(g => g.matches).length, 1);
assert.equal(fx.fxGroups([atleti, chelsea, early], { query: 'atletico' })[0].matches[0].away.name, 'Atlético Madrid');
assert.deepEqual(fx.fxGroups([atleti, chelsea, early], { league: 'LaLiga' }).map(g => g.league), ['LaLiga']);
assert.deepEqual(fx.fxGroups([], {}), []);

// An empty day, and the note beside the day's name.
assert.equal(fx.fxEmpty('Fri 25'), "No matches in Spix's leagues on Fri 25.");
assert.equal(fx.fxNote([chelsea, early], true), '2 finished');
assert.equal(fx.fxNote([live, chelsea], false), '1 live');
assert.equal(fx.fxNote([spurs, sevilla], false), '1 of 2 reads out');

// A live poll: entries replaced by id; a failed poll keeps the last list; a goal is found.
const merged = fx.fxMerge([chelsea, spurs], [{ ...spurs, status: '1H', elapsed: 3, goals: { home: 0, away: 0 } }]);
assert.equal(merged.length, 2);
assert.equal(merged.find(m => m.event_id === '1557496').status, '1H');
const old = [chelsea];
assert.equal(fx.fxMerge(old, null), old);
assert.deepEqual([...fx.fxGoals([live], [{ ...live, goals: { home: 2, away: 1 } }])], ['1557490']);
assert.equal(fx.fxGoals([spurs], [{ ...spurs, status: '1H', goals: { home: 0, away: 0 } }]).size, 0);

// The live poll sends partial entries (?live=1): its fields merge into the day's entry, the rest is kept.
const partial = fx.fxMerge([spurs, chelsea], [{ event_id: '1557496', status: '1H', elapsed: 12, extra: null, goals: { home: 1, away: 0 },
  red_cards: { home: 0, away: 0 }, lineups_confirmed: true }]);
const spursLive = partial.find(m => m.event_id === '1557496');
assert.equal(spursLive.status, '1H');
assert.equal(spursLive.home.name, 'Tottenham', 'names kept from the day entry');
assert.equal(spursLive.prices.result.home.middle, 1.75, 'prices kept');
assert.equal(partial.find(m => m.event_id === '1557490'), chelsea, 'a match the poll left out is the same object');
assert.equal(fx.fxMerge([spurs], [{ event_id: '9999999', status: '1H' }]).length, 1, 'an unknown id is not added');

// How often the tab asks: every minute on today while a match is live or kicks off within 15 minutes, else 5 minutes.
const now = Date.parse('2026-12-03T19:50:00+00:00');
assert.equal(fx.fxPollDelay([chelsea], '2026-12-02', '2026-12-03', now), 300000, 'a past day');
assert.equal(fx.fxPollDelay([spurs], '2026-12-03', '2026-12-03', now), 60000, 'kicks off in 10 minutes');
assert.equal(fx.fxPollDelay([spurs], '2026-12-03', '2026-12-03', Date.parse('2026-12-03T19:20:00+00:00')), 300000, 'kicks off in 40 minutes');
assert.equal(fx.fxPollDelay([{ ...spurs, status: '2H', elapsed: 60 }], '2026-12-03', '2026-12-03', now), 60000, 'live');
assert.equal(fx.fxPollDelay([{ ...spurs, status: 'HT' }], '2026-12-03', '2026-12-03', now), 60000, 'half time');
assert.equal(fx.fxPollDelay([], '2026-12-03', '2026-12-03', now), 300000, 'an empty day');
// A match the feed has not moved from NS long after kickoff still polls every minute for 3 hours.
assert.equal(fx.fxPollDelay([spurs], '2026-12-03', '2026-12-03', Date.parse('2026-12-03T20:30:00+00:00')), 60000);

// While the refresh holds the database, or after a failed poll, the list says when it was last updated.
assert.equal(fx.fxUpdated('2026-12-03T20:41:07+00:00'), 'Updated 20:41');
assert.equal(fx.fxUpdated(null), '');

// The league head and the sidebar's counts.
const head = fx.fxLeagueHead({ league: 'EPL', name: 'Premier League', country: 'England', matches: [chelsea] });
assert.match(text(head), /^England Premier League 1 X 2$/);
assert.match(head, /src="\/static\/league-logos\/39\.png"/);
assert.doesNotMatch(fx.fxLeagueHead({ league: 'XYZ', name: 'XYZ', country: '', matches: [] }), /<img/);
assert.deepEqual(fx.fxLeagueCounts([atleti, chelsea, early, { ...live, event_id: 'x' }]),
  [{ league: 'EPL', name: 'Premier League', count: 3, live: 1 }, { league: 'LaLiga', name: 'La Liga', count: 1, live: 0 }]);

// The stylesheet: tokens only, no literal colours outside the token fallbacks.
assert.doesNotMatch(css.replace(/\/\*[^]*?\*\//g, ''), /#[0-9a-fA-F]{3,8}\b|rgb\(/);
assert.match(css, /\.fx-match/);

// The tab's class names are its own. Matchday's fixture search (D126) also uses fx- names, and on 3 Dec seven shared
// names (fx-search, fx-row, fx-day, ...) let this file's styles break that search box and its results. No fx- class
// this file styles may appear in another stylesheet or in the markup of app.js.
const classes = source => new Set((source.replace(/\/\*[^]*?\*\//g, '').match(/\.fx-[\w-]+/g) || []).map(c => c.slice(1)));
const mine = classes(css);
const others = fs.readdirSync(STATIC).filter(f => f.endsWith('.css') && f !== 'fixtures-tab.css')
  .map(f => [f, classes(fs.readFileSync(path.join(STATIC, f), 'utf8'))]);
for (const [file, set] of others) {
  const shared = [...mine].filter(c => set.has(c));
  assert.deepEqual(shared, [], `fx- classes shared with ${file}`);
}
const appMarkup = fs.readFileSync(path.join(STATIC, 'app.js'), 'utf8');
const usedByApp = [...mine].filter(c => new RegExp(`(?<![\\w-])${c}(?![\\w-])`).test(appMarkup));
assert.deepEqual(usedByApp, [], 'fx- classes the board (app.js) also uses');
assert.ok(others.some(([f, set]) => f === 'style.css' && set.has('fx-search') && set.has('fx-row')), 'the check sees Matchday\'s own names');
console.log('fixtures tab rows: ok');

// A permanent tab (owner, 14 Dec): it shows from the first paint. Nothing hides it while the day route is asked, and a
// failed request never takes it away or sends the reader to Matchday; a failed day shows the tab's own error instead.
assert.doesNotMatch(css, /data-fixtures/);
assert.doesNotMatch(source, /dataset\.fixtures|probe\(|switchTab\('fixtures'\)/);
const html = fs.readFileSync(path.join(STATIC, 'index.html'), 'utf8');
assert.match(html, /\/static\/fixtures-tab\.css\?v=prices-20261230a/);
assert.match(html, /\/static\/fixtures-tab\.js\?v=prices-20261230a/);
console.log('fixtures tab always there: ok');
