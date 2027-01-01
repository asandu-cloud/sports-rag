// The top of the match page (D185, the owner's option A): each team's chance, expected goals and form on the line with
// its name, what to expect from the match, the referee, and the last ten matches compared behind a tap.
// No browser or network.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../web_app/static/app.js'), 'utf8');
const esc = value => String(value ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const helpers = source.slice(source.indexOf('// ----- Pure render helpers'), source.indexOf('// ----- End of pure render helpers -----'));
const h = Function('esc', helpers + 'return { renderMatchTop, renderMatchForm, renderMatchExpected, matchDay };')(esc);
const text = html => html.replace(/<span class="mt-none"[^]*?<\/span>/g, '').replace(/<svg[\s\S]*?<\/svg>/g, '').replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').replace(/ ([.:,])/g, '$1').trim();

// Leeds v Everton, 1 January, as the site served it.
const block = { story: { lead: 'Leeds are favourites, with most goals expected from Leeds.', result_chances: { home: 0.5231, draw: 0.2709, away: 0.2059 }, goals_expected: { home: 1.5, away: 0.9 }, corners_expected: 9.8 },
  markets: [{ market: 'goals', options: [{ side: 'over', line: 1.5, chance: 0.71 }, { side: 'over', line: 2.5, chance: 0.4387 }, { side: 'under', line: 2.5, chance: 0.5613 }] }, { market: 'btts', options: [{ side: 'yes', line: null, chance: 0.4779 }] }] };
const f = { id: '1', league: 'EPL', home: 'Leeds', away: 'Everton', time: '22:00', visuals: { homeTeamLogo: 'https://x/63.png', awayTeamLogo: '' }, referee: { name: 'Farai Hallam' }, recommendations: block };
const top = (over = {}) => h.renderMatchTop({ ...f, ...over }, '<i class="meta"></i>');
assert.equal(text(top()), 'Leeds v Everton Chance to win Goals expected Leeds 52% 1.5 Everton 21% 0.9 Draw 27% Leeds are favourites, with most goals expected from Leeds. '
  + 'Expected in this match 44% Over 2.5 goals 48% Both teams to score 9.8 Corners');
assert.match(top(), /<h1 class="sr-only match-teams-title">Leeds v Everton<\/h1>/, 'the heading the page focuses on opening');
assert.match(top(), /<tr class="is-fav"><th scope="row"><span class="mt-name"><img src="https:\/\/x\/63\.png" alt=""><span>Leeds/);
assert.match(top({ recommendations: { ...block, story: { ...block.story, result_chances: { home: 0.2, draw: 0.2, away: 0.6 } } } }), /<tr class="is-fav"><th scope="row"><span class="mt-name"><span class="mt-none" aria-hidden="true">E<\/span><span>Everton/);
assert.equal(top({ recommendations: { ...block, story: null } }), '', 'no chances: the page keeps its plain headline');
assert.equal(top({ recommendations: null }), '');
const bare = text(top({ recommendations: { story: { ...block.story, goals_expected: null, corners_expected: null, lead: '' } } }));
assert.equal(bare, 'Leeds v Everton Chance to win Leeds 52% Everton 21% Draw 27%', 'a figure not known leaves no gap');
assert.match(top({ away: 'Borussia Mönchengladbach' }), /mt-name is-long">[^]*Mönchengladbach/); assert.doesNotMatch(top({ away: 'Nottingham Forest' }), /is-long/);
assert.doesNotMatch(top({ home: '<b>A</b>' }), /<b>A<\/b>/);

// The answer of /api/research/matches/{id}, oldest match first.
const row = (goals_for, goals_against, over = {}) => ({ goals_for, goals_against, sot_for: 4, corners_for: 5, cards_for: 2, ...over });
const home = [...Array(5).fill(row(2, 0)), row(1, 0), row(1, 1), row(3, 1), row(0, 2), row(2, 1)];
const away = Array(10).fill(row(1, 1));
const body = { read: { cards_expected: 3.6, corners_expected: 9.8 }, teams: { home: { last_matches: home }, away: { last_matches: away } },
  referee: { name: 'Farai Hallam', matches: 14, cards_per_match: 4.1, league_cards_per_match: 4.2, league: { code: 'EPL', name: 'Premier League' } },
  h2h: [{ date: '2026-01-26T20:00:00+00:00', competition: { code: 'EPL', name: 'Premier League' }, home: { name: 'Everton' }, away: { name: 'Leeds' }, score: { home: 1, away: 1 } }] };
assert.match(h.renderMatchForm(home), /aria-label="Last 5 matches, newest last: won, drew, won, lost, won"/);
assert.equal(text(h.renderMatchForm(home)), 'W D W L W');
assert.equal(h.renderMatchForm([]), '');
assert.equal(h.renderMatchForm(undefined), '');
const expected = (change = {}) => h.renderMatchExpected(f, { ...body, ...change });
assert.equal(text(expected()), 'Expected in this match 44% Over 2.5 goals 48% Both teams to score 9.8 Corners 3.6 Cards '
  + 'Referee Farai Hallam shows 4.1 cards a match. The Premier League average is 4.2. '
  + 'Compare their last 10 matches Leeds Average a match Everton 1.7 Goals scored 1.0 0.5 Goals let in 1.0 4.0 Shots on target 4.0 5.0 Corners won 5.0 2.0 Cards 2.0 '
  + 'Last Premier League meeting, 26 Jan 2026: Everton 1–1 Leeds.');
assert.match(expected(), /<details class="mt-fold">/, 'closed at first');
// Each bar is drawn against the longer of the two; two zeros draw none.
assert.match(expected(), /<i style="width:50\.0%"><\/i><i style="width:100\.0%"><\/i>/);
const none = Array(10).fill(row(0, 0));
assert.match(expected({ teams: { home: { last_matches: none }, away: { last_matches: none } } }), /<i style="width:0\.0%"><\/i><i style="width:0\.0%"><\/i>/);
// What Spix does not have is left out: an average nobody counted, a referee not named or seen too little, a first meeting.
const blind = Array(10).fill(row(1, 1, { sot_for: null }));
assert.doesNotMatch(expected({ teams: { home: { last_matches: blind }, away: { last_matches: away } } }), /Shots on target/);
assert.doesNotMatch(expected({ referee: null }), /Referee/);
assert.doesNotMatch(expected({ referee: { ...body.referee, matches: 3 } }), /Referee/);
assert.match(text(expected({ referee: { ...body.referee, league_cards_per_match: null } })), /shows 4\.1 cards a match\. Compare/);
assert.doesNotMatch(expected({ h2h: [] }), /meeting/);
assert.match(text(expected({ teams: { home: { last_matches: home.slice(0, 7) }, away: { last_matches: away } } })), /Compare their last matches/);
assert.doesNotMatch(expected({ teams: { home: { last_matches: home.slice(0, 2) }, away: { last_matches: away } } }), /Compare/, 'two matches are not an average');
assert.doesNotMatch(expected({ teams: null, referee: undefined, h2h: undefined, read: null }), /Compare|Referee|Cards/);
// While it waits the page keeps the room; when the answer fails it lets it go.
assert.match(h.renderMatchExpected(f), /mt-wait has-ref/);
assert.doesNotMatch(h.renderMatchExpected({ ...f, referee: null }), /has-ref/);
assert.doesNotMatch(h.renderMatchExpected(f, null), /mt-wait/);
assert.equal(h.matchDay('2027-01-01'), 'Fri 1 Jan');

// Asking for it: once a match opens; nothing for a sample match, or once the visitor has moved on.
const from = source.indexOf('  async _loadMatchTop(f) {');
const method = source.slice(from, source.indexOf('\n  },', from) + 4);
(async () => {
  const run = async ({ ok = true, preview = false, leave = false, shown = true } = {}) => {
    const parts = { home: { innerHTML: 'wait' }, away: { innerHTML: 'wait' }, more: { innerHTML: 'wait' } }, calls = [];
    const header = { querySelector: q => (shown ? parts[/home|away|more/.exec(q)[0]] : null) };
    const match = { ...f, isPreview: preview }, self = { currentMatch: match };
    const load = Function('document', 'fetch', 'renderMatchForm', 'renderMatchExpected', `return ({${method}})._loadMatchTop`)(
      { getElementById: () => header }, async url => { calls.push(url); if (leave) self.currentMatch = {}; return { ok, json: async () => body }; }, h.renderMatchForm, h.renderMatchExpected);
    await load.call(self, match);
    return { parts, calls };
  };
  let r = await run();
  assert.deepEqual(r.calls, ['/api/research/matches/1']);
  assert.match(r.parts.home.innerHTML, /mt-form/); assert.match(r.parts.more.innerHTML, /Compare their last 10/);
  r = await run({ ok: false });
  assert.equal(r.parts.home.innerHTML, ''); assert.doesNotMatch(r.parts.more.innerHTML, /mt-wait|Compare/); assert.match(r.parts.more.innerHTML, /Over 2\.5 goals/);
  r = await run({ preview: true });
  assert.deepEqual(r.calls, []); assert.equal(r.parts.home.innerHTML, '');
  r = await run({ leave: true });
  assert.equal(r.parts.home.innerHTML, 'wait');
  r = await run({ shown: false });
  assert.deepEqual(r.calls, [], 'the plain headline asks for nothing');
  console.log('match top web: ok');
})().catch(error => { console.error(error); process.exit(1); });
