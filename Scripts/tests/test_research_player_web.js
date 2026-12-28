// The Research Area redesign (D166, owner 28 Dec): the player page answers one bet at a time from the season's matches
// in every competition, and the main page groups the next matches by day. Haaland's real records as they stood on
// 7 Dec 2026 (Premier League and Champions League), with the next match in D167's shape.
process.env.TZ = 'Europe/Bucharest'; // kickoffs show in the viewer's own time
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

const text = html => html.replace(/<[^>]+>/g, ' ').replace(/&#39;/g, "'").replace(/&amp;/g, '&').replace(/\s+/g, ' ').replace(/ ([.,:])/g, '$1').trim();
const {epl, ucl, next} = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures/research_player_haaland.json'), 'utf8'));
const static_ = file => fs.readFileSync(path.join(__dirname, '../web_app/static/research', file), 'utf8');
const load = file => import(pathToFileURL(path.join(__dirname, '../web_app/static/research', file)));

(async () => {
  const p = await load('player.js'), h = await load('home.js');

  // One season across its competitions, in date order, each match once.
  const log = p.mergeLogs([epl, ucl, ucl]);
  assert.equal(log.length, 18);
  assert.deepEqual(log.map(m => m.date), log.map(m => m.date).toSorted());
  assert.deepEqual(new Set(log.map(m => m.competition)), new Set(['Premier League', 'UEFA Champions League']));
  assert.ok(p.seasonScopes(epl).every(s => s.season.year === 2026));

  // The counts the owner saw in the mockup.
  const last = p.inView(log, 'sot');
  assert.equal(last.length, 10);
  assert.deepEqual([1, 2, 3].map(line => p.count(last, 'sot', line)), [10, 5, 1]);
  assert.equal(p.openingLine(log, 'sot'), 2, 'the highest line reached in at least half');
  assert.equal(p.openingLine(log, 'booked'), 1);
  assert.equal(p.countBoth(last, 'sot', 2, 'goals', 1), 4);
  assert.ok(p.inView(log, 'sot', {period: '5', venue: 'away'}).every(m => m.venue === 'away'), 'the venue first, then the last five');
  assert.equal(p.inView(log, 'sot', {period: '5', venue: 'away'}).length, 5);
  assert.equal(p.inView(log, 'sot', {period: 'season'}).length, 18);

  // A missing number is left out, never counted as a miss; two cards are one booking.
  const gap = [{venue: 'home', values: {minutes: 90, shots: null}}, {venue: 'home', values: {minutes: 90, shots: 3}}];
  assert.equal(p.inView(gap, 'shots').length, 1);
  assert.equal(p.amount({yellow_cards: 1, red_cards: 1}, 'booked'), 1);
  assert.equal(p.amount({}, 'booked'), null);

  // The chart: a block for each shot, dashed off target, the ball on goals; the line is a slider.
  const view = {...p.freshView(), bet: 'sot', line: 2}, chart = p.chartCard(log, view);
  assert.equal((chart.match(/class="pp-col"/g) || []).length, 10);
  assert.equal((chart.match(/class="pp-b other"/g) || []).length, last.reduce((n, m) => n + m.values.shots - m.values.shots_on_target, 0));
  assert.match(chart, /role="slider" tabindex="0" aria-label="Line"/);
  assert.match(chart, /aria-label="at Brentford, Sat,? 5 Dec: 1 shot on target"/);
  // The line stops at the player's best this season (never below 2+), and the buttons walk with it, never past it.
  assert.equal(p.bestLine(log, 'sot'), 4); assert.equal(p.bestLine(log, 'booked'), 1); assert.equal(p.bestLine(log, 'assists'), 2, '2+ stays on offer to a player with none'); assert.equal(p.bestLine([], 'goals'), 2);
  assert.equal((chart.match(/data-rung=/g) || []).length, 4);
  assert.match(chart, /aria-valuemin="1" aria-valuemax="4"/);
  assert.deepEqual(p.rungs(8, 2), [1, 2, 3, 4]); assert.deepEqual(p.rungs(8, 4, 1), [2, 3, 4, 5], 'the end button shows the next one'); assert.deepEqual(p.rungs(8, 3, 1), [1, 2, 3, 4], 'a middle button moves nothing');
  assert.deepEqual(p.rungs(8, 8, 1), [5, 6, 7, 8]); assert.deepEqual(p.rungs(8, 1, 4), [1, 2, 3, 4]); assert.deepEqual(p.rungs(2, 2), [1, 2]);
  assert.match(chart, /Drag the line to change the bet/);
  // The scale fits the matches shown and always has room for the highest line.
  assert.equal(p.chartTop(last, 'sot', 4), Math.max(...last.map(m => m.values.shots))); assert.equal(p.chartTop(last.slice(-1), 'sot', 4), 4);
  const booked = p.chartCard(log, {...view, bet: 'booked', line: 1});
  assert.doesNotMatch(booked, /role="slider"|pp-ladder|Drag the line/, 'a booking has no line to move');
  assert.match(text(p.chartCard([], {...view})), /No matches with this number yet\./);
  assert.match(text(p.matchLine(log.at(-1))), /at Brentford, 1–1 Sat,? 5 Dec, Premier League\. Started\./);

  // The next match: the picks with Add, or what Spix expects, or when the picks come out.
  assert.match(text(p.nextMatch(next)), /Next match: Tue 8 Dec, 22:00 Champions League\. Referee: Clement Turpin .*Spix's picks in this match Manchester City \+1\.5 72% chance 1\.35 Add/);
  assert.match(text(p.nextMatch({...next, picks: []})), /Spix expects 4\.1 goals 10\.1 corners/);
  assert.match(text(p.nextMatch({match: {...next.match, read: {status: 'waiting', opens_at: '2026-12-09T12:00:00Z'}}})), /They come out Wed 9 Dec\. The numbers below are ready now\./);
  assert.equal(p.nextMatch(null), ''); assert.equal(p.nextMatch({match: null}), '');

  // Faces against the next opponent, and the referee for fouls and cards only. Both hide without D167's data.
  const faces = p.facesCard(next.opponent, 'sot');
  assert.match(faces, /Forwards against Barcelona/);
  assert.equal((faces.match(/data-face=/g) || []).length, next.opponent.starts.length);
  const crowd = p.facesCard({...next.opponent, starts: Array.from({length: 57}, () => ({...next.opponent.starts[0], cards: 0}))}, 'booked');
  assert.equal((crowd.match(/data-face=/g) || []).length, 24); assert.match(text(crowd), /and 33 more 57/);
  assert.doesNotMatch(chart + booked, /class="(?:[^"]* )?card[" ]/, 'the profile page already styles .card');
  assert.equal(p.facesCard(undefined, 'sot'), ''); assert.equal(p.facesCard({name: 'X', starts: []}, 'sot'), '');
  assert.equal(p.refereeCard(next.referee, 'sot'), '');
  assert.match(text(p.refereeCard(next.referee, 'booked')), /Clement Turpin showed 4\+ cards in \d of the last \d+ matches/);
  assert.equal(p.refereeCard(null, 'booked'), '');
  assert.match(text(p.seasonTable([epl, ucl], '2026/27')), /Premier League 14 14 1,250 12 0 47 23 0 Champions League 4 4 360 5 0 18 11 1 Total 18 18 1,610 17 0 65 34 1/);
  for (const position of ['F', 'M', 'D', 'G', undefined]) assert.ok(p.betsFor(position).every(b => p.BETS[b]));

  // The comparison with players in the same position is gone from the player page.
  const js = static_('research.js'), page = js.slice(js.indexOf('  function renderProfile(d) {'), js.indexOf('  // The market the bettor last chose'));
  assert.match(page, /'<div id="playerBets"><\/div>'/);
  assert.doesNotMatch(page.split("if (kind === 'referees')")[1], /rankCard|seasonLine|howOftenCard/);

  // The main page: grouped by the viewer's day, never "this weekend".
  const team = (id, name) => ({id, name, short_code: name.slice(0, 3).toUpperCase(), logo_url: null});
  const fx = (kickoff, extra = {}) => ({kickoff, scope: 'UCL-2026', competition: {name: 'UEFA Champions League'}, home: team(21, 'Barcelona'), away: team(13, 'Manchester City'), referee: null, ...extra});
  const now = new Date('2026-12-07T10:00:00Z');
  const days = h.byDay([fx('2026-12-08T22:30:00Z'), fx('2026-12-07T19:45:00Z'), fx('2026-12-08T20:00:00Z')], now);
  assert.deepEqual(days.map(d => [d.title, d.matches.length]), [['Tonight', 1], ['Tomorrow', 1], ['Wed 9 Dec', 1]].map(([t, n]) => [t, n]), '00:30 in Bucharest is the next day');
  assert.equal(h.byDay([fx('2026-12-07T12:00:00Z')], now)[0].title, 'Today');
  const f = fx('2026-12-08T20:00:00Z');
  f.away.on_target = {player_id: 52, name: 'E. Haaland', photo_url: null, scope: 'EPL-2026', hits: 10, of: 10};
  f.home.top_scorer = {player_id: 585, name: 'Raphinha', photo_url: null, scope: 'LaLiga-2026', goals: 21, appearances: 15};
  const data = {league: {label: 'Top leagues'}, weekend: {fixtures: [f]}};
  const block = h.nextMatches(data, 'players', now);
  assert.match(text(block), /Next matches .*Tomorrow Tue 8 Dec .*22:00 .*Raphinha 21 goals in 15 .*E\. Haaland On target in 10 of last 10/);
  assert.match(block, /data-go="players\/52\/EPL-2026"/);
  // The teams' card names each team once, with its count beside it.
  f.home.over_2_5 = {hits: 7, of: 10}; f.away.over_2_5 = {hits: 6, of: 10}; f.home.standing = {played: 15, goals_for: 50, goals_against: 12};
  const teams = h.matchCard(f, 'teams');
  assert.match(text(teams), /22:00 Over 2\.5 goals lately .*Barcelona 7 of 10 .*Manchester City 6 of 10/);
  assert.equal(text(teams).split('Barcelona').length - 1, 1); assert.match(teams, /data-go="teams\/21\/UCL-2026"/);
  assert.match(text(h.matchCard({...f, home: {...f.home, over_2_5: null}, away: {...f.away, over_2_5: null}}, 'teams')), /Barcelona 50–12 goals from 15/);
  assert.doesNotMatch(h.matchCard(fx('2026-12-08T20:00:00Z'), 'players'), /rh-side/, 'no player to show: no second list of teams');
  assert.equal(h.nextMatches(data, 'referees', now), '', 'no referee named yet');
  assert.match(text(h.nextMatches({...data, weekend: {fixtures: [fx('2026-12-08T20:00:00Z', {referee: {name: 'C. Turpin', referee_key: 'c', last: [3, 7, 4, 1, 2]}})]}}, 'referees', now)), /Referees for the next matches .*4\+ cards in 2 of last 5/);
  assert.doesNotMatch(js + static_('home.js') + static_('content.html'), /this weekend/i);

  // Most often lately: hidden without the lists.
  assert.equal(h.runsBlock(data, 'players'), ''); assert.equal(h.runsBlock({...data, runs: null}, 'referees'), '');
  const run = {id: 52, name: 'E. Haaland', image_url: null, scope: 'EPL-2026', team: 'Manchester City', hits: 2, of: 3, line: 1, values: [2, 0, 1], next: {kickoff: '2026-12-08T20:00:00Z', opponent: 'Barcelona', venue: 'away'}};
  assert.match(text(h.runsBlock({runs: {players: {on_target: [run], goals: []}}}, 'players')), /1\+ on target EH E\. Haaland Manchester City at Barcelona Tue 8 Dec, 22:00 2 0 1 2 of 3/);

  assert.match(js, /if \(data\.runs === null && !isReferee\(\)\) cache\.clear\(\); else homeData\.set\(url, data\);/, 'a page opened during the refresh asks again');

  // Matchday's search box, and a server without "Top leagues" still answers.
  const css = static_('research.css');
  assert.match(css, /\.search-field\{[^}]*height:48px[^}]*border-radius:14px/); assert.match(css, /\.search-top\{max-width:560px\}/);
  assert.match(js, /if \(state\.league === 'top'\) return load\(url\.replace\('league=top', 'league=top5'\)\)/);
  assert.match(css, /prefers-reduced-motion:reduce\)\{\.pp-b,\.pp-line/);
  console.log('test_research_player_web: ok');
})().catch(error => { console.error(error); process.exit(1); });
