// Sixteen more Research Area statistics (D173, owner 29 Dec), without a new block on any page: halves and minutes on the
// chart, more versions of a bet, short facts. Manchester United, Bruno Fernandes, Senne Lammens and Stuart Attwell as the
// server had them on 29 Dec 2026, with the minutes in D174's shape.
process.env.TZ = 'Europe/Bucharest';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

const text = html => html.replace(/<[^>]+>/g, ' ').replace(/&#39;/g, "'").replace(/&amp;/g, '&').replace(/\s+/g, ' ').replace(/ ([.,:])/g, '$1').trim();
const fx = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures/research_statistics.json'), 'utf8'));
const load = file => import(pathToFileURL(path.join(__dirname, '../web_app/static/research', file)));
const without = profiles => profiles.map(p => ({...p, match_log: p.match_log.map(({events, ...m}) => m)}));

(async () => {
  const w = await load('times.js'), t = await load('team.js'), p = await load('player.js'), r = await load('referee.js');

  // Minutes: added time counts with its half, extra time and unknown minutes with neither.
  assert.deepEqual([1, 15, 16, 45, 46, 75, 76, 90, 0].map(w.bandOf), [0, 0, 1, 2, 3, 4, 5, 5, 0]);
  const odd = w.timesOf({goals: [{minute: 45, extra: 2, side: 'home'}, {minute: 104, side: 'away'}, {minute: null, side: 'away'}], cards: null});
  assert.deepEqual(odd.goals.map(g => g.text), ['45+2′']); assert.ok(w.firstHalf(odd.goals[0])); assert.equal(odd.cards, null); assert.deepEqual(odd.missed, []);
  assert.equal(w.timesOf(null), null); assert.equal(w.timesOf(undefined), null);

  // ----- The team page. -----
  const log = t.mergeTeam(fx.team), name = fx.team[0].subject.name, view = more => ({...t.freshTeamView('goals'), ...more}), id = fx.team[0].subject.id;
  const data = {subject: fx.team[0].subject, log, upcoming: fx.upcoming, matches: {[fx.match.fixture.event_id]: fx.match}}, page = more => t.teamPage(data, view(more));
  // The halves add up to the match, side by side, and the match itself is kept.
  for (const bet of ['goals', 'cards']) {
    const [one, two] = ['1', '2'].map(half => t.halves(log, view({bet, half})));
    assert.ok(one.length >= 22); assert.equal(one.length, two.length);
    one.forEach((m, i) => { for (const side of ['own', 'opp']) assert.equal(m[side][bet] + two[i][side][bet], m.whole[side][bet], `${m.date} ${bet}`); });
  }
  assert.equal(t.halves(log, view({bet: 'corners', half: '1'})), log, 'corners have no halves');
  assert.equal(t.halves(log, view({bet: 'cards', half: '1'})).length, log.filter(m => m.times.cards).length, 'an unsure card count is left out, not counted as none');
  // A half keeps its own line and its own limits, and takes Spix's chance for that half.
  const half = {half: '1'}, first = t.halves(log, view(half));
  assert.equal(t.stepOf(first, view(half)), 2); assert.equal(t.stepOf(first, view({...half, who: 'own'})), 1);
  assert.equal(t.teamLine(log, view(half)).key, 'goalsboth1'); assert.equal(t.teamLine(log, view()).key, 'goalsboth');
  assert.ok(t.teamLine(log, view(half)).limits[1] <= Math.max(...first.map(m => m.own.goals + m.opp.goals)));
  const price = more => t.teamPrice(data, view(more));
  assert.equal(price(half).option.label, 'Over 1.5 goals in the first half'); assert.equal(price(half).leg.market, 'h1_goals'); assert.equal(price({half: '2'}).leg.market, 'h2_goals');
  assert.match(price({...half, who: 'own'}).none, /no chance for this bet/); assert.match(price({bet: 'cards', half: '1'}).none, /no chance for this bet/);
  assert.match(text(page(half)), /matches with over 1\.5 goals in the first half .*Full match 1st half 2nd half .*matches with over 1\.5 goals in the first half/, 'the page and the next opponent');
  // In a half, the tapped match and the second bet still speak of the whole match.
  const shown = text(page({...half, second: 'btts'})), last = log.at(-1), both = first.slice(-10).filter(m => m.own.goals + m.opp.goals >= 2 && m.whole.own.goals > 0 && m.whole.opp.goals > 0).length;
  assert.ok(shown.includes(`${both} of 10 matches had both`), shown); assert.ok(shown.includes(last.home ? `${last.own.goals}–${last.opp.goals}` : `${last.opp.goals}–${last.own.goals}`));

  // The versions of a scoring bet and of a win.
  const n = f => log.slice(-10).filter(f).length;
  assert.match(text(page({bet: 'btts', score: 'clean'})), new RegExp(`${n(m => m.opp.goals === 0)} of 10 matches where ${name} kept a clean sheet .*Spix has no chance for this bet.*matches where they did not score`));
  assert.match(text(page({bet: 'btts', score: 'blank'})), new RegExp(`${n(m => m.own.goals === 0)} of 10 matches where ${name} did not score`));
  assert.match(text(page({bet: 'win', form: 'draw'})), new RegExp(`${n(m => m.own.goals >= m.opp.goals)} of 10 matches ${name} won or drew .*matches they lost or drew`));
  assert.match(text(page({bet: 'win', form: 'two'})), new RegExp(`${n(m => m.own.goals - m.opp.goals >= 2)} of 10 matches ${name} won by two or more`));
  assert.equal(price({bet: 'win'}).leg.market, 'moneyline'); assert.equal(price({bet: 'win', form: 'draw'}).option.side, 'home_draw');
  assert.deepEqual([price({bet: 'win', form: 'two'}).option.line, price({bet: 'win', form: 'two'}).leg.market], [-1.5, 'spreads']);
  const away = fx.match.fixture.away.id;
  assert.equal(t.priceFor(fx.match, {bet: 'win', who: 'draw'}, away).option.side, 'draw_away'); assert.match(t.priceFor(fx.match, {bet: 'win', who: 'two'}, away).none, /no chance/, 'never the other side of the handicap');

  // By minute: every goal in one column, who scored first, and no line to drag.
  const minutes = page({look: 'minutes', period: 'season'}), goals = log.flatMap(m => m.times.goals).length;
  assert.equal((minutes.match(/class="pp-col y" data-set="band:/g) || []).length, 6);
  assert.equal((minutes.match(/aria-label="Minutes [^"]*: (\d+) goals?/g) || []).reduce((sum, s) => sum + Number(s.match(/: (\d+)/)[1]), 0), goals);
  assert.doesNotMatch(minutes, /role="slider"|pp-ladder|1st half|Over or under/); assert.equal(t.teamLine(log, view({look: 'minutes'})), null);
  const led = log.filter(m => m.times.goals[0]?.own), won = led.filter(m => m.own.goals > m.opp.goals).length;
  assert.match(text(minutes), new RegExp(`${name} scored first in ${led.length} of ${log.length} Of those, ${name} won ${won}, drew`));
  assert.match(text(page({look: 'minutes', band: '0'})), /matches with a goal in minutes 1–15 .*Minutes 1–15 \d+ goals? in 10 matches/);
  assert.match(text(page({look: 'minutes', bet: 'cards', who: 'own'})), new RegExp(`matches with a card for ${name} in minutes .*A card before half-time in \\d+ of 10`));
  assert.match(page({look: 'minutes', bet: 'corners'}), /role="slider"/, 'a bet without minutes keeps its line');

  // Before D174, or in an older season, the page is as it was.
  const old = {...data, log: t.mergeTeam(without(fx.team))}, plain = t.teamPage(old, view({look: 'minutes', half: '1'}));
  assert.doesNotMatch(plain, /By minute|1st half/); assert.match(text(plain), /of 10 matches with over 2\.5 goals /); assert.match(plain, /role="slider"/);
  assert.match(text(t.teamPage({...data, matches: {}}, view({look: 'minutes'}))), /scored first/, 'the minutes do not wait for the next match');

  // Expected goals: the fold's own answer, from the matches that have them.
  const xg = t.xgBlock(log);
  assert.match(xg.note, /^scored (\d+ (more|fewer) than|about as) expected, conceded /); assert.match(text(xg.html), /Scored \d+ goals [\d.]+ expected .*matches with expected goals/);
  assert.equal(t.xgBlock(log.map(m => ({...m, xg: null}))), null);

  // Rest: only a team with three days or fewer is named.
  const rest = r => text(p.nextMatch({match: {...fx.upcoming.matches[0], rest: r}}));
  assert.match(rest({home: 3, away: 4}), /Short rest: Manchester United 3 days(?!,)/); assert.match(rest({home: 1, away: 2}), /Manchester United 1 day, Sunderland 2 days/);
  for (const none of [{home: 6, away: null}, null, undefined]) assert.doesNotMatch(rest(none), /rest/);
  console.log('test_research_statistics_web: ok');
})().catch(error => { console.error(error); process.exit(1); });
