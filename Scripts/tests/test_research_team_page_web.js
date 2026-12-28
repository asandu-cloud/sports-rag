// The Research Area's team and referee pages (D168, owner 29 Dec): one bet at a time on a line that stays where the
// matches are, with Spix's chance for the chosen line. Barcelona and Clement Turpin as the API had them on 7 Dec 2026.
process.env.TZ = 'Europe/Bucharest';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');

const text = html => html.replace(/<[^>]+>/g, ' ').replace(/&#39;/g, "'").replace(/&amp;/g, '&').replace(/\s+/g, ' ').replace(/ ([.,:])/g, '$1').trim();
const fx = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures/research_team_referee.json'), 'utf8'));
const load = file => import(pathToFileURL(path.join(__dirname, '../web_app/static/research', file)));

(async () => {
  const l = await load('line.js'), t = await load('team.js');

  // The line's own rules.
  assert.deepEqual(l.rungs(8, 4, 3, 3), [3, 4, 5, 6]); assert.deepEqual(l.rungs(8, 3, 3, 3), [3, 4, 5, 6], 'never under the lowest line');
  assert.deepEqual(l.rungs(4, 3, undefined, 3), [3, 4]); assert.equal(l.clamp(70, [1, 8]), 8);
  const key = (name, at = true) => ({key: name, target: {closest: () => at}, preventDefault() {}});
  assert.equal(l.keyStep(key('ArrowUp'), 8, [2, 8]), 8); assert.equal(l.keyStep(key('Home'), 5, [2, 8]), 2); assert.equal(l.keyStep(key('a'), 5, [2, 8]), null); assert.equal(l.keyStep(key('ArrowUp', null), 5, [2, 8]), null);

  // One season across the competitions; only a competition's last ten open a report.
  const log = t.mergeTeam([fx.laliga, fx.ucl, fx.ucl]);
  assert.equal(log.length, 21); assert.deepEqual(log.map(m => m.date), log.map(m => m.date).toSorted());
  assert.equal(log.filter(m => m.scope === 'LaLiga-2026').length, 10); assert.equal(log.filter(m => m.scope === 'UCL-2026').length, 5);
  assert.deepEqual(t.record(log), {won: 19, drawn: 0, lost: 2, form: ['W', 'W', 'W', 'W', 'W']});

  // Lines stop at what has happened, whatever the bettor asks for (owner: "they can go to over 70.5").
  const view = t.freshTeamView('goals'), goals = log.map(m => m.own.goals + m.opp.goals);
  assert.deepEqual(t.teamLimits(log, 'goals', 'both', 'over'), [Math.min(...goals), Math.max(...goals)]);
  assert.deepEqual(t.teamLimits(log, 'goals', 'both', 'under'), [Math.min(...goals) + 1, Math.max(...goals) + 1]);
  for (const bet of ['goals', 'corners', 'cards', 'sot']) for (const who of ['both', 'own', 'opp']) for (const dir of ['over', 'under']) for (const asked of [-5, 71]) {
    const at = {...view, bet, who, dir, lines: {[bet + who]: asked}}, step = t.stepOf(log, at);
    assert.ok(log.some(m => t.happened(m, bet, who, step, dir)), `${dir} ${step} ${bet} ${who} has happened`);
    assert.ok(step >= 1 && t.teamLine(log, at).unit * step <= l.TALL + 1, 'and fits the chart');
  }
  assert.equal(t.stepOf(log, view), 3); assert.equal(t.stepOf(log, {...view, who: 'own'}), 2); assert.equal(t.stepOf(log, {...view, bet: 'win'}), null);
  assert.deepEqual(t.lineLimits([], 'over'), [1, 1]);
  assert.equal(t.teamInView(log, 'goals', {period: '5', venue: 'away'}).filter(m => !m.home).length, 5);
  const gap = [{...log[0], opp: {...log[0].opp, cards: null}}];
  assert.equal(t.teamInView(gap, 'cards').length, 0, 'an unknown number is left out'); assert.equal(t.teamInView(gap, 'goals').length, 1);

  // Spix's chance and price for the line; the nearest line that has one; or why there is none.
  const at = more => ({bet: 'goals', who: 'both', dir: 'over', step: 3, ...more});
  const over = t.priceFor(fx.match, at(), 21, [2, 9]);
  assert.equal(over.option.label, 'Over 2.5 goals'); assert.equal(over.leg.market, 'goals'); assert.equal(over.leg.fixture.home, 'Barcelona');
  assert.equal(t.priceFor(fx.match, at({bet: 'win'}), 21).option.label, 'Barcelona to win'); assert.equal(t.priceFor(fx.match, at({bet: 'win'}), 13).option.label, 'Manchester City to win');
  assert.equal(t.priceFor(fx.match, at({bet: 'btts'}), 21).option.side, 'yes');
  const cards = t.priceFor(fx.match, at({bet: 'cards', step: 4}), 21, [1, 9]);
  assert.equal(cards.option.label, 'Over 3.5 cards'); assert.equal(cards.leg, null, 'card lines beside the markets carry no Add (D61)');
  const far = t.priceFor(fx.match, at({bet: 'cards', step: 8}), 21, [1, 9]);
  assert.equal(far.near.line, 4.5); assert.match(text(t.priceRow(far, '')), /Spix has no chance for 7\.5 in this match\. Go to over 4\.5/);
  assert.equal(t.priceFor(fx.match, at({bet: 'cards', step: 8}), 21, [7, 9]).near, null, 'never sends the line out of range');
  const wide = structuredClone(fx.match); wide.read.markets.push({market: 'home_goals', options: [{market: 'home_goals', side: 'over', line: 1.5, label: 'Barcelona over 1.5 goals', chance: .66, typical_price: 1.45}]});
  assert.equal(t.priceFor(wide, at({who: 'own', step: 2}), 21).option.chance, .66); assert.equal(t.priceFor(wide, at({who: 'opp', step: 2}), 13).option.chance, .66);
  assert.match(t.priceFor(wide, at({who: 'opp', step: 2}), 21).none, /no chance for this bet/);
  assert.match(t.priceFor({...fx.match, read: null, fixture: {...fx.match.fixture, read: {opens_at: '2026-12-09T12:00:00Z'}}}, at(), 21).none, /come out Wed 9 Dec\./);
  assert.match(t.priceFor({...fx.match, read: null, fixture: {...fx.match.fixture, status: '1H'}}, at(), 21).none, /before kickoff only/);
  assert.match(t.priceFor(null, at(), 21).none, /could not load/);

  // The page.
  const data = {subject: fx.laliga.subject, log, upcoming: fx.upcoming, matches: {[fx.match.fixture.event_id]: fx.match}}, page = t.teamPage(data, view);
  assert.match(text(page), /v Manchester City Tue 8 Dec at Malaga Sun 13 Dec v Real Sociedad .*Next match: Tue 8 Dec, 22:00/);
  assert.match(text(page), /10 of 10 matches with over 2\.5 goals .*Spix gives it 78% v Manchester City, Tue 8 Dec\. That is for this match only; the count is past matches\. 1\.25 Add/);
  assert.match(text(page), /Manchester City, same bet 6 of 10 matches with over 2\.5 goals/); assert.match(text(page), /Two bets together Over 2\.5 goals and .*9 of 10 matches had both/);
  assert.match(page, /role="slider"[^>]*aria-valuemin="\d+" aria-valuemax="\d+" aria-valuenow="3"/); assert.match(page, /data-act="report:/);
  assert.doesNotMatch(t.teamPage(data, {...t.freshTeamView('btts')}), /role="slider"|pp-ladder/, 'both score has no line');
  const own = text(t.teamPage(data, {...t.freshTeamView('goals'), who: 'own', dir: 'under'}));
  assert.match(own, /matches with under 1\.5 goals for Barcelona/); assert.match(own, /matches with under 1\.5 goals for their opponent/);
  // The next match and its chances arrive later, or not at all.
  const bare = t.teamPage({...data, upcoming: null, matches: {}}, t.freshTeamView('goals'));
  assert.doesNotMatch(bare, /pp-next|pp-price|same bet/); assert.match(text(t.teamPage({...data, matches: {}}, t.freshTeamView('goals'))), /Loading Spix's chances/);
  assert.equal(t.teamPage({...data, log: [], upcoming: null}, view), '');
  assert.match(text(t.teamSeason(log, '2026/27')), /La Liga 16 15 .*Champions League 5 4 .*At home 11 10 .*Away 10 9 .*All matches 21 19 3\.8 1\.2/);
  const js = fs.readFileSync(path.join(__dirname, '../web_app/static/research/research.js'), 'utf8');
  assert.doesNotMatch(js.slice(js.indexOf('function teamFolds'), js.indexOf('// The referee page')), /rankCard/, 'league ranks are gone (owner)');
  assert.match(js, /fold\('Squad leaders'/); assert.match(js, /fold\('Expected goals'/);
  console.log('test_research_team_page_web: ok');
})().catch(error => { console.error(error); process.exit(1); });
