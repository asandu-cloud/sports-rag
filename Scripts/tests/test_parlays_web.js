// The Parlays tab (D175, owner 30 Dec): one parlay at a time, a moving two-week window, and one tap to the slip. The days
// are backend's own answer (D178) for 16 to 29 Dec 2026, a replay with the released rules.
const assert = require('node:assert/strict');
process.env.TZ = 'Europe/Bucharest';
const fs = require('node:fs');
const path = require('node:path');
const STATIC = path.join(__dirname, '../web_app/static'), read = file => fs.readFileSync(path.join(STATIC, file), 'utf8');
const app = read('app.js'), html = read('index.html');
// The slip's own rules and its adding, from app.js, without its drawing.
const slipSource = app.slice(app.indexOf('function slipRefusal'), app.indexOf('function slipRefusal') + app.slice(app.indexOf('function slipRefusal')).indexOf('\n}\n') + 3);
const slipObject = app.slice(app.indexOf('const slip = {'), app.indexOf('// ----- Mobile section menu'));
const env = Function('showToast', 'jointChance', 'document', `const recsMarketName = m => m, ICONS = {}, esc = String;
  ${slipSource}\n${slipObject}\n${read('timetable.js')}\n${read('parlays.js')}
  slip._render = () => {}; slip._update = () => {}; slip.toggle = () => { slip.open = !slip.open; };
  return { slip, plyPage, plyFull, plyReason, plyDayNote, plyRecord, plyOut, plyLeg, plyInSlip, plyOthers, plyKey, plyMatch, parlaysTab };`)(() => {}, () => null, { querySelectorAll: () => [] });
const { slip } = env;
const text = h => h.replace(/<[^>]+>/g, ' ').replace(/&#39;/g, "'").replace(/&amp;/g, '&').replace(/\s+/g, ' ').replace(/ ([.,:])/g, '$1').trim();
const data = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures/parlays_recent.json'), 'utf8'));
const day = date => data.days.find(d => d.date === date), copy = x => structuredClone(x), fresh = more => ({ date: null, id: null, ask: false, ...more });
const open = copy(data); open.days.at(-1).parlays.forEach(p => { p.status = 'open'; });
const page = (d, view, legs = []) => env.plyPage(d, fresh(view), legs);

// Today is on show, its first parlay in full, its days in a row with how each one went.
const today = text(page(open));
assert.match(today, /19 Sat 4 of 5 .* 21 Mon 0 of 1 .* 26 Sat 4 of 5 .* 28 Yesterday 1 of 1 29 Today 3 open/);
assert.match(today, /Double 49% chance, about 1 in 2 about 2\.26 20:00 Over 3\.5 cards Wrexham v Blackburn 1\.60 Strict referee Rueben Ricardo 5\.3 League 4\.1 cards a match 21:45 Wolves under 2\.5 goals Watford v Wolves 1\.41 Leaky run, likely to tighten Watford let in 2\.1 League 1\.4 goals a match/);
assert.match(today, /Add to slip Good at 2\.08 or higher/);
assert.equal((page(open).match(/data-ply-pick/g) || []).length, 3); assert.equal((page(open).match(/data-ply-day/g) || []).length, data.days.length);
const treble = day('2026-12-29').parlays[2]; assert.match(text(page(open, { id: treble.id })), /Treble 27% chance, about 1 in 4 about 4\.08 20:00 .* 21:30 Over 2\.5 goals .* 21:45 Wolves/, 'kickoff order');
// A past day: results and scores.
const past = text(page(open, { date: '2026-12-26' }));
assert.match(past, /Double Won\. It had a 53% chance\. about 2\.07 .*Club Brugge KV 2–2 Charleroi .*Won .*West Ham 1–1 Norwich, 5 cards/); assert.doesNotMatch(past, /Add to slip|Good at|afterwards/, 'no label (owner, 30 Dec)');
assert.match(page(open, { date: '2026-12-21' }), /ply-total off/); assert.doesNotMatch(page(open, { date: '2026-12-21' }), /<nav/, 'one parlay needs no list');
// The record: the live days only, whatever else the window shows; nothing until one of them is settled.
assert.ok(open.days.every(d => d.replayed)); assert.equal(env.plyRecord(open.days), ''); assert.doesNotMatch(page(open), /ply-rec/);
assert.equal(text(env.plyRecord(open.days.map(d => ({ ...d, replayed: false })))), '6 of 8 doubles won 3 of 4 trebles won in the last two weeks');
assert.equal(text(env.plyRecord(open.days.map(d => ({ ...d, replayed: d.date < '2026-12-26' })))), '3 of 4 doubles won 2 of 2 trebles won since Sat 26 Dec');
// Only the window's own answer shows: the page never asks for another day, nor remembers one.
assert.doesNotMatch(read('parlays.js'), /2026-12|localStorage|previous|\?date=/);

// The days with nothing, each in its own words.
const without = (status, date = '2026-12-29') => { const d = copy(open), x = d.days.find(y => y.date === date); x.parlays = []; x.day_status = status; return text(page(d, { date })); };
assert.match(without('not_yet'), /Today's parlays come out after 11:00/); assert.match(without('nothing'), /No parlays today Nothing was good enough/); assert.match(without('missed'), /No parlays today Spix could not finish its picks in time/);
// No matches at all is not "nothing was good enough" (D184): only a count of 0 says so, null and no count do not.
const counted = (matches, date = '2026-12-29', status = 'nothing') => { const d = copy(open), x = d.days.find(y => y.date === date); Object.assign(x, { parlays: [], day_status: status, matches }); return text(page(d, { date })); };
assert.match(counted(0), /No parlays today There were no matches to pick from in the leagues Spix covers\./); assert.doesNotMatch(counted(0), /good enough/);
assert.match(counted(0, '2026-12-28'), /No parlays that day There were no matches to pick from/);
for (const n of [null, undefined, 8]) assert.match(counted(n), /Nothing was good enough/);
assert.match(counted(0, '2026-12-29', 'missed'), /could not finish its picks in time/);
assert.match(text(page(open, { date: '2026-12-27' })), /No parlays that day/); assert.match(without('no_record', '2026-12-28'), /There is no record for this day/);
assert.match(text(env.plyPage({ today: '2026-12-29', days: [] }, fresh(), [])), /No parlays yet/);
assert.equal(env.plyOut('2026-07-01'), '11:00');
// Each status of a parlay.
const base = open.days.at(-1).parlays[0], foot = (more, legs = [], ask = false) => text(env.plyFull({ ...copy(base), ...more }, legs, ask));
assert.match(foot({ status: 'odds_dropped', typical_now: 1.98 }), /Add to slip The odds have dropped to about 1\.98\. It was good at 2\.08 or higher\.$/); assert.match(foot({ status: 'odds_dropped', typical_now: null }), /Bookmakers no longer offer all of it/);
assert.match(foot({ status: 'started' }), /Started at 20:00\. Each result comes soon after its match ends\.$/);
// Results come match by match (backend, 30 Dec): the finished bets are marked while the parlay still runs, and a result
// from the live feed says it is not final until the morning's record confirms it.
const half = foot({ status: 'started', bets: base.bets.map((b, i) => (i ? b : { ...b, result: 'won', score: { home: 1, away: 0 }, cards: { home: 2, away: 3 } })) });
assert.match(half, /Wrexham 1–0 Blackburn, 5 cards 1\.60 Won .* 1 of 2 bets in so far\. Each result comes soon after its match ends\.$/);
assert.match(foot({ status: 'started', bets: base.bets.map((b, i) => (i ? b : { ...b, result: 'lost' })) }), /One bet has lost, so this parlay cannot win\.$/);
assert.match(foot({ status: 'won', provisional: true }), /From the live feed, to be confirmed in the morning\.$/); assert.doesNotMatch(foot({ status: 'won', provisional: false }), /live feed/); assert.doesNotMatch(foot({ status: 'started', provisional: true }), /live feed/); assert.doesNotMatch(foot({ status: 'started' }), /Add to slip/);
assert.match(foot({ status: 'void' }), /Void\. It had a 49% chance/); assert.match(foot({ status: 'ungraded' }), /Not settled\. A match went to extra time/); assert.match(foot({ status: 'won', settled_odds: 1.6 }), /about 1\.60/, 'a void bet lowers what it won at');
const note = parlays => env.plyDayNote({ date: '2026-12-28', parlays }, '2026-12-29');
assert.equal(note([{ status: 'started' }]), 'Results due'); assert.equal(env.plyDayNote({ date: '2026-12-29', parlays: [{ status: 'started' }] }, '2026-12-29'), 'Playing'); assert.equal(note([{ status: 'won' }, { status: 'void' }]), '1 of 2'); assert.equal(note([]), '–');
// The reason says which way a run should go; one the page does not know is left out.
const run = (about, value) => env.plyReason({ home: 'A', away: 'B', reason: { kind: 'scoring_run', team: 'away', about, [about]: value, league_average: 1.4 } });
assert.deepEqual([run('scored', 2), run('scored', .8), run('conceded', 2), run('conceded', .8)].map(r => r.title), ['Scoring run, likely to cool', 'Few goals lately, likely to pick up', 'Leaky run, likely to tighten', 'Few let in lately, likely to rise']);
assert.equal(run('scored', 2).who, 'B scored'); assert.equal(env.plyReason({ reason: { kind: 'new' } }), null); assert.equal(env.plyReason({}), null);
// Version 2's reasons (D180), on real bets from backend's replay (D179): each heading fits the bet above it.
const told = JSON.parse(fs.readFileSync(path.join(__dirname, 'fixtures/parlay_reasons.json'), 'utf8')), said = b => text(env.plyFull({ ...copy(base), bets: [{ ...copy(base.bets[0]), ...b }] }, [])).split(' 1.60 ')[1].split(' Add to slip')[0];
assert.deepEqual(told.map(b => `${b.label}: ${said(b)}`), [
  'Ipswich +0.5: Sharp finishing, likely to cool Brentford scored, 15 matches 26 Usual from those shots 16.7 goals',
  'Fulham +0.5: Few goals lately, likely to pick up Fulham: 2 matches without a goal',
  'QPR under 2.5 goals: Leaky run, likely to tighten Bristol City let in, 5 matches 14 Usual from those shots 9.6 goals',
  'Millwall +0.5: Poor run, likely to pick up Millwall points a match 0.9 Usual 1.4 over 15 matches',
  'RB Leipzig to win: Strong run, likely to cool Borussia Dortmund points a match 2.1 Usual 1.4 over 15 matches',
  'Under 3.5 goals: Strong run, likely to score less Heerenveen points a match 2.0 Usual 1.4 over 15 matches',
  'Tottenham to win: Few let in lately, likely to rise Hull City let in, 5 matches 4 Usual from those shots 10.5 goals',
  'SC Braga +1.5: Strong run, likely to cool Benfica points a match 2.6 Usual 1.4 over 15 matches',
  'Under 2.5 goals: Short rest counts less than the odds say Getafe played 3 days before',
  'Manchester United under 2.5 goals: Short rest counts less than the odds say Crystal Palace played 3 days before',
  'Rayo Vallecano or draw: Short rest counts less than the odds say Rayo Vallecano played 3 days before',
  'Galatasaray under 3.5 goals: Poor run, likely to let in less Eyüpspor points a match 0.3 Usual 1.4 over 15 matches',
  'Heerenveen under 2.5 goals: Strong run, likely to score less Heerenveen points a match 1.8 Usual 1.4 over 15 matches',
  'Sunderland over 1.5 goals: Poor finishing, likely to pick up Sunderland scored, 15 matches 12 Usual from those shots 20.1 goals']);
const why = (reason, more) => said({ home: 'A', away: 'B', market: 'moneyline', side: 'home', ...more, reason: { team: 'home', ...reason } });
assert.equal(why({ kind: 'price', also: null }), 'Picked on the odds alone No run or trend behind this one');
assert.equal(why({ kind: 'nothing_to_play_for', place: 11, teams: 20, raises: 'goals' }), 'Little to play for, likely to score more A: 11th of 20, late in the season');
assert.deepEqual([1, 2, 3, 12, 13, 21, 22].map(place => why({ kind: 'nothing_to_play_for', place, teams: 24 }).match(/A: (\S+)/)[1]), ['1st', '2nd', '3rd', '12th', '13th', '21st', '22nd']);
assert.match(why({ kind: 'scoreless', matches_without_goal: 1 }), /A: 1 match without a goal$/); assert.match(why({ kind: 'rest', days: 1 }), /A played 1 day before$/);
// Five matches can point the other way: the heading follows the bet, not the size of the number.
const shots = { goals: 12, usual_goals: 8, matches: 5 };
assert.match(why({ kind: 'finishing', ...shots, raises: 'goals' }), /^Sharp finishing, likely to last/); assert.match(why({ kind: 'keeping', ...shots, goals: 3, raises: 'fewer_goals' }), /^Few let in lately, likely to last/);
// A winning streak can outweigh ordinary points; then the streak is what is told.
const form = { kind: 'form', matches: 15, usual_points: 1.38 };
assert.equal(why({ ...form, points: 1.3, win_streak: 3, raises: 'fewer_goals' }, { side: 'away' }), 'Winning run, likely to cool A won 3 in a row');
assert.match(why({ ...form, points: 1.5, win_streak: 0, raises: 'goals' }), /^Form better than the odds say A points a match 1\.5/);
assert.match(why({ ...form, points: .8, win_streak: 0, raises: 'goals' }, { market: 'home_goals', side: 'over' }), /^Poor run, likely to score more/); assert.match(why({ ...form, points: 2.2, win_streak: 0, raises: 'goals' }, { market: 'away_goals', side: 'over' }), /^Strong run, likely to let in more/);
assert.match(why({ ...form, points: .8, win_streak: 0, raises: 'goals' }, { market: 'double_chance', side: 'home_draw' }), /^Poor run, likely to pick up/); assert.match(why({ ...form, points: 2.2, win_streak: 0, raises: 'goals' }, { market: 'double_chance', side: 'draw_away' }), /^Strong run, likely to cool/);
for (const kind of ['form', 'finishing', 'keeping', 'rest', 'scoreless', 'nothing_to_play_for']) assert.equal(env.plyReason({ home: 'A', away: 'B', market: 'goals', side: 'under', reason: { kind, team: 'home' } }), null, 'numbers missing');
assert.equal(text(env.plyMatch({ home: 'A', away: 'B', market: 'cards', score: { home: 1, away: 0 }, cards: null })), 'A 1–0 B'); assert.equal(text(env.plyMatch({ home: 'A', away: 'B', market: 'goals', score: null })), 'A v B');
assert.doesNotMatch(page({ ...open, days: [{ ...open.days.at(-1), parlays: [{ ...base, bets: base.bets.map(b => ({ ...b, home: '<b>x' })) }] }] }), /<b>x/);
for (const d of open.days) for (const p of d.parlays) assert.doesNotMatch(page(open, { date: d.date, id: p.id }), /NaN|undefined|null|Infinity/);

// The slip: the whole parlay with one tap, and out again.
const legsOf = p => p.bets.map(env.plyLeg), keys = () => slip.legs.map(l => l.key);
assert.equal(slip.addAll(legsOf(base)), true); assert.deepEqual(keys(), ['Wrexham vs Blackburn|Over 3.5 cards', 'Watford vs Wolves|Wolves under 2.5 goals']); assert.equal(slip.legs[1].leg.market, 'away_goals'); assert.equal(slip.legs[0].odds, 1.6);
assert.ok(env.plyInSlip(base, slip.legs)); assert.equal(env.plyOthers(base, slip.legs), 0); assert.match(foot({}, slip.legs), /Added Good at/);
// Adding the treble over its double keeps the shared bets once; adding twice changes nothing.
slip.addAll(legsOf(treble)); assert.equal(slip.legs.length, 3); slip.addAll(legsOf(treble)); assert.equal(slip.legs.length, 3);
// Other bets in the slip: the button asks before it mixes them (owner).
assert.equal(env.plyOthers(base, slip.legs), 1); assert.match(foot({}, slip.legs.slice(2), true), /Your slip already has a bet\. Adding to it makes one bigger bet\. Start a new slip Add to it Cancel$/); assert.match(foot({}, slip.legs.slice(2)), /Add to slip/);
const second = open.days.at(-1).parlays[1]; slip.addAll(legsOf(second), { fresh: true }); assert.deepEqual(keys(), second.bets.map(env.plyKey));
// Refused halfway: the slip is as it was, never half a parlay.
slip.legs = [{ key: 'old', fixture: 'Watford vs Wolves', fixtureId: base.bets[1].event_id, leg: null }]; const before = slip.legs;
assert.equal(slip.addAll(legsOf(base)), false); assert.equal(slip.legs, before);

// The page's own steps, on a stand-in for the document.
(async () => {
  const tab = env.parlaysTab, body = { innerHTML: '', querySelector: () => null, addEventListener(name, fn) { this.click = dataset => fn({ target: { closest: () => ({ dataset }) } }); } };
  Object.assign(global, { document: { getElementById: () => body, addEventListener() {}, querySelectorAll: () => [], hidden: false } });
  slip.legs = []; tab.data = open; env.slip.open = false;
  const live = Function('slip', 'recsMarketName', `${read('timetable.js')}\n${read('parlays.js')}\nreturn parlaysTab;`)(slip, m => m);
  live.data = open; live._wire(); live.render();
  body.click({ plyPick: String(second.id) }); assert.match(text(body.innerHTML), /Burnley v Lincoln/); body.click({ plyAdd: '' }); assert.equal(slip.legs.length, 2); assert.match(body.innerHTML, /aria-pressed="true"><svg/);
  body.click({ plyPick: String(base.id) }); body.click({ plyAdd: '' }); assert.equal(slip.legs.length, 2, 'asks first'); assert.match(body.innerHTML, /data-ply-new/); body.click({ plyCancel: '' }); assert.doesNotMatch(body.innerHTML, /data-ply-new/);
  body.click({ plyAdd: '' }); body.click({ plyJoin: '' }); assert.equal(slip.legs.length, 4); body.click({ plyAdd: '' }); assert.deepEqual(keys(), second.bets.map(env.plyKey), 'out again, the others stay');
  body.click({ plyAdd: '' }); body.click({ plyNew: '' }); assert.deepEqual(keys(), base.bets.map(env.plyKey));
  body.click({ plyDay: '2026-12-26' }); assert.match(text(body.innerHTML), /West Ham/);
  // A failed refresh keeps the page; a first failure says so.
  let ok = false; global.fetch = async url => { assert.equal(url, '/api/parlays/recent'); return { ok, status: 503, json: async () => ({ ...open, today: '2026-12-29' }) }; };
  live._at = 0; await live._load(); assert.match(text(body.innerHTML), /West Ham/); live.data = undefined; await live._load(); assert.match(text(body.innerHTML), /Parlays could not load/);
  ok = true; live.data = undefined; await live._load(); assert.match(text(body.innerHTML), /West Ham/); clearTimeout(live._timer);

  // While a parlay runs the page asks every minute, otherwise every five.
  const waits = [], timer = global.setTimeout; global.setTimeout = (fn, ms) => { waits.push(ms); return 0; }; live._on = () => true;
  const running = copy(open); running.days.at(-1).parlays[0].status = 'started'; live._at = Date.now();
  live.data = open; await live._load(); live.data = running; await live._load(); global.setTimeout = timer; assert.deepEqual(waits, [300000, 61000]);

  // The shell: its own tab after Matchday, its page and address, and the care line.
  assert.match(html, /nav-name">Matchday<\/span><\/button>\s*<button class="nav-link app-nav hidden" data-view="parlays"/); assert.match(html, /mobileMenu\.go\('parlays'\)/); assert.match(html, /id="viewParlays"/);
  assert.match(html, /class="ply-care">[^\n]*18\+[^\n]*GamCare/); assert.match(app, /parlays: 'viewParlays'/); assert.match(app, /'#parlays'/); assert.match(app, /location\.hash === '#parlays'/);
  assert.doesNotMatch(read('parlays.js') + html.slice(html.indexOf('id="viewParlays"'), html.indexOf('id="viewTracked"')), /\bAI\b|guarantee|profit|\block\b|banker/i);
  console.log('test_parlays_web: ok');
})().catch(error => { console.error(error); process.exit(1); });
