// The referee page (D168, owner 29 Dec): the next match with Spix's card lines, then one bet at a time on a chart made
// of the cards shown, over this season and last. Pure functions returning HTML; line.js mounts them.
import {escape} from './insight.js?v=research-20261229d';
import {crest, opensDay} from './upcoming.js?v=research-20261229d';
import {TALL, clamp, rungs, segment, DRAG_TIP} from './line.js?v=research-20261229d';
import {ADDED, HALF, LOOK, firstHalf, halfWords, lead, minutes, timesOf} from './times.js?v=research-20261229d';
import {nextBox} from './player.js?v=research-20261229d';
import {addLegDetail} from './match.js?v=research-20261229d';
import {barChart, code, dayOf, lineLimits, pct, plain, priceFor, priceRow} from './team.js?v=research-20261229d';

export const REF_BETS = {
  cards: {label: 'Cards', key: 'cards', start: 4, say: 'cards'}, home: {label: 'Home team', key: 'home_cards', start: 2, say: 'cards for the home team'},
  away: {label: 'Away team', key: 'away_cards', start: 2, say: 'cards for the away team'}, red: {label: 'Red card', key: 'reds', say: 'a red card'},
  fouls: {label: 'Fouls', key: 'fouls', start: 25, say: 'fouls'}
};
export const freshRefView = () => ({bet: 'cards', half: 'all', look: 'matches', band: null, dir: 'over', period: '10', comp: 'all', lines: {}, from: {}, match: null});
const COMPETITIONS = {EPL: 'Premier League', LaLiga: 'La Liga', SerieA: 'Serie A', Ligue1: 'Ligue 1', UCL: 'Champions League', UEL: 'Europa League', UECL: 'Conference League'};
export const compName = c => COMPETITIONS[c] || plain(c);
const amount = (m, bet) => m.values?.[REF_BETS[bet].key] ?? null;

// The matches of one or more seasons, oldest first, each once.
export function mergeReferee(profiles) {
  const seen = new Map();
  for (const p of profiles) for (const m of p?.match_log || []) seen.set(String(m.fixture_id), {id: String(m.fixture_id), date: m.date, season: p.season, competition: m.competition, home: m.home, away: m.away, score: m.score, values: m.values || {}, times: timesOf(m.events)});
  return [...seen.values()].sort((a, b) => a.date < b.date ? -1 : a.date > b.date ? 1 : 0);
}
// Cards, and each side's, come in halves and by minute (D173); `whole` keeps the match for everything else.
const TIMED = ['cards', 'home', 'away'];
const timed = (log, bet) => TIMED.includes(bet) ? log.filter(m => m.times?.cards) : [];
const inPart = (view, bet = view.bet) => TIMED.includes(bet) && bet === view.bet && view.half !== 'all';
const byMinute = (log, view) => view.look === 'minutes' && timed(log, view.bet).length > 0;
export function refHalves(log, view) {
  if (!inPart(view)) return log;
  return timed(log, view.bet).map(m => {
    const shown = m.times.cards.filter(t => firstHalf(t) === (view.half === '1')), n = f => shown.filter(f).length;
    return {...m, whole: m, values: {...m.values, cards: shown.length, yellows: n(t => t.colour !== 'red'), reds: n(t => t.colour === 'red'), home_cards: n(t => t.side === 'home'), away_cards: n(t => t.side === 'away')}};
  });
}
// Short facts under the name: strict or lenient in one number, and penalties given.
export function refFacts(log) {
  const list = log.filter(m => m.values.cards != null && m.values.fouls != null), sum = key => list.reduce((n, m) => n + m.values[key], 0), seen = log.filter(m => m.times), facts = [];
  if (list.length >= 5 && sum('cards')) facts.push(`A card for every <b>${(sum('fouls') / sum('cards')).toFixed(1)} fouls</b>`);
  if (seen.length >= 5) facts.push(`Gave a penalty in <b>${seen.filter(m => m.times.missed.length || m.times.goals.some(g => g.kind === 'penalty')).length} of ${seen.length}</b> matches`);
  return facts;
}
export function refInView(log, bet, {period = '10', comp = 'all'} = {}) {
  return log.filter(m => amount(m, bet) != null && (comp === 'all' || m.competition === comp)).slice(-Number(period));
}
export const refLimits = (log, bet, dir) => lineLimits(log.map(m => amount(m, bet)).filter(v => v != null), dir);
export const refStep = (log, view, bet = view.bet) => bet === 'red' ? null : clamp(view.lines[bet + (inPart(view, bet) ? view.half : '')] ?? (inPart(view, bet) ? (bet === 'cards' ? 2 : 1) : REF_BETS[bet].start), refLimits(log, bet, view.dir));
export const refHappened = (m, bet, step, dir) => bet === 'red' ? amount(m, bet) > 0 : dir === 'under' ? amount(m, bet) < step : amount(m, bet) >= step;
// Yellows and reds make the column; a red-card bet shows every card, so the red stands out among them.
const parts = (m, bet) => bet === 'fouls' ? [{n: m.values.fouls}] : bet === 'home' || bet === 'away' ? [{n: amount(m, bet), cls: 'yellow'}] : [{n: m.values.yellows, cls: 'yellow'}, {n: m.values.reds, cls: 'red'}];
const tall = (m, bet) => parts(m, bet).reduce((sum, p) => sum + (p.n || 0), 0);
export function refLine(whole, view) {
  const log = refHalves(whole, view), list = refInView(log, view.bet, view), step = byMinute(whole, view) ? null : refStep(log, view), limits = step == null ? null : refLimits(log, view.bet, view.dir);
  return {key: view.bet + (inPart(view) ? view.half : ''), step, limits, unit: TALL / Math.max(3, limits?.[1] || 0, ...list.map(m => tall(m, view.bet)))};
}

function nextBlock(next, match) {
  if (!next) return '';
  const read = match?.read, expected = read?.cards_expected ?? next.read?.expected?.cards, lines = (read?.lines?.cards || []).filter(l => l.line % 1 === .5 && l.over?.chance != null).slice(0, 3);
  const row = l => { const leg = addLegDetail(match, 'cards', 'over', l.line); return `<div class="pp-pick"><div><b>Over ${l.line} cards</b><small><b>${pct(l.over.chance)}</b> chance</small></div>${l.over.typical_price == null ? '' : `<span class="pp-odds">${Number(l.over.typical_price).toFixed(2)}</span>`}${leg ? `<button type="button" class="pp-add" data-act="line:${l.line}" aria-label="Add over ${l.line} cards to the slip">Add</button>` : ''}</div>`; };
  const right = expected == null && !lines.length ? `<h3>Spix on cards in this match</h3><p>It comes out ${next.read?.opens_at ? opensDay(next.read.opens_at) : 'nearer the match'}. The numbers below are ready now.</p>`
    : `<h3>Spix on cards in this match</h3>${expected == null ? '' : `<p>Spix expects about <b>${Math.round(expected * 10) / 10} cards</b>.</p>`}${lines.map(row).join('')}`;
  return nextBox(next, right);
}
// Players in the next match who get booked most often (D169). Hidden until the route carries them.
export function bookedCard(match) {
  const list = ['home', 'away'].flatMap(side => (match?.teams?.[side]?.booked_lately || []).map(p => ({...p, team: match.fixture[side].name})))
    .sort((a, b) => b.hits / b.of - a.hits / a.of || b.fouls - a.fouls).slice(0, 6);
  if (!list.length) return '';
  const face = p => `<span class="pp-face" aria-hidden="true">${p.photo_url ? `<img src="${escape(p.photo_url)}" alt="" loading="lazy" data-fallback="${escape(p.name.slice(0, 1))}">` : escape(p.name.slice(0, 1))}</span>`;
  return `<section class="pp-card pp-pan"><h2 class="cond">Booked most often</h2><p>Players in ${escape(match.fixture.home.name)} v ${escape(match.fixture.away.name)}, over their last 10 matches this season.</p>
    <div>${list.map(p => `<button type="button" class="pp-booked" data-act="player:${escape(p.player_id)}/${escape(p.scope || '')}">${face(p)}<span><strong>${escape(p.name)}</strong><small>${escape(p.team)}, ${p.fouls} ${p.fouls === 1 ? 'foul' : 'fouls'}</small></span><span class="pp-squares" aria-hidden="true">${p.values.map(v => `<i class="${v ? 'y' : ''}"></i>`).join('')}</span><span class="pp-of"><b>${p.hits}</b> of ${p.of}</span></button>`).join('')}</div></section>`;
}
export function sidesCard(match) {
  const rows = ['home', 'away'].map(side => ({team: match?.fixture?.[side], values: (match?.teams?.[side]?.last_matches || []).map(m => m.cards_for).filter(v => v != null).slice(-10)})).filter(r => r.values.length);
  if (!rows.length) return '';
  return `<section class="pp-card pp-pan"><h2 class="cond">The two teams</h2><p>Cards each team got in its last 10 matches. Blue means two or more.</p>${rows.map(r => `<div class="pp-side"><p>${crest(r.team)}<b>${escape(r.team.name)}</b><span class="pp-of"><b>${r.values.filter(v => v >= 2).length}</b> of ${r.values.length}</span></p><div class="pp-cells" style="--n:${r.values.length}">${r.values.map(v => `<span class="${v >= 2 ? 'y' : ''}">${v}</span>`).join('')}</div></div>`).join('')}
    <p class="pp-small">Cards depend on the teams as well as the referee.</p></section>`;
}
function matchFoot(m) {
  const v = m.values, row = (t, c, f) => `<tr><th scope="row">${escape(t.name)}</th><td>${c ?? '–'}</td><td>${f ?? '–'}</td></tr>`, score = m.score?.home == null ? ' v ' : ` ${m.score.home}–${m.score.away} `;
  return `<div class="pp-match sides"><span class="pp-duo">${crest(m.home)}${crest(m.away)}</span><h3>${escape(m.home.name)}${score}${escape(m.away.name)}<small>${dayOf(m.date)}, ${escape(compName(m.competition))}</small></h3>
    <table><thead><tr><td></td><th scope="col">Cards</th><th scope="col">Fouls</th></tr></thead><tbody>${row(m.home, v.home_cards, v.home_fouls)}${row(m.away, v.away_cards, v.away_fouls)}</tbody></table></div>`;
}
const mean = (list, key, digits = 1) => { const v = list.map(m => m.values[key]).filter(x => x != null); return v.length ? (v.reduce((a, b) => a + b, 0) / v.length).toFixed(digits) : '–'; };
export const cardsAMatch = list => mean(list, 'cards');
const byCount = log => [...new Set(log.map(m => m.competition))].map(c => [c, log.filter(m => m.competition === c)]).sort((a, b) => b[1].length - a[1].length);
export function refSeasons(log) {
  if (!log.length) return '';
  const years = [...new Map(log.map(m => [m.season.year, m.season.label]))].sort((a, b) => b[0] - a[0]);
  const rows = years.flatMap(([year, label]) => byCount(log.filter(m => m.season.year === year)).map(([c, l]) => [`${compName(c)} ${label}`, l])).concat([['All matches', log]]);
  const cols = [['Cards', 'cards'], ['Yellows', 'yellows'], ['Reds', 'reds', 2], ['Fouls', 'fouls'], ['Home cards', 'home_cards'], ['Away cards', 'away_cards']];
  return `<section class="pp-season"><h2 class="cond">Season by season <small>per match</small></h2><div class="pp-scroll" tabindex="0" role="region" aria-label="Season by season, per match"><table><thead><tr><th scope="col">Competition</th><th scope="col">Matches</th>${cols.map(([l]) => `<th scope="col">${l}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(([name, l]) => `<tr><th scope="row">${escape(name)}</th><td>${l.length}</td>${cols.map(([, k, d]) => `<td>${mean(l, k, d)}</td>`).join('')}</tr>`).join('')}</tbody></table></div></section>`;
}
// Spix prices the match's cards; it has nothing for one side's cards here, a red card or fouls.
export function refPrice({log, next, match}, view) {
  if (!next || match === undefined) return null;
  if (view.bet !== 'cards' || inPart(view)) return {none: 'Spix has no chance for this bet in this match.'};
  return priceFor(match, {bet: 'cards', who: 'both', dir: view.dir, step: refStep(log, view)}, null, refLimits(log, 'cards', view.dir));
}
// `match` is what the match route returned for the next match: undefined while it loads, null when it failed.
function refMinutes(log, view) {
  const {bet} = view, list = refInView(timed(log, bet), bet, view), whose = bet === 'home' ? ' for the home team' : bet === 'away' ? ' for the away team' : '';
  const rows = list.map(m => ({crest: `<span class="pp-duo">${crest(m.home)}${crest(m.away)}</span>`, title: `${code(m.home)}–${code(m.away)}`, times: m.times.cards.filter(t => bet === 'cards' || t.side === bet).map(t => ({...t, cls: t.colour === 'red' ? 'red' : 'yellow'}))}));
  const all = rows.flatMap(r => r.times), early = all.filter(firstHalf).length, first = rows.map(r => r.times[0]?.m ?? Infinity).sort((a, b) => a - b)[Math.ceil(rows.length / 2) - 1];
  const since = log.some(m => !m.times) ? 'Matches since August 2026 only.' : '';
  const top = all.length ? lead(`${early} of ${all.length} ${all.length === 1 ? 'card' : 'cards'} came before half-time`, `${first < Infinity ? `The first card had come by minute ${first} in half of these matches. ` : ''}${since}`) : lead('No cards in these matches', since);
  return {...minutes(rows, view, {one: 'card', many: 'cards', whose}), top};
}
export function refereePage(data, view) {
  const {next, match} = data, {bet, dir} = view, whole = data.log;
  if (!whole.length) return nextBlock(next, match);
  if (inPart(view) && !timed(whole, bet).length) view.half = 'all';
  const log = refHalves(whole, view), when = byMinute(whole, view) ? refMinutes(whole, view) : null, hasTimes = timed(whole, bet).length > 0;
  const comps = byCount(whole).slice(0, 3).map(([c]) => c), list = refInView(log, bet, view), n = list.length, at = refLine(whole, {...view, look: 'matches'}), {step, limits} = at, hit = m => refHappened(m, bet, step, dir);
  const tally = b => { const from = b === bet ? log : whole, l = refInView(from, b, view); return `${l.filter(m => refHappened(m, b, refStep(from, view, b), dir)).length}/${l.length}`; };
  const words = `${step == null ? '' : `${dir} ${step - .5} `}${REF_BETS[bet].say}${inPart(view) ? halfWords(view.half) : ''}`, picked = list.find(m => m.id === view.match) || list.at(-1);
  const set = (key, label, options) => segment('set', label, `${key}:${view[key]}`, options.map(([v, text]) => [`${key}:${v}`, escape(text)]));
  let ladder = '';
  if (step != null && !when && limits[1] > limits[0]) {
    const row = rungs(limits[1], step, view.from[bet + dir], limits[0]);
    view.from[bet + dir] = row[0];
    ladder = `<div class="pp-ladder" role="group" aria-label="Line">${row.map(s => `<button type="button" data-rung="${s}" aria-pressed="${s === step}"><b>${s - .5}</b><small>${list.filter(m => refHappened(m, bet, s, dir)).length} of ${n}</small></button>`).join('')}</div>`;
  }
  const rows = list.map(m => ({id: m.id, hit: hit(m), parts: parts(m, bet), name: `${m.home.name} v ${m.away.name}, ${dayOf(m.date)}: ${bet === 'red' ? (hit(m) ? 'a red card' : 'no red card') : `${amount(m, bet)} ${REF_BETS[bet].say}`}`,
    axis: `<span class="pp-duo">${crest(m.home)}${crest(m.away)}</span><b>${escape(code(m.home))}–${escape(code(m.away))}</b><small>${new Date(m.date).toLocaleDateString('en-GB', {day: 'numeric', month: 'short'})}</small>`}));
  const key = bet === 'fouls' ? '<span><i class="hit"></i>Fouls</span>' : bet === 'home' || bet === 'away' ? '<span><i class="yellow"></i>Card</span>' : '<span><i class="yellow"></i>Yellow</span><span><i class="red"></i>Red</span>';
  const booked = bookedCard(match), sides = sidesCard(match);
  return `${nextBlock(next, match)}
    <div class="pp-pills" role="group" aria-label="Bet">${Object.entries(REF_BETS).map(([b, x]) => `<button type="button" data-set="bet:${b}" aria-pressed="${b === bet}">${x.label}<small>${tally(b)}</small></button>`).join('')}</div>
    <section class="pp-card pp-play"><div class="pp-in"><div class="pp-top"><p class="pp-big" aria-live="polite">${when ? when.words : `<b>${list.filter(hit).length} of ${n}</b> matches with ${words}`}</p>${ladder}</div>
      ${when ? when.top : next ? priceRow(refPrice(data, view), `in ${next.home.name} v ${next.away.name}`) : ''}
      <div class="pp-cuts"><div>${hasTimes && !when ? HALF(view.half) : ''}${step == null || when ? '' : set('dir', 'Over or under', [['over', 'Over'], ['under', 'Under']])}${set('period', 'How many matches', [['5', 'Last 5'], ['10', 'Last 10'], ['20', 'Last 20']])}${comps.length > 1 ? set('comp', 'Competition', [['all', 'All'], ...comps.map(c => [c, compName(c)])]) : ''}</div></div>
      <div class="pp-key">${hasTimes ? LOOK(view.look) : ''}${when ? (bet === 'cards' ? key : '<span><i class="yellow"></i>Yellow</span><span><i class="red"></i>Red</span>') + ADDED : `${key}<span class="pp-quiet">Faded: did not happen</span>${step != null && n ? DRAG_TIP : ''}`}</div>
      ${when ? when.chart : n ? barChart(rows, {unit: at.unit, limits, step, picked: picked.id, text: step == null ? '' : String(step - .5)}) : '<p class="pp-none">No matches with this number yet.</p>'}</div>${when ? when.foot : n ? matchFoot(picked.whole || picked) : ''}</section>
    ${booked || sides ? `<div class="pp-two${booked && sides ? '' : ' one'}">${booked}${sides}</div>` : ''}
    <p class="pp-note">Past matches in the leagues and European cups Spix follows, not a forecast.</p>`;
}
