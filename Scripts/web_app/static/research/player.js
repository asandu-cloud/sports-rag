// The player page (Research Area redesign, owner 28 Dec): the next match, then one bet at a time on a chart whose line
// the bettor drags. Everything here comes from finished matches; Spix has no odds for player bets. The functions that
// count are pure and tested; mountPlayer draws them and answers the clicks.
import {escape} from './insight.js?v=research-20261229e';
import {crest, whenText, opensDay} from './upcoming.js?v=research-20261229e';
import {ADDED, LOOK, firstHalf, lead, minutes, timesOf} from './times.js?v=research-20261229e';
import {TALL, height, rungs, segment, lineMark, grabLine, keyStep, DRAG_TIP} from './line.js?v=research-20261229e';
export {rungs};

const cards = v => v.cards ?? (v.yellow_cards == null && v.red_cards == null ? null : (v.yellow_cards || 0) + (v.red_cards || 0));
// `by`: counted in steps of ten, so a line of 6 is "60+".
export const BETS = {
  sot: {label: 'On target', key: 'shots_on_target', nouns: ['shot on target', 'shots on target'], say: l => `${l}+ on target`},
  shots: {label: 'Shots', key: 'shots', nouns: ['shot', 'shots'], say: l => `${l}+ ${l === 1 ? 'shot' : 'shots'}`},
  goals: {label: 'Goals', key: 'goals', nouns: ['goal', 'goals'], say: l => l === 1 ? 'Scored' : `${l}+ goals`},
  assists: {label: 'Assists', key: 'assists', nouns: ['assist', 'assists'], say: l => `${l}+ ${l === 1 ? 'assist' : 'assists'}`},
  fouls: {label: 'Fouls', key: 'fouls_committed', nouns: ['foul', 'fouls'], say: l => `${l}+ ${l === 1 ? 'foul' : 'fouls'}`},
  fouled: {label: 'Fouled', key: 'fouls_drawn', nouns: ['time fouled', 'times fouled'], say: l => l === 1 ? 'Fouled' : `Fouled ${l}+ times`},
  tackles: {label: 'Tackles', key: 'tackles', nouns: ['tackle', 'tackles'], say: l => `${l}+ ${l === 1 ? 'tackle' : 'tackles'}`},
  passes: {label: 'Passes', key: 'passes', by: 10, nouns: ['pass', 'passes'], say: l => `${l}0+ passes`},
  saves: {label: 'Saves', key: 'saves', nouns: ['save', 'saves'], say: l => `${l}+ ${l === 1 ? 'save' : 'saves'}`},
  booked: {label: 'Booked', key: null, nouns: ['card', 'cards'], say: () => 'Booked', yesNo: true}
};
const ORDER = {F: ['sot', 'shots', 'goals', 'assists', 'fouls', 'fouled', 'booked', 'passes'], M: ['shots', 'sot', 'fouls', 'fouled', 'tackles', 'booked', 'goals', 'assists', 'passes'],
  D: ['booked', 'fouls', 'fouled', 'tackles', 'shots', 'sot', 'passes'], G: ['saves', 'passes', 'booked', 'fouls', 'fouled']};
export const betsFor = position => ORDER[position] || ORDER.M;
const PLURAL = {F: 'Forwards', M: 'Midfielders', D: 'Defenders', G: 'Goalkeepers'};

// A record's number for a bet, or null when the match has none; a booking is yes or no whatever the cards.
const exact = (values, bet) => BETS[bet].yesNo ? (cards(values) == null ? null : Math.min(1, cards(values))) : values[BETS[bet].key] ?? null;
export const amount = (values, bet) => { const n = exact(values, bet); return n == null ? null : Math.floor(n / (BETS[bet].by || 1)); };
const shown = (bet, line) => `${line * (BETS[bet].by || 1)}+`;
export const reached = (values, bet, line) => amount(values, bet) != null && amount(values, bet) >= line;

// One season across its competitions, oldest first. A match is counted once even if two profiles carry it.
export function mergeLogs(profiles) {
  const seen = new Map();
  for (const p of profiles) for (const m of p?.match_log || []) if (m.values?.minutes > 0) seen.set(m.fixture_id, {...m, competition: m.competition || p.competition?.name || null, times: ownTimes(m, p.subject?.api_football_id), penalties: penaltiesOf(m, p.subject?.api_football_id)});
  return [...seen.values()].sort((a, b) => a.date < b.date ? -1 : a.date > b.date ? 1 : 0);
}
// The player's own goals, assists and bookings by minute; null without minutes, or where they disagree with the
// player's own numbers, so the two charts never contradict each other.
function ownTimes(m, id) {
  const times = id == null ? null : timesOf(m.events), agree = (list, n) => list && list.length === n ? list : null, booked = times?.cards?.filter(c => c.player === id);
  return times && {goals: agree(times.goals.filter(g => g.player === id && g.kind !== 'own_goal'), m.values.goals || 0), assists: agree(times.goals.filter(g => g.assist === id), m.values.assists || 0), booked: booked && (booked.length > 0) === (amount(m.values, 'booked') === 1) ? booked : null};
}
// The team's penalties in the match, scored or missed: {own: taken by the player, scored}.
function penaltiesOf(m, id) {
  const times = timesOf(m.events), taken = times ? [...times.goals.filter(g => g.kind === 'penalty').map(g => ({...g, scored: true})), ...times.missed] : [];
  return taken.filter(t => t.side === m.venue).map(t => ({own: t.player === id, scored: !!t.scored}));
}
// Short facts under the name, each with enough matches behind it.
export function playerFacts(profiles) {
  const log = mergeLogs(profiles), starts = log.filter(m => m.started), facts = [], of = profiles.every(p => p.club_matches != null) ? profiles.reduce((n, p) => n + p.club_matches, 0) : null;
  if (!log.length) return facts;
  facts.push(of >= log.length ? `Started <b>${starts.length} of ${of}</b> ${of === 1 ? 'match' : 'matches'}` : `Started <b>${starts.length} of the ${log.length}</b> ${log.length === 1 ? 'match' : 'matches'} played`);
  if (starts.length >= 5) {
    const usual = starts.map(m => m.values.minutes).sort((a, b) => a - b)[Math.floor(starts.length / 2)];
    facts.push(usual >= 85 ? 'Usually plays <b>the full match</b>' : `Usually off around <b>${usual} minutes</b>`);
  }
  const team = log.flatMap(m => m.penalties), own = team.filter(t => t.own);
  if (own.length) facts.push(`${own.length > 1 && own.length * 2 > team.length ? 'Takes the penalties' : 'Penalties'}: <b>${own.filter(t => t.scored).length} of ${own.length}</b> scored`);
  const shot = log.filter(m => m.values.shots != null && m.values.team_shots), sum = key => shot.reduce((n, m) => n + m.values[key], 0), share = Math.round(sum('shots') / sum('team_shots') * 100);
  if (shot.length >= 5 && share >= 10) facts.push(`Takes <b>${share}%</b> of the team's shots`);
  return facts;
}
export const seasonScopes = d => (d.available_scopes || []).filter(s => s.season.year === d.season.year);

// The matches in view: the venue first, then the newest few, so "Last 5" and "Away" together mean the last five away.
export function inView(log, bet, {period = '10', venue = 'all'} = {}) {
  const list = log.filter(m => amount(m.values, bet) != null && (venue === 'all' || m.venue === venue));
  return period === 'season' ? list : list.slice(-Number(period));
}
export const count = (list, bet, line) => list.filter(m => reached(m.values, bet, line)).length;
export const countBoth = (list, a, lineA, b, lineB) => list.filter(m => reached(m.values, a, lineA) && reached(m.values, b, lineB)).length;
// The page opens on the highest line reached in at least half of the last ten matches, or on 1+.
export function openingLine(log, bet) {
  const last = inView(log, bet);
  for (let line = Math.max(8, bestLine(log, bet)); line > 1; line--) if (!BETS[bet].yesNo && last.length && count(last, bet, line) * 2 >= last.length) return line;
  return 1;
}
// The highest line on offer: the player's best this season, and at least 2+, so the line never runs past what they do.
export const bestLine = (log, bet) => BETS[bet].yesNo ? 1 : Math.max(2, ...log.map(m => amount(m.values, bet) || 0));
// How tall the chart is, in things counted, with room for the highest line. On target draws every shot, and a booking draws the fouls under the card.
export const chartTop = (list, bet, best = 1) => Math.max(3, best, ...list.map(m => bet === 'sot' ? Math.max(m.values.shots || 0, m.values.shots_on_target || 0) : bet === 'booked' ? (m.values.fouls_committed || 0) + 1 : exact(m.values, bet) / (BETS[bet].by || 1)));
export const phrase = (bet, line) => bet === 'booked' ? 'with a card' : bet === 'fouled' ? (line === 1 ? 'where they were fouled' : `where they were fouled ${line}+ times`) : `with ${shown(bet, line)} ${BETS[bet].nouns[1]}`;

const BALL = '<svg class="pp-ball" width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.6"/><path d="m8 5 2.8 2-1 3.2H6.2l-1-3.2z"/></svg>';
const dayOf = iso => new Date(iso).toLocaleDateString('en-GB', {weekday: 'short', day: 'numeric', month: 'short'});
const plural = (n, [one, many]) => `${n} ${n === 1 ? one : many}`;
const initials = name => String(name || '').split(/[\s.\-]+/).filter(Boolean).map(w => w[0]).join('').slice(0, 2).toUpperCase();
const face = (src, name) => `<span class="pp-face" aria-hidden="true">${src ? `<img src="${escape(src)}" alt="" loading="lazy" data-fallback="${escape(initials(name))}">` : escape(initials(name))}</span>`;
const pct = x => `${Math.round(x * 100)}%`;

// ----- The next match: Spix's picks when the read is out, otherwise what it expects or when it comes. -----
// Three days' rest or fewer (D173). A longer rest is not shown: Spix does not store every cup.
function shortRest(m) {
  const tired = ['home', 'away'].filter(side => m.rest?.[side] != null && m.rest[side] <= 3).map(side => `${m[side].name} ${plural(m.rest[side], ['day', 'days'])}`);
  return tired.length ? `<span class="pp-rest">Short rest: ${escape(tired.join(', '))}</span>` : '';
}
export function nextBox(m, right) {
  return `<section class="pp-next" aria-label="Next match"><div class="pp-next-l"><p class="pp-when">Next match: ${escape(whenText(m.kickoff, ', '))}<span>${escape((m.competition?.name || '').replace(/^UEFA /, ''))}. ${m.referee?.name ? `Referee: ${escape(m.referee.name)}` : 'Referee not named yet'}</span>${shortRest(m)}</p>
    <div class="pp-teams">${[m.home, m.away].map(t => `<div class="cond">${crest(t)}<span>${escape(t.name)}</span></div>`).join('')}</div>
    <button type="button" class="pp-link" data-open-match="${escape(m.event_id)}">View match</button></div><div class="pp-next-r">${right}</div></section>`;
}
export function nextMatch(next) {
  const m = next?.match;
  if (!m) return '';
  const picks = next.picks || [], read = m.read || {}, e = read.expected;
  const figures = e ? ['goals', 'corners', 'cards'].filter(k => e[k] != null).map(k => `<span><b>${Math.round(e[k] * 10) / 10}</b> ${k}</span>`).join('') : '';
  const right = picks.length ? `<h3>Spix's picks in this match</h3>${picks.map((p, i) => `<div class="pp-pick"><div><b>${escape(p.label)}</b><small><b>${pct(p.chance)}</b> chance</small></div>${p.typical_price == null ? '' : `<span class="pp-odds">${Number(p.typical_price).toFixed(2)}</span>`}<button type="button" class="pp-add" data-pick="${i}" aria-label="Add ${escape(p.label)} to the slip">Add</button></div>`).join('')}`
    : figures ? `<h3>Spix expects</h3><p class="pp-figs">${figures}</p><p>Open the match for its lines and Spix's chances.</p>`
    : `<h3>Spix's picks</h3><p>They come out ${read.opens_at ? opensDay(read.opens_at) : 'nearer the match'}. The numbers below are ready now.</p>`;
  return nextBox(m, right);
}

// ----- One match's column: a block for each shot, foul or tackle. -----
function column(m, bet, unit) {
  const v = m.values, n = amount(v, bet), block = (i, cls = '', inner = '') => `<span class="pp-b${cls}" style="--i:${i};height:${unit - 3}px">${inner}</span>`;
  let html = '';
  if (bet === 'booked') {
    for (let i = 0; i < (v.fouls_committed || 0); i++) html += block(i, ' foul');
    if (n) html += `<span class="pp-b booked" style="--i:0;height:${Math.min(46, unit - 3)}px"></span>`;
  } else if (BETS[bet].by) {
    const count = exact(v, bet);
    if (count) html = `<span class="pp-b" style="--i:0;height:${Math.max(3, count / BETS[bet].by * unit - 1.5)}px"></span><span class="pp-n">${count}</span>`;
  } else {
    for (let i = 0; i < n; i++) html += block(i, '', (bet === 'sot' || bet === 'goals') && i < (v.goals || 0) && unit > 18 ? BALL : '');
    if (bet === 'sot') for (let i = n; i < (v.shots || 0); i++) html += block(i, ' other');
  }
  return html || '<span class="pp-zero">0</span>';
}
const KEYS = {
  sot: `<span><i class="hit"></i>On target</span><span><i class="other"></i>Other shots</span><span>${BALL}Goal</span>`,
  booked: '<span><i class="booked"></i>Booked</span><span><i></i>Foul</span>',
  any: '<span><i class="hit"></i>Reached the line</span><span><i></i>Fell short</span>'
};
// Blocks stand under the line that reaches them; a bar drawn to scale stands beside it, one step up.
const lift = bet => BETS[bet].by ? 1 : 0;
const TIMED = ['goals', 'assists', 'booked'];
const timed = (log, bet) => TIMED.includes(bet) ? log.filter(m => m.times?.[bet]) : [];
const code = t => t?.abbreviation || t?.short_code || t?.name?.slice(0, 3).toUpperCase() || '?';

// Goals, assists or bookings by minute. Penalties carry a P.
function byMinute(log, view) {
  const {bet} = view, list = inView(timed(log, bet), bet, view), many = bet === 'booked' ? 'cards' : bet, one = many.slice(0, -1), all = list.flatMap(m => m.times[bet]), early = all.filter(firstHalf).length;
  const rows = list.map(m => ({crest: crest(m.opponent), title: code(m.opponent), times: m.times[bet].map(t => ({...t, cls: bet === 'booked' ? 'booked' : '', mark: bet !== 'goals' ? '' : t.kind === 'penalty' ? 'P' : BALL}))}));
  const pens = all.filter(t => t.kind === 'penalty').length, half = `${early} of ${all.length} ${all.length === 1 ? one : many} came before half-time`;
  const top = !all.length ? lead(`No ${many} in these matches`, 'Look at the season for more.') : bet === 'goals' && pens ? lead(`${pens} of ${all.length} ${all.length === 1 ? one : many} came from penalties`, `${half}.`)
    : lead(half, `${bet === 'booked' ? 'Booked' : bet === 'goals' ? 'Scored' : 'Assisted'} in ${rows.filter(r => r.times.length).length} of ${rows.length} matches.`);
  const key = bet === 'booked' ? '<span><i class="booked"></i>Booked</span>' : bet === 'goals' ? `<span>${BALL}Goal</span>${pens ? '<span><b>P</b>Penalty</span>' : ''}` : '<span><i class="hit"></i>Assist</span>';
  return {...minutes(rows, view, {one, many}), top, key: key + ADDED};
}
export function chartCard(log, view) {
  const {bet} = view, list = inView(log, bet, view), n = list.length, best = bestLine(log, bet), unit = TALL / chartTop(list, bet, best);
  const ladder = BETS[bet].yesNo ? '' : `<div class="pp-ladder" role="group" aria-label="Line">${rungs(best, view.line).map(at => `<button type="button" data-rung="${at}"><b>${shown(bet, at)}</b><small></small></button>`).join('')}</div>`;
  const cuts = segment('period', 'How many matches', view.period, [['5', 'Last 5'], ['10', 'Last 10'], ['season', 'Season']]) + segment('venue', 'Where', view.venue, [['all', 'All'], ['home', 'Home'], ['away', 'Away']]);
  const look = timed(log, bet).length ? LOOK(view.look) : '';
  if (look && view.look === 'minutes') {
    const when = byMinute(log, view);
    return `<section class="pp-card pp-play"><div class="pp-in"><div class="pp-top"><p class="pp-big" aria-live="polite">${when.words}</p></div>${when.top}<div class="pp-cuts"><div>${cuts}</div></div><div class="pp-key">${look}${when.key}</div>${when.chart}</div>${when.foot}</section>`;
  }
  const plot = n ? `<div class="pp-chart${n > 12 ? ' many' : ''}" style="--n:${n}"><div class="pp-plot">${list.map((m, i) => `<button type="button" class="pp-col" data-match="${i}" aria-label="${escape(`${m.venue === 'home' ? 'v' : 'at'} ${m.opponent?.name || 'Opponent'}, ${dayOf(m.date)}: ${bet === 'booked' ? (amount(m.values, bet) ? 'booked' : 'not booked') : plural(exact(m.values, bet), BETS[bet].nouns)}`)}">${column(m, bet, unit)}</button>`).join('')}
      ${BETS[bet].yesNo ? '' : lineMark([1, best])}</div>
      <div class="pp-axis" aria-hidden="true">${list.map((m, i) => `<span data-match="${i}">${crest(m.opponent)}<b>${escape(code(m.opponent))}</b><small>${m.venue === 'home' ? 'H' : 'A'}</small></span>`).join('')}</div></div>`
    : `<p class="pp-none">No ${view.venue === 'all' ? '' : view.venue + ' '}matches with this number yet.</p>`;
  return `<section class="pp-card pp-play"><div class="pp-in"><div class="pp-top"><p class="pp-big" aria-live="polite"><b data-out="count"></b> <span data-out="phrase"></span></p>${ladder}</div>
    ${look ? `<div class="pp-cuts"><div>${cuts}</div></div><div class="pp-key">${look}` : `<div class="pp-cuts"><div>${cuts}</div><div class="pp-key">`}${KEYS[bet] || KEYS.any}${n && !BETS[bet].yesNo ? DRAG_TIP : ''}</div>${look ? '' : '</div>'}${plot}</div>${n ? '<div class="pp-match" data-out="match"></div>' : ''}</section>`;
}

const ROWS = [['Minutes', 'minutes'], ['Shots', 'shots'], ['On target', 'shots_on_target'], ['Goals', 'goals'], ['Assists', 'assists'], ['Fouls', 'fouls_committed'], ['Fouled', 'fouls_drawn'], ['Tackles', 'tackles'], ['Passes', 'passes']];
const KEEPER_ROWS = [['Minutes', 'minutes'], ['Saves', 'saves'], ['Passes', 'passes'], ['Fouls', 'fouls_committed'], ['Fouled', 'fouls_drawn']];
export function matchLine(m, keeper = false) {
  const score = m.score?.home == null ? '' : `, ${m.score.home}–${m.score.away}`;
  const how = m.started === false ? 'Came off the bench' : m.started ? 'Started' : '';
  return `${crest(m.opponent)}<h3>${m.venue === 'home' ? 'v' : 'at'} ${escape(m.opponent?.name || 'Opponent')}${score}<small>${dayOf(m.date)}${m.competition ? `, ${escape(m.competition.replace(/^UEFA /, ''))}` : ''}. ${how ? how + (cards(m.values) ? ', booked.' : '.') : cards(m.values) ? 'Booked.' : ''}</small></h3>
    <dl>${(keeper ? KEEPER_ROWS : ROWS).map(([label, key]) => `<div><dt>${label}</dt><dd>${m.values[key] ?? '–'}</dd></div>`).join('')}</dl>`;
}

// ----- Starts against the next opponent, as faces: 3+ on top, 0 at the bottom. A long row shows its newest starts. -----
const FACES = 24;
export function facesCard(opponent, bet) {
  const starts = (opponent?.starts || []).map((s, i) => [s, i]).filter(([s]) => amount(s, bet) != null);
  if (!starts.length || BETS[bet].by) return '';
  const rows = [3, 2, 1, 0].map(v => [v, starts.filter(([s]) => Math.min(3, amount(s, bet)) === v)]).filter(([, list]) => list.length);
  const label = v => BETS[bet].yesNo ? (v ? 'Yes' : 'No') : v === 3 ? '3+' : v;
  return `<section class="pp-card pp-pan"><h2 class="cond">${PLURAL[opponent.position] || 'Players'} against ${escape(opponent.name)}</h2><p data-out="faces"></p>
    <div>${rows.map(([v, list]) => `<div class="pp-row" data-value="${v}"><b>${label(v)}</b><div>${list.slice(0, FACES).map(([s, i]) => `<button type="button" data-face="${i}" aria-label="${escape(`${s.name}, ${s.team}`)}">${face(s.photo_url, s.name)}</button>`).join('')}${list.length > FACES ? `<span class="pp-more">and ${list.length - FACES} more</span>` : ''}</div><small>${list.length}</small></div>`).join('')}</div>
    <p class="pp-fine" data-out="face" aria-live="polite"></p></section>`;
}
export function faceLine(s) {
  if (!s) return 'Tap a face to see that match.';
  const parts = [plural(s.shots ?? 0, BETS.shots.nouns), `${s.shots_on_target ?? 0} on target`, plural(s.goals ?? 0, BETS.goals.nouns), plural(s.fouls_committed ?? 0, BETS.fouls.nouns)];
  return `<b>${escape(s.name)}</b> for ${escape(s.team)}, ${dayOf(s.date)}: ${parts.join(', ')}${cards(s) ? ', booked' : ''}.`;
}

// The referee matters for fouls and cards only.
export function refereeCard(referee, bet) {
  const last = referee?.last || [];
  if (!['booked', 'fouls', 'fouled'].includes(bet) || last.length < 5) return '';
  return `<section class="pp-card pp-pan"><h2 class="cond">The referee</h2><p><b>${escape(referee.name)}</b> showed 4+ cards in <b>${last.filter(m => m.cards >= 4).length} of the last ${last.length}</b> matches.</p>
    <div class="pp-cells" style="--n:${last.length}">${last.map(m => `<span class="${m.cards >= 4 ? 'y' : ''}">${m.cards}</span>`).join('')}</div><p class="pp-small">Cards in each match, both teams, newest on the right.</p></section>`;
}
function pairCard(log, view, bets) {
  const list = inView(log, view.bet, view);
  if (!list.length) return '';
  return `<section class="pp-card pp-pan"><h2 class="cond">Two bets together</h2><p><b data-out="first"></b> and</p><div class="pp-pills wrap" role="group" aria-label="Second bet">${bets.filter(b => b !== view.bet).map(b => `<button type="button" data-second="${b}"></button>`).join('')}</div>
    <p class="pp-big small" aria-live="polite"><b data-out="both"></b> matches had both</p><div class="pp-cells" data-out="pair" style="--n:${list.length}">${list.map(m => `<span title="${escape(m.opponent?.name || '')}">${list.length > 12 ? '' : crest(m.opponent)}</span>`).join('')}</div></section>`;
}

// ----- The season, by competition: the old totals strip, at the bottom. -----
export function seasonTable(profiles, label, picker = '') {
  const cols = [['Played', t => t.appearances], ['Started', t => t.starts], ['Minutes', t => t.minutes], ['Goals', t => t.goals], ['Assists', t => t.assists], ['Shots', t => t.shots], ['On target', t => t.shots_on_target], ['Cards', t => t.cards]];
  const cell = v => `<td>${v == null ? '–' : v.toLocaleString('en-GB')}</td>`;
  const list = profiles.filter(p => p?.totals), sum = f => list.some(p => f(p.totals) != null) ? list.reduce((n, p) => n + (f(p.totals) || 0), 0) : null;
  return `<section class="pp-season"><div class="pp-top"><h2 class="cond">Season ${escape(label)}</h2>${picker}</div><div class="pp-scroll" tabindex="0" role="region" aria-label="Season totals"><table><thead><tr><th scope="col">Competition</th>${cols.map(([l]) => `<th scope="col">${l}</th>`).join('')}</tr></thead>
    <tbody>${list.map(p => `<tr><th scope="row">${escape((p.competition?.name || '').replace(/^UEFA /, ''))}</th>${cols.map(([, f]) => cell(f(p.totals))).join('')}</tr>`).join('')}${list.length > 1 ? `<tr><th scope="row">Total</th>${cols.map(([, f]) => cell(sum(f))).join('')}</tr>` : ''}</tbody></table></div></section>`;
}

// Draws the bets under the next match and keeps them in step. `view` is kept by the caller, so a redraw (a second
// competition or the next match arriving) leaves the bettor's bet, line and filters as they were.
export function mountPlayer(host, {log, next, position, view, onImages = () => {}}) {
  const has = bet => log.some(m => amount(m.values, bet) != null), bets = betsFor(position).filter(b => !['saves', 'passes'].includes(b) || has(b)), out = name => host.querySelector(`[data-out="${name}"]`), all = sel => host.querySelectorAll(sel);
  const lineOf = bet => Math.min(bestLine(log, bet), view.lines[bet] ?? openingLine(log, bet)); // only a line the bettor set is kept
  const opponent = next?.opponent, starts = opponent?.starts || [];
  if (!bets.includes(view.bet)) view.bet = bets[0];
  function draw(focus) {
    view.line = lineOf(view.bet);
    const faces = facesCard(opponent, view.bet), side = refereeCard(next?.referee, view.bet) + pairCard(log, view, bets);
    host.innerHTML = `<div class="pp-pills" role="group" aria-label="Bet">${bets.map(b => `<button type="button" data-bet="${b}" aria-pressed="${b === view.bet}">${BETS[b].label}<small data-tally="${b}"></small></button>`).join('')}</div>
      ${chartCard(log, view)}<div class="pp-two${faces ? '' : ' one'}">${faces}<div class="pp-stack">${side}</div></div>
      <p class="pp-note">${faces ? `Starts against ${escape(opponent.name)} count when the player lasted 45 minutes or more${opponent.matches ? `, over ${opponent.matches} matches` : ''}. ` : ''}Spix has no odds for player bets, so check the price with your bookmaker.</p>`;
    onImages(host);
    paint();
    if (focus) host.querySelector(focus)?.focus({preventScroll: true});
  }
  function paint() {
    const {bet} = view, line = lineOf(bet), list = inView(log, bet, view), n = list.length, hits = count(list, bet, line);
    view.line = line;
    const matches = out('count') != null; // the chart by minute has its own words and foot
    if (matches) out('count').textContent = `${hits} of ${n}`;
    if (matches) out('phrase').textContent = `${view.venue === 'all' ? '' : view.venue + ' '}matches ${phrase(bet, line)}`;
    all('[data-tally]').forEach(el => { const b = el.dataset.tally, l = inView(log, b, view); el.textContent = `${count(l, b, lineOf(b))}/${l.length}`; el.title = BETS[b].say(lineOf(b)); });
    const row = rungs(bestLine(log, bet), line, view.from[bet]);
    view.from[bet] = row[0];
    all('[data-rung]').forEach((el, i) => { const at = row[i]; el.dataset.rung = at; el.querySelector('b').textContent = shown(bet, at); el.setAttribute('aria-pressed', String(at === line)); el.querySelector('small').textContent = `${count(list, bet, at)} of ${n}`; });
    if (n) {
      if (!list.includes(view.match)) view.match = list[n - 1];
      const unit = TALL / chartTop(list, bet, bestLine(log, bet)), rule = host.querySelector('.pp-line');
      all('.pp-col[data-match]').forEach((el, i) => { el.classList.toggle('y', reached(list[i].values, bet, line)); el.setAttribute('aria-pressed', String(list[i] === view.match)); });
      all('.pp-axis [data-match]').forEach((el, i) => el.classList.toggle('on', list[i] === view.match));
      if (rule) {
        if (!rule.classList.contains('live')) rule.style.bottom = `${height(line + lift(bet), unit)}px`;
        const knob = rule.firstElementChild;
        knob.querySelector('b').textContent = shown(bet, line); knob.setAttribute('aria-valuenow', line); knob.setAttribute('aria-valuetext', `${line * (BETS[bet].by || 1)} or more: ${hits} of ${n} matches`);
      }
      if (matches) { out('match').innerHTML = matchLine(view.match, position === 'G'); onImages(out('match')); }
      const others = bets.filter(b => b !== bet);
      if (!others.includes(view.second)) view.second = position === 'G' ? others[0] : others.includes('goals') ? 'goals' : others.includes('fouls') ? 'fouls' : others[0];
      out('first').textContent = BETS[bet].say(line);
      all('[data-second]').forEach(el => { const b = el.dataset.second; el.textContent = BETS[b].say(lineOf(b)); el.setAttribute('aria-pressed', String(b === view.second)); });
      out('both').textContent = `${countBoth(list, bet, line, view.second, lineOf(view.second))} of ${n}`;
      [...out('pair').children].forEach((el, i) => el.classList.toggle('y', countBoth([list[i]], bet, line, view.second, lineOf(view.second)) === 1));
    }
    if (out('faces')) {
      const known = starts.filter(s => amount(s, bet) != null);
      out('faces').innerHTML = `${BETS[bet].say(line)} in <b>${known.filter(s => reached(s, bet, line)).length} of ${known.length}</b> starts this season.`;
      all('.pp-row').forEach(el => el.classList.toggle('y', Number(el.dataset.value) >= Math.min(3, line)));
      all('[data-face]').forEach(el => el.setAttribute('aria-pressed', String(Number(el.dataset.face) === view.face)));
      out('face').innerHTML = faceLine(starts[view.face]);
    }
  }
  const setLine = to => {
    view.lines[view.bet] = Math.max(1, Math.min(bestLine(log, view.bet), to));
    paint();
    const pressed = host.querySelector('[data-rung][aria-pressed="true"]');
    if (host.getRootNode().activeElement?.dataset.rung) pressed?.focus({preventScroll: true});
  };
  host.onclick = event => {
    const el = event.target.closest('[data-bet],[data-rung],[data-period],[data-venue],[data-match],[data-face],[data-second],[data-set]');
    if (!el) return;
    const {bet, rung, period, venue, match, face: at, second, set} = el.dataset;
    if (set) { const [key, value] = set.split(':'); view[key] = value; return draw(`button[data-set="${set}"]`); }
    if (bet) { view.bet = bet; view.band = null; return draw(`[data-bet="${bet}"]`); }
    if (period) { view.period = period; return draw(`[data-period="${period}"]`); }
    if (venue) { view.venue = venue; return draw(`[data-venue="${venue}"]`); }
    if (rung) return setLine(Number(rung));
    if (match) view.match = inView(log, view.bet, view)[Number(match)];
    if (at) view.face = view.face === Number(at) ? null : Number(at);
    if (second) view.second = second;
    paint();
  };
  host.onpointerdown = event => {
    const best = bestLine(log, view.bet), up = lift(view.bet);
    grabLine(host, event, {step: view.line + up, limits: [1 + up, best + up], unit: TALL / chartTop(inView(log, view.bet, view), view.bet, best), setStep: to => setLine(to - up)});
  };
  host.onkeydown = event => { const to = keyStep(event, view.line, [1, bestLine(log, view.bet)]); if (to != null) setLine(to); };
  draw();
}
export const freshView = () => ({bet: null, look: 'matches', band: null, line: 1, lines: {}, from: {}, period: '10', venue: 'all', match: null, face: null, second: null});
