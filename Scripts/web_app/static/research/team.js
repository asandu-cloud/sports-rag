// The team page (D168, owner 29 Dec): the next matches, then one bet at a time from the season's matches in every
// competition, with Spix's chance and price for the chosen line. Pure functions returning HTML; line.js mounts them.
import {escape} from './insight.js?v=research-20261229a';
import {crest, opensDay} from './upcoming.js?v=research-20261229a';
import {TALL, height, clamp, rungs, segment, lineMark, DRAG_TIP} from './line.js?v=research-20261229a';
import {nextMatch} from './player.js?v=research-20261229a';
import {addLegDetail, matchPhase} from './match.js?v=research-20261229a';

// `start` is the opening step for the whole match: 3 goals is "over 2.5".
export const TEAM_BETS = {
  goals: {label: 'Goals', noun: 'goals', start: 3}, btts: {label: 'Both score', of: 'goals'}, win: {label: 'Win', of: 'goals'},
  corners: {label: 'Corners', noun: 'corners', start: 10}, cards: {label: 'Cards', noun: 'cards', start: 4},
  sot: {label: 'On target', noun: 'shots on target', start: 9}
};
const counted = bet => TEAM_BETS[bet].of || bet;
export const hasLine = bet => !TEAM_BETS[bet].of;
export const freshTeamView = bet => ({bet: TEAM_BETS[bet] ? bet : 'goals', who: 'both', dir: 'over', period: '10', venue: 'all', lines: {}, from: {}, match: null, second: 'btts', next: null});
export const dayOf = iso => new Date(iso).toLocaleDateString('en-GB', {weekday: 'short', day: 'numeric', month: 'short'});
export const plain = name => (name || '').replace(/^UEFA /, '');
export const code = t => t?.abbreviation || t?.short_code || t?.name?.slice(0, 3).toUpperCase() || '?';
export const pct = x => `${Math.round(x * 100)}%`;

// One season across its competitions, oldest first, each side's numbers together. `scope` is kept for the matches
// whose full report opens (a competition's last ten, D121).
export function mergeTeam(profiles) {
  const seen = new Map();
  for (const p of profiles) (p?.match_log || []).forEach((m, i, all) => {
    const v = m.values;
    seen.set(String(m.fixture_id), {id: String(m.fixture_id), date: m.date, competition: p.competition?.name || '', home: m.venue === 'home', opponent: m.opponent,
      scope: i >= all.length - 10 && p.competition?.code ? `${p.competition.code}-${p.season.year}` : null,
      own: {goals: v.goals_for, corners: v.corners_for, cards: v.cards, sot: v.sot_for, shots: v.shots_for, fouls: v.fouls},
      opp: {goals: v.goals_against, corners: v.corners_against, cards: v.opponent_cards, sot: v.sot_against, shots: v.shots_against, fouls: v.opponent_fouls}});
  });
  return [...seen.values()].sort((a, b) => a.date < b.date ? -1 : a.date > b.date ? 1 : 0);
}
// The next opponent's last ten, from the match route, in the same shape.
export const opponentLog = side => (side?.last_matches || []).map(m => ({id: String(m.event_id), date: m.date, home: m.venue === 'home', opponent: m.opponent,
  own: {goals: m.goals_for, corners: m.corners_for, cards: m.cards_for, sot: m.sot_for}, opp: {goals: m.goals_against, corners: m.corners_against, cards: m.cards_against, sot: m.sot_against}}));

const known = (m, bet) => m.own[counted(bet)] != null && m.opp[counted(bet)] != null;
export const total = (m, bet, who) => who === 'own' ? m.own[bet] : who === 'opp' ? m.opp[bet] : m.own[bet] + m.opp[bet];
export function teamInView(log, bet, {period = '10', venue = 'all'} = {}) {
  const list = log.filter(m => known(m, bet) && (venue === 'all' || (venue === 'home') === m.home));
  return period === 'season' ? list : list.slice(-Number(period));
}
// Over runs from the lowest total to the highest, Under one step further, so every line on offer has happened.
export function lineLimits(totals, dir) {
  if (!totals.length) return [1, 1];
  const more = dir === 'under' ? 1 : 0, low = Math.max(1, Math.min(...totals) + more);
  return [low, Math.max(low, Math.max(...totals) + more)];
}
export const teamLimits = (log, bet, who, dir) => lineLimits(log.filter(m => known(m, bet)).map(m => total(m, bet, who)), dir);
export function stepOf(log, view, bet = view.bet, who = view.who) {
  if (!hasLine(bet)) return null;
  const {start} = TEAM_BETS[bet];
  return clamp(view.lines[bet + who] ?? (who === 'both' ? start : Math.floor((start - .5) / 2) + 1), teamLimits(log, bet, who, view.dir));
}
export function happened(m, bet, who, step, dir) {
  if (bet === 'btts') return m.own.goals > 0 && m.opp.goals > 0;
  if (bet === 'win') return m.own.goals > m.opp.goals;
  return dir === 'under' ? total(m, bet, who) < step : total(m, bet, who) >= step;
}

// Spix's chance and price for one line of the next match: the option, or the nearest line that has one, or why not.
export function priceFor(match, {bet, who, dir, step}, teamId, limits = [1, 99]) {
  const read = match?.read;
  if (!read) {
    const opens = match?.fixture?.read?.opens_at, phase = match && matchPhase(match.fixture);
    if (phase) return {none: phase.note};
    return {none: match ? `Spix's chances for this match come out ${opens ? opensDay(opens) : 'nearer the match'}.` : "Spix's chances for this match could not load."};
  }
  const home = match.fixture.home.id === teamId, ours = who === 'own' ? home : !home;
  const market = bet === 'win' ? 'moneyline' : bet === 'btts' ? 'btts' : who === 'both' ? bet : `${ours ? 'home' : 'away'}_${bet}`;
  const side = bet === 'win' ? (home ? 'home' : 'away') : bet === 'btts' ? 'yes' : dir;
  let options = (read.markets || []).find(m => m.market === market)?.options || [];
  // Card lines come beside the markets and never carry Add (D61), unless the read lists them as a market.
  if (!options.length) options = (read.lines?.[market] || []).flatMap(l => l[dir]?.chance == null ? [] : [{side: dir, line: l.line, label: `${dir === 'over' ? 'Over' : 'Under'} ${l.line} ${bet}`, ...l[dir]}]);
  options = options.filter(o => o.side === side && o.chance != null);
  if (!hasLine(bet)) return options[0] ? {option: options[0], leg: addLegDetail(match, market, side, null)} : {none: 'Spix has no chance for this bet in this match.'};
  const option = options.find(o => o.line === step - .5);
  if (option) return {option, leg: addLegDetail(match, market, side, option.line)};
  const near = options.filter(o => o.line % 1 === .5 && o.line + .5 >= limits[0] && o.line + .5 <= limits[1]).sort((a, b) => Math.abs(a.line + .5 - step) - Math.abs(b.line + .5 - step))[0];
  return {none: near ? `Spix has no chance for ${step - .5} in this match.` : 'Spix has no chance for this bet in this match.', near: near || null};
}
export function priceRow(price, where) {
  if (!price) return '<div class="pp-price"><p>Loading Spix\'s chances…</p></div>';
  if (!price.option) return `<div class="pp-price"><p>${escape(price.none)}</p>${price.near ? `<button type="button" class="pp-link" data-rung="${price.near.line + .5}">Go to ${escape(price.near.side)} ${price.near.line}</button>` : ''}</div>`;
  const o = price.option;
  return `<div class="pp-price"><p><b>${escape(o.label)}</b><small>Spix gives it <b>${pct(o.chance)}</b> ${escape(where)}. That is for this match only; the count is past matches.</small></p>
    <div>${o.typical_price == null ? '' : `<span class="pp-odds">${Number(o.typical_price).toFixed(2)}</span>`}${price.leg ? `<button type="button" class="pp-add" data-act="leg:" aria-label="Add ${escape(o.label)} to the slip">Add</button>` : ''}</div></div>`;
}

// ----- The chart. A row: {id, parts: [{n, cls}], hit, axis, name}. Tall counts draw one bar a side, not blocks. -----
export function barChart(rows, {unit, limits, step, picked, small = false, text = ''}) {
  const n = rows.length, tag = small ? 'div' : 'button';
  const bars = row => { let k = 0; return row.parts.map(p => !p.n ? '' : unit < 13 ? `<span class="pp-b ${p.cls || ''}" style="--i:0;height:${Math.max(3, p.n * unit - 2)}px"></span>` : Array.from({length: p.n}, () => `<span class="pp-b ${p.cls || ''}" style="--i:${k++};height:${unit - 3}px"></span>`).join('')).join('') || '<span class="pp-zero">0</span>'; };
  const line = step == null ? '' : small ? `<div class="pp-line still" style="bottom:${height(step, unit)}px" aria-hidden="true"></div>` : lineMark(limits, {step, text, style: `bottom:${height(step, unit)}px`});
  return `<div class="pp-chart${n > 12 ? ' many' : ''}${small ? ' small' : ''}${step == null || small ? ' whole' : ''}" style="--n:${n}"><div class="pp-plot">${rows.map(r => `<${tag} class="pp-col${r.hit ? ' y' : ''}"${small ? '' : ` type="button" data-match="${escape(r.id)}" aria-pressed="${r.id === picked}"`} ${small ? 'role="img" ' : ''}aria-label="${escape(r.name)}">${bars(r)}</${tag}>`).join('')}${line}</div>
    <div class="pp-axis" aria-hidden="true">${rows.map(r => `<span${small ? '' : ` data-match="${escape(r.id)}"`} class="${!small && r.id === picked ? 'on' : ''}">${r.axis}</span>`).join('')}</div></div>`;
}
const teamRow = (bet, who, step, dir, hit) => m => {
  const key = counted(bet);
  return {id: m.id, hit: hit(m), parts: [{n: m.own[key], cls: who === 'opp' ? 'other' : ''}, {n: m.opp[key], cls: who === 'own' ? 'other' : 'two'}],
    axis: `${crest(m.opponent)}<b>${escape(code(m.opponent))}</b><small>${m.home ? 'H' : 'A'}</small>`,
    name: `${m.home ? 'v' : 'at'} ${m.opponent?.name || 'Opponent'}, ${dayOf(m.date)}: ${hasLine(bet) ? total(m, bet, who) : `${m.own.goals}–${m.opp.goals}`}`};
};
const topOf = (list, bet, step) => Math.max(3, step || 0, ...list.map(m => m.own[counted(bet)] + m.opp[counted(bet)]));
export const teamUnit = (log, view) => TALL / topOf(teamInView(log, view.bet, view), view.bet, hasLine(view.bet) ? teamLimits(log, view.bet, view.who, view.dir)[1] : 0);
export function teamLine(log, view) {
  const step = stepOf(log, view);
  return step == null ? null : {key: view.bet + view.who, step, unit: teamUnit(log, view), limits: teamLimits(log, view.bet, view.who, view.dir)};
}

const upper = s => s[0].toUpperCase() + s.slice(1);
const lineWords = (bet, who, step, dir, own, opp) => `${dir} ${step - .5} ${TEAM_BETS[bet].noun}${who === 'own' ? ` for ${own}` : who === 'opp' ? ` for ${opp}` : ''}`;
export const record = log => {
  const done = log.filter(m => m.own.goals != null && m.opp.goals != null), won = done.filter(m => m.own.goals > m.opp.goals).length, drawn = done.filter(m => m.own.goals === m.opp.goals).length;
  return {won, drawn, lost: done.length - won - drawn, form: done.slice(-5).map(m => m.own.goals > m.opp.goals ? 'W' : m.own.goals < m.opp.goals ? 'L' : 'D')};
};
export function matchFoot(m, name) {
  const cols = [['Goals', 'goals'], ['Shots', 'shots'], ['On target', 'sot'], ['Corners', 'corners'], ['Cards', 'cards'], ['Fouls', 'fouls']].filter(([, k]) => m.own[k] != null && m.opp[k] != null);
  const row = (label, v) => `<tr><th scope="row">${escape(label)}</th>${cols.map(([, k]) => `<td>${v[k]}</td>`).join('')}</tr>`;
  const score = m.own.goals == null ? '' : `, ${m.home ? `${m.own.goals}–${m.opp.goals}` : `${m.opp.goals}–${m.own.goals}`}`;
  return `<div class="pp-match sides">${crest(m.opponent)}<div><h3>${m.home ? 'v' : 'at'} ${escape(m.opponent?.name || 'Opponent')}${score}<small>${dayOf(m.date)}, ${escape(plain(m.competition))}</small></h3>${m.scope ? `<button type="button" class="pp-link" data-act="report:${escape(m.id)}">Full match report</button>` : ''}</div>
    <table><thead><tr><td></td>${cols.map(([label]) => `<th scope="col">${label}</th>`).join('')}</tr></thead><tbody>${row(name, m.own)}${row(code(m.opponent), m.opp)}</tbody></table></div>`;
}

function opponentCard(match, view, teamId, step) {
  if (!match) return '';
  const {bet, who, dir} = view, side = match.fixture.home.id === teamId ? 'away' : 'home', team = match.fixture[side], theirs = who === 'own' ? 'opp' : who === 'opp' ? 'own' : 'both';
  const list = opponentLog(match.teams?.[side]).filter(m => known(m, bet)).slice(-(view.period === '5' ? 5 : 10));
  if (!list.length) return '';
  const hit = m => bet === 'win' ? m.own.goals < m.opp.goals : happened(m, bet, theirs, step, dir), unit = 128 / topOf(list, bet, step);
  const what = bet === 'win' ? 'matches they lost' : bet === 'btts' ? 'matches where both scored' : `matches with ${lineWords(bet, theirs, step, dir, team.name, 'their opponent')}`;
  return `<section class="pp-card pp-pan"><h2 class="cond">${escape(team.name)}, same bet</h2><p class="pp-big small"><b>${list.filter(hit).length} of ${list.length}</b> ${escape(what)}</p>
    <div class="pp-key"><span><i class="hit"></i>${escape(team.name)}</span><span><i class="two"></i>Their opponent</span></div>${barChart(list.map(teamRow(bet, theirs, step, dir, hit)), {unit, step, small: true})}</section>`;
}
function pairCard(log, view, list, first, hit) {
  const others = Object.keys(TEAM_BETS).filter(b => b !== view.bet), second = others.includes(view.second) ? view.second : 'goals', at = b => stepOf(log, view, b, 'both');
  const label = b => hasLine(b) ? upper(lineWords(b, 'both', at(b), view.dir)) : TEAM_BETS[b].label, both = m => known(m, second) && hit(m) && happened(m, second, 'both', at(second), view.dir);
  return `<section class="pp-card pp-pan"><h2 class="cond">Two bets together</h2><p><b>${escape(upper(first))}</b> and</p><div class="pp-pills wrap" role="group" aria-label="Second bet">${others.map(b => `<button type="button" data-set="second:${b}" aria-pressed="${b === second}">${label(b)}</button>`).join('')}</div>
    <p class="pp-big small" aria-live="polite"><b>${list.filter(both).length} of ${list.length}</b> matches had both</p><div class="pp-cells" style="--n:${list.length}">${list.map(m => `<span class="${both(m) ? 'y' : ''}" title="${escape(m.opponent?.name || '')}">${list.length > 12 ? '' : crest(m.opponent)}</span>`).join('')}</div></section>`;
}
const mean = (list, pick) => { const v = list.map(pick).filter(x => x != null); return v.length ? (v.reduce((a, b) => a + b, 0) / v.length).toFixed(1) : '–'; };
export function teamSeason(log, label, picker = '') {
  const names = [...new Set(log.map(m => m.competition))], groups = names.map(c => [plain(c), log.filter(m => m.competition === c)]);
  const rows = [...groups, ['At home', log.filter(m => m.home)], ['Away', log.filter(m => !m.home)], ['All matches', log]].filter(([, l]) => l.length);
  const cols = [['Scored', m => m.own.goals], ['Conceded', m => m.opp.goals], ['Corners won', m => m.own.corners], ['Corners against', m => m.opp.corners], ['Cards', m => m.own.cards], ['Opponent cards', m => m.opp.cards]];
  return `<section class="pp-season"><div class="pp-top"><h2 class="cond">Season ${escape(label)} <small>per match</small></h2>${picker}</div><div class="pp-scroll" tabindex="0" role="region" aria-label="Season so far, per match"><table><thead><tr><th scope="col">Matches</th><th scope="col">Played</th><th scope="col">Won</th>${cols.map(([l]) => `<th scope="col">${l}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(([name, l]) => `<tr><th scope="row">${escape(name)}</th><td>${l.length}</td><td>${record(l).won}</td>${cols.map(([, f]) => `<td>${mean(l, f)}</td>`).join('')}</tr>`).join('')}</tbody></table></div></section>`;
}

// `matches` holds what the match route returned by event: undefined while it loads, null when it failed.
export function chosenNext(upcoming, view) {
  const list = upcoming?.matches || [];
  return list.find(m => m.event_id === view.next) || list[0] || null;
}
function nextBlock(upcoming, view, matches) {
  const list = upcoming?.matches || [], m = chosenNext(upcoming, view);
  if (!m) return '';
  const pills = list.length < 2 ? '' : `<div class="pp-pills pp-nexts" role="group" aria-label="Next matches">${list.map(x => { const o = x.venue === 'away' ? x.home : x.away; return `<button type="button" data-set="next:${escape(x.event_id)}" aria-pressed="${x === m}">${crest(o)}<span>${x.venue === 'away' ? 'at' : 'v'} ${escape(o.name)}</span><small>${dayOf(x.kickoff)}</small></button>`; }).join('')}</div>`;
  return `<div class="pp-stack">${pills}${nextMatch({match: m, picks: matches[m.event_id]?.read?.picks || []})}</div>`;
}
export function teamPrice({subject, log, upcoming, matches}, view) {
  const next = chosenNext(upcoming, view);
  if (!next || matches[next.event_id] === undefined) return null;
  return priceFor(matches[next.event_id], {...view, step: stepOf(log, view)}, subject.id, hasLine(view.bet) ? teamLimits(log, view.bet, view.who, view.dir) : undefined);
}
export function teamPage(data, view) {
  const {subject, log, upcoming, matches} = data, {bet, who, dir} = view, name = subject.name;
  if (!log.length) return nextBlock(upcoming, view, matches);
  const step = stepOf(log, view), at = teamLine(log, view), list = teamInView(log, bet, view), n = list.length, hit = m => happened(m, bet, who, step, dir), hits = list.filter(hit).length;
  const tally = b => { const w = b === bet ? who : 'both', l = teamInView(log, b, view); return `${l.filter(m => happened(m, b, w, stepOf(log, view, b, w), dir)).length}/${l.length}`; };
  const words = bet === 'btts' ? 'where both scored' : bet === 'win' ? `${name} won` : `with ${lineWords(bet, who, step, dir, name, 'their opponent')}`;
  let ladder = '';
  if (at && at.limits[1] > at.limits[0]) {
    const row = rungs(at.limits[1], step, view.from[at.key + dir], at.limits[0]);
    view.from[at.key + dir] = row[0];
    ladder = `<div class="pp-ladder" role="group" aria-label="Line">${row.map(s => `<button type="button" data-rung="${s}" aria-pressed="${s === step}"><b>${s - .5}</b><small>${list.filter(m => happened(m, bet, who, s, dir)).length} of ${n}</small></button>`).join('')}</div>`;
  }
  const next = chosenNext(upcoming, view), picked = list.find(m => m.id === view.match) || list.at(-1), set = (key, label, options) => segment('set', label, `${key}:${view[key]}`, options.map(([v, text]) => [`${key}:${v}`, escape(text)]));
  const other = next && (next.venue === 'away' ? next.home : next.away), match = next && matches[next.event_id];
  const chart = n ? barChart(list.map(teamRow(bet, who, step, dir, hit)), {unit: teamUnit(log, view), limits: at?.limits, step, picked: picked.id, text: step == null ? '' : String(step - .5)}) : `<p class="pp-none">No ${view.venue === 'all' ? '' : view.venue + ' '}matches with this number yet.</p>`;
  const first = bet === 'btts' ? 'both teams to score' : bet === 'win' ? `${name} to win` : lineWords(bet, who, step, dir, name, 'their opponent'), against = opponentCard(match, view, subject.id, step);
  return `${nextBlock(upcoming, view, matches)}
    <div class="pp-pills" role="group" aria-label="Bet">${Object.entries(TEAM_BETS).map(([b, x]) => `<button type="button" data-set="bet:${b}" aria-pressed="${b === bet}">${x.label}<small>${tally(b)}</small></button>`).join('')}</div>
    <section class="pp-card pp-play"><div class="pp-in"><div class="pp-top"><p class="pp-big" aria-live="polite"><b>${hits} of ${n}</b> ${view.venue === 'all' ? '' : view.venue + ' '}matches ${escape(words)}</p>${ladder}</div>
      ${next ? priceRow(teamPrice(data, view), `${next.venue === 'away' ? 'at' : 'v'} ${other.name}, ${dayOf(next.kickoff)}`) : ''}
      <div class="pp-cuts"><div>${at ? set('dir', 'Over or under', [['over', 'Over'], ['under', 'Under']]) + set('who', 'Whose', [['both', 'Match'], ['own', name], ['opp', 'Opponent']]) : ''}${set('period', 'How many matches', [['5', 'Last 5'], ['10', 'Last 10'], ['season', 'Season']])}${set('venue', 'Where', [['all', 'All'], ['home', 'Home'], ['away', 'Away']])}</div></div>
      <div class="pp-key"><span><i class="hit"></i>${escape(name)}</span><span><i class="two"></i>Opponent</span><span><i></i>${bet === 'win' ? 'Not a win' : 'Did not happen'}</span>${at && n ? DRAG_TIP : ''}</div>${chart}</div>${n ? matchFoot(picked, code(subject)) : ''}</section>
    <div class="pp-two${against ? '' : ' one'}">${against}${n ? pairCard(log, view, list, first, hit) : ''}</div>
    <p class="pp-note">Past matches in the leagues and European cups Spix follows. They show what has happened; Spix's chance is its own estimate for the next match.</p>`;
}
