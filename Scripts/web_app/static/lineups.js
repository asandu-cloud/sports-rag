/* Line-ups (D134, owner 25 Nov, version A): one section for the match page and the Research Area's Team news, from
   the lineups block of /api/research/matches/{event_id} (D135, behind SPIX_LINEUPS; null while the switch is off).
   Since 3 Dec (owner, D144 follow-up) both named elevens share one vertical pitch, home at the top and away at the foot,
   each player where API-Football's grid puts them, with the match's cards and goals on their discs and the benches
   under the pitch (beside it when the section is wide). Until a team names its eleven, the players with most starts in
   its last 5, by line: a record of past starts, never a prediction. The Research Area's shadow root calls the same
   functions through window, and adopts a copy of lineups.css. */
const LU_POSITIONS = {G: 'goalkeeper', D: 'defender', M: 'midfielder', F: 'forward'};
const LU_ORDER = ['G', 'D', 'M', 'F'];
const LU_LINES = {G: 'Goalkeeper', D: 'Defence', M: 'Midfield', F: 'Attack'};
const LU_SHORT_POS = {G: 'GK', D: 'DF', M: 'MF', F: 'FW'};
const LU_PARTICLES = ['van', 'von', 'de', 'da', 'di', 'do', 'dos', 'del', 'della', 'der', 'den', 'le', 'la', 'ter', 'ten', 'mac'];
// API-Football's short codes for a match under way or over (as the board's Live tab and the match view read them).
const LU_KICKED = ['1H', 'HT', '2H', 'ET', 'BT', 'P', 'LIVE', 'INT', 'SUSP', 'FT', 'AET', 'PEN', 'AWD', 'WO', 'ABD'];
const LU_RECHECK = 5 * 60 * 1000, LU_FROM = 75 * 60 * 1000, LU_UNTIL = 15 * 60 * 1000;
const PAST_STARTS = "the players who started most of each team's last 5 matches";

const luEsc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const luCap = word => word ? word[0].toUpperCase() + word.slice(1) : '';

// The pitch's name: initials dropped, then the surname: from a particle on ("J. van Hecke": "van Hecke"), else the
// last word ("Mateus Fernandes": "Fernandes"); a single name stays whole ("Pedri").
function luShortName(name) {
  const words = String(name || '').split(/\s+/).filter(word => word && !/^\p{L}\.$/u.test(word));
  if (words.length < 2) return words[0] || String(name || '');
  const at = words.findIndex(word => LU_PARTICLES.includes(word.toLowerCase()));
  return at >= 0 ? words.slice(at).join(' ') : words[words.length - 1];
}

// Rows from the keeper out: API-Football's grid ("row:column") when every starter has one, else by position.
function luRows(xi) {
  const cells = xi.map(p => /^(\d+):(\d+)$/.exec(p.grid || ''));
  if (xi.length && cells.every(Boolean)) {
    const rows = new Map();
    xi.forEach((p, i) => { const row = Number(cells[i][1]); rows.set(row, [...(rows.get(row) || []), [Number(cells[i][2]), p]]); });
    return [...rows.keys()].sort((a, b) => a - b).map(row => rows.get(row).sort((a, b) => a[0] - b[0]).map(([, p]) => p));
  }
  const line = p => LU_ORDER.includes(p.position) ? p.position : 'M';
  return LU_ORDER.map(key => xi.filter(p => line(p) === key)).filter(row => row.length);
}

// Where each starter stands in his team's half, in percent of that half. Home defends the top goal, so its rows run
// down from the keeper and its columns read right to left (API-Football's column 1 is the team's own right);
// away is the mirror. Rows sit evenly from near the goal line to near halfway.
function luPlaces(xi, side) {
  const rows = luRows(xi), last = Math.max(rows.length - 1, 1);
  return rows.flatMap((row, r) => {
    const ordered = side === 'home' ? [...row].reverse() : row;
    const y = side === 'home' ? 9 + r * (88 - 9) / last : 88 - r * (88 - 15) / last;
    return ordered.map((p, i) => ({p, x: (i + 0.5) / ordered.length * 100, y}));
  });
}

const luNamed = side => Boolean(side?.start_xi?.length);
// confirmed | partial | waiting | off (no block: the switch is off) | unavailable | missed (under way or over, no eleven).
// Without a status (the match page: the board's card has none), the clock says whether a match began when the switch
// is off; with it on, the backend's "unavailable" already covers a closed window.
function luState(match, now = new Date()) {
  const l = match.lineups, sides = {home: luNamed(l?.home), away: luNamed(l?.away)};
  const code = String(match.fixture?.status || '').toUpperCase();
  let kind = sides.home && sides.away ? 'confirmed' : sides.home || sides.away ? 'partial'
    : l == null ? 'off' : l.status === 'unavailable' ? 'unavailable' : 'waiting';
  if (code ? LU_KICKED.includes(code) && ['off', 'waiting', 'unavailable'].includes(kind)
    : kind === 'off' && Date.parse(match.fixture?.kickoff) <= now.getTime()) kind = 'missed';
  return {kind, sides};
}

// The match page asks again every 5 minutes while an eleven may still come: 75 minutes before kickoff to 15 after.
function luRecheckIn(match, now = new Date()) {
  if (!['waiting', 'partial'].includes(luState(match, now).kind)) return null;
  const toKickoff = Date.parse(match.fixture?.kickoff) - now.getTime();
  return toKickoff <= LU_FROM && toKickoff >= -LU_UNTIL ? LU_RECHECK : null;
}

const luProfile = p => { const id = p.research_id !== undefined ? p.research_id : p.player_id;
  return /^[1-9]\d*$/.test(String(id ?? '')) ? `players/${id}` : null; };
const luLink = (p, html, label) => { const route = luProfile(p);
  return route ? `<a class="lu-link" href="/app#research/${route}" data-research-route="${route}"${label ? ` aria-label="${luEsc(label)}"` : ''}>${html}</a>` : null; };
const luTeamName = (match, side) => match.teams?.[side]?.team?.name || match.fixture?.[side]?.name || (side === 'home' ? 'Home' : 'Away');
const luLogo = (match, side) => match.fixture?.[side]?.logo_url || match.teams?.[side]?.team?.logo_url || '';

// The match's own cards and goals for one starter: the events of his side whose player name ends in his surname,
// when no team-mate shares it. An own goal counts for the other side, so it is left off.
const LU_MARKS = {yellow: 'y', red: 'r', second_yellow: 'r', goal: 'g', penalty: 'g'};
function luMarks(p, xi, events, side) {
  const key = luShortName(p.name).toLowerCase(), ends = e => String(e.player || '').toLowerCase().endsWith(key);
  if (!events?.length || xi.filter(q => luShortName(q.name).toLowerCase() === key).length > 1) return '';
  const mine = events.filter(e => e.side === side[0] && LU_MARKS[e.type] && ends(e));
  if (!mine.length) return '';
  const words = {y: 'yellow card', r: 'red card', g: 'goal'};
  const label = mine.map(e => `${words[LU_MARKS[e.type]]} ${e.minute}${e.extra ? `+${e.extra}` : ''}'`).join(', ');
  return `<span class="lu-marks" title="${luEsc(label)}">${mine.map(e => `<i class="lu-m ${LU_MARKS[e.type]}"></i>`).join('')}</span><span class="lu-sr">, ${luEsc(label)}</span>`;
}

function luPlayer(p, xi, events, side, {x, y}) {
  const label = [p.name, p.number != null ? `number ${p.number}` : '', LU_POSITIONS[p.position] || ''].filter(Boolean).join(', ');
  const short = luEsc(luShortName(p.name));
  const name = luLink(p, short, label) || `<span class="lu-name"><span aria-hidden="true">${short}</span><span class="lu-sr">${luEsc(label)}</span></span>`;
  return `<span class="lu-p ${side[0]}" role="listitem" title="${luEsc(p.name)}" style="left:${x.toFixed(1)}%;top:${y.toFixed(1)}%"><span class="lu-disc" aria-hidden="true">${luEsc(p.number ?? p.position ?? '')}</span>${luMarks(p, xi, events, side)}${name}</span>`;
}

function luTeamBar(match, side) {
  const team = match.lineups?.[side] || {}, coach = typeof team.coach === 'string' ? team.coach : team.coach?.name, logo = luLogo(match, side);
  return `<div class="lu-tbar">${logo ? `<img class="lu-crest" src="${luEsc(logo)}" alt="" loading="lazy">` : ''}<span class="lu-tn"><strong>${luEsc(luTeamName(match, side))}</strong>${coach ? `<small>Coach ${luEsc(coach)}</small>` : ''}</span>${luNamed(team) && team.formation ? `<span class="lu-fm">${luEsc(team.formation)}</span>` : ''}</div>`;
}

const LU_FIELD = `<svg class="lu-lines" viewBox="0 0 68 112" preserveAspectRatio="none" aria-hidden="true"><rect x="2" y="2" width="64" height="108" rx="1"/><line x1="2" y1="56" x2="66" y2="56"/><circle cx="34" cy="56" r="8.4"/><rect x="15" y="2" width="38" height="15"/><rect x="25" y="2" width="18" height="5.5"/><rect x="15" y="95" width="38" height="15"/><rect x="25" y="104.5" width="18" height="5.5"/></svg>`;

// Both halves on one pitch; a side that has not named its eleven says so in its half.
function luBoard(match, events) {
  const half = side => {
    const team = match.lineups?.[side], name = luTeamName(match, side);
    if (!luNamed(team)) return `<div class="lu-half ${side}"><p class="lu-wait">${luEsc(name)} have not named their eleven yet.</p></div>`;
    return `<div class="lu-half ${side}" role="list" aria-label="${luEsc(name)} starting eleven">${luPlaces(team.start_xi, side).map(place => luPlayer(place.p, team.start_xi, events, side, place)).join('')}</div>`;
  };
  return `<div class="lu-board">${luTeamBar(match, 'home')}<div class="lu-field">${LU_FIELD}${half('home')}${half('away')}</div>${luTeamBar(match, 'away')}</div>`;
}

function luBench(match, side) {
  const bench = match.lineups?.[side]?.bench || [];
  if (!bench.length) return '';
  return `<div class="lu-bench"><h3>${luEsc(luTeamName(match, side))} bench</h3><ul>${bench.map(p => `<li><b>${luEsc(p.number ?? '')}</b><span>${luLink(p, luEsc(p.name)) || luEsc(p.name)}</span><em>${LU_SHORT_POS[p.position] || ''}</em></li>`).join('')}</ul></div>`;
}

// The past-starts list, by line: the block's own (keeper and ten outfield) or, without one, the match view's 8
// outfield shooters.
function luMost(match, side) {
  const own = match.lineups?.likely?.[side], list = own || match.teams?.[side]?.shooters || [];
  const line = p => LU_ORDER.includes(p.position) ? p.position : 'M';
  const row = p => { const starts = Number(p.starts_last_5) || 0;
    return `<li title="${luEsc(p.name)}"><span>${luLink(p, luEsc(luShortName(p.name)), p.name) || luEsc(luShortName(p.name))}</span><span class="lu-sq" role="img" aria-label="Started ${starts} of the last 5">${[0, 1, 2, 3, 4].map(i => i < starts ? '<i class="on"></i>' : '<i></i>').join('')}</span></li>`; };
  const lines = LU_ORDER.map(key => [key, list.filter(p => line(p) === key).sort((a, b) => b.starts_last_5 - a.starts_last_5)]).filter(([, rows]) => rows.length);
  return `<div class="lu-team"><div class="lu-th"><strong>${luEsc(luTeamName(match, side))}</strong><span>Most starts, last 5</span></div>
    ${lines.length ? lines.map(([key, rows]) => `<p class="lu-line">${LU_LINES[key]}</p><ul class="lu-list">${rows.map(row).join('')}</ul>`).join('') : '<p class="lu-note">No recent starts recorded.</p>'}
    ${lines.length && !own ? '<p class="lu-note">Outfield players only.</p>' : ''}</div>`;
}

function luLead(match, {kind, sides}) {
  const below = `Below, ${PAST_STARTS}. This is a record of past starts, not a prediction.`;
  if (kind === 'confirmed') return 'Both teams have named their starting eleven.';
  if (kind === 'partial') {
    const [named, other] = sides.home ? ['home', 'away'] : ['away', 'home'];
    return `${luTeamName(match, named)} have named their starting eleven. ${luTeamName(match, other)} have not named theirs yet: below, the players who started most of their last 5 matches, a record of past starts, not a prediction.`;
  }
  if (kind === 'waiting') return `Teams name their line-ups about 20 to 40 minutes before kickoff, and they show here. Until then, ${PAST_STARTS}. This is a record of past starts, not a prediction.`;
  if (kind === 'off') return `Teams name their line-ups about 20 to 40 minutes before kickoff. ${below}`;
  if (kind === 'unavailable') return `Spix's data provider has no line-ups for this match. ${below}`;
  return `Spix has no line-ups for this match. Below, ${PAST_STARTS} before it.`;
}

const LU_CHIPS = {confirmed: 'Confirmed', partial: 'One named', waiting: 'Not out yet', off: 'Not out yet', unavailable: 'Not available', missed: 'Not available'};

// The whole section. title: the caller's heading HTML (the match page's or Team news'), placed as given.
// events: the match's goals and cards (the Fixtures panel has them; the match page and Team news do not).
function spixLineups(match, {title = '', now = new Date(), events = []} = {}) {
  const state = luState(match, now), checked = match.lineups?.checked_at && state.kind !== 'off' && state.kind !== 'missed'
    ? new Date(match.lineups.checked_at).toLocaleTimeString('en-GB', {hour: '2-digit', minute: '2-digit'}) : '';
  const named = state.sides.home || state.sides.away;
  const below = named
    ? `<div class="lu-match">${luBoard(match, events)}<div class="lu-benches">${['home', 'away'].map(key => state.sides[key] ? luBench(match, key) : luMost(match, key)).join('')}</div></div>`
    : `<div class="lu-two">${luMost(match, 'home')}${luMost(match, 'away')}</div>`;
  return `<div class="lu"><div class="lu-head">${title}<span class="lu-chip${state.kind === 'confirmed' ? ' ok' : ''}">${LU_CHIPS[state.kind]}</span>${checked ? `<span class="lu-when">Checked ${checked}</span>` : ''}</div>
    <p class="lu-lead">${luEsc(luLead(match, state))}</p>
    ${below}${state.kind === 'confirmed' ? '' : `<p class="lu-note">Injuries and suspensions are not in Spix&#39;s data yet.</p>`}</div>`;
}
