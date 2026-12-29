// The Research Area's main page (D166): the next matches by day and what players and teams keep doing before them.
// Pure functions returning HTML; research.js places them and wires the clicks.
import {escape} from './insight.js?v=research-20261229d';
import {crest} from './upcoming.js?v=research-20261229d';

const local = (iso, options) => new Date(iso).toLocaleString('en-GB', options);
const dayKey = date => `${date.getFullYear()}-${date.getMonth()}-${date.getDate()}`;
const dayMonth = date => date.toLocaleDateString('en-GB', {weekday: 'short', day: 'numeric', month: 'short'});
const clock = iso => local(iso, {hour: '2-digit', minute: '2-digit', hour12: false});
const initials = name => String(name || '').split(/[\s.\-]+/).filter(Boolean).map(w => w[0]).join('').slice(0, 2).toUpperCase();
const picture = (src, name, team) => `<span class="rh-pic${team ? ' team' : ''}" aria-hidden="true">${src ? `<img src="${escape(src)}" alt="" loading="lazy" data-fallback="${escape(initials(name))}">` : escape(initials(name))}</span>`;
const route = (area, id, scope) => [area, encodeURIComponent(id), scope].filter(Boolean).join('/');
const who = (go, pic, name, sub) => {
  const tag = go ? 'button' : 'div';
  return `<${tag} class="rh-who"${go ? ` type="button" data-go="${escape(go)}"` : ''}>${pic}<span><strong>${escape(name)}</strong><small>${escape(sub)}</small></span></${tag}>`;
};
export const cells = (values, hit) => `<span class="rh-cells" style="--n:${values.length}">${values.map(v => `<span class="${hit(v) ? 'y' : ''}">${v}</span>`).join('')}</span>`;

// Matches grouped by the viewer's own day, in kickoff order.
export function byDay(fixtures, now = new Date()) {
  const days = new Map(), tomorrow = new Date(now); tomorrow.setDate(now.getDate() + 1);
  for (const f of [...fixtures].sort((a, b) => new Date(a.kickoff) - new Date(b.kickoff))) {
    const date = new Date(f.kickoff), key = dayKey(date);
    if (!days.has(key)) days.set(key, {title: key === dayKey(now) ? 'Today' : key === dayKey(tomorrow) ? 'Tomorrow' : dayMonth(date), date: dayMonth(date), matches: []});
    days.get(key).matches.push(f);
  }
  const list = [...days.values()];
  if (list[0]?.title === 'Today' && list[0].matches.every(f => new Date(f.kickoff).getHours() >= 17)) list[0].title = 'Tonight';
  return list;
}

function playerSide(f, team) {
  const p = team.on_target;
  if (p) return who(route('players', p.player_id, p.scope), picture(p.photo_url, p.name), p.name, `On target in ${p.hits} of last ${p.of}`);
  const s = team.top_scorer;
  if (s) return who(route('players', s.player_id, s.scope), picture(s.photo_url, s.name), s.name, `${s.goals} ${s.goals === 1 ? 'goal' : 'goals'} in ${s.appearances}`);
  return '';
}
// A team's name is said once: its row carries the count, and the card's top line says what is counted.
function teamRow(f, team) {
  const o = team.over_2_5, st = team.standing, sub = o ? '' : st ? `${st.goals_for}–${st.goals_against} goals from ${st.played}` : '';
  return `<button type="button" class="rh-team" data-go="${escape(route('teams', team.id, st ? f.scope : null))}">${crest(team)}<span class="rh-name"><strong class="cond">${escape(team.name)}</strong>${sub ? `<small>${escape(sub)}</small>` : ''}${o ? `<span class="rh-bar" aria-hidden="true"><i style="width:${o.of ? o.hits / o.of * 100 : 0}%"></i></span>` : ''}</span>${o ? `<span class="rh-count"><b>${o.hits}</b> of ${o.of}</span>` : ''}</button>`;
}
function teamCard(f) {
  return `<article class="rh-match rh-duo"><div class="rh-line"><time datetime="${escape(f.kickoff)}">${clock(f.kickoff)}</time>${f.home.over_2_5 || f.away.over_2_5 ? '<span>Over 2.5 goals lately</span>' : ''}</div>${teamRow(f, f.home)}${teamRow(f, f.away)}</article>`;
}
function refereeSide(f) {
  const r = f.referee, last = r.last?.length >= 5 ? r.last : [], c = r.cards; // fewer than five say too little
  const sub = last.length ? `4+ cards in ${last.filter(v => v >= 4).length} of last ${last.length}` : c ? `${Math.round(c.cards_per_match * 10) / 10} cards a match` : 'Fewer than 15 matches in a recent season';
  return who(r.referee_key && route('referees', r.referee_key), '', r.name, sub) + (last.length ? cells(last, v => v >= 4) : '');
}
export function matchCard(f, area) {
  if (area === 'teams') return teamCard(f);
  const side = area === 'referees' ? refereeSide(f) : playerSide(f, f.home) + playerSide(f, f.away);
  return `<article class="rh-match"><div class="rh-top"><div class="rh-teams">${[f.home, f.away].map(t => `<div class="cond">${crest(t)}<span>${escape(t.name)}</span></div>`).join('')}</div><time datetime="${escape(f.kickoff)}">${clock(f.kickoff)}</time></div>
    ${side ? `<div class="rh-side">${side}</div>` : ''}</article>`;
}
export function nextMatches(data, area, now = new Date()) {
  const list = (data.weekend?.fixtures || []).filter(f => area !== 'referees' || f.referee);
  if (!list.length) return '';
  return `<section class="rh-block" aria-labelledby="nextTitle"><div class="sec-h"><h3 id="nextTitle">${area === 'referees' ? 'Referees for the next matches' : 'Next matches'}</h3><small>${escape(data.league.label)}</small></div>
    <div class="rh-rail" tabindex="0" role="region" aria-label="Next matches by day. Scroll sideways for more.">${byDay(list, now).map(d => `<div class="rh-day"><h4>${d.title}${d.title === d.date ? '' : ` <span>${d.date}</span>`}</h4><div>${d.matches.map(f => matchCard(f, area)).join('')}</div></div>`).join('')}</div></section>`;
}

export const RUNS = {
  players: [['on_target', '1+ on target'], ['shots', '3+ shots'], ['goals', 'Scored'], ['fouls', '2+ fouls'], ['booked', 'Booked']],
  teams: [['over_2_5', 'Over 2.5 goals'], ['corners', '5+ corners'], ['cards', '2+ cards'], ['scored', 'Scored']]
};
export function runsBlock(data, area, wanted) {
  const runs = data.runs?.[area], tabs = (RUNS[area] || []).filter(([key]) => runs?.[key]?.length);
  if (!tabs.length) return '';
  const active = tabs.some(([key]) => key === wanted) ? wanted : tabs[0][0];
  const rows = runs[active].map(r => {
    const n = r.next, k = n && new Date(n.kickoff);
    return `<button type="button" class="rh-run" data-go="${escape(route(area, r.id, r.scope))}"><span class="rh-who">${picture(r.image_url, r.name, area === 'teams')}<span><strong>${escape(r.name)}</strong>${r.team ? `<small>${escape(r.team)}</small>` : ''}</span></span>
      <span class="rh-next">${n ? `<b>${n.venue === 'home' ? 'v' : 'at'} ${escape(n.opponent)}</b>${dayMonth(k)}, ${clock(n.kickoff)}` : ''}</span>${cells(r.values, v => v >= r.line)}<span class="rh-count"><b>${r.hits}</b> of ${r.of}</span></button>`;
  }).join('');
  return `<section class="rh-block" aria-labelledby="runsTitle"><div class="sec-h"><h3 id="runsTitle">Most often lately</h3><small>Last 10 matches, newest on the right. Blue means it happened.</small></div>
    <div class="rh-pills" role="group" aria-label="Bet">${tabs.map(([key, label]) => `<button type="button" data-run="${key}" aria-pressed="${key === active}">${label}</button>`).join('')}</div>
    <div class="rh-list">${rows}</div><p class="note">${area === 'players' ? 'Regular starters' : 'Teams'} with a match in the next 7 days. These are past matches, and any run can end.</p></section>`;
}
