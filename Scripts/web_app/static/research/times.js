// When goals and cards came (D173, owner 29 Dec): a match's halves, and the chart by minute the team, player and referee
// pages share. The minutes come with each match (`events`, D174) and start on 4 August 2026: a match without them is left
// out, never counted as none. Added time counts with its half; extra time counts in the full match only.
import {escape} from './insight.js?v=research-20261229d';
import {segment, TALL} from './line.js?v=research-20261229d';

const BANDS = ['1–15', '16–30', '31–45', '46–60', '61–75', '76–90'];
export const bandOf = minute => Math.max(0, Math.min(5, Math.floor((minute - 1) / 15)));
export const firstHalf = t => t.m <= 45;
const inTime = t => t.minute != null && t.minute <= 90;
const at = t => ({...t, m: t.minute, text: `${t.minute}${t.extra ? `+${t.extra}` : ''}′`});
// {goals, missed, cards}, each {m, text, side, …} in match order, or null. `cards` alone is null when its count is unsure.
export function timesOf(events) {
  if (!events?.goals) return null;
  const list = rows => (rows || []).filter(inTime).map(at);
  return {goals: list(events.goals), missed: list(events.missed_penalties), cards: events.cards ? list(events.cards) : null};
}

export const LOOK = now => segment('set', 'Chart', `look:${now}`, [['look:matches', 'Match by match'], ['look:minutes', 'By minute']]).replace('class="pp-seg"', 'class="pp-seg pp-look"');
export const HALF = now => segment('set', 'Which half', `half:${now}`, [['half:all', 'Full match'], ['half:1', '1st half'], ['half:2', '2nd half']]);
export const halfWords = half => half === 'all' ? '' : ` in the ${half === '1' ? 'first' : 'second'} half`;
// What the minutes say, in the price row's place.
export const lead = (text, small) => `<div class="pp-price"><p><b>${escape(text)}</b><small>${escape(small)}</small></p></div>`;

// `rows`: one per match, {crest, title, times: [{m, text, cls, mark}]}. The column on show is the one tapped, or the one
// that happened in most matches. `whose` ends the sentence, as in "with a goal for Barcelona".
export function minutes(rows, view, {one, many, whose = ''}) {
  const bands = BANDS.map((name, i) => { const hits = rows.map(r => r.times.filter(t => bandOf(t.m) === i)); return {name, hits, all: hits.flat(), of: hits.filter(h => h.length).length}; });
  const unit = (TALL - 6) / Math.max(3, ...bands.map(b => b.all.length)), busiest = bands.reduce((best, b, i) => b.of > bands[best].of ? i : best, 0);
  const on = view.band == null ? busiest : Number(view.band), band = bands[on], n = rows.length, count = b => `${b.all.length} ${b.all.length === 1 ? one : many}`;
  const second = t => t.cls === 'two' ? 1 : 0;
  const cols = bands.map((b, i) => `<button type="button" class="pp-col y" data-set="band:${i}" aria-pressed="${i === on}" aria-label="Minutes ${b.name}: ${count(b)}, in ${b.of} of ${n} matches">${[...b.all].sort((x, y) => second(x) - second(y)).map(t => `<span class="pp-b ${t.cls || ''}" style="--i:0;height:${Math.max(2, Math.min(46, unit - 3))}px">${unit > 17 ? t.mark || '' : ''}</span>`).join('') || '<span class="pp-zero">0</span>'}</button>`).join('');
  const hits = band.hits.map((h, i) => [rows[i], h]).filter(([, h]) => h.length);
  return {words: `<b>${band.of} of ${n}</b> matches with a ${one}${escape(whose)} in minutes ${band.name}`,
    chart: `<div class="pp-chart whole mins" style="--n:6"><div class="pp-plot">${cols}<i class="pp-half" aria-hidden="true"></i></div><div class="pp-axis" aria-hidden="true">${bands.map((b, i) => `<span data-set="band:${i}" class="${i === on ? 'on' : ''}"><b>${b.name}</b><small>${b.of} of ${n}</small></span>`).join('')}</div></div>`,
    foot: `<div class="pp-match pp-band"><h3>Minutes ${band.name}<small>${count(band)} in ${n} matches</small></h3><div class="pp-when-list">${hits.map(([r, h]) => `<span>${r.crest}${r.title ? `<b>${escape(r.title)}</b> ` : ''}${h.map(t => t.text).join(', ')}</span>`).join('') || `No ${many} in these minutes.`}</div></div>`};
}
export const ADDED = '<span class="pp-quiet">Added time counts in 31–45 and 76–90</span>';
