// The timetable day strip (D145, owner 4 Dec): large date numbers with the weekday under them, grouped into weeks
// that start on Monday ("Last week", "This week", "Next week"). Matchday, Best Bets and Fixtures draw their own
// buttons around these cells; the look is timetable.css. Dates are plain YYYY-MM-DD days.
const TT_WEEKDAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
const TT_MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const ttUtc = iso => new Date(iso + 'T00:00:00Z');
const ttMonday = iso => { const d = ttUtc(iso); return d.getTime() - ((d.getUTCDay() + 6) % 7) * 864e5; };

function ttWeekName(iso, todayIso) {
  const weeks = Math.round((ttMonday(iso) - ttMonday(todayIso)) / (7 * 864e5));
  if (weeks === 0) return 'This week';
  if (weeks === -1) return 'Last week';
  if (weeks === 1) return 'Next week';
  const monday = new Date(ttMonday(iso));
  return `Week of ${monday.getUTCDate()} ${TT_MONTHS[monday.getUTCMonth()]}`;
}

function ttWeeks(isos, todayIso) {
  const weeks = [];
  for (const iso of isos) {
    const name = ttWeekName(iso, todayIso);
    if (!weeks.length || weeks[weeks.length - 1].name !== name) weeks.push({name, now: name === 'This week', dates: []});
    weeks[weeks.length - 1].dates.push(iso);
  }
  return weeks;
}

function ttDayCell(iso, todayIso) {
  const d = ttUtc(iso), days = Math.round((d - ttUtc(todayIso)) / 864e5);
  const date = `${TT_WEEKDAYS[d.getUTCDay()]} ${d.getUTCDate()} ${TT_MONTHS[d.getUTCMonth()]}`;
  const near = days === 0 ? 'Today' : days === -1 ? 'Yesterday' : days === 1 ? 'Tomorrow' : '';
  return {
    html: `<span class="tt-d">${d.getUTCDate()}</span><span class="tt-w">${near || TT_WEEKDAYS[d.getUTCDay()]}</span>`,
    label: near ? `${near}, ${date}` : date,
  };
}

// button(iso, cell) returns one day's button; it must carry class "tt-day" and aria-pressed.
function ttStrip(isos, todayIso, button) {
  return `<div class="tt-days">${ttWeeks(isos, todayIso).map(week =>
    `<div class="tt-week${week.now ? ' now' : ''}"><span class="tt-wk">${week.name}</span><div class="tt-wdays">${
      week.dates.map(iso => button(iso, ttDayCell(iso, todayIso))).join('')}</div></div>`).join('')}</div>`;
}
