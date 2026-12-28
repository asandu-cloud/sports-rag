// The line the bettor drags across a chart, shared by the player, team and referee pages (D166, D168). A step is how
// many things reach the line: step 3 is "3+", and also "over 2.5". Lines stop where the matches do.
export const TALL = 214;
export const height = (step, unit) => step === 1 ? 3 : (step - 1) * unit - 1.5;
export const clamp = (step, [low, high]) => Math.max(low, Math.min(high, step));
const grip = d => `<svg width="12" height="8" viewBox="0 0 12 8" aria-hidden="true"><path d="${d}"/></svg>`;
export const lineMark = ([low, high], {step = '', text = '', style = ''} = {}) => `<div class="pp-line"${style ? ` style="${style}"` : ''}><span role="slider" tabindex="0" aria-label="Line" aria-orientation="vertical" aria-valuemin="${low}" aria-valuemax="${high}"${step ? ` aria-valuenow="${step}" aria-valuetext="${text}"` : ''}>${grip('m2 6 4-4 4 4')}<b>${text}</b>${grip('m2 2 4 4 4-4')}</span></div>`;
export const DRAG_TIP = '<span class="pp-tip">Drag the line to change the bet</span>';

// Up to four lines as buttons. `from` is where the row starts now: it moves one along when an end is chosen.
export function rungs(best, line, from = line - 1, low = 1) {
  const size = Math.min(4, best - low + 1);
  if (line <= from) from = line - 1;
  if (line >= from + size - 1) from = line - size + 2;
  from = Math.max(low, Math.min(best - size + 1, from));
  return Array.from({length: size}, (_, i) => from + i);
}
export const segment = (attr, label, now, options) => `<div class="pp-seg" role="group" aria-label="${label}">${options.map(([v, text]) => `<button type="button" data-${attr}="${v}" aria-pressed="${v === now}">${text}</button>`).join('')}</div>`;

// The line is grabbed anywhere along its length and follows the pointer; a tap on it still picks the match beneath.
export function grabLine(host, event, {step, unit, limits, setStep}) {
  const rule = event.target.closest('.pp-line');
  if (!rule || event.button) return;
  event.preventDefault();
  rule.firstElementChild.focus({preventScroll: true}); rule.setPointerCapture(event.pointerId);
  const floor = rule.parentElement.getBoundingClientRect().bottom, start = event.clientY, onKnob = event.target.closest('span');
  const grab = floor - start - height(step, unit), [low, high] = limits.map(s => height(s, unit));
  let moved = false;
  rule.onpointermove = move => {
    if (!moved && Math.abs(move.clientY - start) < 4) return;
    moved = true;
    const at = Math.max(low, Math.min(high, floor - move.clientY - grab)), to = clamp(Math.round((at + 1.5) / unit + 1), limits);
    rule.classList.add('live');
    if (to !== step) setStep(step = to);
    rule.classList.add('live'); // a redraw sets the class and the place afresh
    rule.style.bottom = `${at}px`;
  };
  rule.onpointerup = rule.onpointercancel = end => {
    rule.onpointermove = rule.onpointerup = rule.onpointercancel = null;
    rule.classList.remove('live');
    rule.style.bottom = `${height(step, unit)}px`;
    if (!moved && !onKnob && end.type === 'pointerup') host.getRootNode().elementsFromPoint(end.clientX, end.clientY).find(el => el.matches('.pp-col'))?.click();
  };
}
export function keyStep(event, step, [low, high]) {
  if (!event.target.closest('.pp-line span')) return null;
  const to = {ArrowUp: step + 1, ArrowRight: step + 1, ArrowDown: step - 1, ArrowLeft: step - 1, Home: low, End: high}[event.key];
  if (to == null) return null;
  event.preventDefault();
  return clamp(to, [low, high]);
}

// Redraws in place: nodes stay, so the line, the focus and the sideways scroll survive a change.
function morph(a, b) {
  if (a.nodeType !== b.nodeType || a.nodeName !== b.nodeName) return a.replaceWith(b);
  if (a.nodeType !== 1) { if (a.data !== b.data) a.data = b.data; return; }
  for (const x of [...a.attributes]) if (x.name !== 'open' && !b.hasAttribute(x.name)) a.removeAttribute(x.name);
  for (const x of b.attributes) if (x.name !== 'open' && a.getAttribute(x.name) !== x.value) a.setAttribute(x.name, x.value);
  morphAll(a, b);
}
export function morphAll(host, next) {
  const now = [...host.childNodes], then = [...next.childNodes];
  then.forEach((node, i) => now[i] ? morph(now[i], node) : host.append(node));
  now.slice(then.length).forEach(node => node.remove());
}

// A page of one bet at a time. `draw(view)` returns its HTML and `line(view)` where its line stands, or null when the
// bet has none. Every button names what it sets: data-set="key:value".
export function mountPage(host, {draw, line, view, actions = {}, onImages = () => {}}) {
  function redraw() {
    const next = document.createElement('div');
    next.innerHTML = draw(view);
    morphAll(host, next);
    onImages(host);
  }
  function setStep(step) {
    const at = line(view);
    view.lines[at.key] = clamp(step, at.limits);
    redraw();
    if (host.getRootNode().activeElement?.dataset?.rung) host.querySelector('[data-rung][aria-pressed="true"]')?.focus({preventScroll: true});
  }
  host.onclick = event => {
    const el = event.target.closest('[data-set],[data-rung],[data-match],[data-act]');
    if (!el) return;
    if (el.dataset.rung) return setStep(Number(el.dataset.rung));
    if (el.dataset.act) { const [name, value] = el.dataset.act.split(':'); return actions[name]?.(value); }
    if (el.dataset.match) view.match = el.dataset.match;
    else { const [key, value] = el.dataset.set.split(':'); view[key] = value; actions.changed?.(key, value); }
    redraw();
  };
  host.onpointerdown = event => { const at = event.target.closest('.pp-line') && line(view); if (at) grabLine(host, event, {...at, setStep}); };
  host.onkeydown = event => { const at = line(view), to = at && keyStep(event, at.step, at.limits); if (to != null) setStep(to); };
  redraw();
  return redraw;
}
