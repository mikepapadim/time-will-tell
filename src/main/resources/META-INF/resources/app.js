const $ = id => document.getElementById(id);
const COLOURS = ['#9fb4ff', '#6fd3ff', '#5ce0c6', '#8be07a', '#d5dd62', '#ffc56b', '#ff9d6b', '#ff7fa8', '#d59bff'];
const get = async path => {
  for (;;) {
    const answer = await fetch(path);
    if (answer.ok) return answer.json();
    if (answer.status !== 503) throw new Error(path + ': ' + answer.status);
    await new Promise(done => setTimeout(done, 400));
  }
};

let people = null; // the study
let place = null; // of each dot, from 0 to 1, as drawn now
let goal = null; // and where it should go
let shown = 7;
let picked = -1;
let person = null; // the values of the sliders
let curves = null;
let asked = 0;
let waiting = false;
let changed = false;
let isTest = null;
let shows = 'long'; // or 'from': what they died from, or 'wrong': how far the networks are off
let causeScores = null;
const CAUSES = ['#ff8a6b', '#c69bff', '#ffd166'];
let end = 1;
const turns = [];
let status = {};
let socket;

// ---- the methods

const methods = await get('/api/methods');
methods.forEach((method, m) => {
  const card = document.createElement('button');
  card.style.setProperty('--c', COLOURS[m]);
  card.innerHTML = '<b></b><strong>0.500</strong><span class="bar"><i></i></span><small></small>';
  card.querySelector('b').textContent = method.title;
  card.querySelector('small').textContent = method.idea;
  card.onclick = () => { shown = m; send({ show: m }); cards(); causeWords(); drawCurves(); };
  $('methods').append(card);
});

function cards() {
  const best = Math.max(...turns.filter(Boolean).map(t => t.concordance));
  [...$('methods').children].forEach((card, m) => {
    const turn = turns[m];
    card.setAttribute('aria-pressed', m === shown);
    if (!turn) return;
    card.querySelector('strong').textContent = (100 * turn.concordance).toFixed(1) + ' %';
    card.querySelector('.bar i').style.width = 100 * turn.progress + '%';
    card.classList.toggle('best', turn.concordance === best && turn.progress > 0);
    card.title = `Brier score ${turn.brier.toFixed(3)} (lower is better), ${turn.learnMillis.toFixed(0)} ms of learning`;
  });
  const turn = turns[shown];
  if (turn && people) {
    $('people-text').textContent = `${methods[shown].title} puts those on top whom it expects ${say().longest}. Of two people it does not know, it is right about ${say().first} in ${(100 * turn.concordance).toFixed(1)} % of pairs. Guessing gives 50 %.`;
    $('speed').textContent = turn.progress > 0 ? `${methods[shown].title}: ${turn.learnMillis.toFixed(0)} ms of learning so far` : '';
  }
}

// ---- drawing

function sheet(canvas) {
  const scale = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) {
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
  }
  const g = canvas.getContext('2d');
  g.setTransform(scale, 0, 0, scale, 0, 0);
  g.clearRect(0, 0, w, h);
  g.font = '13px system-ui, sans-serif';
  return { g, w, h };
}

const days = () => people.unit === 'days';
const soon = () => people.name === 'SUPPORT'; // most of them died early
const curveMarks = () => soon() ? [[365, '1 year'], [730, '2'], [1096, '3'], [1461, '4'], [1826, '5 years']] : marks();
const marks = () => MARKS[soon() ? 'soon' : people.name === 'GBSG' ? 'few' : people.unit];
const YEARS = [[1, '1 year'], [2, '2'], [3, '3'], [5, '5 years'], [8, '8'], [10, '10'], [12, '12'], [14, '14 years']];
const MARKS = { days: YEARS.filter(([y]) => ![2, 3].includes(y)).map(([y, name]) => [y * 365.25, name]), soon: [[3, '3 days'], [7, 'a week'], [30, 'a month'], [180, '6 months'], [365, 'a year'], [1826, '5 years']], few: [[12, '1 year'], [24, '2'], [36, '3'], [48, '4'], [60, '5 years'], [72, '6'], [84, '7']], months: [[12, '1 year'], [60, '5 years'], [120, '10'], [180, '15'], [240, '20'], [300, '25 years']] };
// most of the very ill die early: their time is drawn on a logarithmic scale
const LEFT = 26, BOTTOM = 24;
const across = (t, w) => LEFT + (w - LEFT - 10) * (soon() ? Math.log(Math.max(t, 3) / 3) / Math.log(end / 3) : t / end);
const wobble = i => ((i * 2654435761 >>> 0) / 2 ** 32 - .5) * 7;
const spot = (i, w, h) => [across(people.t[i], w) + wobble(i), 8 + (h - BOTTOM - 16) * (1 - place[i])];

function drawPeople() {
  const { g, w, h } = sheet($('people'));
  if (!people || !place) return;
  g.fillStyle = '#9aa7b5';
  g.strokeStyle = '#2b3440';
  g.textAlign = 'center';
  for (const [t, name] of marks()) {
    if (t > end) continue;
    const x = across(t, w);
    g.beginPath(); g.moveTo(x, 4); g.lineTo(x, h - BOTTOM); g.stroke();
    g.fillText(name, Math.min(Math.max(x, 34), w - 28), h - 7);
  }
  g.save();
  g.translate(13, (h - BOTTOM) / 2);
  g.rotate(-Math.PI / 2);
  g.fillText(say().up, 0, 0);
  g.restore();
  const size = people.t.length > 4000 ? 1.5 : 2.4;
  const from = shows === 'from', groups = from ? people.cause : people.e;
  for (let group = 0; group <= (from ? CAUSES.length : 1); group++) {
    g.fillStyle = group ? CAUSES[group - 1] + 'c8' : 'rgb(111 143 184 / .38)';
    g.beginPath();
    for (let i = 0; i < place.length; i++) {
      if (groups[i] !== group) continue;
      const [x, y] = spot(i, w, h);
      g.moveTo(x + size, y);
      g.arc(x, y, size, 0, 7);
    }
    g.fill();
  }
  if (picked >= 0) {
    const [x, y] = spot(picked, w, h);
    g.strokeStyle = '#fff';
    g.lineWidth = 2;
    g.beginPath(); g.arc(x, y, 7, 0, 7); g.stroke();
    g.lineWidth = 1;
  }
}

function drawCurves() {
  const { g, w, h } = sheet($('curves'));
  if (!curves || !people) return;
  if (shows === 'wrong') { drawWrong(g, w, h); return; }
  const left = 50, bottom = 24, x = t => left + (w - left - 12) * t / end, y = s => 8 + (h - bottom - 12) * (1 - s);
  g.strokeStyle = '#2b3440';
  g.fillStyle = '#9aa7b5';
  g.textAlign = 'right';
  for (const s of [0, .25, .5, .75, 1]) {
    g.beginPath(); g.moveTo(left, y(s)); g.lineTo(w - 12, y(s)); g.stroke();
    g.fillText(100 * s + ' %', left - 6, y(s) + 4);
  }
  g.textAlign = 'center';
  for (const [t, name] of curveMarks()) if (t <= end) g.fillText(name, Math.min(x(t), w - 28), h - 7);
  if (picked >= 0 && !changed) {
    const at = x(people.t[picked]), died = people.e[picked];
    g.strokeStyle = died ? '#ff8a6b' : '#6f8fb8';
    g.setLineDash([5, 4]);
    g.beginPath(); g.moveTo(at, y(1)); g.lineTo(at, y(0)); g.stroke();
    g.setLineDash([]);
    g.fillStyle = g.strokeStyle;
    g.textAlign = at > w / 2 ? 'right' : 'left';
    g.fillText(died ? say().mark : `last seen ${say().not}`, at + (at > w / 2 ? -6 : 6), y(1) + 12);
  }
  if (shows === 'from' && curves.from) { drawCauses(g, x, y); return; }
  const order = methods.map((_, m) => m).filter(m => m !== shown).concat(shown);
  for (const m of order) {
    g.strokeStyle = COLOURS[m];
    g.globalAlpha = m === shown ? 1 : .45;
    g.lineWidth = m === shown ? 3.5 : 1.3;
    g.beginPath();
    curves.times.forEach((t, i) => g.lineTo(x(t), y(curves.alive[m][i])));
    g.stroke();
  }
  g.globalAlpha = 1;
  g.lineWidth = 1;
}

/** At each time, how far off: a line for each network, and one for somebody who says the same of everybody. */
function drawWrong(g, w, h) {
  const same = people.everybody, first = same.times[0], left = 50, bottom = 24, most = .3;
  const x = t => left + (w - left - 12) * t / end, y = v => 8 + (h - bottom - 12) * (1 - Math.min(v, most) / most);
  g.strokeStyle = '#2b3440';
  g.fillStyle = '#9aa7b5';
  g.textAlign = 'right';
  for (const v of [0, .1, .2, .3]) {
    g.beginPath(); g.moveTo(left, y(v)); g.lineTo(w - 12, y(v)); g.stroke();
    g.fillText(v.toFixed(1), left - 6, y(v) + 4);
  }
  g.textAlign = 'center';
  for (const [t, name] of curveMarks()) if (t <= end) g.fillText(name, Math.min(x(t), w - 28), h - 7);
  const line = values => { g.beginPath(); values.forEach((v, i) => { if (Number.isFinite(v) && i < values.length - 1) g.lineTo(x(same.times[i]), y(v)); }); g.stroke(); };
  for (const m of methods.map((_, m) => m).filter(m => m !== shown).concat(shown)) {
    if (!turns[m]) continue;
    g.strokeStyle = COLOURS[m];
    g.globalAlpha = m === shown ? 1 : .45;
    g.lineWidth = m === shown ? 3.5 : 1.3;
    line(turns[m].wrong);
  }
  g.globalAlpha = 1;
  g.strokeStyle = '#fff';
  g.lineWidth = 2;
  g.setLineDash([6, 5]);
  line(same.wrong);
  g.setLineDash([]);
  g.lineWidth = 1;
}

/** One above the other: what is left is the chance to be alive. Only for 12 years: hardly anybody was followed for longer. */
function drawCauses(g, x, y) {
  const times = curves.times.filter(t => t <= 12 * 365.25), below = times.map(() => 0), names = [], right = x(times.at(-1)) - 8;
  people.causes.forEach((name, c) => {
    g.fillStyle = CAUSES[c] + '9c';
    g.strokeStyle = CAUSES[c];
    g.lineWidth = 2;
    g.beginPath();
    times.forEach((t, i) => g.lineTo(x(t), y(below[i])));
    const top = below.map((v, i) => v + curves.from[c][i]), last = top.length - 1;
    for (let i = last; i >= 0; i--) g.lineTo(x(times[i]), y(top[i]));
    g.fill();
    g.beginPath();
    times.forEach((t, i) => g.lineTo(x(t), y(top[i])));
    g.stroke();
    names.push([`${name} ${(100 * curves.from[c][last]).toFixed(0)} %`, y((below[last] + top[last]) / 2) + 5, CAUSES[c]]);
    top.forEach((v, i) => { below[i] = v; });
  });
  names.push([`alive after 12 years ${(100 * (1 - below.at(-1))).toFixed(0)} %`, y((1 + below.at(-1)) / 2) + 5, '#e8edf3']);
  for (let i = names.length - 2; i >= 0; i--) names[i][1] = Math.max(names[i][1], names[i + 1][1] + 17); // thin layers: one name below the other
  const over = Math.max(0, names[0][1] - y(0) + 4);
  g.textAlign = 'right';
  g.font = '600 13px system-ui, sans-serif';
  g.lineWidth = 4;
  g.strokeStyle = '#141a24';
  for (const [text, at, colour] of names) { g.fillStyle = colour; g.strokeText(text, right, at - over); g.fillText(text, right, at - over); }
  g.lineWidth = 1;
}

function legend() {
  const from = shows === 'from', spot = (colour, text, hollow) => `<span><i style="${hollow ? 'background:none;border:2px solid ' : 'background:'}${colour}"></i>${text}</span>`;
  $('legend').innerHTML = (from ? people.causes.map((name, c) => spot(CAUSES[c], 'died: ' + name)).join('') : spot(CAUSES[0], say().then))
    + spot('#6f8fb8', from ? 'alive when last seen' : say().not + ' when last seen, so nobody knows', true) + spot('#fff', 'the one on the right', true);
}

function view(name) {
  shows = name === 'from' && !people.causes.length ? 'long' : name;
  document.querySelector('[data-view=from]').hidden = !people.causes.length;
  document.querySelectorAll('[data-view]').forEach(b => b.setAttribute('aria-pressed', b.dataset.view === shows));
  $('sliders').hidden = shows === 'wrong';
  causeWords();
  legend();
  words();
  drawPeople();
  drawCurves();
}
document.querySelectorAll('[data-view]').forEach(b => { b.onclick = () => view(b.dataset.view); });

/** The text below: how good the network with the causes is, or what the lines of How wrong are. */
function causeWords() {
  const turn = turns[shown], same = people?.everybody;
  $('cause-text').hidden = shows === 'long' || shows === 'from' && !causeScores;
  if (shows === 'from' && causeScores) $('cause-text').textContent = 'One more network, DeepHit with several causes. Of two people it does not know, who dies of it first? Right in '
    + people.causes.map((name, c) => `${(100 * causeScores[c]).toFixed(0)} % for ${name}`).join(', ') + '.';
  if (shows === 'wrong' && turn) $('cause-text').textContent = `The Brier score. If a network gives somebody 80 % to be ${say().not} by then, it is off by 0.2 if they are, and by 0.8 if not. This is the mean of the squares, so lower is better. Dashed: somebody who knows nothing of a person and says the same of everybody. Over all times: ${methods[shown].title} ${turn.brier.toFixed(3)}, dashed ${same.brier.toFixed(3)}. With a logarithm, which punishes those who were sure and wrong: ${turn.surprise.toFixed(3)} and ${same.surprise.toFixed(3)}.`;
}

function frame() {
  if (place && goal) {
    let far = false;
    for (let i = 0; i < place.length; i++) {
      const step = goal[i] - place[i];
      if (Math.abs(step) > .0005) far = true;
      place[i] += step * .14;
    }
    if (far) drawPeople();
  }
  requestAnimationFrame(frame);
}
addEventListener('resize', () => { drawPeople(); drawCurves(); });

// ---- one patient

// what counts in a study: for the one after an operation, the cancer coming back counts as much as death
const say = () => people.name === 'GBSG'
  ? { people: 'patients with breast cancer, and how long it stayed away', longest: 'to stay well longest', first: 'whose cancer comes back first, or who dies first', then: 'came back then, or died', mark: 'came back, or died', not: 'well', up: 'expected to stay well longer \u2192', after: 'It came back, or they died, after', until: 'Was well when last seen, after' }
  : { people: people.name === 'FLCHAIN' ? 'people over 50, and how long they lived' : 'patients, and how long they lived', longest: 'to live longest', first: 'who dies first', then: 'died then', mark: 'died', not: 'alive', up: 'expected to live longer \u2192', after: 'Died after', until: 'Was alive when last seen, after' };
const span = () => days() ? t => t < 60 ? `${Math.round(t)} days` : t < 730 ? `${Math.round(t / 30.4)} months` : `${(t / 365.25).toFixed(1)} years` : t => t < 24 ? `${Math.round(t)} months` : `${(t / 12).toFixed(1)} years`;

function pick(i) {
  const columns = people.columns.length;
  picked = i;
  changed = false;
  person = people.x.slice(i * columns, (i + 1) * columns);
  sliders();
  words();
  ask();
  drawPeople();
}

function words() {
  if (picked < 0) return;
  if (shows === 'wrong') {
    $('curve-title').textContent = 'How wrong are they?';
    $('curve-text').textContent = 'At each time, for people whom no network has learned from.';
    return;
  }
  $('curve-title').textContent = changed ? 'Somebody who was not in the study' : 'One patient';
  $('curve-text').textContent = changed ? 'What the networks would say. Nobody knows what would have happened.'
    : `${people.e[picked] ? shows === 'from' ? `Died of ${people.causes[people.cause[picked] - 1]} after` : say().after : say().until} ${span()(people.t[picked])}. ${isTest[picked] ? 'No network has learned from this one.' : 'The networks learn from this one, or could have.'}`;
}

function sliders() {
  $('sliders').replaceChildren();
  people.columns.forEach((column, c) => {
    if (column.name === 'Race') return; // the networks see it, as in pycox, but it is nothing to play with
    if ($('sliders').children.length >= 10) return;
    const label = document.createElement('label'), output = document.createElement('output');
    label.append(column.name, output);
    if (column.values.length) {
      const select = document.createElement('select');
      column.values.forEach((name, v) => select.add(new Option(name, v)));
      select.value = person[c];
      select.onchange = () => change(c, +select.value);
      output.append(select);
    } else {
      const input = document.createElement('input'), values = range(c);
      Object.assign(input, { type: 'range', min: values[0], max: values[1], step: 'any', value: person[c] });
      const whole = values.whole, tell = () => { output.textContent = `${person[c].toFixed(values[1] - values[0] < 20 && !whole ? 1 : 0)} ${column.unit}`; };
      input.oninput = () => { change(c, whole ? Math.round(+input.value) : +input.value); tell(); };
      tell();
      label.append(input);
    }
    $('sliders').append(label);
  });
}

/** From the first to the last hundredth: beyond, the networks have seen next to nobody. */
const ranges = new Map();
function range(c) {
  if (!ranges.has(c)) {
    const columns = people.columns.length, all = Float32Array.from(people.t, (_, i) => people.x[i * columns + c]).sort();
    ranges.set(c, Object.assign([all[Math.floor(all.length * .01)], all[Math.floor(all.length * .99)]], { whole: all.every(Number.isInteger) }));
  }
  return ranges.get(c);
}

function change(c, value) {
  person[c] = value;
  changed = true;
  words();
  ask();
}

let again = false;
function ask() {
  if (waiting) { again = true; return; }
  waiting = true;
  again = false;
  send({ number: ++asked, person });
}

$('people').onclick = event => {
  if (!place) return;
  const box = $('people').getBoundingClientRect(), w = box.width, h = box.height;
  let best = -1, near = 400;
  for (let i = 0; i < place.length; i++) {
    const [x, y] = spot(i, w, h), far = (x - event.clientX + box.left) ** 2 + (y - event.clientY + box.top) ** 2;
    if (far < near) { near = far; best = i; }
  }
  if (best >= 0) pick(best);
};

// ---- the server

const send = wish => { if (socket?.readyState === 1) socket.send(JSON.stringify(wish)); };

async function load(name) {
  if (people?.name === name) return;
  people = await get('/api/people');
  end = people.t.reduce((a, b) => Math.max(a, b));
  isTest = new Uint8Array(people.t.length);
  people.test.forEach(i => { isTest[i] = 1; });
  ranges.clear();
  causeScores = null;
  place = Float32Array.from(people.t, () => .5);
  goal = null;
  curves = null;
  waiting = false;
  $('people-title').textContent = `${people.t.length.toLocaleString('en')} ${say().people}`;
  pick(people.test.find(i => people.e[i] && people.t[i] > end * .12 && people.t[i] < end * .3));
  send({ show: shown });
  cards();
  view(shows);
}

async function hear(news) {
  if (news.type === 'turn') {
    turns[news.method] = news;
    cards();
    if (shows === 'wrong') { causeWords(); drawCurves(); }
    if (picked >= 0 && news.method === shown) ask();
  } else if (news.type === 'causes') {
    causeScores = news.concordance;
    causeWords();
    if (shows === 'from') ask();
  } else if (news.type === 'person') {
    waiting = false;
    if (people && news.alive.length) { curves = news; drawCurves(); }
    if (again) ask();
  } else {
    status = news;
    $('learn').disabled = !news.ready;
    $('learn').textContent = news.racing ? 'Learning. Start over' : 'Forget all and learn again';
    document.querySelectorAll('[data-study]').forEach(b => b.setAttribute('aria-pressed', b.dataset.study === news.study));
    if (news.problem) $('server-facts').textContent = 'It did not work: ' + news.problem;
    else if (news.ready) { facts(); await load(news.study); if (!news.racing) ask(); } else $('server-facts').textContent = `compiling nine networks for the ${news.device || 'GPU'}`;
  }
}

async function facts() {
  const s = await get('/api/server');
  $('server').classList.remove('down');
  $('server-facts').textContent = `${s.version} on Java ${s.java}. Page up in ${s.startMillis} ms${s.aotCache ? ' with a Leyden cache' : ''}, all nine on the ${status.device} after ${(s.gpuMillis / 1000).toFixed(1)} s`;
}

function connect() {
  socket = new WebSocket(`ws://${location.host}/race`);
  socket.binaryType = 'arraybuffer';
  socket.onmessage = ({ data }) => {
    if (typeof data === 'string') { hear(JSON.parse(data)); return; }
    const numbers = new Uint16Array(data);
    if (!people || numbers.length - 1 !== people.t.length || numbers[0] !== shown) return;
    goal = Float32Array.from(numbers.subarray(1), v => v / 65535);
  };
  socket.onopen = () => { waiting = false; if (people) { send({ show: shown }); ask(); } };
  socket.onclose = () => { $('server').classList.add('down'); $('server-facts').textContent = 'the server is gone'; setTimeout(connect, 1500); };
}

$('learn').onclick = () => send({ learn: true });
document.querySelectorAll('[data-study]').forEach(b => { b.onclick = () => send({ study: b.dataset.study, learn: true }); });

// ---- the code

const WORDS = /(\/\*\*[\s\S]*?\*\/|\/\/.*)|\b(static|private|public|return|int|float|boolean|void|if|else|for|new|final)\b|\b(\d[\d.e]*f?)\b|\b(Tensor|FloatArray|IntArray|KernelContext|F)\b/g;
let code;
async function tab(name) {
  code ??= await get('/api/code');
  const text = code[name].replace(/&/g, '&amp;').replace(/</g, '&lt;');
  $('code').innerHTML = text.replace(WORDS, (all, c, k, n) => `<span class="${c ? 'c' : k ? 'k' : n ? 'n' : 'a'}">${all}</span>`);
  document.querySelectorAll('[data-tab]').forEach(b => b.setAttribute('aria-selected', b.dataset.tab === name));
}
document.querySelectorAll('[data-tab]').forEach(b => { b.onclick = () => tab(b.dataset.tab); });
$('show').onclick = () => {
  $('panel').hidden = !$('panel').hidden;
  $('show').setAttribute('aria-pressed', !$('panel').hidden);
  if (!$('panel').hidden) tab('losses');
};

connect();
frame();
