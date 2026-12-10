// Trains of three types on a 4x4 grid, conflicts resolved by the mock simulator's rule:
// first come first served, ties to the heavier train, one entry per station every `headway` slots,
// a wait is inherited by every later stop. Same rule as src/solvers/simulator/mock.py (simplified port).
(function () {
  var root = document.getElementById('trains-fcfs');
  if (!root) return;
  var canvas = root.querySelector('canvas'), ctx = canvas.getContext('2d');
  var controls = root.querySelector('.tut-demo__controls');
  var W = canvas.width, H = canvas.height;
  var N = 4, NODES = N * N, HOP = 2, HEADWAY = 2, START_SPAN = 24, DAY = START_SPAN + HOP * 18;  // a day long enough for the longest trip
  var HUBS = [5, 6, 9, 10];                     // the central nodes: highest betweenness on a grid
  var TYPES = {
    hs:  { name: 'high-speed', w: 2,   color: '#c0392b' },
    ic:  { name: 'intercity',  w: 1.5, color: '#e67e22' },
    reg: { name: 'regional',   w: 1,   color: '#2f7f93' }
  };
  var ratio = 1, trains = [], t = 0, timer = null, tEnd = 0;
  var MAP = { x0: 150, y0: 70, size: 540 };

  function pos(i) { var s = MAP.size / (N - 1); return [MAP.x0 + (i % N) * s, MAP.y0 + Math.floor(i / N) * s]; }
  function nbrs(i) {
    var r = Math.floor(i / N), c = i % N, out = [];
    if (r > 0) out.push(i - N); if (r < N - 1) out.push(i + N); if (c > 0) out.push(i - 1); if (c < N - 1) out.push(i + 1);
    return out;
  }
  function pick(a) { return a[Math.floor(Math.random() * a.length)]; }
  function rint(a, b) { return a + Math.floor(Math.random() * (b - a + 1)); }

  function walk(type) {
    var cur, prev = null, stops = [], n;
    if (type === 'hs') { cur = pick(HUBS); n = rint(5, 13); } else { cur = rint(0, NODES - 1); n = rint(6, 18); }
    for (var k = 0; k < n; k++) {
      stops.push(cur);
      var next;
      if (type === 'hs') next = pick(HUBS.filter(function (h) { return h !== cur && h !== prev; }));
      else if (type === 'reg') next = pick(nbrs(cur).filter(function (v) { return v !== prev; }));
      else { // intercity: two steps, stopping only at the second station
        var opts = [];
        nbrs(cur).filter(function (m) { return m !== prev; }).forEach(function (m) {
          nbrs(m).forEach(function (v) { if (v !== cur && v !== prev) opts.push(v); });
        });
        next = opts.length ? pick(opts) : undefined;
      }
      if (next === undefined) break;
      prev = cur; cur = next;
    }
    return stops;
  }

  function generate() {
    trains = [];
    var count = Math.max(2, Math.round(ratio * NODES));
    for (var i = 0; i < count; i++) {
      var type = i % 3 === 0 ? 'hs' : (i % 5 === 0 ? 'ic' : 'reg');
      var start = rint(0, START_SPAN), stops = walk(type);
      trains.push({ id: i, type: type, w: TYPES[type].w, stops: stops,
                    planned: stops.map(function (_, k) { return start + HOP * k; }), real: [] });
    }
    simulate();
    t = 0;
  }

  function simulate() {
    var taken = {};                                     // station -> entry slots
    var pending = trains.slice();
    function request(tr) {
      var m = tr.real.length;
      if (m >= tr.stops.length) return null;
      if (m === 0) return tr.planned[0];
      return Math.max(tr.planned[m], tr.real[m - 1] + tr.planned[m] - tr.planned[m - 1]);
    }
    while (true) {
      var best = null, bestRq = Infinity;
      pending.forEach(function (tr) {
        var rq = request(tr);
        if (rq === null) return;
        if (rq < bestRq || (rq === bestRq && (tr.w > best.w || (tr.w === best.w && tr.id < best.id)))) { best = tr; bestRq = rq; }
      });
      if (!best) break;
      var st = best.stops[best.real.length], list = taken[st] = taken[st] || [], r = bestRq, moved = true;
      while (moved) { moved = false; for (var k = 0; k < list.length; k++) if (Math.abs(list[k] - r) < HEADWAY) { r = list[k] + HEADWAY; moved = true; } }
      list.push(r);
      best.real.push(r);
    }
    tEnd = 0;
    trains.forEach(function (tr) { tEnd = Math.max(tEnd, tr.real[tr.real.length - 1] + 2); });
  }

  // where is a train at time t? It waits at its station, then moves during the last HOP slots before its next entry
  function state(tr, time) {
    var R = tr.real;
    if (time < R[0] || time > R[R.length - 1] + 1) return null;
    for (var m = 0; m < R.length - 1; m++) {
      if (time < R[m + 1]) {
        var depart = R[m + 1] - HOP, a = pos(tr.stops[m]), b = pos(tr.stops[m + 1]);
        if (time < depart) return { p: a, waiting: true };   // no dwell in this model: any stay at a station is a wait
        var f = (time - depart) / HOP;
        return { p: [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])], waiting: false };
      }
    }
    return { p: pos(tr.stops[R.length - 1]), waiting: false };
  }

  function totals(time) {
    var out = { hs: [0, 0], ic: [0, 0], reg: [0, 0] }, entries = 0;
    trains.forEach(function (tr) {
      out[tr.type][1]++;
      tr.real.forEach(function (r, m) { if (r <= time) { entries++; out[tr.type][0] += r - tr.planned[m] - (m ? tr.real[m - 1] - tr.planned[m - 1] : 0); } });
    });
    return { byType: out, entries: entries };
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = '#d6dde0'; ctx.lineWidth = 8; ctx.lineCap = 'round';
    for (var i = 0; i < NODES; i++) nbrs(i).forEach(function (j) { if (j > i) { var a = pos(i), b = pos(j); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); } });
    for (var s = 0; s < NODES; s++) {
      var p = pos(s); ctx.fillStyle = HUBS.indexOf(s) >= 0 ? '#17324d' : '#9aa5aa';
      ctx.beginPath(); ctx.arc(p[0], p[1], HUBS.indexOf(s) >= 0 ? 16 : 11, 0, 7); ctx.fill();
    }
    var waiting = 0;
    trains.forEach(function (tr) {
      var st = state(tr, t); if (!st) return;
      var jitter = ((tr.id * 37) % 9 - 4) * 3;
      if (st.waiting) { waiting++; ctx.strokeStyle = '#e4572e'; ctx.lineWidth = 4; ctx.beginPath(); ctx.arc(st.p[0] + jitter, st.p[1] - jitter, 17, 0, 7); ctx.stroke(); }
      ctx.fillStyle = TYPES[tr.type].color;
      ctx.beginPath(); ctx.arc(st.p[0] + jitter, st.p[1] - jitter, 10, 0, 7); ctx.fill();
    });
    // panel
    var y = MAP.y0 + MAP.size + 80, tot = totals(t);
    ctx.font = '26px sans-serif'; ctx.fillStyle = '#333'; ctx.textAlign = 'left';
    ctx.fillText('slot ' + t.toFixed(1) + ' · ' + trains.length + ' trains · holding now: ' + waiting, 60, y);
    ['hs', 'ic', 'reg'].forEach(function (k, n) {
      var x = 60 + n * 250, yy = y + 50;
      ctx.fillStyle = TYPES[k].color; ctx.beginPath(); ctx.arc(x + 10, yy - 9, 10, 0, 7); ctx.fill();
      ctx.fillStyle = '#333'; ctx.fillText(TYPES[k].name + ' (w=' + TYPES[k].w + ')', x + 28, yy);
      ctx.fillStyle = '#666'; ctx.fillText('waited ' + tot.byType[k][0] + ' slots', x + 28, yy + 34);
    });
    var util = trains.reduce(function (a, tr) { return a + tr.stops.length; }, 0) * HEADWAY / (NODES * DAY);
    ctx.fillStyle = util > 1 ? '#c0392b' : '#666';
    ctx.fillText('utilisation ≈ ' + util.toFixed(2) + (util > 1 ? '  (oversubscribed: queues)' : ''), 60, y + 130);
  }

  function frame() { t += 0.12; if (t > tEnd) t = 0; draw(); }
  function start() { if (!timer) { timer = setInterval(frame, 30); play.textContent = 'Pause'; } }
  function stop() { clearInterval(timer); timer = null; play.textContent = 'Play'; }

  var label = document.createElement('label'), input = document.createElement('input'), val = document.createElement('span');
  input.type = 'range'; input.min = 0.25; input.max = 4; input.step = 0.25; input.value = ratio; val.textContent = ratio;
  input.addEventListener('change', function () { ratio = parseFloat(input.value); val.textContent = ratio; generate(); draw(); });
  input.addEventListener('input', function () { val.textContent = input.value; });
  label.append('Trains per station ', input, ' ', val);
  var play = document.createElement('button'); play.type = 'button'; play.className = 'btn btn--small';
  play.addEventListener('click', function () { timer ? stop() : start(); });
  var again = document.createElement('button'); again.type = 'button'; again.className = 'btn btn--small'; again.textContent = 'New day';
  again.addEventListener('click', function () { generate(); draw(); });
  controls.append(label, play, again);

  generate();
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) { t = tEnd / 2; draw(); play.textContent = 'Play'; }
  else start();
})();
