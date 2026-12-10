// The toy instance of the triplet QUBO (solvers/qubo/triplet_qubo.py: toy_problem), enumerated exhaustively.
// Two trains A and B cross two 2-slot stations s0 -> s1, headway 2, window 3. A starts one slot late.
// Variables x[c,k,j] = 1 iff train c enters its k-th station at slot j. 16 variables, 65536 states.
(function () {
  var root = document.getElementById('toy-hamiltonian');
  if (!root) return;
  var canvas = root.querySelector('canvas'), ctx = canvas.getContext('2d');
  var controls = root.querySelector('.tut-demo__controls');
  var W = canvas.width, H = canvas.height;

  var HEADWAY = 2, WINDOW = 3;
  var trips = [
    { id: 'A', legs: [{ seg: 's0', sched: 0, tau: 2 }, { seg: 's1', sched: 2, tau: 2 }], delay0: 1, color: '#c0392b' },
    { id: 'B', legs: [{ seg: 's0', sched: 1, tau: 2 }, { seg: 's1', sched: 3, tau: 2 }], delay0: 0, color: '#2f7f93' }
  ];
  var P = { l1: 10, l2: 10, l3: 10, wA: 1 };

  // variables: same order and windows as build_qubo
  var vars = [], legVars = [];
  trips.forEach(function (t, c) {
    var ePrev = null;
    t.legs.forEach(function (leg, k) {
      var e = leg.sched + t.delay0;
      if (k > 0) e = Math.max(e, ePrev + t.legs[k - 1].tau);
      ePrev = e;
      var ids = [];
      for (var j = e; j <= e + WINDOW; j++) { ids.push(vars.length); vars.push({ c: c, k: k, j: j, seg: leg.seg }); }
      legVars.push(ids);
    });
  });
  var n = vars.length;

  function energy(s) {
    var x = function (i) { return (s >> i) & 1; };
    var delay = 0, onehot = 0, prec = 0, head = 0, i, a, b;
    for (i = 0; i < n; i++) if (x(i)) {
      var v = vars[i], w = v.c === 0 ? P.wA : 1;
      delay += w * (v.j - trips[v.c].legs[v.k].sched);
    }
    legVars.forEach(function (ids) { var m = 0; ids.forEach(function (q) { m += x(q); }); onehot += (m - 1) * (m - 1); });
    for (a = 0; a < n; a++) if (x(a)) for (b = 0; b < n; b++) if (x(b) && a !== b) {
      var va = vars[a], vb = vars[b];
      if (va.c === vb.c && vb.k === va.k + 1 && vb.j < va.j + trips[va.c].legs[va.k].tau) prec += 1;
      if (a < b && va.c !== vb.c && va.seg === vb.seg && Math.abs(va.j - vb.j) < HEADWAY) head += 1;
    }
    var terms = { delay: delay, onehot: P.l1 * onehot, precedence: P.l2 * prec, headway: P.l3 * head };
    terms.E = terms.delay + terms.onehot + terms.precedence + terms.headway;
    terms.broken = { onehot: onehot, precedence: prec, headway: head };   // rule violations, whatever their penalty
    return terms;
  }

  var result;
  function solve() {
    var best = Infinity, ground = [];
    for (var s = 0; s < (1 << n); s++) {
      var e = energy(s).E;
      if (e < best - 1e-9) { best = e; ground = [s]; } else if (Math.abs(e - best) < 1e-9) ground.push(s);
    }
    result = { best: best, ground: ground, shown: 0 };
  }

  function decode(s) {
    var out = trips.map(function () { return [[], []]; });
    for (var i = 0; i < n; i++) if ((s >> i) & 1) out[vars[i].c][vars[i].k].push(vars[i].j);
    return out;
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);
    var s = result.ground[result.shown], terms = energy(s), d = decode(s);
    // time-station diagram
    var x0 = 140, x1 = W - 60, y0 = 120, rowH = 150, j0 = 0, j1 = 9;
    function X(j) { return x0 + (j - j0) / (j1 - j0) * (x1 - x0); }
    ctx.font = '26px sans-serif'; ctx.fillStyle = '#333'; ctx.textAlign = 'left';
    ctx.fillText('A ground state (' + (result.shown + 1) + ' of ' + result.ground.length + '), E = ' + terms.E.toFixed(1), 40, 50);
    ['s0', 's1'].forEach(function (seg, r) {
      var y = y0 + r * rowH;
      ctx.fillStyle = '#f4f8f9'; ctx.fillRect(x0, y, x1 - x0, rowH - 30);
      ctx.fillStyle = '#333'; ctx.textAlign = 'right'; ctx.fillText(seg, x0 - 20, y + rowH / 2 - 5);
    });
    ctx.textAlign = 'center'; ctx.fillStyle = '#888'; ctx.font = '22px sans-serif';
    for (var j = j0; j <= j1; j++) { ctx.fillText(j, X(j), y0 + 2 * rowH + 10); ctx.strokeStyle = '#e3e8ea'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(X(j), y0); ctx.lineTo(X(j), y0 + 2 * rowH - 30); ctx.stroke(); }
    ctx.fillText('slot', (x0 + x1) / 2, y0 + 2 * rowH + 45);
    trips.forEach(function (t, c) {
      t.legs.forEach(function (leg, k) {
        var y = y0 + k * rowH + 20 + c * 50;
        ctx.strokeStyle = t.color; ctx.setLineDash([6, 6]); ctx.lineWidth = 2;   // timetable
        ctx.strokeRect(X(leg.sched), y, X(leg.sched + leg.tau) - X(leg.sched), 36); ctx.setLineDash([]);
        d[c][k].forEach(function (jj) { ctx.fillStyle = t.color; ctx.globalAlpha = 0.85; ctx.fillRect(X(jj), y, X(jj + leg.tau) - X(jj), 36); ctx.globalAlpha = 1; });
        if (!d[c][k].length) { ctx.fillStyle = t.color; ctx.textAlign = 'left'; ctx.font = '22px sans-serif'; ctx.fillText(t.id + ' never enters ' + leg.seg, X(0) + 10, y + 27); }
        else { ctx.fillStyle = '#fff'; ctx.textAlign = 'center'; ctx.font = 'bold 22px sans-serif'; d[c][k].forEach(function (jj) { ctx.fillText(t.id, X(jj + leg.tau / 2), y + 26); }); }
      });
    });
    // energy terms
    var names = ['delay', 'onehot', 'precedence', 'headway'], cols = ['#2f7f93', '#8e44ad', '#e67e22', '#c0392b'];
    var by = y0 + 2 * rowH + 100, maxE = Math.max(terms.E, 1), bw = x1 - x0;
    ctx.textAlign = 'left'; ctx.font = '24px sans-serif'; ctx.fillStyle = '#333';
    ctx.fillText('energy by term', 40, by - 15);
    var xx = x0;
    names.forEach(function (nm, k) { var w = terms[nm] / maxE * bw; ctx.fillStyle = cols[k]; ctx.fillRect(xx, by, w, 40); xx += w; });
    names.forEach(function (nm, k) {
      var lx = 40 + k * 200, ly = by + 85;
      ctx.fillStyle = cols[k]; ctx.fillRect(lx, ly - 18, 18, 18);
      ctx.fillStyle = '#333'; ctx.fillText(nm + ' ' + terms[nm].toFixed(1), lx + 26, ly);
    });
    var broken = Object.keys(terms.broken).filter(function (k) { return terms.broken[k] > 0; });
    var verdict = broken.length ? 'NOT a valid schedule: breaks ' + broken.join(', ') : 'valid schedule: every rule holds';
    ctx.fillStyle = broken.length ? '#c0392b' : '#2e7d32'; ctx.fillText(verdict, 40, by + 140);
    ctx.fillStyle = '#888'; ctx.font = '20px sans-serif';
    ctx.fillText('dashed: timetable · filled: entry chosen in the ground state (occupies the station for 2 slots)', 40, H - 25);
  }

  var labels = {};
  function slider(label, key, min, max, step) {
    var wrap = document.createElement('label'), input = document.createElement('input'), val = document.createElement('span');
    input.type = 'range'; input.min = min; input.max = max; input.step = step; input.value = P[key]; val.textContent = P[key];
    input.addEventListener('input', function () { P[key] = parseFloat(input.value); val.textContent = input.value; solve(); draw(); });
    wrap.append(label + ' ', input, ' ', val); controls.appendChild(wrap);
    labels[key] = val;
    return input;
  }
  var inputs = { l1: slider('λ₁ one-hot', 'l1', 0, 20, 0.5), l2: slider('λ₂ precedence', 'l2', 0, 20, 0.5),
                 l3: slider('λ₃ headway', 'l3', 0, 20, 0.5), wA: slider('w_A', 'wA', 1, 3, 0.5) };
  var next = document.createElement('button'); next.type = 'button'; next.className = 'btn btn--small'; next.textContent = 'Next ground state';
  next.addEventListener('click', function () { result.shown = (result.shown + 1) % result.ground.length; draw(); });
  controls.appendChild(next);

  var presets = document.createElement('div'); presets.className = 'tut-demo__controls';
  [['reference', { l1: 10, l2: 10, l3: 10, wA: 1 }], ['penalties 0.5', { l1: 0.5, l2: 0.5, l3: 0.5, wA: 1 }],
   ['no precedence', { l1: 10, l2: 0, l3: 10, wA: 1 }], ['no headway', { l1: 10, l2: 10, l3: 0, wA: 1 }],
   ['A heavier', { l1: 10, l2: 10, l3: 10, wA: 2 }]].forEach(function (p) {
    var b = document.createElement('button'); b.type = 'button'; b.className = 'btn btn--small'; b.textContent = p[0];
    b.addEventListener('click', function () {
      Object.keys(p[1]).forEach(function (k) { P[k] = p[1][k]; inputs[k].value = P[k]; labels[k].textContent = P[k]; });
      solve(); draw();
    });
    presets.appendChild(b);
  });
  controls.after(presets);

  solve(); draw();
})();
