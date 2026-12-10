// Simulated annealing (single-bit flips, the dynamics of a generic QUBO solver) on a small, random
// path-model QUBO: spin (train, candidate delay p), one-hot penalty lam1 per train, couplings where two
// trains would meet at a station within the headway. Illustrative instance, not data from the repository.
(function () {
  var root = document.getElementById('anneal-paths');
  if (!root) return;
  var canvas = root.querySelector('canvas'), ctx = canvas.getContext('2d');
  var controls = root.querySelector('.tut-demo__controls');
  var W = canvas.width, H = canvas.height;
  var T = 10, K = 4, n = T * K, HEADWAY = 2, SWEEPS = 400;
  var b, S, wts, bound, mult = 1, x, sweep, temp, trace, timer = null, stats = null;

  function rnd(seed) { return function () { seed = (seed * 16807) % 2147483647; return (seed - 1) / 2147483646; }; }
  function instance(seed) {
    var r = rnd(seed);
    wts = []; for (var c = 0; c < T; c++) wts.push(c % 3 === 0 ? 2 : (c % 5 === 0 ? 1.5 : 1));
    S = []; for (var i = 0; i < n; i++) S.push(new Float64Array(n));
    var base = new Float64Array(n);
    for (c = 0; c < T; c++) for (var p = 0; p < K; p++) base[c * K + p] = wts[c] * p;     // delay of running p alone
    for (c = 0; c < T; c++) for (var d = c + 1; d < T; d++) {
      if (r() > 0.35) continue;                                                       // these two never meet
      var D = Math.floor(r() * 5) - 2;                                                // difference of their entries
      for (p = 0; p < K; p++) for (var q = 0; q < K; q++) {
        var gap = Math.abs(D + p - q);
        if (gap < HEADWAY) { var j = Math.min(wts[c], wts[d]) * (HEADWAY - gap) * 1.5; S[c * K + p][d * K + q] = j; S[d * K + q][c * K + p] = j; }
      }
    }
    // lam1 bound: dropping a train saves at most its own cost plus its worst clash with every other train
    bound = 0;
    for (c = 0; c < T; c++) {
      var worst = 0;
      for (p = 0; p < K; p++) { var s = base[c * K + p], row = S[c * K + p], perTrain = {}; for (i = 0; i < n; i++) if (row[i] > 0) { var t = Math.floor(i / K); perTrain[t] = Math.max(perTrain[t] || 0, row[i]); } for (t in perTrain) s += perTrain[t]; worst = Math.max(worst, s); }
      bound = Math.max(bound, worst);
    }
    bound += 1;
    b = base;
  }

  function lam() { return mult * bound; }
  function field(i, state) { var s = b[i] - lam(), row = S[i]; for (var j = 0; j < n; j++) if (state[j]) s += row[j] + (Math.floor(j / K) === Math.floor(i / K) && j !== i ? 2 * lam() : 0); return s; }
  function energy(state) {
    var e = 0, i, j;
    for (i = 0; i < n; i++) if (state[i]) { e += b[i]; for (j = i + 1; j < n; j++) if (state[j]) e += S[i][j]; }
    for (var c = 0; c < T; c++) { var m = 0; for (var p = 0; p < K; p++) m += state[c * K + p]; e += lam() * (m - 1) * (m - 1); }
    return e;
  }
  function valid(state) { for (var c = 0; c < T; c++) { var m = 0; for (var p = 0; p < K; p++) m += state[c * K + p]; if (m !== 1) return false; } return true; }
  function sweepOnce(state, tmp) {
    for (var i = 0; i < n; i++) {
      var dE = (1 - 2 * state[i]) * field(i, state);
      if (dE <= 0 || Math.random() < Math.exp(-dE / tmp)) state[i] ^= 1;
    }
  }
  function schedule(k) { var t0 = 3 * lam(), t1 = 0.05; return t0 * Math.pow(t1 / t0, k / (SWEEPS - 1)); }

  function startRead() { x = new Uint8Array(n); for (var i = 0; i < n; i++) x[i] = Math.random() < 0.5 ? 1 : 0; sweep = 0; trace = []; }
  function frame() {
    for (var k = 0; k < 4 && sweep < SWEEPS; k++, sweep++) { temp = schedule(sweep); sweepOnce(x, temp); trace.push(energy(x)); }
    draw();
    if (sweep >= SWEEPS) stopAnim();
  }

  function manyReads() {
    var reads = 100, nValid = 0, best = Infinity, state = new Uint8Array(n);
    for (var r = 0; r < reads; r++) {
      for (var i = 0; i < n; i++) state[i] = Math.random() < 0.5 ? 1 : 0;
      for (var k = 0; k < SWEEPS / 2; k++) sweepOnce(state, schedule(2 * k));
      if (valid(state)) { nValid++; best = Math.min(best, energy(state)); }
    }
    stats = { m: mult, valid: nValid / reads, best: best };
    draw();
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);
    var gx = 120, gy = 90, cell = 46;
    ctx.font = '24px sans-serif'; ctx.fillStyle = '#333'; ctx.textAlign = 'left';
    ctx.fillText('spins: one row per train, one column per candidate delay p', 40, 50);
    ctx.textAlign = 'center';
    for (var p = 0; p < K; p++) ctx.fillText('p=' + p, gx + p * cell + cell / 2, gy - 10);
    for (var c = 0; c < T; c++) {
      var m = 0; for (p = 0; p < K; p++) m += x[c * K + p];
      ctx.textAlign = 'right'; ctx.fillStyle = '#333'; ctx.fillText('w=' + wts[c], gx - 12, gy + c * cell + 31);
      for (p = 0; p < K; p++) {
        ctx.fillStyle = x[c * K + p] ? (m === 1 ? '#2f7f93' : '#c0392b') : '#eef2f3';
        ctx.fillRect(gx + p * cell + 3, gy + c * cell + 3, cell - 6, cell - 6);
      }
      ctx.textAlign = 'left'; ctx.fillStyle = m === 1 ? '#2e7d32' : '#c0392b';
      ctx.fillText(m === 1 ? 'ok' : (m === 0 ? 'empty' : m + ' paths'), gx + K * cell + 12, gy + c * cell + 31);
    }
    // energy trace
    var tx = 480, ty = 90, tw = W - tx - 40, th = 300;
    ctx.strokeStyle = '#ccc'; ctx.lineWidth = 2; ctx.strokeRect(tx, ty, tw, th);
    if (trace.length) {
      var lo = Math.min.apply(null, trace), hi = Math.max.apply(null, trace); if (hi === lo) hi = lo + 1;
      ctx.strokeStyle = '#2f7f93'; ctx.lineWidth = 3; ctx.beginPath();
      trace.forEach(function (e, k) { var X = tx + k / (SWEEPS - 1) * tw, Y = ty + th - (e - lo) / (hi - lo) * th; k ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); });
      ctx.stroke();
      ctx.fillStyle = '#333'; ctx.textAlign = 'left'; ctx.font = '22px sans-serif';
      ctx.fillText('energy during the anneal', tx, ty - 12);
      ctx.fillText('E = ' + trace[trace.length - 1].toFixed(1) + (valid(x) ? '  (valid)' : '  (not valid)'), tx, ty + th + 34);
      ctx.fillText('temperature ' + (temp || 0).toFixed(2), tx, ty + th + 68);
    }
    ctx.font = '24px sans-serif'; ctx.fillStyle = '#333'; ctx.textAlign = 'left';
    var y = gy + T * cell + 60;
    ctx.fillText('λ₁ = ' + mult.toFixed(2) + ' × bound = ' + lam().toFixed(1) + '   (bound ' + bound.toFixed(1) + ')', 40, y);
    if (stats) {
      ctx.fillText('100 reads at λ₁ = ' + stats.m.toFixed(2) + ' × bound: ' + Math.round(stats.valid * 100) + '% valid, best valid energy ' + (isFinite(stats.best) ? stats.best.toFixed(1) : '— (none)'), 40, y + 40);
    }
    ctx.fillStyle = '#888'; ctx.font = '20px sans-serif';
    ctx.fillText('teal: train with exactly one path · red: one-hot broken (no path, or several)', 40, H - 25);
  }

  function startAnim() { startRead(); stopAnim(); timer = setInterval(frame, 30); }
  function stopAnim() { clearInterval(timer); timer = null; }

  var lab = document.createElement('label'), inp = document.createElement('input'), val = document.createElement('span');
  inp.type = 'range'; inp.min = 0.1; inp.max = 2; inp.step = 0.05; inp.value = mult; val.textContent = mult.toFixed(2);
  inp.addEventListener('input', function () { mult = parseFloat(inp.value); val.textContent = mult.toFixed(2); draw(); });
  lab.append('λ₁ / bound ', inp, ' ', val);
  var go = document.createElement('button'); go.type = 'button'; go.className = 'btn btn--small'; go.textContent = 'Anneal once';
  go.addEventListener('click', startAnim);
  var many = document.createElement('button'); many.type = 'button'; many.className = 'btn btn--small'; many.textContent = '100 reads';
  many.addEventListener('click', function () { many.disabled = true; setTimeout(function () { manyReads(); many.disabled = false; }, 20); });
  controls.append(lab, go, many);

  instance(7);
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) { startRead(); while (sweep < SWEEPS) { temp = schedule(sweep); sweepOnce(x, temp); trace.push(energy(x)); sweep++; } draw(); }
  else startAnim();
})();
