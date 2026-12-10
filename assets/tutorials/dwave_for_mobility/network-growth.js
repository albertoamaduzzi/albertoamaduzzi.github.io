// Growth of a street-like network on a lattice, in the spirit of the Barthelemy-Boeing urban model:
// (1) a random spanning tree of lattice sites, (2) lattice edges added until the fractions of nodes of
// degree 1..4 approach the empirical targets. A simplified illustration, not the port used in the repository.
// The "dual" view draws the line graph: one node per track segment, joined when two segments meet.
(function () {
  var root = document.getElementById('network-growth');
  if (!root) return;
  var canvas = root.querySelector('canvas'), ctx = canvas.getContext('2d');
  var controls = root.querySelector('.tut-demo__controls');
  var W = canvas.width, H = canvas.height;
  var L = 9, TARGET = [0.15, 0.02, 0.62, 0.21], TOL = 0.05;
  var PAD = 90, BAR_H = 150, step = (W - 2 * PAD) / (L - 1);
  var nodes, edges, present, deg, phase, queue, timer = null, showDual = false;

  function key(a, b) { return a < b ? a + '-' + b : b + '-' + a; }
  function xy(i) { return [PAD + (i % L) * step, PAD + Math.floor(i / L) * step]; }

  function reset() {
    nodes = []; edges = []; present = {}; deg = new Array(L * L).fill(0);
    for (var i = 0; i < L * L; i++) nodes.push(i);
    var cand = [];
    for (var r = 0; r < L; r++) for (var c = 0; c < L; c++) {
      var i2 = r * L + c;
      if (c < L - 1) cand.push([i2, i2 + 1]);
      if (r < L - 1) cand.push([i2, i2 + L]);
    }
    // random spanning tree: Kruskal on random weights
    cand.sort(function () { return Math.random() - 0.5; });
    var parent = nodes.slice();
    function find(x) { while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; }
    queue = [];
    cand.forEach(function (e) { var a = find(e[0]), b = find(e[1]); if (a !== b) { parent[a] = b; queue.push(e); } });
    phase = 'tree';
    draw();
  }

  function fractions() {
    var f = [0, 0, 0, 0], n = 0;
    deg.forEach(function (d) { if (d > 0) { n++; f[Math.min(d, 4) - 1]++; } });
    return f.map(function (x) { return n ? x / n : 0; });
  }
  function distance(f) { var s = 0; for (var k = 0; k < 4; k++) s += Math.abs(f[k] - TARGET[k]); return s; }
  function add(e) { edges.push(e); present[key(e[0], e[1])] = true; deg[e[0]]++; deg[e[1]]++; }

  function tick() {
    if (phase === 'tree') {
      if (queue.length) { add(queue.shift()); }
      else phase = 'densify';
    } else if (phase === 'densify') {
      var f0 = fractions(), d0 = distance(f0);
      if (Math.max.apply(null, f0.map(function (v, k) { return Math.abs(v - TARGET[k]); })) < TOL) { phase = 'done'; }
      else {
        var best = null, bestD = d0;
        for (var r = 0; r < L; r++) for (var c = 0; c < L; c++) {
          var i = r * L + c;
          [[i, i + 1, c < L - 1], [i, i + L, r < L - 1]].forEach(function (t) {
            if (!t[2] || present[key(t[0], t[1])] || deg[t[0]] >= 4 || deg[t[1]] >= 4) return;
            deg[t[0]]++; deg[t[1]]++;
            var d = distance(fractions()) + Math.random() * 1e-3;
            deg[t[0]]--; deg[t[1]]--;
            if (d < bestD) { bestD = d; best = [t[0], t[1]]; }
          });
        }
        if (best) add(best); else phase = 'done';
      }
    }
    draw();
    if (phase === 'done') stop();
  }

  function draw() {
    ctx.clearRect(0, 0, W, H);
    var gh = H - BAR_H;
    // lattice sites
    ctx.fillStyle = '#e3e8ea';
    for (var i = 0; i < L * L; i++) { var p = xy(i); ctx.beginPath(); ctx.arc(p[0], p[1], 4, 0, 7); ctx.fill(); }
    if (!showDual) {
      ctx.strokeStyle = '#2f7f93'; ctx.lineWidth = 6; ctx.lineCap = 'round';
      edges.forEach(function (e) { var a = xy(e[0]), b = xy(e[1]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); });
      var colors = ['#e4572e', '#bbbbbb', '#2f7f93', '#17324d'];
      for (var j = 0; j < L * L; j++) if (deg[j] > 0) {
        var q = xy(j); ctx.fillStyle = colors[Math.min(deg[j], 4) - 1];
        ctx.beginPath(); ctx.arc(q[0], q[1], 11, 0, 7); ctx.fill();
      }
    } else {
      // dual: midpoints of segments, joined through each intersection
      ctx.strokeStyle = 'rgba(47,127,147,.18)'; ctx.lineWidth = 6;
      edges.forEach(function (e) { var a = xy(e[0]), b = xy(e[1]); ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke(); });
      var inc = {};
      edges.forEach(function (e, k) { [e[0], e[1]].forEach(function (v) { (inc[v] = inc[v] || []).push(k); }); });
      function mid(k) { var a = xy(edges[k][0]), b = xy(edges[k][1]); return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]; }
      ctx.strokeStyle = '#e4572e'; ctx.lineWidth = 3;
      Object.keys(inc).forEach(function (v) {
        var ks = inc[v], c = xy(+v);
        for (var a = 0; a < ks.length; a++) for (var b = a + 1; b < ks.length; b++) {
          var m1 = mid(ks[a]), m2 = mid(ks[b]);
          ctx.beginPath(); ctx.moveTo(m1[0], m1[1]); ctx.quadraticCurveTo(c[0], c[1], m2[0], m2[1]); ctx.stroke();
        }
      });
      ctx.fillStyle = '#e4572e';
      edges.forEach(function (e, k) { var m = mid(k); ctx.beginPath(); ctx.arc(m[0], m[1], 8, 0, 7); ctx.fill(); });
    }
    // degree fractions against the targets
    var f = fractions(), bx = PAD, bw = (W - 2 * PAD) / 4, top = gh + 20;
    ctx.font = '24px sans-serif'; ctx.textAlign = 'center';
    for (var k = 0; k < 4; k++) {
      var x = bx + k * bw + bw * 0.2, w = bw * 0.6, h = 90;
      ctx.fillStyle = '#e3e8ea'; ctx.fillRect(x, top, w, h);
      ctx.fillStyle = '#2f7f93'; ctx.fillRect(x, top + h * (1 - f[k]), w, h * f[k]);
      ctx.strokeStyle = '#e4572e'; ctx.lineWidth = 4;
      ctx.beginPath(); ctx.moveTo(x - 6, top + h * (1 - TARGET[k])); ctx.lineTo(x + w + 6, top + h * (1 - TARGET[k])); ctx.stroke();
      ctx.fillStyle = '#333'; ctx.fillText('degree ' + (k + 1) + (k === 3 ? '+' : '') + ': ' + f[k].toFixed(2), x + w / 2, top + h + 30);
    }
    ctx.textAlign = 'left'; ctx.fillStyle = '#666';
    var label = phase === 'tree' ? 'step 1: random spanning tree' : phase === 'densify' ? 'step 2: adding edges toward the target degrees' : 'done: degree fractions within ' + TOL + ' of the target';
    ctx.fillText((showDual ? 'DUAL graph · ' : 'PRIMAL graph · ') + label + ' · ' + edges.length + ' edges', 20, 40);
  }

  function start() { if (!timer) timer = setInterval(tick, phase === 'tree' ? 40 : 120); play.textContent = 'Pause'; }
  function stop() { clearInterval(timer); timer = null; play.textContent = phase === 'done' ? 'Done' : 'Play'; }

  var play = document.createElement('button'); play.type = 'button'; play.className = 'btn btn--small';
  play.addEventListener('click', function () { if (phase === 'done') return; timer ? stop() : start(); });
  var again = document.createElement('button'); again.type = 'button'; again.className = 'btn btn--small'; again.textContent = 'New network';
  again.addEventListener('click', function () { stop(); reset(); start(); });
  var dual = document.createElement('button'); dual.type = 'button'; dual.className = 'btn btn--small'; dual.textContent = 'Show dual graph';
  dual.addEventListener('click', function () { showDual = !showDual; dual.textContent = showDual ? 'Show primal graph' : 'Show dual graph'; draw(); });
  controls.append(play, again, dual);

  reset();
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) { while (phase !== 'done') tick(); }
  else start();
})();
