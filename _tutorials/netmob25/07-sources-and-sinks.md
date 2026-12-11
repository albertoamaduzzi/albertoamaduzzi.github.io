---
title: "Sources and sinks: the potential of the classes and the rotor of the triangles"
repo: netmob25
order: 7
has_runnable: true
excerpt: "Why the currents J cannot show sources or sinks, the affinity log(P_ij/P_ji) that can, its weighted Hodge decomposition into a potential (where traffic is drawn to) and cycle affinities (where it circulates), the result for the seven classes of Bologna, and an interactive view."
---

The question of this page is where traffic **wants** to go. Between two classes $i$ and $j$, a vehicle can move $i\to j$ or $j\to i$. If the first move is more likely than the second, class $j$ is preferred to class $i$. If the preferences are consistent, they are the differences of one number per class, a **potential** $\phi$: classes of high potential draw traffic (sinks), classes of low potential send it away (sources). Whatever is not consistent circulates, $a\to b\to c\to a$, and is measured on each triangle by a **rotor**.

## 1. Why not the currents

Tutorial 5 measured the departure from detailed balance with the currents $J_{ij} = p_i P_{ij} - p_j P_{ji}$ (row-stochastic notation, $P_{ij} = \Pr(i\to j)$). The project's `analyze_markov_hodge` decomposed $J$ with `hodge_decompose_flux`. At the stationary distribution, though,

$$
\sum_j J_{ij} = p_i\sum_j P_{ij} - \sum_j p_j P_{ji} = p_i - p_i = 0 :
$$

$J$ has zero divergence by construction. Its gradient part is zero and its potential is a constant, whatever the data. On 4 August 2023 the gradient carries $4\times10^{-29}$ of the energy of $J$. The currents show circulation, but they cannot show sources and sinks.

## 2. The affinity and its decomposition

The quantity that compares the two directions of a move, independently of how many vehicles are on each side, is the **affinity**

$$
f_{ij} = \ln\frac{P_{ij}}{P_{ji}} ,
$$

antisymmetric on the edges of the complete graph of the classes. Two facts make it the right object:

- under **detailed balance**, $p_iP_{ij} = p_jP_{ji}$, so $f_{ij} = \ln p_j - \ln p_i$. The affinity is exactly a gradient, of $\phi = \ln p$: the potential of a class is the logarithm of the time traffic spends in it;
- around a triangle, $$f_{ab} + f_{bc} + f_{ca} = \ln\dfrac{P_{ab}P_{bc}P_{ca}}{P_{ba}P_{cb}P_{ac}}$$, the **cycle affinity**. It is zero for every triangle if and only if detailed balance holds (Kolmogorov's criterion), and it is the entropy produced by going once around the cycle.

The Hodge decomposition $f = B_1^{\top}\phi + f_{\mathrm{curl}} + h$ separates the two. Each edge is weighted by the number of moves it rests on, $w_{ij} = N_{ij} + N_{ji}$, and both projections are orthogonal in the weighted product $$\langle x, y\rangle_W = \sum_e w_e x_e y_e$$. The seven classes and all pairs between them form a complete graph whose 35 triangles are all filled, so the harmonic part $h$ is zero: every cycle is a sum of triangles.

```python
# scripts/Hodgeroutine/detailed_balance_hodge_decomposition.py, hodge_decompose_affinity (core)
P = N / N.sum(axis=1, keepdims=True)                                   # row = origin
edges = [(i, j) for i in range(n) for j in range(i + 1, n) if N[i, j] >= 1 and N[j, i] >= 1]
f = np.log(P[edges[:, 0], edges[:, 1]] / P[edges[:, 1], edges[:, 0]])
w = N[edges[:, 0], edges[:, 1]] + N[edges[:, 1], edges[:, 0]]
# B1: (B1 phi)_e = phi_j - phi_i ; B2: boundary of (a, b, c) = ab + bc - ac
phi = lsqr(B1 * sqrt(w)[:, None], f * sqrt(w))[0]; phi -= phi.mean()   # weighted gradient part
r = f - B1 @ phi
psi = lsqr(B2 / sqrt(w)[:, None], r * sqrt(w))[0]; f_curl = (B2 @ psi) / w
cycle_affinity = B2.T @ f                                               # f_ab + f_bc + f_ca on each triangle
```

`analyze_markov_hodge` now returns this decomposition as `affinity_hodge` and `phi_affinity`, next to the former one.

## Data in memory

<table class="mem">
<tr><th>object</th><th>mathematics</th><th>in memory</th></tr>
<tr><td>counts (given)</td><td>$N_{ij}$</td><td><code>class_transition_counts_2023-08-04.csv</code>, 49 rows → 7 × 7 float64</td></tr>
<tr><td>complex</td><td>21 edges $i<j$, 35 triangles</td><td><code>edges</code> (21, 2) int64, <code>triangles</code> (35, 3) int64</td></tr>
<tr><td>operators</td><td>$B_1$ (21 × 7), $B_2$ (21 × 35)</td><td>dense float64: at this size sparse storage would not pay</td></tr>
<tr><td>affinity, weights</td><td>$f$, $w$</td><td>float64, 21 each</td></tr>
<tr><td>result</td><td>$\phi$ (7), cycle affinities (35), energy fractions</td><td>dict; saved as <code>class_hodge_2023-08-04.json</code></td></tr>
</table>

## 3. The potential of the seven classes

<figure>
<img src="{{ '/assets/tutorials/netmob25/class-potential.png' | relative_url }}" alt="Left: bar chart of the potential of the seven classes, positive for classes 2, 3, 4 and negative for 0, 1, 5, 6. Right: 7 by 7 antisymmetric heatmap of the affinity">
<figcaption>4 August 2023. Left: the potential $\phi_h$ of each class (bars; red: sinks, blue: sources) and $\ln p^{\mathrm{eq}}_h$ centred (black marks); the two agree to the third decimal. The labels give the free-flow speed of each class. Right: the affinity $f_{ij}$ of each pair; a red cell in row $i$, column $j$ means that $i\to j$ is more likely than $j\to i$.</figcaption>
</figure>

<details class="fig-code" markdown="1">
<summary>Code behind this figure</summary>

<span class="step in">input</span> the 49 counts of `class_transition_counts_2023-08-04.csv`, pivoted to `N` (7 × 7, row = origin).

<span class="step fn">computation</span>

```python
r = hodge_decompose_affinity(N)                                    # weighted, min_count = 1
w_, v_ = np.linalg.eig((N / N.sum(1, keepdims=True)).T)            # stationary distribution, for comparison
p_eq = np.real(v_[:, np.argmin(abs(w_ - 1))]); p_eq /= p_eq.sum()
```

<span class="step out">output</span> the dict of `hodge_decompose_affinity`. Drawn: `phi` (7), $\ln p^{\mathrm{eq}}$ (7), and `f` rearranged into an antisymmetric 7 × 7 matrix. Not drawn: the cycle affinities (35, in the interactive view below), `f_grad`, `f_curl` and the weights.

<span class="step draw">drawing</span>

```python
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
ax[0].bar(range(7), phi, color=["#c0392b" if v > 0 else "#2a78d6" for v in phi], width=0.62)
ax[0].plot(range(7), np.log(p_eq) - np.log(p_eq).mean(), "k_", ms=26, mew=2)
F = np.full((7, 7), np.nan)
for (i, j), fij in zip(r["edges"], r["f"]):
    F[i, j], F[j, i] = fij, -fij
ax[1].imshow(F, cmap="RdBu_r", vmin=-2.6, vmax=2.6)                # cells annotated with F[i, j]
```
</details>

**Reading the potential.** The gradient part carries 99.0% of the weighted energy, the cycle part 0.95%, the harmonic part zero. The preferences between classes are therefore, to a very good approximation, those of a potential, and that potential is $\ln p^{\mathrm{eq}}$:

- the **sinks** are classes 4, 3 and 2 ($\phi$ = 1.52, 0.88, 0.55): the radial roads and the main urban streets, where traffic is drawn and spends its time;
- the **sources** are classes 6, 0, 5 and 1 ($\phi$ = −1.10, −0.78, −0.62, −0.46): the motorway and the ring road at one end, the slow residential streets at the other. Vehicles leave them for the middle classes more readily than they enter them.

The picture is that of trips that start on slow streets or arrive from the motorway, and converge on the middle of the hierarchy. The potential is a statement about preferences between pairs of classes, $\phi_j - \phi_i = \ln(P_{ij}/P_{ji})$ up to the cycles. It is not a statement about where trips begin or end, which the class level does not see.

**Reading the rotors.** The cycle part is small but not noise. Its best-sampled triangles are those of tutorial 5: $(2,3,4)$ has cycle affinity +0.28, so $2\to3\to4\to2$ is preferred, and $(4,5,6)$ has −0.70, so $4\to6\to5\to4$ is preferred. Both rest on hundreds of thousands of moves on every edge. Larger rotors (up to 1.28 for $(0,2,6)$) involve the pairs between the slowest classes and the motorway, which see about a thousand moves: they are real ratios of counts, but of small counts.

## 4. Interactive view

Click a **class** to see its potential and its affinity with every other class, split into gradient and curl. Click a **triangle** in the list to see its rotor: the arrows show the preferred direction of circulation, and the number is the cycle affinity, in nats per turn.

<div id="hodge-classes" style="display:flex;flex-wrap:wrap;gap:1em;align-items:flex-start;margin:1em 0 1.6em">
  <svg id="hc-svg" viewBox="0 0 460 440" style="flex:1 1 380px;max-width:520px;border:1px solid #d8dee6;border-radius:6px;background:#fbfcfe"></svg>
  <div style="flex:1 1 280px;min-width:260px;font-size:0.86em">
    <div id="hc-info" style="border:1px solid #d8dee6;border-left:4px solid #2a78d6;border-radius:4px;padding:0.6em 0.8em;background:#f7f9fc;min-height:7em">Loading the decomposition…</div>
    <div style="margin-top:0.8em;font-weight:600">Triangles, by |cycle affinity|</div>
    <div id="hc-tris" style="max-height:15em;overflow-y:auto;border:1px solid #d8dee6;border-radius:4px"></div>
  </div>
</div>

<script>
(function () {
  var URL = "{{ '/assets/tutorials/netmob25/data/class_hodge_2023-08-04.json' | relative_url }}";
  var svg = document.getElementById("hc-svg"), info = document.getElementById("hc-info"), list = document.getElementById("hc-tris");
  var NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs, parent) { var e = document.createElementNS(NS, tag); for (var k in attrs) e.setAttribute(k, attrs[k]); (parent || svg).appendChild(e); return e; }
  function colour(v, vmax) {           /* diverging blue - white - red */
    var t = Math.max(-1, Math.min(1, v / vmax)), r, g, b;
    if (t >= 0) { r = 255; g = Math.round(255 - 150 * t); b = Math.round(255 - 170 * t); }
    else { r = Math.round(255 + 200 * t); g = Math.round(255 + 120 * t); b = 255; }
    return "rgb(" + r + "," + g + "," + b + ")";
  }
  fetch(URL).then(function (r) { return r.json(); }).then(function (d) {
    var n = d.classes.length, cx = 230, cy = 215, R = 165, pos = [];
    for (var i = 0; i < n; i++) { var a = -Math.PI / 2 + 2 * Math.PI * i / n; pos.push([cx + R * Math.cos(a), cy + R * Math.sin(a)]); }
    var eidx = {}; d.edges.forEach(function (e, k) { eidx[e[0] + "," + e[1]] = k; });
    function F(i, j) { var k = eidx[Math.min(i, j) + "," + Math.max(i, j)]; if (k === undefined) return null;
      var s = i < j ? 1 : -1; return { f: s * d.f[k], g: s * d.f_grad[k], c: s * d.f_curl[k], w: d.w[k] }; }
    var defs = el("defs", {});
    var mk = el("marker", { id: "hc-arrow", viewBox: "0 0 10 10", refX: "8", refY: "5", markerWidth: "7", markerHeight: "7", orient: "auto-start-reverse" }, defs);
    el("path", { d: "M0,0 L10,5 L0,10 z", fill: "#333" }, mk);
    var gEdges = el("g", {}), gTri = el("g", {}), gArrows = el("g", {}), gNodes = el("g", {});
    d.edges.forEach(function (e) { el("line", { x1: pos[e[0]][0], y1: pos[e[0]][1], x2: pos[e[1]][0], y2: pos[e[1]][1], stroke: "#c9d1dc", "stroke-width": 1 }, gEdges); });
    var vmax = Math.max.apply(null, d.phi.map(Math.abs));
    var nodes = [];
    for (var i = 0; i < n; i++) (function (i) {
      var g = el("g", { style: "cursor:pointer" }, gNodes);
      var rad = 14 + 40 * Math.sqrt(d.p_eq[i]);
      var c = el("circle", { cx: pos[i][0], cy: pos[i][1], r: rad, fill: colour(d.phi[i], vmax), stroke: "#445", "stroke-width": 1.2 }, g);
      var t = el("text", { x: pos[i][0], y: pos[i][1] + 5, "text-anchor": "middle", "font-size": 15, "font-weight": 700, fill: "#222" }, g);
      t.textContent = i;
      g.addEventListener("click", function () { showClass(i); });
      nodes.push(c);
    })(i);
    function clearMarks() { while (gTri.firstChild) gTri.removeChild(gTri.firstChild); while (gArrows.firstChild) gArrows.removeChild(gArrows.firstChild);
      nodes.forEach(function (c) { c.setAttribute("stroke-width", 1.2); }); Array.prototype.forEach.call(list.children, function (r) { r.style.background = ""; }); }
    function arrow(i, j, width) {
      var x1 = pos[i][0], y1 = pos[i][1], x2 = pos[j][0], y2 = pos[j][1], L = Math.hypot(x2 - x1, y2 - y1), ri = 14 + 40 * Math.sqrt(d.p_eq[i]) + 3, rj = 14 + 40 * Math.sqrt(d.p_eq[j]) + 4;
      el("line", { x1: x1 + (x2 - x1) * ri / L, y1: y1 + (y2 - y1) * ri / L, x2: x2 - (x2 - x1) * rj / L, y2: y2 - (y2 - y1) * rj / L, stroke: "#333", "stroke-width": width, "marker-end": "url(#hc-arrow)" }, gArrows);
    }
    function fmt(x, k) { return (x >= 0 ? "+" : "") + x.toFixed(k === undefined ? 2 : k); }
    function showClass(i) {
      clearMarks(); nodes[i].setAttribute("stroke-width", 3.5);
      var role = d.phi[i] > 0 ? "<b style='color:#c0392b'>sink</b>: traffic is drawn into it" : "<b style='color:#2a78d6'>source</b>: traffic leaves it more readily than it enters";
      var rows = "";
      for (var j = 0; j < n; j++) if (j !== i) { var e = F(i, j); if (!e) continue;
        rows += "<tr><td>" + i + " → " + j + "</td><td>" + fmt(e.f) + "</td><td>" + fmt(e.g) + "</td><td>" + fmt(e.c) + "</td><td style='text-align:right'>" + e.w.toLocaleString("en-US") + "</td></tr>";
        if (e.f > 0) arrow(i, j, 1 + 1.5 * Math.min(2.5, e.f)); else arrow(j, i, 1 + 1.5 * Math.min(2.5, -e.f));
      }
      info.innerHTML = "<b>Class " + i + "</b> (free flow " + d.free_flow_kmh[i] + " km/h)<br>potential φ = <b>" + fmt(d.phi[i]) + "</b>, p<sub>eq</sub> = " + d.p_eq[i].toFixed(3) + " — " + role +
        "<table style='margin-top:.5em;font-size:.95em'><tr><th>move</th><th>f = ln P<sub>ij</sub>/P<sub>ji</sub></th><th>gradient φ<sub>j</sub>−φ<sub>i</sub></th><th>curl</th><th>moves</th></tr>" + rows + "</table>" +
        "<div style='margin-top:.3em;color:#555'>Arrows point from the less to the more likely direction of each move.</div>";
    }
    function showTri(k, row) {
      clearMarks(); row.style.background = "#e8f0fb";
      var t = d.triangles[k], ca = d.cycle_affinity[k];
      el("polygon", { points: t.map(function (q) { return pos[q].join(","); }).join(" "), fill: ca > 0 ? "rgba(192,57,43,0.18)" : "rgba(42,120,214,0.18)", stroke: "none" }, gTri);
      var cyc = ca > 0 ? [t[0], t[1], t[2]] : [t[0], t[2], t[1]];
      for (var s = 0; s < 3; s++) arrow(cyc[s], cyc[(s + 1) % 3], 2.5);
      var wmin = Math.min(F(t[0], t[1]).w, F(t[1], t[2]).w, F(t[0], t[2]).w);
      info.innerHTML = "<b>Triangle (" + t.join(", ") + ")</b><br>cycle affinity f<sub>ab</sub>+f<sub>bc</sub>+f<sub>ca</sub> = <b>" + fmt(ca) + "</b> nats per turn<br>preferred circulation: " +
        cyc.join(" → ") + " → " + cyc[0] + "<br>fewest moves on one of its edges: " + wmin.toLocaleString("en-US") + (wmin < 10000 ? " <span style='color:#b35'>(small counts)</span>" : "") +
        "<div style='margin-top:.3em;color:#555'>A potential alone would give 0 on every triangle; a nonzero value is circulation that no ranking of the classes can express.</div>";
    }
    var order = d.triangles.map(function (_, k) { return k; }).sort(function (a, b) { return Math.abs(d.cycle_affinity[b]) - Math.abs(d.cycle_affinity[a]); });
    order.forEach(function (k) {
      var t = d.triangles[k], row = document.createElement("div");
      row.style.cssText = "padding:.2em .6em;cursor:pointer;border-bottom:1px solid #eef1f5;display:flex;justify-content:space-between";
      row.innerHTML = "<span>(" + t.join(", ") + ")</span><span>" + fmt(d.cycle_affinity[k]) + "</span>";
      row.addEventListener("click", function () { showTri(k, row); });
      list.appendChild(row);
    });
    info.innerHTML = "Energy of the affinity: gradient " + (100 * d.energy[0]).toFixed(1) + "%, curl " + (100 * d.energy[1]).toFixed(2) + "%, harmonic " + (100 * d.energy[2]).toFixed(0) +
      "%.<br>Node colour: potential φ (red: sink, blue: source); node size: p<sub>eq</sub>.<br>Click a class or a triangle.";
  }).catch(function (e) { info.textContent = "Could not load the data: " + e; });
})();
</script>

## 5. Sources and sinks of single roads

The same construction works one level down, with the flow of tutorial 6. There the vertices are the roads that leave one intersection, the flow is the weighted log-odds of choosing one exit rather than another, and $\phi$ is the log-attractiveness of each exit. A road with high $\phi$ is an exit that drivers choose more often than its alternatives (a sink of the choices at that intersection), one with low $\phi$ is avoided. The rotor of a triangle of exits measures how much the preference between them depends on the road the vehicles come from.

One difference with the classes matters for the reading. The pairwise complex is a disjoint union of one clique per intersection. Its potential is therefore defined up to a separate constant at every intersection: it compares the exits of one intersection with each other, not two roads in different parts of the city. A city-wide ranking of roads needs edges between cliques, and the turning counts provide them only through moves $j\to l$, which have no reverse move to compare with.

`export_tutorial_statistics.py` computes $\phi$, the local curl fraction $\kappa$ of every road and the cycle log-odds of every triangle from the turning counts of a day. It writes them as aggregated tables, with no count below five vehicles.

## 6. Try it: sources and sinks from the counts

The cell reads the 49 counts from this site and repeats the decomposition in a few lines of NumPy. It shows that the potential is $\ln p^{\mathrm{eq}}$, and that the currents of tutorial 5 would give a constant.

{% capture code %}
import numpy as np, pandas as pd
from itertools import combinations

def given(name):
    url = "{{ '/assets/tutorials/netmob25/data/' | relative_url }}" + name
    try:
        from pyodide.http import open_url
        return pd.read_csv(open_url(url))
    except ImportError:
        return pd.read_csv("assets/tutorials/netmob25/data/" + name)

cnt = given("class_transition_counts_2023-08-04.csv")
N = cnt.pivot(index="prev_class", columns="next_class", values="n_moves").to_numpy(float)    # row = origin
n = len(N); P = N / N.sum(axis=1, keepdims=True)

edges = list(combinations(range(n), 2)); tris = list(combinations(range(n), 3)); E = {e: k for k, e in enumerate(edges)}
B1 = np.zeros((len(edges), n)); B2 = np.zeros((len(edges), len(tris)))
for k, (i, j) in enumerate(edges): B1[k, i], B1[k, j] = -1, 1
for t, (a, b, c) in enumerate(tris): B2[E[(a, b)], t], B2[E[(b, c)], t], B2[E[(a, c)], t] = 1, 1, -1

def decompose(f, w):
    sw = np.sqrt(w)
    phi = np.linalg.lstsq(B1 * sw[:, None], f * sw, rcond=None)[0]; phi -= phi.mean()
    fg = B1 @ phi; r = f - fg
    psi = np.linalg.lstsq(B2 / sw[:, None], r * sw, rcond=None)[0]; fc = (B2 @ psi) / w
    e = lambda x: float(np.sum(w * x * x))
    return phi, e(fg) / e(f), e(fc) / e(f), e(f - fg - fc) / e(f)

f = np.array([np.log(P[i, j] / P[j, i]) for i, j in edges])          # affinity
w = np.array([N[i, j] + N[j, i] for i, j in edges])                    # moves behind each edge
phi, g, cu, h = decompose(f, w)

lam, vec = np.linalg.eig(P.T); p = np.real(vec[:, np.argmin(abs(lam - 1))]); p /= p.sum()
print("phi (affinity)   :", phi.round(3))
print("log p_eq, centred:", (np.log(p) - np.log(p).mean()).round(3))
print(f"energy: gradient {g:.4f}, curl {cu:.4f}, harmonic {h:.1e}")
print("sinks  :", [int(k) for k in np.argsort(-phi) if phi[k] > 0], " sources:", [int(k) for k in np.argsort(phi) if phi[k] < 0])
cyc = B2.T @ f
for t in np.argsort(-np.abs(cyc))[:4]:
    print("triangle", tris[t], "cycle affinity", round(float(cyc[t]), 3))
print("triangle (2, 3, 4):", round(float(cyc[tris.index((2, 3, 4))]), 3), "  (4, 5, 6):", round(float(cyc[tris.index((4, 5, 6))]), 3))

J = p[:, None] * P - (p[:, None] * P).T                                # the currents of tutorial 5
fJ = np.array([J[i, j] for i, j in edges])
phiJ, gJ, *_ = decompose(fJ, np.ones(len(edges)))
print(f"currents J: gradient energy {gJ:.1e}, potential {np.abs(phiJ).max():.1e} -> no sources or sinks")
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy,pandas" %}

Set one count to a much smaller value, for instance `N[4, 6] = N[4, 6] / 10`, and run again. The affinity of that edge changes by $\ln 10$, but it now rests on fewer moves, so the potential barely moves and the cycle part grows on the triangles through edge 4–6. This is the weighting at work.
