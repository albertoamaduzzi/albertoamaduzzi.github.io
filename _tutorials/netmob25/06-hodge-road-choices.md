---
title: "Hodge decomposition of the choices between roads"
repo: netmob25
order: 6
has_runnable: true
excerpt: "From the class level to single roads: the pairwise graph of roads that leave the same intersection, its simplicial complex and sparse boundary operators, why the 99.96% gradient part of the project's flow is fixed by its definition, and the flow built from the drivers' turning choices that replaces it."
---

Tutorials 3–5 worked with seven states. This page goes down to single roads and asks a different question. At an intersection, drivers choose among the outgoing roads. Can those choices be written as the gradient of a **potential** $\phi$ on the roads, so that road $b$ is preferred to road $a$ by an amount $$\phi_b - \phi_a$$? Or do they contain **cycles** ($a$ preferred to $b$, $b$ to $c$, $c$ to $a$) that no potential can express?

The Hodge decomposition answers this for any antisymmetric flow $f$ on the edges of a simplicial complex:

$$
f = \underbrace{B_1^{\top}\phi}_{\text{gradient}} + \underbrace{B_2\,\psi}_{\text{curl}} + \underbrace{h}_{\text{harmonic}},\qquad
\|f\|^2 = \|B_1^{\top}\phi\|^2 + \|B_2\psi\|^2 + \|h\|^2 ,
$$

the three parts being orthogonal because $$B_1 B_2 = 0$$. The fractions $$r^2_{\mathrm{grad}}, r^2_{\mathrm{curl}}, r^2_{\mathrm{harm}}$$ of $$\|f\|^2$$ are the result.

## 1. The complex

- **0-simplices** $K_0$: the roads (not the intersections).
- **1-simplices** $K_1$: two roads are joined when they leave the **same** intersection (same `source`). Each edge is stored once, oriented $a<b$ by road id.
- **2-simplices** $K_2$: three roads that are pairwise joined, i.e. three roads leaving the same intersection.

So the complex is a disjoint union of **cliques**, one per intersection with at least two outgoing roads, with every triangle filled.

```python
# scripts/Hodgeroutine/pairwise_network.py, compute_adjacency_pairwise_matrix (core)
node_to_roads = {}
for _, row in gdf_edges.iterrows():                       # group the roads by their source intersection
    node_to_roads.setdefault(row["source"], []).append(row["id"])
rows_i, rows_j = [], []
for node, road_list in node_to_roads.items():
    if len(road_list) < 2:
        continue
    for a in range(len(road_list)):                        # every ordered pair of distinct roads: both orientations
        for b in range(len(road_list)):
            if a != b:
                rows_i.append(road_list[a]); rows_j.append(road_list[b])
# 8,997 roads -> 13,072 directed pairs at 3,230 intersections: polars table road_i i64, road_j i64, is_adj bool
```

`build_all_operators` turns this table into indices and sparse matrices:

```python
# scripts/Hodgeroutine/simplex_operators.py, build_all_operators
node_to_idx, edge_to_idx, df_nodes, df_edges = build_simplex_indices(df_pairwise_adj)   # roads, canonical pairs a < b
tri_to_idx, df_triangles = build_2_simplices(df_pairwise_adj, edge_to_idx)              # common neighbours of each edge
... = build_boundary_operators(node_to_idx, edge_to_idx, tri_to_idx)                    # long tables (row, col, value)
B1 = to_sparse(df_boundary_simplex_1, shape=(n_nodes, n_edges))     # edge (a, b): -1 at a, +1 at b
B2 = to_sparse(df_boundary_2, shape=(n_edges, n_triangles))         # triangle (a, b, c): +(b,c) -(a,c) +(a,b)
```

## Data in memory

<table class="mem">
<tr><th>object</th><th>mathematics</th><th>in memory</th></tr>
<tr><td>pairwise adjacency</td><td>the 1-skeleton</td><td><code>df_pairwise_adj</code>: polars, 13,072 rows (<code>road_i</code>, <code>road_j</code>, <code>is_adj</code>)</td></tr>
<tr><td>index tables</td><td>$K_0$, $K_1$, $K_2$</td><td>dicts <code>node_to_idx</code> (7,999), <code>edge_to_idx</code> (6,536, keys <code>(a, b)</code>), <code>tri_to_idx</code> (2,008), and the polars tables <code>df_nodes</code>, <code>df_edges</code>, <code>df_triangles</code></td></tr>
<tr><td>boundary operators</td><td>$B_1$, $B_2$</td><td><code>scipy.sparse.csr_matrix</code> float64: $B_1$ 7,999 × 6,536 with 13,072 non-zeros, $B_2$ 6,536 × 2,008 with 6,024. Dense they would take 418 MB and 105 MB; in CSR, about 0.2 MB together</td></tr>
<tr><td>turning counts (given)</td><td>$N_t(j\to l)$ per 15-minute bin</td><td>polars: <code>_road_j</code>, <code>_road_l</code>, <code>_time_interval</code>, <code>_n</code></td></tr>
<tr><td>pairwise flow</td><td>$c_{ab}(t)$, or $f_{ab}(t)$ and $W_{ab}(t)$</td><td><code>df_pairwise_weighted_matrix</code>: polars, 963,693 rows on 4 August 2023 for the former definition (<code>road_i</code> i64, <code>road_j</code> i64, <code>count</code> i64, <code>probability</code> f64, <code>time_interval_15min</code> str); with the choice flow, two more columns <code>choice_log_odds</code> and <code>choice_weight</code> (f64)</td></tr>
<tr><td>flow and weights</td><td>$f, w\in\mathbb{R}^{|K_1|}$</td><td>NumPy float64, 6,536 each</td></tr>
<tr><td>result</td><td>$\phi$, $\psi$, the three parts, $r^2$</td><td>dict from <code>hodge_decompose</code>: <code>phi</code> (7,999), <code>psi</code> (2,008), <code>f_grad</code>, <code>f_curl</code>, <code>f_harm</code> (6,536 each), <code>r2_grad</code>, <code>r2_curl</code>, <code>r2_harm</code>, <code>residual_b1b2</code></td></tr>
</table>

Both least-squares problems are solved with `scipy.sparse.linalg.lsqr`, which only multiplies by $B$ and $B^{\top}$ and never forms $$B_1B_1^{\top}$$ (the graph Laplacian) or a dense matrix. Since the complex splits into 3,230 independent cliques, each with at most a handful of roads, the solve takes well under a second.

## 2. The flow the project used

`compute_pairwise_matrix_from_transition_in_time` starts from the turning counts and first reduces them to arrivals: for each road $l$ and bin $t$, $A_l(t) = \sum_j N_t(j\to l)$ is the number of moves that **enter** road $l$. The pairwise count of two roads leaving the same intersection was then the difference of their arrivals:

```python
# scripts/Hodgeroutine/weighted_pairwise_matrix.py, _compute_directed_pairwise_counts (core)
df_pairs.join(arrivals.rename({"_road_l": "_road_j"}), on="_road_j", how="inner")               # A_j(t): only bins where j has arrivals
        .join(arrivals.rename(...), left_on=["_road_i", "_time_interval"], ..., how="left")   # A_i(t)
        .with_columns(pl.col("_arr_i").fill_null(0))
        .with_columns((pl.col("_arrivals") - pl.col("_arr_i")).alias("count"))               # c_ij(t) = A_j(t) - A_i(t)
        .filter(pl.col("count") != 0)
```

The `probability` column divides the same difference by the number of vehicles that reached the intersection in that bin. That number is the same for every pair of the clique.

`decompose_pairwise` builds $f$ by keeping the canonical rows ($a<b$) and summing over the bins, then calls `hodge_decompose`:

```python
# scripts/Hodgeroutine/simplex_operators.py, hodge_decompose
phi = lsqr(B1.T, f, atol=tol, btol=tol)[0];  f_grad = B1.T @ phi     # min ||B1^T phi - f||
r = f - f_grad
psi = lsqr(B2, r, atol=tol, btol=tol)[0];    f_curl = B2 @ psi       # min ||B2 psi - r||
f_harm = r - f_curl
r2_grad = f_grad @ f_grad / (f @ f)      # and the same for curl and harm
```

### What the definition implies

Look again at the count: $$c_{ab}(t) = A_b(t) - A_a(t)$$. That **is** a gradient, of the potential $A(t)$, before any data enter. Summing over bins keeps it a gradient, of $\sum_t A(t)$. Dividing by a number shared by the whole clique keeps it one too. So, if every row were present:

- $r^2_{\mathrm{grad}} = 1$ exactly, for any traffic;
- $\phi$ is the total arrival count on each road, centred within its intersection. For example, the two roads 1 and 2 leave the same node and get $\phi = \pm 3423.5$;
- $r^2_{\mathrm{harm}} = 0$ independently of the data, because every cycle of the complex lies in a clique whose triangles are all filled.

The measured result for 4 August 2023:

| flow | $r^2_{\mathrm{grad}}$ | $r^2_{\mathrm{curl}}$ | $r^2_{\mathrm{harm}}$ | $\max\lvert\psi\rvert$ |
|---|---|---|---|---|
| `count`, summed over bins | 0.9996 | 0.0004 | 0.0000 | 1353 |
| `probability`, summed over bins | 0.9934 | 0.0066 | 0.0000 | 26.2 |
| `count`, bin by bin (96 bins) | — | 0.005–0.014 | — | — |

The small curl that does appear comes from the code, not from the drivers. The first join is `inner` on road $j$, so the row $(a,b,t)$ exists only if road $b$ has arrivals in bin $t$. If $b$ has none and $a$ has some, only the row $(b,a,t)$ survives. The canonical filter $a<b$ in `flow_vector_from_pairwise` then discards it. Each such case removes $-A_a(t)$ from $f_{ab}$ without removing it from the other edges of the clique, and that breaks the gradient. Roads with sparse traffic are the ones that lose bins, which is why the normalised flow, where those roads weigh more, shows more curl.

A second problem sat in the same lines: `pl.len()` counts as unsigned 32-bit integers, and $A_b - A_a$ was computed before any cast. In polars 1.x a negative difference then wraps around to about $4.29\times10^9$ instead of becoming negative. The values above (potentials of a few thousand, not billions) show that the server run was not affected, but a different polars version would be; the code now casts to Int64 first, and keeps every pair in which **either** road has arrivals (a full set of bins instead of the inner join).

**Consequence.** The decomposition, as defined, cannot answer the question it was built for. The map below shows its potential, and that potential is a count of entries.

<figure>
<img src="{{ '/assets/tutorials/netmob25/road-potential.png' | relative_url }}" alt="Map of Bologna with each road coloured by its potential phi on a symmetric log scale">
<figcaption>The potential $\phi$ of the former flow on each of the 7,999 roads in the complex, on a symmetric log scale (red: $\phi>0$, 3,911 roads; blue: $\phi<0$, 4,068). By the argument above, this is the number of vehicles entering each road minus the average of its intersection: it shows where traffic goes, as a count of entries would, rather than a preference.</figcaption>
</figure>

<details class="fig-code" markdown="1">
<summary>Code behind this figure</summary>

<span class="step in">input</span> the road network with classes (8,997 LineStrings, EPSG:4326) and `hodge_result["phi"]` (7,999 float64), the output of `decompose_pairwise(df_pairwise_weighted_matrix, operators, value_col="count")`.

<span class="step fn">computation</span>

```python
df_road_potential = potential_to_dataframe(phi=hodge_result["phi"], df_nodes=df_nodes)        # node_id, node_idx, phi
```

<span class="step out">output</span> polars table, 7,999 rows: `node_id`, `node_idx`, `phi`. The 998 roads that are the only exit of their intersection are in no pair and are drawn in light grey.

<span class="step draw">drawing</span>

```python
# cell 25: joins phi on gdf_edges.id, SymLogNorm colour scale, RdBu_r
fig, ax = plot_road_potential(gdf_edges=gdf_edges, df_road_potential=df_road_potential, log_scale=True, title="Road potential φ")
```
</details>

## 3. A flow built from the choices

To test whether choices at intersections derive from a potential, the flow must be built from the **choices**. A vehicle on road $j$ reaches the intersection $v = \mathrm{target}(j)$ and takes one of its exits. For two exits $a, b$ of $v$, the turning counts of the vehicles that came along $j$ give one comparison of $b$ against $a$, with log-odds

$$
\ell_j(a,b) = \ln\frac{N(j\to b) + \tfrac12}{N(j\to a) + \tfrac12},
$$

resting on $w_j = N(j\to a) + N(j\to b)$ vehicles. The flow on the edge $\{a,b\}$ is their weighted mean over the approach roads, and its weight is the number of comparisons:

$$
f_{ab} = \frac{\sum_j w_j\,\ell_j(a,b)}{\sum_j w_j},\qquad W_{ab} = \sum_j w_j .
$$

This is the HodgeRank construction (Jiang, Lim, Yao and Ye, 2011) applied to the exits of each intersection. If the odds of $b$ against $a$ were the same from every approach road, $f$ would be a gradient: $\phi$ would be the log-attractiveness of each exit. If drivers coming from different directions prefer different exits (turn restrictions, lanes, the route they are on), the weighted mean of gradients is no longer a gradient, and the **curl** measures that dependence. Nothing forces either outcome.

```python
# scripts/Hodgeroutine/weighted_pairwise_matrix.py, _compute_choice_pairwise_flow (core)
options = (pred.join(exits, on="_node")                                       # every exit available after road j
           .join(turns.rename({"_road_l": "_exit"}), on=["_road_j", "_exit", "_time_interval"], how="left")
           .with_columns(pl.col("_n").fill_null(0).cast(pl.Float64)))        # exits never taken count 0
comp = (options.join(options, on=["_road_j", "_time_interval"], suffix="_l")   # pairs of exits, same approach
        .filter(pl.col("_exit") < pl.col("_exit_l"))
        .with_columns((pl.col("_n") + pl.col("_n_l")).alias("_w")).filter(pl.col("_w") > 0)
        .with_columns(((pl.col("_n_l") + 0.5) / (pl.col("_n") + 0.5)).log().alias("_lo"))
        .group_by(["_exit", "_exit_l", "_time_interval"])
        .agg(((pl.col("_w") * pl.col("_lo")).sum() / pl.col("_w").sum()).alias("choice_log_odds"),
             pl.col("_w").sum().alias("choice_weight")))
```

It is now the default (`flow_definition="choice"`); the former count is still available as `"arrival_difference"`. Two more changes follow from it:

- log-odds are not additive over time bins, so `flow_vector_from_pairwise(..., weight_col="choice_weight")` averages the bins with the weights instead of summing them;
- `hodge_decompose(..., weights=w)` solves both least-squares problems in the inner product $$\langle x,y\rangle_W = \sum_e w_e x_e y_e$$, so that a pair seen by ten vehicles counts less than a pair seen by ten thousand. The curl part is then $f_{\mathrm{curl}} = W^{-1}B_2\psi$, orthogonal to the gradients in that product.

The "curly road" criterion had the same scale problem. It compared $\sum_{\Delta\ni r}\lvert\psi_\Delta\rvert$, a sum of triangle quantities, with $\lvert\phi_r\rvert$, a potential defined up to a constant per intersection: 43% of the roads passed it while the curl carried 0.66% of the energy. `add_local_curl_fraction` replaces it with the share of the flow energy that is curl on the pairs containing the road,

$$
\kappa_r = \frac{\sum_{e\ni r} w_e\, f_{\mathrm{curl},e}^2}{\sum_{e\ni r} w_e\, f_e^2}\in[0,1],
$$

and a road is curl-dominated when $\kappa_r > 1/2$.

The choice flow has not been run on 4 August 2023 yet: it needs the turning counts, which are computed on the server by `export_tutorial_statistics.py`. The decomposition of the classes in tutorial 7 uses the same weighted construction on the transition counts.

## 4. Try it: arrivals against choices

One intersection with three approach roads and four exits: the complex is $K_4$, with 6 edges and 4 filled triangles. The cell builds $B_1$ and $B_2$ as the project does. It draws turning counts $N(j\to l)$ for two kinds of drivers: in the first case every approach road has the same preferences among the exits, in the second each approach road has its own. It then decomposes the two flows of this page: the arrival difference $A_b - A_a$, and the weighted log-odds of the choices.

{% capture code %}
import numpy as np
from itertools import combinations
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import lsqr

exits = [0, 1, 2, 3]
edges = list(combinations(exits, 2)); tris = list(combinations(exits, 3)); e_idx = {e: i for i, e in enumerate(edges)}
B1 = coo_matrix(([-1.0] * len(edges) + [1.0] * len(edges),
                 ([a for a, b in edges] + [b for a, b in edges], list(range(len(edges))) * 2)), shape=(4, len(edges))).tocsr()
r, c, v = [], [], []
for t, (a, b, cc) in enumerate(tris):                      # boundary of (a, b, c) = (b, c) - (a, c) + (a, b)
    for e, s in (((b, cc), 1.0), ((a, cc), -1.0), ((a, b), 1.0)):
        r.append(e_idx[e]); c.append(t); v.append(s)
B2 = coo_matrix((v, (r, c)), shape=(len(edges), len(tris))).tocsr()

def hodge(f, w=None):
    """hodge_decompose, with the optional weighted inner product."""
    w = np.ones_like(f) if w is None else w
    sw = np.sqrt(w)
    phi = lsqr(diags(sw) @ B1.T, sw * f, atol=1e-12, btol=1e-12)[0]; fg = B1.T @ phi
    psi = lsqr(diags(1 / sw) @ B2, sw * (f - fg), atol=1e-12, btol=1e-12)[0]; fc = (B2 @ psi) / w
    h = f - fg - fc; E = lambda x: float(np.sum(w * x * x))
    return E(fg) / E(f), E(fc) / E(f), E(h) / E(f)

def given_turning_counts(prefs, n_per_road, seed):
    """Stands for the table of turning counts N(j -> exit): one row per approach road j."""
    rng = np.random.default_rng(seed)
    return np.array([rng.multinomial(n, p) for n, p in zip(n_per_road, prefs)], float)

def arrival_flow(N):
    A = N.sum(axis=0)                                       # arrivals on each exit
    return np.array([A[b] - A[a] for a, b in edges])

def choice_flow(N, a0=0.5):
    f, W = np.zeros(len(edges)), np.zeros(len(edges))
    for (a, b), i in e_idx.items():
        w = N[:, a] + N[:, b]
        lo = np.log((N[:, b] + a0) / (N[:, a] + a0))
        f[i] = np.sum(w * lo) / np.sum(w); W[i] = np.sum(w)
    return f, W

n = [3000, 1500, 600]                                        # vehicles arriving along each approach road
same = [[0.5, 0.3, 0.15, 0.05]] * 3
own = [[0.5, 0.3, 0.15, 0.05], [0.05, 0.15, 0.3, 0.5], [0.1, 0.6, 0.1, 0.2]]
for name, prefs in [("same preferences", same), ("each road its own", own)]:
    N = given_turning_counts(prefs, n, seed=0)
    g, cu, h = hodge(arrival_flow(N))
    print(f"{name:>17} | arrival difference: r2_grad = {g:.4f}, r2_curl = {cu:.4f}")
    f, W = choice_flow(N)
    g, cu, h = hodge(f, W)
    print(f"{'':>17} | choice log-odds   : r2_grad = {g:.4f}, r2_curl = {cu:.4f}, r2_harm = {h:.0e}")
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy,scipy" %}

The arrival difference gives $r^2_{\mathrm{grad}} = 1$ in both cases: it cannot tell them apart. The choice flow is a gradient when every approach road has the same preferences. When the preferences depend on the approach, it has a curl, and the size of the curl measures how much they depend on it. The harmonic part is zero in both, because the only cycles of the complex lie in filled triangles.
