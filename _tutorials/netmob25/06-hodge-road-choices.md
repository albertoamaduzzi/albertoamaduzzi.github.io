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

No function on this page is a black box: every function it calls is printed in full, exactly as it is in the repository, in [section 5](#5-definitions-of-the-functions).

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

The `probability` column divides the same difference by the number of vehicles that went through the intersection in that bin. That number is the same for every pair of the clique.

**The same flow, written with the incidence of the road graph.** Let $$B_0^{e''n} = 1$$ if road $$e''$$ ends at intersection $$n$$, and $$B_0^{ne} = 1$$ if road $$e$$ starts at $$n$$. Then $$M_{e''e} = \sum_n B_0^{e''n}B_0^{ne}$$ is 1 exactly when $$e$$ can follow $$e''$$. Let $$N_{e''e}(t)$$ be the number of moves from $$e''$$ to $$e$$ in the 15-minute bin $$t$$. For two roads $$e, e'$$ that leave the same intersection $$n$$, the `probability` column is

$$
F_{ee'}(t) = \frac{\sum_{e''}\big(M_{e''e}\,N_{e''e}(t) - M_{e''e'}\,N_{e''e'}(t)\big)}{\sum_{e''}\sum_{e'''} M_{e''e'''}\,N_{e''e'''}(t)} ,
$$

positive when $$e$$ is taken more often than $$e'$$ (in the table, the row with `road_i` $$= e'$$ and `road_j` $$= e$$). The numerator is $$A_e(t) - A_{e'}(t)$$, with $$A_e(t) = \sum_{e''} M_{e''e}N_{e''e}(t)$$ the arrivals on $$e$$, and the denominator is $$D_n(t)$$, all the moves through $$n$$. So

$$
F_{ee'}(t) = \frac{A_e(t)}{D_n(t)} - \frac{A_{e'}(t)}{D_n(t)} .
$$

One detail differs between the formula and the code. `_extract_consecutive_transitions` pairs every two consecutive rows of a trip, including two points on the same road ($$j \to j$$). Those pairs enter $$A_j$$ and $$D_n$$, although $$M_{jj} = 0$$. In a file with one row per GPS point they are about half of the pairs; in a file with one row per road crossed they do not occur.

**Checked numerically.** On synthetic random walks over the 8,997 roads of the network, $$F$$ built literally from $$B_0$$ and the project's `probability` column agree to $$7\times10^{-15}$$ when the $$j\to j$$ pairs are counted in both (they differ by up to 10 when the formula leaves them out). Both decompose into $$r^2_{\mathrm{grad}} = 1$$ and $$r^2_{\mathrm{curl}} \approx 10^{-33}$$.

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

Look again at the count: $$c_{ab}(t) = A_b(t) - A_a(t)$$. That **is** a gradient, of the potential $$A(t)$$, before any data enter. Summing over bins keeps it a gradient, of $$\sum_t A(t)$$. Dividing by a number shared by the whole clique keeps it one too: $$F_{ee'}(t)$$ above is the gradient of $$\phi_e(t) = A_e(t)/D_n(t)$$.

The argument is more general. Any flow of the form $$\sum_{e''}\big[g_{e''}(e) - g_{e''}(e')\big]$$, a sum over the approach roads of a difference of numbers attached to each exit, is the gradient of $$\phi_e = \sum_{e''} g_{e''}(e)$$. This includes normalising each approach road separately, $$g_{e''}(e) = N_{e''e}/\sum_{e'''}N_{e''e'''}$$. A curl can appear only if the contribution of an approach road to the pair $$(e, e')$$ is not a difference of a function of $$e$$ and a function of $$e'$$: a ratio of the two counts, or a weight that depends on the pair. Section 3 uses both.

So, for the counts as the project defined them, if every row were present:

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

One intersection with three approach roads and four exits: the complex is $K_4$, with 6 edges and 4 filled triangles. The cell builds $B_1$ and $B_2$ as the project does. It draws turning counts $N(j\to l)$ for two kinds of drivers: in the first case every approach road has the same preferences among the exits, in the second each approach road has its own. It then decomposes the two flows of this page: the project's flow $F$ of section 2, built from $B_0$, and the weighted log-odds of the choices.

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

def project_flow(N):
    """F_ee' of section 2 (the 'probability' column), built literally from B0."""
    B0_in = np.ones((N.shape[0], 1))                        # every approach road ends at the node
    B0_out = np.ones((1, N.shape[1]))                       # every exit starts at it
    M = B0_in @ B0_out                                      # M[e'', e] = sum_n B0[e'', n] B0[n, e]
    A = (M * N).sum(axis=0)                                 # arrivals on each exit
    D = (M * N).sum()                                       # all moves through the node
    return np.array([(A[b] - A[a]) / D for a, b in edges])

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
    g, cu, h = hodge(project_flow(N))
    print(f"{name:>17} | project flow F    : r2_grad = {g:.4f}, r2_curl = {cu:.4f}")
    f, W = choice_flow(N)
    g, cu, h = hodge(f, W)
    print(f"{'':>17} | choice log-odds   : r2_grad = {g:.4f}, r2_curl = {cu:.4f}, r2_harm = {h:.0e}")
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy,scipy" %}

The project's flow $F$ gives $r^2_{\mathrm{grad}} = 1$ in both cases: it cannot tell them apart. The choice flow is a gradient when every approach road has the same preferences. When the preferences depend on the approach, it has a curl, and the size of the curl measures how much they depend on it. The harmonic part is zero in both, because the only cycles of the complex lie in filled triangles.

## 5. Definitions of the functions

Every function called on this page, verbatim from `physycom/netmob25`, branch `markov-hodge-choice-flow`, commit `3d553ed`. Docstrings and comments are kept and nothing is shortened. The groups follow the order in which the pipeline calls them.

### The complex and its operators

<details class="fig-code" markdown="1" id="def-compute-adjacency-pairwise-matrix">
<summary><code>compute_adjacency_pairwise_matrix</code> — <code>scripts/Hodgeroutine/pairwise_network.py</code>, lines 85–204</summary>

{% raw %}
```python
@monitor.track_performance(track_io=False, track_gpu=False)
def compute_adjacency_pairwise_matrix(
    gdf_edges: gpd.GeoDataFrame,
    col_id_edge: str = COL_ID_EDGE,
    col_source: str = COL_SOURCE_EDGES,
    col_target: str = COL_TARGET_EDGES,
) -> pl.DataFrame:
    """
    Compute the directed pairwise adjacency network of roads.

    Two roads l and k are pairwise adjacent (l → k AND k → l are both present)
    if they share the same source node in the primal road graph
    (l.source == k.source).  This is equivalent to there being a common
    predecessor j in the dual graph such that A_{lj} ≠ 0 and A_{kj} ≠ 0
    (j sends flow to both l and k).

    Only pairs with l ≠ k are included.  Both directed orientations (l, k)
    and (k, l) are stored so that the resulting DataFrame represents the full
    undirected adjacency in directed form.

    Parameters
    ----------
    gdf_edges : gpd.GeoDataFrame
        Road network edges.  Required columns:
        - COL_ID_EDGE   : unique road identifier
        - COL_SOURCE_EDGES : primal source node of the road
        - COL_TARGET_EDGES : primal target node of the road
    col_id_edge : str
        Column name for road identifier (default: COL_ID_EDGE).
    col_source : str
        Column name for source node (default: COL_SOURCE_EDGES).
    col_target : str
        Column name for target node (default: COL_TARGET_EDGES).

    Returns
    -------
    pl.DataFrame
        ``df_pairwise_adj`` with columns
        [COL_PAIRWISE_ROAD_I, COL_PAIRWISE_ROAD_J, COL_PAIRWISE_IS_ADJ].
        ``is_adj`` is always True for all stored pairs.

    CALLEDBY: (pairwise_matrix.ipynb)
    """
    # ------------------------------------------------------------------
    # Assertions: verify required columns are present
    # ------------------------------------------------------------------
    assert col_id_edge in gdf_edges.columns, (
        f"[compute_adjacency_pairwise_matrix] Missing column '{col_id_edge}' in gdf_edges. "
        f"Available: {list(gdf_edges.columns)}"
    )
    assert col_source in gdf_edges.columns, (
        f"[compute_adjacency_pairwise_matrix] Missing column '{col_source}' in gdf_edges."
    )
    assert col_target in gdf_edges.columns, (
        f"[compute_adjacency_pairwise_matrix] Missing column '{col_target}' in gdf_edges."
    )

    print(
        f"[compute_adjacency_pairwise_matrix] Building pairwise network "
        f"from {len(gdf_edges)} edges ..."
    )

    # ------------------------------------------------------------------
    # Step 1: group road IDs by their source node
    # (roads l with l.source == node are potential pairwise partners)
    # ------------------------------------------------------------------
    node_to_roads: Dict[object, List] = {}
    for _, row in gdf_edges.iterrows():
        node = row[col_source]
        edge_id = row[col_id_edge]
        if node not in node_to_roads:
            node_to_roads[node] = []
        node_to_roads[node].append(edge_id)

    # ------------------------------------------------------------------
    # Step 2: for each source node, generate all ordered pairs (l, k)
    # with l ≠ k — these are directed pairwise-adjacent pairs
    # ------------------------------------------------------------------
    rows_i: List = []
    rows_j: List = []

    for node, road_list in node_to_roads.items():
        n_roads = len(road_list)
        # Need at least two roads at this node to form a pair
        if n_roads < 2:
            continue
        # Generate all directed pairs (both directions are stored)
        for a in range(n_roads):
            for b in range(n_roads):
                if a != b:
                    rows_i.append(road_list[a])
                    rows_j.append(road_list[b])

    print(
        f"[compute_adjacency_pairwise_matrix] Found {len(rows_i)} "
        f"directed pairwise adjacency entries across "
        f"{sum(1 for v in node_to_roads.values() if len(v) >= 2)} "
        f"shared source nodes."
    )

    # ------------------------------------------------------------------
    # Step 3: assemble output DataFrame
    # ------------------------------------------------------------------
    df_pairwise_adj = pl.DataFrame(
        {
            COL_PAIRWISE_ROAD_I: rows_i,
            COL_PAIRWISE_ROAD_J: rows_j,
            COL_PAIRWISE_IS_ADJ: [True] * len(rows_i),
        }
    )

    # Cast road IDs to Int64 for consistency with the rest of the pipeline
    df_pairwise_adj = df_pairwise_adj.with_columns(
        [
            pl.col(COL_PAIRWISE_ROAD_I).cast(pl.Int64),
            pl.col(COL_PAIRWISE_ROAD_J).cast(pl.Int64),
        ]
    )

    return df_pairwise_adj
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-build-all-operators">
<summary><code>build_all_operators</code> — <code>scripts/Hodgeroutine/simplex_operators.py</code>, lines 685–740</summary>

{% raw %}
```python
def build_all_operators(
    df_pairwise_adj: pl.DataFrame,
) -> Dict:
    """
    Full pipeline: build simplicial complex and all boundary/coboundary
    operators from df_pairwise_adj.

    Returns a dict with keys:
        'node_to_idx'          : dict  road_id → K_0 index
        'edge_to_idx'          : dict  (a,b) → K_1 index
        'tri_to_idx'           : dict  (a,b,c) → K_2 index
        'df_nodes'             : pl.DataFrame  [node_id, node_idx]
        'df_edges'             : pl.DataFrame  [edge_road_a, edge_road_b, edge_idx]
        'df_triangles'         : pl.DataFrame  [tri_road_a, tri_road_b, tri_road_c, tri_idx]
        'df_boundary_simplex_1': pl.DataFrame  COO of B1
        'df_boundary_2'        : pl.DataFrame  COO of B2
        'df_coboundary_1'      : pl.DataFrame  COO of B1^T
        'df_coboundary_2'      : pl.DataFrame  COO of B2^T
        'B1'                   : scipy csr_matrix  (|K_0| × |K_1|)
        'B2'                   : scipy csr_matrix  (|K_1| × |K_2|)
        'n_nodes'              : int
        'n_edges'              : int
        'n_triangles'          : int
    """
    node_to_idx, edge_to_idx, df_nodes, df_edges = build_simplex_indices(df_pairwise_adj)
    tri_to_idx, df_triangles = build_2_simplices(df_pairwise_adj, edge_to_idx)

    (df_boundary_simplex_1,
     df_boundary_2,
     df_coboundary_1,
     df_coboundary_2) = build_boundary_operators(node_to_idx, edge_to_idx, tri_to_idx)

    n_nodes     = len(node_to_idx)
    n_edges     = len(edge_to_idx)
    n_triangles = len(tri_to_idx)

    B1 = to_sparse(df_boundary_simplex_1, shape=(n_nodes, n_edges))
    B2 = to_sparse(df_boundary_2,         shape=(n_edges, n_triangles))

    return {
        "node_to_idx":           node_to_idx,
        "edge_to_idx":           edge_to_idx,
        "tri_to_idx":            tri_to_idx,
        "df_nodes":              df_nodes,
        "df_edges":              df_edges,
        "df_triangles":          df_triangles,
        "df_boundary_simplex_1": df_boundary_simplex_1,
        "df_boundary_2":         df_boundary_2,
        "df_coboundary_1":       df_coboundary_1,
        "df_coboundary_2":       df_coboundary_2,
        "B1":                    B1,
        "B2":                    B2,
        "n_nodes":               n_nodes,
        "n_edges":               n_edges,
        "n_triangles":           n_triangles,
    }
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-build-simplex-indices">
<summary><code>build_simplex_indices</code> — <code>scripts/Hodgeroutine/simplex_operators.py</code>, lines 109–170</summary>

{% raw %}
```python
def build_simplex_indices(
    df_pairwise_adj: pl.DataFrame,
) -> Tuple[
    Dict[int, int],           # node_to_idx
    Dict[Tuple[int,int], int], # edge_to_idx  (canonical: a<b)
    pl.DataFrame,              # df_nodes   (node_id, node_idx)
    pl.DataFrame,              # df_edges   (edge_road_a, edge_road_b, edge_idx)
]:
    """
    Extract sorted index maps for 0- and 1-simplices from df_pairwise_adj.

    The undirected 1-simplex for an adjacency pair (i, j) is stored
    canonically as (min(i,j), max(i,j)).

    Parameters
    ----------
    df_pairwise_adj : pl.DataFrame
        Columns: [road_i, road_j, is_adj].  Only rows with is_adj == True
        are used.

    Returns
    -------
    node_to_idx : dict  road_id → 0-simplex index
    edge_to_idx : dict  (road_a, road_b) with a<b → 1-simplex index
    df_nodes    : pl.DataFrame  [node_id, node_idx]
    df_edges    : pl.DataFrame  [edge_road_a, edge_road_b, edge_idx]
    """
    adj = df_pairwise_adj.filter(pl.col(COL_PAIRWISE_IS_ADJ))

    # Collect all unique road ids (nodes = 0-simplices)
    road_ids: set[int] = set(
        adj[COL_PAIRWISE_ROAD_I].to_list()
    ) | set(adj[COL_PAIRWISE_ROAD_J].to_list())
    sorted_road_ids = sorted(road_ids)
    node_to_idx: Dict[int, int] = {rid: idx for idx, rid in enumerate(sorted_road_ids)}

    # Collect unique canonical edges (1-simplices)
    edge_set: set[Tuple[int, int]] = set()
    for ri, rj in zip(adj[COL_PAIRWISE_ROAD_I].to_list(),
                       adj[COL_PAIRWISE_ROAD_J].to_list()):
        a, b = (ri, rj) if ri < rj else (rj, ri)
        edge_set.add((a, b))
    sorted_edges = sorted(edge_set)
    edge_to_idx: Dict[Tuple[int, int], int] = {
        e: idx for idx, e in enumerate(sorted_edges)
    }

    df_nodes = pl.DataFrame({
        COL_NODE_ID:  sorted_road_ids,
        COL_NODE_IDX: list(range(len(sorted_road_ids))),
    })
    df_edges = pl.DataFrame({
        COL_EDGE_ROAD_A: [e[0] for e in sorted_edges],
        COL_EDGE_ROAD_B: [e[1] for e in sorted_edges],
        COL_EDGE_IDX:    list(range(len(sorted_edges))),
    })

    logger.info(
        "Simplices — K_0: %d nodes,  K_1: %d edges",
        len(sorted_road_ids), len(sorted_edges),
    )
    return node_to_idx, edge_to_idx, df_nodes, df_edges
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-build-2-simplices">
<summary><code>build_2_simplices</code> — <code>scripts/Hodgeroutine/simplex_operators.py</code>, lines 173–245</summary>

{% raw %}
```python
def build_2_simplices(
    df_pairwise_adj: pl.DataFrame,
    edge_to_idx: Optional[Dict[Tuple[int, int], int]] = None,
) -> Tuple[
    Dict[Tuple[int, int, int], int],  # tri_to_idx
    pl.DataFrame,                      # df_triangles
]:
    """
    Find all 2-simplices (triangles) in the pairwise adjacency graph.

    A triangle is a set {a, b, c} such that (a,b), (a,c) and (b,c) are all
    pairwise-adjacent.  Canonical orientation: a < b < c.

    This is equivalent (given the semantics of the pairwise network) to
    three roads that all share the same primal source node, but here it is
    derived purely from the graph structure so it can be applied to any
    df_pairwise_adj.

    Parameters
    ----------
    df_pairwise_adj : pl.DataFrame
        Columns: [road_i, road_j, is_adj].
    edge_to_idx : optional dict
        If provided, only triangles whose edges are all in edge_to_idx are
        included (consistency check).

    Returns
    -------
    tri_to_idx  : dict  (a,b,c) → 2-simplex index
    df_triangles: pl.DataFrame  [tri_road_a, tri_road_b, tri_road_c, tri_idx]
    """
    adj = df_pairwise_adj.filter(pl.col(COL_PAIRWISE_IS_ADJ))

    # Build adjacency sets  node → set of neighbors (undirected)
    neighbors: Dict[int, set] = defaultdict(set)
    for ri, rj in zip(adj[COL_PAIRWISE_ROAD_I].to_list(),
                       adj[COL_PAIRWISE_ROAD_J].to_list()):
        neighbors[ri].add(rj)
        neighbors[rj].add(ri)

    # Enumerate triangles:  for each canonical edge (a,b) with a<b,
    # the triangle (a,b,c) exists iff c ∈ neighbors(a) ∩ neighbors(b) with c > b.
    triangles: List[Tuple[int, int, int]] = []
    for a, nb_a in neighbors.items():
        for b in nb_a:
            if b <= a:
                continue
            # Common neighbors strictly greater than b → canonical a<b<c
            for c in nb_a & neighbors[b]:
                if c <= b:
                    continue
                tri = (a, b, c)
                if edge_to_idx is not None:
                    # sanity: all three edges must be indexed
                    if (a, b) not in edge_to_idx or \
                       (a, c) not in edge_to_idx or \
                       (b, c) not in edge_to_idx:
                        continue
                triangles.append(tri)

    triangles.sort()
    tri_to_idx: Dict[Tuple[int, int, int], int] = {
        t: idx for idx, t in enumerate(triangles)
    }
    df_triangles = pl.DataFrame({
        COL_TRI_ROAD_A: [t[0] for t in triangles],
        COL_TRI_ROAD_B: [t[1] for t in triangles],
        COL_TRI_ROAD_C: [t[2] for t in triangles],
        COL_TRI_IDX:    list(range(len(triangles))),
    })

    logger.info("Simplices — K_2: %d triangles", len(triangles))
    return tri_to_idx, df_triangles
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-build-boundary-operators">
<summary><code>build_boundary_operators</code> — <code>scripts/Hodgeroutine/simplex_operators.py</code>, lines 252–358</summary>

{% raw %}
```python
def build_boundary_operators(
    node_to_idx: Dict[int, int],
    edge_to_idx: Dict[Tuple[int, int], int],
    tri_to_idx:  Dict[Tuple[int, int, int], int],
) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Build the boundary and coboundary operator DataFrames.

    Boundary operators
    ------------------
    B1 : |K_0| × |K_1|
        B1[node(a), edge(a,b)] = -1   (a is tail)
        B1[node(b), edge(a,b)] = +1   (b is head)

    B2 : |K_1| × |K_2|
        For canonical triangle (a<b<c):  ∂(a,b,c) = (b,c) - (a,c) + (a,b)
        B2[edge(a,b), tri] = +1
        B2[edge(a,c), tri] = -1
        B2[edge(b,c), tri] = +1

    Coboundary operators are the transposes (row_idx ↔ col_idx).

    Returns
    -------
    df_boundary_simplex_1 : COO of B1   columns [row_idx, col_idx, value, node_id, edge_road_a, edge_road_b]
    df_boundary_2         : COO of B2   columns [row_idx, col_idx, value, edge_road_a, edge_road_b, tri_road_a, tri_road_b, tri_road_c]
    df_coboundary_1       : COO of B1^T columns [row_idx, col_idx, value, edge_road_a, edge_road_b, node_id]
    df_coboundary_2       : COO of B2^T columns [row_idx, col_idx, value, tri_road_a, tri_road_b, tri_road_c, edge_road_a, edge_road_b]
    """
    # ------------------------------------------------------------------
    # B1: boundary of 1-simplices
    # ------------------------------------------------------------------
    b1_rows, b1_cols, b1_vals = [], [], []
    b1_node_ids, b1_ea, b1_eb = [], [], []

    for (a, b), e_idx in edge_to_idx.items():
        a_idx = node_to_idx[a]
        b_idx = node_to_idx[b]
        # tail a → -1
        b1_rows.append(a_idx);  b1_cols.append(e_idx);  b1_vals.append(-1)
        b1_node_ids.append(a);  b1_ea.append(a);        b1_eb.append(b)
        # head b → +1
        b1_rows.append(b_idx);  b1_cols.append(e_idx);  b1_vals.append(+1)
        b1_node_ids.append(b);  b1_ea.append(a);        b1_eb.append(b)

    df_boundary_simplex_1 = pl.DataFrame({
        COL_ROW_IDX:     b1_rows,
        COL_COL_IDX:     b1_cols,
        COL_VALUE:       b1_vals,
        COL_NODE_ID:     b1_node_ids,
        COL_EDGE_ROAD_A: b1_ea,
        COL_EDGE_ROAD_B: b1_eb,
    })

    # ------------------------------------------------------------------
    # B2: boundary of 2-simplices
    # ------------------------------------------------------------------
    b2_rows, b2_cols, b2_vals = [], [], []
    b2_ea, b2_eb = [], []
    b2_ta, b2_tb, b2_tc = [], [], []

    for (a, b, c), t_idx in tri_to_idx.items():
        e_ab = edge_to_idx[(a, b)]
        e_ac = edge_to_idx[(a, c)]
        e_bc = edge_to_idx[(b, c)]

        # ∂(a,b,c) = (b,c) - (a,c) + (a,b)
        # edge(a,b) → +1
        b2_rows.append(e_ab); b2_cols.append(t_idx); b2_vals.append(+1)
        b2_ea.append(a); b2_eb.append(b); b2_ta.append(a); b2_tb.append(b); b2_tc.append(c)
        # edge(a,c) → -1
        b2_rows.append(e_ac); b2_cols.append(t_idx); b2_vals.append(-1)
        b2_ea.append(a); b2_eb.append(c); b2_ta.append(a); b2_tb.append(b); b2_tc.append(c)
        # edge(b,c) → +1
        b2_rows.append(e_bc); b2_cols.append(t_idx); b2_vals.append(+1)
        b2_ea.append(b); b2_eb.append(c); b2_ta.append(a); b2_tb.append(b); b2_tc.append(c)

    df_boundary_2 = pl.DataFrame({
        COL_ROW_IDX:     b2_rows,
        COL_COL_IDX:     b2_cols,
        COL_VALUE:       b2_vals,
        COL_EDGE_ROAD_A: b2_ea,
        COL_EDGE_ROAD_B: b2_eb,
        COL_TRI_ROAD_A:  b2_ta,
        COL_TRI_ROAD_B:  b2_tb,
        COL_TRI_ROAD_C:  b2_tc,
    })

    # ------------------------------------------------------------------
    # Coboundary operators  =  transposes (swap row ↔ col)
    # ------------------------------------------------------------------
    df_coboundary_1 = df_boundary_simplex_1.rename({
        COL_ROW_IDX: COL_COL_IDX, COL_COL_IDX: COL_ROW_IDX,
    }).select([COL_ROW_IDX, COL_COL_IDX, COL_VALUE,
               COL_EDGE_ROAD_A, COL_EDGE_ROAD_B, COL_NODE_ID])

    df_coboundary_2 = df_boundary_2.rename({
        COL_ROW_IDX: COL_COL_IDX, COL_COL_IDX: COL_ROW_IDX,
    }).select([COL_ROW_IDX, COL_COL_IDX, COL_VALUE,
               COL_TRI_ROAD_A, COL_TRI_ROAD_B, COL_TRI_ROAD_C,
               COL_EDGE_ROAD_A, COL_EDGE_ROAD_B])

    logger.info(
        "Boundary B1: %d nonzeros  |  B2: %d nonzeros",
        len(df_boundary_simplex_1), len(df_boundary_2),
    )
    return df_boundary_simplex_1, df_boundary_2, df_coboundary_1, df_coboundary_2
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-to-sparse">
<summary><code>to_sparse</code> — <code>scripts/Hodgeroutine/simplex_operators.py</code>, lines 365–384</summary>

{% raw %}
```python
def to_sparse(
    df_coo: pl.DataFrame,
    shape: Tuple[int, int],
) -> csr_matrix:
    """
    Convert a COO-format boundary/coboundary DataFrame to a scipy CSR matrix.

    Parameters
    ----------
    df_coo  : pl.DataFrame with at least columns [row_idx, col_idx, value]
    shape   : (n_rows, n_cols) of the dense matrix

    Returns
    -------
    scipy.sparse.csr_matrix
    """
    rows = df_coo[COL_ROW_IDX].to_numpy()
    cols = df_coo[COL_COL_IDX].to_numpy()
    vals = df_coo[COL_VALUE].cast(pl.Float64).to_numpy()
    return csr_matrix((vals, (rows, cols)), shape=shape)
```
{% endraw %}
</details>

### The flow

<details class="fig-code" markdown="1" id="def-compute-pairwise-matrix-from-transition-in-time">
<summary><code>compute_pairwise_matrix_from_transition_in_time</code> — <code>scripts/Hodgeroutine/weighted_pairwise_matrix.py</code>, lines 454–660</summary>

{% raw %}
```python
@monitor.track_performance(track_io=False, track_gpu=False)
def compute_pairwise_matrix_from_transition_in_time(
    df_shortest_paths: pl.DataFrame,
    gdf_edges: gpd.GeoDataFrame,
    col_traj_id: str = COL_GLOBAL_TRAJ_ID,
    col_edge_id: str = COL_ID_EDGE,
    col_timestamp: str = COL_FILTERED_TRAJS_TIMESTAMP,
    col_source: str = COL_SOURCE_EDGES,
    col_target: str = COL_TARGET_EDGES,
    col_time_interval: str = COL_TIME_INTERVAL,
    delta_t_minutes: int = DELTA_T_MINUTES,
    flow_definition: str = "choice",
    pseudocount: float = 0.5,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """
    Compute the antisymmetric weighted pairwise matrix from observed
    road-level transitions in trajectory data.

    For each consecutive pair of roads (j → l) visited by any trajectory
    in time interval t, and for every pairwise partner k of l
    (k.source == l.source, k ≠ l, k ≠ j):

        pairwise_count[k, l, t] += 1   (l was chosen, k was available)
        pairwise_count[l, k, t] -= 1   (antisymmetric counter-entry)

    The probability for pair (k, l) at time t is:

        probability[k, l, t] = count[k, l, t]
                                / sum_{j : j.target == l.source} transited[j, t]

    Parameters
    ----------
    df_shortest_paths : pl.DataFrame
        Reconstructed trajectory data with at least:
        - COL_GLOBAL_TRAJ_ID      : trajectory identifier
        - COL_ID_EDGE             : road identifier (visited road at each step)
        - COL_FILTERED_TRAJS_TIMESTAMP : Unix timestamp in seconds for each visit
        If COL_TIME_INTERVAL is already present it is used directly; otherwise
        it is computed from COL_FILTERED_TRAJS_TIMESTAMP.
    gdf_edges : gpd.GeoDataFrame
        Road network edges.  Required columns: COL_ID_EDGE, COL_SOURCE_EDGES,
        COL_TARGET_EDGES.
    col_traj_id, col_edge_id, col_timestamp : str
        Column name overrides for df_shortest_paths.
    col_source, col_target : str
        Column name overrides for gdf_edges.
    col_time_interval : str
        Name of the time-bin column.
    delta_t_minutes : int
        Bin width in minutes (used only if col_time_interval not already
        present in df_shortest_paths).
    flow_definition : {"choice", "arrival_difference"}
        "choice" (default): log-odds of the observed turning choices,
        _compute_choice_pairwise_flow; adds the columns choice_log_odds and
        choice_weight. "arrival_difference": the former count A_l - A_k,
        a gradient by construction.
    pseudocount : float
        Added to the turning counts in the log-odds ("choice" only).

    Returns
    -------
    df_pairwise_weighted_matrix : pl.DataFrame
        Columns:
        [road_i, road_j, count, probability, time_interval_15min]
        ``count`` is antisymmetric; positive means road_j was chosen when
        road_i was the alternative.

    df_transited_people : pl.DataFrame
        Columns: [road_j, count, time_interval_15min]
        Number of transitions departing from road_j per time interval.

    CALLEDBY: (pairwise_matrix.ipynb)
    """
    # ------------------------------------------------------------------
    # Input assertions
    # ------------------------------------------------------------------
    assert col_traj_id in df_shortest_paths.columns, (
        f"[compute_pairwise_matrix_from_transition_in_time] "
        f"Missing column '{col_traj_id}' in df_shortest_paths. "
        f"Available: {df_shortest_paths.columns}"
    )
    assert col_edge_id in df_shortest_paths.columns, (
        f"[compute_pairwise_matrix_from_transition_in_time] "
        f"Missing column '{col_edge_id}' in df_shortest_paths."
    )
    assert col_timestamp in df_shortest_paths.columns or col_time_interval in df_shortest_paths.columns, (
        f"[compute_pairwise_matrix_from_transition_in_time] "
        f"Neither '{col_timestamp}' nor '{col_time_interval}' found in df_shortest_paths."
    )
    assert col_source in gdf_edges.columns, (
        f"[compute_pairwise_matrix_from_transition_in_time] "
        f"Missing column '{col_source}' in gdf_edges."
    )
    assert col_target in gdf_edges.columns, (
        f"[compute_pairwise_matrix_from_transition_in_time] "
        f"Missing column '{col_target}' in gdf_edges."
    )

    _STEPS = [
        "time_interval",
        "road_topology",
        "transitions",
        "arrival_counts",
        "transited_people",
        "pairwise_counts",
        "probabilities",
    ]

    with tqdm(total=len(_STEPS), desc="pairwise_matrix", unit="step") as pbar:

        # ------------------------------------------------------------------
        # Step 1: ensure time interval column is present
        # ------------------------------------------------------------------
        pbar.set_postfix(step="time_interval")
        if col_time_interval not in df_shortest_paths.columns:
            logger.info("Step 1 — binning timestamps into %d-min intervals ...", delta_t_minutes)
            df_sp = add_time_bin_columns(
                df_shortest_paths,
                timestamp_col=col_timestamp,
                delta_t_minutes=delta_t_minutes,
                time_interval_col=col_time_interval,
                bin_index_col="_bin_idx_drop",
                hour_col="_bin_h_drop",
                minute_col="_bin_m_drop",
            ).drop(["_bin_idx_drop", "_bin_h_drop", "_bin_m_drop"])
        else:
            logger.info("Step 1 — column '%s' already present, skipping binning.", col_time_interval)
            df_sp = df_shortest_paths
        df_sp = df_sp.with_columns(pl.col(col_edge_id).cast(pl.Int64))
        pbar.update(1)

        # ------------------------------------------------------------------
        # Step 2: build road topology
        # ------------------------------------------------------------------
        pbar.set_postfix(step="road_topology")
        logger.info("Step 2 — building road topology DataFrame (%d roads) ...", len(gdf_edges))
        df_topology = _build_road_topology(gdf_edges, col_edge_id, col_source, col_target)
        pbar.update(1)

        # ------------------------------------------------------------------
        # Step 3: extract consecutive transitions
        # ------------------------------------------------------------------
        pbar.set_postfix(step="transitions")
        logger.info("Step 3 — extracting consecutive road transitions ...")
        df_transitions = _extract_consecutive_transitions(
            df_sp, col_traj_id, col_edge_id, col_timestamp, col_time_interval
        )
        logger.info("  → %d valid consecutive transitions.", len(df_transitions))
        pbar.update(1)

        # ------------------------------------------------------------------
        # Step 4: arrival counts per (road, time)
        # ------------------------------------------------------------------
        pbar.set_postfix(step="arrival_counts")
        logger.info("Step 4 — computing arrival counts ...")
        arrivals = _compute_arrival_counts(df_transitions)
        logger.info("  → %d (road, time) arrival entries.", len(arrivals))
        pbar.update(1)

        # ------------------------------------------------------------------
        # Step 5: transited people (departures per road per time)
        # ------------------------------------------------------------------
        pbar.set_postfix(step="transited_people")
        logger.info("Step 5 — computing transited people ...")
        df_transited_people = _compute_transited_people(df_transitions)
        logger.info("  → %d (road_j, time) departure entries.", len(df_transited_people))
        pbar.update(1)

        # ------------------------------------------------------------------
        # Step 6: directed pairwise counts via Polars joins
        # ------------------------------------------------------------------
        pbar.set_postfix(step="pairwise_counts")
        if flow_definition == "choice":
            logger.info("Step 6 — pairwise flow from the turning choices (log-odds) ...")
            df_pairwise_counts = _compute_choice_pairwise_flow(
                df_transitions, df_topology, pseudocount=pseudocount
            )
        elif flow_definition == "arrival_difference":
            logger.info("Step 6 — computing directed pairwise counts (self-join + arrival diff) ...")
            df_pairwise_counts = _compute_directed_pairwise_counts(df_topology, arrivals)
        else:
            raise ValueError(f"unknown flow_definition {flow_definition!r}")
        logger.info("  → %d non-zero (road_i, road_j, time) count entries.", len(df_pairwise_counts))
        pbar.update(1)

        # ------------------------------------------------------------------
        # Step 7: normalise to probabilities
        # ------------------------------------------------------------------
        pbar.set_postfix(step="probabilities")
        logger.info("Step 7 — attaching pairwise probabilities ...")
        df_pairwise_weighted_matrix = _attach_pairwise_probabilities(
            df_pairwise_counts, df_transited_people, df_topology
        )
        logger.info(
            "  → %d rows in df_pairwise_weighted_matrix.", len(df_pairwise_weighted_matrix)
        )
        pbar.update(1)
        pbar.set_postfix(step="done")

    logger.info(
        "compute_pairwise_matrix_from_transition_in_time done. "
        "df_pairwise_weighted_matrix: %d rows | df_transited_people: %d rows",
        len(df_pairwise_weighted_matrix),
        len(df_transited_people),
    )

    return df_pairwise_weighted_matrix, df_transited_people
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-build-road-topology">
<summary><code>_build_road_topology</code> — <code>scripts/Hodgeroutine/weighted_pairwise_matrix.py</code>, lines 137–153</summary>

{% raw %}
```python
def _build_road_topology(
    gdf_edges: gpd.GeoDataFrame,
    col_id_edge: str,
    col_source: str,
    col_target: str,
) -> pl.DataFrame:
    """
    Build a Polars DataFrame with columns [road, source, target] from gdf_edges.
    Uses numpy to avoid iterrows overhead.

    CALLEDBY: (compute_pairwise_matrix_from_transition_in_time)
    """
    return pl.DataFrame({
        "road":   pl.Series(gdf_edges[col_id_edge].to_numpy()).cast(pl.Int64),
        "source": pl.Series(gdf_edges[col_source].to_numpy()),
        "target": pl.Series(gdf_edges[col_target].to_numpy()),
    })
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-extract-consecutive-transitions">
<summary><code>_extract_consecutive_transitions</code> — <code>scripts/Hodgeroutine/weighted_pairwise_matrix.py</code>, lines 156–183</summary>

{% raw %}
```python
def _extract_consecutive_transitions(
    df_sp: pl.DataFrame,
    col_traj_id: str,
    col_edge_id: str,
    col_timestamp: str,
    col_time_interval: str,
) -> pl.DataFrame:
    """
    Sort trajectories and extract consecutive road-to-road transitions.

    Returns a DataFrame with columns [_road_j, _road_l, _time_interval]
    where _road_j is the predecessor road and _road_l is the chosen successor.

    CALLEDBY: (compute_pairwise_matrix_from_transition_in_time)
    """
    df_sp_sorted = df_sp.sort([col_traj_id, col_timestamp])
    return (
        df_sp_sorted
        .with_columns([
            pl.col(col_edge_id).alias("_road_j"),
            pl.col(col_edge_id).shift(-1).over(col_traj_id).alias("_road_l"),
            pl.col(col_traj_id).shift(-1).over(col_traj_id).alias("_traj_id_next"),
            pl.col(col_time_interval).alias("_time_interval"),
        ])
        .filter(pl.col("_traj_id_next") == pl.col(col_traj_id))
        .filter(pl.col("_road_l").is_not_null())
        .select(["_road_j", "_road_l", "_time_interval"])
    )
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-compute-arrival-counts">
<summary><code>_compute_arrival_counts</code> — <code>scripts/Hodgeroutine/weighted_pairwise_matrix.py</code>, lines 186–198</summary>

{% raw %}
```python
def _compute_arrival_counts(df_transitions: pl.DataFrame) -> pl.DataFrame:
    """
    Count arrivals per (road_l, time_interval).

    Returns columns [_road_l, _time_interval, _arrivals].

    CALLEDBY: (compute_pairwise_matrix_from_transition_in_time)
    """
    return (
        df_transitions
        .group_by(["_road_l", "_time_interval"])
        .agg(pl.len().alias("_arrivals"))
    )
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-compute-transited-people">
<summary><code>_compute_transited_people</code> — <code>scripts/Hodgeroutine/weighted_pairwise_matrix.py</code>, lines 201–215</summary>

{% raw %}
```python
def _compute_transited_people(df_transitions: pl.DataFrame) -> pl.DataFrame:
    """
    Count departures per (road_j, time_interval).

    Returns columns [COL_PAIRWISE_ROAD_J, COL_TRANSITED_COUNT, COL_TIME_INTERVAL].

    CALLEDBY: (compute_pairwise_matrix_from_transition_in_time)
    """
    return (
        df_transitions
        .group_by(["_road_j", "_time_interval"])
        .agg(pl.len().alias(COL_TRANSITED_COUNT))
        .rename({"_road_j": COL_PAIRWISE_ROAD_J, "_time_interval": COL_TIME_INTERVAL})
        .with_columns(pl.col(COL_PAIRWISE_ROAD_J).cast(pl.Int64))
    )
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-compute-directed-pairwise-counts">
<summary><code>_compute_directed_pairwise_counts</code> — <code>scripts/Hodgeroutine/weighted_pairwise_matrix.py</code>, lines 218–282</summary>

{% raw %}
```python
def _compute_directed_pairwise_counts(
    df_topology: pl.DataFrame,
    arrivals: pl.DataFrame,
) -> pl.DataFrame:
    """
    Compute antisymmetric pairwise counts via Polars self-join + arrival difference.

    Key identity: for pairwise partners (k=road_i, l=road_j) sharing the same
    source node, count[k, l, t] = arrivals[l, t] - arrivals[k, t].

    WARNING: a difference of a function of the roads is a gradient whatever
    the data: the Hodge decomposition of this flow returns 100% gradient,
    phi = arrivals centred within each intersection, and zero curl up to
    the rows that are missing. Kept for comparison; the default flow is
    _compute_choice_pairwise_flow.

    Returns columns [_road_i, _road_j, COL_PAIRWISE_COUNT, COL_TIME_INTERVAL]
    with zero-count pairs already filtered out.

    CALLEDBY: (compute_pairwise_matrix_from_transition_in_time)
    """
    df_pairs = (
        df_topology.select(["road", "source"])
        .join(df_topology.select(["road", "source"]), on="source", suffix="_r")
        .filter(pl.col("road") != pl.col("road_r"))
        .select([
            pl.col("road").alias("_road_i"),
            pl.col("road_r").alias("_road_j"),
        ])
    )

    # Every (pair, time bin) in which at least ONE of the two roads has
    # arrivals. The former version joined road_j's arrivals with how="inner",
    # so a pair whose road_j had no arrivals in a bin was dropped even when
    # road_i had some; together with the canonical (a<b) filter downstream
    # this removed one orientation of some pairs and produced a spurious
    # curl. Note that this flow is a gradient by construction anyway
    # (count = A_j - A_i): prefer flow_definition="choice".
    times = arrivals.select("_time_interval").unique()
    return (
        df_pairs
        .join(times, how="cross")
        .join(
            arrivals.rename({"_road_l": "_road_j", "_arrivals": "_arr_j"}),
            on=["_road_j", "_time_interval"],
            how="left",
        )
        .join(
            arrivals.rename({"_road_l": "_road_i", "_arrivals": "_arr_i"}),
            on=["_road_i", "_time_interval"],
            how="left",
        )
        # pl.len() is UInt32: cast before subtracting, or A_j - A_i < 0 wraps
        # around to ~4.29e9 instead of becoming negative.
        .with_columns(
            pl.col("_arr_i").fill_null(0).cast(pl.Int64),
            pl.col("_arr_j").fill_null(0).cast(pl.Int64),
        )
        .with_columns(
            (pl.col("_arr_j") - pl.col("_arr_i")).alias(COL_PAIRWISE_COUNT)
        )
        .filter(pl.col(COL_PAIRWISE_COUNT) != 0)
        .rename({"_time_interval": COL_TIME_INTERVAL})
        .select(["_road_i", "_road_j", COL_PAIRWISE_COUNT, COL_TIME_INTERVAL])
    )
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-compute-choice-pairwise-flow">
<summary><code>_compute_choice_pairwise_flow</code> — <code>scripts/Hodgeroutine/weighted_pairwise_matrix.py</code>, lines 285–387</summary>

{% raw %}
```python
def _compute_choice_pairwise_flow(
    df_transitions: pl.DataFrame,
    df_topology: pl.DataFrame,
    pseudocount: float = 0.5,
) -> pl.DataFrame:
    """
    Pairwise flow built from the CHOICES made at each intersection.

    A vehicle on road j reaches the node v = target(j) and chooses one of the
    exits k with source(k) == v. For every predecessor j, time bin t and pair
    of exits (k, l) of v, the observed turning counts N(j->k, t), N(j->l, t)
    give one comparison "l against k" with log-odds

        lo_j(k, l, t) = log( (N(j->l,t) + a) / (N(j->k,t) + a) ),   a = pseudocount,

    resting on w_j = N(j->k,t) + N(j->l,t) vehicles. The flow is the weighted
    mean over the predecessors (HodgeRank, Jiang et al. 2011):

        f(k, l, t) = sum_j w_j lo_j / sum_j w_j,      weight W(k, l, t) = sum_j w_j.

    Unlike count = A_l - A_k, this is NOT a gradient by construction: it is
    one only if the odds of l against k are the same whatever road the
    vehicles come from. The curl measures how much the preference between two
    exits depends on the approach road (turn restrictions, lanes, routes).

    Moves j -> l where l does not start at target(j) (gaps in the map
    matching) are not choices between exits and are ignored.

    Returns both orientations, columns
    [_road_i, _road_j, COL_PAIRWISE_COUNT, COL_TIME_INTERVAL,
     choice_log_odds, choice_weight]
    with COL_PAIRWISE_COUNT = sum_j (N(j->l) - N(j->k)) over the same
    comparisons (kept for compatibility).

    CALLEDBY: (compute_pairwise_matrix_from_transition_in_time)
    """
    # df_transitions is either one row per move, or turning counts already
    # aggregated (e.g. summed over several days) in a column "_n".
    if "_n" in df_transitions.columns:
        turns = (
            df_transitions
            .group_by(["_road_j", "_road_l", "_time_interval"])
            .agg(pl.col("_n").sum())
        )
    else:
        turns = (
            df_transitions
            .group_by(["_road_j", "_road_l", "_time_interval"])
            .agg(pl.len().alias("_n"))
        )
    # predecessors seen in each bin, and the node they lead to
    pred = (
        turns.select(["_road_j", "_time_interval"]).unique()
        .join(
            df_topology.select([pl.col("road").alias("_road_j"), pl.col("target").alias("_node")]),
            on="_road_j", how="inner",
        )
    )
    exits = df_topology.select([pl.col("road").alias("_exit"), pl.col("source").alias("_node")])
    # all exits available after each predecessor, with the observed counts (0 if never taken)
    options = (
        pred.join(exits, on="_node", how="inner")
        .join(
            turns.rename({"_road_l": "_exit"}),
            on=["_road_j", "_exit", "_time_interval"], how="left",
        )
        .with_columns(pl.col("_n").fill_null(0).cast(pl.Float64))
        .select(["_road_j", "_time_interval", "_exit", "_n"])
    )
    a = float(pseudocount)
    comp = (
        options.join(options, on=["_road_j", "_time_interval"], suffix="_l")
        .filter(pl.col("_exit") < pl.col("_exit_l"))
        .with_columns((pl.col("_n") + pl.col("_n_l")).alias("_w"))
        .filter(pl.col("_w") > 0)
        .with_columns(
            ((pl.col("_n_l") + a) / (pl.col("_n") + a)).log().alias("_lo"),
            (pl.col("_n_l") - pl.col("_n")).alias("_diff"),
        )
        .group_by(["_exit", "_exit_l", "_time_interval"])
        .agg(
            ((pl.col("_w") * pl.col("_lo")).sum() / pl.col("_w").sum()).alias("choice_log_odds"),
            pl.col("_w").sum().alias("choice_weight"),
            pl.col("_diff").sum().alias(COL_PAIRWISE_COUNT),
        )
    )
    fwd = comp.select([
        pl.col("_exit").cast(pl.Int64).alias("_road_i"),
        pl.col("_exit_l").cast(pl.Int64).alias("_road_j"),
        pl.col(COL_PAIRWISE_COUNT),
        pl.col("_time_interval").alias(COL_TIME_INTERVAL),
        pl.col("choice_log_odds"),
        pl.col("choice_weight"),
    ])
    bwd = fwd.select([
        pl.col("_road_j").alias("_road_i"),
        pl.col("_road_i").alias("_road_j"),
        (-pl.col(COL_PAIRWISE_COUNT)).alias(COL_PAIRWISE_COUNT),
        pl.col(COL_TIME_INTERVAL),
        (-pl.col("choice_log_odds")).alias("choice_log_odds"),
        pl.col("choice_weight"),
    ])
    return pl.concat([fwd, bwd])
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-attach-pairwise-probabilities">
<summary><code>_attach_pairwise_probabilities</code> — <code>scripts/Hodgeroutine/weighted_pairwise_matrix.py</code>, lines 390–451</summary>

{% raw %}
```python
def _attach_pairwise_probabilities(
    df_pairwise_counts: pl.DataFrame,
    df_transited_people: pl.DataFrame,
    df_topology: pl.DataFrame,
) -> pl.DataFrame:
    """
    Normalise pairwise counts to probabilities.

    denominator[(l.source, t)] = sum of departures from roads j with
    j.target == l.source in time t.

    Returns the final [road_i, road_j, count, probability, time_interval] table.

    CALLEDBY: (compute_pairwise_matrix_from_transition_in_time)
    """
    node_time_total = (
        df_transited_people
        .join(
            df_topology.select(["road", "target"]).rename({"road": COL_PAIRWISE_ROAD_J}),
            on=COL_PAIRWISE_ROAD_J,
            how="left",
        )
        .group_by(["target", COL_TIME_INTERVAL])
        .agg(pl.sum(COL_TRANSITED_COUNT).alias("_denom"))
    )

    road_source_lkp = df_topology.select(["road", "source"]).rename({"road": COL_PAIRWISE_ROAD_J})

    df_out = (
        df_pairwise_counts
        .rename({"_road_i": COL_PAIRWISE_ROAD_I, "_road_j": COL_PAIRWISE_ROAD_J})
        .join(road_source_lkp, on=COL_PAIRWISE_ROAD_J, how="left")
        .join(
            node_time_total.rename({"target": "source"}),
            on=["source", COL_TIME_INTERVAL],
            how="left",
        )
        .with_columns(
            pl.when(pl.col("_denom").is_not_null() & (pl.col("_denom") > 0))
            .then(pl.col(COL_PAIRWISE_COUNT).cast(pl.Float64) / pl.col("_denom"))
            .otherwise(float("nan"))
            .alias(COL_PAIRWISE_PROBABILITY)
        )
        .drop(["source", "_denom"])
        .select([
            COL_PAIRWISE_ROAD_I,
            COL_PAIRWISE_ROAD_J,
            COL_PAIRWISE_COUNT,
            COL_PAIRWISE_PROBABILITY,
            COL_TIME_INTERVAL,
        ] + [c for c in ("choice_log_odds", "choice_weight") if c in df_pairwise_counts.columns])
    )

    if df_out.is_empty():
        return pl.DataFrame({
            COL_PAIRWISE_ROAD_I:    pl.Series([], dtype=pl.Int64),
            COL_PAIRWISE_ROAD_J:    pl.Series([], dtype=pl.Int64),
            COL_PAIRWISE_COUNT:     pl.Series([], dtype=pl.Int64),
            COL_PAIRWISE_PROBABILITY: pl.Series([], dtype=pl.Float64),
            COL_TIME_INTERVAL:      pl.Series([], dtype=pl.Utf8),
        })
    return df_out
```
{% endraw %}
</details>

### The decomposition

<details class="fig-code" markdown="1" id="def-decompose-pairwise">
<summary><code>decompose_pairwise</code> — <code>scripts/Hodgeroutine/simplex_operators.py</code>, lines 743–805</summary>

{% raw %}
```python
def decompose_pairwise(
    df_pairwise_weighted_matrix: pl.DataFrame,
    operators: Dict,
    value_col: str = COL_PAIRWISE_COUNT,
    time_interval: Optional[int] = None,
    weight_col: Optional[str] = None,
) -> Dict:
    """
    Extract the flow vector from df_pairwise_weighted_matrix (or
    df_transited_people) and run the full Hodge decomposition.

    For the choice flow use value_col="choice_log_odds",
    weight_col="choice_weight": time bins are averaged with the weights and
    the decomposition is weighted by the number of comparisons.

    Parameters
    ----------
    df_pairwise_weighted_matrix : pl.DataFrame
        Output of compute_pairwise_matrix_from_transition_in_time.
        Expected columns: [road_i, road_j, count, probability, time_interval_15min].
    operators : dict
        Output of build_all_operators.
    value_col : str
        Which column to treat as the flow value ('count' or 'probability').
    time_interval : int or None
        If given, restrict to this 15-min bin.

    Returns
    -------
    dict with all keys from hodge_decompose plus:
        'f'       : the raw flow vector used
        'operators': the operators dict (for downstream use)
    """
    f = flow_vector_from_pairwise(
        df_pairwise=df_pairwise_weighted_matrix,
        edge_to_idx=operators["edge_to_idx"],
        value_col=value_col,
        time_interval=time_interval,
        weight_col=weight_col,
    )
    w = None
    if weight_col is not None:
        df_w = df_pairwise_weighted_matrix
        if time_interval is not None:
            df_w = df_w.filter(pl.col(COL_TIME_INTERVAL) == time_interval)
        w = weight_vector_from_pairwise(df_w, operators["edge_to_idx"], weight_col=weight_col)

    result = hodge_decompose(
        f=f,
        B1=operators["B1"],
        B2=operators["B2"],
        weights=w,
    )
    result["f"]         = f
    result["operators"] = operators

    logger.info(
        "Hodge decomposition — r²_grad=%.3f  r²_curl=%.3f  r²_harm=%.3f  "
        "||B1 B2||_max=%.2e",
        result["r2_grad"], result["r2_curl"], result["r2_harm"],
        result["residual_b1b2"],
    )
    return result
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-flow-vector-from-pairwise">
<summary><code>flow_vector_from_pairwise</code> — <code>scripts/Hodgeroutine/simplex_operators.py</code>, lines 391–494</summary>

{% raw %}
```python
def flow_vector_from_pairwise(
    df_pairwise: pl.DataFrame,
    edge_to_idx: Dict[Tuple[int, int], int],
    value_col: str = COL_PAIRWISE_COUNT,
    time_interval: Optional[int] = None,
    road_i_col: str = COL_PAIRWISE_ROAD_I,
    road_j_col: str = COL_PAIRWISE_ROAD_J,
    time_col:   str = COL_TIME_INTERVAL,
    weight_col: Optional[str] = None,
) -> np.ndarray:
    """
    Extract the 1-cochain (flow vector) **f** aligned with the canonical
    1-simplex ordering in edge_to_idx.

    weight_col : if given (e.g. "choice_weight" with value_col
        "choice_log_odds"), the time bins are combined by the weighted MEAN
        sum_t w_t v_t / sum_t w_t instead of the sum: log-odds are not
        additive over bins. Use weight_vector_from_pairwise for the weights.

    The pairwise matrix is antisymmetric: M[i,j] = -M[j,i].
    For each canonical edge (a<b), the flow is taken from the row where
    road_i == a and road_j == b (positive orientation).

    Parameters
    ----------
    df_pairwise   : pl.DataFrame
        Must contain [road_i_col, road_j_col, value_col].
        If time_interval is given, must also contain time_col.
    edge_to_idx   : dict  (road_a, road_b) with a<b  → 1-simplex index
    value_col     : column to use as flow value (default: 'count')
    time_interval : if given, filter df_pairwise to this time bin first
    road_i_col, road_j_col, time_col : column name overrides

    Returns
    -------
    f : np.ndarray of shape (|K_1|,)
        Flow on each canonical 1-simplex.  Entries not present in df_pairwise
        are set to 0.
    """
    df = df_pairwise
    if time_interval is not None:
        df = df.filter(pl.col(time_col) == time_interval)

    # Keep only the canonical orientation (road_i < road_j).
    # The pairwise matrix stores both (a,b) and (b,a) with opposite signs;
    # the canonical edge (a<b) has the positive orientation by convention.
    if weight_col is not None:
        df_canonical = (
            df
            .filter(pl.col(road_i_col) < pl.col(road_j_col))
            .select([road_i_col, road_j_col, value_col, weight_col])
            .with_columns(
                pl.col(value_col).cast(pl.Float64).fill_nan(0.0).fill_null(0.0),
                pl.col(weight_col).cast(pl.Float64).fill_nan(0.0).fill_null(0.0),
            )
            .group_by([road_i_col, road_j_col])
            .agg(
                ((pl.col(value_col) * pl.col(weight_col)).sum()
                 / pl.col(weight_col).sum()).fill_nan(0.0).alias(value_col)
            )
        )
    else:
      df_canonical = (
        df
        .filter(pl.col(road_i_col) < pl.col(road_j_col))
        .select([road_i_col, road_j_col, value_col])
        .with_columns(
            # Replace NaN *and* null with 0 before aggregation so that
            # missing time-bins don't contaminate the sum.
            pl.col(value_col)
            .cast(pl.Float64)
            .fill_nan(0.0)
            .fill_null(0.0)
            .alias(value_col)
        )
        # Aggregate over time bins (sum counts / sum probabilities).
        # Without this, each time-bin row overwrites the previous value
        # and the result depends on arbitrary iteration order.
        .group_by([road_i_col, road_j_col])
        .agg(pl.col(value_col).sum())
    )

    n_edges = len(edge_to_idx)
    f = np.zeros(n_edges, dtype=np.float64)

    for a, b, val in df_canonical.iter_rows():
        key = (a, b)
        if key in edge_to_idx:
            f[edge_to_idx[key]] = float(val)

    nnz = int((f != 0.0).sum())
    logger.info(
        "flow_vector_from_pairwise: nnz=%d / %d  |  max=%.4g  |  L2=%.4g",
        nnz, n_edges, float(np.abs(f).max()) if n_edges else 0.0,
        float(np.sqrt(np.dot(f, f))) if n_edges else 0.0,
    )
    if nnz == 0:
        logger.warning(
            "flow_vector_from_pairwise: ALL EDGES HAVE ZERO FLOW.  "
            "Check that road IDs in df_pairwise (%s / %s) overlap with "
            "edge_to_idx keys.",
            road_i_col, road_j_col,
        )
    return f
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-weight-vector-from-pairwise">
<summary><code>weight_vector_from_pairwise</code> — <code>scripts/Hodgeroutine/simplex_operators.py</code>, lines 501–523</summary>

{% raw %}
```python
def weight_vector_from_pairwise(
    df_pairwise: pl.DataFrame,
    edge_to_idx: Dict[Tuple[int, int], int],
    weight_col: str = "choice_weight",
    road_i_col: str = COL_PAIRWISE_ROAD_I,
    road_j_col: str = COL_PAIRWISE_ROAD_J,
) -> np.ndarray:
    """
    Number of comparisons behind each canonical 1-simplex, summed over the
    time bins. Edges never compared get weight 0 (pass a small floor to
    hodge_decompose if they must stay in the complex).
    """
    w = np.zeros(len(edge_to_idx), dtype=np.float64)
    agg = (
        df_pairwise.filter(pl.col(road_i_col) < pl.col(road_j_col))
        .group_by([road_i_col, road_j_col])
        .agg(pl.col(weight_col).cast(pl.Float64).sum())
    )
    for a, b, val in agg.iter_rows():
        k = edge_to_idx.get((a, b))
        if k is not None:
            w[k] = float(val)
    return w
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-hodge-decompose">
<summary><code>hodge_decompose</code> — <code>scripts/Hodgeroutine/simplex_operators.py</code>, lines 526–646</summary>

{% raw %}
```python
def hodge_decompose(
    f: np.ndarray,
    B1: csr_matrix,
    B2: csr_matrix,
    tol: float = 1e-10,
    weights: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Full discrete Hodge decomposition of a 1-cochain **f**.

    Solves for the three orthogonal components:

        f  =  B1^T φ  +  B2 ψ  +  h

    Steps
    -----
    1.  L0 = B1 B1^T  (graph Laplacian on K_0)
        Solve  L0 φ = B1 f  in least-squares sense  →  φ
        f_grad = B1^T φ

    2.  r = f - f_grad

    3.  L2 = B2^T B2  (Hodge Laplacian on K_2)
        Solve  L2 ψ = B2^T r  in least-squares sense  →  ψ
        f_curl = B2 ψ

    4.  h = r - f_curl   (harmonic residual)

    Parameters
    ----------
    f  : np.ndarray  (|K_1|,)   flow 1-cochain
    B1 : csr_matrix  (|K_0| × |K_1|)   node-edge incidence (B1 in README)
    B2 : csr_matrix  (|K_1| × |K_2|)   edge-triangle incidence
    tol: float   convergence tolerance passed to lsqr
    weights : optional (|K_1|,) positive edge weights w. If given, the
        decomposition is orthogonal in <x, y>_W = sum_e w_e x_e y_e:
        phi = argmin ||W^1/2 (B1^T phi - f)||, f_curl = W^-1 B2 psi, and the
        energy fractions use the same weighted norm. Edges with w = 0 are
        given the floor min(w[w>0]) * 1e-3.

    Returns
    -------
    dict with keys:
        'phi'       : np.ndarray (|K_0|,)   node potential
        'psi'       : np.ndarray (|K_2|,)   triangle circulation
        'f_grad'    : np.ndarray (|K_1|,)   gradient component
        'f_curl'    : np.ndarray (|K_1|,)   curl component
        'f_harm'    : np.ndarray (|K_1|,)   harmonic component
        'r2_grad'   : float   fraction of ||f||^2 explained by gradient
        'r2_curl'   : float   fraction explained by curl
        'r2_harm'   : float   fraction explained by harmonic
        'residual_b1b2': float  max |B1 @ B2| (should be ~0)
    """
    # Sanity check: B1 B2 ≈ 0
    B1T = B1.T  # (|K_1| × |K_0|) = d_0 (gradient operator)
    B2T = B2.T  # (|K_2| × |K_1|) = d_1 (curl operator)

    # ------------------------------------------------------------------
    # Step 1: gradient component
    # L0 = B1 B1^T,  solve L0 φ = B1 f
    # B1 here is (|K_0| × |K_1|), B1^T is (|K_1| × |K_0|)
    # lsqr solves min ||A x - b||  →  use B1^T as A, solve for φ
    # Normal equations: B1 B1^T φ = B1 f
    # We solve directly: min ||B1^T φ - f||
    # ------------------------------------------------------------------
    if weights is not None:
        return _hodge_decompose_weighted(f, B1, B2, np.asarray(weights, float), tol)

    sol_phi = lsqr(B1T, f, atol=tol, btol=tol)
    phi = sol_phi[0]
    f_grad = B1T @ phi   # (|K_1|,)

    # ------------------------------------------------------------------
    # Step 2: residual
    # ------------------------------------------------------------------
    r = f - f_grad

    # ------------------------------------------------------------------
    # Step 3: curl component
    # L2 = B2^T B2,  solve L2 ψ = B2^T r
    # We solve: min ||B2 ψ - r||  subject to r^perp_grad
    # ------------------------------------------------------------------
    if B2.shape[1] > 0:
        sol_psi = lsqr(B2, r, atol=tol, btol=tol)
        psi = sol_psi[0]
        f_curl = B2 @ psi   # (|K_1|,)
    else:
        # No triangles → no curl component
        psi = np.zeros(0)
        f_curl = np.zeros_like(f)

    # ------------------------------------------------------------------
    # Step 4: harmonic residual
    # ------------------------------------------------------------------
    f_harm = r - f_curl

    # ------------------------------------------------------------------
    # Energy fractions
    # ------------------------------------------------------------------
    norm2 = float(np.dot(f, f))
    if norm2 > 0:
        r2_grad = float(np.dot(f_grad, f_grad)) / norm2
        r2_curl = float(np.dot(f_curl, f_curl)) / norm2
        r2_harm = float(np.dot(f_harm, f_harm)) / norm2
    else:
        r2_grad = r2_curl = r2_harm = float("nan")

    # B1 B2 identity check
    residual_b1b2 = float(abs(B1 @ B2).max()) if B2.shape[1] > 0 else 0.0

    return {
        "phi":        phi,
        "psi":        psi,
        "f_grad":     f_grad,
        "f_curl":     f_curl,
        "f_harm":     f_harm,
        "r2_grad":    r2_grad,
        "r2_curl":    r2_curl,
        "r2_harm":    r2_harm,
        "residual_b1b2": residual_b1b2,
    }
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-hodge-decompose-weighted">
<summary><code>_hodge_decompose_weighted</code> — <code>scripts/Hodgeroutine/simplex_operators.py</code>, lines 649–678</summary>

{% raw %}
```python
def _hodge_decompose_weighted(f, B1, B2, w, tol):
    """Weighted version of hodge_decompose (see its docstring)."""
    from scipy.sparse import diags
    w = w.copy()
    pos = w[w > 0]
    floor = (pos.min() * 1e-3) if len(pos) else 1.0
    w[w <= 0] = floor
    sw = np.sqrt(w)
    B1T = B1.T
    phi = lsqr(diags(sw) @ B1T, sw * f, atol=tol, btol=tol)[0]
    f_grad = B1T @ phi
    r = f - f_grad
    if B2.shape[1] > 0:
        psi = lsqr(diags(1.0 / sw) @ B2, sw * r, atol=tol, btol=tol)[0]
        f_curl = (B2 @ psi) / w
    else:
        psi = np.zeros(0)
        f_curl = np.zeros_like(f)
    f_harm = r - f_curl
    e = lambda x: float(np.sum(w * x * x))
    tot = e(f)
    return {
        "phi": phi, "psi": psi,
        "f_grad": f_grad, "f_curl": f_curl, "f_harm": f_harm,
        "r2_grad": e(f_grad) / tot if tot > 0 else float("nan"),
        "r2_curl": e(f_curl) / tot if tot > 0 else float("nan"),
        "r2_harm": e(f_harm) / tot if tot > 0 else float("nan"),
        "residual_b1b2": float(abs(B1 @ B2).max()) if B2.shape[1] > 0 else 0.0,
        "weights": w,
    }
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-potential-to-dataframe">
<summary><code>potential_to_dataframe</code> — <code>scripts/Hodgeroutine/simplex_operators.py</code>, lines 808–826</summary>

{% raw %}
```python
def potential_to_dataframe(
    phi: np.ndarray,
    df_nodes: pl.DataFrame,
) -> pl.DataFrame:
    """
    Attach the road potential φ to the node DataFrame.

    Parameters
    ----------
    phi      : np.ndarray (|K_0|,)  road potential from hodge_decompose
    df_nodes : pl.DataFrame  [node_id, node_idx]  from build_all_operators

    Returns
    -------
    pl.DataFrame  [node_id, node_idx, phi]
    """
    return df_nodes.with_columns(
        pl.Series("phi", phi[df_nodes[COL_NODE_IDX].to_numpy()])
    )
```
{% endraw %}
</details>

### Per-road summaries and the map

<details class="fig-code" markdown="1" id="def-add-local-curl-fraction">
<summary><code>add_local_curl_fraction</code> — <code>scripts/Hodgeroutine/detailed_balance_check_decomposition.py</code>, lines 416–451</summary>

{% raw %}
```python
def add_local_curl_fraction(
    df_road_potential: pl.DataFrame,
    edge_to_idx: Dict[Tuple[int, int], int],
    hodge_result: Dict,
    f: np.ndarray,
    node_id_col: str = COL_NODE_ID,
    weights: Optional[np.ndarray] = None,
) -> pl.DataFrame:
    """
    Scale-free measure of how much of the flow around a road is circulation.

        kappa(r) = sum_{e ∋ r} w_e f_curl(e)^2  /  sum_{e ∋ r} w_e f(e)^2

    over the 1-simplices e (pairs of roads) that contain road r. kappa is in
    [0, 1] (up to the harmonic part), does not depend on the additive constant
    of phi, and compares quantities in the same units, which total_curl/|phi|
    does not: |phi| is ~0 for any road whose potential is close to the mean
    of its intersection, and psi lives on triangles, not on roads.
    """
    f_curl = hodge_result["f_curl"]
    w = np.ones_like(f) if weights is None else np.asarray(weights, float)
    num: Dict[int, float] = {}
    den: Dict[int, float] = {}
    for (a, b), k in edge_to_idx.items():
        c2 = w[k] * f_curl[k] ** 2
        t2 = w[k] * f[k] ** 2
        for r in (a, b):
            num[r] = num.get(r, 0.0) + c2
            den[r] = den.get(r, 0.0) + t2
    vals = []
    for rid in df_road_potential[node_id_col].to_list():
        d = den.get(int(rid), 0.0)
        vals.append(num.get(int(rid), 0.0) / d if d > 0 else float("nan"))
    return df_road_potential.with_columns(
        pl.Series(COL_LOCAL_CURL_FRACTION, vals, dtype=pl.Float64)
    )
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-add-total-curl-to-potential">
<summary><code>add_total_curl_to_potential</code> — <code>scripts/Hodgeroutine/detailed_balance_check_decomposition.py</code>, lines 362–410</summary>

{% raw %}
```python
def add_total_curl_to_potential(
    df_road_potential: pl.DataFrame,
    df_triangles: pl.DataFrame,
    psi: np.ndarray,
    node_id_col: str = COL_NODE_ID,
) -> pl.DataFrame:
    """
    Attach the total curl to each road segment in df_road_potential.

    For each road r ∈ K_0, the total curl is defined as:

        total_curl(r) = Σ_{Δ ∋ r} |ψ_Δ|

    where the sum runs over all 2-simplices that contain road r.

    Parameters
    ----------
    df_road_potential : pl.DataFrame  must contain node_id_col
    df_triangles      : pl.DataFrame  [tri_road_a, tri_road_b, tri_road_c, tri_idx]
    psi               : np.ndarray (|K_2|,)   triangle circulations from hodge_decompose
    node_id_col       : column identifying the road segment in df_road_potential

    Returns
    -------
    pl.DataFrame with added 'total_curl' column (Float64)
    """
    # Initialise accumulator for every road in df_road_potential
    road_ids = df_road_potential[node_id_col].to_list()
    road_to_curl: Dict[int, float] = {int(rid): 0.0 for rid in road_ids}

    if len(psi) == 0:
        return df_road_potential.with_columns(
            pl.lit(0.0).cast(pl.Float64).alias(COL_TOTAL_CURL)
        )

    for row in df_triangles.iter_rows(named=True):
        tri_idx  = int(row[COL_TRI_IDX])
        if tri_idx >= len(psi):
            continue
        curl_val = float(abs(psi[tri_idx]))
        for col in [COL_TRI_ROAD_A, COL_TRI_ROAD_B, COL_TRI_ROAD_C]:
            rid = int(row[col])
            if rid in road_to_curl:
                road_to_curl[rid] += curl_val

    curl_values = [road_to_curl.get(int(rid), 0.0) for rid in road_ids]
    return df_road_potential.with_columns(
        pl.Series(COL_TOTAL_CURL, curl_values, dtype=pl.Float64)
    )
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-add-is-curly-column">
<summary><code>add_is_curly_column</code> — <code>scripts/Hodgeroutine/detailed_balance_check_decomposition.py</code>, lines 454–496</summary>

{% raw %}
```python
def add_is_curly_column(
    df_road_potential: pl.DataFrame,
    threshold: Optional[float] = None,
    phi_col: str = COL_PHI,
    criterion: str = "auto",
) -> pl.DataFrame:
    """
    Add boolean 'is_curly' column.

    criterion
        "local_energy" (used by "auto" when the column local_curl_fraction is
            present, see add_local_curl_fraction): curly iff kappa(r) > threshold,
            default threshold 0.5 = the circulation carries more than half of
            the flow energy on the pairs that contain r.
        "ratio_to_phi" (former behaviour, used by "auto" otherwise):
            total_curl / |phi| > threshold, default 0.01. Not scale-free:
            phi is defined up to a constant per intersection and psi is a
            triangle quantity, so with this rule 43% of the roads of
            2023-08-04 were "curly" while the curl carried 0.66% of the energy.
    """
    if criterion == "auto":
        criterion = "local_energy" if COL_LOCAL_CURL_FRACTION in df_road_potential.columns else "ratio_to_phi"
    if criterion == "local_energy":
        thr = 0.5 if threshold is None else threshold
        return df_road_potential.with_columns(
            (pl.col(COL_LOCAL_CURL_FRACTION).fill_nan(0.0) > thr).alias(COL_IS_CURLY)
        )
    if criterion != "ratio_to_phi":
        raise ValueError(f"unknown criterion {criterion!r}")
    thr = 0.01 if threshold is None else threshold
    assert COL_TOTAL_CURL in df_road_potential.columns, (
        f"Column '{COL_TOTAL_CURL}' not found. "
        "Call add_total_curl_to_potential first."
    )
    assert phi_col in df_road_potential.columns, (
        f"Column '{phi_col}' not found in df_road_potential."
    )
    return df_road_potential.with_columns(
        pl.when(pl.col(phi_col).abs() > 0.0)
        .then(pl.col(COL_TOTAL_CURL) / pl.col(phi_col).abs() > thr)
        .otherwise(pl.col(COL_TOTAL_CURL) > 0.0)
        .alias(COL_IS_CURLY)
    )
```
{% endraw %}
</details>

<details class="fig-code" markdown="1" id="def-plot-road-potential">
<summary><code>plot_road_potential</code> — <code>scripts/Hodgeroutine/pairwise_network_visualization.py</code>, lines 976–1106</summary>

{% raw %}
```python
def plot_road_potential(
    gdf_edges: gpd.GeoDataFrame,
    df_road_potential: pl.DataFrame,
    phi_col: str = COL_PHI,
    figsize: Tuple[int, int] = (14, 12),
    cmap: str = "RdBu_r",
    road_linewidth: float = 1.5,
    bg_linewidth: float = 0.4,
    bg_alpha: float = 0.3,
    log_scale: bool = False,
    linthresh: float = 1.0,
    title: str = "Road potential φ in geographic space",
    output_path: Optional[Path] = None,
    col_id_edge: str = COL_ID_EDGE,
    col_geometry: str = COL_GEOMETRY_EDGES,
    col_node_id: str = COL_NODE_ID,
) -> Tuple[matplotlib.figure.Figure, plt.Axes]:
    """
    Plot road segments coloured by the scalar road potential φ.

    Roads not present in df_road_potential are drawn in light grey
    (background layer).  Roads with a potential are drawn on top with colour
    encoding φ via a diverging colormap (negative = blue, positive = red by
    default with 'RdBu_r'), centred symmetrically at zero.

    Parameters
    ----------
    gdf_edges         : primal road network
    df_road_potential : DataFrame with [node_id, phi] columns; produced by
                        potential_to_dataframe or add_total_curl_to_potential
    phi_col           : column name for the potential values
    figsize, cmap, road_linewidth, bg_linewidth, bg_alpha : plot style
    title             : figure title
    output_path       : if given, save the figure
    col_id_edge       : road-ID column in gdf_edges
    col_geometry      : geometry column in gdf_edges
    col_node_id       : road-ID column in df_road_potential

    Returns
    -------
    (fig, ax)

    CALLEDBY: (pairwise_matrix.ipynb)
    """
    # ── Build road_id → phi mapping ───────────────────────────────────────────
    phi_map: Dict[int, float] = {
        int(row[col_node_id]): float(row[phi_col])
        for row in df_road_potential.select([col_node_id, phi_col]).iter_rows(named=True)
    }

    # ── Determine colour scale centred at 0 ───────────────────────────────────
    phi_vals = np.array(list(phi_map.values()), dtype=float)
    if len(phi_vals) == 0 or np.all(phi_vals == 0):
        vmax = 1.0
    else:
        vmax = float(np.abs(phi_vals).max())
    if log_scale:
        norm_obj = SymLogNorm(
            linthresh=linthresh, linscale=1.0, vmin=-vmax, vmax=vmax, base=10
        )
    else:
        norm_obj = Normalize(vmin=-vmax, vmax=vmax)
    cmap_obj = cm.get_cmap(cmap)

    # ── Split edges ───────────────────────────────────────────────────────────
    roads_with_phi    = gdf_edges[gdf_edges[col_id_edge].isin(list(phi_map.keys()))]
    roads_without_phi = gdf_edges[~gdf_edges[col_id_edge].isin(list(phi_map.keys()))]

    fig, ax = plt.subplots(figsize=figsize)

    # Layer 1 — background roads (no potential)
    if not roads_without_phi.empty:
        roads_without_phi.plot(
            ax=ax,
            color="#CCCCCC",
            linewidth=bg_linewidth,
            alpha=bg_alpha,
            zorder=1,
        )

    # Layer 2 — roads with potential, coloured by φ
    if not roads_with_phi.empty:
        phi_values = np.array(
            [phi_map[int(rid)] for rid in roads_with_phi[col_id_edge]],
            dtype=float,
        )
        colours = cmap_obj(norm_obj(phi_values))

        for (_, row), colour in zip(roads_with_phi.iterrows(), colours):
            geom = row[col_geometry]
            if geom.geom_type == "LineString":
                xs, ys = zip(*geom.coords)
                ax.plot(xs, ys, color=colour, linewidth=road_linewidth,
                        zorder=2, solid_capstyle="round")
            else:
                gpd.GeoDataFrame(geometry=[geom]).plot(
                    ax=ax, color=[colour], linewidth=road_linewidth, zorder=2
                )

    # ── Colorbar ──────────────────────────────────────────────────────────────
    sm = cm.ScalarMappable(cmap=cmap, norm=norm_obj)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(r"Road potential $\phi$", fontsize=10)

    # ── Legend / axes ─────────────────────────────────────────────────────────
    legend_handles = [
        Line2D([0], [0], color="#CCCCCC", lw=1.2, label="Road (no potential)"),
        Line2D([0], [0], color=cmap_obj(1.0), lw=1.8,
               label=f"φ > 0  (high potential, n={int((phi_vals > 0).sum())})"),
        Line2D([0], [0], color=cmap_obj(0.0), lw=1.8,
               label=f"φ < 0  (low potential, n={int((phi_vals < 0).sum())})"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=9)
    ax.set_title(
        f"{title}\n(n={len(phi_map)} roads with φ, "
        f"max|φ|={vmax:.3g})",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    plt.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
        print(f"[plot_road_potential] Saved to {output_path}")

    return fig, ax
```
{% endraw %}
</details>
