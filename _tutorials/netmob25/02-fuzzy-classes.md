---
title: "Seven classes of roads from the speed of the trips"
repo: netmob25
order: 2
has_runnable: true
excerpt: "Fuzzy c-means on three speed features of each trip, the recursive split of the slowest class, the choice of the number of classes by Gaussian fits, and the step from classes of trips to classes of roads: subnetworks of the most travelled roads, a priority order, and contagion."
---

The Markov chain of this series moves between **classes of roads**. The classes are not the administrative types of OpenStreetMap (motorway, primary, residential). They come from the traffic of the day, in two steps:

1. every **trip** is summarised by three speeds and classified by fuzzy c-means, so that a class is a population of trips that move alike;
2. every **road** gets the class of the trips that use it most, through a subnetwork per class.

## Data in memory

<table class="mem">
<tr><th>object</th><th>mathematics</th><th>in memory</th></tr>
<tr><td>trip features</td><td>$x_k = (\bar v_k, v^{\min}_k, v^{\max}_k)\in\mathbb R^3$, one per trip $k$</td><td><code>polars.DataFrame</code> <code>2_scalar_field_trajectories.csv</code>, columns <code>av_speed</code>, <code>v_min</code>, <code>v_max</code> (m/s), about 4·10⁵ rows on the server; passed to scikit-fuzzy as a 3 × K float64 array (about 10 MB). Never leaves the server.</td></tr>
<tr><td>memberships</td><td>$u_{ck}\in[0,1]$, $\sum_c u_{ck}=1$</td><td><code>numpy</code> array C × K</td></tr>
<tr><td>centres</td><td>$c_c\in\mathbb R^3$</td><td>C × 3 array, then <code>df_fuzzy_centers</code> (C rows)</td></tr>
<tr><td>speed distribution per class</td><td>histogram of $\bar v$ for the trips of class $c$, Gaussian fit</td><td>dict class → {x, y, y_fit}, 50 bins each; exported as JSON</td></tr>
<tr><td>flux per road and class</td><td>$F_{rc}$ = trips of class $c$ that cross road $r$</td><td><code>polars.DataFrame</code> <code>4_..._edge_fluxes.csv</code>: road, its two nodes, length, one column per class</td></tr>
<tr><td>road classes</td><td>$h(r)\in\{0,\dots,6\}$</td><td>column <code>hierarchical_class</code> of the road GeoDataFrame (8,997 rows), plus booleans <code>subnet_class_c</code></td></tr>
</table>

## 1. Fuzzy c-means on the trips

Fuzzy c-means looks for $C$ centres $c_1,\dots,c_C$ and memberships $u_{ck}$ that minimise

$$
J_m = \sum_{k}\sum_{c=1}^{C} u_{ck}^{\,m}\,\lVert x_k - c_c\rVert^2 ,\qquad m = 2 .
$$

A trip belongs to every class with some weight. It is assigned to the class of largest membership only if that membership is at least 0.5; otherwise it gets the label $-1$, unclassified. The centres are sorted by mean speed, so class 0 is always the slowest.

```python
# scripts/fuzzy_analyzer.py, FuzzyAnalyzer._run_cmeans and _extract_classes (abridged)
data = df.select(["av_speed", "v_min", "v_max"]).to_numpy().T              # 3 x K
cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(data, c=n_classes, m=2, error=0.005, maxiter=1000, seed=42)
order = np.argsort(cntr[:, idx_av_speed]); cntr, u = cntr[order], u[order]   # class 0 = slowest
labels = [np.argmax(u[:, k]) if u[:, k].max() >= 0.5 else -1 for k in range(u.shape[1])]
```

Slow trips are the heterogeneous ones: walking pace in a congested centre, parking manoeuvres and residential streets end up together. The analyser therefore **splits the slowest class in two**, repeatedly. A split is kept only if the fuzzy partition coefficient $\mathrm{FPC} = \frac1K\sum_{ck}u_{ck}^2$ of the two sub-classes is at least the FPC of the first clustering. Each accepted split shifts the labels of the faster classes up by one.

```python
# FuzzyAnalyzer._refine_classes (abridged)
for iteration in range(number_of_classifications):
    slow = df_fuzzy_centers.sort("av_speed").head(1)["class"][0]
    subset = df.filter(pl.col("class") == slow)
    cntr_sub, u_sub, fpc_sub = self._run_cmeans(subset, 2)
    if fpc_sub < self.fcp:
        continue                                                     # the split does not sharpen the partition
    # classes > slow move up by one; the trips of `slow` get slow or slow + 1
```

### How many classes

The number of classes is chosen by a grid: $C\in\{3,4,5,6\}$ initial classes, times 0 to 3 splits. For each of the 16 cases, `ChooserBestGaussianParameters` fits a Gaussian to the distribution of the mean speed $\bar v$ in every class and computes the L2 distance between the histogram (50 bins) and the fit. The case with the smallest **average** distance wins. On 4 August 2023 the winner has seven classes, with an average L2 loss of 0.0009. Classes that cannot be fitted are given a loss of 1000, so a case with an unfittable class never wins.

<figure>
<img src="{{ '/assets/tutorials/netmob25/fuzzy-speed-classes.png' | relative_url }}" alt="Seven speed distributions, one per fuzzy class, with Gaussian fits, from a few km/h to over 100 km/h">
<figcaption>4 August 2023. Points: normalised histogram of the mean speed of the trips in each of the seven classes of the chosen case. Lines: the Gaussian fits. The means go from about 3 km/h (class 0) to about 105 km/h (class 6). Classes 4 and 5 are the widest and overlap the most; class 5 is visibly skewed, and its fit is the poorest.</figcaption>
</figure>

<details class="fig-code" markdown="1">
<summary>Code behind this figure</summary>

<span class="step in">input</span> the best case's distributions, as exported by `export_best_fit_distributions`:

```python
dists: dict   # {class: {"x": 50 bin centres (km/h), "y": normalised counts, "y_fit": Gaussian at x}}, 7 classes
```

<span class="step fn">computation</span> inside `choose_best_gaussian_distribution`, for each class of each case:

```python
data = trips_of_class["av_speed"]                            # m/s
mu, sigma = norm.fit(data); stat, p = kstest(data, "norm", args=(mu, sigma))
x, y = histogram(data * 3.6, bins=50, density=True)          # km/h
y_fit = norm.pdf(x, mu * 3.6, sigma * 3.6)
l2 = np.sum((y - y_fit) ** 2)                                # the case's score is the mean of l2 over its classes
```

<span class="step out">output</span> the chosen case and, for each of its classes, x, y and y_fit. The KS statistic is printed (0.02–0.06) but not drawn. With 10⁴–10⁵ trips per class every p-value is 0, so the KS test rejects normality everywhere. The project calls a statistic below 0.05 "excellent", which is a reading of the effect size, not of the test.

<span class="step draw">drawing</span>

```python
# ChooserBestGaussianParameters._plot_fitted_distributions
colors = plt.cm.tab10(np.arange(len(classes)))
for i, c in enumerate(classes):
    ax.scatter(dists[c]["x"], dists[c]["y"], color=colors[i], alpha=0.5, s=30, label=f"Class {c}")
    ax.plot(dists[c]["x"], dists[c]["y_fit"], color=colors[i], linewidth=2)
ax.set_xlabel("Speed (km/h)"); ax.set_ylabel("Normalized Density")
```
</details>

Each class also gets a **free-flow speed**, used later by the traffic simulations. It is the largest bin centre of the class histogram, not the mean: 9.8, 18.6, 39.8, 60.3, 71.8, 121.3 and 128.9 km/h for classes 0 to 6 (`create_speed_mapping`).

## 2. From classes of trips to classes of roads

A road is crossed by trips of every class. Its class is decided by where each class of trips **concentrates**. For every class $c$, the roads are sorted by the flux $F_{rc}$ (trips of class $c$ that cross road $r$). The road crossings, $F_{rc}\,\ell_r$ with $\ell_r$ the length, are accumulated in that order. The subnetwork of class $c$ is the set of roads that together carry 80% of all the crossings of the class:

$$
S_c = \Big\{\, r_{(1)}, \dots, r_{(n)} \;:\; \sum_{i\le n} F_{r_{(i)}c}\,\ell_{r_{(i)}} < 0.8 \sum_r F_{rc}\,\ell_r \Big\},
$$

with the roads ordered by decreasing $F_{rc}$, and roads longer than 6 km excluded. In words: $S_c$ is made of the **most travelled roads** of class $c$, as many as are needed to carry four fifths of its traffic.

```python
# scripts/fuzzy_subnet.py, extract_subnet_edges_sorted (abridged)
df_subnet = (df_fluxes.filter((pl.col(c) > 0) & (pl.col("length") > 0) & (pl.col("length") < 6000))
             .sort(c, descending=True)
             .with_columns((pl.col(c) * pl.col("length")).alias("crossings"))
             .with_columns(pl.col("crossings").cum_sum().alias("cum_crossings"))
             .filter(pl.col("cum_crossings") < 0.8 * total_crossings))
```

The subnetworks overlap: a main road is among the most travelled roads of several classes. The overlap is resolved by a **priority**: the faster class wins. Classes are written from the slowest to the fastest, each overwriting the previous one (`compute_hierarchical_class`). A road in no subnetwork stays unclassified. On 4 August 2023 that is most of the network: 2,600 of the 8,997 roads are in some subnetwork.

The unclassified roads are filled by **contagion** (`expand_classification_by_contagion`). At every iteration, each unclassified road takes the most frequent class among the roads it touches, with ties going to the lower class. The iteration stops when nothing changes. All roads are reached in about a dozen iterations.

<figure>
<img src="{{ '/assets/tutorials/netmob25/contagion-summary.jpg' | relative_url }}" alt="Two maps of Bologna: left, the 2,600 roads classified by the subnetworks; right, all 8,997 roads after contagion">
<figcaption>4 August 2023. Left: the roads that belong to some subnetwork, coloured by their class after the priority rule (2,600 of 8,997, 28.9%). Right: the network after contagion, every road classified. The ring road and the motorway are already classified on the left; contagion fills the side streets from their neighbours.</figcaption>
</figure>

<details class="fig-code" markdown="1">
<summary>Code behind this figure</summary>

<span class="step in">input</span> the road network with the subnetwork flags, before and after contagion:

```python
gdf_initial: gpd.GeoDataFrame   # 8,997 roads: geometry, hierarchical_class ("class_0".."class_6" or NaN)
gdf_final:   gpd.GeoDataFrame   # same roads, hierarchical_class filled by contagion
```

<span class="step fn">computation</span>

```python
gdf_edges = compute_subnet_pipeline(gdf_edges, df_fluxes, class_columns, config)          # subnetworks + priority
gdf_initial = gdf_edges.copy()
gdf_final, snapshots = expand_classification_by_contagion(gdf_edges, col_class="hierarchical_class")
```

<span class="step out">output</span> two GeoDataFrames and a list of snapshots, one per iteration (they make the animation `5_..._percolation.gif`). Only the first and the last state are drawn.

<span class="step draw">drawing</span> each panel is `gdf.plot(column="hierarchical_class", categorical=True, linewidth=...)` on an OpenStreetMap basemap (`contextily`), the unclassified roads in light grey, and the share of classified roads in the title.
</details>

<figure>
<img src="{{ '/assets/tutorials/netmob25/hierarchical-classes.jpg' | relative_url }}" alt="Map of Bologna with every road coloured by its class, from 0 to 6">
<figcaption>The final classes. Number of roads per class: 1,514 / 1,187 / 2,997 / 2,545 / 695 / 43 / 16 for classes 0 to 6. The two fastest classes (5 and 6, 59 roads) lie on the motorway and the ring road. Class 4 follows the main radial roads. Classes 0 and 1 are scattered over the slow streets of the residential blocks.</figcaption>
</figure>

<details class="fig-code" markdown="1">
<summary>Code behind this figure</summary>

<span class="step in">input</span> `gdf_final` (8,997 roads, `hierarchical_class`, geometry).

<span class="step fn">computation</span> none beyond the steps above; the legend counts are `gdf_final["hierarchical_class"].value_counts()`.

<span class="step out">output</span> every road, drawn.

<span class="step draw">drawing</span> `visualize_hierarchical_classes(gdf_edges, class_columns, output_path)` in `scripts/fuzzy_subnet_visualization.py`: one `gdf.plot` per class in the class colour, OSM basemap, legend "class_c (n)".
</details>

**A correction to the code.** `add_subnet_class_columns` maps each pair of nodes of the flux file to a road of the network. It used to write both orientations, (source, target) and (target, source), into the same dictionary. On a two-way street there are two roads with the same two nodes, so the one read last took both keys, and the flux of one carriageway marked the other. The direct orientation now always wins, and the reverse one is used only as a fallback for a polyline stored against its direction.

## 3. Try it: fuzzy c-means and a split

The cell draws three populations of synthetic "trips" in the feature space (mean, minimum and maximum speed). The slow one is a mixture of two. It runs fuzzy c-means with three classes, then tries to split the slowest one and compares the partition coefficients, as `_refine_classes` does. scikit-fuzzy is not available in the browser, so the cell implements the two update equations of c-means directly.

{% capture code %}
import numpy as np

def cmeans(X, C, m=2.0, iters=200, seed=0):
    """X: (K, d). Alternate the two optimality conditions of J_m."""
    rng = np.random.default_rng(seed)
    U = rng.dirichlet(np.ones(C), size=len(X)).T                        # C x K, columns sum to 1
    for _ in range(iters):
        W = U ** m
        centres = W @ X / W.sum(axis=1, keepdims=True)                   # weighted means
        D = np.linalg.norm(X[None, :, :] - centres[:, None, :], axis=2) + 1e-12
        U = 1.0 / ((D[:, None, :] / D[None, :, :]) ** (2 / (m - 1))).sum(axis=1)
    fpc = float((U ** 2).sum() / X.shape[0])
    order = np.argsort(centres[:, 0])                                    # class 0 = slowest mean speed
    return centres[order], U[order], fpc

def trips(rng, n, v, spread):
    mean = rng.normal(v, spread, n)
    return np.column_stack([mean, mean * rng.uniform(0.1, 0.5, n), mean * rng.uniform(1.3, 2.0, n)])

rng = np.random.default_rng(1)
X = np.vstack([trips(rng, 400, 2.0, 0.5), trips(rng, 400, 6.0, 1.0),     # two slow populations (m/s)
               trips(rng, 800, 14.0, 2.0), trips(rng, 500, 28.0, 3.0)])
centres, U, fpc = cmeans(X, 3)
labels = np.where(U.max(axis=0) >= 0.5, U.argmax(axis=0), -1)
print("3 classes, centres of the mean speed (km/h):", np.round(centres[:, 0] * 3.6, 1), " FPC =", round(fpc, 3))
print("trips per class:", np.bincount(labels[labels >= 0]), " unclassified:", int((labels < 0).sum()))

slow = X[labels == 0]
c2, U2, fpc2 = cmeans(slow, 2)
print("split of class 0: centres (km/h)", np.round(c2[:, 0] * 3.6, 1), " FPC =", round(fpc2, 3),
      "->", "kept" if fpc2 >= fpc else "rejected")
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy" %}

The first clustering puts the two slow populations into one class. Splitting that class separates them, at about 7 and 22 km/h. The split is kept because its partition coefficient is higher than that of the first clustering. Make the two slow populations closer (6.0 → 3.0) and the split gets rejected.
