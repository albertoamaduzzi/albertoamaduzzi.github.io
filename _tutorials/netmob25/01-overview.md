---
title: "Traffic as a Markov process: the questions and the data"
repo: netmob25
order: 1
excerpt: "What the project measures on the traffic of Bologna, the statistical datasets every computation of this series starts from, how they sit in memory, and why the series never shows a trajectory."
---

This series follows the Markov part of the project `netmob25`, which studies the traffic of **Bologna** on one working day, 4 August 2023. Anonymous GPS traces of vehicles are map-matched onto the road network on the group's server. There they are reduced to **counts**: how many vehicles moved from one class of roads to another, how many chose one exit of an intersection rather than another, how many crossed each road. Every page of this series starts from those counts. No trajectory, GPS point or vehicle identifier appears on this site, in a figure, in a table or in a downloadable file.

The questions are statistical:

1. **Which roads belong together?** The roads are grouped into seven classes by the speed of the trips that use them (a fuzzy classification).
2. **Is the movement between classes a Markov chain?** Does the probability of the next class depend only on the current one, and does it stay fixed through the day?
3. **Where does the traffic want to go?** The potential of a Hodge decomposition turns the asymmetry of the moves into sources and sinks: classes and roads that vehicles leave, and classes and roads they are drawn to.

| # | tutorial | what it computes |
|---|---|---|
| 1 | this page | the statistical datasets, their formats and their cost |
| 2 | [Seven classes of roads](../02-fuzzy-classes/) | fuzzy c-means on trip speeds; from trip classes to road classes |
| 3 | [The transition matrix](../03-transition-matrix/) | the rates $\pi_{hh'}$ between classes, their stability in time, the topological baseline |
| 4 | [Markov order](../04-markov-order/) | does the next class depend on the previous one too? A likelihood-ratio test on triplet counts |
| 5 | [Stationary state and currents](../05-stationary-state-and-currents/) | the eigenvector of $\pi$, the detailed-balance currents $J_{hh'}$ |
| 6 | [Choices between roads](../06-hodge-road-choices/) | the road-level Hodge decomposition of the project, what its definition forces, and the flow built from choices |
| 7 | [Sources and sinks](../07-sources-and-sinks/) | the potential of the classes and the rotor of each triangle of classes, interactively |

Every figure has a box **Code behind this figure**, organised as in the other series of this site: the input is taken as <span class="step in" style="background:#6b7a8f;color:#fff;padding:0 .4em;border-radius:3px;font-size:.8em">given</span>, then the <span class="step fn" style="background:#2a78d6;color:#fff;padding:0 .4em;border-radius:3px;font-size:.8em">computation</span>, its <span class="step out" style="background:#3a9a5b;color:#fff;padding:0 .4em;border-radius:3px;font-size:.8em">output</span> and the <span class="step draw" style="background:#eb6834;color:#fff;padding:0 .4em;border-radius:3px;font-size:.8em">drawing</span>. The given input is always one of the tables below.

## 1. The statistical datasets

The project writes one directory per day on the server. From it, `scripts/export_tutorial_statistics.py` extracts the tables that the series uses. Every table is a count over many vehicles, and road-level counts below five vehicles are suppressed. The small ones are in this site's assets, in `/assets/tutorials/netmob25/data/`, and the runnable cells read them.

<table class="mem">
<tr><th>dataset</th><th>what is counted</th><th>shape and format</th><th>in memory</th><th>on this site</th></tr>
<tr><td><b>class transitions</b><br><a href="{{ '/assets/tutorials/netmob25/data/class_transition_counts_2023-08-04.csv' | relative_url }}"><code>class_transition_counts_2023-08-04.csv</code></a></td><td>$N(h\to h')$: moves from a road of class $h$ to the next road, of class $h'$, inside one trip</td><td>49 rows: <code>prev_class</code>, <code>next_class</code>, <code>n_moves</code> (int); CSV, 1 kB</td><td><code>pandas.DataFrame</code>, pivoted to a 7 × 7 <code>numpy</code> float64 array (392 bytes)</td><td>file</td></tr>
<tr><td><b>class occupation</b><br><a href="{{ '/assets/tutorials/netmob25/data/class_occupation_2023-08-04.csv' | relative_url }}"><code>class_occupation_2023-08-04.csv</code></a></td><td>points recorded on roads of each class</td><td>7 rows: <code>class</code>, <code>n_points</code></td><td>7-vector</td><td>file</td></tr>
<tr><td><b>topological adjacency</b><br><a href="{{ '/assets/tutorials/netmob25/data/geometric_adjacency_2023-08-04.csv' | relative_url }}"><code>geometric_adjacency_2023-08-04.csv</code></a></td><td>junctions where a road of class $h$ ends and one of class $h'$ starts (the map alone, no traffic)</td><td>49 rows: <code>from_class</code>, <code>to_class</code>, <code>n_junctions</code></td><td>7 × 7 array</td><td>file</td></tr>
<tr><td><b>class Hodge decomposition</b><br><a href="{{ '/assets/tutorials/netmob25/data/class_hodge_2023-08-04.json' | relative_url }}"><code>class_hodge_2023-08-04.json</code></a></td><td>potential of each class, affinity of each pair, cycle affinity of each of the 35 triangles</td><td>JSON, 3 kB</td><td>lists of floats</td><td>file</td></tr>
<tr><td>class transitions by time</td><td>$N(h\to h', T)$ in 96 bins $T$ of 15 minutes</td><td>≤ 4,704 rows (+ <code>time_interval</code>)</td><td><code>pandas.DataFrame</code></td><td>figure</td></tr>
<tr><td>class triplets</td><td>$N(a\to b\to c)$: three consecutive classes</td><td>≤ 343 rows</td><td><code>polars.DataFrame</code></td><td>test result in the text</td></tr>
<tr><td>speed distribution of each trip class</td><td>histogram of the mean speed of the trips of each fuzzy class, and its Gaussian fit</td><td>JSON: per class 50 bins (x, y, y_fit)</td><td>dict of arrays</td><td>figure</td></tr>
<tr><td>road network with classes</td><td>8,997 directed roads: <code>id</code>, <code>source</code>, <code>target</code>, <code>hierarchical_class</code>, geometry</td><td>GeoJSON, EPSG:4326</td><td><code>geopandas.GeoDataFrame</code></td><td>figure</td></tr>
<tr><td>turning counts</td><td>$N(j\to l)$: vehicles that left road $j$ for road $l$ at the intersection between them</td><td>one row per observed turn with ≥ 5 vehicles</td><td><code>polars.DataFrame</code></td><td>not yet extracted</td></tr>
</table>

The road network is a **directed graph**: a road goes from its `source` intersection to its `target` intersection, and a two-way street is two roads.

## 2. Where the cost is

On the server, the counts come out of about 23 million map-matched points for the day. Each count is a sort by trip and time, a shift that pairs each road with the next road of the same trip, and a group-by. That is $O(n\log n)$ on all cores in **polars**, which keeps every column as a contiguous Arrow array. The step takes minutes and a few gigabytes of memory, and it is the only expensive one. Everything this series computes starts after it.

The class tables have 49 or 343 rows. Their linear algebra (eigenvectors, currents, the class-level Hodge decomposition) runs on $7\times7$ NumPy arrays in microseconds. The road-level analysis of tutorial 6 does not reduce as far. It keeps one number per pair of roads leaving the same intersection (13,072 directed pairs) and works with sparse matrices of 6,536 columns.

## 3. Where each result is computed

| result | function | module |
|---|---|---|
| fuzzy classes of the trips | `FuzzyAnalyzer`, `ChooserBestGaussianParameters` | `scripts/fuzzy_analyzer.py`, `scripts/fuzzy_choose_best_gaussian.py` |
| classes of the roads | `add_subnet_class_columns`, `compute_hierarchical_class`, `expand_classification_by_contagion` | `scripts/fuzzy_subnet*.py`, `scripts/hierarchical_contagion.py` |
| $p(h_{t+1}\mid h_t)$, by time bin, topological baseline | `compute_random_walk_transitions(_temporal)`, `compute_geometric_adjacency_matrix` | `scripts/random_walk_classes.py` |
| a real test of the Markov property | `chapman_kolmogorov_check` | same module |
| Markov order | `MarkovianityCheck` | `scripts/markov_order.py` |
| eigenvector, currents | `compute_eigenvalues_eigenvector_transition_matrix`, `compute_currents_in_detailed_balance_matrix` | `scripts/random_walk_classes.py` |
| road-level Hodge decomposition | `compute_pairwise_matrix_from_transition_in_time`, `build_all_operators`, `decompose_pairwise` | `scripts/Hodgeroutine/` |
| class-level sources and sinks | `hodge_decompose_affinity` | `scripts/Hodgeroutine/detailed_balance_hodge_decomposition.py` |
| the tables above | `export_tutorial_statistics.py` | `scripts/` |
