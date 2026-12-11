---
title: "The transition matrix between road classes"
repo: netmob25
order: 3
has_runnable: true
excerpt: "From the 49 counts of moves between road classes to the column-stochastic matrix π of transition rates: the normalisation, the comparison with what the topology alone allows, and the check that π does not change through the day."
---

The state of a vehicle, at this level of description, is the class $h\in\{0,\dots,6\}$ of the road it is on (tutorial 2). A trip becomes a sequence of classes, one per road crossed. If the sequence were a Markov chain, all of it would be summarised by one matrix of **transition rates**:

$$
\pi_{hh'} = \Pr\left(h_{t+1} = h \mid h_t = h'\right),\qquad \sum_h \pi_{hh'} = 1 .
$$

The convention is **column-stochastic**: the column $h'$ is the origin, the row $h$ the destination, and every column sums to 1. The matrix keeps the self-loops: a vehicle that goes from one road of class 4 to another road of class 4 makes the move $4\to4$.

## Data in memory

<table class="mem">
<tr><th>object</th><th>mathematics</th><th>in memory</th></tr>
<tr><td>the counts (given)</td><td>$N(h'\to h)$</td><td><code>class_transition_counts_2023-08-04.csv</code>: 49 rows, <code>prev_class</code>, <code>next_class</code>, <code>n_moves</code> (int64); read as a <code>pandas.DataFrame</code> (long format)</td></tr>
<tr><td>totals per origin</td><td>$N(h') = \sum_h N(h'\to h)$</td><td>one more column, <code>total_from_prev</code></td></tr>
<tr><td>the rates</td><td>$\hat\pi_{hh'} = N(h'\to h)/N(h')$</td><td>column <code>transition_prob</code> of the same 49-row table, then a 7 × 7 float64 <code>pandas.DataFrame</code>, index = destination, columns = origin (wide format)</td></tr>
<tr><td>the topological baseline (given)</td><td>$A_{hh'}$</td><td><code>geometric_adjacency_2023-08-04.csv</code>: 49 rows <code>from_class</code>, <code>to_class</code>, <code>n_junctions</code></td></tr>
<tr><td>the time-resolved counts (given)</td><td>$N(h'\to h, T)$, 96 bins $T$ of 15 minutes</td><td>≤ 96 × 49 rows with the extra column <code>time_interval</code> (<code>"HH:MM-HH:MM"</code>)</td></tr>
</table>

On 4 August 2023 the 49 counts add up to 22.5 million moves. Nothing on this page costs more than a pivot of 49 numbers.

## 1. From counts to rates

`compute_conditional_probabilities` is the generic estimator of a conditional probability from counts, used across the project. On the server it is applied to the table of moves; here it starts from the counts, which is the same thing after the first `group_by`:

```python
# scripts/from_observations_to_conditional_probabilities.py
counts = df_data.group_by(conditioning_vars + [conditioned_var]).count().rename({"count": col_count})   # N(A, B)
total_counts = counts.group_by(conditioning_vars).agg(pl.col(col_count).sum().alias(col_total_count))   # N(B)
df_result = counts.join(total_counts, on=conditioning_vars, how="left").with_columns(
    (pl.col(col_count) / pl.col(col_total_count)).alias(col_prob))                                       # P(A | B)
```

with `conditioned_var = "next_hierarchical_class"` and `conditioning_vars = ["prev_hierarchical_class"]`. The long table becomes the matrix by a pivot, a transposition and a normalisation of the columns (notebook 9, cell 40):

```python
observed_matrix = df_probs.pivot(index="prev_hierarchical_class", columns="next_hierarchical_class",
                                 values="transition_prob").fillna(0)                       # rows = origin
observed_matrix = observed_matrix.reindex(index=classes, columns=classes, fill_value=0).T  # now columns = origin
observed_matrix = observed_matrix.div(observed_matrix.sum(axis=0), axis=1).fillna(0)       # columns sum to 1
```

The counts were made, on the server, by pairing every road of a trip with the **next road of the same trip** after sorting by time. The end of one trip and the start of the next are never paired.

## 2. What the topology alone would give

A move $h'\to h$ is possible only where a road of class $h'$ ends at an intersection where a road of class $h$ starts. The **geometric baseline** counts those junctions on the map and normalises them the same way:

$$
\pi^{\mathrm{adj}}_{hh'} = \frac{A_{hh'}}{\sum_h A_{hh'}},\qquad A_{hh'} = \#\{(j, i):\ j\in h',\ i\in h,\ \mathrm{target}(j) = \mathrm{source}(i)\}.
$$

```python
# scripts/random_walk_classes.py, compute_geometric_adjacency_matrix (core)
df_from = df_edges.select([pl.col("target").alias("join_node"), pl.col("hierarchical_class").alias("class_j")])
df_to   = df_edges.select([pl.col("source").alias("join_node"), pl.col("hierarchical_class").alias("class_i")])
df_pairs = df_from.join(df_to, on="join_node", how="inner")             # every (incoming road, outgoing road) at a node
adjacency_counts = df_pairs.group_by(["class_i", "class_j"]).count()   # A[h, h'], 49 numbers
```

This baseline describes a driver who, at each intersection, picks one of the outgoing roads at random. The difference between the two matrices is what the drivers' choices add to the map.

<figure>
<img src="{{ '/assets/tutorials/netmob25/transition-vs-geometric.png' | relative_url }}" alt="Two 7 by 7 heatmaps: observed transition rates and the geometric baseline">
<figcaption>4 August 2023. Left: the observed rates $\hat\pi_{hh'}$ (column = origin). Right: the geometric baseline $\pi^{\mathrm{adj}}_{hh'}$. Both are dominated by the diagonal (staying in the same class). The observed diagonal is lower for classes 0–3 (0.49–0.57 against 0.67–0.78) and much higher for classes 5 and 6 (0.50 and 0.72 against 0.35 and 0.44). From class 5, the baseline sends 57% of the moves into class 4; the vehicles send 43%.</figcaption>
</figure>

<details class="fig-code" markdown="1">
<summary>Code behind this figure</summary>

<span class="step in">input</span> the two statistical tables of tutorial 1:

```python
df_counts = given("class_transition_counts_2023-08-04.csv")   # (49, 3): prev_class, next_class, n_moves
df_adj    = given("geometric_adjacency_2023-08-04.csv")       # (49, 3): from_class, to_class, n_junctions
```

<span class="step fn">computation</span> both are pivoted with the origin in the columns and normalised by column:

```python
observed_matrix = df_counts.pivot(index="next_class", columns="prev_class", values="n_moves")
observed_matrix = observed_matrix / observed_matrix.sum(axis=0)
df_adj_stoch = df_adj.pivot(index="to_class", columns="from_class", values="n_junctions")
df_adj_stoch = df_adj_stoch.div(df_adj_stoch.sum(axis=0), axis=1).fillna(0)
```

<span class="step out">output</span> two `pandas.DataFrame` of shape (7, 7), float64, columns summing to 1. Both are drawn in full. The counts behind each column (from 0.7 to 9.7 million moves for the observed matrix, from 17 to 6,474 junctions for the baseline) are not drawn.

<span class="step draw">drawing</span>

```python
# pipeline/9_compute_random_walk_classes.ipynb, cell 40
fig, axes = plt.subplots(1, 2, figsize=(18, 7))
sns.heatmap(observed_matrix, annot=True, cmap="YlGnBu", vmin=0, vmax=1, ax=axes[0], fmt=".3f")
sns.heatmap(df_adj_stoch, annot=True, cmap="YlOrRd", vmin=0, vmax=1, ax=axes[1], fmt=".3f")
for ax in axes:
    ax.set_xlabel(r"From Class ($j$)"); ax.set_ylabel(r"To Class ($i$)")
```
</details>

## 3. Are the rates the same at every hour?

A Markov chain in equilibrium has one $\pi$. Traffic has a daily cycle: the number of vehicles changes by an order of magnitude between night and rush hour. The test is to recompute the rates in every 15-minute bin $T$ and see whether they move. The estimator is the same, with one more conditioning variable:

```python
# scripts/random_walk_classes.py, compute_random_walk_transitions_temporal (the line that differs)
df_probs_temporal = compute_conditional_probabilities(df_counts_by_bin, conditioned_var="next_hierarchical_class",
    conditioning_vars=["time_interval", "prev_hierarchical_class"], ...)        # P(h_{t+1} | h_t, T)
```

A move belongs to the bin of its **origin**: a move that starts at 07:44:50 and ends at 07:45:10 belongs to 07:30–07:45.

<figure>
<img src="{{ '/assets/tutorials/netmob25/transitions-in-time.png' | relative_url }}" alt="Seven panels, one per origin class: transition rates to every class against the hour of day">
<figcaption>One panel per origin class $h'$; each colour is a destination $h$; each point is $\hat\pi_{hh'}(T)$ for a 15-minute bin between 06:00 and 20:00. The dashed horizontal lines are the averages over the bins; the vertical lines mark 07:00 and 18:00. The rates are flat to within a few hundredths through the day, while the traffic itself varies by a factor of several.</figcaption>
</figure>

<details class="fig-code" markdown="1">
<summary>Code behind this figure</summary>

<span class="step in">input</span>

```python
df_probs_temporal: pd.DataFrame   # up to 96 x 49 rows: time_interval str ("06:00-06:15"), prev_hierarchical_class,
                                  # next_hierarchical_class, transition_count, total_from_prev, transition_prob
```

<span class="step fn">computation</span> the start hour of each bin, the window 06:00–20:00, and the average of each $(h', h)$ over the bins shown:

```python
# scripts/random_walk_classes.py, plot_temporal_transitions_by_class(df_probs_temporal, out, date, hour_start=6, hour_end=20)
df["hour_decimal"] = df[COL_TIME_INTERVAL].apply(lambda s: int(s[:2]) + int(s[3:5]) / 60)
df = df[(df["hour_decimal"] >= 6) & (df["hour_decimal"] <= 20)]
df_averages = df.groupby([COL_PREV_HIERARCHICAL_CLASS, COL_NEXT_HIERARCHICAL_CLASS])[COL_TRANSITION_PROB].mean()
```

<span class="step out">output</span> 57 bins × 49 pairs are drawn. The counts (`transition_count`, `total_from_prev`) are not, so the figure does not show how many moves each point rests on. Night bins, where the counts are small, are outside the window.

<span class="step draw">drawing</span> one panel per origin class:

```python
for ax, start_class in zip(axes.ravel(), all_classes):
    d = df[df[COL_PREV_HIERARCHICAL_CLASS] == start_class].sort_values("hour_decimal")
    for dest_class in all_classes:
        t = d[d[COL_NEXT_HIERARCHICAL_CLASS] == dest_class]
        ax.plot(t["hour_decimal"], t[COL_TRANSITION_PROB], "o-", color=color_dict[dest_class], label=f"→ {dest_class}")
        ax.axhline(df_averages.loc[(start_class, dest_class)], ls="--", color=color_dict[dest_class], alpha=0.5)
    for h in (7, 18):
        ax.axvline(h, ls=":", color="red")
```
</details>

**What the figure establishes.** The aggregate rates are time-invariant through the active hours, even though the number of vehicles is not. This is the sense in which the paper speaks of a Markov process "in equilibrium": the population behaves as if each vehicle moved between classes with fixed probabilities. It does not yet say that a single vehicle has no memory. Tutorial 4 tests that on triplets. A second test is now in the code: `chapman_kolmogorov_check` compares the observed $k$-step matrix with $\hat\pi^k$, which a Markov chain must satisfy and a chain with memory does not.

## 4. Try it: the rates of 4 August 2023

The cell reads the two statistical tables from this site, builds $\hat\pi$ and $\pi^{\mathrm{adj}}$, and prints the numbers quoted in the caption above. It also shows the scale of each column.

{% capture code %}
import numpy as np, pandas as pd

def given(name):
    """The statistical tables of tutorial 1, from this site's assets."""
    url = "{{ '/assets/tutorials/netmob25/data/' | relative_url }}" + name
    try:
        from pyodide.http import open_url          # in the browser
        return pd.read_csv(open_url(url))
    except ImportError:                             # outside the browser, from the site's folder
        return pd.read_csv("assets/tutorials/netmob25/data/" + name)

df_counts = given("class_transition_counts_2023-08-04.csv")
df_adj = given("geometric_adjacency_2023-08-04.csv")
print("given:", df_counts.shape, "and", df_adj.shape, "| moves in total:", f"{df_counts.n_moves.sum():,}")

N = df_counts.pivot(index="next_class", columns="prev_class", values="n_moves")      # row = destination
pi = N / N.sum(axis=0)                                                              # columns sum to 1
A = df_adj.pivot(index="to_class", columns="from_class", values="n_junctions")
pi_adj = A / A.sum(axis=0)

out = pd.DataFrame({"moves from h'": N.sum(axis=0).astype(int), "stay (observed)": np.diag(pi),
                    "stay (topology)": np.diag(pi_adj)})
out.index = [c.replace("class_", "") for c in out.index]
print(out.round(3))
print("from class 5 into class 4: observed", round(pi.loc["class_4", "class_5"], 3),
      " topology", round(pi_adj.loc["class_4", "class_5"], 3))
print("largest |observed - topology|:", round(float(np.abs(pi.to_numpy() - pi_adj.to_numpy()).max()), 3))
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy,pandas" %}

The two slow-street classes, 0 and 1, rest on about one million moves each, and class 4 on almost ten million. Every entry of $\hat\pi$ is therefore known to the third decimal. The differences from the topology are not sampling noise.
