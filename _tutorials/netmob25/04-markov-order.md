---
title: "Markov order: does the next class depend on the previous one?"
repo: netmob25
order: 4
has_runnable: true
excerpt: "A likelihood-ratio (G) test of first-order against second-order dependence, computed from the counts of class triplets: the two conditional probabilities, the degrees of freedom, and why on millions of triplets the p-value alone says little."
---

Tutorial 3 showed that the population moves between classes with rates that do not change through the day. That is a statement about **averages over vehicles**. A single vehicle may still remember where it came from: a driver who left the ring road (class 5) for a radial road (class 4) is unlikely to turn back onto the ring road at the next junction. This page tests that memory.

## 1. The hypotheses

Let $$h_{t-1}, h_t, h_{t+1}$$ be three consecutive classes of one trip.

- **$H_1$, first order**: $$\Pr(h_{t+1}\mid h_t, h_{t-1}) = \Pr(h_{t+1}\mid h_t)$$. The previous class adds nothing.
- **$H_2$, second order**: the probability depends on the pair $$(h_{t-1}, h_t)$$.

Both are estimated from the **triplet counts** $N(a,b,c)$, the number of times three consecutive roads of a trip have classes $(a,b,c)$:

$$
\hat P_2(c\mid a,b) = \frac{N(a,b,c)}{\sum_{c'} N(a,b,c')},\qquad
\hat P_1(c\mid b) = \frac{\sum_a N(a,b,c)}{\sum_{a,c'} N(a,b,c')} .
$$

The **G statistic** is twice the log-likelihood ratio of the two models on the same triplets:

$$
G = 2\sum_{a,b,c} N(a,b,c)\,\ln\frac{\hat P_2(c\mid a,b)}{\hat P_1(c\mid b)} \;\xrightarrow{H_1}\; \chi^2_{\nu},
$$

with $\nu$ the number of free parameters of the second-order model minus those of the first-order one. The project counts only the transitions that occur, $$\nu = \sum_{(a,b)}(n_{ab}-1) - \sum_b (n_b - 1)$$, where $n_{ab}$ is the number of distinct next classes seen after the pair $(a,b)$, and $n_b$ after $b$.

## Data in memory

<table class="mem">
<tr><th>object</th><th>mathematics</th><th>in memory</th></tr>
<tr><td>triplet counts (given)</td><td>$N(a,b,c)$</td><td>at most $7^3 = 343$ rows: <code>prev_class</code>, <code>curr_class</code>, <code>next_class</code>, <code>N_triplet</code>; a <code>polars.DataFrame</code> (<code>item_triplets</code>)</td></tr>
<tr><td>pair counts</td><td>$\sum_a N(a,b,c)$</td><td>at most 49 rows: <code>curr_class</code>, <code>next_class</code>, <code>N_pair</code>, <code>N_state</code>, <code>P1</code></td></tr>
<tr><td>context counts</td><td>$\sum_c N(a,b,c)$</td><td>at most 49 rows: <code>prev_class</code>, <code>curr_class</code>, <code>N_context</code></td></tr>
<tr><td>joined table</td><td>$\hat P_2$, $\hat P_1$ per triplet</td><td><code>df_triplets</code> (pandas): the 343 rows with <code>N_context</code>, <code>P2</code>, <code>P1</code>, <code>sigma_contribution</code></td></tr>
<tr><td>result</td><td>$\sigma$, $G$, $\nu$, $p$, $N$, $G/2N$</td><td><code>df_stats</code>: one-row pandas table</td></tr>
</table>

The triplets are counted on the server, with `shift(1).over(trip)` and `shift(-1).over(trip)` after sorting each trip in time, so that a triplet never spans two trips. From the counts on, the test costs a few group-bys on at most 343 rows.

## 2. The code

```python
# scripts/markov_order.py, MarkovianityCheck._compute_statistics (abridged); item_triplets = the given counts
counts_pair = item_triplets.group_by(["curr_class", "next_class"]).agg(pl.col("N_triplet").sum().alias("N_pair"))
counts_curr = counts_pair.group_by(["curr_class"]).agg(pl.col("N_pair").sum().alias("N_state"))
df_p1 = counts_pair.join(counts_curr, on="curr_class").with_columns((pl.col("N_pair") / pl.col("N_state")).alias("P1"))
counts_context = item_triplets.group_by(["prev_class", "curr_class"]).agg(pl.col("N_triplet").sum().alias("N_context"))
df_p2 = item_triplets.join(counts_context, on=["prev_class", "curr_class"]).with_columns(
    (pl.col("N_triplet") / pl.col("N_context")).alias("P2"))
df_final = df_p2.join(df_p1.select(["curr_class", "next_class", "P1"]), on=["curr_class", "next_class"], how="left")

dof = (item_triplets.to_pandas().groupby(["prev_class", "curr_class"])["next_class"].nunique() - 1).sum() \
    - (counts_pair.to_pandas().groupby("curr_class")["next_class"].nunique() - 1).sum()
stats = compute_g_test_statistics(df_final.to_pandas(), count_col="N_triplet",
                                  prob_numerator_col="P2", prob_denominator_col="P1", dof=dof)
# scripts/statistics_utils.py: zeros replaced by 1e-10; sigma = sum N * log(P2 / P1); G = 2 sigma; p = chi2.sf(G, dof)
n_triplets = int(df_final["N_triplet"].sum())
effect_size_nats = stats["sigma"] / n_triplets                         # = G / 2N, added to df_stats
```

The pair counts are computed **from the triplets**, not from all the pairs of the data. The two models must be compared on exactly the same observations, and the triplets exclude the first and the last move of each trip.

## 3. The result, and what it does not say

The run printed in `pipeline/11_compute_markov_order.ipynb` (day 18 March 2023) gives

| $$\sigma = \sum N\ln(P_2/P_1)$$ | $G = 2\sigma$ | $\nu$ | $p$ |
|---|---|---|---|
| 55,534.8 | 111,069.7 | 97 | 0 (below double precision) |

so first order is **rejected**: individual trips have memory, as the paper says ("individual trajectories are not Markovian"). The size of the sample is the reason to be careful. Under $H_1$, $G$ has mean $\nu = 97$. Under any fixed deviation from $H_1$, $G$ grows linearly with the number of triplets $N$:

$$
\frac{G}{2N} \;\to\; \sum_{a,b} P(a,b)\, D_{\mathrm{KL}}\!\left(P_2(\cdot\mid a,b)\,\Vert\, P_1(\cdot\mid b)\right) = I(h_{t-1}; h_{t+1}\mid h_t),
$$

the conditional mutual information: the average information the previous class adds about the next one, in nats. **This**, not $p$, is the effect size. With tens of millions of triplets, a $G$ of $10^5$ is compatible with a memory of the order of $10^{-3}$ nats per step, a very small one.

The notebook printed only the four numbers above. `MarkovianityCheck` now also returns $N$ (`N_triplets`) and $G/2N$ (`effect_size_nats`) in `df_stats`, and prints them, so the next run reports how much memory there is, not only that there is some.

So the two statements of the project are consistent: a population with stable aggregate rates (tutorial 3), made of vehicles that individually remember their last move (this page).

## 4. Try it: power against sample size

The cell draws triplet counts directly, as multinomial samples, from two known models. One is a first-order chain. The other has memory: after a change of class, going back to the class just left is three times less likely. It runs the project's test on both, at two sample sizes.

{% capture code %}
import numpy as np, pandas as pd
from scipy.stats import chi2

P = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.3], [0.1, 0.2, 0.6]])      # column-stochastic, P[next, now]
p0 = np.array([0.3, 0.4, 0.3])

def triplet_probabilities(order):
    """Pr(a, b, c) for three consecutive classes; order 2: going back to a after a != b is 3x less likely."""
    T = np.zeros((3, 3, 3))
    for a in range(3):
        for b in range(3):
            q = P[:, b].copy()
            if order == 2 and a != b:
                q[a] *= 0.3; q /= q.sum()
            T[a, b] = p0[a] * P[b, a] * q
    return T / T.sum()

def given_triplet_counts(order, n, seed):
    """Stands for the table class_triplet_counts: one row per (prev, curr, next) with its count."""
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, triplet_probabilities(order).ravel()).reshape(3, 3, 3)
    a, b, c = np.indices(counts.shape)
    df = pd.DataFrame({"prev_class": a.ravel(), "curr_class": b.ravel(), "next_class": c.ravel(),
                       "N_triplet": counts.ravel()})
    return df[df.N_triplet > 0]

def g_test(tri):
    """MarkovianityCheck._compute_statistics, in pandas."""
    pair = tri.groupby(["curr_class", "next_class"])["N_triplet"].sum().rename("N_pair").reset_index()
    pair["P1"] = pair["N_pair"] / pair.groupby("curr_class")["N_pair"].transform("sum")
    tri = tri.assign(P2=tri["N_triplet"] / tri.groupby(["prev_class", "curr_class"])["N_triplet"].transform("sum"))
    m = tri.merge(pair[["curr_class", "next_class", "P1"]], on=["curr_class", "next_class"])
    sigma = float((m["N_triplet"] * np.log(m["P2"] / m["P1"])).sum())
    dof = int((tri.groupby(["prev_class", "curr_class"])["next_class"].nunique() - 1).sum()
              - (pair.groupby("curr_class")["next_class"].nunique() - 1).sum())
    N = int(tri["N_triplet"].sum())
    return 2 * sigma, dof, chi2.sf(2 * sigma, dof), N, sigma / N

for order in (1, 2):
    for n in (5_000, 50_000):
        G, dof, p, N, eff = g_test(given_triplet_counts(order, n, seed=3))
        print(f"order {order}, N = {N:>6} triplets: G = {G:8.1f}, dof = {dof}, p = {p:.2g}, G/(2N) = {eff:.4f} nats")
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy,pandas,scipy" %}

For the first-order model, $G$ stays near $\nu = 12$ whatever the size. For the model with memory, $G$ grows tenfold when the data grow tenfold, while $G/2N$ stays put: the p-value measures the amount of data, the ratio measures the memory. Change the seed: under $H_1$ a p-value below 0.05 still appears about once in twenty runs, as it should.
