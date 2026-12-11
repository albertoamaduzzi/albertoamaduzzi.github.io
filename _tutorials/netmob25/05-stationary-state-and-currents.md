---
title: "Stationary state and detailed-balance currents"
repo: netmob25
order: 5
has_runnable: true
excerpt: "The eigenvector of the transition rates, why its agreement with the measured occupation is not a test, the currents J that measure the departure from detailed balance, and the two cycles they form."
---

A column-stochastic matrix $\pi$ has an eigenvalue 1. The corresponding eigenvector, normalised to sum 1, is the **stationary distribution**

$$
\pi\, p^{\mathrm{eq}} = p^{\mathrm{eq}},\qquad \sum_h p^{\mathrm{eq}}_h = 1 .
$$

A stronger property is **detailed balance**: in equilibrium, every pair of classes exchanges as many vehicles in one direction as in the other. Its violation is measured by the currents

$$
J_{hh'} = \pi_{hh'}\,p_{h'} - \pi_{h'h}\,p_h ,
$$

the net probability flow from $h'$ to $h$ per step. $J$ is antisymmetric. Each column sums to zero when $p = p^{\mathrm{eq}}$, so what flows into a class also flows out of it. A non-zero $J$ is then made of **cycles**: probability that circulates $a\to b\to c\to a$ without changing the occupations. Tutorial 7 turns the same rates into a potential.

## Data in memory

<table class="mem">
<tr><th>object</th><th>mathematics</th><th>in memory</th></tr>
<tr><td>counts (given)</td><td>$N(h'\to h)$</td><td><code>class_transition_counts_2023-08-04.csv</code>, 49 rows</td></tr>
<tr><td>transition rates</td><td>$\hat\pi$</td><td><code>pandas.DataFrame</code> 7 × 7 float64 (<code>observed_matrix</code> of tutorial 3), index = destination, columns = origin</td></tr>
<tr><td>spectrum</td><td>$\lambda_k$, $v_k$</td><td>dict from <code>compute_eigenvalues_eigenvector_transition_matrix</code>: <code>eigenvalues</code> (complex128, 7), <code>eigenvectors</code> (complex128, 7 × 7), <code>stationary_distribution</code> (<code>pandas.Series</code>, 7)</td></tr>
<tr><td>occupation (given)</td><td>$p(h_t)$</td><td><code>class_occupation_2023-08-04.csv</code>, 7 rows of point counts</td></tr>
<tr><td>currents</td><td>$J_{hh'}$</td><td><code>pandas.DataFrame</code> 7 × 7 float64, antisymmetric</td></tr>
</table>

`np.linalg.eig` on a $7\times7$ dense matrix takes microseconds.

## 1. The stationary distribution

```python
# scripts/random_walk_classes.py, compute_eigenvalues_eigenvector_transition_matrix
A = pi_matrix.to_numpy()
eigenvalues, eigenvectors = np.linalg.eig(A)                    # general (non-symmetric) eigenproblem
stationary_index = int(np.argmin(np.abs(eigenvalues - 1.0)))    # the eigenvalue closest to 1
stationary_vec = np.real(eigenvectors[:, stationary_index])
if stationary_vec.sum() < 0:
    stationary_vec = -stationary_vec                            # eig returns it up to a sign
stationary_vec = stationary_vec / stationary_vec.sum()          # a probability, not a unit vector
```

On 4 August 2023, $p^{\mathrm{eq}}$ = (0.043, 0.059, 0.163, 0.226, 0.428, 0.050, 0.031) for classes 0 to 6. The fraction of points recorded on each class, $p(h_t)$, agrees with it to the third decimal.

### Why this agreement is not a test

The agreement looks like strong evidence for a Markov process in equilibrium. It is mostly a consequence of how both quantities are counted. Take **any** set of sequences, Markov or not, and estimate $\hat\pi$ from the pairs. Write $n_{h'}$ for the number of pairs that start in $h'$ and $m_h$ for the number that end in $h$. Then $$(\hat\pi\, n)_h = m_h$$ exactly. The pairs that start in $h$ and those that end in $h$ differ only by the first and the last point of each trip. So $n$ is an eigenvector of $\hat\pi$ up to the endpoints, and the occupation counted on points is $n$ plus the endpoints:

$$
\hat\pi\, \hat p \approx \hat p\quad\text{with an error of order}\quad \frac{\#\text{trips}}{\#\text{points}} .
$$

With 23 M points and trips of tens of roads, the error is a fraction of a per cent. The comparison would fail only if the occupation were measured on something other than the points the pairs come from. Examples are vehicles counted at a fixed time, or the inductive-loop counts the paper uses to cross-validate the classes.

The reference implementation `scripts/paper_reference/markov_process.py` measures the occupation differently from production: its `observed_occupation_fractions` counts **distinct trips** per class, not points. The two definitions give different numbers, and only the production one makes $p^{\mathrm{eq}}\approx p(h_t)$ automatic. The paper should state which one it reports.

The test the Markov property does require is now in the code: `chapman_kolmogorov_check` compares the observed $k$-step matrix with $\hat\pi^{\,k}$ for $k = 1,\dots,5$. On synthetic data it returns differences of about 0.005 for a Markov chain and 0.2 for a chain with memory.

## 2. Detailed-balance currents

```python
# scripts/random_walk_classes.py, compute_currents_in_detailed_balance_matrix
Pi = pi_matrix.reindex(index=classes, columns=classes, fill_value=0.0).to_numpy()
p_aligned = p.reindex(classes).fillna(0.0).to_numpy()
J = Pi * p_aligned[np.newaxis, :] - Pi.T * p_aligned[:, np.newaxis]     # J[h, h'] = pi[h, h'] p[h'] - pi[h', h] p[h]
```

Broadcasting builds the two $7\times7$ flow matrices without a loop. `Pi * p[None, :]` scales column $h'$ by $p_{h'}$ (the flow out of $h'$). `Pi.T * p[:, None]` is the same matrix transposed.

<figure>
<img src="{{ '/assets/tutorials/netmob25/currents.png' | relative_url }}" alt="Antisymmetric heatmap of detailed-balance currents between the seven classes">
<figcaption>$J_{hh'}$ with $p = p^{\mathrm{eq}}$; row $h$, column $h'$; red: net flow from $h'$ to $h$. The largest entry is $\lvert J_{32}\rvert \approx 0.004$, from class 2 to class 3.</figcaption>
</figure>

<details class="fig-code" markdown="1">
<summary>Code behind this figure</summary>

<span class="step in">input</span> `observed_matrix` (7 × 7, from the given counts) and `eigen_results["stationary_distribution"]` (Series, 7).

<span class="step fn">computation</span>

```python
# pipeline/9_compute_random_walk_classes.ipynb, cell 44
df_currents = compute_currents_in_detailed_balance_matrix(observed_matrix, eigen_results["stationary_distribution"])
```

<span class="step out">output</span> a 7 × 7 antisymmetric DataFrame, drawn in full. The flows themselves ($$\pi_{hh'}p_{h'}$$), against which $J$ should be compared, are not drawn; the cell below prints them.

<span class="step draw">drawing</span>

```python
# scripts/random_walk_classes.py, plot_currents_matrix(df_currents, output_matrices_dir, date)
vabs = np.nanmax(np.abs(df_currents.to_numpy()))
sns.heatmap(df_currents, annot=True, cmap="RdBu_r", center=0, vmin=-vabs, vmax=vabs, fmt=".3f")
plt.xlabel(r"Class ($h'$)"); plt.ylabel(r"Class ($h$)")
```
</details>

**Small compared with what?** Unlike the occupation, $J$ is not forced to zero by the counting. A set of trips can go round a cycle of classes more often in one direction than in the other. The right scale for $J_{hh'}$ is the flow it is a difference of. The relative imbalance

$$
\frac{N(h'\to h) - N(h\to h')}{N(h'\to h) + N(h\to h')}
$$

is computed below from the counts. The currents close into two cycles. One is $2\to3\to4\to2$: vehicles climb from class 2 to class 3 to class 4, and come back from class 4 to class 2 directly; the imbalance of its legs is 2–7%. The other is $4\to6\to5\to4$, among the three fastest classes: its legs $4\to6$ and $6\to5$ are unbalanced by 14% and 19%, the way back $5\to4$ by 2%. With hundreds of thousands to millions of moves per pair, both are far beyond the counting noise. Detailed balance is therefore a good first approximation, but its departures have a structure, and the relative imbalance is the number to report, not $\max\lvert J\rvert$.

## 3. Try it: the currents of 4 August 2023

{% capture code %}
import numpy as np, pandas as pd

def given(name):
    """The statistical tables of tutorial 1, from this site's assets."""
    url = "{{ '/assets/tutorials/netmob25/data/' | relative_url }}" + name
    try:
        from pyodide.http import open_url
        return pd.read_csv(open_url(url))
    except ImportError:
        return pd.read_csv("assets/tutorials/netmob25/data/" + name)

cnt = given("class_transition_counts_2023-08-04.csv")
occ = given("class_occupation_2023-08-04.csv")
N = cnt.pivot(index="next_class", columns="prev_class", values="n_moves").to_numpy(float)   # N[h, h'] = N(h' -> h)
pi = N / N.sum(axis=0)

w, v = np.linalg.eig(pi)
p_eq = np.real(v[:, np.argmin(np.abs(w - 1))]); p_eq /= p_eq.sum()
p_obs = occ.n_points.to_numpy() / occ.n_points.sum()
print("p_eq :", p_eq.round(3)); print("p_obs:", p_obs.round(3), " (agreement forced by the counting)")
print("second eigenvalue |lambda_2| =", round(float(np.sort(np.abs(w))[-2]), 3), "(how fast the chain forgets its start)")

J = pi * p_eq[None, :] - pi.T * p_eq[:, None]
print("columns of J sum to", np.abs(J.sum(axis=0)).max().round(12))
for (a, b) in [(2, 3), (3, 4), (4, 2), (4, 6), (6, 5), (5, 4)]:
    fwd, back = N[b, a], N[a, b]
    print(f"{a} -> {b}: {int(fwd):>9,} moves, back {int(back):>9,}, J = {J[b, a]:+.4f}, "
          f"relative imbalance {(fwd - back) / (fwd + back):+.1%}")
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy,pandas" %}
