---
title: "Solving the optimisation problem"
repo: dwave_for_mobility
order: 4
has_animation: true
has_runnable: true
excerpt: "From a day of trains to 80 qubits' worth of problem: choosing the sub-problem, embedding it in the QPU, tuning λ₁ and the chain strength, and the run on D-Wave Advantage."
---

We now have networks, days of trains with their conflicts, and the [path Hamiltonian]({{ '/tutorials/dwave_for_mobility/03-choosing-the-hamiltonian/' | relative_url }}) whose couplings come from the simulator. This step turns those into calls to a D-Wave quantum annealer, under a hard budget: **180 seconds of QPU time**, in total.

## 1. From a day to a problem that fits

A day has up to 32 000 trains; a QPU has a few thousand qubits, and each variable needs several of them. So the problem sent to the machine is a **sub-problem of 20 trains**, chosen where it hurts most: starting from the most congested (station, slot) of the day, trains are added greedily, each time the one that clashes with most of those already selected.

Each train gets **4 candidates**: its path as it is, or delayed by 1, 2 or 3 slots. That gives **80 variables**. Two variables are coupled when the two trains, on those candidates, would enter a shared station within the headway. This pattern of couplings comes from the schedule in milliseconds, without running the simulator, and it is all the embedding needs.

## 2. Embedding: from variables to qubits

The QPU's qubits are not all connected to each other. A variable coupled to 40 others must be represented by a **chain** of physical qubits, held together by a strong ferromagnetic coupling (the *chain strength*), so that together they reach all their partners. Finding chains is the **minor-embedding** problem. It was solved offline, in the *working* graph of each machine, with dead qubits and couplers removed: on `Advantage_system6`, 28 qubits of the ideal Pegasus graph are dead, and 2 of 2 embeddings computed on the ideal graph turned out invalid on the real chip.

Denser traffic means denser problems and longer chains. Mean over the 30 graphs at each density:

| trains per station | density of the problem | Pegasus `Advantage_system6`: embedded, qubits, mean chain | Zephyr `Advantage2_system4`: embedded, qubits, mean chain |
|---|---|---|---|
| 1 | 0.18 | 30/30, 82, 1.5 | 30/30, 78, 1.4 |
| 10 | 0.32 | 30/30, 430, 5.4 | 29/30, 393, 4.9 |
| 50 | 0.55 | 30/30, 602, 7.5 | 18/30, 482, 6.0 |
| 500 | 0.71 | 30/30, 683, 8.5 | 12/30, 573, 7.2 |

A finding along the way: at 40 trains every network family gives a nearly dense conflict graph. **The amount of traffic, not the layout of the tracks, is what decides how hard the problem is to embed.**

Here is what the QPU actually sees for one configuration (grid, 16 nodes, 10 trains per station):

![Ising couplings of one configuration]({{ '/assets/tutorials/dwave_for_mobility/ising_adjacency_grid_16_r10__Advantage_system6.png' | relative_url }})

On the left, the couplings at the tuned $\lambda_1 = 51$: the one-hot blocks (one 4×4 block per train) dominate everything, with $J$ up to 25 against about 1 for the collisions. In the middle, the collisions alone, which are the data that actually describe the trains. This imbalance is exactly the hardware-scale problem of the previous tutorial.

## 3. Tuning λ₁: large enough, but no larger

$\lambda_1$ must make the ground state valid (one path per train), but every unit above what is needed shrinks the resolution of the delay costs on the hardware. The tuning rule uses one property of the model: **a valid state pays no penalty, so its energy does not depend on $\lambda_1$.** Valid energies found at different $\lambda_1$ are therefore directly comparable.

1. Sweep $\lambda_1$ over $\{0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2\} \times$ the bound.
2. At each value, sample; keep every read, and mark the valid ones.
3. $E^*$ = the lowest valid energy over the whole sweep. **$\lambda_1^*$ = the smallest $\lambda_1$ that reached $E^*$.**

Try the dynamics yourself. Small $\lambda_1$: the annealer happily breaks one-hot (red rows). Large $\lambda_1$: rows are valid, but the landscape becomes rugged and the anneal freezes early in a poor valid state. Use **100 reads** at several values to watch the trade-off.

{% include tutorials/animation.html id="anneal-paths" src="/assets/tutorials/dwave_for_mobility/anneal-paths.js" caption="Single-flip simulated annealing on a random path QUBO with 10 trains × 4 candidates. An illustration of the dynamics, not repository data." %}

The same sweep on the real QPU, for the configuration shown above (315 reads per value):

![Energy distributions per lambda_1 on the QPU]({{ '/assets/tutorials/dwave_for_mobility/energy_distributions_grid_16_r10__Advantage_system6__cs2.0.png' | relative_url }})

Below 15 no read is valid. From there the fraction of valid reads (blue) rises to 26% at $\lambda_1 = 51$ and then falls, while the invalid reads (grey) spread to ever higher energies. Summarised as a landscape:

![lambda_1 landscape]({{ '/assets/tutorials/dwave_for_mobility/lambda_landscape_grid_16_r10__Advantage_system6__cs2.0.png' | relative_url }})

Here $\lambda_1^* = 51$, right at the computed bound. That is not the rule: over the 180 configurations, $\lambda_1^*$ was at 0.1 × the bound in 35 of them and at 2 × in 7, so the grid does not always bracket it.

![lambda_1 star of every configuration]({{ '/assets/tutorials/dwave_for_mobility/lambda_star_all__cs2.0.png' | relative_url }})

**Chain strength.** It was tuned the same way, with a pilot and then a sweep of prefactors 1.5, 2 and 3 × the largest coupling, choosing the one with the most valid reads. 2.0 won in 153 of the 180 configurations.

## 4. Spending the 180 seconds

The QPU time was planned in code before any call. A pilot measured the real cost of a call (about 16 ms of programming plus 133 µs per read), and a guard logs the *measured* time of every call and refuses one that would cross the budget.

| step | what | QPU time |
|---|---|---|
| pilots | time per read, first chain strength | a few s |
| $\lambda_1$ sweep | 180 configurations × 8 values × 315 reads | 87.2 s |
| chain-strength sweep | 180 configurations × 3 prefactors × 100 reads | 15.9 s |
| **solve** | 180 configurations at $(\lambda_1^*, \text{chain strength})$, 399 105 reads | **73.9 s** |
| **total** | | **176.9 of 180 s** |

## 5. What came out

For the configuration followed throughout, 17% of the reads at $\lambda_1^*$ are valid, and the best valid state has energy 118.5:

![Energy distribution of the solver run]({{ '/assets/tutorials/dwave_for_mobility/energy_distribution_grid_16_r10__Advantage_system6.png' | relative_url }})

Over all configurations the median fraction of valid reads is 12% (up to 95%; one configuration had none). With more reads concentrated at $\lambda_1^*$, the best valid energy improved on the sweep's $E^*$ in 66 configurations, matched it in 66 and was worse in 47. This one is among the worse: 118.5 against 114.

The best valid state, read back as a timetable:

![Schedule and problem graph of the best valid state]({{ '/assets/tutorials/dwave_for_mobility/schedule_problem_link_grid_16_r10__Advantage_system6.png' | relative_url }})

(1) The time–stop diagram of the chosen state: blue trains run on time, red ones were delayed, stars mark the crossings that remain. (2) The problem as a graph, one node per train, with the collisions that are active in this state in bold. (3) The link between the two: a crossing in the timetable is an edge in the problem graph.

## Try it yourself

The cell reproduces the tuning rule on a random path QUBO of 12 trains, with a vectorised simulated annealer standing in for the QPU: sweep $\lambda_1$, keep the valid reads, find $E^*$ and $\lambda_1^*$.

{% capture code %}
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)
T, K, HEADWAY = 12, 4, 2                       # trains, candidates, headway
n = T * K
w = np.array([2 if c % 3 == 0 else 1.5 if c % 5 == 0 else 1 for c in range(T)])
a = np.repeat(w, K) * np.tile(np.arange(K), T)          # delay of each candidate run alone
S = np.zeros((n, n))                                    # clash couplings between different trains
for c in range(T):
    for d in range(c + 1, T):
        if rng.random() < 0.35:
            D = rng.integers(-2, 3)
            for p in range(K):
                for q in range(K):
                    g = abs(D + p - q)
                    if g < HEADWAY:
                        S[c*K+p, d*K+q] = S[d*K+q, c*K+p] = min(w[c], w[d]) * (HEADWAY - g) * 1.5
train = np.repeat(np.arange(T), K)
same = (train[:, None] == train[None, :]) & ~np.eye(n, dtype=bool)
# bound: dropping a train saves at most its own cost plus its worst clash with each other train
worst = [max(a[i] + sum(S[i, train == d].max() for d in range(T) if d != train[i]) for i in range(c*K, c*K+K)) for c in range(T)]
bound = max(worst) + 1

def energy(X, lam):                                       # X: (reads, n) of 0/1
    m = X.reshape(len(X), T, K).sum(2)
    return X @ a + 0.5 * np.einsum("ri,ij,rj->r", X, S, X) + lam * ((m - 1) ** 2).sum(1)

def anneal(lam, reads=150, sweeps=120):
    B = a - lam; Q = S + 2 * lam * same                  # linear and quadratic parts of the QUBO
    X = rng.integers(0, 2, (reads, n)).astype(float)
    for t in np.geomspace(3 * lam, 0.05, sweeps):
        for i in rng.permutation(n):
            dE = (1 - 2 * X[:, i]) * (B[i] + X @ Q[i])
            flip = (dE <= 0) | (rng.random(reads) < np.exp(-np.clip(dE, 0, None) / t))
            X[flip, i] = 1 - X[flip, i]
    return X

mults = [0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2]
frac, Ev = [], []
for m in mults:
    lam = m * bound
    X = anneal(lam)
    ok = (X.reshape(len(X), T, K).sum(2) == 1).all(1)
    frac.append(ok.mean())
    Ev.append(energy(X[ok], lam).min() if ok.any() else np.nan)
Ev = np.array(Ev)
E_star = np.nanmin(Ev)
i_star = int(np.flatnonzero(np.isclose(Ev, E_star))[0])
print(f"bound = {bound:.1f}   E* = {E_star:.1f}   lam1* = {mults[i_star]} x bound = {mults[i_star]*bound:.1f}")
for m, f, e in zip(mults, frac, Ev):
    print(f"  {m:5.2f} x bound: {f:5.1%} valid, lowest valid energy {e:7.1f}")

fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
lam = np.array(mults) * bound
ax[0].plot(lam, Ev - E_star, "o-", c="gray"); ax[0].plot(lam[i_star], 0, "*", ms=18, c="#e4572e", label="lam1*")
ax[0].axvline(bound, ls=":", c="gray"); ax[0].set_ylabel("lowest valid energy - E*"); ax[0].legend()
ax[1].bar(lam, frac, width=bound * 0.08, color="#2f7f93"); ax[1].set(xlabel="lam1", ylabel="valid reads")
plt.tight_layout()
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy,matplotlib" %}

## What we learned, and what is still open

* The pipeline works end to end, from synthetic networks to 399 105 QPU reads, with every intermediate result signed and reproducible.
* **Size and density, more than penalty values, decide what the hardware can resolve.** The one-hot penalty dominates the couplings, and the delay costs live close to the noise.
* Low penalties with **a posteriori filtering** of invalid reads are a real option: in 113 of the 180 configurations $\lambda_1^*$ was at most 0.3 × the bound.
* Open questions: the run on Zephyr (`Advantage2_system4`, which embeds the denser problems with shorter chains but was not available when the solver was launched); tuning $\lambda_1$ and the chain strength *together*; replacing the mock simulator with a real one; and the comparison that matters in the end, whether the annealer beats a classical search of the same budget.
