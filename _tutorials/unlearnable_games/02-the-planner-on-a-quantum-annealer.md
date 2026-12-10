---
title: "The planner on a quantum annealer"
repo: unlearnable_games
order: 2
has_animation: true
has_runnable: true
excerpt: "Welfare maximisation as an Ising problem, the QPU pipeline with a 178-second budget, and the result: both D-Wave machines find the exact optimum of every economy up to 24 agents."
---

In the [first tutorial]({{ '/tutorials/unlearnable_games/01-the-economic-game/' | relative_url }}) the agents learned on their own and froze below the optimum. Now a central planner chooses for everybody, and the planner is a **D-Wave quantum annealer**.

## 1. Welfare is an Ising energy

The planner maximises the average reward, which is the same as minimising

$$
H(S)=-\sum_{i<j}W_{ij}S_iS_j,\qquad W_{ij}=\tfrac12(J_{ij}+J_{ji}),\qquad \mathcal R_N=-\frac{2H}{N}.
$$

This is an **Ising problem with no fields**: exactly the native input of a quantum annealer, which minimises $\sum_i h_is_i+\sum_{i<j}J_{ij}s_is_j$ over spins $s_i=\pm1$. The project builds it in `skgame/optim/problem.py`:

```python
def to_bqm(self):
    """dimod BinaryQuadraticModel (SPIN) with E = H(S)."""
    iu = np.triu_indices(self.N, 1)
    quad = {(int(i), int(j)): -float(self.W[i, j]) for i, j in zip(*iu)}
    return dimod.BinaryQuadraticModel({}, quad, 0.0, dimod.SPIN)
```

No penalty terms or constraints are needed: every one of the $2^N$ configurations is a legal economy. Only $2^{N-1}$ are distinct, because $S$ and $-S$ give the same welfare. The difficulty is entirely in the landscape: exponentially many satisfied states, as the previous tutorial showed. For large $N$ the best welfare tends to $\mathcal R_\infty=0.7632\,(2-\varepsilon)$, the Parisi value of the spin glass.

## 2. What the annealer does

A quantum annealer starts its qubits in a superposition of all configurations, with a strong transverse field, and slowly turns that field off while turning the problem on. If the change is slow enough and the machine cold and precise enough, the qubits end near the ground state. Each **read** (one anneal, 20 µs here, then readout) gives one configuration. A call to the QPU asks for about a thousand reads and keeps them all.

Two practical problems stand between the Ising energy above and the chip:

1. **The chip is not all-to-all.** Every agent interacts with every other one, but each qubit has only 15 (Pegasus) or 20 (Zephyr) neighbours. Each agent must become a **chain** of qubits. This is the [embedding tutorial]({{ '/tutorials/unlearnable_games/03-embedding-with-minorminer/' | relative_url }}).
2. **The chains must be held together** by a coupling strong enough not to break but weak enough not to drown the problem. This is the [calibration tutorial]({{ '/tutorials/unlearnable_games/04-calibration-and-results/' | relative_url }}).

## 3. The experiment

The planner was tested on four problem classes, from easy to hard, with 5 random economies each, for $N=8,16,\dots,160$ agents:

| class | $\varepsilon$ | $J_0$ | for the planner |
|---|---|---|---|
| `eps0_J03` | 0 | 3 | ferromagnetic: cooperative, easy |
| `eps0_J01` | 0 | 1 | boundary |
| `eps0_J00` | 0 | 0 | pure spin glass: hard |
| `eps1_J00` | 1 | 0 | spin glass, non-reciprocal game |

Two machines solved the same instances: **Advantage2_system1** (Zephyr topology) and **Advantage_system4/6** (Pegasus). All QPU time came from one Leap allocation of about **178 seconds**, so the pipeline (`main_simulation.py`) is built around a budget:

```text
init        create the instances (no QPU)
budget      predict the cost of everything (no QPU)
calibrate   one chain strength per (machine, N): ~9 s of QPU
budget --fill   size the reads per call to spend what is left
run         the experiment: 660 calls, 1041 reads each
report      best configuration per call vs the reference
compare     QPU vs classical solvers vs the game (CPU only)
```

Every QPU command has a hard `--budget-seconds` cap and is resumable. The main run used **147.1 s**: 96.8 s on Pegasus over 400 calls and 50.3 s on Zephyr over 260 calls. Zephyr fits at most 104 agents with all-to-all couplings, Pegasus 177, so above $N=104$ only Pegasus ran.

Every call saved the instance, the embedding, the exact physical problem sent and every read. Any number below can be recomputed from the files.

## 4. Small economies: the exact optimum, every time

For $N\le24$ the exact optimum can be found by enumerating all $2^{N-1}$ configurations (8.4 million at $N=24$). Against that reference, the result is clean: **all 120 calls** (3 sizes × 4 classes × 5 instances × 2 machines) **contain the exact optimum**, and already in the raw reads, without classical post-processing.

How *often* does a read hit it, and what happens as $N$ grows? The animation shows, for one pure spin-glass economy at each $N$, the distribution of the ~1000 reads by their distance from the reference: 0 means the optimum, 0.1 means 10 % less welfare. The coloured bars are the raw reads, the black outline the same reads after a greedy single-flip descent on the CPU.

![The distribution of QPU reads as N grows]({{ '/assets/tutorials/unlearnable_games/qpu-reads.gif' | relative_url }})

On this economy:

* **Zephyr** keeps most of its reads on the optimum up to $N=24$ (100 %, 75 % and 68 % within 1 % at $N=8,16,24$).
* **Pegasus** degrades earlier: 21 % at $N=16$, and none at $N=24$, although its best read is still optimal.
* From $N=64$ on, **not one read in a thousand is within 1 %** on either machine. The best read is 4–40 % short and the typical one about 60 %. Greedy polishing brings the typical read back to about 10 %, but that is classical work.

Above $N=24$ the reference is the best solution found by any method, since no certified optimum is available. Why the slide is so abrupt is a story about chains and noise, told in the [calibration tutorial]({{ '/tutorials/unlearnable_games/04-calibration-and-results/' | relative_url }}).

## 5. Check the QPU's answer yourself

The cell loads one real economy of 16 agents (`instances/eps0_J00/N0016.npz`, instance 0) and every distinct read that both QPUs returned for it. It then enumerates all $2^{15}=32\,768$ configurations to find the true optimum, and lets the learning agents of the game try the same economy for comparison.

{% capture code %}
from pyodide.http import open_url
import json, numpy as np, matplotlib.pyplot as plt

d = json.loads(open_url("{{ '/assets/tutorials/unlearnable_games/sk-N16-qpu-reads.json' | relative_url }}").read())
N, J = d["N"], np.array(d["J"])
W = (J + J.T) / 2; np.fill_diagonal(W, 0)
reward = lambda S: np.einsum("ki,ij,kj->k", S, W, S) / N

# exact optimum: all configurations with S_0 = +1
idx = np.arange(2 ** (N - 1))
S_all = np.where((idx[:, None] >> np.arange(N - 1)) & 1, -1.0, 1.0)
S_all = np.hstack([np.ones((len(idx), 1)), S_all])
R_all = reward(S_all)
R_opt = R_all.max()
print(f"exact optimum over {len(idx)} configurations: R = {R_opt:.6f}")

fig, ax = plt.subplots(figsize=(8, 3.4))
ax.hist(R_all, bins=80, color="#ccc", density=True, label="all configurations")
for m, col in (("qpu_zephyr_clique", "#2c6fbb"), ("qpu_pegasus_clique", "#c0392b")):
    q = d["qpu"][m]
    S = np.array([[1.0 if c == "+" else -1.0 for c in s] for s in q["S"]])
    R, cnt = reward(S), np.array(q["count"])
    hit = cnt[np.isclose(R, R_opt)].sum() / cnt.sum()
    print(f"{q['solver']:>20}: {cnt.sum()} reads, best R = {R.max():.6f}, "
          f"reads at the exact optimum: {hit:.1%}, chain-strength prefactor p = {q['p']}")
    ax.hist(R, bins=40, weights=cnt / cnt.sum() * 40 / (R.max() - R.min() + 1e-9), histtype="step", lw=2,
            color=col, label=q["solver"])
ax.axvline(R_opt, color="k", ls="--", lw=1, label="exact optimum")
ax.set_xlabel("average reward $R_N$"); ax.legend(fontsize=8); plt.tight_layout()

# the game on the same economy (T = 0, alpha = 0.1), 200 random starts
rng = np.random.default_rng(0)
Q = rng.standard_normal((200, N))
for _ in range(400):
    S = np.where(Q >= 0, 1.0, -1.0); Q = 0.9 * Q + 0.1 * S @ J.T
S = np.where(Q >= 0, 1.0, -1.0)
print(f"the game, 200 starts: reaches the optimum in {np.isclose(reward(S), R_opt).mean():.0%} of them, "
      f"median reward {np.median(reward(S)):.4f}")
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy,matplotlib" %}

The grey histogram is the welfare of a random choice. The QPU reads pile up at the right edge, on the optimum, while the learning agents of the game freeze, more often than not, on a satisfied but worse state.

## 6. What comes next

At small $N$ the annealer is an excellent planner. The interesting part is what breaks as $N$ grows, and it starts with getting a complete graph onto a sparse chip: [embedding with minorminer]({{ '/tutorials/unlearnable_games/03-embedding-with-minorminer/' | relative_url }}).
