---
title: "Embedding a complete graph with minorminer"
repo: unlearnable_games
order: 3
has_animation: true
has_runnable: true
excerpt: "Every agent talks to every other one; every qubit has 15 or 20 neighbours. Chains, the clique embedding of minorminer.busclique against the general heuristic, dead qubits, and everything that went wrong on the way."
---

The planner's problem from the [previous tutorial]({{ '/tutorials/unlearnable_games/02-the-planner-on-a-quantum-annealer/' | relative_url }}) couples **every pair** of agents: its graph is the complete graph $K_N$, with $N(N-1)/2$ edges (12 720 at $N=160$). A D-Wave chip couples a qubit only to its neighbours on a fixed sparse graph. Bridging the two is **minor embedding**, and for a dense problem it is the step that decides almost everything else.

The figures here are made by the project's `src/visualization/embedding_explanation/` and by `skgame/optim/embedding.py`, which wraps the [minorminer](https://github.com/dwavesystems/minorminer) library.

## 1. The hardware graphs

![Zephyr and Pegasus]({{ '/assets/tutorials/unlearnable_games/embed-step02_hardware.png' | relative_url }})

| | Zephyr $Z(12,4)$ (Advantage2) | Pegasus $P_{16}$ (Advantage) |
|---|---|---|
| nominal qubits | 4800 | 5640 |
| couplers per qubit | **20** | **15** |
| working qubits on the chip we used | 4566 (`Advantage2_system1`) | 5627 (`Advantage_system4`) |

Each qubit is a long superconducting loop, either vertical or horizontal. A vertical loop crosses many horizontal ones, and couplers sit at the crossings ("internal"). Couplers also join consecutive qubits on the same line ("external") and parallel neighbours ("odd").

## 2. The idea: a chain is a minor

If no qubit can reach all the others, make each **agent a chain** $C_i$ of qubits:

* the qubits of a chain are connected on the chip, and coupled ferromagnetically with strength $-c$ so they agree;
* for every pair of agents $i,j$ there is **at least one coupler** between $C_i$ and $C_j$, which carries $W_{ij}$.

Contracting each chain to a point then gives back $K_N$: $K_N$ is a *minor* of the hardware graph. If every chain is intact, the physical energy equals the logical one plus a constant, so the ground states agree.

## 3. The clique embedding: one vertical plus one horizontal segment

For a complete graph there is a construction that is close to optimal (Boothby, King & Raymond, 2016), implemented in `minorminer.busclique`. Each chain is **one vertical segment plus one horizontal segment**, joined at a corner:

![One chain]({{ '/assets/tutorials/unlearnable_games/embed-step05_one_chain.png' | relative_url }})

Place $N$ vertical and $N$ horizontal segments along a staircase, so that on one side of it every vertical segment crosses every horizontal one. Then every pair $\{i,j\}$ meets at the crossing of $V_i$ with $H_j$, or of $V_j$ with $H_i$:

![The crossbar]({{ '/assets/tutorials/unlearnable_games/embed-step07_crossbar.png' | relative_url }})

Adding the chains one at a time on the real graphs (dotted: the couplers to the chains already placed):

| Zephyr | Pegasus |
|---|---|
| ![]({{ '/assets/tutorials/unlearnable_games/embed-animation_zephyr.gif' | relative_url }}) | ![]({{ '/assets/tutorials/unlearnable_games/embed-animation_pegasus.gif' | relative_url }}) |

busclique searches over block positions and staircases by dynamic programming, using only *intact* segments, for the largest $N$ and then the shortest chains. It takes milliseconds and caches the result. In the project:

```python
from minorminer.busclique import find_clique_embedding
emb = find_clique_embedding(N, target_graph, use_cache=True)   # {spin i: [qubits of C_i]}
```

## 4. Against the general heuristic

`minorminer.find_embedding` (Cai, Macready & Roy, 2014) works for *any* problem graph. It places chains while temporarily allowing qubits to be shared, then repeatedly re-routes each chain along weighted shortest paths, with a penalty that grows exponentially with sharing, until no qubit is shared. Here are both methods on a small Zephyr $Z(3,4)$ of 336 qubits, as $N$ grows to its largest clique of 40:

![busclique vs find_embedding]({{ '/assets/tutorials/unlearnable_games/embed-heuristic-vs-clique.gif' | relative_url }})

![Chain length and time]({{ '/assets/tutorials/unlearnable_games/embed-heuristic-vs-clique.png' | relative_url }})

On a chip this small the heuristic still succeeds, with chains of similar length. But they are **uneven** (3 to 5 qubits against a uniform 4 at $N=40$), they wander across the chip, and finding them takes **seconds instead of milliseconds**: about 500 times slower at $N=40$, and the gap grows with $N$. On the full chips, the project measured longer and much more uneven chains and minutes per embedding. Uneven chains are not only ugly: they break at different rates and freeze at different moments of the anneal, so a single chain strength cannot suit them all. For $K_N$ the clique embedding is the default, and the heuristic is kept as a baseline (`qpu:zephyr:minorminer`).

## 5. What all-to-all costs on the real chips

These are the embeddings actually used in the campaign, read from `results/sk/embeddings/<chip>/clique/N….json`:

![Chains on the real chips]({{ '/assets/tutorials/unlearnable_games/embed-real-chips.png' | relative_url }})

* **Qubits grow like $N^2$**: 2540 qubits for 160 agents. The size of the chip is not the limit; its connectivity is.
* **Chains grow linearly with $N$**. On the ideal graphs Zephyr's chains would follow $N/16+2$ and Pegasus's $N/12+2$ (dotted), so Zephyr should win clearly, thanks to its 20 couplers per qubit.
* **On the real Zephyr chip that advantage disappeared.** `Advantage2_system1` had 4566 working qubits out of 4800 (4.9 % missing). busclique can only use intact segments, so the largest clique fell from **184** on the ideal graph to **105**, and the chains became as long as Pegasus's: 13 qubits at $N=104$ instead of about 8. The Pegasus chip had only 13 dead qubits out of 5640, kept a clique of 177, and followed its ideal curve.

The project's simulation of random defects shows the same fragility. With 2 % of qubits missing, the largest clique already drops from 184 to about 163 on Zephyr, and from 180 to about 151 on Pegasus:

![Dead qubits]({{ '/assets/tutorials/unlearnable_games/embed-step10_defects.png' | relative_url }})

A clique embedding needs long, *unbroken* lines of qubits, so a single dead qubit removes a whole segment.

## 6. The difficulties we actually ran into

**1. The chip changes under you.** A QPU's working graph changes between calibrations. An embedding computed one day, or on the ideal graph, can contain a qubit that is dead the next day, and the call then fails with `DisconnectedChainError`. The project now validates every cached embedding against the solver's current graph before each run and records a fingerprint of the graph (`graph_sha1`) in every result file. During the campaign the Pegasus solver itself changed, from `Advantage_system4` (largest clique 177) to `Advantage_system6` (175), so every call records which chip ran it.

**2. Long chains cost twice.** A chain of $L$ qubits has $L-1$ places to break. It must be held by a coupling $c$ that is large compared with the *field* the other $N-1$ agents exert on it. That field is $O(1)$ while a single coupling is $O(1/\sqrt N)$. The QPU's couplers live in $[-1,1]$, so the chain couplings set the full scale, and every logical coupling is squeezed to about $1/(p\sqrt{N-1})$ of the range. At $N=104$ that is 1.6–4 %, comparable with the machine's analogue control error. This is the core of the [calibration tutorial]({{ '/tutorials/unlearnable_games/04-calibration-and-results/' | relative_url }}).

**3. Couplings must be split.** When two chains meet at more than one coupler, `embed_bqm` divides $W_{ij}$ among them: about 1.2 couplers per pair on Zephyr and 1.1 on Pegasus. Each piece is then even smaller relative to the noise.

**4. The extended coupler range is not automatic.** Both chips accept chain couplings down to $-2$, which would leave twice the room for the logical problem. `DWaveCliqueSampler` uses this range, but `FixedEmbeddingComposite`, which the project uses so that both machines get identical settings, does not. A run with `--extended-j-range` gave no measurable gain, and whether the range was really applied is still to be checked in the saved calls.

**5. A library bug at small N.** Without its disk cache, `busclique` crashed (`std::bad_alloc`) or hung on cliques of 8 or fewer variables. The workaround in `embedding.py` embeds $K_{12}$ and keeps the first $N$ chains, which is still a valid embedding of $K_N$. Building the animation above hit the same hang until it went through the project's wrapper.

**6. Synced folders and caches.** minorminer keeps its clique cache inside the virtual environment and updates it by renaming a temporary file. With the project in OneDrive, the sync client held the file open, the rename failed with `PermissionError`, and a QPU run stopped. No QPU time was lost, because finished calls were already saved. The fix: compute each largest clique once in memory, retry a locked file with back-off, and fall back to the uncached computation. The broader lesson: keep long, stateful runs out of synced folders.

## 7. The arithmetic of chains

The cell below turns the chain-length laws into the quantities that matter for the solution: qubits, the coupling squeeze, and the relative control error $\varepsilon=\sigma\sqrt{|E|}\,p\sqrt{N-1}$. Here $\sigma\approx0.02$ is the absolute error on a coupler and $|E|$ the couplers per pair. Change the chain-strength prefactor `p` or the noise `sigma`. When $\varepsilon$ approaches 1, the chip holds a *different* economy from the one we gave it.

{% capture code %}
import numpy as np, matplotlib.pyplot as plt

p, sigma = 6.0, 0.02                     # <- chain-strength prefactor, coupler control error
N = np.arange(8, 181)
chips = {"Zephyr (ideal)":  (N / 16 + 2, 1.2, 184, "#2c6fbb"),
         "Pegasus (ideal)": (N / 12 + 2, 1.1, 180, "#c0392b")}

fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
for name, (L, E, nmax, col) in chips.items():
    ok = N <= nmax
    rms = 1 / (p * np.sqrt(N - 1))             # programmed rms of an SK coupling
    eps = sigma * np.sqrt(E) * p * np.sqrt(N - 1)
    ax[0].plot(N[ok], (N * np.ceil(L))[ok], color=col, label=name)
    ax[1].plot(N[ok], rms[ok], color=col, label=name)
    ax[2].plot(N[ok], eps[ok], color=col, label=name)
    n1 = N[ok][np.argmax(eps[ok] >= 1)] if (eps[ok] >= 1).any() else None
    print(f"{name:16s} N=104: chains {np.ceil(104/16+2) if 'Zep' in name else np.ceil(104/12+2):.0f} qubits, "
          f"rms coupling {1/(p*np.sqrt(103)):.3f}, eps {sigma*np.sqrt(E)*p*np.sqrt(103):.2f}; eps >= 1 from N = {n1}")
ax[0].set_title("physical qubits ≈ N·L"); ax[1].set_title("SK coupling / full range")
ax[1].axhspan(0.01, 0.03, color="#ddd"); ax[1].set_yscale("log")
ax[2].set_title("relative control error ε"); ax[2].axhline(1, color="k", ls="--", lw=1)
for a in ax: a.set_xlabel("N"); a.legend(fontsize=8)
plt.tight_layout()
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy,matplotlib" %}

With $p=6$, the value the calibration ended up imposing at large $N$, and $\sigma=0.02$, $\varepsilon$ crosses 1 around $N\approx60$. That is where the [QPU reads]({{ '/tutorials/unlearnable_games/02-the-planner-on-a-quantum-annealer/' | relative_url }}) stopped landing near the optimum. With $p=3$ it would not happen before $N\approx230$, beyond the size of either chip. So the chain strength, not the chain length alone, decides where the annealer fails.

## 8. Takeaways

* For a complete graph use the **clique embedding** (`busclique` / `DWaveCliqueSampler`): uniform, short chains in milliseconds. The general heuristic is slower and uneven.
* Size limits come from **connectivity and defects**, not from the qubit count: 105 agents on a 4566-qubit Zephyr chip.
* Compute embeddings on the **working graph of the day**, validate them before each run, and save them with the results.
* Every qubit added to a chain is paid for in **precision**. The next tutorial measures that price: [calibration and results]({{ '/tutorials/unlearnable_games/04-calibration-and-results/' | relative_url }}).
