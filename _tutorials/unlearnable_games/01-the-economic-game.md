---
title: "The economic game: agents that learn and settle for less"
repo: unlearnable_games
order: 1
has_animation: true
has_runnable: true
excerpt: "N agents, binary choices, rewards that depend on everybody else. How they learn, the four ways the learning can end, and why the result is 'satisficing' rather than optimal."
---

This series follows the project `Dimod/` in [Projects_master_HPQC](https://github.com/albertoamaduzzi/Projects_master_HPQC/tree/main/scripts/QuantumComputing/Dimod). The project reproduces the model of J. Garnier-Brun, M. Benzaquen and J.-P. Bouchaud, *Unlearnable games and "satisficing" decisions: a simple model for a complex world* ([arXiv:2312.12252](https://arxiv.org/abs/2312.12252)). It then asks a question the paper does not: **can a quantum annealer play the central planner of that economy?**

Everything on this page was produced by the project's own code: the package `skgame` (`skgame/model.py` for the game, `skgame/optim/regimes.py` for the regimes). The animations were rendered from it with matplotlib, and the Python cell at the end imports the same `model.py` into your browser.

## 1. Agents, choices and rewards

There are $N$ **agents**. Each one takes a binary decision $S_i=\pm1$: buy or sell, go or stay, cooperate or not. What agent $i$ earns depends on what *everyone else* does:

$$
R_i(S)=\sum_{j}J_{ij}S_j .
$$

$J_{ij}$ says how much $j$'s choice matters to $i$. In a large economy nobody knows these numbers, so the model draws them at random:

$$
J=\Big(1-\frac{\varepsilon}{2}\Big)J^S+\frac{\varepsilon}{2}J^A+\frac{J_0}{N},\qquad J^S\ \text{symmetric},\ J^A\ \text{antisymmetric},\ \text{entries}\sim\mathcal N(0,1/N).
$$

Two numbers shape the economy:

* **Reciprocity $\varepsilon$**: how much $J_{ji}$ resembles $J_{ij}$. At $\varepsilon=0$ the relation is mutual: if $j$ helps $i$, $i$ helps $j$. At $\varepsilon=1$ the two are independent. At $\varepsilon=2$ it is zero-sum: what one gains, the other loses.
* **Cooperation $J_0$**: a common positive bias. Large $J_0$ means everybody gains by doing the same thing.

With $J_0=0$ half of the couplings are positive and half negative, so the economy is **frustrated**: no choice can please everybody. In the triangle below the three pairs cannot all be satisfied at once, and in a random economy about half of all triangles are like that.

![Couplings and a frustrated triangle]({{ '/assets/tutorials/unlearnable_games/sk-network.png' | relative_url }})

## 2. How the agents learn

The agents do not compute anything global. Each one keeps an **incentive** $Q_i$, a running memory of what each choice has paid, and plays according to it:

$$
S_i(t)=\operatorname{sign}Q_i(t),\qquad
Q_i(t+1)=(1-\alpha)\,Q_i(t)+\alpha\,R_i(t).
$$

* $\alpha$ is the **memory-loss rate**: an agent remembers about the last $1/\alpha$ rounds.
* With noise, the choice is random: $P[S_i=\pm1]=\tfrac12(1\pm\tanh\beta Q_i)$. The temperature $T=1/\beta$ measures how erratic the decisions are.

This is ordinary reinforcement learning ("do more of what paid off"), and in the code it is four lines of `SKGame.run`:

```python
m = self.intentions(self.Q)      # tanh(beta Q), or sign Q at T = 0
S = self.decisions(m)            # draw the choices
R = self.rewards(S)              # R_i = sum_j J_ij S_j
self.Q *= (1.0 - a); self.Q += a * R
```

Here are 12 agents learning on one random economy with no noise. Red nodes play $+1$, blue nodes $-1$. Green edges are couplings that reward agreement, purple ones reward disagreement, and thicker means stronger. An agent with a **black ring is unsatisfied**: its choice goes against what the others push it to do. The game is run three times from three different random starting incentives.

![The game on 12 agents, from three starts]({{ '/assets/tutorials/unlearnable_games/game-network.gif' | relative_url }})

In every run the unsatisfied agents switch, the average reward climbs, and after a few rounds **nobody wants to change any more**. Where the game stops depends on where it started. Here two starts reach the best possible average reward, 1.225, and one freezes at 1.114. Nothing in the dynamics tells the agents that a better arrangement exists.

## 3. Four ways the learning can end

The same rule, with different $(\alpha,\varepsilon,T,J_0)$, ends in very different ways. These are the regimes the project studies (`skgame/optim/regimes.py`), each run on 48 agents. The top row shows every agent's choice over time; the bottom row the average reward, with the planner's optimum dashed.

![Five regimes of the game]({{ '/assets/tutorials/unlearnable_games/game-phases.gif' | relative_url }})

| regime | parameters | what happens |
|---|---|---|
| cooperative | $J_0=3$ | everyone aligns and the reward reaches the optimum: easy |
| **satisficing** | $\varepsilon=0,\ \alpha=0.1$ | decisions freeze, but **below the optimum** |
| no memory | $\alpha=1$ | agents over-react and flip back and forth: a 2-cycle |
| non-reciprocal | $\varepsilon=1$ | without reciprocity the decisions never settle: chaos |
| noisy | $T=4>T_c=2$ | too much noise: random play, reward near zero |

The full phase diagram, computed by the project (`output/figure/Fig01PhaseDiagram`), shows where each behaviour lives in the plane of reciprocity $\varepsilon$ and memory loss $\alpha$:

![Phase diagram of the game]({{ '/assets/tutorials/unlearnable_games/phase-diagram.png' | relative_url }})

The paper calls the economy **unlearnable** in the chaotic region: no amount of learning makes the decisions converge. Even where they do converge, there is a catch.

## 4. Satisficing: everyone content, nobody optimal

When the game freezes at $T=0$, $S_i=\operatorname{sign}R_i$ for every agent. In other words, every agent is satisfied: **a frozen state of the game is a Nash equilibrium**. But an economy has an enormous number of such states. Here are all $2^{14}$ configurations of a 14-agent economy, by energy (low = high total reward) and by distance from the best one. The red points are the states where everybody is satisfied:

![The landscape of a 14-agent economy]({{ '/assets/tutorials/unlearnable_games/sk-landscape.png' | relative_url }})

Their number grows like $e^{0.199\,N}$: exponentially many traps. The learning agents fall into one of them and stay there. On 64 agents and 128 runs, every frozen state has all agents satisfied (left), but the total reward stays a median **9.4 % below the optimum**, and the optimum was reached in **none** of the 128 runs (right):

![Satisficing gap]({{ '/assets/tutorials/unlearnable_games/sk-satisficing.png' | relative_url }})

This is Herbert Simon's *satisficing*: agents stop at "good enough". The gap is the price of decentralised learning.

## 5. Run the game yourself

The cell below downloads the project's own `skgame/model.py`, unchanged, and imports it into your browser. Change the regime and press **Run**. Try `alpha=1.0` (cycles), `eps=1.0` (chaos) or `beta=0.25` (noise).

{% capture code %}
from pyodide.http import open_url
open("skgame_model.py", "w").write(open_url("{{ '/assets/tutorials/unlearnable_games/skgame_model.py' | relative_url }}").read())
import numpy as np, matplotlib.pyplot as plt
from skgame_model import GameParams, SKGame, WindowRecorder

N, T = 64, 300
params = GameParams(N=N, alpha=0.1, beta=float("inf"), eps=0.0, J0=0.0)   # <- change me
game = SKGame(params, R=1, seed=1)
rec = WindowRecorder(0, T, store_m=False)
game.run(T, [rec])

S = rec.result()["S"][0].astype(float)          # (time, agent)
J = game.J[0]
R = np.einsum("ti,ij,tj->t", S, J, S) / N        # average reward R_N(t)
lam = S[-1] * ((J + J.T) / 2 @ S[-1])            # satisfaction of each agent at the end
print(f"final reward {R[-1]:.3f}; agents that changed in the last 10 steps: "
      f"{int((S[-10:] != S[-1]).any(0).sum())}; unsatisfied at the end: {int((lam < 0).sum())}")

fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax[0].imshow(S.T, aspect="auto", cmap="RdBu_r", interpolation="nearest")
ax[0].set_ylabel("agent")
ax[1].plot(R); ax[1].set_ylabel("$R_N(t)$"); ax[1].set_xlabel("time t")
plt.tight_layout()
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy,matplotlib" %}

## 6. Enter the planner

Suppose a **central planner** could see all of $J$ and choose every $S_i$ to maximise the *total* reward. The average reward is

$$
\mathcal R_N(S)=\frac1N\sum_iS_iR_i=\frac1N\sum_{i,j}S_iJ_{ij}S_j=-\frac{2}{N}H(S),\qquad H(S)=-\sum_{i<j}W_{ij}S_iS_j,\quad W=\tfrac12(J+J^\top).
$$

The antisymmetric part of $J$ drops out (what one gains, the other loses), and what remains is the energy of the **Sherrington–Kirkpatrick spin glass**. Maximising welfare is finding its ground state. That problem is NP-hard in general, and it is exactly the kind of problem a quantum annealer is built to attack. The [next tutorial]({{ '/tutorials/unlearnable_games/02-the-planner-on-a-quantum-annealer/' | relative_url }}) gives it to one.
