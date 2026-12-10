---
title: "Why this Hamiltonian"
repo: dwave_for_mobility
order: 3
has_animation: true
has_runnable: true
excerpt: "From a sort to a real combinatorial problem: the triplet Hamiltonian, what each penalty does, and why we moved to a path formulation whose couplings come from the simulator."
---

A quantum annealer minimises a **QUBO**: an energy that is a quadratic function of binary variables,

$$
E(x) = \sum_i a_i\, x_i + \sum_{i<j} J_{ij}\, x_i x_j, \qquad x_i \in \{0, 1\}.
$$

Everything we want, both the cost to minimise and the rules a schedule must obey, has to be written in this form. This tutorial explains the choices: what the variables are, which terms appear, and why the model that finally ran on the QPU is not the first one we wrote.

## A first model that was too easy

The first idea ("model 1") decided, at each time and for each track section, which train starts. Looked at closely, for a single section that is just *dispatch the most delayed train first*: a **sort**, not a combinatorial problem. Nothing for an annealer to do.

The difficulty comes from **coupling through the trains**. If train A yields to B at station $s_1$, A arrives later at $s_2$ and may now conflict with C there. Decisions for the *same train at different stations*, and for *different trains at the same station*, interact. The Hamiltonian has to contain exactly those couplings.

## The triplet Hamiltonian

**Variables.** One binary variable per triplet (train $c$, leg $k$, slot $j$):

$$
x_{c,k,j} = 1 \iff \text{train } c \text{ enters its } k\text{-th station at slot } j .
$$

Each leg has a **window** of candidate slots $e_k, \dots, e_k + W$, where $e_k$ is the earliest slot the train can make it given its initial delay. So the inherited delay propagates by construction, and $W$ is the largest extra delay the optimiser may add.

**Energy** (all terms non-negative, to be minimised):

$$
\begin{aligned}
H \;=\;& \sum_{c,k,j} w_c\,(j - \text{sched}_{c,k})\, x_{c,k,j} && \text{delay}\\
+\;& \lambda_1 \sum_{c,k} \Big(\sum_j x_{c,k,j} - 1\Big)^2 && \text{one-hot}\\
+\;& \lambda_2 \sum_{c,k}\; \sum_{j' < j + \tau_k}\; x_{c,k,j}\, x_{c,k+1,j'} && \text{precedence}\\
+\;& \lambda_3 \sum_{s}\; \sum_{c < c'}\; \sum_{|j - j'| < h}\; x_{c,k,j}\, x_{c',k',j'} && \text{headway}
\end{aligned}
$$

| term | what it does | what goes wrong without it |
|---|---|---|
| delay | entering late costs $w_c$ per slot: high-speed 2, intercity 1.5, regional 1 | ground states are arbitrary among the valid ones; priorities do nothing |
| one-hot | exactly one entry slot per (train, leg) | a train can **vanish**: the cheapest way to avoid every conflict |
| precedence | couples **consecutive legs of one train**: it cannot enter $k+1$ before it has crossed $k$ | a train "teleports" ahead of its own delay |
| headway | couples **different trains at the same station** within a band in time | everybody leaves as early as possible and trains collide |

The one-hot term is quadratic only thanks to a property of binary variables: $x^2 = x$, so $(\sum x - 1)^2 = 1 - \sum x + 2\sum_{i<j} x_i x_j$. It becomes a bias $-\lambda_1$ on every slot and a coupling $2\lambda_1$ between every pair of slots of the same leg.

## See each term at work

The smallest instance that shows everything: two trains, A and B, cross two stations $s_0 \to s_1$, each taking 2 slots, with headway 2. A starts one slot late, so both want $s_0$ at slot 1. That gives 16 variables, and all $2^{16} = 65\,536$ states are enumerated every time you move a slider.

{% include tutorials/animation.html id="toy-hamiltonian" src="/assets/tutorials/dwave_for_mobility/toy-hamiltonian.js" caption="Exhaustive ground state of the toy triplet QUBO. Use the presets to switch one term off at a time." %}

What the presets show (the same cases are checked in the repository's unit tests):

* **reference** ($\lambda = 10$): two ground states of energy 6. One train goes first and the other waits 2 slots, and the tie between A and B is exact.
* **penalties 0.5**: the ground state has only B. A simply disappears, because violating one-hot twice costs 1, less than the 6 of waiting.
* **no precedence**: four ground states of energy 6. Press **Next ground state**: in two of them a train enters $s_1$ before it could have crossed $s_0$.
* **no headway**: "do nothing" wins with energy 2, with both trains in the same station at the same time.
* **A heavier** ($w_A = 2$): the tie breaks and A goes first (energy 8 against 12).

## Why the penalties cannot simply be made huge

The penalties must be **large enough** that every ground state is a valid schedule. A bound for that is computed from the instance; for long paths it grows with the length, since $\lambda_2 > w h (L-1)$ and $\lambda_3 > w h L$, and $\lambda_1$ grows with both.

They must also be **small enough** for the hardware. A QPU accepts fields $h \in [-4, 4]$ and couplings $J \in [-1, 1]$, so every coefficient is rescaled by one factor $\alpha$, fixed by the *largest* coefficient, which is always a penalty. One slot of delay of the lightest train becomes $\alpha\, w_{\min}$ in hardware units, while the device's control errors are fixed in hardware units. **Raising a penalty raises the noise on every delay cost.**

On the 8-train demo (560 variables) no choice of $\lambda_1$ could make one slot of delay larger than an assumed noise of 0.01 hardware units. Halving the window helped more than any tuning of the penalties: **the size of the problem, not the value of the penalty, decides.**

## The model that ran: one variable per (train, candidate path)

This led to a change of formulation. Instead of choosing a slot for every leg, each train chooses one of a few **candidate paths**: its timetable as it is (the "planner" choice), or delayed by $d = 1, 2, 3$ slots.

$$
H = \sum_{c,p} a_{c,p}\, x_{c,p} \;+\; \sum_{c<c'} \sum_{p,p'} J_{(c,p),(c',p')}\, x_{c,p}\, x_{c',p'} \;+\; \lambda_1 \sum_c \Big(\sum_p x_{c,p} - 1\Big)^2
$$

* $a_{c,p}$ is the weighted delay of train $c$ on path $p$ when it runs alone.
* $J$ is **measured with the simulator, not chosen**: $J = T(c \text{ on } p,\ c' \text{ on } p') - T(c \text{ on } p) - T(c' \text{ on } p')$, the extra weighted delay the simulator's rule charges when the two trains meet. The cascade of waits is included.

| | triplet $(c, k, j)$ | path $(c, p)$ |
|---|---|---|
| variables | legs × $(W+1)$: 560 in the demo | trains × candidates: **80** (20 trains × 4) |
| precedence $\lambda_2$ | needed, grows with path length | **gone**: a path is consistent by construction |
| headway $\lambda_3$ | a penalty, with a cascade bound | **gone as a penalty**: a clash is a real cost $J$ |
| where the rules of conflict live | hand-coded in the QUBO | in the simulator; the QUBO only reads them |

The price is an approximation. For **two trains**, $E + \text{const}$ equals the simulated cost exactly, for every pair of candidates. For more trains, $J$ is a second-order expansion: three-body effects (A delays B, which then clashes with C) are missed. The cell below checks both statements.

An honest note: we expected the path encoding to also make the hardware scale easier. It did not. With 80 variables the largest field still makes one unit of delay about 0.015 hardware units, about the same as the 560-variable triplet demo. What decides is the degree of the variables and the largest cost, not their number.

## Try it yourself

The cell builds the path QUBO of a small instance with the first-come-first-served simulator of [tutorial 2]({{ '/tutorials/dwave_for_mobility/02-thinking-about-trips/' | relative_url }}), then compares the QUBO's prediction with the full simulation for **every** combination of candidates: exact with 2 trains, approximate with 3 or more.

{% capture code %}
import itertools, numpy as np
import matplotlib.pyplot as plt

HEADWAY, HOP, CANDIDATES = 2, 2, 4          # candidate p = whole path delayed by p slots

# trains: weight, stations, timetable entry slots
TRAINS = [
    (2.0, [0, 1, 2, 3], [1, 3, 5, 7]),      # a high-speed train
    (1.0, [4, 1, 2, 5], [1, 3, 5, 7]),      # a regional train crossing it at stations 1 and 2
    (1.0, [6, 2, 3, 7], [2, 4, 6, 8]),      # a third train meeting both at stations 2 and 3
]

def cost(choice):
    """Simulate the trains in `choice` = {train: candidate} first come first served
    (ties to the heavier train) and return the weighted delay at arrival."""
    trains = sorted(choice)
    taken, real = {}, {c: [] for c in trains}
    while True:
        req = []
        for c in trains:
            w, st, tt = TRAINS[c]; m = len(real[c])
            if m < len(st):
                req.append((tt[0] + choice[c] if m == 0 else real[c][-1] + HOP, -w, c))
        if not req: break
        rq, _, c = min(req)
        station, r = TRAINS[c][1][len(real[c])], rq
        while any(abs(t - r) < HEADWAY for t in taken.get(station, [])): r += 1
        taken.setdefault(station, []).append(r); real[c].append(r)
    return sum(TRAINS[c][0] * (real[c][-1] - TRAINS[c][2][-1]) for c in trains)

def build(n):
    """Path QUBO: a = delay of a candidate run alone (above the train's cheapest),
    J = extra delay when two trains meet, measured with the simulator."""
    V = [(c, p) for c in range(n) for p in range(CANDIDATES)]
    alone = {(c, p): cost({c: p}) for c, p in V}
    best = {c: min(alone[(c, p)] for p in range(CANDIDATES)) for c in range(n)}
    a = {(c, p): alone[(c, p)] - best[c] for c, p in V}
    J = {(u, v): cost({u[0]: u[1], v[0]: v[1]}) - alone[u] - alone[v]
         for u, v in itertools.combinations(V, 2) if u[0] != v[0]}
    return V, a, J, sum(best.values())

for n in (2, 3):
    V, a, J, const = build(n)
    pred, true = [], []
    for choice in itertools.product(range(CANDIDATES), repeat=n):
        x = list(enumerate(choice))
        pred.append(const + sum(a[v] for v in x) + sum(J[(u, v)] for u, v in itertools.combinations(x, 2)))
        true.append(cost(dict(x)))
    pred, true = np.array(pred), np.array(true)
    print(f"{n} trains: {len(V)} variables, {sum(1 for v in J.values() if v)} non-zero couplings, "
          f"max |QUBO - simulation| = {np.abs(pred - true).max():.2f}")
    plt.scatter(true, pred, label=f"{n} trains", alpha=0.6, s=40)
lo, hi = plt.xlim()
plt.plot([lo, hi], [lo, hi], "k--", lw=0.8)
plt.xlabel("weighted delay, full simulation"); plt.ylabel("QUBO energy + constant")
plt.title("pairwise QUBO: exact for 2 trains, approximate beyond"); plt.legend()
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy,matplotlib" %}

The one-hot penalty $\lambda_1$ is the only penalty left, and it has a bound computed from the data: dropping a train saves at most its own cost plus its worst clash with every other train. How large it should *actually* be on the device is a measurement, and it is the subject of the last step.

**Next:** [4 · Solving the optimisation problem]({{ '/tutorials/dwave_for_mobility/04-solving-the-optimization/' | relative_url }}).
