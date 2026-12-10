---
title: "Calibrating the annealer, and what it found"
repo: unlearnable_games
order: 4
has_animation: true
has_runnable: true
excerpt: "The chain strength is squeezed between broken chains and drowned couplings. How we calibrated it per machine and size, what the side experiments on annealing time and coupler range showed, and the results against classical planners and the game."
---

The [embedding]({{ '/tutorials/unlearnable_games/03-embedding-with-minorminer/' | relative_url }}) turned each agent into a chain of qubits. One number is now left to choose, and it decides most of the outcome: **how strongly to hold the chains together.**

## 1. One knob: the chain-strength prefactor $p$

Inside each chain the couplers are set to $-c$, with

$$
c=p\;J_{\rm rms}\sqrt{N-1}.
$$

$J_{\rm rms}\sqrt{N-1}$ is the typical size of the *field* that the other $N-1$ agents exert on one agent. So $p$ measures the chain's grip relative to the pull of the problem, and for an SK economy $c\simeq p$ at every $N$. The QPU then divides the whole problem by its largest coupling, which is $c$:

* **$p$ too small**: the field wins, chains break, and the read is not a valid set of decisions. It has to be repaired by majority vote.
* **$p$ too large**: chains hold, but every economic coupling shrinks to about $1/(p\sqrt{N-1})$ of the hardware range. The machine's control error of about 0.01–0.03 on each coupler then becomes as large as the couplings themselves, and the chip solves a **different economy**. More $p$ also makes the problem effectively hotter: $T_{\rm eff}\approx p/\beta_{\rm eff}$.

The project derives both bounds (see `prefactor_and_shimming.pdf` in the repository). The lower ones come from the fields at the low-energy states the anneal reaches; the upper ones from the control error $\sigma$:

![The window for p]({{ '/assets/tutorials/unlearnable_games/prefactor-window.png' | relative_url }})

The blue curve, the largest field at a local minimum, grows slowly, like $\sqrt{2\ln N}$. The noise ceilings fall like $1/\sqrt N$. **They cross**: for $\sigma=0.02$ somewhere around $N\approx150$–200, for $\sigma=0.03$ around $N\approx80$–90. Beyond that no $p$ is good, and calibration can only find the best point of a window that is closing.

## 2. The calibration we ran

The rule, implemented in `dwave_utils/coupling_scan.py`, is: for each machine and each $N$, run one pure-SK instance with 200 reads at $p=0.75$, then climb the grid $0.75,\,1,\,1.414,\,2,\,3,\,4,\,6$, and **stop at the first $p$ with no broken chain**. The result is shared by all four problem classes, because the chains depend on the machine and $N$, not on the economy. The total cost was about 9–13 s of QPU time for 33 (machine, $N$) pairs.

Here is the real scan, one frame per $N$. The top row shows the fraction of broken chains against $p$; the bottom row what each $p$ does to the economic couplings, with the grey band the control-error level. The star is the $p$ chosen.

![The calibration scan]({{ '/assets/tutorials/unlearnable_games/calibration-scan.gif' | relative_url }})

![p_opt against N]({{ '/assets/tutorials/unlearnable_games/p-opt.png' | relative_url }})

What it shows:

* **Small $N$ is easy.** Zephyr needs $p=0.75$–1 up to $N=24$, Pegasus 1.4–2. That is well below the theoretical lower bound of about 2.7. The bound is conservative: chains freeze early in the anneal, while the fields are still weak, and short chains rarely break.
* **Pegasus needs about twice Zephyr's $p$**, because its qubits have fewer couplers and its chains are longer.
* **"Zero broken chains" is too strict at large $N$.** At $N=104$ a call reads $104\times200=20\,800$ chains, so a break rate of one in ten thousand already fails the rule. The climb ran to the edge of the grid, $p=6$, for Pegasus from $N=56$ and for Zephyr from $N=72$. Look at the bottom row of the animation: at $p=6$ the couplings sit inside the noise band.

Re-reading the same scan with a tolerance of **1 % broken chains** gives very different choices:

| rule | Zephyr $p_{opt}$ | Pegasus $p_{opt}$ |
|---|---|---|
| 0 broken chains in 200 reads (used) | 0.75–3 up to $N=64$; **6** from $N=72$ | **6** from $N=56$ |
| ≤ 1 % of chains broken | 0.75–1.414 up to $N=80$; 2 at $N=88$–104 | 1–2 up to $N=120$; 3 at $N=128$–160 |

Allowing a few repaired chains would have kept the problem 2–3 times less compressed.

## 3. Side experiments: does time or range help?

With the main run finished, about 19 s of QPU time went into side experiments on 3 pure-SK instances with 500 reads each. The gap is the mean shortfall of the raw reads from the best known welfare:

![Annealing time and coupler range]({{ '/assets/tutorials/unlearnable_games/anneal-time.png' | relative_url }})

1. **Compression decides the quality.** Look at the same $N=64$ on both machines: Zephyr at $p=3$ is 0.6 % short, Pegasus at $p=6$ is 23 % short. With the error model $\varepsilon=\sigma\sqrt{|E|}\,p\sqrt{N-1}$ these are $\varepsilon\approx0.5$ and $\varepsilon\approx1.0$. Quality collapses exactly where the relative control error reaches 1.
2. **Slower anneals help a little, and only where the problem is hard**: from 2 to 200 µs, Pegasus at $N=104$ improves from 45 % to 28 %. That part of the loss is dynamics, the system freezing too early. The 22–28 % that remains is noise and compression, which time cannot fix.
3. **The extended coupler range** (chains to $-2$, couplings ×2) changed nothing measurable, and its chain-break statistics were identical to the normal run. That suggests it was not actually applied (see the [embedding tutorial]({{ '/tutorials/unlearnable_games/03-embedding-with-minorminer/' | relative_url }}), difficulty 4). This is one of the checks still open.

A last run with 6171 reads per call at $N=8$–16 was cut short when the QPU allocation ran out on 3 November 2026. The plan was to fit the machine's actual noise $\sigma$ and temperature $\beta_{\rm eff}$ from those reads (`dwave_utils/noise_fit.py`). Flux-bias shimming (`dwave_utils/shimming.py`), which removes the systematic part of the qubit biases, is implemented but was not run. Until it is measured, $\sigma\approx0.02$ and $\beta_{\rm eff}\approx5$ are assumptions.

## 4. The solutions we found

The main run used 147.1 s of QPU time over 660 calls, with 1041 reads per call. For each call `report` saves the best configuration found, written as a string of `+` and `-`, one per agent, together with its welfare and how it compares with the reference. For example, for the 64-agent pure-SK economy number 0, Zephyr's best read reached $\mathcal R_N=1.413$ against a best known 1.474: 4 % short.

Then `compare` puts the QPU against classical planners and against no planner at all, the game. The classical planners are greedy descent, simulated annealing, parallel tempering, τ-extremal optimisation, an SDP relaxation with Goemans–Williamson rounding, and D-Wave's classical samplers. For the pure spin glass:

![Results against N]({{ '/assets/tutorials/unlearnable_games/results-vs-N.png' | relative_url }})

* **Up to $N=24$ both QPUs find the exact optimum of every instance, in all four classes**: 120 calls out of 120, already in the raw reads.
* **Up to $N=48$ the best QPU read is still the best known** (median over 5 economies), but the fraction of good reads falls steadily. On Zephyr, reads within 1 % drop from 97 % at $N=8$ to 42 % at $N=32$ and 1 % at $N=48$. Pegasus, with its larger $p$, falls faster: none at $N=24$.
* **Then there is a cliff, where calibration pushed $p$ to 6.** On Pegasus it comes at $N=56$, where the best read jumps to 15 % short. On Zephyr it comes at $N=64$–72, with the best read 3 % and then 17 % short. Above that, the best read is 20–40 % short and the typical read about 60 %. The cliff is the compression of section 1, not a gradual failure of quantum annealing.
* **Classical planners did not struggle at these sizes.** Simulated annealing and parallel tempering are within 1 % on every run up to $N=160$, in seconds on a laptop. Above $N=24$ the reference *is* the best they found, so this comparison is partly circular, but the reference agrees with the Parisi finite-size curve.
* **The QPU against the game.** The learning agents' frozen states are typically 8–12 % below the best known, and their best of 16 runs 1–5 %. At large $N$ the raw QPU reads are far worse than that. After greedy single-flip polishing on the CPU, the typical read is 8–11 % short, the level of the game, and the best polished read matches the best known.
* **Zephyr beats Pegasus in 49 of the 52** (class, $N$) points where both run, mostly because it could use a smaller $p$.

## 5. What this taught us

The project condensed it into a decision rule for any dense problem on a sparse annealer (`LESSONS_all_to_all_annealing.md`):

1. **Fit**: is $N$ below the largest clique of the *working* graph (105 on our Zephyr chip, 177 on Pegasus)?
2. **Chains**: how large a $p$ do the problem's fields need?
3. **Noise**: is $\varepsilon=\sigma\sqrt{|E|}\,p\sqrt{N-1}$ well below 1?
4. **Temperature**: is $p/\beta_{\rm eff}$ well below the problem's critical temperature?
5. **Measure** $\sigma$ and $\beta_{\rm eff}$ on the machine and repeat 3–4.
6. Only then run, and report **closeness** (residuals, the probability of being within 1 %) and **time**, not only "did it find the optimum", against classical solvers *and* against no planner.

Two runs would answer the open questions: the large $N$ again at the 1 %-break $p$ of 2–3 instead of 6, where the error model predicts a large improvement, and the extended range on a code path that applies it.

## 6. Explore the window

The cell computes the lower bound (the largest field at a low-energy state, $p_{\rm low}\approx1.2\sqrt{2\ln N}$ in units of the typical field, fitted to the fields measured on SK instances) and the noise ceiling, for a $\sigma$ of your choice. It marks the $p$ the calibration actually used on each machine.

{% capture code %}
import numpy as np, matplotlib.pyplot as plt

sigma, E = 0.02, 1.15                      # <- control error, couplers per pair of chains
N = np.arange(8, 181)
p_low = 1.2 * np.sqrt(2 * np.log(N))       # largest field at a local minimum (fit to the measured SK fields)
p_noise = 1 / (sigma * np.sqrt(E) * np.sqrt(N - 1))      # epsilon = 1
p_noise_ext = 2 * p_noise                  # extended range: chains at -2

used = {"Zephyr":  ([8,16,24,32,40,48,56,64,72,80,88,96,104], [0.75,1,1,1.414,2,3,2,3,6,6,4,6,6], "#2c6fbb"),
        "Pegasus": ([8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,136,144,152,160],
                    [1.414,2,6,3,3,2]+[6]*14, "#c0392b")}
fig, ax = plt.subplots(figsize=(8, 4))
ax.fill_between(N, p_low, np.maximum(p_low, p_noise), color="#d5f5e3", label="window: chains hold, ε < 1")
ax.plot(N, p_low, "g", label="lower bound: largest field")
ax.plot(N, p_noise, "k--", label=f"noise ceiling, σ = {sigma}")
ax.plot(N, p_noise_ext, "k:", label="noise ceiling, extended range")
for name, (n, p, col) in used.items():
    ax.plot(n, p, "o", color=col, label=f"calibrated p, {name}")
cross = N[np.argmax(p_noise < p_low)] if (p_noise < p_low).any() else None
print(f"window closes at N = {cross}" if cross else "window open over the whole range")
ax.set_yscale("log"); ax.set_xlabel("N (agents)"); ax.set_ylabel("chain-strength prefactor p")
ax.legend(fontsize=8); plt.tight_layout()
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy,matplotlib" %}

With $\sigma=0.02$ the window closes only near $N\approx150$, but every calibrated $p=6$ from $N=64$ on sits above the noise ceiling. Set `sigma = 0.03` and the window itself closes near $N\approx80$. Calibration can find a point inside the window; it cannot reopen a window that has closed.
