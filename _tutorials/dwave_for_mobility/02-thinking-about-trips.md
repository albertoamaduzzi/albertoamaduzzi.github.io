---
title: "How we think about trips"
repo: dwave_for_mobility
order: 2
has_animation: true
has_runnable: true
excerpt: "Time in slots, three kinds of trains, and a simple simulator that resolves conflicts first come first served: the reference the annealer is compared with."
---

The [networks]({{ '/tutorials/dwave_for_mobility/01-generating-the-networks/' | relative_url }}) are empty. This step fills each of them with **one day of trains**, at increasing densities, and lets a simple simulator resolve the conflicts. The simulator's decisions are saved: they are the reference the quantum annealer will have to beat.

## Time is a sequence of slots

A day is **288 slots of 5 minutes**. A trip is a list of stations with the slot at which the train enters each one. Two simplifications keep the problem discrete and small:

* moving to the next station always takes **2 slots** (a hop), whatever the length of the edge;
* a train stops for no extra time: it enters a station and leaves at its next hop.

The resource two trains compete for is a **station**. A station admits **one entry every `headway` = 2 slots**: two trains entering the same station within 2 slots of each other are in conflict.

## Three kinds of trains

Trains are generated in order, and their index decides their type:

| type | which trains | how it moves | stops | weight $w$ |
|---|---|---|---|---|
| high-speed | every 3rd train | jumps between **hubs**, the 15% of stations with the highest betweenness | 5–13 | 2 |
| intercity | every 5th of the others | two steps at a time: stops at every second station | 6–18 | 1.5 |
| regional | all the others | random walk along the edges, never reversing | 6–18 | 1 |

The **weight** is the priority: one slot of delay of a high-speed train costs twice as much as one of a regional train. It enters both the simulator (who goes first on a tie) and, later, the Hamiltonian. Start times are uniform over the day, chosen so that every trip ends within it.

The number of trains is set by **trains per station**: 1, 2, 3, 4, 10, 20, 50, 100, 200, 500 × the number of nodes. On 64 nodes this ranges from 64 to 32 000 trains a day.

## The simulator: first come, first served

The planned timetable has conflicts. The mock simulator resolves them with one rule:

1. Requests are served in order of the **slot they ask for**; on a tie the **heavier** train goes first, then the smaller id.
2. A train enters the station at the **first free slot** at or after its request (no other entry within the headway).
3. A wait is **inherited**: if a train entered late, every later stop is late by at least the same amount.

Below, the rule runs on a 4×4 grid. Hubs are the four dark central stations; a red ring marks a train held at a station because its next one is busy. Move the slider to add trains.

{% include tutorials/animation.html id="trains-fcfs" src="/assets/tutorials/dwave_for_mobility/trains-fcfs.js" caption="Trains on a 4×4 grid, conflicts resolved first come first served. High-speed trains jump straight from hub to hub (only their hub stops are recorded). The waits are counted per train type." %}

This rule is an **invention**, a stand-in for a real railway simulator; every number later in the pipeline depends on it. Its value is that it is simple, deterministic and fast. The heap-based version in the repository simulates 3 000 trains in 0.16 s, against about 30 s for the first version.

## How much can a day hold?

A station admits one entry every 2 slots, so at most **144 entries a day**. A train makes about 10 stops, so a station is asked for roughly `trains per station × 10` entries. The ratio between the two is the utilisation:

$$
u \;=\; \frac{\text{stops} \times \text{headway}}{\text{nodes} \times \text{day slots}} .
$$

Above $u \approx 1$ the stations cannot admit the day any more and the "schedule" becomes a queue. In the generated data this happens from about **14 trains per station**: at 20 per station, 16 of the 30 graphs are already oversubscribed, and at 100–500 the realised slots run weeks past the end of the day. These high densities are kept on purpose, because the number of conflicts, and so the difficulty of the optimisation, grows with them.

## Try it yourself

The cell generates a day on a grid at several densities, resolves it with the same first-come-first-served rule, and plots the mean delay at arrival against the utilisation, with the time–station diagram of a few trains.

Look at where the delay starts to grow: well **before** the average utilisation reaches 1. The average hides the hubs. Every high-speed train stops only at the four hub stations, so those saturate first and their queues spread to every train that crosses them.

{% capture code %}
import numpy as np, heapq, bisect
import matplotlib.pyplot as plt

N, DAY, HOP, HEADWAY = 4, 288, 2, 2
rng = np.random.default_rng(0)
nodes = N * N
nbrs = {i: [j for j in (i-N, i+N, i-1 if i % N else -1, i+1 if (i+1) % N else -1) if 0 <= j < nodes] for i in range(nodes)}
hubs = [5, 6, 9, 10]                                 # central nodes of the 4x4 grid

def walk(kind):
    if kind == "hs": cur, n = rng.choice(hubs), rng.integers(5, 14)
    else:            cur, n = rng.integers(nodes), rng.integers(6, 19)
    stops, prev = [int(cur)], None
    while len(stops) < n:
        if kind == "hs":  opts = [h for h in hubs if h not in (cur, prev)]
        elif kind == "reg": opts = [v for v in nbrs[cur] if v != prev]
        else: opts = [v for m in nbrs[cur] if m != prev for v in nbrs[m] if v not in (cur, prev)]
        if not opts: break
        prev, cur = cur, int(rng.choice(opts)); stops.append(cur)
    return stops

def day(ratio):
    trains = []
    for i in range(max(2, int(ratio * nodes))):
        kind = "hs" if i % 3 == 0 else ("ic" if i % 5 == 0 else "reg")
        s = walk(kind); t0 = rng.integers(0, DAY - HOP * len(s))
        trains.append(dict(kind=kind, w={"hs": 2, "ic": 1.5, "reg": 1}[kind], stops=s,
                           planned=[int(t0 + HOP * k) for k in range(len(s))], real=[]))
    return trains

def simulate(trains):
    """First come first served; ties to the heavier train; one entry per HEADWAY slots; waits inherited."""
    taken = {s: [] for s in range(nodes)}
    def request(tr):
        m = len(tr["real"])
        if m == len(tr["stops"]): return None
        return tr["planned"][0] if m == 0 else max(tr["planned"][m], tr["real"][-1] + HOP)
    heap = [(request(tr), -tr["w"], i) for i, tr in enumerate(trains)]
    heapq.heapify(heap)
    while heap:
        rq, negw, i = heapq.heappop(heap); tr = trains[i]
        lst = taken[tr["stops"][len(tr["real"])]]
        r = rq; k = bisect.bisect_left(lst, r - HEADWAY + 1)
        while k < len(lst) and lst[k] < r + HEADWAY: r = lst[k] + HEADWAY; k += 1
        bisect.insort(lst, r); tr["real"].append(r)
        nxt = request(tr)
        if nxt is not None: heapq.heappush(heap, (nxt, negw, i))
    return trains

ratios = [0.5, 1, 2, 3, 4, 6, 8, 10, 14, 20]
util, wait = [], {"hs": [], "ic": [], "reg": []}
for r in ratios:
    tr = simulate(day(r))
    util.append(sum(len(t["stops"]) for t in tr) * HEADWAY / (nodes * DAY))
    for k in wait:
        d = [t["real"][-1] - t["planned"][-1] for t in tr if t["kind"] == k]
        wait[k].append(np.mean(d) if d else np.nan)
    if r == 2: example = tr

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, c in (("hs", "#c0392b"), ("ic", "#e67e22"), ("reg", "#2f7f93")):
    ax[0].plot(util, wait[k], "o-", color=c, label={"hs": "high-speed", "ic": "intercity", "reg": "regional"}[k])
ax[0].axvline(1, ls="--", c="gray"); ax[0].set_yscale("symlog", linthresh=1); ax[0].set_ylim(bottom=0)
ax[0].set(xlabel="utilisation u", ylabel="mean delay at arrival (slots)", title="mean delay against utilisation")
ax[0].legend()
for t in example[:8]:
    ax[1].plot(t["planned"], t["stops"], "--", c="gray", lw=0.8)
    ax[1].plot(t["real"], t["stops"], "-o", ms=3, c={"hs": "#c0392b", "ic": "#e67e22", "reg": "#2f7f93"}[t["kind"]])
ax[1].set(xlabel="slot", ylabel="station", title="time–station diagram (dashed: planned)")
plt.tight_layout()
print("trains per station:", ratios)
print("utilisation       :", np.round(util, 2))
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy,matplotlib" %}

## What is saved

For every (network, size, trains per station) the pipeline stores the trains (type, weight, start slot, stops), the **planned and realised entry slot of every stop**, and every conflict the simulator resolved: who waited, where, for how long, and which train held the station. With 5 network families × 6 sizes × 10 densities this is 300 days. The 300 schedules are regenerated deterministically from a seed; only their parameters and signatures are kept in git.

These saved decisions are what makes the next step possible: for any pair of trains we can ask the simulator "what would it cost if this one were held one slot longer?".

**Next:** [3 · Why this Hamiltonian]({{ '/tutorials/dwave_for_mobility/03-choosing-the-hamiltonian/' | relative_url }}).
