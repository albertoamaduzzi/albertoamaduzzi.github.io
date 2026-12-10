---
title: "Generating the railway networks"
repo: dwave_for_mobility
order: 1
has_animation: true
has_runnable: true
excerpt: "Five families of synthetic railway networks, from the lattice to a model of real street networks, each with its primal and dual graph."
---

## What the pipeline is for

This series follows the pipeline of `dwave_for_mobility` from start to end. The question behind it:

> Trains run on a network with a known timetable. A disturbance makes some of them late. **When should each train enter each station so that the total weighted delay is as small as possible, while two trains never use the same station too close in time?**

The routes are fixed; what is decided is *when* (hold a train, let another go first). The pipeline has four steps, one tutorial each:

| step | what it produces | tutorial |
|---|---|---|
| networks | synthetic railway graphs of growing size | **this one** |
| trips | the trains of one day on each graph, and their conflicts | [2 · How we think about trips]({{ '/tutorials/dwave_for_mobility/02-thinking-about-trips/' | relative_url }}) |
| Hamiltonian | the cost function the annealer minimises | [3 · Why this Hamiltonian]({{ '/tutorials/dwave_for_mobility/03-choosing-the-hamiltonian/' | relative_url }}) |
| optimisation | embedding, tuning and the run on the D-Wave QPU | [4 · Solving the optimisation problem]({{ '/tutorials/dwave_for_mobility/04-solving-the-optimization/' | relative_url }}) |

## Why synthetic networks

A result obtained on one railway map says little about another one. We want to know **how the difficulty of the problem changes with the shape and the size of the network**. So the first step generates networks from several models, each at sizes $n = 2, 4, 8, 16, 32, 64$ nodes, with one rule for all of them: the graph is **connected** and has **exactly $n$ nodes**. A model that overshoots is cut back by a breadth-first search from the centre, which keeps it connected.

| method | what it looks like | why it is in the set |
|---|---|---|
| `grid` | rectangular lattice, rows × cols as square as possible | the baseline: regular, planar, every node alike |
| `scale_free` | Barabási–Albert preferential attachment ($m = 2$) | a stress test: hubs and long-range links, not a plausible railway |
| `planar` | Delaunay triangulation of random points | spatial and planar, but much denser than real tracks |
| `barthelemy_planar` | Barthélemy's model of growing lines | long lines that cross: close to a transit map, almost a tree |
| `barthelemy_boeing_urban` | Barthélemy–Boeing model of street networks | reproduces the degree statistics of real cities |

The two Barthélemy models are ports of the authors' published code (Zenodo, CC-BY-4.0). The street model is the most realistic one, so it is the one animated below.

## A street-like network, step by step

The street model builds a **random spanning tree** of lattice sites, then **adds lattice edges** until the fractions of nodes with degree 1, 2, 3, 4 reach the values measured in real cities: about $0.15, 0.02, 0.62, 0.21$. Real street networks are dominated by T-junctions (degree 3), with few dead ends and almost no degree-2 nodes.

{% include tutorials/animation.html id="network-growth" src="/assets/tutorials/dwave_for_mobility/network-growth.js" caption="Simplified version of the street model on a 9×9 lattice. Bars: fraction of nodes per degree; red line: the empirical target. Node colour: degree 1 orange, 2 grey, 3 teal, 4 dark." %}

## Primal and dual: which graph does a train see?

Every network is stored twice.

* **Primal graph.** Nodes are stations or intersections; edges are track segments, with their length.
* **Dual graph (line graph).** Nodes are the segments; two are joined when they meet at a primal node. A primal node of degree $d$ gives $d(d-1)/2$ dual edges, and a dual edge has length $(L_a + L_b)/2$, the distance between the two midpoints through the intersection.

Press **Show dual graph** in the animation to switch. The distinction matters for the next steps: in the current model a train *occupies a station* (a primal node). If the conflict should happen on a single-track *segment* instead (for example, two trains in opposite directions), the resources become the primal edges, which are the nodes of the dual graph. Only the list of resources per stop changes; the rest of the pipeline stays the same.

## Try it yourself

The cell below builds three of the families at the same size, computes their dual graphs and compares their degree distributions. Change `n` or the seed and run it again.

{% capture code %}
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

n, seed = 36, 1
rng = np.random.default_rng(seed)

def grid(n):
    r = int(np.floor(np.sqrt(n)))
    while n % r: r -= 1                      # factors as close as possible
    G = nx.grid_2d_graph(r, n // r)          # nodes are (row, col)
    return G, {v: np.array(v[::-1], float) for v in G}

def planar(n):
    # Gabriel graph: i-j is an edge if no other point lies in the circle of diameter i-j.
    # It is planar and a subgraph of the Delaunay triangulation the repository uses
    # (Delaunay itself needs scipy, a heavy download in the browser).
    pts = rng.random((n, 2)) * np.sqrt(n)
    G = nx.Graph(); G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            mid, r2 = (pts[i] + pts[j]) / 2, ((pts[i] - pts[j]) ** 2).sum() / 4
            inside = ((pts - mid) ** 2).sum(1) < r2 - 1e-12
            inside[[i, j]] = False
            if not inside.any(): G.add_edge(i, j)
    return G, {i: pts[i] for i in range(n)}

def scale_free(n):
    G = nx.barabasi_albert_graph(n, 2, seed=seed)
    return G, nx.spring_layout(G, seed=seed)

fams = {"grid": grid(n), "planar (Gabriel)": planar(n), "scale free (BA, m=2)": scale_free(n)}

fig, ax = plt.subplots(2, 3, figsize=(11, 7))
for k, (name, (G, pos)) in enumerate(fams.items()):
    D = nx.line_graph(G)                          # the dual
    mid = {e: (np.asarray(pos[e[0]]) + np.asarray(pos[e[1]])) / 2 for e in D}
    nx.draw(G, pos, ax=ax[0, k], node_size=18, width=1, node_color="#2f7f93", edge_color="#9bb")
    nx.draw(D, mid, ax=ax[0, k], node_size=6, width=0.4, node_color="#e4572e", edge_color="#e4572e", alpha=0.35)
    ax[0, k].set_title(f"{name}\nprimal: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges\n"
                       f"dual: {D.number_of_nodes()} nodes, {D.number_of_edges()} edges", fontsize=9)
    deg = np.array([d for _, d in G.degree()])
    ax[1, k].bar(range(1, 9), [np.mean(np.minimum(deg, 8) == d) for d in range(1, 9)], color="#2f7f93")
    ax[1, k].set(xlabel="degree", ylim=(0, 1), title=f"mean degree {deg.mean():.2f}, max {deg.max()}")
ax[1, 0].set_ylabel("fraction of nodes")
plt.tight_layout()
print("Check: a primal node of degree d gives d(d-1)/2 dual edges.")
for name, (G, _) in fams.items():
    print(f"  {name:22s} sum d(d-1)/2 = {sum(d*(d-1)//2 for _, d in G.degree()):4d}   dual edges = {nx.line_graph(G).number_of_edges()}")
{% endcapture %}
{% include tutorials/python-cell.html code=code packages="numpy,networkx,matplotlib" %}

## How it is stored, and why

Each graph is saved as flat arrays: positions, edge list, lengths and the CSR adjacency, in an uncompressed `.npz` with a JSON of parameters. Reading a pair back takes a few milliseconds, two orders of magnitude less than regenerating the slow models.

Every graph also carries a **signature**, the SHA-256 of its defining arrays. Everything computed later (the day of trains, the embedding on the QPU, the tuned penalties) records the signature of the graph it was computed on, and the trip generation refuses a graph whose files no longer match. A result is only valid for the graph it was computed on, and the hash records which one that was.

**Next:** [2 · How we think about trips]({{ '/tutorials/dwave_for_mobility/02-thinking-about-trips/' | relative_url }}), where these graphs get their trains.
