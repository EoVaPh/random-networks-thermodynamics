"""Five snapshots of the giant component dissolving as the model is cooled.

The graph ensemble is the 1:1 fixed-species model at N=202.  The panels are
independent draws at beta=0.4, 0.7, 0.8, 0.9, and 1.0.  For visibility the
same node coordinates are used in every panel; these coordinates are taken
from the first graph and carry no physical meaning.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

import network_thermodynamics as nt
from run_simulations import COL_A, COL_B, DATA, EPS, FIG, SEED, setup_style, write_csv

SNAP_N = 202
SNAP_COUNTS = [101, 101]
SNAP_BETAS = [0.4, 0.7, 0.8, 0.9, 1.0]
SNAP_SEEDS = [0, 1, 2, 0, 0]
SNAP_LETTERS = "abcde"
ARROW_TEXT = r"Cooling  $\longrightarrow$"


def percolation_snapshot_figure():
    setup_style()
    graphs = []
    labels_list = []
    rows = []
    base_graph = None

    for letter, beta, seed in zip(SNAP_LETTERS, SNAP_BETAS, SNAP_SEEDS):
        rng = np.random.default_rng(SEED + seed)
        labels, degrees, n_edges, energy, edges = nt.sample_canonical_graph(
            SNAP_COUNTS, EPS, beta, rng, return_edges=True
        )
        adj = nt.adjacency_from_edges(SNAP_N, edges)
        graph = nx.from_numpy_array(adj)
        comps = sorted(nx.connected_components(graph), key=len, reverse=True)
        largest = comps[0]
        frac = len(largest) / SNAP_N
        theory = float(np.mean(nt.giant_component_theory(SNAP_COUNTS, EPS, beta)))
        graphs.append(graph)
        labels_list.append(np.asarray(labels))
        rows.append({
            "panel": letter,
            "beta": beta,
            "T": 1.0 / beta,
            "seed": SEED + seed,
            "N": SNAP_N,
            "mean_degree": float(degrees.mean()),
            "edges": int(n_edges),
            "largest_component_fraction": float(frac),
            "giant_fraction_theory": theory,
            "beta_c_finite_N": float(nt.percolation_threshold(SNAP_COUNTS, EPS)),
        })
        if base_graph is None:
            base_graph = graph

    write_csv(DATA / "percolation_snapshot_summary.csv", list(rows[0]), rows)

    # One common layout for all five panels (from the first, dense graph).
    pos = nx.spring_layout(base_graph, seed=SEED, k=1.45 / np.sqrt(SNAP_N),
                           iterations=250)
    xs = np.array([xy[0] for xy in pos.values()])
    ys = np.array([xy[1] for xy in pos.values()])
    margin = 0.08
    xlim = (xs.min() - margin, xs.max() + margin)
    ylim = (ys.min() - margin, ys.max() + margin)

    fig, axes = plt.subplots(1, 5, figsize=(7.45, 2.55))
    for ax, letter, beta, graph, labels, row in zip(
            axes, SNAP_LETTERS, SNAP_BETAS, graphs, labels_list, rows):
        comps = sorted(nx.connected_components(graph), key=len, reverse=True)
        giant = comps[0] if row["giant_fraction_theory"] > 1e-12 else set()
        giant_e = [(u, v) for u, v in graph.edges() if u in giant and v in giant]
        finite_e = [(u, v) for u, v in graph.edges()
                    if (u not in giant) or (v not in giant)]

        nx.draw_networkx_edges(graph, pos, edgelist=finite_e, ax=ax,
                               edge_color="#b87333", width=0.45, alpha=0.48)
        nx.draw_networkx_edges(graph, pos, edgelist=giant_e, ax=ax,
                               edge_color="#555555", width=0.30, alpha=0.28)

        finite_nodes = [i for i in range(SNAP_N) if i not in giant]
        giant_a = [i for i in giant if labels[i] == 0]
        giant_b = [i for i in giant if labels[i] == 1]
        if finite_nodes:
            nx.draw_networkx_nodes(graph, pos, nodelist=finite_nodes, ax=ax,
                                   node_color="#c8c8c8", edgecolors="#8c8c8c",
                                   linewidths=0.25, node_size=9)
        if giant_a:
            nx.draw_networkx_nodes(graph, pos, nodelist=giant_a, ax=ax,
                                   node_color=COL_A, edgecolors="white",
                                   linewidths=0.30, node_size=16)
        if giant_b:
            nx.draw_networkx_nodes(graph, pos, nodelist=giant_b, ax=ax,
                                   node_color=COL_B, edgecolors="white",
                                   linewidths=0.30, node_size=16)

        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(
            f"({letter}) $T={row['T']:.2f}$, $\\beta={beta:.2f}$\n"
            f"$g={row['giant_fraction_theory']:.2f}$",
            fontsize=9.3, loc="left"
        )

    handles = [
        plt.Line2D([], [], marker="o", color="none", mfc=COL_A, mec="white",
                   ms=5, label="Species A in giant component"),
        plt.Line2D([], [], marker="o", color="none", mfc=COL_B, mec="white",
                   ms=5, label="Species B in giant component"),
        plt.Line2D([], [], marker="o", color="none", mfc="#c8c8c8", mec="#8c8c8c",
                   ms=4, label="Finite component node"),
        plt.Line2D([], [], color="#b87333", lw=0.8, label="Finite component bond"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=8.3, handlelength=1.3, columnspacing=1.4,
               bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.81, bottom=0.17, wspace=0.06)
    fig.text(0.5, 0.94, ARROW_TEXT, ha="center", va="center",
             fontsize=10.5)

    fig.savefig(FIG / "fig_percolation_snapshots.pdf")
    fig.savefig(FIG / "fig_percolation_snapshots.png", dpi=300)
    plt.close(fig)
    return rows


if __name__ == "__main__":
    for r in percolation_snapshot_figure():
        print(r)
