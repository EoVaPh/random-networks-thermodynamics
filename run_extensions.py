"""Generate the comparison figures and extended theory checks.

These calculations connect the multi-species Gibbs ensemble with the
graph-spectral thermodynamics of Ye et al. (2015), the modularity-partition
ensemble of Massen and Doye (2006), the Ruelle-Bowen path formalism of
Delvenne and Libert (2011), and the percolation transition discussed by
Zilman and Safran (2002).  Run after run_simulations.py.
"""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import kendalltau

import network_thermodynamics as nt
from run_simulations import (
    COL_A,
    COL_B,
    COMPOSITIONS,
    COMP_LABELS,
    DATA,
    EPS,
    FIG,
    ROOT,
    SEED,
    setup_style,
    write_csv,
)

COMP_COLORS = ["#2468b4", "#d97706", "#b2182b"]
ENERGY_SIGN = 1.0


def _edge_type(edge, labels):
    a = int(labels[int(edge[0])])
    b = int(labels[int(edge[1])])
    return (a, b) if a <= b else (b, a)



def _example_layout(graph, seed, n_nodes):
    """Spring layout for a connected graph; shelf-pack components otherwise.

    NetworkX's spring layout lets disconnected components drift far apart.
    Packing each component into a compact shelf keeps sparse microstates
    readable while preserving every isolated vertex.
    """
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    if len(components) == 1:
        return nx.spring_layout(
            graph, seed=seed, k=1.55 / np.sqrt(n_nodes), iterations=300
        )
    boxes = []
    for i, comp in enumerate(components):
        nodes = sorted(comp)
        if len(nodes) == 1:
            coords = np.zeros((1, 2))
        else:
            sub_pos = nx.spring_layout(
                graph.subgraph(comp), seed=seed + i,
                k=1.55 / np.sqrt(len(nodes)), iterations=200,
            )
            coords = np.array([sub_pos[v] for v in nodes])
        coords = coords - coords.mean(axis=0)
        span = float(np.max(np.ptp(coords, axis=0)))
        radius = 0.105 * np.sqrt(len(nodes))
        if span > 0:
            coords = coords * (radius / span)
        boxes.append((nodes, coords, 2.0 * radius))
    pos = {}
    x, y, row_height = -1.10, 1.00, 0.0
    for nodes, coords, side in boxes:
        if x + side > 1.10 and x > -1.10:
            x = -1.10
            y -= row_height + 0.055
            row_height = 0.0
        cx, cy = x + side / 2.0, y - side / 2.0
        for node, (dx, dy) in zip(nodes, coords):
            pos[node] = (cx + dx, cy + dy)
        x += side + 0.055
        row_height = max(row_height, side)
    y_center = (min(p[1] for p in pos.values()) + max(p[1] for p in pos.values())) / 2
    return {node: (p[0], p[1] - y_center) for node, p in pos.items()}

# ---------------------------------------------------------------------------
# Example microstates drawn from the species-resolved canonical ensemble
# ---------------------------------------------------------------------------
def example_network_figure():
    """Draw a 3 x 3 zoo: three compositions at three inverse temperatures."""
    # Small common-N realization of the new composition set.  At N=202 the
    # 1:100 composition is exact; 18:184 is the closest integer popu-
    # lation to the nominal 1:10 ratio.
    compositions = [(101, 101), (18, 184), (2, 200)]
    composition_labels = COMP_LABELS
    betas = [0.25, 0.45, 0.65]
    fig, axes = plt.subplots(3, 3, figsize=(7.45, 7.45))
    edge_rows = []
    for row, (counts, comp_label) in enumerate(zip(compositions,
                                                    composition_labels)):
        n_nodes = sum(counts)
        for col, beta in enumerate(betas):
            panel = 3 * row + col
            ax = axes[row, col]
            rng = np.random.default_rng(SEED + 4100 + panel)
            labels, degrees, n_edges, energy, edges = nt.sample_canonical_graph(
                counts, EPS, beta, rng, return_edges=True
            )
            graph = nx.Graph()
            graph.add_nodes_from(range(n_nodes))
            graph.add_edges_from(edges.tolist())
            pos = _example_layout(graph, SEED + 4200 + panel, n_nodes)
            for (a, b), color in {((0, 0)): COL_A, ((0, 1)): "#777777",
                                  ((1, 1)): COL_B}.items():
                selected = [tuple(map(int, edge)) for edge in edges
                            if _edge_type(edge, labels) == (a, b)]
                nx.draw_networkx_edges(
                    graph, pos, edgelist=selected, ax=ax, edge_color=color,
                    width=0.50, alpha=0.12 if n_edges > 100 else 0.32,
                )
            nx.draw_networkx_nodes(
                graph, pos, ax=ax,
                node_color=[COL_A if x == 0 else COL_B for x in labels],
                node_size=(18.0 + 4.0 * degrees) * (60.0 / n_nodes),
                edgecolors="white", linewidths=0.4,
            )
            ax.set_title(
                rf"($\mathrm{{{'abcdefghi'[panel]}}}$) "
                + rf"$N_A:N_B={comp_label}$, $N={n_nodes}$, $\beta={beta}$" + "\n"
                + rf"$L={n_edges},\ \langle k\rangle={degrees.mean():.2f}$",
                fontsize=9.0,
            )
            ax.axis("off")
            for edge in edges:
                a, b = _edge_type(edge, labels)
                edge_rows.append({
                    "panel": "abcdefghi"[panel],
                    "N_A": counts[0], "N_B": counts[1],
                    "beta": beta, "n_edges": n_edges,
                    "mean_degree": float(degrees.mean()),
                    "node_i": int(edge[0]), "node_j": int(edge[1]),
                    "species_i": int(labels[int(edge[0])]),
                    "species_j": int(labels[int(edge[1])]),
                    "edge_type": f"{a}{b}",
                })
    write_csv(DATA / "example_networks.csv", list(edge_rows[0]), edge_rows)
    handles = [
        Line2D([], [], marker="o", color="w", mfc=COL_A, ms=6, label="Species A"),
        Line2D([], [], marker="o", color="w", mfc=COL_B, ms=6, label="Species B"),
        Line2D([], [], color=COL_A, lw=1, label="AA edge"),
        Line2D([], [], color="#777777", lw=1, label="AB edge"),
        Line2D([], [], color=COL_B, lw=1, label="BB edge"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.005), frameon=False,
               fontsize=9.8, handlelength=1.4, columnspacing=1.2)
    fig.tight_layout(rect=[0, 0.045, 1, 1])
    fig.savefig(FIG / "fig4_example_networks.pdf")
    fig.savefig(FIG / "fig4_example_networks.png", dpi=300)
    plt.close(fig)
    return edge_rows


# ---------------------------------------------------------------------------
# Percolation / giant component (the topological transition of Zilman-Safran)
# ---------------------------------------------------------------------------
def percolation_figure():
    n_rep = 60
    beta_grid = np.array([1.20, 1.30, 1.40, 1.45, 1.50, 1.55, 1.60,
                          1.65, 1.70, 1.75, 1.80, 1.90, 2.00])
    rows = []
    thresholds = {}
    for ic, counts in enumerate(COMPOSITIONS):
        beta_c = nt.percolation_threshold(counts, EPS)
        thresholds[COMP_LABELS[ic]] = beta_c
        for beta in beta_grid:
            fractions = []
            for rep in range(n_rep):
                rng = np.random.default_rng(SEED + 5000 + 1000 * ic + rep
                                            + int(1000 * beta))
                _, degrees, _, _, edges = nt.sample_canonical_graph(
                    counts, EPS, float(beta), rng, return_edges=True
                )
                fractions.append(nt.largest_component_fraction(sum(counts), edges))
            fractions = np.asarray(fractions)
            gt = nt.giant_component_theory(counts, EPS, float(beta))
            rows.append({
                "composition": COMP_LABELS[ic],
                "beta": float(beta),
                "giant_fraction_mc": float(fractions.mean()),
                "giant_fraction_sem": float(fractions.std(ddof=1) / math.sqrt(n_rep)),
                "giant_fraction_theory": float(np.dot(np.asarray(counts) / sum(counts), gt)),
                "branching_eigenvalue": nt.percolation_eigenvalue(counts, EPS, float(beta)),
            })
    write_csv(DATA / "percolation_summary.csv", list(rows[0]), rows)
    with (DATA / "percolation_thresholds.json").open("w", encoding="utf-8") as fh:
        json.dump(thresholds, fh, indent=2)

    # Smooth theory curves.
    fig, ax = plt.subplots(figsize=(5.4, 3.45))
    beta_curve = np.linspace(1.20, 2.0, 161)
    for ic, counts in enumerate(COMPOSITIONS):
        gcurve = []
        for beta in beta_curve:
            gt = nt.giant_component_theory(counts, EPS, float(beta), tol=1e-11,
                                           max_iter=100000)
            gcurve.append(float(np.dot(np.asarray(counts) / sum(counts), gt)))
        ax.plot(beta_curve, gcurve, color=COMP_COLORS[ic], lw=1.25,
                label=f"Theory, {COMP_LABELS[ic]}")
        rr = [r for r in rows if r["composition"] == COMP_LABELS[ic]]
        ax.errorbar([r["beta"] for r in rr], [r["giant_fraction_mc"] for r in rr],
                    yerr=1.96 * np.array([r["giant_fraction_sem"] for r in rr]),
                    fmt="o", ms=3.7, color=COMP_COLORS[ic], ecolor=COMP_COLORS[ic],
                    elinewidth=0.8, capsize=1.2, zorder=3)
        ax.axvline(thresholds[COMP_LABELS[ic]], color=COMP_COLORS[ic],
                   ls=":", lw=0.9, alpha=0.8)
    ax.set_xlabel(r"Inverse temperature $\beta$")
    ax.set_ylabel("Giant fraction")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(alpha=0.16, linewidth=0.5)
    ax.legend(frameon=False, loc="lower left", fontsize=9.5)
    fig.savefig(FIG / "fig7_percolation.pdf")
    fig.savefig(FIG / "fig7_percolation.png", dpi=300)
    plt.close(fig)
    return {"thresholds": thresholds, "rows": len(rows)}


# ---------------------------------------------------------------------------
# Spectral thermodynamics on one graph (Ye et al. 2015)
# ---------------------------------------------------------------------------
def _connected_graph(counts, beta, rng):
    n = sum(counts)
    while True:
        labels, degrees, n_edges, energy, edges = nt.sample_canonical_graph(
            counts, EPS, beta, rng, return_edges=True
        )
        if nt.largest_component_fraction(n, edges) == 1.0:
            return labels, degrees, n_edges, edges


def spectral_figure():
    n_sizes = [60, 80, 100, 120, 160, 200]
    n_per_size = 50
    beta_specs = [0.01, 0.10, 0.40]
    rows = []
    example_curve = []
    example_graph = None
    for n in n_sizes:
        rng = np.random.default_rng(SEED + 6000 + n)
        for _ in range(n_per_size):
            labels, degrees, n_edges, edges = _connected_graph(
                [n // 2, n - n // 2], 0.4, rng
            )
            adj = nt.adjacency_from_edges(n, edges)
            if n == 160 and example_graph is None:
                example_graph = adj.copy()
            for bspec in beta_specs:
                val = nt.spectral_thermodynamics(adj, bspec)
                rows.append({
                    "N": n, "beta_spectral": bspec,
                    "Z_exact": val["Z"], "Z_poly": val["Z_poly"],
                    "Z_third": val["Z_third"],
                    "E_exact": val["E"], "S_exact": val["S"],
                    "E_poly": val["E_poly"], "S_poly": val["S_poly"],
                    "E_third": val["E_third"], "S_third": val["S_third"],
                })
    write_csv(DATA / "spectral_validation.csv", list(rows[0]), rows)

    bcurve = np.linspace(0.0, 0.45, 121)
    for bspec in bcurve:
        val = nt.spectral_thermodynamics(example_graph, float(bspec))
        example_curve.append({
            "beta_spectral": float(bspec), "Z_exact": val["Z"],
            "Z_poly": val.get("Z_poly", float("nan")),
            "Z_third": val.get("Z_third", float("nan")),
            "E_exact": val["E"], "E_poly": val.get("E_poly", float("nan")),
            "E_third": val.get("E_third", float("nan")),
            "S_exact": val["S"], "S_poly": val.get("S_poly", float("nan")),
            "S_third": val.get("S_third", float("nan")),
        })
    write_csv(DATA / "spectral_example_curve.csv", list(example_curve[0]), example_curve)

    # Figure: scatter for two beta values, finite-size error, and the
    # example graph's energy and entropy curves.
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.15))
    ax = axes[0, 0]
    for bspec, color in [(0.10, "#4575b4"), (0.40, "#d73027")]:
        rr = [r for r in rows if abs(r["beta_spectral"] - bspec) < 1e-12]
        ax.scatter([r["Z_exact"] for r in rr], [r["Z_poly"] for r in rr],
                   s=8, alpha=0.45, color=color, edgecolors="none",
                   label=rf"$\beta_{{\rm sp}}={bspec}$")
    vals = np.asarray([r["Z_exact"] for r in rows])
    lo, hi = vals.min(), vals.max()
    ax.plot([lo, hi], [lo, hi], color="black", lw=0.8, ls="--", label="Identity")
    ax.set_xlabel(r"$Z_{\rm exact}$")
    ax.set_ylabel(r"$Z_{\rm poly}=N-\ln\det(I-\beta_{\rm sp}\tilde L)$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=9.4)
    ax.grid(alpha=0.15, linewidth=0.5)

    ax = axes[0, 1]
    for bspec, color in [(0.10, "#4575b4"), (0.40, "#d73027")]:
        rr = [r for r in rows if abs(r["beta_spectral"] - bspec) < 1e-12]
        means = []
        for n in n_sizes:
            re = np.array([abs(r["Z_poly"] / r["Z_exact"] - 1) for r in rr if r["N"] == n])
            means.append(100.0 * re.mean())
        ax.plot(n_sizes, means, "o-", color=color, ms=3.6, lw=1.1,
                label=rf"Poly, $\beta_{{\rm sp}}={bspec}$")
    rr = [r for r in rows if abs(r["beta_spectral"] - 0.40) < 1e-12]
    means = []
    for n in n_sizes:
        re = np.array([abs(r["Z_third"] / r["Z_exact"] - 1) for r in rr if r["N"] == n])
        means.append(100.0 * re.mean())
    ax.plot(n_sizes, means, "s--", color="#555555", ms=3.6, lw=1.1,
            label=r"Third order, $\beta_{\rm sp}=0.40$")
    ax.set_xlabel(r"$N$")
    ax.set_ylabel("Mean absolute relative error (%)")
    ax.set_yscale("log")
    ax.grid(alpha=0.15, linewidth=0.5)
    ax.legend(frameon=False, fontsize=7.0)

    ax = axes[1, 0]
    ex = example_curve
    ax.plot([r["beta_spectral"] for r in ex], [r["E_exact"] for r in ex],
            color="black", lw=1.3, label="Exact")
    ax.plot([r["beta_spectral"] for r in ex], [r["E_poly"] for r in ex],
            color="#d73027", lw=1.0, label="Quasi-polynomial")
    ax.plot([r["beta_spectral"] for r in ex], [r["E_third"] for r in ex],
            color="#4575b4", lw=1.0, ls="--", label="Third order")
    ax.set_xlabel(r"$\beta_{\rm sp}$"); ax.set_ylabel(r"$E_{\rm spec}$")
    ax.grid(alpha=0.15, linewidth=0.5)
    ax.legend(frameon=False, fontsize=7.2)

    ax = axes[1, 1]
    ax.plot([r["beta_spectral"] for r in ex], [r["S_exact"] for r in ex],
            color="black", lw=1.3)
    ax.plot([r["beta_spectral"] for r in ex], [r["S_poly"] for r in ex],
            color="#d73027", lw=1.0)
    ax.plot([r["beta_spectral"] for r in ex], [r["S_third"] for r in ex],
            color="#4575b4", lw=1.0, ls="--")
    ax.set_xlabel(r"$\beta_{\rm sp}$"); ax.set_ylabel(r"$S_{\rm spec}$")
    ax.grid(alpha=0.15, linewidth=0.5)

    for ax, letter in zip(axes.ravel(), "abcd"):
        ax.text(0.02, 0.96, f"({letter})", transform=ax.transAxes,
                va="top", ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_spectral_thermodynamics.pdf")
    fig.savefig(FIG / "fig5_spectral_thermodynamics.png", dpi=300)
    plt.close(fig)

    summary = {
        "n_sizes": n_sizes, "n_per_size": n_per_size,
        "n_graphs": len(n_sizes) * n_per_size,
        "beta_specs": beta_specs,
        "relative_error_poly_beta_04_mean_percent": float(np.mean(
            [abs(r["Z_poly"] / r["Z_exact"] - 1) for r in rows
             if abs(r["beta_spectral"] - 0.4) < 1e-12]) * 100),
        "relative_error_poly_beta_04_max_percent": float(np.max(
            [abs(r["Z_poly"] / r["Z_exact"] - 1) for r in rows
             if abs(r["beta_spectral"] - 0.4) < 1e-12]) * 100),
        "relative_error_third_beta_04_mean_percent": float(np.mean(
            [abs(r["Z_third"] / r["Z_exact"] - 1) for r in rows
             if abs(r["beta_spectral"] - 0.4) < 1e-12]) * 100),
        "relative_error_poly_beta_01_mean_percent": float(np.mean(
            [abs(r["Z_poly"] / r["Z_exact"] - 1) for r in rows
             if abs(r["beta_spectral"] - 0.1) < 1e-12]) * 100),
        "relative_error_poly_beta_01_max_percent": float(np.max(
            [abs(r["Z_poly"] / r["Z_exact"] - 1) for r in rows
             if abs(r["beta_spectral"] - 0.1) < 1e-12]) * 100),
        "example_trace_invariants": nt.spectral_trace_invariants(example_graph),
    }
    with (DATA / "spectral_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


# ---------------------------------------------------------------------------
# Community/modularity thermodynamics (Massen and Doye 2006)
# ---------------------------------------------------------------------------
def community_figure():
    n_rep = 60
    beta_grid = np.array([1.0, 1.1, 1.2, 1.25, 1.3, 1.4, 1.5, 1.65, 1.8, 2.0])
    rows = []
    for ic, counts in enumerate(COMPOSITIONS):
        for beta in beta_grid:
            qvals = []
            for rep in range(n_rep):
                rng = np.random.default_rng(SEED + 7000 + 1000 * ic + rep
                                            + int(1000 * beta))
                labels, degrees, n_edges, _, edges = nt.sample_canonical_graph(
                    counts, EPS, float(beta), rng, return_edges=True
                )
                qvals.append(nt.modularity_from_edges(sum(counts), edges, labels))
            qvals = np.asarray(qvals)
            rows.append({
                "composition": COMP_LABELS[ic], "beta": float(beta),
                "Q_mc": float(qvals.mean()),
                "Q_sem": float(qvals.std(ddof=1) / math.sqrt(n_rep)),
                "Q_meanfield": nt.expected_species_modularity(counts, EPS, float(beta)),
            })
    write_csv(DATA / "community_modularity_summary.csv", list(rows[0]), rows)

    # Exact two-community partition ensemble on a small graph from the model.
    eps_small = np.array([[0.0, 2.0], [2.0, 0.2]]) * ENERGY_SIGN
    counts_small = [8, 8]
    # Seed chosen so that the true species partition is a global maximum
    # among all bipartitions of this illustration graph.
    rng = np.random.default_rng(8109)
    labels_small, deg_small, n_edges_small, _, edges_small = nt.sample_canonical_graph(
        counts_small, eps_small, 1.5, rng, return_edges=True
    )
    adj_small = nt.adjacency_from_edges(16, edges_small)
    q_input = nt.modularity(adj_small, labels_small)
    temperatures = np.geomspace(0.004, 0.35, 140)
    thermo = nt.bipartition_thermodynamics(adj_small, temperatures)
    curve_rows = []
    for T, mq, cv in zip(thermo["T"], thermo["mean_Q"], thermo["heat_capacity"]):
        curve_rows.append({"T": float(T), "mean_Q": float(mq),
                           "heat_capacity": float(cv)})
    write_csv(DATA / "community_bipartition_curve.csv", list(curve_rows[0]), curve_rows)
    peak = int(np.argmax(thermo["heat_capacity"]))
    summary = {
        "small_N": 16, "small_edges": n_edges_small,
        "small_Q_species": q_input, "small_Q_max": float(thermo["Q"].max()),
        "small_T_peak": float(thermo["T"][peak]),
        "small_C_peak": float(thermo["heat_capacity"][peak]),
    }
    with (DATA / "community_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    summary["small_seed"] = 8109
    summary["small_selected_for_global_modularity_maximum"] = True
    with (DATA / "community_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    write_csv(DATA / "community_small_graph_edges.csv", ["i", "j"],
              [{"i": int(u), "j": int(v)} for u, v in sorted(map(tuple, sorted(edges_small)))])
    with (DATA / "community_small_graph.json").open("w", encoding="utf-8") as fh:
        json.dump({"N": 16, "N_A": 8, "N_B": 8,
                   "eps_AA": float(eps_small[0, 0]), "eps_AB": float(eps_small[0, 1]),
                   "eps_BB": float(eps_small[1, 1]), "beta": 1.5, "seed": 8109,
                   "labels": [int(x) for x in labels_small],
                   "edges": [list(map(int, e)) for e in edges_small],
                   "selection": "species partition is a global modularity maximum (nonselected typical draws may have a different heat-capacity peak)"}, fh, indent=2)
    fig, axes = plt.subplots(1, 3, figsize=(7.45, 2.65))
    ax = axes[0]
    for ic, label in enumerate(COMP_LABELS):
        rr = [r for r in rows if r["composition"] == label]
        ax.plot([r["beta"] for r in rr], [r["Q_meanfield"] for r in rr],
                color=COMP_COLORS[ic], lw=1.2, label=label)
        ax.errorbar([r["beta"] for r in rr], [r["Q_mc"] for r in rr],
                    yerr=1.96 * np.array([r["Q_sem"] for r in rr]),
                    fmt="o", ms=3.1, color=COMP_COLORS[ic], ecolor=COMP_COLORS[ic],
                    elinewidth=0.7, capsize=1.0)
    ax.set_xlabel(r"Graph inverse temperature $\beta$")
    ax.set_ylabel(r"Modularity $Q_{\rm species}$")
    ax.set_title("(a) Species partition")
    ax.grid(alpha=0.15, linewidth=0.5)
    ax.legend(frameon=False, fontsize=9.4)

    ax = axes[1]
    ax.plot(thermo["T"], thermo["mean_Q"], color="black", lw=1.25)
    ax.axvline(summary["small_T_peak"], color="#d73027", ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlabel(r"Partition temperature $T$")
    ax.set_ylabel(r"Mean modularity $\langle Q\rangle$")
    ax.set_title("(b) Ensemble of two communities")
    ax.grid(alpha=0.15, linewidth=0.5)

    ax = axes[2]
    ax.plot(thermo["T"], thermo["heat_capacity"], color="black", lw=1.25)
    ax.axvline(summary["small_T_peak"], color="#d73027", ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlabel(r"Partition temperature $T$")
    ax.set_ylabel(r"$C=-\partial\langle Q\rangle/\partial T$")
    ax.set_title("(c) Peak of the heat capacity")
    ax.grid(alpha=0.15, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_community_modularity.pdf")
    fig.savefig(FIG / "fig6_community_modularity.png", dpi=300)
    plt.close(fig)
    return summary


# ---------------------------------------------------------------------------
# Path-space / Ruelle-Bowen centrality comparison and entropy scaling
# ---------------------------------------------------------------------------
def centrality_summary():
    n = 160
    counts = [n // 2, n // 2]
    rng = np.random.default_rng(12345)
    while True:
        labels, degrees, n_edges, _, edges = nt.sample_canonical_graph(
            counts, EPS, 0.4, rng, return_edges=True
        )
        if nt.largest_component_fraction(n, edges) == 1.0:
            break
    adj = nt.adjacency_from_edges(n, edges)
    unweighted = nt.ruelle_bowen_thermodynamics(adj, None)
    alpha = 0.9
    e_equiv = 1.0 / (1.0 + alpha * n / ((1.0 - alpha) * degrees.mean()))
    free = nt.ruelle_bowen_thermodynamics(adj, e_equiv)
    free_small = nt.ruelle_bowen_thermodynamics(adj, 0.01)
    page_rank = nx.pagerank(nx.from_numpy_array(adj), alpha=alpha, tol=1e-13)
    page_rank_vec = np.asarray([page_rank[i] for i in range(n)])
    result = {
        "N": n, "edges": n_edges, "mean_degree": float(degrees.mean()),
        "lambda_entropy": float(unweighted["lambda"]),
        "entropy_rate": float(unweighted["entropy_rate"]),
        "simple_random_walk_entropy_rate": nt.simple_random_walk_entropy_rate(adj),
        "E_equiv_alpha_0.9": float(e_equiv),
        "free_energy_lambda": float(free["lambda"]),
        "free_energy_rate": float(free["free_energy_rate"]),
        "free_energy_entropy_rate": float(free["entropy_rate"]),
        "free_energy_mean_U": float(free["mean_telescoping_energy"]),
        "kendall_entropy_free": float(kendalltau(unweighted["stationary"],
                                                 free["stationary"]).statistic),
        "kendall_pagerank_free": float(kendalltau(page_rank_vec,
                                                  free["stationary"]).statistic),
        "kendall_entropy_free_E001": float(kendalltau(
            unweighted["stationary"], free_small["stationary"]).statistic),
    }
    with (DATA / "centrality_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


def entropy_scaling():
    nvals = [1500, 3000, 6000]
    rows = []
    for n in nvals:
        counts = [n // 2, n - n // 2]
        val = nt.canonical_parameters(counts, EPS, 1.25)
        rows.append({"N": n, "S": val["S"], "U": val["U"],
                     "S_over_N2": val["S"] / n ** 2,
                     "U_over_N2": val["U"] / n ** 2})
    s = np.array([r["S"] for r in rows])
    u = np.array([r["U"] for r in rows])
    result = {
        "N": nvals,
        "S": s.tolist(), "U": u.tolist(),
        "dlnS_dlnN": (np.diff(np.log(s)) / np.diff(np.log(nvals))).tolist(),
        "dlnU_dlnN": (np.diff(np.log(u)) / np.diff(np.log(nvals))).tolist(),
        "endpoint_exponent_S": float(
            math.log(s[-1] / s[0]) / math.log(nvals[-1] / nvals[0])
        ),
        "endpoint_exponent_U": float(
            math.log(u[-1] / u[0]) / math.log(nvals[-1] / nvals[0])
        ),
        "S_over_N2_last": rows[-1]["S_over_N2"],
        "U_over_N2_last": rows[-1]["U_over_N2"],
    }
    with (DATA / "scaling_comparison.json").open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


def main():
    setup_style()
    print("example networks")
    _ = example_network_figure()
    print("percolation")
    print(percolation_figure())
    print("spectral thermodynamics")
    print(spectral_figure())
    print("community modularity")
    print(community_figure())
    print("path-space centrality")
    print(centrality_summary())
    print("entropy scaling")
    print(entropy_scaling())
    parameters = {
        "seed": SEED,
        "model_interactions": EPS.tolist(),
        "example_network_N": 202,
        "example_network_counts": [[101, 101], [18, 184], [2, 200]],
        "example_network_betas": [0.25, 0.45, 0.65],
        "percolation_N": 6000,
        "percolation_replicates": 60,
        "spectral_sizes": [60, 80, 100, 120, 160, 200],
        "spectral_graphs_per_size": 50,
        "spectral_beta_model": 0.4,
        "spectral_betas": [0.01, 0.1, 0.4],
        "community_replicates": 60,
        "community_bipartition_temperatures": [0.004, 0.35, 140],
    }
    with (DATA / "extension_parameters.json").open("w", encoding="utf-8") as fh:
        json.dump(parameters, fh, indent=2)


if __name__ == "__main__":
    main()
