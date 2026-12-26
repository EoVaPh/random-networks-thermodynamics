"""Produce the Monte Carlo data and figures for the revised manuscript.

Run from the project root with:

    python3 run_simulations.py

All random seeds and model parameters are stated explicitly below.  The
fixed-edge benchmark and the species-resolved canonical model are different
ensembles; this distinction is central to the paper.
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
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import network_thermodynamics as nt

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
DATA = ROOT / "data"
FIG.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

SEED = 20261224
COL_A = "#1b7837"  # green, species A
COL_B = "#2166ac"  # blue, species B
EPS = np.array([[5.0, 7.0], [7.0, 6.0]])
# N=6000 is not divisible by 11 or 101; the last two populations are the
# nearest integers to the nominal 1:10 and 1:100 ratios.
COMPOSITIONS = [(3000, 3000), (545, 5455), (59, 5941)]
COMP_LABELS = ["1:1", "1:10", "1:100"]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.3,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def write_csv(path: Path, fieldnames, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# 1. Fixed-edge benchmark: uniform G(N,L) with exact species counts.
# ---------------------------------------------------------------------------
def fixed_edge_benchmark():
    n_nodes = 10000
    counts = np.array([5000, 5000])
    n_rep = 500
    l_values = [10, 100, 1000, 10000, 100000]
    labels = np.repeat(np.arange(2, dtype=np.int64), counts)
    species_masks = [labels == 0, labels == 1]
    all_rows = []
    summaries = []
    plot_arrays = []
    baseline = None

    for n_edges in l_values:
        # Each L starts from the same reproducible random stream. In
        # particular, the L=10^3 baseline uses the seed quoted in the paper.
        rng = random.Random(SEED)
        exact = nt.fixed_L_degree_pmf(n_nodes, n_edges)
        k_size = len(exact)
        hist = np.zeros((n_rep, 2, k_size), dtype=np.int64)
        graph_means = np.zeros(n_rep)
        graph_variances = np.zeros(n_rep)

        for r in range(n_rep):
            _, degrees = nt.sample_fixed_L_graph(n_nodes, n_edges, counts, rng)
            graph_means[r] = degrees.mean()
            graph_variances[r] = degrees.var(ddof=1)
            for a in range(2):
                degree_counts = np.bincount(degrees[species_masks[a]], minlength=k_size)
                hist[r, a] = degree_counts[:k_size]

        probs = hist.astype(float) / counts[None, :, None]
        p_mean = probs.mean(axis=0)
        p_sem = probs.std(axis=0, ddof=1) / math.sqrt(n_rep)
        exact_mean, exact_var = nt.fixed_L_degree_moments(n_nodes, n_edges)
        plot_arrays.append((p_mean, p_sem))

        for k in range(k_size):
            all_rows.append({
                "L": n_edges,
                "k": k,
                "species_A_mc": p_mean[0, k],
                "species_A_sem": p_sem[0, k],
                "species_B_mc": p_mean[1, k],
                "species_B_sem": p_sem[1, k],
                "exact_hypergeometric": exact[k],
            })

        summary = {
            "L": n_edges,
            "mean_degree_exact": exact_mean,
            "mean_degree_mc": float(graph_means.mean()),
            "mean_degree_mc_sem": float(graph_means.std(ddof=1) / math.sqrt(n_rep)),
            "degree_variance_exact": exact_var,
            "degree_variance_mc": float(graph_variances.mean()),
            "degree_variance_mc_sem": float(graph_variances.std(ddof=1) / math.sqrt(n_rep)),
            "P0_exact": float(exact[0]),
            "P0_mc": float(np.mean(hist[:, :, 0].sum(axis=1) / n_nodes)),
            "P0_mc_sem": float((hist[:, :, 0].sum(axis=1) / n_nodes).std(ddof=1) / math.sqrt(n_rep)),
        }
        summaries.append(summary)
        if n_edges == 1000:
            baseline = dict(summary)

    write_csv(DATA / "fig1_fixed_edge_degree.csv", list(all_rows[0]), all_rows)

    summary = {
        "ensemble": "uniform G(N,L)",
        "N": n_nodes,
        "L": 1000,
        "species_counts": counts.tolist(),
        "replicates": n_rep,
        "seed": SEED,
        "L_values": l_values,
        "per_L": summaries,
    }
    summary.update(baseline)
    with (DATA / "fixed_edge_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    # Five panels: the same exact hypergeometric law and fixed-edge sampler
    # across five decades of the edge number.  For visual clarity only points
    # with exact probability at least 1e-5 are shown; the full tables are in
    # the CSV file.
    fig = plt.figure(figsize=(7.05, 4.35))
    grid = fig.add_gridspec(2, 3, wspace=0.34, hspace=0.44)
    for j, n_edges in enumerate(l_values):
        ax = fig.add_subplot(grid[j // 3, j % 3])
        exact = nt.fixed_L_degree_pmf(n_nodes, n_edges)
        p_mean, p_sem = plot_arrays[j]
        ks = np.nonzero(exact >= 1e-5)[0]
        ax.plot(ks, exact[ks], color="#222222", lw=0.75, zorder=2)
        for a, color, name in [(0, COL_A, "species A (MC)"),
                                (1, COL_B, "species B (MC)")]:
            # Both species have the same marginal law in this label-only
            # ensemble. A small horizontal offset keeps both visible.
            jitter = -0.10 if a == 0 else 0.10
            ax.errorbar(ks + jitter, p_mean[a, ks],
                        yerr=1.96 * p_sem[a, ks],
                        fmt="o", ms=3.0, mfc=color, mec="black", mew=0.30,
                        ecolor=color, elinewidth=0.50, capsize=1.15,
                        linestyle="none", zorder=3)
        ax.set_yscale("log")
        ax.set_xlim(ks.min() - 0.35, ks.max() + 0.35)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.set_ylim(exact[ks].min() / 1.35, exact[ks].max() * 1.35)
        ax.set_xlabel(r"Degree $k$", labelpad=1.5)
        ax.set_ylabel(r"$P(k)$", labelpad=1.5)
        ax.set_title(rf"$L={{{n_edges:g}}}$", fontsize=9.5)
        ax.tick_params(labelsize=8, length=2.5, width=0.6)
        ax.minorticks_on()
        ax.grid(alpha=0.16, linewidth=0.45, which="major")

    # Put the shared legend in the unused sixth cell.
    legend_ax = fig.add_subplot(grid[1, 2])
    legend_ax.axis("off")
    handles = [
        Line2D([0], [0], color="#222222", lw=0.75,
               label="Hypergeometric (exact)"),
        Line2D([0], [0], marker="o", linestyle="none", mfc=COL_A, mec="black",
               mew=0.30, ms=2.9, label="Species A (MC)"),
        Line2D([0], [0], marker="o", linestyle="none", mfc=COL_B, mec="black",
               mew=0.30, ms=2.9, label="Species B (MC)"),
    ]
    legend_ax.legend(handles=handles, loc="center", frameon=False,
                     fontsize=8.5, handlelength=1.5, borderaxespad=0.0)
    legend_ax.text(0.5, 0.04,
                   r"$N=10^4$, $N_A:N_B=1:1$" + "\n" + r"500 graphs per $L$",
                   ha="center", va="bottom", fontsize=8.2, transform=legend_ax.transAxes)

    fig.savefig(FIG / "fig1_fixed_edge_validation.pdf")
    fig.savefig(FIG / "fig1_fixed_edge_validation.png", dpi=300)
    plt.close(fig)
    return summary


# ---------------------------------------------------------------------------
# 2. Canonical model: species-resolved degree distributions.
# ---------------------------------------------------------------------------
def canonical_degree_benchmark():
    n_nodes = 6000
    beta = 1.25
    compositions = COMPOSITIONS
    labels_comp = COMP_LABELS
    n_rep = 1000
    k_plot = 25
    all_rows = []
    summaries = []

    for ic, counts in enumerate(compositions):
        rng = np.random.default_rng(SEED + 1000 + ic)
        exact_mean, exact_var, _ = nt.canonical_degrees(counts, EPS, beta)
        hist = np.zeros((n_rep, 2, k_plot + 1), dtype=float)
        deg_mean = np.zeros((n_rep, 2))
        deg_var = np.zeros((n_rep, 2))
        energies = np.zeros(n_rep)
        edge_counts = np.zeros(n_rep)
        for r in range(n_rep):
            labels, degrees, n_edges, energy = nt.sample_canonical_graph(
                counts, EPS, beta, rng
            )
            energies[r] = energy
            edge_counts[r] = n_edges
            for a in range(2):
                da = degrees[labels == a]
                hist[r, a] = np.bincount(da, minlength=k_plot + 1)[: k_plot + 1] / counts[a]
                deg_mean[r, a] = da.mean()
                # Second central moment about the exact ensemble mean. Use of
                # the exact mean keeps the estimator unbiased for Var(D_a);
                # the within-graph sample mean subtracts a small amount.
                deg_var[r, a] = np.mean((da - exact_mean[a]) ** 2)

        p_mean = hist.mean(axis=0)
        p_sem = hist.std(axis=0, ddof=1) / math.sqrt(n_rep)
        exact_pmf = np.vstack([
            nt.degree_pmf(counts, EPS, beta, a, kmax=k_plot) for a in range(2)
        ])
        u_exact = nt.canonical_parameters(counts, EPS, beta)["U"]

        for a in range(2):
            for k in range(k_plot + 1):
                all_rows.append({
                    "composition": labels_comp[ic],
                    "species": "AB"[a],
                    "k": k,
                    "mc_probability": p_mean[a, k],
                    "mc_sem": p_sem[a, k],
                    "theory_probability": exact_pmf[a, k],
                })
            summaries.append({
                "composition": labels_comp[ic],
                "species": "AB"[a],
                "mean_degree_mc": deg_mean[:, a].mean(),
                "mean_degree_mc_sem": deg_mean[:, a].std(ddof=1) / math.sqrt(n_rep),
                "mean_degree_theory": exact_mean[a],
                "variance_mc": deg_var[:, a].mean(),
                "variance_mc_sem": deg_var[:, a].std(ddof=1) / math.sqrt(n_rep),
                "variance_theory": exact_var[a],
                "P0_mc": p_mean[a, 0],
                "P0_sem": p_sem[a, 0],
                "P0_theory": exact_pmf[a, 0],
            })

        summaries[-2]["energy_per_node_mc"] = float(energies.mean() / n_nodes)
        summaries[-2]["energy_per_node_sem"] = float(energies.std(ddof=1) / math.sqrt(n_rep) / n_nodes)
        summaries[-2]["energy_per_node_theory"] = float(u_exact / n_nodes)
        summaries[-1]["energy_per_node_mc"] = summaries[-2]["energy_per_node_mc"]
        summaries[-1]["energy_per_node_sem"] = summaries[-2]["energy_per_node_sem"]
        summaries[-1]["energy_per_node_theory"] = summaries[-2]["energy_per_node_theory"]
        summaries[-2]["mean_edges_mc"] = float(edge_counts.mean())
        summaries[-1]["mean_edges_mc"] = float(edge_counts.mean())

    fieldnames = list(all_rows[0])
    write_csv(DATA / "fig2_degree_distributions.csv", fieldnames, all_rows)
    # Remove keys absent from some rows would break csv; use a flat hand-made
    # field order instead.
    summary_fields = [
        "composition", "species", "mean_degree_mc", "mean_degree_mc_sem",
        "mean_degree_theory", "variance_mc", "variance_theory", "P0_mc",
        "P0_sem", "P0_theory", "energy_per_node_mc", "energy_per_node_sem",
        "energy_per_node_theory", "mean_edges_mc", "variance_mc_sem",
    ]
    for row in summaries:
        for field in summary_fields:
            row.setdefault(field, "")
    write_csv(DATA / "canonical_degree_summary.csv", summary_fields, summaries)

    # Figure 2.
    fig, axes = plt.subplots(1, 3, figsize=(6.35, 2.75), sharey=True)
    grid = np.arange(k_plot + 1)
    for ia, (ax, comp) in enumerate(zip(axes, labels_comp)):
        rows = [r for r in all_rows if r["composition"] == comp]
        for a, color, marker in [(0, COL_A, "o"), (1, COL_B, "s")]:
            rr = [r for r in rows if r["species"] == "AB"[a]]
            ks = np.array([r["k"] for r in rr])
            yy = np.array([r["mc_probability"] for r in rr])
            ee = np.array([r["mc_sem"] for r in rr])
            tt = np.array([r["theory_probability"] for r in rr])
            good = yy > 0
            ax.errorbar(ks[good], yy[good], yerr=1.96 * ee[good], fmt=marker,
                        ms=3.7, mfc=color, mec="white", mew=0.35,
                        ecolor=color, elinewidth=0.8, capsize=1.2,
                        linestyle="none", zorder=3)
            ax.plot(ks, tt, color=color, lw=1.25, alpha=0.9, zorder=2)
        ax.set_yscale("log")
        ax.set_xlim(-0.5, k_plot + 0.5)
        ax.set_ylim(8e-7, 1.4)
        ax.set_xlabel(r"Degree $k$")
        ax.set_title(f"({ 'abc'[ia] })  $N_A:N_B={comp}$", pad=5)
        ax.grid(alpha=0.16, linewidth=0.5)
    axes[0].set_ylabel(r"$P_a(k)$")
    legend_handles = [
        Line2D([], [], color=COL_A, marker="o", linestyle="none", ms=4,
               mfc=COL_A, mec="white", label="A (MC)"),
        Line2D([], [], color=COL_B, marker="s", linestyle="none", ms=4,
               mfc=COL_B, mec="white", label="B (MC)"),
        Line2D([], [], color="black", lw=1.2, label="Exact PGF"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.035), frameon=False,
               handlelength=1.5, columnspacing=1.8)
    fig.subplots_adjust(left=0.095, right=0.99, bottom=0.18, top=0.78, wspace=0.10)
    fig.savefig(FIG / "fig2_species_degree_distributions.pdf")
    fig.savefig(FIG / "fig2_species_degree_distributions.png", dpi=300)
    plt.close(fig)
    return summaries


# ---------------------------------------------------------------------------
# 3. MC entropy and energy by thermodynamic integration.
# ---------------------------------------------------------------------------
def thermodynamics_benchmark():
    n_nodes = 6000
    compositions = COMPOSITIONS
    labels_comp = COMP_LABELS
    n_rep = 1600
    n_grid = 3201
    beta_grid = np.linspace(0.0, 2.0, n_grid)
    targets = np.array([1.25, 1.375, 1.5, 1.625, 1.75, 1.875, 2.0])
    target_indices = np.array([int(round(x * (n_grid - 1) / 2.0)) for x in targets])
    # Check that the target-beta snapping did not move the points.
    assert np.allclose(beta_grid[target_indices], targets)

    rows = []
    curves = []
    for ic, counts in enumerate(compositions):
        out = nt.thermodynamic_mc_curve(
            counts, EPS, beta_grid, n_rep=n_rep, seed=SEED + 2000 + ic
        )
        for j in target_indices:
            exact = nt.canonical_parameters(counts, EPS, beta_grid[j])
            rows.append({
                "composition": labels_comp[ic],
                "beta": beta_grid[j],
                "u_mc": out["u_mean"][j] / n_nodes,
                "u_sem": out["u_sem"][j] / n_nodes,
                "s_mc": out["s_mean"][j] / n_nodes,
                "s_sem": out["s_sem"][j] / n_nodes,
                "u_exact": exact["U"] / n_nodes,
                "s_exact": exact["S"] / n_nodes,
            })
        for b in np.linspace(1.25, 2.0, 151):
            ex = nt.canonical_parameters(counts, EPS, b)
            curves.append({
                "composition": labels_comp[ic],
                "beta": b,
                "u_exact": ex["U"] / n_nodes,
                "s_exact": ex["S"] / n_nodes,
            })
    write_csv(DATA / "thermodynamics_mc_summary.csv", list(rows[0]), rows)
    write_csv(DATA / "entropy_energy_curves.csv", list(curves[0]), curves)

    fig, axes = plt.subplots(1, 3, figsize=(6.35, 2.55))
    for ia, (ax, comp) in enumerate(zip(axes, labels_comp)):
        cc = [r for r in curves if r["composition"] == comp]
        rr = [r for r in rows if r["composition"] == comp]
        ax.plot([r["u_exact"] for r in cc], [r["s_exact"] for r in cc],
                color="black", lw=1.35, label="Exact canonical")
        ax.errorbar([r["u_mc"] for r in rr], [r["s_mc"] for r in rr],
                    xerr=1.96 * np.array([r["u_sem"] for r in rr]),
                    yerr=1.96 * np.array([r["s_sem"] for r in rr]),
                    fmt="o", ms=4.2, color="#b2182b", ecolor="#b2182b",
                    elinewidth=0.9, capsize=1.4, label="MC + integration",
                    zorder=3)
        ax.text(0.55, 0.06, r"$\beta$ grows toward the origin",
                transform=ax.transAxes,
                ha="center", fontsize=8.2, color="0.2")
        ax.set_xlabel(r"Energy per node $u=\langle U\rangle/N$")
        if ia == 0:
            ax.set_ylabel(r"Entropy per node $s=S/N$")
        ax.set_title(f"( {'abc'[ia]} )  $N_A:N_B={comp}$", pad=5)
        ax.grid(alpha=0.16, linewidth=0.5)
    handles = [
        Line2D([], [], color="black", lw=1.2, label="Exact canonical"),
        Line2D([], [], color="#b2182b", marker="o", linestyle="none",
               label="MC (thermodynamic integration)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.035), frameon=False,
               handlelength=1.5, columnspacing=2.0)
    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.20, top=0.80, wspace=0.25)
    fig.savefig(FIG / "fig3_entropy_energy.pdf")
    fig.savefig(FIG / "fig3_entropy_energy.png", dpi=300)
    plt.close(fig)
    return rows


def metropolis_check():
    """Small independent detailed-balance check, stored as JSON."""
    counts = [30, 30]
    eps = np.array([[1.0, 1.5], [1.5, 1.0]])
    beta = 0.4
    _, trace = nt.metropolis_mh_sample(counts, eps, beta, 2000, SEED + 3333)
    burn = 500
    per_sweep = trace[burn:].mean(axis=1)
    exact_mean = float(np.dot(np.asarray(counts) / np.sum(counts),
                              nt.canonical_degrees(counts, eps, beta)[0]))
    result = {
        "N": 60, "species_counts": counts, "beta": beta,
        "sweeps": 2000, "burn_in": burn,
        "mean_degree_mh": float(per_sweep.mean()),
        "mean_degree_mh_sem": float(per_sweep.std(ddof=1) / math.sqrt(len(per_sweep))),
        "mean_degree_exact": exact_mean,
    }
    with (DATA / "metropolis_check.json").open("w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    return result


def main():
    setup_style()
    print("fixed-edge benchmark")
    f1 = fixed_edge_benchmark()
    print("  mean degree", f1["mean_degree_mc"], f1["mean_degree_exact"])
    print("canonical degree benchmark")
    _ = canonical_degree_benchmark()
    print("thermodynamic integration")
    _ = thermodynamics_benchmark()
    print("Metropolis-Hastings check")
    print(metropolis_check())
    params = {
        "seed": SEED,
        "interaction_energies": EPS.tolist(),
        "canonical_degree_beta": 1.25,
        "canonical_N": 6000,
        "compositions": [list(c) for c in COMPOSITIONS],
        "composition_labels": COMP_LABELS,
        "fixed_edge_species_counts": [5000, 5000],
        "thermodynamic_beta_grid": [0.0, 2.0, 3201],
        "thermodynamic_replicates": 1600,
    }
    with (DATA / "simulation_parameters.json").open("w", encoding="utf-8") as fh:
        json.dump(params, fh, indent=2)


if __name__ == "__main__":
    main()
