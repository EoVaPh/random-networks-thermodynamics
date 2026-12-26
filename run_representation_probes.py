"""Model-centered cross-representation probes.

Every probe is evaluated for the same fixed-species graph ensemble.  The
expensive eigenmode/path probes use N=1000 and a common grid of model inverse
temperatures beta.  At every beta the graph Gibbs entropy and modularity come
from the exact finite-N formulas, the giant fraction from the finite-N
message-passing solution, and the spectral and path quantities from 20
independent graph draws.

Outputs:
  data/representation_probe_summary.csv
  data/representation_probe_parameters.json
  figures/fig13_representation_probes.pdf(.png)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

import network_thermodynamics as nt
from run_simulations import DATA, EPS, FIG, SEED, setup_style, write_csv
from run_simulations import plt

PROBE_N = 1000
PROBE_BETAS = np.array([0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
PROBE_REPLICATES = 20


def _largest_component(adjacency: np.ndarray) -> np.ndarray:
    """Indices of the largest connected component of an undirected graph."""
    ncomp, labels = connected_components(adjacency, directed=False)
    counts = np.bincount(labels, minlength=ncomp)
    return np.flatnonzero(labels == int(np.argmax(counts)))


def _probe_at_beta(beta: float) -> dict:
    counts = [PROBE_N // 2, PROBE_N - PROBE_N // 2]
    canonical = nt.canonical_parameters(counts, EPS, beta)
    total_pairs = PROBE_N * (PROBE_N - 1) // 2

    spectral_entropy = []
    spectral_energy = []
    path_entropy_rate = []
    path_lambda = []
    path_component_fraction = []
    modularity_mc = []
    giant_mc = []

    for irep in range(PROBE_REPLICATES):
        # Same deterministic seed convention for every beta grid point.
        seed = SEED + 91000 + 1000 * irep + int(1000.0 * beta)
        rng = np.random.default_rng(seed)
        labels, degrees, n_edges, _, edges = nt.sample_canonical_graph(
            counts, EPS, float(beta), rng, return_edges=True
        )
        adjacency = nt.adjacency_from_edges(PROBE_N, edges)
        spectral = nt.spectral_thermodynamics(adjacency, float(beta))
        spectral_entropy.append(spectral["S"] / PROBE_N)
        spectral_energy.append(spectral["E"] / PROBE_N)

        idx = _largest_component(adjacency)
        path_component_fraction.append(len(idx) / PROBE_N)
        if len(idx) > 1:
            submat = adjacency[np.ix_(idx, idx)]
            path = nt.ruelle_bowen_thermodynamics(submat, None)
            path_entropy_rate.append(float(path["entropy_rate"]))
            path_lambda.append(float(path["lambda"]))
        else:
            path_entropy_rate.append(0.0)
            path_lambda.append(0.0)

        if n_edges:
            modularity_mc.append(float(nt.modularity(adjacency, labels)))
        giant_mc.append(float(len(idx) / PROBE_N))

    def sm(v):
        a = np.asarray(v, dtype=float)
        return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))

    sp_mean, sp_sem = sm(spectral_entropy)
    se_mean, se_sem = sm(spectral_energy)
    h_mean, h_sem = sm(path_entropy_rate)
    lam_mean, lam_sem = sm(path_lambda)
    q_mean, q_sem = sm(modularity_mc)
    g_mean, g_sem = sm(giant_mc)

    giant_theory = nt.giant_component_theory(counts, EPS, float(beta))
    giant_theory_mean = float(np.average(giant_theory, weights=counts))
    return {
        "N": PROBE_N,
        "beta": float(beta),
        "S_over_M": float(canonical["S"] / total_pairs),
        "U_over_Umax": float(
            canonical["U"]
            / sum(
                (PROBE_N * (PROBE_N - 1) / 2 if a == b else counts[a] * counts[b])
                * EPS[a, b]
                for a in range(2)
                for b in range(a, 2)
            )
        ),
        "spectral_S_per_N": sp_mean,
        "spectral_S_per_N_sem": sp_sem,
        "spectral_E_per_N": se_mean,
        "spectral_E_per_N_sem": se_sem,
        "modularity_meanfield": float(nt.expected_species_modularity(counts, EPS, float(beta))),
        "modularity_mc": q_mean,
        "modularity_mc_sem": q_sem,
        "path_entropy_rate": h_mean,
        "path_entropy_rate_sem": h_sem,
        "path_lambda": lam_mean,
        "path_lambda_sem": lam_sem,
        "path_component_fraction_mc": sm(path_component_fraction)[0],
        "giant_theory": giant_theory_mean,
        "giant_mc": g_mean,
        "giant_mc_sem": g_sem,
    }


def representation_probe_figure():
    rows = [_probe_at_beta(float(b)) for b in PROBE_BETAS]
    write_csv(DATA / "representation_probe_summary.csv", list(rows[0]), rows)

    try:
        beta_c = float(nt.percolation_threshold([PROBE_N // 2, PROBE_N // 2], EPS))
    except ValueError:
        beta_c = float("nan")
    x = np.array([r["beta"] for r in rows])

    fig, axes = plt.subplots(2, 3, figsize=(7.45, 5.55), sharex=True)
    axes = axes.ravel()

    # (a) Exact graph-Gibbs entropy density.
    ax = axes[0]
    ax.plot(x, [r["S_over_M"] for r in rows], "o-", color="#333333", ms=3.2, lw=1.0)
    ax.set_ylabel(r"$S/M$")
    ax.set_title("(a) Graph Gibbs entropy")
    ax.set_yscale("log")
    ax.set_ylim(2e-6, 1.0)

    # (b) Spectral entropy per node, averaged over graph draws.
    ax = axes[1]
    ax.errorbar(x, [r["spectral_S_per_N"] for r in rows],
                yerr=[r["spectral_S_per_N_sem"] for r in rows],
                fmt="o-", color="#7b3294", ms=3.0, lw=1.0, capsize=1.2)
    ax.set_ylabel(r"Spectral entropy per node $\langle S_{\rm sp}\rangle/N$")
    ax.set_title("(b) Spectral entropy")

    # (c) Species modularity: exact mean-field line and sample means.
    ax = axes[2]
    ax.plot(x, [r["modularity_meanfield"] for r in rows], "-", color="#1b7837", lw=1.2,
            label="Mean field")
    ax.errorbar(x, [r["modularity_mc"] for r in rows],
                yerr=[1.96 * r["modularity_mc_sem"] for r in rows],
                fmt="s", color="#1b7837", ms=3.0, capsize=1.2, label="Samples")
    ax.set_ylabel(r"$Q_{\rm species}$")
    ax.set_title("(c) Species modularity")
    ax.legend(frameon=False, fontsize=9.3, loc="lower left")

    # (d) Ruelle--Bowen entropy rate of the largest connected component.
    ax = axes[3]
    ax.errorbar(x, [r["path_entropy_rate"] for r in rows],
                yerr=[1.96 * r["path_entropy_rate_sem"] for r in rows],
                fmt="o-", color="#d97706", ms=3.0, lw=1.0, capsize=1.2)
    ax.set_ylabel(r"Entropy rate $h_{\rm RB}$ (nats)")
    ax.set_title("(d) Path entropy rate")

    # (e) Giant-component fraction from the finite-N message passing.
    ax = axes[4]
    ax.plot(x, [r["giant_theory"] for r in rows], "-", color="#b2182b", lw=1.2,
            label="Theory at finite $N$")
    ax.errorbar(x, [r["giant_mc"] for r in rows],
                yerr=[1.96 * r["giant_mc_sem"] for r in rows],
                fmt="s", color="#b2182b", ms=3.0, capsize=1.2, label="Samples")
    ax.set_ylabel(r"Giant fraction $g$")
    ax.set_title("(e) Giant component")
    ax.legend(frameon=False, fontsize=9.3, loc="lower left")

    # (f) Shape comparison: every response min--max scaled over this scan.
    ax = axes[5]
    styles = [
        ("S_over_M", "Entropy density", "#333333", "-"),
        ("spectral_S_per_N", r"Spectral entropy", "#7b3294", "--"),
        ("modularity_meanfield", "Modularity", "#1b7837", "-."),
        ("path_entropy_rate", "Entropy rate", "#d97706", ":"),
        ("giant_theory", "Giant fraction", "#b2182b", "-"),
    ]
    for key, label, color, ls in styles:
        y = np.array([r[key] for r in rows], dtype=float)
        yn = (y - y.min()) / (y.max() - y.min())
        ax.plot(x, yn, ls=ls, color=color, lw=1.25, label=label)
    ax.set_ylabel("Scaled response")
    ax.set_title("(f) Shapes compared")
    ax.set_ylim(-0.03, 1.05)
    shape_handles, shape_labels = ax.get_legend_handles_labels()

    for ax in axes:
        if np.isfinite(beta_c):
            ax.axvline(beta_c, color="0.55", ls=(0, (2, 2)), lw=0.7, zorder=0)
        ax.grid(alpha=0.12, linewidth=0.5)
        ax.tick_params(direction="in", top=True, right=True)
        ax.set_xlim(float(np.min(PROBE_BETAS)) - 0.1, float(np.max(PROBE_BETAS)) + 0.1)
    for ax in axes[3:]:
        ax.set_xlabel(r"Graph inverse temperature $\beta$")

    fig.legend(shape_handles, shape_labels, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=9.2,
               handlelength=1.6, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0.075, 1, 1), h_pad=0.5, w_pad=0.5)
    fig.savefig(FIG / "fig13_representation_probes.pdf")
    fig.savefig(FIG / "fig13_representation_probes.png", dpi=300)
    plt.close(fig)

    parameters = {
        "N": PROBE_N,
        "betas": PROBE_BETAS.tolist(),
        "replicates_per_beta": PROBE_REPLICATES,
        "composition": "1:1",
        "seed_base": SEED + 91000,
        "beta_c_finite_N": None if not np.isfinite(beta_c) else beta_c,
        "spectral_control": "beta_sp = beta (common display coordinate)",
        "path_measure": "unweighted Ruelle-Bowen walk on the largest connected component",
        "notes": "S/M and modularity are exact finite-N formulas; giant theory is finite-N; spectral and path values are sample means with standard errors.",
    }
    with (DATA / "representation_probe_parameters.json").open("w", encoding="utf-8") as fh:
        json.dump(parameters, fh, indent=2)
    print(json.dumps(parameters, indent=2))
    return parameters


if __name__ == "__main__":
    setup_style()
    representation_probe_figure()
