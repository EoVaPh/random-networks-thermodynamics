"""Negative-energy degree and entropy-energy figures for the weak matrix."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import network_thermodynamics as nt
from run_simulations import COL_A, COL_B, COMPOSITIONS, COMP_LABELS, DATA, EPS, FIG, setup_style, write_csv

NEG_FIG = FIG.parent / "figures_negative"
NEG_DATA = DATA.parent / "data_negative"
NEG_EPS = np.array([[-0.1, -0.3], [-0.3, -0.2]])
N = 6000
BETA = 1.25


def _read(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def degree_negative_figure():
    """Exact and Monte Carlo degree laws for the weak negative matrix."""
    n_rep = 1000
    rows = []
    for ic, counts in enumerate(COMPOSITIONS):
        means, variances, terms = nt.canonical_degrees(counts, NEG_EPS, BETA)
        for a in range(2):
            exact = nt.degree_pmf(counts, NEG_EPS, BETA, a, kmax=N-1)
            rng = np.random.default_rng(20261224 + 500 + 100 * ic + a)
            sims = np.sum([rng.binomial(cnt, pp, size=n_rep)
                           for cnt, pp in terms[a]], axis=0)
            lo = max(0, int(np.floor(means[a] - 5.0*np.sqrt(variances[a]))))
            hi = min(N-1, int(np.ceil(means[a] + 5.0*np.sqrt(variances[a]))))
            for k in range(lo, hi+1):
                rows.append({"composition": COMP_LABELS[ic], "species": "AB"[a],
                             "k": k, "mc_probability": float(np.mean(sims == k)),
                             "theory_probability": float(exact[k])})
    write_csv(NEG_DATA / "fig2_degree_distributions.csv", list(rows[0]), rows)

    fig, axes = plt.subplots(1, 3, figsize=(6.35, 2.75), sharey=True)
    for ia, (ax, comp) in enumerate(zip(axes, COMP_LABELS)):
        summ = []
        for a, color, marker in [(0, COL_A, "o"), (1, COL_B, "s")]:
            rr = sorted([r for r in rows if r["composition"] == comp and r["species"] == "AB"[a]],
                        key=lambda r: r["k"])
            ks = np.array([r["k"] for r in rr]); y = np.array([r["mc_probability"] for r in rr]); t = np.array([r["theory_probability"] for r in rr])
            good = y > 0
            ax.plot(ks, t, color=color, lw=1.25, alpha=.9, zorder=2)
            ax.plot(ks[good], y[good], marker, color=color, ms=3.2, mfc=color,
                    mec="white", mew=.35, linestyle="none", zorder=3)
            summ.append((float(nt.canonical_degrees([sum(COMPOSITIONS[ia])]*2, EPS, BETA)[0][0]) if False else 0))
        ax.set_yscale("log"); ax.set_xlabel(r"Degree $k$")
        ax.set_title(f"({'abc'[ia]}) $N_A:N_B={comp}$", pad=5)
        ax.grid(alpha=.16, linewidth=.5)
        ax.ticklabel_format(style="plain", axis="x", useOffset=False)
    axes[0].set_ylabel(r"$P_a(k)$")
    handles = [Line2D([], [], color=COL_A, marker="o", linestyle="none", ms=4,
                       mfc=COL_A, mec="white", label="A (MC)"),
               Line2D([], [], color=COL_B, marker="s", linestyle="none", ms=4,
                       mfc=COL_B, mec="white", label="B (MC)"),
               Line2D([], [], color="black", lw=1.2, label="Exact PGF")]
    fig.legend(handles=handles, loc="upper center", ncol=3,
               bbox_to_anchor=(.5, 1.035), frameon=False,
               handlelength=1.5, columnspacing=1.8)
    fig.subplots_adjust(left=.095, right=.99, bottom=.18, top=.78, wspace=.10)
    fig.savefig(NEG_FIG / "fig2_species_degree_distributions.pdf")
    fig.savefig(NEG_FIG / "fig2_species_degree_distributions.png", dpi=300)
    plt.close(fig)
    return rows


def entropy_energy_negative_figure():
    rows = _read(NEG_DATA / "thermodynamics_mc_summary.csv")
    curves = _read(NEG_DATA / "entropy_energy_curves.csv")
    for r in rows:
        for f in ("u_mc", "u_sem", "s_mc", "s_sem", "u_exact", "s_exact"):
            r[f] = float(r[f])
    for r in curves:
        for f in ("u_exact", "s_exact"):
            r[f] = float(r[f])
    fig, axes = plt.subplots(1, 3, figsize=(6.35, 2.55))
    for ia, (ax, comp) in enumerate(zip(axes, COMP_LABELS)):
        cc = [r for r in curves if r["composition"] == comp]
        rr = [r for r in rows if r["composition"] == comp]
        ax.plot([r["u_exact"]/1000 for r in cc], [r["s_exact"] for r in cc],
                color="black", lw=1.35, label="Exact canonical")
        ax.errorbar([r["u_mc"]/1000 for r in rr], [r["s_mc"] for r in rr],
                    xerr=1.96*np.array([r["u_sem"] for r in rr])/1000,
                    yerr=1.96*np.array([r["s_sem"] for r in rr]),
                    fmt="o", ms=4.2, color="#b2182b", ecolor="#b2182b",
                    elinewidth=.9, capsize=1.4, label="MC + integration", zorder=3)
        ax.text(.55, .06, r"$\beta$ grows to the left", transform=ax.transAxes,
                ha="center", fontsize=8.2, color="0.2")
        ax.set_xlabel("")
        if ia == 0: ax.set_ylabel(r"Entropy per node $s=S/N$")
        ax.set_title(f"({'abc'[ia]}) $N_A:N_B={comp}$", pad=5)
        ax.grid(alpha=.16, linewidth=.5)
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.tick_params(axis="x", labelsize=8)
    handles = [Line2D([], [], color="black", lw=1.2, label="Exact canonical"),
               Line2D([], [], color="#b2182b", marker="o", linestyle="none",
                       label="MC (thermodynamic integration)")]
    fig.legend(handles=handles, loc="upper center", ncol=2,
               bbox_to_anchor=(.5, 1.035), frameon=False,
               handlelength=1.5, columnspacing=2.0)
    fig.subplots_adjust(left=.10, right=.99, bottom=.25, top=.80, wspace=.25)
    fig.text(.52, .022, r"Energy per node $u$ ($10^3$ energy units)", ha="center", va="bottom", fontsize=10)
    fig.savefig(NEG_FIG / "fig3_entropy_energy.pdf")
    fig.savefig(NEG_FIG / "fig3_entropy_energy.png", dpi=300)
    plt.close(fig)
    return rows


if __name__ == "__main__":
    setup_style()
    degree_negative_figure()
    entropy_energy_negative_figure()
    print("negative degree and entropy-energy figures done")
