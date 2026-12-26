"""Generate figures for highlighted results not covered by the earlier figures.

The figures cover (i) species chemical potentials and the finite-insertion
identity, (ii) annealing of the species composition, (iii) the distinction
between the fixed-edge and canonical degree laws, (iv) the sparse Poisson
limit, and (v) the N^2 finite-size scaling of entropy and energy.

Run from the project root with

    python3 run_highlight_figures.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import gammaln
from scipy.stats import binom, poisson

import network_thermodynamics as nt
from run_simulations import COL_A, COL_B, COMPOSITIONS, DATA, EPS, FIG, setup_style, write_csv


# ---------------------------------------------------------------------------
# Shared exact helpers
# ---------------------------------------------------------------------------
def _chemical_potentials(counts, beta):
    """Return quenched finite-N chemical potentials and exact insertion costs."""
    n = np.asarray(counts, dtype=float)
    val = nt.canonical_parameters(n, EPS, beta)
    ell = val["ell"]
    T = 1.0 / beta
    mu = []
    for a in range(len(n)):
        bracket = (n[a] - 0.5) * ell[(a, a)]
        bracket += sum(
            n[b] * ell[(min(a, b), max(a, b))] for b in range(len(n)) if b != a
        )
        mu.append(-T * bracket)
    insertions = []
    for a in range(len(n)):
        plus = n.copy()
        plus[a] += 1.0
        insertions.append(nt.canonical_parameters(plus, EPS, beta)["F"] - val["F"])
    return np.asarray(mu), np.asarray(insertions), val


def _annealed_curve(nodes, beta):
    """Exact annealed free energy per node versus x, including x=0 and x=1."""
    na = np.arange(0, nodes + 1, dtype=float)
    nb = nodes - na
    m_aa = na * (na - 1.0) / 2.0
    m_bb = nb * (nb - 1.0) / 2.0
    m_ab = na * nb
    log_z = (
        m_aa * np.logaddexp(0.0, -beta * EPS[0, 0])
        + m_bb * np.logaddexp(0.0, -beta * EPS[1, 1])
        + m_ab * np.logaddexp(0.0, -beta * EPS[0, 1])
    )
    log_w = gammaln(nodes + 1) - gammaln(na + 1) - gammaln(nb + 1)
    # F_ann = -beta^{-1} log(Z W), with k_B = 1.
    free = -(log_z + log_w) / beta
    return na / nodes, free / nodes


# ---------------------------------------------------------------------------
# Figure 8. Chemical potentials, their temperature sign, and finite insertion
# ---------------------------------------------------------------------------
def chemical_potential_figure():
    N = 6000
    beta = 1.25
    na_values = np.unique(np.r_[59, np.arange(60, N, 60), 545])  # include 1:100, 1:10
    rows = []
    for na in na_values:
        nb = N - int(na)
        mu, insertion, _ = _chemical_potentials([int(na), nb], beta)
        rows.append({
            "N": N, "beta": beta, "N_A": int(na), "N_B": int(nb),
            "x": float(na) / N,
            "mu_A": float(mu[0]), "mu_B": float(mu[1]),
            "insertion_A": float(insertion[0]),
            "insertion_B": float(insertion[1]),
            "residual_A": float(mu[0] - insertion[0]),
            "residual_B": float(mu[1] - insertion[1]),
        })
    write_csv(DATA / "chemical_potentials_composition.csv", list(rows[0]), rows)

    beta_rows = []
    betas = np.linspace(0.1, 1.5, 80)
    for b in betas:
        mu, _, _ = _chemical_potentials([3000, 3000], float(b))
        beta_rows.append({
            "N": N, "beta": float(b),
            "mu_A_over_N": float(mu[0]) / N,
            "mu_B_over_N": float(mu[1]) / N,
        })
    write_csv(DATA / "chemical_potentials_temperature.csv", list(beta_rows[0]), beta_rows)

    fig, axes = plt.subplots(1, 3, figsize=(7.45, 2.7))
    ax = axes[0]
    x = np.array([r["x"] for r in rows])
    ax.plot(x, [r["mu_A"] for r in rows], color=COL_A, label="Species $A$")
    ax.plot(x, [r["mu_B"] for r in rows], color=COL_B, label="Species $B$")
    for counts in COMPOSITIONS:
        ax.axvline(counts[0] / sum(counts), color="0.55", lw=0.6, ls=":")
    ax.axhline(0.0, color="k", lw=0.5)
    ax.set_xlabel("Composition $x=N_A/N$")
    ax.set_ylabel("Chemical potential $\\mu_a$")
    ax.set_title("(a) $N=6000$, $\\beta=1.25$", loc="left")

    ax = axes[1]
    beta_arr = np.array([r["beta"] for r in beta_rows])
    mu_a = np.array([r["mu_A_over_N"] for r in beta_rows])
    mu_b = np.array([r["mu_B_over_N"] for r in beta_rows])
    ax.plot(beta_arr, mu_a, color=COL_A)
    ax.plot(beta_arr, mu_b, color=COL_B)
    ax.axhline(0.0, color="k", lw=0.5)
    ax.set_yscale("symlog", linthresh=1e-4, linscale=0.8)
    ax.set_xlim(0.0, 1.55)
    ax.set_xlabel("Inverse temperature $\\beta$")
    ax.set_ylabel("Chemical potential $\\mu_a/N$")
    ax.set_title("(b) $N=6000$, $x=1/2$", loc="left")

    ax = axes[2]
    ax.plot(x, 1e3 * np.array([r["residual_A"] for r in rows]),
            color=COL_A, label="Species $A$")
    ax.plot(x, 1e3 * np.array([r["residual_B"] for r in rows]),
            color=COL_B, label="Species $B$")
    ax.set_xlabel("Composition $x=N_A/N$")
    ax.set_ylabel("Insertion residual $10^3(\\mu_a-\\Delta F_a)$")
    ax.set_title("(c) Insertion residual", loc="left")
    ax.set_ylim(0.0, 0.90)
    ax.legend(frameon=False, loc="center right", fontsize=10.2)

    axes[0].legend(frameon=False, loc="lower left", fontsize=10.2)
    for ax in axes:
        ax.tick_params(direction="in", top=True, right=True)
    fig.tight_layout()
    fig.savefig(FIG / "fig8_chemical_potentials.pdf")
    fig.savefig(FIG / "fig8_chemical_potentials.png", dpi=300)
    plt.close(fig)

    ell = nt.canonical_parameters([3000, 3000], EPS, beta)["ell"]
    return {
        "N": N,
        "beta": beta,
        "max_abs_residual_A": float(np.max(np.abs([r["residual_A"] for r in rows]))),
        "max_abs_residual_B": float(np.max(np.abs([r["residual_B"] for r in rows]))),
        "insertion_residual_AA": float(ell[(0, 0)] / (2.0 * beta)),
        "insertion_residual_BB": float(ell[(1, 1)] / (2.0 * beta)),
        "mu_A_at_x_half": float(_chemical_potentials([3000, 3000], beta)[0][0]),
        "mu_B_at_x_half": float(_chemical_potentials([3000, 3000], beta)[0][1]),
    }


# ---------------------------------------------------------------------------
# Figure 9. Annealed composition
# ---------------------------------------------------------------------------
def annealed_composition_figure():
    N = 6000
    curve_betas = [1.25, 1.5, 2.0, 2.5]
    curve_rows = []
    for b in curve_betas:
        x, f_per_node = _annealed_curve(N, b)
        i_min = int(np.argmin(f_per_node))
        shifted = f_per_node - f_per_node[i_min]
        for xx, ff in zip(x, shifted):
            curve_rows.append({"N": N, "beta": b, "x": float(xx),
                               "F_ann_shifted_per_node": float(ff)})
    write_csv(DATA / "annealed_curves.csv", list(curve_rows[0]), curve_rows)

    nodes_values = [1500, 3000, 6000, 12000]
    beta_grid = np.linspace(1.2, 3.2, 33)
    optimum_rows = []
    for n in nodes_values:
        for b in beta_grid:
            x, f = _annealed_curve(n, b)
            i_min = int(np.argmin(f))
            optimum_rows.append({"N": n, "beta": float(b),
                                 "x_star": float(x[i_min]),
                                 "F_ann_min_per_node": float(f[i_min])})
    write_csv(DATA / "annealed_optima.csv", list(optimum_rows[0]), optimum_rows)

    fig, axes = plt.subplots(1, 2, figsize=(7.45, 2.85))
    ax = axes[0]
    palette = ["#1b7837", "#2166ac", "#b2182b", "#7b3294"]
    for b, color in zip(curve_betas, palette):
        xs = [r["x"] for r in curve_rows if r["beta"] == b]
        fs = [r["F_ann_shifted_per_node"] for r in curve_rows if r["beta"] == b]
        ax.plot(xs, fs, color=color, label=f"Curve $\\beta={b}$")
        imin = int(np.argmin(fs))
        ax.plot(xs[imin], fs[imin], "o", color=color, ms=4)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 5.0)
    ax.set_xlabel("Composition $x=N_A/N$")
    ax.set_ylabel("$F_{\\rm ann}(x)-F_{\\rm ann}(x_*)$ per node")
    ax.set_title("(a) Annealed free energy, $N=6000$", loc="left")
    ax.legend(frameon=False, fontsize=10.0, loc="upper center", ncol=2,
              columnspacing=0.8)
    ax.tick_params(direction="in", top=True, right=True)

    ax = axes[1]
    for n, color in zip(nodes_values, palette):
        xs = [r["beta"] for r in optimum_rows if r["N"] == n]
        ys = [r["x_star"] for r in optimum_rows if r["N"] == n]
        ax.plot(xs, ys, color=color, label=f"$N={n}$")
    ax.set_xlabel("Inverse temperature $\\beta$")
    ax.set_ylabel("Minimizing fraction $x_*$")
    ax.set_title("(b) Annealed equilibrium composition", loc="left")
    ax.set_ylim(0.48, 1.29)
    ax.legend(frameon=False, fontsize=10.0, loc="upper center", ncol=2,
              columnspacing=0.8)
    ax.tick_params(direction="in", top=True, right=True)

    fig.tight_layout()
    fig.savefig(FIG / "fig9_annealed_composition.pdf")
    fig.savefig(FIG / "fig9_annealed_composition.png", dpi=300)
    plt.close(fig)

    # Values quoted in the Results paragraph.
    x6000_125, f6000_125 = _annealed_curve(6000, 1.25)
    x6000_2, f6000_2 = _annealed_curve(6000, 2.0)
    return {
        "N_curve": N,
        "curve_betas": curve_betas,
        "optimum_curve_Ns": nodes_values,
        "x_star_N6000_beta1.25": float(x6000_125[int(np.argmin(f6000_125))]),
        "x_star_N6000_beta2": float(x6000_2[int(np.argmin(f6000_2))]),
    }


# ---------------------------------------------------------------------------
# Figure 10. Fixed-edge versus canonical degree law at the same mean
# ---------------------------------------------------------------------------
def ensemble_degree_figure():
    n = 30
    mean_degree = 4.0
    L = int(mean_degree * n / 2)
    p = mean_degree / (n - 1)
    ks = np.arange(0, 14)
    hyp_full = nt.fixed_L_degree_pmf(n, L, kmax=n - 1)
    hyp = hyp_full[:len(ks)]
    can = binom.pmf(ks, n - 1, p)
    tv = 0.5 * np.abs(hyp_full - binom.pmf(np.arange(n), n - 1, p)).sum()
    rows = [{"k": int(k), "P_hyp": float(h), "P_canonical": float(c),
             "difference": float(h - c)}
            for k, h, c in zip(ks, hyp, can)]
    write_csv(DATA / "ensemble_degree_law_N30.csv", list(rows[0]), rows)

    Nvals = np.array([10, 20, 30, 40, 50, 60, 80, 100, 150, 200])
    tv_rows = []
    for nn in Nvals:
        LL = int(mean_degree * nn / 2)
        pp = mean_degree / (nn - 1)
        hh = nt.fixed_L_degree_pmf(int(nn), LL, kmax=int(nn) - 1)
        bb = binom.pmf(np.arange(nn), nn - 1, pp)
        tv_rows.append({"N": int(nn), "L": LL, "mean_degree": mean_degree,
                        "total_variation": float(0.5 * np.abs(hh - bb).sum())})
    write_csv(DATA / "ensemble_degree_tv.csv", list(tv_rows[0]), tv_rows)
    slope = float(np.polyfit(np.log(Nvals),
                             np.log([r["total_variation"] for r in tv_rows]), 1)[0])

    fig, axes = plt.subplots(1, 3, figsize=(7.45, 2.85))
    ax = axes[0]
    ax.plot(ks, hyp, "o-", color=COL_B, ms=3.5, lw=0.9,
            label="Hypergeometric")
    ax.plot(ks, can, "s--", color="#d97706", ms=3.5, lw=0.9,
            label="Canonical binomial")
    ax.set_yscale("log")
    ax.set_xlabel("Degree $k$")
    ax.set_ylabel("$P(k)$")
    ax.set_title(f"(a) $N={n}$, $L={L}$, $\\langle k\\rangle=4$", loc="left")
    handles, labels = ax.get_legend_handles_labels()

    ax = axes[1]
    ax.bar(ks, np.array([r["difference"] for r in rows]), color="#6a51a3",
           width=0.7)
    ax.axhline(0.0, color="k", lw=0.5)
    ax.set_xlabel("Degree $k$")
    ax.set_ylabel("$P_{\\rm hyp}(k)-P_{\\rm can}(k)$")
    ax.set_title("(b) Difference at the same mean", loc="left")

    ax = axes[2]
    tvs = np.array([r["total_variation"] for r in tv_rows])
    ax.loglog(Nvals, tvs, "o", color="#b2182b", ms=4)
    # guide line parallel to N^{-1} anchored at the N=50 value
    yy = tvs[4] * (Nvals / 50.0) ** (-1.0)
    ax.loglog(Nvals, yy, "--", color="0.45", lw=0.9)
    ax.set_xlabel("$N$")
    ax.set_ylabel("Total variation distance")
    ax.set_title("(c) Ensemble mismatch vanishes", loc="left")
    ax.text(0.96, 0.94, f"Fit slope {slope:.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=9.6)
    for ax in axes:
        ax.tick_params(direction="in", top=True, right=True)
    fig.legend(handles, labels, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.005), frameon=False, fontsize=9.8,
               handlelength=1.5, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    fig.savefig(FIG / "fig10_ensemble_degree_laws.pdf")
    fig.savefig(FIG / "fig10_ensemble_degree_laws.png", dpi=300)
    plt.close(fig)

    return {"N": n, "L": L, "mean_degree": mean_degree,
            "total_variation_N30": float(tv),
            "max_abs_difference_N30": float(np.max(np.abs(hyp_full - binom.pmf(np.arange(n), n - 1, p)))),
            "tv_slope": slope}


# ---------------------------------------------------------------------------
# Figure 11. Sparse Poisson limit from the exact binomial degree law
# ---------------------------------------------------------------------------
def sparse_poisson_figure():
    pmf_Ns = [20, 100, 1000]
    ks = np.arange(0, 10)
    pmf_rows = []
    for N in pmf_Ns:
        pmf = nt.degree_pmf([N // 2, N - N // 2], np.ones((2, 2)), np.log(N), 0,
                            kmax=len(ks) - 1)
        for k, val in zip(ks, pmf):
            pmf_rows.append({"N": N, "k": int(k), "P_exact": float(val),
                             "P_poisson_1": float(poisson.pmf(k, 1.0))})
    write_csv(DATA / "sparse_poisson_pmf.csv", list(pmf_rows[0]), pmf_rows)

    Nvals = np.array([10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000])
    tv_rows = []
    for N in Nvals:
        p = 1.0 / (N + 1.0)
        kk = np.arange(0, N)
        tv = 0.5 * np.abs(binom.pmf(kk, N - 1, p) - poisson.pmf(kk, 1.0)).sum()
        tv_rows.append({"N": int(N), "beta": math.log(float(N)),
                        "p": p, "total_variation": float(tv)})
    write_csv(DATA / "sparse_poisson_tv.csv", list(tv_rows[0]), tv_rows)
    slope = float(np.polyfit(np.log(Nvals),
                             np.log([r["total_variation"] for r in tv_rows]), 1)[0])

    fig, axes = plt.subplots(1, 2, figsize=(7.45, 2.85))
    ax = axes[0]
    colors = ["#d97706", "#2166ac", "#1b7837"]
    for N, color in zip(pmf_Ns, colors):
        vals = np.array([r["P_exact"] for r in pmf_rows if r["N"] == N])
        ax.plot(ks, vals, "-o", color=color, ms=3.5, lw=0.9, label=f"Exact, $N={N}$")
    ax.plot(ks, poisson.pmf(ks, 1.0), "k--", lw=1.1, label="Poisson(1)")
    ax.set_yscale("log")
    ax.set_xlabel("Degree $k$")
    ax.set_ylabel("$P(k)$")
    ax.set_title("(a) $\\beta=\\ln N$, $\\epsilon_{ab}=1$", loc="left")
    ax.legend(frameon=False, fontsize=9.6, loc="lower left")

    ax = axes[1]
    tvs = np.array([r["total_variation"] for r in tv_rows])
    ax.loglog(Nvals, tvs, "o", color="#b2182b", ms=4)
    yy = tvs[0] * (Nvals / Nvals[0]) ** (-1.0)
    ax.loglog(Nvals, yy, "--", color="0.45", lw=0.9, label="Guide: $\\propto N^{-1}$")
    ax.set_xlabel("$N$")
    ax.set_ylabel("Total variation distance")
    ax.set_title("(b) Approach to Poisson", loc="left")
    ax.text(0.96, 0.94, f"Fit slope {slope:.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=9.6)
    ax.legend(frameon=False, fontsize=10.0, loc="lower left")
    for ax in axes:
        ax.tick_params(direction="in", top=True, right=True)
    fig.tight_layout()
    fig.savefig(FIG / "fig11_sparse_poisson.pdf")
    fig.savefig(FIG / "fig11_sparse_poisson.png", dpi=300)
    plt.close(fig)

    return {"pmf_Ns": pmf_Ns, "tv_Ns": Nvals.tolist(),
            "tv_at_20": float(tvs[1]), "tv_at_100": float(tvs[3]),
            "tv_at_1000": float(tvs[6]), "tv_slope": slope}


# ---------------------------------------------------------------------------
# Figure 12. Finite-size scaling of entropy and energy
# ---------------------------------------------------------------------------
def finite_size_scaling_figure():
    Nvals = np.array([500, 1000, 2000, 4000, 6000, 8000, 16000, 32000])
    rows = []
    for N in Nvals:
        val = nt.canonical_parameters([int(N) // 2, int(N) - int(N) // 2],
                                      EPS, 1.25)
        rows.append({
            "N": int(N), "S": float(val["S"]), "U": float(val["U"]),
            "S_over_N2": float(val["S"]) / float(N) ** 2,
            "U_over_N2": float(val["U"]) / float(N) ** 2,
        })
    write_csv(DATA / "finite_size_scaling_extended.csv", list(rows[0]), rows)

    s = np.array([r["S"] for r in rows])
    u = np.array([r["U"] for r in rows])
    s2 = s / Nvals ** 2
    u2 = u / Nvals ** 2
    coef_s = np.polyfit(1.0 / Nvals, s2, 1)
    coef_u = np.polyfit(1.0 / Nvals, u2, 1)
    slope_s = np.diff(np.log(s)) / np.diff(np.log(Nvals))
    slope_u = np.diff(np.log(u)) / np.diff(np.log(Nvals))

    fig, axes = plt.subplots(1, 3, figsize=(7.45, 2.55))
    inv_n = 1.0 / Nvals
    line_x = np.linspace(0.0, float(inv_n.max()), 100)

    scaling_panels = [
        (axes[0], s2, coef_s, "#7b3294", "o", r"$S/N^2$", r"(a) Entropy scaling"),
        (axes[1], u2, coef_u, "#d97706", "s", r"$U/N^2$", r"(b) Energy scaling"),
    ]
    for ax, vals, coef, color, marker, ylabel, title in scaling_panels:
        ax.plot(inv_n, vals, marker, color=color, ms=4.2, label=ylabel)
        ax.plot(line_x, np.polyval(coef, line_x), "--", color=color, lw=0.9)
        ax.set_xlabel(r"Inverse size $1/N$")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.text(0.96, 0.93, f"Intercept {coef[-1]:.7f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9.8)
        ax.tick_params(direction="in", top=True, right=True)

    ax = axes[2]
    xmid = np.sqrt(Nvals[:-1] * Nvals[1:])
    ax.semilogx(xmid, slope_s, "o-", color="#7b3294", ms=4, lw=0.9,
                label="Entropy slope")
    ax.semilogx(xmid, slope_u, "s--", color="#d97706", ms=4, lw=0.9,
                label="Energy slope")
    ax.axhline(2.0, color="k", ls=":", lw=0.8)
    ax.set_xlabel(r"$N$")
    ax.set_ylabel("Local log slope")
    ax.set_title("(c) Approach to quadratic scaling", loc="left", fontsize=10.5)
    ax.legend(frameon=False, fontsize=9.8, loc="upper right")
    ax.tick_params(direction="in", top=True, right=True)

    for ax in axes:
        ax.tick_params(direction="in", top=True, right=True)
    fig.tight_layout()
    fig.savefig(FIG / "fig12_finite_size_scaling.pdf")
    fig.savefig(FIG / "fig12_finite_size_scaling.png", dpi=300)
    plt.close(fig)

    return {
        "N": Nvals.tolist(),
        "S_over_N2_intercept": float(coef_s[-1]),
        "U_over_N2_intercept": float(coef_u[-1]),
        "S_over_N2_slope_in_invN": float(coef_s[0]),
        "U_over_N2_slope_in_invN": float(coef_u[0]),
        "min_local_slope_S": float(np.min(slope_s)),
        "min_local_slope_U": float(np.min(slope_u)),
    }


def main():
    setup_style()
    summary = {}
    print("chemical potentials")
    summary["chemical_potentials"] = chemical_potential_figure()
    print("annealed composition")
    summary["annealed_composition"] = annealed_composition_figure()
    print("ensemble degree laws")
    summary["ensemble_degree_laws"] = ensemble_degree_figure()
    print("sparse Poisson")
    summary["sparse_poisson"] = sparse_poisson_figure()
    print("finite-size scaling")
    summary["finite_size_scaling"] = finite_size_scaling_figure()
    with (DATA / "highlight_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
