"""Schematic illustrations for the fixed-species graph model and its representations."""

from __future__ import annotations

import numpy as np
import matplotlib as mpl
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
from matplotlib.lines import Line2D

import network_thermodynamics as nt
from run_simulations import EPS, FIG, setup_style, plt

COL_A = "#1b7837"
COL_B = "#2166ac"
COL_AA = "#1b7837"
COL_AB = "#7b3294"
COL_BB = "#2166ac"


def _blank(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")


def _roundbox(ax, x, y, w, h, fc, ec="none", alpha=1.0, lw=1.0, rounding=0.04, z=1):
    box = FancyBboxPatch((x, y), w, h,
                         boxstyle=f"round,pad=0.006,rounding_size={rounding}",
                         linewidth=lw, edgecolor=ec, facecolor=fc,
                         alpha=alpha, zorder=z)
    ax.add_patch(box)
    return box


def _node(ax, x, y, color, label=None, s=145, z=4):
    ax.scatter([x], [y], s=s, c=color, edgecolors="white", linewidths=0.8, zorder=z)
    if label is not None:
        ax.text(x, y, label, ha="center", va="center", fontsize=7.0,
                color="white", fontweight="bold", zorder=z + 1)


def _node_positions():
    # Six A-nodes on the left, four B-nodes on the right.  The display is an
    # illustration only; no layout information enters the ensemble.
    a = np.array([[0.36, 0.205], [0.18, 0.34], [0.18, 0.59], [0.31, 0.80],
                  [0.50, 0.30], [0.48, 0.67]])
    b = np.array([[0.79, 0.205], [0.90, 0.42], [0.69, 0.80], [0.66, 0.51]])
    return a, b


def model_schematic():
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.25))
    axes = axes.ravel()
    for ax in axes:
        _blank(ax)

    # (a) Fixed populations.
    ax = axes[0]
    ax.set_title("(a) Fixed species populations", loc="left", fontsize=10.3)
    a, b = _node_positions()
    for i, (x, y) in enumerate(a):
        _node(ax, x, y, COL_A, "A", s=165)
    for i, (x, y) in enumerate(b):
        _node(ax, x, y, COL_B, "B", s=165)
    ax.text(0.37, 0.96, r"$N_A=6$", ha="center", va="top", fontsize=12, color=COL_A)
    ax.text(0.80, 0.96, r"$N_B=4$", ha="center", va="top", fontsize=12, color=COL_B)
    ax.text(0.50, 0.055, r"$N=N_A+N_B=10$; populations are fixed (quenched)",
            ha="center", va="bottom", fontsize=9.1)
    ax.text(0.50, 0.005, r"Node labels determine species $a=\sigma_i\in\{A,B\}$",
            ha="center", va="bottom", fontsize=9.1)

    # (b) Pair-specific interaction matrix and block sizes.
    ax = axes[1]
    ax.set_title("(b) Links specific to each species pair", loc="left", fontsize=10.3)
    ax.text(0.50, 0.96, "Interaction matrix", ha="center", va="top", fontsize=9.4)
    cell_w, cell_h = 0.17, 0.155
    x0, y0 = 0.26, 0.60
    vals = [[EPS[0, 0], EPS[0, 1]], [EPS[1, 0], EPS[1, 1]]]
    fills = [["#e5f5e0", "#f1e6f5"], ["#f1e6f5", "#deebf7"]]
    for i in range(2):
        for j in range(2):
            xx = x0 + j * cell_w
            yy = y0 - (i + 1) * cell_h
            ax.add_patch(mpl.patches.Rectangle((xx, yy), cell_w, cell_h,
                                                facecolor=fills[i][j],
                                                edgecolor="white", linewidth=2.2,
                                                zorder=2))
            ax.text(xx + cell_w / 2, yy + cell_h / 2, f"{vals[i][j]:.0f}",
                    ha="center", va="center", fontsize=12, zorder=3)
    for j, lab in enumerate(["A", "B"]):
        ax.text(x0 + (j + 0.5) * cell_w, y0 + 0.035, lab, ha="center",
                va="bottom", fontsize=9.5,
                color=COL_A if j == 0 else COL_B)
    for i, lab in enumerate(["A", "B"]):
        ax.text(x0 - 0.06, y0 - (i + 0.5) * cell_h, lab, ha="right",
                va="center", fontsize=9.5,
                color=COL_A if i == 0 else COL_B)
    ax.text(0.59, 0.80, r"$\varepsilon_{ab}=\varepsilon_{ba}$",
            ha="left", va="center", fontsize=10)
    ax.text(0.50, 0.205,
            r"$M_{AA}=\binom{6}{2}=15,\quad M_{AB}=6\cdot4=24,\quad M_{BB}=\binom{4}{2}=6$",
            ha="center", va="center", fontsize=9.1)
    ax.text(0.50, 0.115,
            r"Allowed pairs: $M_{aa}=N_a(N_a-1)/2$, $M_{ab}=N_aN_b$ for $a\ne b$",
            ha="center", va="center", fontsize=9.1)
    ax.text(0.50, 0.022,
            r"Same species pair has one energy; every pair is allowed",
            ha="center", va="bottom", fontsize=9.0)

    # (c) Independent binary link variables.
    ax = axes[2]
    ax.set_title("(c) Independent link occupations", loc="left", fontsize=10.3)
    ax.text(0.50, 0.95, r"One pair $(i,j)$ in block $(a,b)$",
            ha="center", va="top", fontsize=9.4)
    xl, xr = 0.25, 0.68

    # occupied state on top
    y1 = 0.69
    ax.plot([xl, xr], [y1, y1], color="#555555", lw=1.0, ls=(0, (2, 2)), zorder=1)
    _node(ax, xl, y1, COL_A, "a", s=180)
    _node(ax, xr, y1, COL_B, "b", s=180)
    ax.text(0.50, y1 + 0.035, r"$\sigma_{ij}=0$", ha="center", va="bottom", fontsize=9)
    ax.text(0.90, y1, r"Weight $1$", ha="left", va="center", fontsize=9.4)

    y0 = 0.36
    ax.plot([xl, xr], [y0, y0], color="#333333", lw=2.3, zorder=1)
    _node(ax, xl, y0, COL_A, "a", s=180)
    _node(ax, xr, y0, COL_B, "b", s=180)
    ax.text(0.50, y0 + 0.035, r"$\sigma_{ij}=1$", ha="center", va="bottom", fontsize=9)
    ax.text(0.90, y0, r"Weight $e^{-\beta\epsilon_{ab}}$",
            ha="left", va="center", fontsize=9.4)
    ax.text(0.50, 0.115,
            r"$p_{ab}=\dfrac{1}{1+e^{\beta\epsilon_{ab}}}$",
            ha="center", va="bottom", fontsize=10.5)
    ax.text(0.50, 0.012,
            r"$Z=\prod_{a\leq b}(1+e^{-\beta\epsilon_{ab}})^{M_{ab}}$",
            ha="center", va="bottom", fontsize=9.4)

    # (d) One sampled graph from the same model.
    ax = axes[3]
    ax.set_title("(d) One graph drawn from $P_\\beta(G)$", loc="left", fontsize=10.3)
    a, b = _node_positions()
    positions = np.vstack([a, b])
    seed = 1
    rng = np.random.default_rng(seed)
    labels, degrees, n_edges, _, edges = nt.sample_canonical_graph(
        [6, 4], EPS, 0.4, rng, return_edges=True
    )
    for u, v in edges:
        su, sv = int(labels[u]), int(labels[v])
        key = tuple(sorted((su, sv)))
        color = {(0, 0): COL_AA, (0, 1): COL_AB, (1, 1): COL_BB}[key]
        ax.plot([positions[u, 0], positions[v, 0]],
                [positions[u, 1], positions[v, 1]],
                color=color, lw=1.0, alpha=0.85, zorder=1)
    # Label nodes by species.  No node IDs are needed for this illustration.
    for i, (x, y) in enumerate(a):
        _node(ax, x, y, COL_A, "A", s=150)
    for i, (x, y) in enumerate(b):
        _node(ax, x, y, COL_B, "B", s=150)

    lab = np.asarray(labels)
    L = np.array([sum((lab[u] == a0 and lab[v] == a0) for u, v in edges) for a0 in [0]])
    L_aa = int(sum(lab[u] == 0 and lab[v] == 0 for u, v in edges))
    L_bb = int(sum(lab[u] == 1 and lab[v] == 1 for u, v in edges))
    L_ab = int(n_edges - L_aa - L_bb)
    U = L_aa * EPS[0, 0] + L_ab * EPS[0, 1] + L_bb * EPS[1, 1]
    ax.text(0.50, 0.045,
            f"$L_{{AA}}={L_aa},\\ L_{{AB}}={L_ab},\\ L_{{BB}}={L_bb}$;  "
            f"$U={U:g}$,  $L={int(n_edges)}$",
            ha="center", va="bottom", fontsize=9.0)
    ax.text(0.50, 0.005,
            r"Edge colour: $AA$ (green), $AB$ (purple), $BB$ (blue)",
            ha="center", va="bottom", fontsize=8.7)

    fig.tight_layout(h_pad=0.25, w_pad=0.4)
    fig.savefig(FIG / "fig_model_schematic.pdf")
    fig.savefig(FIG / "fig_model_schematic.png", dpi=300)
    plt.close(fig)
    return {"small_N": 10, "small_N_A": 6, "small_N_B": 4,
            "seed": seed, "beta": 0.4, "edges": int(n_edges), "U": float(U)}


# ---------------------------------------------------------------------------
# Representation map
# ---------------------------------------------------------------------------
def _arrow(ax, p0, p1, color="0.35", lw=1.1, style="-|>", ls="-", rad=0.0,
           mut=10, z=2):
    arr = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=mut,
                          linewidth=lw, color=color, linestyle=ls,
                          zorder=z, shrinkA=0, shrinkB=0,
                          connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(arr)


def representation_map():
    setup_style()
    fig = plt.figure(figsize=(7.45, 3.9))
    ax = fig.add_axes([0, 0, 1, 1]); _blank(ax)

    # Uniform text size for every label in this diagram.
    FS = 11.0

    # Box title/line layout for the four branches.  The widths below are
    # chosen from the measured text extents at FS so that each box hugs its
    # longest line and all lines share a left margin.
    boxes = [
        (0.0905, 0.186, "#f1e6f5", "#7b3294", "Spectral modes",
         r"State: eigenmodes", r"Field: $\beta_{\rm sp}$",
         r"Reports: $E_{\rm sp}$, $S_{\rm sp}$"),
        (0.3015, 0.186, "#e5f5e0", "#1b7837", "Species partition",
         r"State: partitions", r"Field: $T$",
         r"Reports: $Q_{\rm mod}$, $C$"),
        (0.5125, 0.186, "#fff0d4", "#d97706", "Walks",
         r"State: long walks", r"Field: link weights",
         r"Reports: $h_{\rm RB}$, $\pi_i$"),
        (0.7235, 0.186, "#fde7e9", "#b2182b", "Components",
         r"State: clusters", r"Field: none",
         r"Reports: $g(\beta)$, $\beta_c$"),
    ]
    centres = [x + w / 2 for x, w, *_ in boxes]
    box_top = 0.565
    box_h = 0.235
    bus_y = 0.620

    # Input box: text-width-fitted and left aligned.
    _roundbox(ax, 0.287, 0.862, 0.426, 0.078, "#eef4fa", ec="#4575b4", lw=1.0)
    ax.text(0.303, 0.901,
            r"$N$, fixed $N_a$ ($\sum_aN_a=N$), pair energies $\epsilon_{ab}=\epsilon_{ba}$",
            ha="left", va="center", fontsize=FS)
    _arrow(ax, (0.5, 0.862), (0.5, 0.807), lw=1.25, mut=12)
    ax.text(0.515, 0.835, r"Boltzmann weight $e^{-\beta U}$", ha="left",
            va="center", fontsize=FS)

    # Central ensemble box, also left aligned and fitted to its text.
    _roundbox(ax, 0.257, 0.675, 0.486, 0.132, "#f7f7f7", ec="#333333", lw=1.1)
    ax.text(0.275, 0.762,
            r"Graph Gibbs ensemble:  $G\sim P_\beta(G)\propto e^{-\beta U}$",
            ha="left", va="center", fontsize=FS)
    ax.text(0.275, 0.714,
            r"State $G$, field $\beta$;  $U=\sum_{a\leq b}\epsilon_{ab}L_{ab}$;  $Z$, $F$, $S$, $U$, $\mu_a$, $p_a(k)$",
            ha="left", va="center", fontsize=FS)

    # Orthogonal tree: one vertical trunk, one horizontal bus, four drops.
    ax.plot([0.50, 0.50], [0.675, bus_y], color="0.35", lw=1.25,
            solid_capstyle="butt", zorder=2)
    ax.plot([centres[0], centres[-1]], [bus_y, bus_y], color="0.35", lw=1.25,
            solid_capstyle="butt", zorder=2)
    for xc in centres:
        _arrow(ax, (xc, bus_y), (xc, box_top), lw=1.25, mut=11)

    # Four branch-specific state spaces.  The padding around the text is
    # deliberately small; all text inside each box is left aligned.
    for x, w, fc, ec, title, s1, s2, s3 in boxes:
        _roundbox(ax, x, box_top - box_h, w, box_h, fc, ec=ec, lw=1.05)
        tx = x + 0.016
        ax.text(tx, box_top - 0.024, title, ha="left", va="top",
                fontsize=FS, color=ec, fontweight="bold")
        ax.text(tx, box_top - 0.070, s1, ha="left", va="top", fontsize=FS)
        ax.text(tx, box_top - 0.116, s2, ha="left", va="top", fontsize=FS)
        ax.text(tx, box_top - 0.162, s3, ha="left", va="top", fontsize=FS)

    ax.text(0.50, 0.285,
            r"All four branches use the same sampled $G$; each state space has its own field",
            ha="center", va="center", fontsize=FS, color="0.25")

    # Fixed-edge alternative.  Its text starts at the same internal left
    # margin; the box is fitted to the longer line.
    _roundbox(ax, 0.195, 0.075, 0.610, 0.125, "#fafafa", ec="#999999", lw=0.8)
    tx = 0.211
    ax.text(tx, 0.163,
            r"Alternative constraint: fix $L=\sum_{a\leq b}L_{ab}$",
            ha="left", va="center", fontsize=FS)
    ax.text(tx, 0.117,
            r"Uniform ensemble at fixed $L$; the degree law becomes hypergeometric",
            ha="left", va="center", fontsize=FS)

    fig.savefig(FIG / "fig_representation_map.pdf")
    fig.savefig(FIG / "fig_representation_map.png", dpi=300)
    plt.close(fig)
    return {}


if __name__ == "__main__":
    print(model_schematic())
    representation_map()
