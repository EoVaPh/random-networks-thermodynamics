#!/usr/bin/env python3
"""Command-line interface for random-network thermodynamics.

The module implements analytic Gibbs-ensemble formulas, exact sampling,
thermodynamic integration, percolation diagnostics, graph-spectral
thermodynamics, modularity thermodynamics, and Ruelle-Bowen centrality.

Run ``python3 thermo_cli.py --help`` or ``python3 thermo_cli.py COMMAND --help``.
The upper-triangular interaction entries are given as
(0,0), (0,1), ..., (0,K-1), (1,1), ..., (K-1,K-1).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _emit(payload, as_json=False):
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True, default=_json_default))
    else:
        if isinstance(payload, dict):
            for key, value in payload.items():
                if isinstance(value, dict):
                    print(f"{key}:")
                    for k, v in value.items():
                        print(f"  {k}: {v}")
                else:
                    print(f"{key}: {value}")
        else:
            print(payload)


def _matrix(values, k):
    a = np.zeros((k, k), dtype=float)
    upper = [(i, j) for i in range(k) for j in range(i, k)]
    if len(values) != len(upper):
        raise SystemExit(
            f"Expected {len(upper)} upper-triangular epsilon values for K={k}, got {len(values)}"
        )
    for value, (i, j) in zip(values, upper):
        a[i, j] = a[j, i] = float(value)
    return a


def _model(args):
    counts = np.asarray(args.composition, dtype=np.int64)
    eps = _matrix(args.eps, len(counts))
    return counts, eps


def add_model_args(parser, default_composition, default_epsilon):
    parser.add_argument("--composition", nargs="+", type=int,
                        default=list(default_composition),
                        help="numbers of vertices of each species")
    parser.add_argument("--eps", nargs="+", type=float,
                        default=list(default_epsilon),
                        help="upper-triangular pair energies: 00,01,...,0,K-1,11,12,...")
    parser.add_argument("--beta", type=float, default=1.25,
                        help="graph-ensemble inverse temperature")
    parser.add_argument("--seed", type=int, default=20261224,
                        help="random seed")
    parser.add_argument("--json", action="store_true", help="emit JSON")


def cmd_theory(args):
    counts, eps = _model(args)
    import network_thermodynamics as nt
    val = nt.canonical_parameters(counts, eps, args.beta)
    means, variances, _ = nt.canonical_degrees(counts, eps, args.beta)
    beta = args.beta
    ell = val["ell"]
    mu = []
    for a in range(len(counts)):
        x = (counts[a] - 0.5) * ell[(a, a)]
        x += sum(counts[b] * ell[(min(a, b), max(a, b))]
                 for b in range(len(counts)) if b != a)
        mu.append(-x / beta)
    payload = {
        "N": int(counts.sum()),
        "beta": beta,
        "T": (1.0 / beta if beta else None),
        "Z_log": val["logZ"],
        "Phi": val["Phi"],
        "F": val["F"],
        "U": val["U"],
        "U_per_node": val["U"] / counts.sum(),
        "S": val["S"],
        "S_per_node": val["S"] / counts.sum(),
        "VarU": val["VarU"],
        "edge_probabilities": {f"{a}{b}": val["p"][(a, b)]
                               for a in range(len(counts)) for b in range(a, len(counts))},
        "mean_degree": {str(a): float(means[a]) for a in range(len(counts))},
        "degree_variance": {str(a): float(variances[a]) for a in range(len(counts))},
        "chemical_potential": {str(a): float(mu[a]) for a in range(len(counts))},
    }
    _emit(payload, args.json)
    return 0


def cmd_degree(args):
    counts, eps = _model(args)
    import network_thermodynamics as nt
    out = {}
    for a in range(len(counts)):
        pmf = nt.degree_pmf(counts, eps, args.beta, a, kmax=args.kmax)
        out[str(a)] = [float(x) for x in pmf]
    payload = {"k": list(range(args.kmax + 1)), "P_by_species": out,
               "beta": args.beta, "composition": counts.tolist()}
    if args.csv:
        arr = np.column_stack([np.arange(args.kmax + 1)] + [np.asarray(out[str(a)]) for a in range(len(counts))])
        np.savetxt(args.csv, arr, delimiter=",",
                   header="k," + ",".join(f"species_{a}" for a in range(len(counts))),
                   comments="", fmt=["%d"] + ["%.12g"] * len(counts))
        print("wrote", args.csv)
    _emit(payload, args.json)
    return 0


def cmd_simulate(args):
    counts, eps = _model(args)
    import network_thermodynamics as nt
    rng = np.random.default_rng(args.seed)
    energies, edges_list, giant = [], [], []
    for rep in range(args.reps):
        labels, degrees, n_edges, energy, edges = nt.sample_canonical_graph(
            counts, eps, args.beta, rng, return_edges=True
        )
        energies.append(energy)
        edges_list.append(edges)
        giant.append(nt.largest_component_fraction(len(labels), edges))
        if rep == 0 and args.edges_out:
            np.savetxt(args.edges_out, edges.astype(int), delimiter=",",
                       header="i,j", comments="", fmt="%d")
            if args.labels_out:
                np.savetxt(args.labels_out, labels.astype(int), fmt="%d",
                           header="species", comments="")
    payload = {
        "N": int(counts.sum()), "beta": args.beta, "reps": args.reps,
        "mean_edges": float(np.mean([len(e) for e in edges_list])),
        "mean_energy": float(np.mean(energies)),
        "mean_energy_sem": float(np.std(energies, ddof=1) / math.sqrt(args.reps)) if args.reps > 1 else None,
        "mean_largest_component_fraction": float(np.mean(giant)),
    }
    _emit(payload, args.json)
    return 0


def cmd_entropy(args):
    counts, eps = _model(args)
    import network_thermodynamics as nt
    grid = np.linspace(0.0, args.beta_max, args.grid_points)
    res = nt.thermodynamic_mc_curve(counts, eps, grid, args.reps, args.seed)
    targets = np.asarray(args.target_beta if args.target_beta else [args.beta], dtype=float)
    payload = {"beta_max": args.beta_max, "grid_points": args.grid_points,
               "reps": args.reps, "points": []}
    for beta in targets:
        j = int(np.argmin(np.abs(grid - beta)))
        payload["points"].append({
            "beta": float(grid[j]),
            "U_over_N_mc": float(res["u_mean"][j] / counts.sum()),
            "U_over_N_sem": float(res["u_sem"][j] / counts.sum()),
            "S_over_N_mc": float(res["s_mean"][j] / counts.sum()),
            "S_over_N_sem": float(res["s_sem"][j] / counts.sum()),
        })
    _emit(payload, args.json)
    return 0


def cmd_percolation(args):
    counts, eps = _model(args)
    import network_thermodynamics as nt
    beta_c = nt.percolation_threshold(counts, eps)
    lam = nt.percolation_eigenvalue(counts, eps, args.beta)
    g = nt.giant_component_theory(counts, eps, args.beta)
    gtot = float(np.dot(np.asarray(counts) / counts.sum(), g))
    payload = {"beta": args.beta, "branching_eigenvalue": lam,
               "beta_c": beta_c, "giant_fraction_theory_by_species": g.tolist(),
               "giant_fraction_theory_total": gtot}
    if args.reps:
        vals = []
        rng = np.random.default_rng(args.seed)
        for _ in range(args.reps):
            _, _, _, _, edges = nt.sample_canonical_graph(
                counts, eps, args.beta, rng, return_edges=True
            )
            vals.append(nt.largest_component_fraction(int(counts.sum()), edges))
        payload["giant_fraction_mc"] = float(np.mean(vals))
        payload["giant_fraction_mc_sem"] = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
    _emit(payload, args.json)
    return 0


def _sample_for_graph_command(args, require_connected=False):
    import network_thermodynamics as nt
    counts, eps = _model(args)
    if counts.sum() > args.max_nodes:
        raise SystemExit(f"N={counts.sum()} exceeds --max-nodes={args.max_nodes}; "
                         "use a smaller --composition for this graph-level command.")
    rng = np.random.default_rng(args.seed)
    attempts = 0
    while True:
        attempts += 1
        labels, degrees, n_edges, energy, edges = nt.sample_canonical_graph(
            counts, eps, args.beta, rng, return_edges=True
        )
        if (not require_connected or
                nt.largest_component_fraction(int(counts.sum()), edges) == 1.0):
            return counts, eps, labels, degrees, n_edges, energy, edges, attempts


def cmd_spectral(args):
    import network_thermodynamics as nt
    _, _, labels, degrees, n_edges, energy, edges, attempts = _sample_for_graph_command(args)
    n = len(labels)
    adj = nt.adjacency_from_edges(n, edges)
    output = {"N": n, "edges": n_edges, "sample_attempts": attempts,
              "trace_invariants": nt.spectral_trace_invariants(adj)}
    for b in args.beta_spectral:
        val = nt.spectral_thermodynamics(adj, b)
        output[f"beta_{b:g}"] = {
            "Z_exact": val["Z"], "E_exact": val["E"], "S_exact": val["S"],
            "Z_poly": val.get("Z_poly"), "E_poly": val.get("E_poly"),
            "S_poly": val.get("S_poly"), "Z_third": val.get("Z_third"),
            "E_third": val.get("E_third"), "S_third": val.get("S_third"),
        }
    _emit(output, args.json)
    return 0


def cmd_centrality(args):
    import network_thermodynamics as nt
    counts, eps, labels, degrees, n_edges, energy, edges, attempts = _sample_for_graph_command(
        args, require_connected=True
    )
    n = len(labels)
    adj = nt.adjacency_from_edges(n, edges)
    ent = nt.ruelle_bowen_thermodynamics(adj, None)
    e = args.nonedge_weight
    output = {
        "N": n, "edges": n_edges, "mean_degree": float(degrees.mean()),
        "entropy_rate": ent["entropy_rate"],
        "lambda_entropy": ent["lambda"],
        "simple_random_walk_entropy_rate": nt.simple_random_walk_entropy_rate(adj),
        "entropy_rank_by_node": ent["stationary"].tolist(),
    }
    if e is not None:
        free = nt.ruelle_bowen_thermodynamics(adj, e)
        output.update({
            "nonedge_weight": e,
            "free_energy_rate": free["free_energy_rate"],
            "free_energy_entropy_rate": free["entropy_rate"],
            "mean_telescoping_energy": free["mean_telescoping_energy"],
            "free_energy_rank_by_node": free["stationary"].tolist(),
        })
    _emit(output, args.json)
    return 0


def cmd_modularity(args):
    import network_thermodynamics as nt
    counts, eps, labels, degrees, n_edges, energy, edges, attempts = _sample_for_graph_command(args)
    q = nt.modularity_from_edges(int(counts.sum()), edges, labels)
    payload = {
        "N": int(counts.sum()), "edges": n_edges, "beta": args.beta,
        "Q_species_partition": q,
        "Q_meanfield": nt.expected_species_modularity(counts, eps, args.beta),
    }
    _emit(payload, args.json)
    return 0


def cmd_draw(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    import network_thermodynamics as nt
    counts, eps, labels, degrees, n_edges, energy, edges, attempts = _sample_for_graph_command(args)
    n = len(labels)
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges.tolist())
    pos = nx.spring_layout(graph, seed=args.seed, k=1.5 / math.sqrt(max(n, 1)),
                           iterations=250)
    fig, ax = plt.subplots(figsize=(args.width, args.width))
    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color="#777777", width=0.5,
                           alpha=0.25 if n_edges > 100 else 0.45)
    colors = plt.cm.tab10(np.asarray(labels) % 10)
    nx.draw_networkx_nodes(graph, pos, ax=ax, node_color=colors,
                           node_size=25 + 5 * degrees, edgecolors="white",
                           linewidths=0.4)
    ax.set_title(f"$N={n}$, $L={n_edges}$, $\\beta={args.beta}$", fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print("wrote", args.out)
    return 0


def cmd_figures(args):
    import run_extensions
    import run_simulations
    run_simulations.main()
    run_extensions.main()
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description="Stat-mech and thermodynamic tools for multi-species random networks",
        epilog="Examples: python3 thermo_cli.py theory --composition 3000 3000 "
               "--eps 5 7 6 --beta 1.25; python3 thermo_cli.py spectral "
               "--composition 100 100 --eps 5 7 6 --beta 0.4",
    )
    parser.add_argument("--version", action="version", version="network-thermodynamics 0.2")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("theory", help="exact canonical thermodynamics and chemical potentials")
    add_model_args(p, [3000, 3000], [5, 7, 6]); p.set_defaults(func=cmd_theory)

    p = sub.add_parser("degree", help="exact species-resolved degree distributions")
    add_model_args(p, [3000, 3000], [5, 7, 6])
    p.add_argument("--kmax", type=int, default=20)
    p.add_argument("--csv", help="optional CSV output file")
    p.set_defaults(func=cmd_degree)

    p = sub.add_parser("simulate", help="sample canonical graphs and report ensemble statistics")
    add_model_args(p, [3000, 3000], [5, 7, 6])
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--edges-out", help="write the first sampled edge list to CSV")
    p.add_argument("--labels-out", help="write the first sampled species labels to a file")
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("entropy", help="Monte Carlo thermodynamic integration for S(beta)")
    add_model_args(p, [3000, 3000], [5, 7, 6])
    p.add_argument("--beta-max", type=float, default=2.0)
    p.add_argument("--grid-points", type=int, default=3201)
    p.add_argument("--reps", type=int, default=200)
    p.add_argument("--target-beta", nargs="+", type=float)
    p.set_defaults(func=cmd_entropy)

    p = sub.add_parser("percolation", help="multi-type branching eigenvalue and giant fraction")
    add_model_args(p, [3000, 3000], [5, 7, 6])
    p.add_argument("--reps", type=int, default=0, help="optional MC giant-component runs")
    p.set_defaults(func=cmd_percolation)

    p = sub.add_parser("spectral", help="normalized-Laplacian spectral thermodynamics (Ye et al.)")
    add_model_args(p, [100, 100], [5, 7, 6])
    p.add_argument("--beta-spectral", nargs="+", type=float, default=[0.01, 0.1, 0.4])
    p.add_argument("--max-nodes", type=int, default=500)
    p.set_defaults(func=cmd_spectral)

    p = sub.add_parser("centrality", help="Ruelle-Bowen entropy rank and free-energy rank")
    add_model_args(p, [100, 100], [5, 7, 6])
    p.add_argument("--nonedge-weight", type=float, default=0.01)
    p.add_argument("--max-nodes", type=int, default=500)
    p.set_defaults(func=cmd_centrality)

    p = sub.add_parser("modularity", help="modularity of the true species partition")
    add_model_args(p, [100, 100], [5, 7, 6])
    p.add_argument("--max-nodes", type=int, default=500)
    p.set_defaults(func=cmd_modularity)

    p = sub.add_parser("draw", help="draw a sampled example network")
    add_model_args(p, [40, 40], [5, 7, 6])
    p.add_argument("--out", default="network.png")
    p.add_argument("--width", type=float, default=6.0)
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--max-nodes", type=int, default=300)
    p.set_defaults(func=cmd_draw)

    p = sub.add_parser("figures", help="regenerate the core simulation and extension outputs (full pipeline: reproduce_all.sh)")
    p.set_defaults(func=cmd_figures)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
