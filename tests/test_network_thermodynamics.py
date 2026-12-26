"""Brute-force finite-N tests for network_thermodynamics.py (k_B=1)."""

import itertools
import math
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import network_thermodynamics as nt


def enumerate_graphs(species_labels, eps, beta):
    n = len(species_labels)
    pairs = list(itertools.combinations(range(n), 2))
    weights = []
    for mask in range(1 << len(pairs)):
        energy = 0.0
        degrees = np.zeros(n, dtype=int)
        for t, (i, j) in enumerate(pairs):
            if mask >> t & 1:
                energy += eps[species_labels[i], species_labels[j]]
                degrees[i] += 1
                degrees[j] += 1
        weights.append((math.exp(-beta * energy), energy, degrees))
    return weights


def test_exact_partition_and_entropy():
    species = [0, 0, 1, 1, 1]
    counts = [2, 3]
    eps = np.array([[1.0, 2.5], [2.5, 0.7]])
    beta = 0.8
    states = enumerate_graphs(species, eps, beta)
    z = sum(w for w, _, _ in states)
    vals = nt.canonical_parameters(counts, eps, beta)
    assert math.isclose(vals["Phi"], -math.log(z), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(vals["S"], -sum(w / z * math.log(w / z) for w, _, _ in states),
                        rel_tol=1e-12, abs_tol=1e-12)
    mean_u = sum(w * u for w, u, _ in states) / z
    assert math.isclose(vals["U"], mean_u, rel_tol=1e-12)
    var_u = sum(w * (u - mean_u) ** 2 for w, u, _ in states) / z
    assert math.isclose(vals["VarU"], var_u, rel_tol=1e-12)
    # Phi = -log Z, so its beta derivative is <U>.
    db = 1e-6
    plus = -math.log(sum(w * math.exp(-db * u) for w, u, _ in states))
    minus = -math.log(sum(w * math.exp(db * u) for w, u, _ in states))
    assert math.isclose((plus - minus) / (2 * db), mean_u, rel_tol=1e-5)
    db2 = 1e-4
    plus2 = -math.log(sum(w * math.exp(-db2 * u) for w, u, _ in states))
    minus2 = -math.log(sum(w * math.exp(db2 * u) for w, u, _ in states))
    assert math.isclose((plus2 - 2 * vals["Phi"] + minus2) / db2 ** 2,
                        -var_u, rel_tol=1e-5)


def test_exact_degree_distribution():
    species = [0, 0, 1, 1, 1]
    counts = [2, 3]
    eps = np.array([[1.0, 2.5], [2.5, 0.7]])
    beta = 0.6
    states = enumerate_graphs(species, eps, beta)
    z = sum(w for w, _, _ in states)
    degrees = np.zeros((2, 5), dtype=float)
    for w, _, d in states:
        for i, s in enumerate(species):
            degrees[s, d[i]] += w / z
    degrees /= np.asarray(counts)[:, None]
    for a in range(2):
        pmf = nt.degree_pmf(counts, eps, beta, a, kmax=4)
        assert np.allclose(degrees[a], pmf, rtol=1e-12, atol=1e-12)
        mean, var, _ = nt.canonical_degrees(counts, eps, beta)
        got_mean = np.dot(np.arange(5), degrees[a])
        got_var = np.dot((np.arange(5) - got_mean) ** 2, degrees[a])
        assert math.isclose(mean[a], got_mean, rel_tol=1e-12)
        assert math.isclose(var[a], got_var, rel_tol=1e-12)


def test_fixed_L_hypergeometric():
    n, L = 7, 8
    pmf = nt.fixed_L_degree_pmf(n, L)
    total = 0.0
    for k, p in enumerate(pmf):
        count = (math.comb(n - 1, k) *
                 math.comb((n - 1) * (n - 2) // 2, L - k))
        total += count / math.comb(n * (n - 1) // 2, L)
        assert math.isclose(p, count / math.comb(n * (n - 1) // 2, L),
                            rel_tol=1e-12, abs_tol=1e-15)
    assert math.isclose(total, 1.0, rel_tol=1e-12)
    mean, var = nt.fixed_L_degree_moments(n, L)
    grid = np.arange(len(pmf))
    assert math.isclose(mean, np.dot(grid, pmf), rel_tol=1e-12)
    assert math.isclose(var, np.dot((grid - mean) ** 2, pmf), rel_tol=1e-12)


def test_chemical_potential_derivative():
    eps = np.array([[1.0, 2.5], [2.5, 0.7]])
    beta = 0.8
    counts = np.array([5.0, 4.0])
    delta = 1e-5

    def f(c):
        return nt.canonical_parameters(c, eps, beta)["F"]

    mu_a_derivative = (f(counts + np.array([delta, 0])) -
                       f(counts - np.array([delta, 0]))) / (2 * delta)
    mu_b_derivative = (f(counts + np.array([0, delta])) -
                       f(counts - np.array([0, delta]))) / (2 * delta)
    vals = nt.canonical_parameters(counts, eps, beta)
    ells = vals["ell"]
    mu_a = -((counts[0] - 0.5) * ells[(0, 0)] + counts[1] * ells[(0, 1)]) / beta
    mu_b = -((counts[1] - 0.5) * ells[(1, 1)] + counts[0] * ells[(0, 1)]) / beta
    assert math.isclose(mu_a, mu_a_derivative, rel_tol=2e-4)
    assert math.isclose(mu_b, mu_b_derivative, rel_tol=2e-4)


def test_discrete_insertion_potential():
    eps = np.array([[1.0, 2.5], [2.5, 0.7]])
    beta = 0.8
    counts = np.array([5, 4])
    old = nt.canonical_parameters(counts, eps, beta)["F"]
    new = nt.canonical_parameters(counts + np.array([1, 0]), eps, beta)["F"]
    ells = nt.canonical_parameters(counts, eps, beta)["ell"]
    insertion = -(counts[0] * ells[(0, 0)] + counts[1] * ells[(0, 1)]) / beta
    assert math.isclose(new - old, insertion, rel_tol=1e-12)


def test_spectral_trace_identities_complete_graph():
    n = 9
    adj = np.ones((n, n)) - np.eye(n)
    tr = nt.spectral_trace_invariants(adj)
    assert math.isclose(tr["tr1"], n, rel_tol=1e-12)
    assert math.isclose(tr["J"], n / (n - 1), rel_tol=1e-12)
    assert math.isclose(tr["Q"], 6 * math.comb(n, 3) / (n - 1) ** 3,
                        rel_tol=1e-12)
    # Complete-graph normalized Laplacian eigenvalues: 0 and n/(n-1), n-1 times.
    for beta in (0.01, 0.1, 0.4):
        val = nt.spectral_thermodynamics(adj, beta)
        expected_z = 1.0 + (n - 1) * math.exp(beta * n / (n - 1))
        assert math.isclose(val["Z"], expected_z, rel_tol=1e-11)
        assert math.isclose(val["Z_third"], val["Z"], rel_tol=2e-3)


def test_ruelle_bowen_entropy_identity():
    adj = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    unweighted = nt.ruelle_bowen_thermodynamics(adj, None)
    assert math.isclose(unweighted["entropy_rate"], math.log(unweighted["lambda"]),
                        rel_tol=1e-12)
    weighted = nt.ruelle_bowen_thermodynamics(adj, 0.2)
    assert math.isclose(weighted["entropy_rate"] +
                        weighted["mean_telescoping_energy"],
                        weighted["free_energy_rate"], rel_tol=1e-12)


def test_modularity_and_bipartition_enumeration():
    # Two triangles connected by one edge.
    adj = np.zeros((6, 6))
    for block in (range(0, 3), range(3, 6)):
        for i in block:
            for j in block:
                if i < j:
                    adj[i, j] = adj[j, i] = 1.0
    adj[2, 3] = adj[3, 2] = 1.0
    assert math.isclose(nt.modularity(adj, np.ones(6)), 0.0, abs_tol=1e-15)
    q = nt.modularity(adj, [0, 0, 0, 1, 1, 1])
    assert q > 0.0
    qs = nt.all_bipartition_modularities(adj)
    assert len(qs) == 2 ** 5 - 1
    assert math.isclose(qs.max(), q, rel_tol=1e-12)


def test_multitype_percolation_threshold():
    n = 1000
    beta = math.log(n - 3)
    lam = nt.percolation_eigenvalue([n], np.array([[1.0]]), beta)
    assert math.isclose(lam, 1.0, rel_tol=1e-12)
    assert math.isclose(nt.percolation_threshold([n], np.array([[1.0]])),
                        beta, rel_tol=1e-12)

    # Uniform sparse random graph with mean degree 2: 1-u = 1-exp(-2u).
    c = 2.0
    beta_c2 = math.log((n - 2) / c - 1.0)
    g = nt.giant_component_theory([n], np.array([[1.0]]), beta_c2)[0]
    from scipy.optimize import brentq
    p = c / (n - 2)
    q = brentq(lambda x: x - (1 - p * (1 - x)) ** (n - 2), 0.01, 0.999)
    expected = 1.0 - (1 - p * (1 - q)) ** (n - 1)
    assert math.isclose(g, expected, rel_tol=1e-10)


def test_sampled_edges_degrees_and_modularity_consistency():
    counts = [12, 9]
    eps = np.array([[1.0, 2.0], [2.0, 0.5]])
    rng = np.random.default_rng(20261224)
    labels, degrees, n_edges, energy, edges = nt.sample_canonical_graph(
        counts, eps, 0.3, rng, return_edges=True
    )
    assert len(edges) == n_edges
    assert not np.any(edges[:, 0] == edges[:, 1])
    assert np.all(edges[:, 0] < edges[:, 1])
    adj = nt.adjacency_from_edges(len(labels), edges)
    assert np.array_equal(adj, adj.T)
    assert np.allclose(adj.sum(axis=1), degrees)
    assert math.isclose(energy,
                        sum(eps[labels[i], labels[j]] for i, j in edges),
                        rel_tol=1e-12)
    assert math.isclose(nt.modularity_from_edges(len(labels), edges, labels),
                        nt.modularity(adj, labels), rel_tol=1e-12)


def test_cli_theory_json():
    root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(root / "thermo_cli.py"), "theory",
         "--composition", "20", "20", "--eps", "1", "2", "1",
         "--beta", "0.5", "--json"],
        capture_output=True, text=True, check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["N"] == 40
    assert payload["U"] > 0.0
    assert payload["mean_degree"]["0"] > 0.0
