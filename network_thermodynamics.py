"""Analytic and Monte Carlo tools for the multi-species random-graph model.

The module uses k_B = 1.  Species counts are fixed and the species labels
are quenched.  An edge between species a and b has energy ``eps[a, b]``.
All sums over species pairs are restricted to a <= b, so an undirected edge
is counted exactly once.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.linalg import eig
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit
from scipy.stats import binom, hypergeom


def _pair(a: int, b: int) -> Tuple[int, int]:
    return (a, b) if a <= b else (b, a)


def pair_block_sizes(species_counts: Sequence[int]) -> Dict[Tuple[int, int], int]:
    """Numbers of allowed vertex pairs in each species block."""
    n = np.asarray(species_counts, dtype=np.int64)
    sizes: Dict[Tuple[int, int], int] = {}
    for a in range(len(n)):
        sizes[(a, a)] = int(n[a] * (n[a] - 1) // 2)
        for b in range(a + 1, len(n)):
            sizes[(a, b)] = int(n[a] * n[b])
    return sizes


def log_one_plus_exp(x: float) -> float:
    """Numerically stable log(1 + exp(x))."""
    return float(np.logaddexp(0.0, x))


def canonical_parameters(species_counts: Sequence[int], eps: np.ndarray, beta: float):
    """Return exact finite-N canonical averages and thermodynamic potentials.

    The Hamiltonian is U = sum_{a<=b} eps[a,b] L_ab in the Boltzmann
    weight exp(-beta U).  Positive beta therefore favors low energy.
    """
    # Float counts are allowed here so that the thermodynamic derivative
    # with respect to N_a can be checked by finite differences.
    n = np.asarray(species_counts, dtype=float)
    eps = np.asarray(eps, dtype=float)
    assert eps.shape == (len(n), len(n))
    assert np.allclose(eps, eps.T)
    assert beta == beta and math.isfinite(beta)

    log_z = 0.0
    energy = 0.0
    entropy = 0.0
    var_energy = 0.0
    probabilities: Dict[Tuple[int, int], float] = {}
    ells: Dict[Tuple[int, int], float] = {}

    for a in range(len(n)):
        for b in range(a, len(n)):
            m = n[a] * (n[a] - 1) / 2.0 if a == b else n[a] * n[b]
            x = beta * float(eps[a, b])
            ell = log_one_plus_exp(-x)
            p = float(expit(-x))
            log_z += m * ell
            energy += m * float(eps[a, b]) * p
            var_energy += m * float(eps[a, b]) ** 2 * p * (1.0 - p)
            entropy += m * _bernoulli_entropy(p)
            probabilities[(a, b)] = p
            ells[(a, b)] = ell

    return {
        "Phi": -log_z,
        "logZ": log_z,
        "F": -log_z / beta if beta != 0 else float("nan"),
        "U": energy,
        "S": entropy,
        "VarU": var_energy,
        "p": probabilities,
        "ell": ells,
    }


def _bernoulli_entropy(p: float) -> float:
    p = float(p)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log(p) - (1.0 - p) * math.log1p(-p)


def canonical_degrees(species_counts: Sequence[int], eps: np.ndarray, beta: float):
    """Exact per-species degree means, variances, and probability generators.

    For a node of species a, its degree is a sum of independent binomial
    variables.  The returned generating functions are evaluated lazily by
    ``degree_pmf``.
    """
    n = np.asarray(species_counts, dtype=np.int64)
    eps = np.asarray(eps, dtype=float)
    probs = canonical_parameters(n, eps, beta)["p"]
    means, variances, terms = [], [], []
    for a in range(len(n)):
        local = []
        mean = 0.0
        var = 0.0
        for b in range(len(n)):
            count = int(n[b] - (1 if b == a else 0))
            p = probs[_pair(a, b)]
            if count:
                local.append((count, p))
                mean += count * p
                var += count * p * (1.0 - p)
        means.append(mean)
        variances.append(var)
        terms.append(local)
    return np.asarray(means), np.asarray(variances), terms


def degree_pmf(species_counts: Sequence[int], eps: np.ndarray, beta: float,
               a: int, kmax: int | None = None) -> np.ndarray:
    """Exact canonical degree pmf for a node of species ``a``."""
    n = np.asarray(species_counts, dtype=np.int64)
    probs = canonical_parameters(n, eps, beta)["p"]
    terms: List[Tuple[int, float]] = []
    mean = 0.0
    var = 0.0
    for b in range(len(n)):
        count = int(n[b] - (1 if b == a else 0))
        if count:
            p = probs[_pair(a, b)]
            terms.append((count, p))
            mean += count * p
            var += count * p * (1.0 - p)
    if kmax is None:
        kmax = int(math.ceil(mean + 12.0 * math.sqrt(max(var, 1.0)) + 10))
    pmf = np.zeros(kmax + 1, dtype=float)
    pmf[0] = 1.0
    for count, p in terms:
        ks = np.arange(kmax + 1)
        part = binom.pmf(ks, count, p)
        new = np.convolve(pmf, part)[: kmax + 1]
        pmf = new
    return pmf


def fixed_L_degree_pmf(n_nodes: int, n_edges: int, kmax: int | None = None) -> np.ndarray:
    """Exact degree distribution of one labeled node in uniform G(n, L).

    It is Hypergeometric(population=C(n,2), successes=n-1, draws=L).
    """
    population = n_nodes * (n_nodes - 1) // 2
    if kmax is None:
        # The support is min(L, n-1), but the distribution is tiny beyond
        # a few standard deviations for the parameters used in this study.
        p = n_edges / population
        mean = n_edges * (n_nodes - 1) / population
        var = n_edges * (n_nodes - 1) / population * (1 - (n_nodes - 1) / population)
        var *= (population - n_edges) / (population - 1)
        kmax = int(math.ceil(mean + 12.0 * math.sqrt(max(var, 1.0)) + 10))
        kmax = min(kmax, n_nodes - 1, n_edges)
    ks = np.arange(kmax + 1)
    return hypergeom.pmf(ks, population, n_nodes - 1, n_edges)


def fixed_L_degree_moments(n_nodes: int, n_edges: int) -> Tuple[float, float]:
    population = n_nodes * (n_nodes - 1) // 2
    p = n_edges / population
    mean = n_edges * (n_nodes - 1) / population
    var = n_edges * (n_nodes - 1) / population * (1 - (n_nodes - 1) / population)
    var *= (population - n_edges) / (population - 1)
    return mean, var


def sample_fixed_L_graph(n_nodes: int, n_edges: int, species_counts: Sequence[int],
                         rng: random.Random) -> Tuple[np.ndarray, np.ndarray]:
    """Uniformly sample a simple G(n, L) graph and attach fixed species labels.

    Edge slots are selected without replacement from all C(n, 2) unordered
    pairs using the triangular-number indexing.  This is exact and uses
    O(L) memory rather than O(n^2).
    """
    population = n_nodes * (n_nodes - 1) // 2
    slots = rng.sample(range(population), n_edges)
    labels = np.repeat(np.arange(len(species_counts), dtype=np.int64), species_counts)
    degrees = np.zeros(n_nodes, dtype=np.int64)
    edges = np.empty((n_edges, 2), dtype=np.int64)
    inv_two = 0.5
    for t, idx in enumerate(slots):
        # Find i such that start_i <= idx < start_{i+1}, where
        # start_i = i(2n-i-1)/2.
        radical = math.sqrt((2 * n_nodes - 1) ** 2 - 8 * idx)
        i = int(((2 * n_nodes - 1) - radical) * inv_two)
        # Guard against floating-point rounding at a block boundary.
        if i * (2 * n_nodes - i - 1) // 2 > idx:
            i -= 1
        elif (i + 1) * (2 * n_nodes - i - 2) // 2 <= idx:
            i += 1
        start = i * (2 * n_nodes - i - 1) // 2
        j = i + 1 + (idx - start)
        edges[t] = (i, j)
        degrees[i] += 1
        degrees[j] += 1
    return labels, degrees


def _decode_upper_triangle(idx: int, n: int) -> Tuple[int, int]:
    radical = math.sqrt((2 * n - 1) ** 2 - 8 * idx)
    i = int(((2 * n - 1) - radical) * 0.5)
    if i * (2 * n - i - 1) // 2 > idx:
        i -= 1
    elif (i + 1) * (2 * n - i - 2) // 2 <= idx:
        i += 1
    start = i * (2 * n - i - 1) // 2
    return i, i + 1 + (idx - start)


def sample_canonical_graph(species_counts: Sequence[int], eps: np.ndarray,
                           beta: float, rng: np.random.Generator,
                           return_edges: bool = False):
    """Sample one graph from the independent-edge canonical ensemble.

    The number of occupied pairs in every species block is binomial.  Given
    that count, the occupied pairs are a uniformly random subset of the block.
    The resulting graph has probability proportional to exp(-beta U).
    If ``return_edges`` is true, a fifth item (an (L,2) integer edge array)
    is also returned.
    """
    n = np.asarray(species_counts, dtype=np.int64)
    eps = np.asarray(eps, dtype=float)
    probs = canonical_parameters(n, eps, beta)["p"]
    sizes = pair_block_sizes(n)
    total_nodes = int(n.sum())
    labels = np.repeat(np.arange(len(n), dtype=np.int64), n)
    degrees = np.zeros(total_nodes, dtype=np.int64)
    blocks = []
    for a in range(len(n)):
        for b in range(a, len(n)):
            m = sizes[(a, b)]
            p = probs[(a, b)]
            count = int(rng.binomial(m, p))
            if m == 0 or count == 0:
                blocks.append((a, b, np.empty(0, dtype=np.int64)))
                continue
            if a == b:
                indices = rng.choice(m, size=count, replace=False)
                pairs = np.asarray([_decode_upper_triangle(idx, int(n[a])) for idx in indices],
                                   dtype=np.int64)
                pairs += int(n[:a].sum())
            else:
                indices = rng.choice(m, size=count, replace=False)
                pairs = np.empty((count, 2), dtype=np.int64)
                pairs[:, 0] = n[:a].sum() + np.asarray(indices) // n[b]
                pairs[:, 1] = n[:b].sum() + np.asarray(indices) % n[b]
            blocks.append((a, b, pairs))
    for a, b, pairs in blocks:
        if len(pairs):
            u = pairs[:, 0]
            v = pairs[:, 1]
            np.add.at(degrees, u, 1)
            np.add.at(degrees, v, 1)
    edge_count = int(sum(len(pairs) for _, _, pairs in blocks))
    energy = float(sum(float(eps[a, b]) * len(pairs) for a, b, pairs in blocks))
    if return_edges:
        nonempty = [pairs for _, _, pairs in blocks if len(pairs)]
        edges = (np.vstack(nonempty) if nonempty
                 else np.empty((0, 2), dtype=np.int64))
        return labels, degrees, edge_count, energy, edges
    return labels, degrees, edge_count, energy


def sample_canonical_block_counts(species_counts: Sequence[int], eps: np.ndarray,
                                  beta: float, size: int,
                                  rng: np.random.Generator):
    """Monte Carlo draws of the total energy U (no explicit graph needed)."""
    n = np.asarray(species_counts, dtype=np.int64)
    eps = np.asarray(eps, dtype=float)
    probs = canonical_parameters(n, eps, beta)["p"]
    sizes = pair_block_sizes(n)
    u = np.zeros(size, dtype=float)
    for a in range(len(n)):
        for b in range(a, len(n)):
            m = sizes[(a, b)]
            if m == 0:
                continue
            u += float(eps[a, b]) * rng.binomial(m, probs[(a, b)], size=size)
    return u


def thermodynamic_mc_curve(species_counts: Sequence[int], eps: np.ndarray,
                           beta_grid: np.ndarray, n_rep: int, seed: int):
    """Estimate S(beta) and U(beta) by sampling and thermodynamic integration.

    S(0) = C(N,2) log 2 because at beta=0 every graph is equally likely.
    For each independent replicate we integrate its estimated U over beta
    with cumulative Simpson quadrature, then apply
    S = S(0) + beta U - integral_0^beta U(b) db.  This produces
    independent entropy estimates and a genuine Monte Carlo error bar.
    """
    beta_grid = np.asarray(beta_grid, dtype=float)
    if beta_grid[0] != 0.0:
        raise ValueError("The integration grid must start at beta=0.")
    rng = np.random.default_rng(seed)
    n = int(np.sum(species_counts))
    total_pairs = n * (n - 1) // 2
    s0 = total_pairs * math.log(2.0)
    u = np.vstack([
        sample_canonical_block_counts(species_counts, eps, b, n_rep, rng)
        for b in beta_grid
    ]).T
    # Shape is (n_rep, n_beta).  Integrate independently for every replicate,
    # and retain the cumulative integral up to each beta (not just 0 -> 2).
    integral = cumulative_simpson(u, x=beta_grid, axis=1, initial=0.0)
    s = s0 + beta_grid[None, :] * u - integral
    return {
        "u_mean": u.mean(axis=0),
        "u_sem": u.std(axis=0, ddof=1) / math.sqrt(n_rep),
        "s_mean": s.mean(axis=0),
        "s_sem": s.std(axis=0, ddof=1) / math.sqrt(n_rep),
        "u_samples": u,
        "s_samples": s,
    }


def metropolis_mh_sample(species_counts: Sequence[int], eps: np.ndarray,
                         beta: float, n_sweeps: int, seed: int,
                         initial=None):
    """Simple edge-toggle Metropolis-Hastings sampler (for finite-N checks).

    A sweep attempts every unordered pair once in random order.  The chain is
    useful only for small checks; the independent-edge sampler above is exact
    and much more efficient for the production histograms.
    """
    n_counts = np.asarray(species_counts, dtype=np.int64)
    n = int(n_counts.sum())
    labels = np.repeat(np.arange(len(n_counts)), n_counts)
    rng = np.random.default_rng(seed)
    adj = np.zeros((n, n), dtype=bool) if initial is None else np.array(initial, dtype=bool)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    trace = []
    for _ in range(n_sweeps):
        for t in rng.permutation(len(pairs)):
            i, j = pairs[int(t)]
            e = float(eps[labels[i], labels[j]])
            if adj[i, j]:
                # Removing an edge changes U by -e, so the acceptance
                # probability is min(1, exp(+beta e)).
                if rng.random() < math.exp(beta * e):
                    adj[i, j] = adj[j, i] = False
            else:
                # Adding an edge changes U by +e.
                if rng.random() < math.exp(-beta * e):
                    adj[i, j] = adj[j, i] = True
        trace.append(np.asarray(adj.sum(axis=1)))
    return adj, np.asarray(trace)


# ---------------------------------------------------------------------------
# Network observables inspired by the wider thermodynamic formalism
# ---------------------------------------------------------------------------


def adjacency_from_edges(n_nodes: int, edges: np.ndarray, dense: bool = True):
    """Adjacency matrix of an undirected simple graph from an edge array."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if dense:
        adj = np.zeros((n_nodes, n_nodes), dtype=float)
        if len(edges):
            adj[edges[:, 0], edges[:, 1]] = 1.0
            adj[edges[:, 1], edges[:, 0]] = 1.0
        return adj
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    data = np.ones(len(rows), dtype=float)
    return coo_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()


def largest_component_fraction(n_nodes: int, edges: np.ndarray) -> float:
    """Fraction of vertices in the largest connected component."""
    adj = adjacency_from_edges(n_nodes, edges, dense=False)
    _, labels = connected_components(adj, directed=False)
    counts = np.bincount(labels)
    return float(counts.max() / n_nodes) if n_nodes else float("nan")


def branching_matrix(species_counts: Sequence[int], eps: np.ndarray,
                     beta: float) -> np.ndarray:
    """Mean-neighbor matrix for the asymptotic sparse graph limit.

    Entry (a,b) is the expected number of species-b neighbours reached from a
    species-a vertex, ``(N_b - delta_ab) p_ab``.  Its largest eigenvalue gives
    the leading large-N branching threshold.  For a finite-N threshold that
    retains the single excluded parent, use
    ``oriented_edge_message_matrix`` below.
    """
    n = np.asarray(species_counts, dtype=np.int64)
    p = canonical_parameters(n, eps, beta)["p"]
    bmat = np.empty((len(n), len(n)), dtype=float)
    for a in range(len(n)):
        for b in range(len(n)):
            bmat[a, b] = (n[b] - (1 if a == b else 0)) * p[_pair(a, b)]
    return bmat


def oriented_edge_message_matrix(species_counts: Sequence[int], eps: np.ndarray,
                                 beta: float) -> np.ndarray:
    """Linearized finite-N edge-message operator on ordered species pairs.

    The state is an ordered pair (parent species a, child species b), and
    the matrix entry from (a,b) to (b,c) is
    ``(n_bc - delta_ac) p_bc``.  Its spectral radius is the multi-type
    percolation threshold for the finite graph.
    """
    n = np.asarray(species_counts, dtype=np.int64)
    p = canonical_parameters(n, eps, beta)["p"]
    k = len(n)
    states = [(a, b) for a in range(k) for b in range(k)]
    index = {state: i for i, state in enumerate(states)}
    mat = np.zeros((len(states), len(states)), dtype=float)
    for a, b in states:
        for c in range(k):
            count = int(n[c] - (b == c) - (a == c))
            if count:
                mat[index[(a, b)], index[(b, c)]] = (
                    count * p[_pair(b, c)]
                )
    return mat


def percolation_eigenvalue(species_counts: Sequence[int], eps: np.ndarray,
                           beta: float) -> float:
    mat = oriented_edge_message_matrix(species_counts, eps, beta)
    return float(np.max(np.real(np.linalg.eigvals(mat))))


def giant_component_theory(species_counts: Sequence[int], eps: np.ndarray,
                           beta: float, tol: float = 1e-13,
                           max_iter: int = 200000) -> np.ndarray:
    """Message-passing giant-component fractions for each species.

    Uses the finite-N edge messages q_ab, which exclude the arrival vertex
    from the neighbour count.  Returns the fraction of vertices of each
    species that belong to the giant component.  Iterating from zero selects
    the minimal fixed point (the maximal-giant-component solution); in the
    subcritical phase it converges to zero.
    """
    n = np.asarray(species_counts, dtype=np.int64)
    p = canonical_parameters(n, eps, beta)["p"]
    k = len(n)
    q = np.zeros((k, k), dtype=float)  # q[a,b]: a -> b edge message
    for _ in range(max_iter):
        new = np.zeros_like(q)
        for a in range(k):
            for b in range(k):
                logq = 0.0
                for c in range(k):
                    count = int(n[c] - (b == c) - (a == c))
                    if count:
                        prob = p[_pair(b, c)]
                        logq += count * math.log1p(-prob * (1.0 - q[b, c]))
                new[a, b] = math.exp(logq)
        if np.max(np.abs(new - q)) < tol:
            q = new
            break
        q = new
    # Root vertices have all n_ac neighbours available.
    finite = np.ones(k, dtype=float)
    for a in range(k):
        for b in range(k):
            count = int(n[b] - (a == b))
            prob = p[_pair(a, b)]
            finite[a] *= (1.0 - prob * (1.0 - q[a, b])) ** count
    return 1.0 - finite


def percolation_threshold(species_counts: Sequence[int], eps: np.ndarray,
                          beta_min: float = 0.0,
                          beta_max: float = 20.0) -> float:
    """Inverse temperature at which the branching eigenvalue reaches one."""
    f = lambda b: percolation_eigenvalue(species_counts, eps, b) - 1.0
    if f(beta_min) <= 0.0:
        raise ValueError("The network is already subcritical at beta_min.")
    if f(beta_max) >= 0.0:
        raise ValueError("No threshold found below beta_max.")
    return float(brentq(f, beta_min, beta_max))


def normalized_laplacian(adjacency: np.ndarray) -> np.ndarray:
    """Normalized graph Laplacian, with the standard convention for isolates."""
    a = np.asarray(adjacency, dtype=float)
    n = a.shape[0]
    degrees = a.sum(axis=1)
    inv_sqrt = np.zeros(n, dtype=float)
    nz = degrees > 0
    inv_sqrt[nz] = 1.0 / np.sqrt(degrees[nz])
    lap = -inv_sqrt[:, None] * a * inv_sqrt[None, :]
    lap[np.diag_indices(n)] = nz.astype(float)
    return lap


def spectral_trace_invariants(adjacency: np.ndarray):
    """Return the traces and the J,Q invariants of Ye et al. (2015)."""
    lap = normalized_laplacian(adjacency)
    n = lap.shape[0]
    tr1 = float(np.trace(lap))
    tr2 = float(np.trace(lap @ lap))
    tr3 = float(np.trace(lap @ lap @ lap))
    j_invariant = tr2 - n
    q_invariant = n + 3.0 * j_invariant - tr3
    return {
        "N": n, "tr1": tr1, "tr2": tr2, "tr3": tr3,
        "J": j_invariant, "Q": q_invariant,
    }


def spectral_thermodynamics(adjacency: np.ndarray, beta: float):
    """Spectral thermodynamics of one graph following Ye et al. (2015).

    The Hamiltonian is -L_normalized, so the partition function is
    ``tr exp(beta L_normalized)``.  The characteristic-polynomial
    approximation is ``Z ~= N - log det(I - beta L_normalized)``.
    """
    lap = normalized_laplacian(adjacency)
    n = lap.shape[0]
    eigenvalues = np.linalg.eigvalsh(lap)
    log_z = float(np.logaddexp.reduce(beta * eigenvalues))
    weights = np.exp(beta * eigenvalues - log_z)
    energy = -float(np.dot(eigenvalues, weights))
    entropy = log_z + beta * energy
    result = {
        "N": n,
        "eigenvalues": eigenvalues,
        "Z": math.exp(log_z) if log_z < 709.0 else float("inf"),
        "logZ": log_z,
        "E": energy,
        "S": entropy,
    }

    valid = bool(np.all(beta * eigenvalues < 1.0))
    if valid:
        log_r = float(np.sum(np.log1p(-beta * eigenvalues)))
        z_poly = n - log_r
        if z_poly > 0.0:
            d_z = float(np.sum(eigenvalues / (1.0 - beta * eigenvalues)))
            energy_poly = -d_z / z_poly
            result.update({
                "logR": log_r,
                "Z_poly": z_poly,
                "E_poly": energy_poly,
                "S_poly": math.log(z_poly) + beta * energy_poly,
            })
        else:
            valid = False

    tr = spectral_trace_invariants(adjacency)
    if valid:
        z3 = n + beta * tr["tr1"] + beta ** 2 * tr["tr2"] / 2.0 \
            + beta ** 3 * tr["tr3"] / 6.0
        if z3 > 0.0:
            # The derivative of the third-order expansion, divided by Z_3.
            dz3 = tr["tr1"] + beta * tr["tr2"] + beta ** 2 * tr["tr3"] / 2.0
            result.update({
                "Z_third": z3,
                "E_third": -dz3 / z3,
                "S_third": math.log(z3) - beta * dz3 / z3,
            })
    return result


def modularity(adjacency: np.ndarray, labels: Sequence[int]) -> float:
    """Newman modularity Q of a partition (Massen and Doye use E = -Q)."""
    a = np.asarray(adjacency, dtype=float)
    labels = np.asarray(labels)
    n = len(labels)
    edges = float(a.sum() / 2.0)
    degrees = a.sum(axis=1)
    if edges == 0:
        return float("nan")
    q = 0.0
    for community in np.unique(labels):
        members = labels == community
        internal = float(a[np.ix_(members, members)].sum() / 2.0)
        degree_sum = float(degrees[members].sum())
        q += internal / edges - (degree_sum / (2.0 * edges)) ** 2
    return q


def modularity_from_edges(n_nodes: int, edges: np.ndarray,
                          labels: Sequence[int]) -> float:
    """Modularity of a partition without constructing a dense adjacency."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    labels = np.asarray(labels)
    m = len(edges)
    if m == 0:
        return float("nan")
    degree_sum = np.bincount(np.concatenate([edges[:, 0], edges[:, 1]]),
                             minlength=n_nodes).astype(float)
    q = 0.0
    for community in np.unique(labels):
        members = labels == community
        internal = int(np.sum(members[edges[:, 0]] & members[edges[:, 1]]))
        community_degree = float(degree_sum[members].sum())
        q += internal / m - (community_degree / (2.0 * m)) ** 2
    return float(q)


def expected_species_modularity(species_counts: Sequence[int], eps: np.ndarray,
                                beta: float) -> float:
    """Mean-field modularity of the partition into the true species blocks."""
    n = np.asarray(species_counts, dtype=np.int64)
    p = canonical_parameters(n, eps, beta)["p"]
    m_edges = 0.0
    e = np.zeros(len(n), dtype=float)
    d = np.zeros(len(n), dtype=float)
    for a in range(len(n)):
        for b in range(a, len(n)):
            m = n[a] * (n[a] - 1) / 2.0 if a == b else n[a] * n[b]
            expected_edges = m * p[_pair(a, b)]
            m_edges += expected_edges
            if a == b:
                e[a] += expected_edges
                d[a] += 2.0 * expected_edges
            else:
                d[a] += expected_edges
                d[b] += expected_edges
    if m_edges == 0.0:
        return float("nan")
    return float(np.sum(e / m_edges - (d / (2.0 * m_edges)) ** 2))


def _leading_eigenvectors(matrix: np.ndarray):
    """Real dominant right/left eigenvectors of a nonnegative matrix."""
    values, left, right = eig(np.asarray(matrix, dtype=float),
                              left=True, right=True)
    # For a nonnegative matrix the Perron root is the eigenvalue with the
    # largest real part; for bipartite matrices this also selects the
    # positive root instead of the degenerate negative one.
    idx = int(np.argmax(np.real(values)))
    lam = float(np.real(values[idx]))
    if lam <= 0.0:
        raise ValueError("The matrix has no positive Perron eigenvalue.")
    u = np.real(left[:, idx])
    v = np.real(right[:, idx])
    if u.sum() < 0:
        u = -u
        v = -v
    u = u / u.sum()
    v = v / float(np.dot(u, v))
    return lam, u, v


def ruelle_bowen_thermodynamics(adjacency: np.ndarray,
                                nonedge_weight: float | None = None):
    """Entropy rank, free-energy rank, and Ruelle-Bowen rates.

    With ``nonedge_weight=None`` the unweighted Ruelle-Bowen walk is used
    (the entropy rank).  A finite ``nonedge_weight`` E=exp(-U0)>0 adds a
    teleportation energy to absent edges and yields the free-energy rank.
    """
    a = np.asarray(adjacency, dtype=float)
    n = a.shape[0]
    if nonedge_weight is None:
        bmat = a.copy()
    else:
        e = float(nonedge_weight)
        if not (0.0 < e <= 1.0):
            raise ValueError("nonedge_weight must lie in (0,1].")
        bmat = (1.0 - e) * a + e * np.ones((n, n), dtype=float)
    lam, u, v = _leading_eigenvectors(bmat)
    pi = u * v
    transition = bmat * v[None, :] / (lam * v[:, None])
    entropy_rate = -float(np.sum(pi[:, None] * transition *
                                 np.log(np.clip(transition, 1e-300, None))))
    edge_mask = a > 0
    if nonedge_weight is None:
        mean_energy = 0.0
    else:
        energy_matrix = np.zeros_like(a)
        # U_ij = -U0 < 0 for an absent edge, so exp(U_ij)=E.
        energy_matrix[~edge_mask] = math.log(float(nonedge_weight))
        mean_energy = float(np.sum(pi[:, None] * transition * energy_matrix))
    return {
        "lambda": lam,
        "log_lambda": math.log(lam),
        "u": u,
        "v": v,
        "stationary": pi,
        "entropy_rate": entropy_rate,
        "mean_telescoping_energy": mean_energy,
        "free_energy_rate": math.log(lam),
    }


def simple_random_walk_entropy_rate(adjacency: np.ndarray) -> float:
    """Entropy rate of the ordinary degree-proportional random walk."""
    a = np.asarray(adjacency, dtype=float)
    degrees = a.sum(axis=1)
    total = degrees.sum()
    rate = 0.0
    for i in range(len(degrees)):
        if degrees[i] == 0:
            continue
        neighbors = a[i] > 0
        probs = a[i, neighbors] / degrees[i]
        rate += (degrees[i] / total) * (-np.sum(probs * np.log(probs)))
    return float(rate)


def all_bipartition_modularities(adjacency: np.ndarray) -> np.ndarray:
    """All distinct two-community modularities for a small graph.

    Vertex 0 is fixed in community 0, so complement partitions are counted
    once.  Complexity is O(2^(N-1)), intended for N <= 18.
    """
    a = np.asarray(adjacency, dtype=float)
    n = a.shape[0]
    if n > 20:
        raise ValueError("Exhaustive bipartitions are intended for N <= 20.")
    values = []
    for bits in range(1, 1 << (n - 1)):
        labels = np.zeros(n, dtype=int)
        labels[1:] = [(bits >> (i - 1)) & 1 for i in range(1, n)]
        values.append(modularity(a, labels))
    return np.asarray(values, dtype=float)


def bipartition_thermodynamics(adjacency: np.ndarray,
                               temperatures: Sequence[float]):
    """Exact canonical ensemble of two-community partitions.

    This is a small-N illustration of the partition thermodynamics of
    Massen and Doye (2006).  The Boltzmann weight is exp(Q/T) and
    C = -d<Q>/dT = Var(Q)/T^2.
    """
    qs = all_bipartition_modularities(adjacency)
    temperatures = np.asarray(temperatures, dtype=float)
    mean_q = np.empty(len(temperatures))
    heat_capacity = np.empty(len(temperatures))
    for i, temperature in enumerate(temperatures):
        logw = qs / temperature
        logw -= logw.max()
        w = np.exp(logw)
        z = w.sum()
        mean = float(np.dot(w, qs) / z)
        var = float(np.dot(w, (qs - mean) ** 2) / z)
        mean_q[i] = mean
        heat_capacity[i] = var / temperature ** 2
    return {"Q": qs, "T": temperatures, "mean_Q": mean_q,
            "heat_capacity": heat_capacity}
