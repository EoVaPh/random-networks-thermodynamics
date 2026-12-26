# Thermodynamics of random networks at finite size

Reproducibility package for the manuscript

**Egor O. Vasilenko**,  
*Thermodynamics of random networks of finite size as multicomponent
gases: chemical potentials and degree distributions* (2026)

The repository contains the manuscript source, the Python module and command
line tool, every simulation and analysis script, the numerical outputs, all
publication figures, the finite-size checks, and the verification notes.

## What is here

| Path | Contents |
|---|---|
| `main.pdf`, `main.tex`, `references.bib` | The 22-page manuscript (15 figures), LaTeX source and bibliography |
| `negative_energy_comparison.pdf/.tex` | 17-page side-by-side positive/negative comparison report |
| `network_thermodynamics.py` | Analytic finite-\(N\) theory, exact samplers, spectral, modularity and percolation helpers |
| `thermo_cli.py`, `network-thermo` | Command line interface and its executable launcher |
| `run_*.py`, `negative_energy_plots.py` | Generators for the main article and comparison figures |
| `negative_energy_scripts/` | Generators for the weak negative-energy counterpart |
| `figures/`, `figures_negative/` | Publication figures as PDF and PNG |
| `data/`, `data_negative/` | Machine-readable curves, summaries, parameters and diagnostics |
| `tests/` | Eleven finite-\(N\), formalism and CLI checks (no pytest required) |
| `reproduce_all.sh` | One-command regeneration of data, figures, tests and both PDFs |
| `docs/` | Figure inventory, style notes, equation-usage audit, and the chronological review audits |

## Requirements

The code was developed with Python 3.9 and

```text
numpy==1.26.3
scipy==1.13.1
matplotlib==3.7.3
networkx==3.2.1
```

Install the runtime dependencies with

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

For an editable installation with the console entry point (optional):

```bash
python3 -m pip install -e .
network-thermo --help
```

The source-tree launcher `./network-thermo` also works without installation.
A complete rebuild of the PDFs also needs a TeX distribution with `latexmk`,
`pdflatex` and `bibtex`.

## Quick checks and CLI

```bash
python3 tests/run_checks.py      # 11 checks
./network-thermo --help
./network-thermo theory --composition 3000 3000 --eps 5 7 6 --beta 1.25
./network-thermo degree --composition 3000 3000 --eps 5 7 6 --beta 1.25 --kmax 20
./network-thermo simulate --composition 100 100 --beta 0.5 --reps 100
./network-thermo percolation --composition 3000 3000 --beta 1.25 --reps 20
./network-thermo entropy --composition 3000 3000 --beta-max 2 --reps 200
./network-thermo spectral --composition 100 100 --beta 0.4 --beta-spectral 0.1 0.4
./network-thermo centrality --composition 100 100 --beta 0.4 --nonedge-weight 0.01
./network-thermo modularity --composition 100 100 --beta 1.25
```

`--composition` gives the species populations. `--eps` gives the upper
triangular interaction entries in the order
\((0,0),(0,1),\ldots,(0,K-1),(1,1),\ldots,(K-1,K-1)\).

## Reproducing every output

From this directory:

```bash
bash reproduce_all.sh
```

The script runs the tests, then the main and negative-energy generators in
order, copies the sign-independent figures into the comparison set, and
compiles both documents with `latexmk`. It rewrites `data/`, `data_negative/`,
`figures/` and `figures_negative/` deterministically. A full run is intended
for a workstation and takes several minutes because it includes the
\(N=6000\) Monte Carlo, spectral and walk ensembles and the dense modularity
sampling.

To rebuild only the documents:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error negative_energy_comparison.tex
```

## Model and data conventions

The main positive matrix is \((5,7,6)\). The negative comparison uses
\((-0.1,-0.3,-0.2)\) at the same populations, at positive temperature. All
reported simulations use the finite-\(N\) canonical or fixed-edge ensembles
defined in the manuscript. Population counts, temperatures, graph counts and
random seeds are recorded in the figure captions, the `*parameters*.json`
files and the data tables. The production seed is `20261224`.

The principal data-to-figure mapping is:

| Manuscript figure | Positive files | Negative files |
|---|---|---|
| 1. Model schematic | `figures/fig_model_schematic.*` | `figures_negative/fig_model_schematic.*` |
| 2. Chemical potentials | `figures/fig8_chemical_potentials.*` | `figures_negative/fig8_chemical_potentials.*` |
| 3. Annealed composition | `figures/fig9_annealed_composition.*` | `figures_negative/fig9_annealed_composition.*` |
| 4. Entropy and energy | `figures/fig3_entropy_energy.*` | `figures_negative/fig3_entropy_energy.*` |
| 5. Sparse Poisson limit | `figures/fig11_sparse_poisson.*` | `figures_negative/fig11_sparse_poisson.*` |
| 6. Degree-law comparison | `figures/fig10_ensemble_degree_laws.*` | same figure (sign-independent) |
| 7. Modularity | `figures/fig6_community_modularity.*` | `figures_negative/fig6_community_modularity.*` |
| 8. Fixed-edge validation | `figures/fig1_fixed_edge_validation.*` | same figure (sign-independent) |
| 9. Degree distributions | `figures/fig2_species_degree_distributions.*` | `figures_negative/fig2_species_degree_distributions.*` |
| 10. Microstate examples | `figures/fig4_example_networks.*` | `figures_negative/fig4_example_networks.*` |
| 11. Representation map | `figures/fig_representation_map.*` | same figure (sign-independent) |
| 12. Representation probes | `figures/fig13_representation_probes.*` | `figures_negative/fig13_representation_probes.*` |
| 13. Percolation | `figures/fig7_percolation.*` | `figures_negative/fig7_percolation.*` |
| 14. Percolation snapshots | `figures/fig_percolation_snapshots.*` | `figures_negative/fig_percolation_snapshots.*` |
| 15. Finite-size scaling | `figures/fig12_finite_size_scaling.*` | `figures_negative/fig12_finite_size_scaling.*` |

`data_negative/manifest.csv` and `data_negative/key_comparison.csv` give the
cross-comparison values. `data_negative/negative_parameters.json` records the
negative interaction matrix and the fact that all its temperatures are
positive.

## Reproducibility details

- All stochastic simulations use NumPy `default_rng` with explicit seeds.
- The small modularity graph in Fig. 7 uses seed 8109. It was deliberately
  selected because its species partition is the global modularity maximum;
  that sharp heat-capacity peak is illustrative, not a typical draw. Its exact
  edges, labels and selection criterion are in
  `data/community_small_graph*.json/.csv` and the sign-reversed counterpart.
- The annealed minimizations include the boundary compositions \(x=0\) and
  \(x=1\). The global positive-energy minimum at \(\beta=1.25\) is the pure
  \(A\) boundary \(x_*=1\).
- The finite-\(N\) branching giant-component result is the standard tree-like
  message-passing approximation; short loops are omitted. It is compared with
  direct sampling in the manuscript.

The verification audits in `docs/audits/` are chronological working records;
where an early note differs from the final manuscript, the final text and
`REVIEW_AUDIT_40.md` take precedence.

## Citation

Please cite the manuscript above and the public repository:

<https://github.com/EoVaPh/random-networks-thermodynamics>

A machine-readable `CITATION.cff` is included.
