# Negative interaction energy run

The negative matrix is (epsilon_AA, epsilon_AB, epsilon_BB) = (-0.1, -0.3, -0.2).
All scans use positive temperature. Run these scripts from the project root.

1. `run_negative_light.py` - chemical potentials, annealing and finite-size scaling.
2. `repair_negative_highlight_plots.py` - rescale those four figures.
3. `negative_energy_plots.py` - degree distributions and entropy-energy.
4. `run_negative_community.py` - species modularity from exact block counts.
5. `run_negative_percolation.py` - no-transition positive-temperature percolation plot.
6. `run_negative_probe.py` - representation probes at positive beta.
7. `run_negative_snapshots.py` - five snapshots at positive temperatures.
8. `run_negative_examples_model.py` - example networks, spectral validation and model schematic.
9. Copy the sign-independent figures `fig1_fixed_edge_validation`, `fig10_ensemble_degree_laws` and `fig_representation_map` from `figures/` to `figures_negative/`.

Final outputs: `figures_negative/`, `data_negative/key_comparison.csv`, and the side-by-side report `negative_energy_comparison.pdf`.
