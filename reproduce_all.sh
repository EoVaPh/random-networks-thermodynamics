#!/usr/bin/env bash
# Reproduce the numerical outputs, figures and both compiled PDFs.
set -euo pipefail
cd "$(dirname "$0")"

python3 tests/run_checks.py

# Main positive-energy article figures and data.
python3 run_simulations.py
python3 run_extensions.py
python3 run_highlight_figures.py
python3 run_representation_probes.py
python3 run_percolation_snapshots.py
python3 run_model_figures.py

# Negative-energy comparison.
python3 negative_energy_scripts/run_negative_light.py
python3 negative_energy_scripts/repair_negative_highlight_plots.py
python3 negative_energy_scripts/run_negative_thermo.py
python3 negative_energy_scripts/negative_energy_plots.py
python3 negative_energy_scripts/run_negative_community.py
python3 negative_energy_scripts/run_negative_percolation.py
python3 negative_energy_scripts/run_negative_probe.py
python3 negative_energy_scripts/run_negative_snapshots.py
python3 negative_energy_scripts/run_negative_examples_model.py

# These three figures are identical for both interaction signs.
for stem in fig1_fixed_edge_validation fig10_ensemble_degree_laws fig_representation_map; do
  cp "figures/${stem}.pdf" "figures_negative/${stem}.pdf"
  cp "figures/${stem}.png" "figures_negative/${stem}.png"
done

latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error negative_energy_comparison.tex
