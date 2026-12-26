from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import run_simulations as rs
EN=np.array([[-0.1,-0.3],[-0.3,-0.2]])
rs.EPS=EN
rs.FIG=rs.ROOT/'figures_negative';rs.DATA=rs.ROOT/'data_negative'
import run_highlight_figures as rh
rh.setup_style()
print('chemical',flush=True);rh.chemical_potential_figure()
print('annealed',flush=True);rh.annealed_composition_figure()
print('scaling',flush=True);rh.finite_size_scaling_figure()
print('done',flush=True)
