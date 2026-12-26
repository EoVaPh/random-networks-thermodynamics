from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import run_simulations as rs
EN=np.array([[-0.1,-0.3],[-0.3,-0.2]])
rs.EPS=EN;rs.FIG=rs.ROOT/'figures_negative';rs.DATA=rs.ROOT/'data_negative'
import run_extensions as re
re.EPS=EN
re.setup_style()
print('examples',flush=True);re.example_network_figure()
print('spectral',flush=True);re.spectral_figure()
import run_model_figures as rm
rm.EPS=EN;rm.setup_style();print('model',flush=True);rm.model_schematic()
print('done',flush=True)
