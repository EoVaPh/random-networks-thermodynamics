from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import run_simulations as rs
rs.EPS=np.array([[-0.1,-0.3],[-0.3,-0.2]])
rs.FIG=rs.ROOT/'figures_negative';rs.DATA=rs.ROOT/'data_negative'
print('start',flush=True)
rs.setup_style();rs.thermodynamics_benchmark();print('done',flush=True)
