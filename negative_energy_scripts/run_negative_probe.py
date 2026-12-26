import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import run_simulations as rs
EN=np.array([[-.1,-.3],[-.3,-.2]])
rs.EPS=EN;rs.FIG=rs.ROOT/'figures_negative';rs.DATA=rs.ROOT/'data_negative'
import run_representation_probes as rp
rp.EPS=EN;rp.setup_style();print('probe3 start',flush=True);rp.representation_probe_figure();print('probe3 done',flush=True)
