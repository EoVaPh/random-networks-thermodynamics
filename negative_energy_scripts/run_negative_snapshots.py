import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import network_thermodynamics as nt
nt.percolation_threshold=lambda *a,**k: float('nan')
import run_simulations as rs
EN=np.array([[-.1,-.3],[-.3,-.2]])
rs.EPS=EN;rs.FIG=rs.ROOT/'figures_negative';rs.DATA=rs.ROOT/'data_negative'
import run_percolation_snapshots as sn
sn.EPS=EN;sn.SNAP_BETAS=[.4,.7,.8,.9,1.0];sn.ARROW_TEXT=r'Cooling  $\longrightarrow$'
sn.setup_style();rows=sn.percolation_snapshot_figure();print(rows)
