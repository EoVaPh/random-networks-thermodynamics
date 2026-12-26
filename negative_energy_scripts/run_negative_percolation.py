import sys,json,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np, matplotlib.pyplot as plt
import network_thermodynamics as nt
from run_simulations import COMPOSITIONS,COMP_LABELS,DATA,FIG,setup_style,write_csv
from run_extensions import COMP_COLORS
EN=np.array([[-.1,-.3],[-.3,-.2]])
NEG_FIG=FIG.parent/'figures_negative';NEG_DATA=DATA.parent/'data_negative'
setup_style()
betas=np.linspace(1.2,2.0,161);bg=np.array([1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2.0])
rows=[]
for ic,counts in enumerate(COMPOSITIONS):
 for b in bg:
  gt=nt.giant_component_theory(counts,EN,float(b))
  rows.append({'composition':COMP_LABELS[ic],'beta':float(b),'giant_fraction_theory':float(np.dot(np.asarray(counts)/sum(counts),gt)),'branching_eigenvalue':nt.percolation_eigenvalue(counts,EN,float(b))})
write_csv(NEG_DATA/'percolation_summary.csv',list(rows[0]),rows)
fig,ax=plt.subplots(figsize=(5.4,3.45))
for ic,counts in enumerate(COMPOSITIONS):
 gc=[float(np.dot(np.asarray(counts)/sum(counts),nt.giant_component_theory(counts,EN,float(b),tol=1e-11,max_iter=100000))) for b in betas]
 ax.plot(betas,gc,color=COMP_COLORS[ic],lw=1.25,ls=['-','--',':'][ic],label='Theory, '+COMP_LABELS[ic])
ax.set_xlabel(r'Inverse temperature $\beta$');ax.set_ylabel('Giant fraction');ax.set_ylim(-.03,1.05);ax.set_xlim(1.15,2.05)
ax.grid(alpha=.16,linewidth=.5);ax.legend(frameon=False,loc='lower left',fontsize=9.5)
ax.text(.60,.80,r'$g=1$ for all compositions',transform=ax.transAxes,fontsize=9.2,color='0.2')
fig.savefig(NEG_FIG/'fig7_percolation.pdf');fig.savefig(NEG_FIG/'fig7_percolation.png',dpi=300);plt.close(fig)
(NEG_DATA/'percolation_thresholds.json').write_text(json.dumps({'1:1':None,'1:10':None,'1:100':None},indent=2))
print('no positive-temperature threshold', rows[0])
