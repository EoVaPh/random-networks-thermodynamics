import csv, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from run_simulations import (COL_A, COL_B, COMPOSITIONS, COMP_LABELS, DATA, FIG,
                             setup_style, write_csv)
NEG_FIG=FIG.parent/'figures_negative'; NEG_DATA=DATA.parent/'data_negative'
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))

def chemical():
    rows=read(NEG_DATA/'chemical_potentials_composition.csv')
    br=read(NEG_DATA/'chemical_potentials_temperature.csv')
    fig,axes=plt.subplots(1,3,figsize=(7.45,2.7));ax=axes[0]
    x=np.array([float(r['x']) for r in rows])
    ax.plot(x,[float(r['mu_A']) for r in rows],color=COL_A,label='Species $A$')
    ax.plot(x,[float(r['mu_B']) for r in rows],color=COL_B,label='Species $B$')
    for counts in COMPOSITIONS: ax.axvline(counts[0]/sum(counts),color='0.55',lw=.6,ls=':')
    ax.axhline(0.,color='k',lw=.5);ax.set_xlabel('Composition $x=N_A/N$')
    ax.set_ylabel('Chemical potential $\\mu_a$')
    ax.set_title('(a) $N=6000$, $\\beta=1.25$',loc='left')
    ax.legend(frameon=False,loc='upper right',fontsize=10.2)
    ax=axes[1]; b=np.array([float(r['beta']) for r in br]); ma=np.array([float(r['mu_A_over_N']) for r in br]); mb=np.array([float(r['mu_B_over_N']) for r in br])
    for mask,style in ((b<0,'--'),(b>0,'-')):
        ax.plot(b[mask],ma[mask],color=COL_A,ls=style);ax.plot(b[mask],mb[mask],color=COL_B,ls=style)
    ax.axhline(0.,color='k',lw=.5);ax.axvline(0.,color='k',lw=.5)
    ax.set_yscale('symlog',linthresh=1e-4,linscale=.8);ax.set_xlim(0.0,1.55)
    ax.set_xlabel('Inverse temperature $\\beta$');ax.set_ylabel('Chemical potential $\\mu_a/N$')
    ax.set_title('(b) $N=6000$, $x=1/2$',loc='left')
    ax=axes[2]
    ax.plot(x,np.array([float(r['residual_A']) for r in rows]),color=COL_A,label='Species $A$')
    ax.plot(x,np.array([float(r['residual_B']) for r in rows]),color=COL_B,label='Species $B$')
    ax.set_xlabel('Composition $x=N_A/N$')
    ax.set_ylabel('Insertion residual $\\mu_a-\\Delta F_a$')
    ax.set_title('(c) Insertion residual',loc='left')
    ax.set_ylim(0.0, 1.25*max(float(r['residual_A']) for r in rows));ax.legend(frameon=False,loc='lower left',fontsize=10.2)
    for a_ in axes: a_.tick_params(direction='in',top=True,right=True)
    fig.tight_layout()
    fig.savefig(NEG_FIG/'fig8_chemical_potentials.pdf');fig.savefig(NEG_FIG/'fig8_chemical_potentials.png',dpi=300);plt.close(fig)

def annealed():
    curves=read(NEG_DATA/'annealed_curves.csv'); opt=read(NEG_DATA/'annealed_optima.csv')
    curve_betas=[1.25,1.5,2.0,2.5]; nodes_values=[1500,3000,6000,12000]; palette=['#1b7837','#2166ac','#b2182b','#7b3294']
    fig,axes=plt.subplots(1,2,figsize=(7.45,2.85));ax=axes[0]
    for b,c in zip(curve_betas,palette):
        q=[r for r in curves if float(r['beta'])==b];xs=np.array([float(r['x']) for r in q]);fs=np.array([float(r['F_ann_shifted_per_node']) for r in q])
        ax.plot(xs,fs,color=c,label=f'Curve $\\beta={b}$');ax.plot(xs[np.argmin(fs)],fs.min(),'o',color=c,ms=4)
    ax.set_xlim(0,1);ax.set_ylim(0,1.10*max(float(r['F_ann_shifted_per_node']) for r in curves));ax.set_xlabel('Composition $x=N_A/N$');ax.set_ylabel('$F_{\\rm ann}(x)-F_{\\rm ann}(x_*)$ per node')
    ax.set_title('(a) Annealed free energy, $N=6000$',loc='left')
    ax.legend(frameon=False,fontsize=10,loc='upper left',ncol=2,columnspacing=.8);ax.tick_params(direction='in',top=True,right=True)
    ax=axes[1]
    for n,c in zip(nodes_values,palette):
        q=[r for r in opt if int(r['N'])==n];ax.plot([float(r['beta']) for r in q],[float(r['x_star']) for r in q],color=c,label=f'$N={n}$')
    ax.set_xlabel('Inverse temperature $\\beta$');ax.set_ylabel('Minimizing fraction $x_*$');ax.set_title('(b) Annealed equilibrium composition',loc='left')
    ax.set_ylim(0.9*min(float(r['x_star']) for r in opt), 1.05*max(float(r['x_star']) for r in opt));ax.legend(frameon=False,fontsize=10,loc='upper right',ncol=2,columnspacing=.8);ax.tick_params(direction='in',top=True,right=True)
    fig.tight_layout();fig.savefig(NEG_FIG/'fig9_annealed_composition.pdf');fig.savefig(NEG_FIG/'fig9_annealed_composition.png',dpi=300);plt.close(fig)

def scaling():
    rows=read(NEG_DATA/'finite_size_scaling_extended.csv'); N=np.array([int(r['N']) for r in rows]); S=np.array([float(r['S']) for r in rows]); U=np.array([float(r['U']) for r in rows])
    s2=S/N**2; u2=-U/N**2; coef_s=np.polyfit(1/N,s2,1); coef_u=np.polyfit(1/N,u2,1)
    sl_s=np.diff(np.log(S))/np.diff(np.log(N)); sl_u=np.diff(np.log(-U))/np.diff(np.log(N))
    fig,axes=plt.subplots(1,3,figsize=(7.45,2.55)); inv=1/N; lx=np.linspace(0,float(inv.max()),100)
    panels=[(axes[0],s2,coef_s,'#7b3294','o',r'$S/N^2$',r'(a) Entropy scaling'),(axes[1],u2,coef_u,'#d97706','s',r'$-U/N^2$',r'(b) Energy magnitude scaling')]
    for ax,vals,coef,color,m,ylab,title in panels:
        ax.plot(inv,vals,m,color=color,ms=4.2,label=ylab);ax.plot(lx,np.polyval(coef,lx),'--',color=color,lw=.9)
        ax.set_xlabel(r'Inverse size $1/N$');ax.set_ylabel(ylab);ax.set_title(title,loc='left',fontsize=10.5)
        ax.text(.96,.93,f'Intercept {coef[-1]:.7f}',transform=ax.transAxes,ha='right',va='top',fontsize=9.8);ax.tick_params(direction='in',top=True,right=True)
    ax=axes[2];xm=np.sqrt(N[:-1]*N[1:]);ax.semilogx(xm,sl_s,'o-',color='#7b3294',ms=4,lw=.9,label='Entropy slope');ax.semilogx(xm,sl_u,'s--',color='#d97706',ms=4,lw=.9,label='Slope of $-U$')
    ax.axhline(2.,color='k',ls=':',lw=.8);ax.set_xlabel('$N$');ax.set_ylabel('Local log slope');ax.set_title('(c) Approach to quadratic scaling',loc='left',fontsize=10.5)
    ax.legend(frameon=False,fontsize=9.8,loc='upper right');ax.tick_params(direction='in',top=True,right=True)
    fig.tight_layout();fig.savefig(NEG_FIG/'fig12_finite_size_scaling.pdf');fig.savefig(NEG_FIG/'fig12_finite_size_scaling.png',dpi=300);plt.close(fig)
    return {'S_intercept':float(coef_s[-1]),'minus_U_intercept':float(coef_u[-1]),'S_slope':float(coef_s[0]),'minus_U_slope':float(coef_u[0]),'min_S_slope':float(sl_s.min()),'min_U_slope':float(sl_u.min())}

def sparse():
    pmf=read(DATA/'sparse_poisson_pmf.csv');tv=read(DATA/'sparse_poisson_tv.csv')
    # For negative interaction energies at beta=lnN, k is almost N-1.
    # Plot the degree deficit N-1-k, which preserves the Poisson(1) law exactly.
    out=[];Ns=[20,100,1000];ks=np.arange(10)
    for r in pmf:
        out.append({'N':int(r['N']),'degree_deficit':int(r['k']),'P_exact':float(r['P_exact']),'P_poisson_1':float(r['P_poisson_1'])})
    write_csv(NEG_DATA/'sparse_poisson_pmf.csv',list(out[0]),out)
    tout=[{'N':int(r['N']),'beta':float(r['beta']),'p':float(r['p']),'total_variation':float(r['total_variation'])} for r in tv]
    write_csv(NEG_DATA/'sparse_poisson_tv.csv',list(tout[0]),tout)
    slope=float(np.polyfit(np.log([r['N'] for r in tout]),np.log([r['total_variation'] for r in tout]),1)[0])
    fig,axes=plt.subplots(1,2,figsize=(7.45,2.85));ax=axes[0];colors=['#d97706','#2166ac','#1b7837']
    for n,c in zip(Ns,colors):
        q=[r for r in out if r['N']==n];ax.plot([r['degree_deficit'] for r in q],[r['P_exact'] for r in q],'-o',color=c,ms=3.5,lw=.9,label=f'Exact, $N={n}$')
    ax.plot(ks, [math.exp(-1)/math.factorial(k) for k in ks],'k--',lw=1.1,label='Poisson(1)')
    ax.set_yscale('log');ax.set_xlabel('Degree deficit $N-1-k$');ax.set_ylabel('$P(k)$')
    ax.set_title('(a) $\\beta=\\ln N$, $\\epsilon_{ab}=-1$',loc='left');ax.legend(frameon=False,fontsize=9.6,loc='lower left')
    ax=axes[1];Nv=np.array([r['N'] for r in tout]);tvs=np.array([r['total_variation'] for r in tout]);ax.loglog(Nv,tvs,'o',color='#b2182b',ms=4);yy=tvs[0]*(Nv/Nv[0])**(-1.);ax.loglog(Nv,yy,'--',color='.45',lw=.9,label='Guide: $\\propto N^{-1}$')
    ax.set_xlabel('$N$');ax.set_ylabel('Total variation distance');ax.set_title('(b) Approach to Poisson',loc='left');ax.text(.96,.94,f'Fit slope {slope:.2f}',transform=ax.transAxes,ha='right',va='top',fontsize=9.6);ax.legend(frameon=False,fontsize=10,loc='lower left')
    for a_ in axes:a_.tick_params(direction='in',top=True,right=True)
    fig.tight_layout();fig.savefig(NEG_FIG/'fig11_sparse_poisson.pdf');fig.savefig(NEG_FIG/'fig11_sparse_poisson.png',dpi=300);plt.close(fig)

if __name__=='__main__':
    setup_style();chemical();annealed();print(scaling());sparse();print('highlights repaired')
