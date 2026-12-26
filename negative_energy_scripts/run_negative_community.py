import sys,json,math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import matplotlib.pyplot as plt
import network_thermodynamics as nt
from run_simulations import COMPOSITIONS,COMP_LABELS,SEED,DATA,FIG,setup_style,write_csv
import run_extensions as re
EN=np.array([[-0.1,-0.3],[-0.3,-0.2]])
NEG_FIG=FIG.parent/'figures_negative'; NEG_DATA=DATA.parent/'data_negative'
setup_style()

def q_from_counts(l_aa,l_ab,l_bb):
    m=l_aa+l_ab+l_bb
    da=2*l_aa+l_ab; db=2*l_bb+l_ab
    return l_aa/m+l_bb/m-(da/(2*m))**2-(db/(2*m))**2

def community():
    nrep=60;bg=np.array([1.,1.1,1.2,1.25,1.3,1.4,1.5,1.65,1.8,2.])
    rows=[]
    for ic,counts in enumerate(COMPOSITIONS):
        # pair block sizes and probabilities
        c=np.array(counts); pa=nt.canonical_parameters(counts,EN,1.0)['p']
        maa=c[0]*(c[0]-1)//2; mbb=c[1]*(c[1]-1)//2; mab=c[0]*c[1]
        for b in bg:
            p=nt.canonical_parameters(counts,EN,float(b))['p'];q=[]
            rng=np.random.default_rng(SEED+7000+1000*ic+int(1000*b))
            for rep in range(nrep):
                laa=rng.binomial(maa,p[(0,0)]);lbb=rng.binomial(mbb,p[(1,1)]);lab=rng.binomial(mab,p[(0,1)])
                q.append(q_from_counts(laa,lab,lbb))
            q=np.array(q);rows.append({'composition':COMP_LABELS[ic],'beta':float(b),'Q_mc':float(q.mean()),'Q_sem':float(q.std(ddof=1)/math.sqrt(nrep)),'Q_meanfield':nt.expected_species_modularity(counts,EN,float(b))})
    write_csv(NEG_DATA/'community_modularity_summary.csv',list(rows[0]),rows)
    # Keep the sign-reversed small toy matrix from the earlier comparison.
    eps_small=np.array([[0.,-2.],[-2.,-.2]]); rng=np.random.default_rng(8109)
    labels,deg,ne,_,edges=nt.sample_canonical_graph([8,8],eps_small,1.5,rng,return_edges=True)
    adj=nt.adjacency_from_edges(16,edges);qin=nt.modularity(adj,labels);Ts=np.geomspace(.004,.35,140)
    th=nt.bipartition_thermodynamics(adj,Ts);cr=[{'T':float(T),'mean_Q':float(m),'heat_capacity':float(cv)} for T,m,cv in zip(th['T'],th['mean_Q'],th['heat_capacity'])]
    write_csv(NEG_DATA/'community_bipartition_curve.csv',list(cr[0]),cr);pk=int(np.argmax(th['heat_capacity']))
    summ={'small_N':16,'small_edges':int(ne),'small_Q_species':float(qin),'small_Q_max':float(th['Q'].max()),'small_T_peak':float(th['T'][pk]),'small_C_peak':float(th['heat_capacity'][pk])}
    summ['small_seed']=8109;summ['small_selected_for_global_modularity_maximum']=True
    with (NEG_DATA/'community_summary.json').open('w') as f:json.dump(summ,f,indent=2)
    import csv
    with (NEG_DATA/'community_small_graph_edges.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['i','j']);w.writerows(sorted(tuple(sorted(e)) for e in edges))
    with (NEG_DATA/'community_small_graph.json').open('w') as f:
        json.dump({'N':16,'N_A':8,'N_B':8,'eps_AA':float(eps_small[0,0]),'eps_AB':float(eps_small[0,1]),'eps_BB':float(eps_small[1,1]),'beta':1.5,'seed':8109,'labels':[int(x) for x in labels],'edges':[list(map(int,e)) for e in edges],'selection':'species partition is a global modularity maximum (nonselected typical draws may have a different heat-capacity peak)'},f,indent=2)
    fig,axes=plt.subplots(1,3,figsize=(7.45,2.65));ax=axes[0]
    for ic,label in enumerate(COMP_LABELS):
        rr=[r for r in rows if r['composition']==label]
        ax.plot([r['beta'] for r in rr],[r['Q_meanfield'] for r in rr],color=re.COMP_COLORS[ic],lw=1.2,label=label)
        ax.errorbar([r['beta'] for r in rr],[r['Q_mc'] for r in rr],yerr=1.96*np.array([r['Q_sem'] for r in rr]),fmt='o',ms=3.1,color=re.COMP_COLORS[ic],ecolor=re.COMP_COLORS[ic],elinewidth=.7,capsize=1.)
    ax.set_xlabel(r'Graph inverse temperature $\beta$');ax.set_ylabel(r'Modularity $Q_{\rm species}$');ax.set_title('(a) Species partition');ax.grid(alpha=.15,linewidth=.5);ax.legend(frameon=False,fontsize=9.4)
    ax=axes[1];ax.plot(th['T'],th['mean_Q'],color='black',lw=1.25);ax.axvline(summ['small_T_peak'],color='#d73027',ls=':',lw=.9);ax.set_xscale('log');ax.set_xlabel(r'Partition temperature $T$');ax.set_ylabel(r'Mean modularity $\langle Q\rangle$');ax.set_title('(b) Ensemble of two communities');ax.grid(alpha=.15,linewidth=.5)
    ax=axes[2];ax.plot(th['T'],th['heat_capacity'],color='black',lw=1.25);ax.axvline(summ['small_T_peak'],color='#d73027',ls=':',lw=.9);ax.set_xscale('log');ax.set_xlabel(r'Partition temperature $T$');ax.set_ylabel(r'$C=-\partial\langle Q\rangle/\partial T$');ax.set_title('(c) Peak of the heat capacity');ax.grid(alpha=.15,linewidth=.5)
    fig.tight_layout();fig.savefig(NEG_FIG/'fig6_community_modularity.pdf');fig.savefig(NEG_FIG/'fig6_community_modularity.png',dpi=300);plt.close(fig)
    print('community2 summarized',summ)
if __name__=='__main__':community()
