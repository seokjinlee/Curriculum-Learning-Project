"""Rebuild the four paper figures and paper-specific numeric summary CSVs.
Run analyze.py first. Reads only the local analysis outputs/calibration records.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT=Path(__file__).resolve().parent
F=ROOT/'figures'/'paper'; F.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1.0,'figure.dpi':180,'savefig.dpi':220})
labels={'random':'Random mix','number':'Number hierarchy','operation':'Operation hierarchy','random-stage':'Random staging','loss-only':'Loss-only','skill-it':'Single graph','pair-it':'Pair graph','replay':'Single replay','pair-replay':'Pair replay'}
styles={'random':('#202020','-'),'number':('#2166ac','-'),'operation':('#d65c4d','--'),'random-stage':('#777777',':'),'loss-only':('#43871d','-.'),'skill-it':('#2166ac','-'),'pair-it':('#b2182b','-'),'replay':('#4393c3','--'),'pair-replay':('#e78261','--')}
struct=['random','number','operation','random-stage']; empirical=['random','skill-it','pair-it','loss-only','replay','pair-replay']
curves=pd.read_csv(ROOT/'learning_curves.csv'); runs=pd.read_csv(ROOT/'run_summary.csv'); g=json.loads((ROOT/'results'/'graph.json').read_text()); norm=json.loads((ROOT/'results'/'graph_normalized_diagnostic.json').read_text())
large=runs[(runs.pool_per_skill==2048)&(runs.layers==2)&runs.method.isin(empirical)]
struct_runs=runs[(runs.pool_per_skill==2048)&runs.method.isin(struct)]

def curve_plot(name,subset,methods,cols):
    fig,ax=plt.subplots(figsize=(5.35,3.94))
    x=curves[curves.tag.isin(subset.tag)&(curves.step<=6400)]
    macro=x.groupby(['tag','method','step'],as_index=False).acc.mean()
    for m in methods:
        y=macro[macro.method==m].groupby('step').acc.mean()*100
        color,style=styles[m]; ax.plot(y.index,y,label=labels[m],color=color,ls=style,lw=1.8)
    ax.set(xlim=(0,6400),ylim=(0,100),xlabel='Optimizer updates',ylabel='Macro exact accuracy (%)');ax.grid(axis='y',alpha=.25);ax.legend(loc='lower right',frameon=False,ncol=cols,fontsize=8.6)
    fig.tight_layout();fig.savefig(F/(name+'.png'));plt.close(fig)
curve_plot('structural',struct_runs,struct,1);curve_plot('adaptive',large,empirical,2)
a=np.array(g['approx'])[:,-1].mean(0); b=np.array(g['pair'])[:,-1].mean(0); np.fill_diagonal(b,np.nan)
fig,axs=plt.subplots(2,1,figsize=(5.25,6.4)); skills=['N+','N−','Z+','Z−']
for ax,x,title in zip(axs,[a,b],['(a) Source-only loss reduction','(b) Equal-mixture advantage']):
    if ax is axs[0]: im=ax.imshow(x,cmap='RdBu',norm=TwoSlopeNorm(vmin=-5,vcenter=0,vmax=1.8))
    else: im=ax.imshow(x,cmap='Blues',vmin=0,vmax=.85)
    ax.set_xticks(range(4),skills);ax.set_yticks(range(4),skills);ax.set(xlabel='Target skill',ylabel='Source skill',title=title)
    for i in range(4):
        for j in range(4):
            v=x[i,j];s='—' if not np.isfinite(v) else f'{v:+.2f}';c='white' if np.isfinite(v) and ((ax is axs[0] and (v<-3.9 or v>1.4)) or (ax is axs[1] and v>.58)) else 'black';ax.text(j,i,s,ha='center',va='center',color=c,fontsize=9)
    for spine in ax.spines.values():spine.set_visible(False)
fig.tight_layout();fig.savefig(F/'graphs.png');plt.close(fig)
steps=[int(large[large.method==m].t80.sum()) for m in ['random','skill-it','pair-it']]; discovery=[0,g['primary_updates'],g['primary_updates']+g['diagnostic_updates']]
fig,ax=plt.subplots(figsize=(5.25,2.66)); y=np.arange(3);ax.barh(y,steps,color='#4477a3',label='Deployment');ax.barh(y,discovery,left=steps,color='#c98d4f',label='Discovery');ax.set_yticks(y,['Random','Single graph','Pair graph']);ax.invert_yaxis();ax.set_xlabel('Combined optimizer updates');ax.set_xlim(0,max(np.array(steps)+np.array(discovery))*1.08);ax.legend(loc='upper right',frameon=False,fontsize=8);fig.tight_layout();fig.savefig(F/'compute.png');plt.close(fig)
# Exact paper aggregations; all accuracy and AUC columns are already in percent units.
metrics=['auc','main_id','main_ood','review_id','review_ood','forgetting','review_unaffected','challenge_unaffected','N+_share','N−_share','Z+_share','Z−_share']
for name,subset in [('structural_pooled',struct_runs),('empirical_large_pooled',large),('configuration',runs)]:
    keys=['method'] if name!='configuration' else ['dataset','layers','pool_per_skill','method'];subset.groupby(keys)[metrics].agg(['mean','std','count']).to_csv(F/(name+'.csv'))
pd.DataFrame({'method':['random','skill-it','pair-it'],'deployment_updates':steps,'discovery_updates':discovery,'total_updates':np.array(steps)+np.array(discovery)}).to_csv(F/'threshold80.csv',index=False)
print('Paper figures and numeric aggregations generated in',F)
