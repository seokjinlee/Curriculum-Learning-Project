from pathlib import Path
import json,itertools,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent; R=P/'results'; F=P/'figures'; F.mkdir(exist_ok=True)
labels=['N+','N−','Z+','Z−']; colors={'random':'#667085','number':'#176b87','operation':'#3b82f6','random-stage':'#aaa064','skill-it':'#0f9488','loss-only':'#9467bd','replay':'#9fc7bc','pair-it':'#df7e28','pair-replay':'#e3ba8b'}
g=json.loads((R/'graph.json').read_text())
a=np.array(g['approx']);b=np.array(g['pair']);A=np.array(g['A']);D=g['primary_cpu_seconds'];DD=D+g['diagnostic_cpu_seconds']
Pmat=np.maximum(b[:,-1].mean(0),0)/a[:,-1].mean(0).max();np.fill_diagonal(Pmat,A.diagonal())
perm=list(itertools.permutations(range(4)));N=(0,1,2,3);O=(0,2,1,3)
def forward(mat,order):
    mat=np.maximum(mat,0).copy();np.fill_diagonal(mat,0)
    return sum(mat[i,j] for k,i in enumerate(order) for j in order[k+1:])/mat.sum() if mat.sum() else np.nan
def fmt(p):return ' → '.join(labels[i] for i in p)
graphrows=[]
for t,step in enumerate(g['steps'][1:],1):
    for kind,x in [('single',a),('pair',b)]:
        m=x[:,t].mean(0);ranking=max(perm,key=lambda p:forward(m,p))
        off=~np.eye(4,dtype=bool);positive=(m>0)&off
        for s in range(3):
            keep=np.arange(3)!=s;best=max(perm,key=lambda p:forward(x[keep,t].mean(0),p));held=forward(x[s,t],best)
            graphrows.append(dict(step=step,method=kind,held_seed=g['seeds'][s],best_all=fmt(ranking),best_share=forward(m,ranking),number_share=forward(m,N),operation_share=forward(m,O),density=positive.sum()/12,reciprocal_pairs=sum(positive[i,j] and positive[j,i] for i,j in itertools.combinations(range(4),2)),nat_to_int=m[:2,2:].mean(),int_to_nat=m[2:,:2].mean(),heldout_order=fmt(best),heldout_share=held))
pd.DataFrame(graphrows).to_csv(P/'graph_hierarchy.csv',index=False)
rows=[]
for kind,x in [('single',a),('pair',b)]:
    for i,j in itertools.product(range(4),repeat=2):
        for t,step in enumerate(g['steps'][1:],1):
            v=x[:,t,i,j]
            rows.append(dict(estimator=kind,step=step,source=labels[i],target=labels[j],mean=v.mean(),sd=v.std(ddof=1),positive_seeds=int((v>0).sum())))
pd.DataFrame(rows).to_csv(P/'graph_edges.csv',index=False)

# Normalize pairwise gains by the target-only loss to check target headroom.
pure_loss=np.zeros((3,4));pure_acc=np.zeros((3,4));acc_gain=np.zeros((3,4,4));relative=np.zeros_like(acc_gain)
for si,seed in enumerate(g['seeds']):
    z={tuple(o['skills']):o for f in R.glob(f'cal_{seed}_*.json') for o in [json.loads(f.read_text())]}
    for j in range(4):pure_acc[si,j],pure_loss[si,j]=z[(j,)]['history'][-1]['metrics'][j]
    for i,j in itertools.permutations(range(4),2):
        ac,ce=z[tuple(sorted((i,j)))]['history'][-1]['metrics'][j]
        acc_gain[si,i,j]=ac-pure_acc[si,j]
        relative[si,i,j]=(pure_loss[si,j]-ce)/pure_loss[si,j]
rbest=max(perm,key=lambda p:forward(relative.mean(0),p))
(R/'graph_normalized_diagnostic.json').write_text(json.dumps(dict(pure_loss=pure_loss.tolist(),pure_acc=pure_acc.tolist(),pair_acc_gain=acc_gain.tolist(),relative_pair_ce_gain=relative.tolist(),relative_best_order=rbest,relative_best_share=forward(relative.mean(0),rbest)),indent=2))

fig,axs=plt.subplots(1,3,figsize=(11,3.35),layout='constrained')
for ax,x,title,vmax in zip(axs,[a[:,-1].mean(0),b[:,-1].mean(0),Pmat],['Single-skill CE gain','Pairwise CE gain','Pairwise sampling graph'],[5,.85,1.]):
    im=ax.imshow(x,cmap='RdBu' if x.min()<0 else 'YlGnBu',vmin=-vmax if x.min()<0 else 0,vmax=vmax)
    for i,j in itertools.product(range(4),repeat=2):
        ax.text(j,i,'—' if title=='Pairwise CE gain' and i==j else f'{x[i,j]:.2f}',ha='center',va='center',color='white' if abs(x[i,j])>vmax*.65 else 'black',fontsize=10)
    ax.set_xticks(range(4),labels);ax.set_yticks(range(4),labels);ax.set_xlabel('Evaluated skill');ax.set_ylabel('Training skill');ax.set_title(title,fontsize=12);fig.colorbar(im,ax=ax,shrink=.75)
fig.savefig(F/'graphs.png',dpi=170);plt.close(fig)
# Pairwise ranking stability over time
fig,ax=plt.subplots(figsize=(6.6,3.9),layout='constrained')
for name,p,col in [('Empirical', (1,0,2,3),'#0d9488'),('Number',N,'#176b87'),('Operation',O,'#df7e28')]:
    ax.plot(g['steps'][1:], [100*forward(b[:,t].mean(0),p) for t in range(1,4)],'o-',label=name,color=col)
ax.axhline(50,color='#aaa',ls='--',label='Mean random order');ax.set(ylabel='Forward positive edge weight (%)',xlabel='Calibration updates',xticks=g['steps'][1:],ylim=(40,100));ax.legend(frameon=False)
fig.savefig(F/'hierarchy.png',dpi=170);plt.close(fig)
# Aggregate data
runs=[];curves=[];tests=[];alloc=[]
for p in sorted(R.glob('*_audit.json')):
    d=json.loads(p.read_text());tag=p.name[:-len('_audit.json')];q=pd.read_csv(R/f'{tag}_curve.csv');z=pd.read_csv(R/f'{tag}_test.csv');H=d['steps'];method=d['method']
    k={j:d[j] for j in ('dataset','layers','pool_per_skill','seed','method')};meta={**k,'tag':tag}
    for kk,v in meta.items():q[kk]=v;z[kk]=v
    curves.append(q);tests.append(z)
    if (R/f'{tag}_alloc.csv').exists():
        u=pd.read_csv(R/f'{tag}_alloc.csv')
        for kk,v in meta.items():u[kk]=v
        alloc.append(u)
    m=q[q.step<=H].groupby('step').agg(acc=('acc','mean'),loss=('loss','mean'),cpu=('cpu','first')).reset_index()
    w=z.groupby(['step','split']).acc.mean()
    u=z[(z.split=='id')&(z.skill!=3)].groupby('step').acc.mean()
    cost=D if method=='skill-it' else DD if method=='pair-it' else 0
    row={**d,'tag':tag,'auc':100*np.trapezoid(m.acc,m.step)/H,'main_id':100*w.loc[H,'id'],'main_ood':100*w.loc[H,'ood'],'review_id':100*w.loc[H+800,'id'],'review_ood':100*w.loc[H+800,'ood'],'forgetting':100*(u.loc[H+800]-u.loc[H+1000]),'review_unaffected':100*u.loc[H+800],'challenge_unaffected':100*u.loc[H+1000],'calibration_cpu':cost,'total_main_cpu':d['main_cpu']+cost}
    for i,l in enumerate(labels):row[f'{l}_share']=d['counts'][i]/(H*32)
    for threshold in (.5,.7,.8,.9):
        cross=m[m.acc>=threshold]
        name=str(int(100*threshold));row['t'+name]=float(cross.iloc[0].step) if len(cross) else np.nan;row['cpu'+name]=float(cross.iloc[0].cpu)+cost if len(cross) else np.nan
        row['deploy_cpu'+name]=float(cross.iloc[0].cpu) if len(cross) else np.nan
    runs.append(row)
df=pd.DataFrame(runs)
if len(df)==0:sys.exit()
c=pd.concat(curves,ignore_index=True);t=pd.concat(tests,ignore_index=True)
df.to_csv(P/'run_summary.csv',index=False);c.to_csv(P/'learning_curves.csv',index=False);t.to_csv(P/'test_results.csv',index=False)
if alloc:pd.concat(alloc,ignore_index=True).to_csv(P/'allocations.csv',index=False)
cfg=['dataset','layers','pool_per_skill'];match=cfg+['seed']
metrics=['auc','main_id','main_ood','review_id','review_ood','forgetting','main_cpu','total_main_cpu','distinct','N+_share','N−_share','Z+_share','Z−_share']
summary=df.groupby(cfg+['method'])[metrics].mean().reset_index();summary.to_csv(P/'configuration_summary.csv',index=False)
# Paired comparisons: improvement positive except forgetting and CPU where lower is better
comparisons=[]
pairs=[(name,'random') for name in ('number','operation','random-stage','skill-it','loss-only','replay','pair-it','pair-replay')]+[('number','random-stage'),('operation','random-stage'),('skill-it','loss-only'),('pair-it','loss-only'),('pair-it','skill-it'),('skill-it','replay'),('pair-it','pair-replay'),('replay','random'),('pair-replay','random')]
low={'forgetting','main_cpu','total_main_cpu'}
for a1,b1 in pairs:
    z=df[df.method==a1].merge(df[df.method==b1],on=match,suffixes=('_a','_b'))
    for _,k in z.iterrows():
        row={j:k[j] for j in match};row.update(method=a1,control=b1)
        for j in metrics:row[j]=(k[j+'_a']-k[j+'_b'])*(-1 if j in low else 1)
        comparisons.append(row)
paired=pd.DataFrame(comparisons)
if len(paired):
    paired.to_csv(P/'paired_results.csv',index=False)
    paired.groupby(['method','control']+cfg)[metrics].agg(['mean','std','count']).to_csv(P/'paired_by_configuration.csv')
    paired.groupby(['method','control'])[metrics].agg(['mean','std','count']).to_csv(P/'paired_all.csv')
# First sampled threshold & compute budget comparisons, no extrapolation.
cm=[]
for _,r in df[df.method.isin(('skill-it','pair-it','loss-only'))].iterrows():
    matches=df[df.method=='random']
    for k in match:matches=matches[matches[k]==r[k]]
    if len(matches)!=1:continue
    base=matches.iloc[0]
    cmrow={k:r[k] for k in match};cmrow.update(method=r.method,random_main_cpu=base.main_cpu,discovery_cpu=r.calibration_cpu,adaptive_main_cpu=r.main_cpu,main_compute_difference=base.main_cpu-r.total_main_cpu)
    for include,name in [(True,'allin'),(False,'deployment')]:
        cost=r.calibration_cpu if include else 0.
        tag1=r.tag;tag0=base.tag
        x=c[(c.tag==tag1)&(c.step<=r.steps)].groupby('step').agg(acc=('acc','mean'),cpu=('cpu','first')).reset_index();y=c[(c.tag==tag0)&(c.step<=base.steps)].groupby('step').agg(acc=('acc','mean'),cpu=('cpu','first')).reset_index()
        budget=min(x.cpu.iloc[-1]+cost,y.cpu.iloc[-1])
        valid=budget>=x.cpu.iloc[0]+cost and budget>=y.cpu.iloc[0]
        cmrow[name+'_budget']=budget;cmrow[name+'_random_acc']=100*np.interp(budget,y.cpu,y.acc)
        cmrow[name+'_adaptive_acc']=100*np.interp(budget-cost,x.cpu,x.acc) if valid else np.nan
        cmrow[name+'_delta']=cmrow[name+'_adaptive_acc']-cmrow[name+'_random_acc']
        cmrow[name+'_budget_insufficient']=not valid
    for n in ('50','70','80','90'):
        cmrow['random_cpu'+n]=base['cpu'+n];cmrow['adaptive_cpu'+n]=r['cpu'+n];cmrow['adaptive_deploy_cpu'+n]=r['deploy_cpu'+n]
        cmrow['random_step'+n]=base['t'+n];cmrow['adaptive_step'+n]=r['t'+n]
        cmrow['adaptive_total_step'+n]=r['t'+n]+(g['primary_updates'] if r.method=='skill-it' else g['primary_updates']+g['diagnostic_updates'] if r.method=='pair-it' else 0)
    cm.append(cmrow)
pd.DataFrame(cm).to_csv(P/'compute_matched.csv',index=False)
# Figures use only verified complete runs, updated each analysis pass
if len(df)>0:
    fig,axs=plt.subplots(1,3,figsize=(12,3.7),sharey=True,layout='constrained')
    for ax,(d,l,n) in zip(axs,[('A',2,512),('A',2,2048),('B',2,2048)]):
        u=c[(c.dataset==d)&(c.layers==l)&(c.pool_per_skill==n)&(c.step<=({512:2400,2048:6400}[n]))]
        for method in ['random','skill-it','loss-only','replay','pair-it','pair-replay']:
            x=u[u.method==method].groupby(['seed','step']).acc.mean().groupby('step').agg(['mean','std']).reset_index()
            if x.empty:continue
            ax.plot(x.step,x['mean']*100,label=method,color=colors[method],ls='--' if 'replay' in method else '-')
        ax.set(title=f'{d} · {n} rows/skill',xlabel='Optimizer updates',ylim=(0,100));ax.grid(alpha=.13)
    axs[0].set_ylabel('Monitoring exact accuracy (%)');axs[1].legend(loc='lower right',fontsize=8,frameon=False)
    fig.savefig(F/'empirical_curves.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(12,3.7),sharey=True,layout='constrained')
    for ax,(d,l,n) in zip(axs,[('A',1,2048),('A',2,2048),('B',2,2048)]):
        u=c[(c.dataset==d)&(c.layers==l)&(c.pool_per_skill==n)&(c.step<=6400)]
        for method in ['random','number','operation','random-stage']:
            x=u[u.method==method].groupby(['seed','step']).acc.mean().groupby('step').mean()
            if x.empty:continue
            ax.plot(x.index,x*100,label=method,color=colors[method])
        ax.set(title=f'{d} · {l} block(s)',xlabel='Optimizer updates',ylim=(0,100));ax.grid(alpha=.13)
    axs[0].set_ylabel('Monitoring exact accuracy (%)');axs[2].legend(loc='lower right',fontsize=8,frameon=False)
    fig.savefig(F/'structural_curves.png',dpi=170);plt.close(fig)
    # compute efficiency scaling: curve averaged across seeds per config with discovery offset; CPU uneven -> raw trajectories faint and panel.
    fig,axs=plt.subplots(1,3,figsize=(12,3.7),sharey=True,layout='constrained')
    for ax,(d,l,n) in zip(axs,[('A',2,512),('A',2,2048),('B',2,2048)]):
        f=df[(df.dataset==d)&(df.layers==l)&(df.pool_per_skill==n)&(df.method.isin(('random','skill-it','pair-it','loss-only')))]
        for method in ('random','skill-it','pair-it','loss-only'):
            f0=f[f.method==method]
            if f0.empty:continue
            u=c[c.tag.isin(f0.tag)&(c.step<=({512:2400,2048:6400}[n]))]
            x=u.groupby(['seed','step']).agg(acc=('acc','mean'),cpu=('cpu','first')).groupby('step').mean()
            off=D if method=='skill-it' else DD if method=='pair-it' else 0
            ax.plot(x.cpu+off,x.acc*100,label=method,color=colors[method],marker='.',markersize=3)
        ax.set(title=f'{d} · {n} rows/skill',xlabel='Total CPU seconds',ylim=(0,100));ax.grid(alpha=.15)
    axs[0].set_ylabel('Monitoring exact accuracy (%)');axs[2].legend(loc='lower right',fontsize=8,frameon=False)
    fig.savefig(F/'compute_curves.png',dpi=170);plt.close(fig)
print(f'Analyzed {len(df)} runs')
