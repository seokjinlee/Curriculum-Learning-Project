from data_scale import *
from pathlib import Path
import argparse, json, time, csv, itertools, concurrent.futures, sys
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'results'
SEEDS=(201,202,203)
STRUCT=('random','number','operation','random-stage')
EMP=('random','skill-it','loss-only','replay')
STRUCT_CONFIGS=[('A',1,2048),('A',2,2048),('B',2,2048)]
EMP_CONFIGS=[('A',2,512),('A',2,2048),('B',2,2048)]
Q=np.array([[640,0,0,0],[320,960,0,0],[320,320,1280,0],[320,320,320,1600]])*BATCH
REVIEW=800; CHALLENGE=200; ROUND=400; WINDOW=3; ETA=.5
def tag_for(c,s,method):
    d,l,n=c;return f'{d}_L{l}_n{n}_s{s}_{method}'
def rng_for(seed,n,d,offset):
    return np.random.default_rng(seed+100000*(d=='B')+1000*n+offset)
def horizon(n):return {512:2400,2048:6400}[n]
def order(method,seed,d):
    if method=='number':return (0,1,2,3)
    if method=='operation':return (0,2,1,3)
    poss=[p for p in itertools.permutations(range(4)) if p not in [(0,1,2,3),(0,2,1,3)]]
    rr=np.random.default_rng(84291).permutation(len(poss))
    return poss[rr[(d=='B')*3+SEEDS.index(seed)]]
def planned(streams,H,rng,o=None):
    if o is None:return balanced(streams,H,rng)
    q=np.zeros((4,4),int);q[:,list(o)]=Q
    assert H==6400 and np.all(q.sum(0)==H*BATCH//4)
    off=np.zeros(4,int);parts=[]
    for row in q:
        x=np.concatenate([streams[i][off[i]:off[i]+row[i]] for i in range(4)])
        off+=row;parts.append(x[rng.permutation(len(x))])
    return np.concatenate(parts)
def write_csv(f,h,rows):
    with f.open('w',newline='') as out:
        w=csv.writer(out);w.writerow(h);w.writerows(rows)
def run(c,seed,method):
    d,l,n=c;H=horizon(n);tag=tag_for(c,seed,method)
    outfile=OUT/f'{tag}_audit.json'
    if outfile.exists():return tag
    partitions() # shared data enumeration: exclude common one-off universe generation
    begin=time.process_time();wall=time.perf_counter()
    pool=unique_pool('train',n,seed+1000*n+100000*(d=='B'),d)
    # pool generation seed and per-skill sample stream are fixed across policies.
    streams=draw_streams(n,seed+20000+1000*n+100000*(d=='B'),H*BATCH)
    review=balanced(draw_streams(n,seed+30000+1000*n+100000*(d=='B'),REVIEW*BATCH),REVIEW,rng_for(seed,n,d,30002))
    challenge=draw_streams(n,seed+40000+1000*n+100000*(d=='B'),CHALLENGE*BATCH)[3]
    pval=val('policy');monitor=val('monitor');idtest=partitions()['id'];oodtest=partitions()['ood']
    m=Model(seed,48,l);init=hashbytes(np.concatenate([x.flatten() for x in m.p.values()]))
    ar=rng_for(seed,n,d,90000);o=None;A=None
    if method=='random':seq=planned(streams,H,rng_for(seed,n,d,50000))
    elif method in ('number','operation','random-stage'):
        o=order(method,seed,d);seq=planned(streams,H,rng_for(seed,n,d,50000),o)
    elif method in ('replay','pair-replay'):
        source='pair-it' if method=='pair-replay' else 'skill-it'
        seq=np.load(OUT/f'{tag_for(c,seed,source)}_sequence.npy')
        seq=seq[rng_for(seed,n,d,50004).permutation(len(seq))]
    elif method in ('skill-it','pair-it','loss-only'):
        seq=np.empty(H*BATCH,dtype=np.int32)
        g=json.loads((OUT/'graph.json').read_text())
        A=np.array(g['A']) if method!='loss-only' else np.eye(4)
        if method=='pair-it':
            P=np.maximum(np.array(g['pair'])[:,-1].mean(0),0)/np.array(g['approx'])[:,-1].mean(0).max()
            np.fill_diagonal(P,A.diagonal());A=P
    else:raise ValueError(method)
    setup=time.process_time()-begin
    update=0.;policy=0.;evalcost=0.;reviewcpu=0.;challengecpu=0.
    count=np.zeros(4,dtype=int);last=np.full(4,-1,int);curves=[];tests=[];alloc=[];history=[]
    prev=np.zeros(4);prob=softmax(ETA*A.sum(1)) if A is not None else None
    for t in range(H+REVIEW+CHALLENGE+1):
        if (t<=H and (t%ROUND==0 or (n==2048 and t in (640,1920,3840)))) or t in (H+REVIEW,H+REVIEW+CHALLENGE):
            tm=time.process_time()
            for j,a in enumerate(monitor):
                acc,loss=m.evaluate(a);curves.append([t,j,acc,loss,int(count[j]),int(last[j]),setup+update+policy,update,policy])
            evalcost+=time.process_time()-tm
        if t in (H,H+REVIEW,H+REVIEW+CHALLENGE):
            tm=time.process_time()
            for split,sets in [('id',idtest),('ood',oodtest)]:
                for j,a in enumerate(sets):
                    acc,loss=m.evaluate(a);tests.append([t,split,j,len(a),acc,loss])
            evalcost+=time.process_time()-tm
        if t==H+REVIEW+CHALLENGE:break
        if t<H and A is not None and t%ROUND==0:
            tm=time.process_time()
            loss=np.array([m.evaluate(a)[1] for a in pval]);history.append(loss)
            # Algorithm 1: observe current losses and train this round with prior distribution,
            # then apply sliding-window update for next round.
            if t>0:prob=prev.copy()
            prev=softmax(ETA*A@np.sum(history[-WINDOW:],axis=0))
            for j in range(4):alloc.append([t,j,float(prob[j]),float(loss[j]),int(count[j])])
            policy+=time.process_time()-tm
        if t<H:
            tm=time.process_time()
            if A is not None:
                take=ar.multinomial(BATCH,prob)
                batchidx=np.concatenate([streams[j][count[j]:count[j]+take[j]] for j in range(4) if take[j]])
                batchidx=batchidx[ar.permutation(BATCH)];seq[t*BATCH:(t+1)*BATCH]=batchidx
            else:batchidx=seq[t*BATCH:(t+1)*BATCH]
            ids=batchidx//n
            count+=np.bincount(ids,minlength=4);last[np.unique(ids)]=t+1
            batch=pool[batchidx];policy+=time.process_time()-tm
            tm=time.process_time();m.update(batch);update+=time.process_time()-tm
        elif t<H+REVIEW:
            tm=time.process_time();ix=review[(t-H)*BATCH:(t-H+1)*BATCH];last[np.unique(ix//n)]=t+1;m.update(pool[ix]);reviewcpu+=time.process_time()-tm
        else:
            tm=time.process_time();ix=challenge[(t-H-REVIEW)*BATCH:(t-H-REVIEW+1)*BATCH];last[3]=t+1;m.update(pool[ix]);challengecpu+=time.process_time()-tm
    assert len(seq)==H*BATCH and count.sum()==H*BATCH
    assert np.array_equal(count,np.bincount(seq//n,minlength=4))
    if method in STRUCT:assert np.all(count==H*BATCH//4)
    if method in ('skill-it','pair-it'):np.save(OUT/f'{tag}_sequence.npy',seq)
    multiset=hashbytes(np.sort(seq))
    if method in ('replay','pair-replay'):assert multiset==json.loads((OUT/f'{tag_for(c,seed,source)}_audit.json').read_text())['multiset_hash']
    write_csv(OUT/f'{tag}_curve.csv',['step','skill','acc','loss','count','last','cpu','train_cpu','policy_cpu'],curves)
    write_csv(OUT/f'{tag}_test.csv',['step','split','skill','n','acc','loss'],tests)
    if alloc:write_csv(OUT/f'{tag}_alloc.csv',['step','skill','prob','loss','count'],alloc)
    out=dict(dataset=d,layers=l,pool_per_skill=n,seed=seed,method=method,steps=H,review_steps=REVIEW,challenge_steps=CHALLENGE,
             initial_hash=init,pool_hash=hashbytes(pool),multiset_hash=multiset,order_hash=hashbytes(seq),introduction_order=o,
             review_hash=hashbytes(review),challenge_hash=hashbytes(challenge),counts=count.tolist(),distinct=int(len(np.unique(seq))),
             setup_cpu=setup,train_cpu=update,policy_cpu=policy,main_cpu=setup+update+policy,review_cpu=reviewcpu,challenge_cpu=challengecpu,
             eval_cpu=evalcost,wall_seconds=time.perf_counter()-wall)
    outfile.write_text(json.dumps(out,indent=2));print('DONE',tag,round(out['main_cpu'],2),round(out['wall_seconds'],1),flush=True)
    return tag
def main(workers,extra=False):
    partitions()
    jobs={(c,s,m) for c in STRUCT_CONFIGS for s in SEEDS for m in STRUCT} | {(c,s,m) for c in EMP_CONFIGS for s in SEEDS for m in EMP}
    if extra:jobs={(c,s,m) for c in EMP_CONFIGS for s in SEEDS for m in ('pair-it','pair-replay')}
    print('Total jobs',len(jobs),flush=True)
    # Queue adaptive graph runs first, then baseline, paired controls, random replay when dependency completes.
    base=sorted([x for x in jobs if x[2] not in ('replay','pair-replay')],key=lambda x:((0 if x[2]=='skill-it' else 1 if x[2]=='random' else 2),str(x)))
    errors=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        fs={ex.submit(run,*j):j for j in base}
        while fs:
            ready,_=concurrent.futures.wait(fs,return_when=concurrent.futures.FIRST_COMPLETED)
            for f in ready:
                j=fs.pop(f)
                try:
                    f.result()
                    if j[2] in ('skill-it','pair-it'):
                        r=(j[0],j[1],'replay' if j[2]=='skill-it' else 'pair-replay');fs[ex.submit(run,*r)]=r
                except Exception as e:
                    print('FAILED',j,repr(e),flush=True);errors.append((j,repr(e)))
    if errors:raise RuntimeError(errors)
    print('COMPLETE',len(list(OUT.glob('*_audit.json'))),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);p.add_argument('--extra',action='store_true');p.add_argument('--one',nargs=5,metavar=('DATA','LAYERS','POOL','SEED','METHOD'));a=p.parse_args()
    if a.one:
        d,l,n,s,m=a.one;run((d,int(l),int(n)),int(s),m)
    else:main(a.workers,a.extra)
