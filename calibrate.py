from data_scale import *
from pathlib import Path
import argparse, itertools, json, time, os, concurrent.futures
P=Path(__file__).resolve().parent; OUT=P/'results'; OUT.mkdir(exist_ok=True)
SEEDS=(301,302,303); H=240; MARK=(0,80,160,240)
PAIRS=[(i,) for i in range(4)]+list(itertools.combinations(range(4),2))
def job(seed,skills):
    tag=f'cal_{seed}_'+''.join(map(str,skills));f=OUT/f'{tag}.json'
    if f.exists():return
    start=time.process_time()
    pool=unique_pool('cal',CAL_N,10000+seed);v=val('calval')
    streams=draw_streams(CAL_N,20000+seed,H*BATCH)
    seq=np.concatenate([streams[i][:H*BATCH//len(skills)] for i in skills]);r=np.random.default_rng(30000+seed);r.shuffle(seq)
    m=Model(seed,48,2);hist=[]
    for t in range(H+1):
        if t in MARK:hist.append(dict(step=t,metrics=[m.evaluate(x) for x in v]))
        if t<H:m.update(pool[seq[t*BATCH:(t+1)*BATCH]])
    d=dict(seed=seed,skills=skills,history=hist,steps=H,cpu_seconds=time.process_time()-start,pool_hash=hashbytes(pool))
    f.write_text(json.dumps(d));print(tag,round(d['cpu_seconds'],2),flush=True)
def main(workers=7):
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        fut=[ex.submit(job,s,p) for s in SEEDS for p in PAIRS]
        for f in concurrent.futures.as_completed(fut):f.result()
    rows=[json.loads((OUT/f'cal_{s}_{"".join(map(str,p))}.json').read_text()) for s in SEEDS for p in PAIRS]
    approx=np.zeros((len(SEEDS),len(MARK),4,4));pair=np.zeros_like(approx)
    for u,s in enumerate(SEEDS):
        z={tuple(x['skills']):x for x in rows if x['seed']==s}
        for t,k in enumerate(MARK):
            for i in range(4):
                hist=z[(i,)]['history']
                approx[u,t,i]=np.array(hist[0]['metrics'])[:,1]-np.array(hist[t]['metrics'])[:,1]
                for j in range(4):
                    if i!=j:
                        pair[u,t,i,j]=z[(j,)]['history'][t]['metrics'][j][1]-z[tuple(sorted((i,j)))]['history'][t]['metrics'][j][1]
    avg=np.maximum(approx[:,-1].mean(0),0);A=avg/avg.max()
    d=dict(seeds=SEEDS,steps=MARK,approx=approx.tolist(),pair=pair.tolist(),A=A.tolist(),primary_updates=H*len(SEEDS)*4,
           primary_cpu_seconds=sum(x['cpu_seconds'] for x in rows if len(x['skills'])==1),
           diagnostic_updates=H*len(SEEDS)*6,diagnostic_cpu_seconds=sum(x['cpu_seconds'] for x in rows if len(x['skills'])==2))
    (OUT/'graph.json').write_text(json.dumps(d,indent=2));print('GRAPH',A,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=7);main(p.parse_args().workers)
