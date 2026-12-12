from dataset import *
from functools import lru_cache
NAMES=('train','cal','calval','policy','monitor','id','ood')
CAL_N=256; BATCH=32
def partition_new(a,b):
    if 80<=abs(a)<=89 or 80<=abs(b)<=89: return 'ood'
    h=int.from_bytes(hashlib.sha256(('scale-v1:'+str(group(a,b))).encode()).digest()[:4],'little')%100
    return 'train' if h<65 else 'cal' if h<75 else 'calval' if h<80 else 'policy' if h<85 else 'monitor' if h<90 else 'id'
@lru_cache(None)
def partitions():
    out={k:[[] for _ in TASKS] for k in NAMES}
    for a in range(-99,100):
        for b in range(-99,100):
            p=partition_new(a,b)
            for j,op in enumerate('+−'):
                c=a+b if j==0 else a-b
                t=j+2*(min(a,b,c)<0)
                out[p][t].append(encode(eq(a,b,op)))
    return {k:tuple(np.asarray(x,dtype=np.int16) for x in v) for k,v in out.items()}
def hashbytes(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def unique_pool(part,n,seed,dist='A'):
    r=np.random.default_rng(seed);o=[]
    for arr in partitions()[part]:
        assert len(arr)>=n,(part,len(arr),n)
        w=None
        if dist=='B':
            a,b=np.abs(operands(arr)).T
            w=np.where((a>=50)&(b>=50),3.,1.);w=w/w.sum()
        o.append(arr[r.choice(len(arr),n,replace=False,p=w)])
    return np.concatenate(o)
def val(part,n=192):
    return [subset(x,n,5200+j) for j,x in enumerate(partitions()[part])]
def draw_streams(n,seed,count):
    r=np.random.default_rng(seed)
    return [r.integers(i*n,(i+1)*n,size=count,dtype=np.int32) for i in range(4)]
def balanced(streams,nsteps,rng):
    assert nsteps*BATCH%4==0
    x=np.concatenate([s[:nsteps*BATCH//4] for s in streams]);return x[rng.permutation(len(x))]
