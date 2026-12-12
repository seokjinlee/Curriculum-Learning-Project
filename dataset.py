from model import *
from functools import lru_cache
import hashlib
TASKS=['N-add','N-sub','Z-add','Z-sub']
REP=os.getenv('ARITH_REP','normal')
def signed(x,d=2,signs='+−'):
    digits=f'{abs(x):0{d}d}'
    return signs[int(x<0)]+(digits[::-1] if REP=='reverse' or (REP=='reverse-output' and d==3) else digits)
def eq(a,b,op,signs='+−',ans=None):
    c=(a+b if op=='+' else a-b) if ans is None else ans
    return '^'+signed(a,2,signs)+op+signed(b,2,signs)+'='+signed(c,3,signs)
def encode(s):return [VOC.index(c) for c in s]
def group(a,b):return tuple(sorted((abs(a),abs(b))))
def partition(a,b):
    h=int.from_bytes(hashlib.sha256(str(group(a,b)).encode()).digest()[:4],'little')%10
    return 0 if h<8 else 1 if h==8 else 2
@lru_cache(None)
def data(R=99):
    sets=[[[] for t in TASKS] for _ in range(3)]
    for a in range(-R,R+1):
        for b in range(-R,R+1):
            part=partition(a,b)
            for j,op in enumerate('+−'):
                c=a+b if j==0 else a-b
                t=j+2*(min(a,b,c)<0)
                s=eq(a,b,op)
                assert len(s)==LENGTH
                sets[part][t].append(encode(s))
    return tuple(tuple(np.array(t,dtype=np.int16) for t in part) for part in sets)
def sample(arr,n,rng):return arr[rng.integers(len(arr),size=n)]
def subset(arr,n,seed=1234):
    if len(arr)<=n:return arr
    return arr[np.random.default_rng(seed).choice(len(arr),n,replace=False)]
def decode(row):return ''.join(VOC[x] for x in row)
def parse_signed(s):
    return (-1 if s[0]=='−' else 1)*int(s[1:][::-1] if REP=='reverse' or (REP=='reverse-output' and len(s)==4) else s[1:])
def operands(arr):
    return np.array([(parse_signed(decode(r)[1:4]),parse_signed(decode(r)[5:8])) for r in arr])
def remap_signs(arr,signs):
    out=arr.copy()
    for pos in (1,5,9):
        out[:,pos]=np.where(arr[:,pos]==VOC.index('−'),VOC.index(signs[1]),VOC.index(signs[0]))
    return out
