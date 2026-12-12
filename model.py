"""Batched implementation of Karpathy microgpt's forward architecture."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
import torch.nn.functional as F
import random, math
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
VOC='^+−=0123456789pm?C'
V=len(VOC); PREFIX=9; LENGTH=13

def softmax(x):
    e=np.exp(x-x.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)

def initial(seed,d=48,layers=2,dtype=np.float32):
    r=random.Random(seed);p={}
    def draw(key,nout,nin):
        p[key]=np.array([r.gauss(0,.08) for _ in range(nout*nin)],dtype=dtype).reshape(nout,nin)
    draw('E',V,d);draw('P',LENGTH-1,d);draw('H',V,d)
    for i in range(layers):
        for k in 'QKUO':draw(f'{i}{k}',d,d)
        draw(f'{i}A',4*d,d);draw(f'{i}B',d,4*d)
    return p

def rms(x):return x * torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)

class Model:
    def __init__(self,seed,d=48,layers=2,dtype=np.float32):
        self.d=d;self.layers=layers;self.heads=4;self.step=0
        self.weights={k:torch.tensor(v,requires_grad=True) for k,v in initial(seed,d,layers,dtype).items()}
        self.opt=torch.optim.Adam(list(self.weights.values()),lr=.002,betas=(.9,.999),eps=1e-8,foreach=True)
        self.mask=torch.triu(torch.ones(LENGTH-1,LENGTH-1,dtype=torch.bool),1)

    @property
    def p(self):return {k:v.detach().numpy().copy() for k,v in self.weights.items()}
    @p.setter
    def p(self,values):
        with torch.no_grad():
            for k,v in self.weights.items():v.copy_(torch.as_tensor(values[k],dtype=v.dtype))

    def forward(self,ids):
        ids=torch.as_tensor(ids,dtype=torch.long);B,T=ids.shape;p=self.weights
        x=rms(p['E'][ids]+p['P'][:T])
        def heads(v):return v.reshape(B,T,4,self.d//4).transpose(1,2)
        for j in range(self.layers):
            z=rms(x);q,k,u=[heads(F.linear(z,p[f'{j}{c}'])) for c in 'QKU']
            att=(q@k.transpose(-1,-2)/math.sqrt(self.d//4)).masked_fill(self.mask[:T,:T],float('-inf')).softmax(-1)
            h=(att@u).transpose(1,2).reshape(B,T,self.d)
            x=x+F.linear(h,p[f'{j}O'])
            x=x+F.linear(F.relu(F.linear(rms(x),p[f'{j}A'])),p[f'{j}B'])
        return F.linear(x,p['H'])

    def loss(self,batch):
        logits=self.forward(batch[:,:-1])[:,PREFIX-1:].reshape(-1,V)
        target=torch.as_tensor(batch[:,PREFIX:],dtype=torch.long).reshape(-1)
        return F.cross_entropy(logits,target)

    def update(self,batch,lr=.002):
        self.opt.zero_grad(set_to_none=True)
        loss=self.loss(batch);loss.backward();self.opt.step();self.step+=1
        return float(loss.detach())

    @torch.no_grad()
    def evaluate(self,arr):
        n=0;correct=0;total_loss=0.
        for i in range(0,len(arr),256):
            t=arr[i:i+256];logits=self.forward(t[:,:-1])[:,PREFIX-1:]
            target=torch.as_tensor(t[:,PREFIX:],dtype=torch.long)
            correct+=int((logits.argmax(-1)==target).all(-1).sum())
            total_loss+=float(F.cross_entropy(logits.reshape(-1,V),target.reshape(-1),reduction='sum'));n+=len(t)
        return correct/n,total_loss/(n*(LENGTH-PREFIX))

    @torch.no_grad()
    def generate(self,arr):
        pref=arr[:,:PREFIX].copy()
        for _ in range(LENGTH-PREFIX):
            tok=np.concatenate([self.forward(pref[i:i+256])[:,-1].argmax(-1).numpy() for i in range(0,len(pref),256)])
            pref=np.concatenate([pref,tok[:,None]],axis=1)
        return pref

    def checkpoint(self,path,**metadata):
        # atomic rename; keep all reproducible state including host RNG state where supplied
        import pathlib
        path=pathlib.Path(path);temp=path.with_suffix(path.suffix+'.tmp')
        torch.save({'weights':self.p,'optimizer':self.opt.state_dict(),'step':self.step,
                    'metadata':metadata},temp)
        os.replace(temp,path)
