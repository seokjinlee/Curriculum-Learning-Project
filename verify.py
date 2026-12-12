from experiment import *
import ast,re
sys.setrecursionlimit(100000)
pat=re.compile(r'^\^([+−][0-9]{2})([+−])([+−][0-9]{2})=([+−][0-9]{3})$')
def parse(row):
    s=''.join(VOC[int(x)] for x in row)
    m=pat.fullmatch(s);assert m,s
    a,op,b,c=m.groups()
    assert all(t!='−'+'0'*(len(t)-1) for t in (a,b,c))
    vals=[int(t.replace('−','-')) for t in (a,b,c)]
    a,b,c=vals
    assert c==(a+b if op=='+' else a-b),s
    assert -99<=a<=99 and -99<=b<=99 and -198<=c<=198
    return a,b,c,int(op=='−')+2*int(min(a,b,c)<0)
parts=partitions();seen=set();group_sets=[]
for name,part in parts.items():
    keys=set()
    for j,arr in enumerate(part):
        for row in arr:
            a,b,c,domain=parse(row);assert domain==j and partition_new(a,b)==name
            assert row.tobytes() not in seen
            seen.add(row.tobytes());keys.add(group(a,b))
            assert (name=='ood')==any(80<=abs(x)<=89 for x in (a,b))
    group_sets.append(keys)
assert len(seen)==79202 and sum(map(len,group_sets))==len(set.union(*group_sets))==5050
print('DATA checked all 79202 equations and 5050 disjoint group assignments')
pstats={}
for c in set(STRUCT_CONFIGS+EMP_CONFIGS):
    d,l,n=c
    for s in SEEDS:
        pool=unique_pool('train',n,s+1000*n+100000*(d=='B'),d)
        assert len(np.unique(pool,axis=0))==len(pool)==4*n
        for j in range(4):
            assert all(parse(row)[-1]==j for row in pool[j*n:(j+1)*n])
        pstats[str((d,n,s))]=[float((np.abs(operands(pool[j*n:(j+1)*n]))>=50).all(1).mean()) for j in range(4)]
        if c in STRUCT_CONFIGS:
            streams=draw_streams(n,5000,horizon(n)*BATCH)
            base=planned(streams,horizon(n),np.random.default_rng(1))
            for method in STRUCT[1:]:
                o=order(method,s,d);q=np.zeros((4,4),int);q[:,list(o)]=Q
                seq=planned(streams,horizon(n),np.random.default_rng(1),o);off=0
                assert np.array_equal(np.sort(seq),np.sort(base))
                for row in q:
                    assert np.array_equal(np.bincount(seq[off:off+int(row.sum())]//n,minlength=4),row)
                    off+=int(row.sum())
print('POOLS checked unique counts, domain membership, and stage quotas')
train=parts['train']
# Compare port against the exact scalar author's functions.
src=Path('reference')/'microgpt_original.py';tree=ast.parse(src.read_text())
nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in ['Value','linear','softmax','rmsnorm','gpt']]
env={};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(src),'exec'),env);env['math']=math
def reference(model,batch,grad=True):
    Value=env['Value'];p=model.p
    names={'E':'wte','P':'wpe','H':'lm_head'}
    qkv={'Q':'attn_wq','K':'attn_wk','U':'attn_wv','O':'attn_wo','A':'mlp_fc1','B':'mlp_fc2'}
    names.update({k:f'layer{k[0]}.{qkv[k[1]]}' for k in p if k[0].isdigit()})
    state={names[k]:[[Value(float(x)) for x in row] for row in m] for k,m in p.items()}
    env.update(state_dict=state,n_layer=model.layers,n_head=4,head_dim=model.d//4)
    gl={k:np.zeros_like(m) for k,m in p.items()};ls=[];outs=[]
    for row in batch:
        for mat in state.values():
            for rr in mat:
                for v in rr:v.grad=0
        keys=[[] for _ in range(model.layers)];values=[[] for _ in range(model.layers)];losses=[];logits=[]
        for i,tok in enumerate(row[:-1]):
            v=env['gpt'](int(tok),i,keys,values);logits.append([x.data for x in v])
            if i>=PREFIX-1 and i+1<len(row):losses.append(-env['softmax'](v)[int(row[i+1])].log())
        outs.append(logits)
        if losses:
            loss=sum(losses)/len(losses);ls.append(loss.data)
            if grad:
                loss.backward()
                for k,mat in p.items():gl[k]+=np.array([[x.grad for x in rr] for rr in state[names[k]]])/len(batch)
    return np.array(outs),np.mean(ls) if ls else None,gl
errors={}
for layers in (1,2):
    m=Model(77,8,layers,dtype=np.float64)
    rows=np.stack([train[0][123],train[3][456]])
    lt,cl,gs=reference(m,rows)
    pred=m.forward(rows[:,:-1]);loss=m.loss(rows);loss.backward()
    assert np.allclose(pred.detach().numpy(),lt,atol=1e-8,rtol=1e-6)
    assert np.isclose(float(loss.detach()),cl,atol=1e-8,rtol=1e-6)
    ge=max(np.max(np.abs(v.grad.numpy()-gs[k])) for k,v in m.weights.items())
    assert all(np.allclose(v.grad.numpy(),gs[k],atol=1e-8,rtol=1e-6) for k,v in m.weights.items())
    base=m.p;m.opt.step()
    assert all(np.allclose(v.detach().numpy(),base[k]-.002*gs[k]/(np.abs(gs[k])+1e-8),atol=1e-8,rtol=1e-6) for k,v in m.weights.items())
    m=Model(77,48,layers,dtype=np.float64)
    assert sum(x.numel() for x in m.weights.values())=={1:29952,2:57600}[layers]
    lt,_,_=reference(m,rows[:1,:4],False)
    assert np.allclose(lt,m.forward(rows[:1,:3]).detach().numpy(),atol=1e-8,rtol=1e-6)
    assert np.isclose(m.evaluate(train[0][:32])[0],(m.generate(train[0][:32])[:,9:]==train[0][:32,9:]).all(-1).mean())
    errors[str(layers)]=float(ge)
print('MODEL: both parameter counts; scalar reference forward, gradients, Adam step, greedy equivalence passed',errors)
Path('verification.json').write_text(json.dumps({'passed':True,'counts':{k:list(map(len,v)) for k,v in parts.items()},'group_counts':dict(zip(parts,map(len,group_sets))),'high_magnitude_fractions':pstats,'model_gradient_error':errors,'reference_hash':hashlib.sha256(src.read_bytes()).hexdigest()},indent=2))
