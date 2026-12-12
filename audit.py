from experiment import *
from collections import defaultdict
jobs={(c,s,m) for c in STRUCT_CONFIGS for s in SEEDS for m in STRUCT}|{(c,s,m) for c in EMP_CONFIGS for s in SEEDS for m in (*EMP,'pair-it','pair-replay')}
missing=[];done=defaultdict(dict)
for c,s,m in sorted(jobs):
    tag=tag_for(c,s,m);f=OUT/f'{tag}_audit.json'
    if not f.exists():missing.append(tag);continue
    row=json.loads(f.read_text());done[(c,s)][m]=row
    assert row['steps']==horizon(c[2]) and row['review_steps']==REVIEW and row['challenge_steps']==CHALLENGE
    assert sum(row['counts'])==row['steps']*BATCH
    assert row['dataset']==c[0] and row['layers']==c[1] and row['pool_per_skill']==c[2] and row['seed']==s and row['method']==m
    if m in ('pair-it','skill-it'):
        seq=np.load(OUT/f'{tag}_sequence.npy');assert len(seq)==row['steps']*BATCH
        assert 0<=seq.min()<=seq.max()<c[2]*4
        assert hashbytes(np.sort(seq))==row['multiset_hash'] and hashbytes(seq)==row['order_hash']
        assert np.array_equal(np.bincount(seq//c[2],minlength=4),row['counts'])
for key,rows in done.items():
    for k in ('pool_hash','initial_hash','review_hash','challenge_hash'):
        assert len({x[k] for x in rows.values()})==1,(key,k)
    for m in ('number','operation','random-stage'):
        if m in rows and 'random' in rows:assert rows[m]['multiset_hash']==rows['random']['multiset_hash']
    for m1,m2 in [('skill-it','replay'),('pair-it','pair-replay')]:
        if m1 in rows and m2 in rows:assert rows[m1]['multiset_hash']==rows[m2]['multiset_hash']
runs=[x for row in done.values() for x in row.values()]
cal=[json.loads(p.read_text()) for p in OUT.glob('cal_*.json')]
result=dict(expected=len(jobs),completed=len(runs),missing=missing,calibration_runs=len(cal),downstream_updates=sum(r['steps']+r['review_steps']+r['challenge_steps'] for r in runs),
            calibration_updates=sum(r['steps'] for r in cal),verified=True,all_complete=not missing,model_and_data_verification=json.loads((ROOT/'verification.json').read_text())['passed'])
(ROOT/'completion_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if missing:raise SystemExit(1)
