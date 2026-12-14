"""Read-only by default. Rebuild landing counters from original non-foot checks and signed gaps."""
from pathlib import Path
import numpy as np
import csv,json,io,sys
from collections import Counter
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/roll-sole-motion'
cfg=json.loads((base/'configs/experiments/roll_sole_motion.json').read_bytes())
def emit(name,seq):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(seq[0]),lineterminator='\n')
    w.writeheader();w.writerows(seq)
    p=out/name
    if '--write' in sys.argv:p.write_text(buf.getvalue(),encoding='utf8',newline='')
    assert p.read_text(encoding='utf8')==buf.getvalue(),p
with np.load(out/'samples.npz') as z:d=dict(z)
prior={(x['role'],int(x['world'])):x for x in csv.DictReader((out.parent/'roll-sole-gap/worlds.csv').read_text().splitlines())}
assert len(prior)==1778 and cfg['methods']==['gap','motion','rounded_gap','rounded_motion']
fields=['same','early','extra','absent','neither']
totals=[];examples=[];cases=[]
for i,role in enumerate(d['roles'].tolist()):
    right=d['ready'][i]
    entered=np.flatnonzero(d['entered'][i])
    valid,feet,head,finish,stable=d['checks'][i].transpose(2,0,1)
    assert valid.shape==(451,896)
    for name in ['original',*cfg['methods']]:
        z=d['signed_mm'][i,:,:,int('rounded' in name)].astype(float)
        change=np.abs(np.diff(z,axis=0,prepend=z[:1]))
        recent=np.vstack([np.ones((1,896),bool),valid[:-1]])
        estimate=np.abs(z)<=cfg['limit_mm']
        if 'motion' in name:estimate&=recent&(change<=cfg['max_delta_mm'])
        if name=='original':estimate=feet
        seen=np.zeros(896,bool);touched=seen.copy();complete=seen.copy()
        dwell=np.zeros(896,int);fire=np.full(896,-1,int)
        for k in range(len(z)):
            dwell=np.where(stable[k]&complete&estimate[k],dwell+1,0)
            fire[(fire<0)&(dwell>=cfg['hold'])&(k<=cfg['hold']+cfg['deadline'])]=k
            touched|=seen&head[k]
            seen|=valid[k]&estimate[k]
            complete|=touched&finish[k]
            if i==0 and 60<=k<=180:
                for w in (17,893):
                    if not valid[k,w]:continue
                    examples.append(dict(method=name,k=600+k,world=w,signed_mm=round(z[k,w],6),delta_mm=round(change[k,w],6),
                       observed=int(feet[k,w]),predicted=int(estimate[k,w]),count=dwell[w]))
        if name=='original':
            np.testing.assert_array_equal(fire,right)
            continue
        tp=(valid&feet&estimate).sum(0);fp=(valid&~feet&estimate).sum(0)
        tn=(valid&~feet&~estimate).sum(0);fn=(valid&feet&~estimate).sum(0)
        labels=Counter()
        for w in entered:
            ref=prior[role,w]
            assert right[w]==int(ref['reference'])
            if name=='gap':
                assert fire[w]==int(ref['gap'])
                assert [tp[w],fp[w],tn[w],fn[w]]==[int(ref[n]) for n in ('tp','fp','tn','fn')]
            a,b=right[w],fire[w]
            assert b<=a or a<0
            flag=('extra' if b>=0 else 'neither') if a<0 else ('absent' if b<0 else 'early' if b<a else 'same')
            cases.append(dict(role=role,world=w,method=name,reference=a,estimated=b,verdict=flag))
            labels[flag]+=1
        totals.append(dict(role=role,method=name,frames=int(valid.sum()),tp=int(tp.sum()),fp=int(fp.sum()),tn=int(tn.sum()),fn=int(fn.sum()),
                           **{f:labels[f] for f in fields}))
for name in cfg['methods']:
    sub=[r for r in totals if r['method']==name]
    assert len(sub)==2
    row=dict(role='combined',method=name,**{k:sum(r[k] for r in sub) for k in ['frames','tp','fp','tn','fn',*fields]})
    assert row['frames']==291729 and sum(row[k] for k in fields)==1778
    totals.append(row)
    print(name,*[row[k] for k in ['fp','fn',*fields]])
emit('summary.csv',totals);emit('worlds.csv',cases);emit('example.csv',examples)
print('Verified 1778 roll entries and 291729 valid frames in 4 conditions')

switch=[]
for method in ['motion','rounded_motion']:
    old={(x['role'],x['world']):x['verdict'] for x in cases if x['method']==method.replace('motion','gap')}
    pairs=Counter((old[x['role'],x['world']],x['verdict']) for x in cases if x['method']==method)
    assert sum(pairs.values())==1778
    switch.extend(dict(method=method,previous=u,after=v,number=pairs[u,v]) for u,v in sorted(pairs))
emit('changes.csv',switch)
