"""Recompute the route with the fixed model and verify live voltage and delay sampling."""
from pathlib import Path
import numpy as np,csv,json
from review_accepted_route_nominal import review,read,ROOT,verified,table
from roll_accepted_route_nominal import analyze
stage='route-supply-full'
out=ROOT/'records/reports'/stage
node=read(ROOT/'project.json')['goal_execution'][stage.replace('-','_')]
meta=verified(ROOT/node['collection'],node['collection_sha256'])
folder=meta.parent
c=read(meta)
cfg=read(verified(ROOT/node['protocol'],node['protocol_sha256']))
setup=cfg['drive_setup']
arm=cfg['drive_probe']
source=ROOT/'records/evaluations/route-drive-preflight'/('matched-'+arm)/'drive.npz'
with np.load(verified(source,cfg['references'][source.relative_to(ROOT).as_posix()])) as z:
    gain,nominal=z['drop_gain'],z['supply']
with np.load(verified(folder/'drive-live.npz',c['drive_sha256'])) as z:a=dict(z)
assert len(a['k'])==c['drive_samples']
assert len(a['k'])%5==0
first=np.flatnonzero(a['k'][1:]<a['k'][:-1])+1
assert len(first)<=1
roles=cfg['standing_pair']['roles']
samples=[]
for role,idx in zip(roles,np.split(np.arange(len(a['k'])),first)):
    ts=a['tick'][idx]
    ks=a['k'][idx]
    np.testing.assert_array_equal(ts,ks*5+np.tile(np.arange(1,6),len(ks)//5))
    assert all(int(k) in setup['read_controls'] for k in ks)
    req=a['command'][idx];sent=a['received'][idx]
    lag=setup['delay_ticks']
    expected=np.maximum(nominal-abs(a['prior'][idx]).sum(-1,keepdims=True)*gain,7.)
    recorded=a['supply'][idx]
    np.testing.assert_allclose(recorded,expected,atol=1e-6,rtol=0)
    for k in np.unique(ks):
        mask=ks==k
        rr=req[mask];ss=sent[mask]
        np.testing.assert_array_equal(rr[:-lag],ss[lag:])
        if k in (100,600,1125):
            assert (rr[0]!=ss[0]).any()
        vals=recorded[mask]
        samples.append(dict(role='shared' if k<100 else role,k=k,intervals=len(vals),delay_ms=lag*4,
              changed_channels=int((rr[0]!=ss[0]).sum()),median=np.median(vals),minimum=vals.min(),
              maximum=vals.max(),at_floor=int((vals==7.).any(axis=0).sum()),max_residual=abs(expected[mask]-vals).max()))
table(out/'live.csv',samples)
print('Drive samples',len(a['k']),len(samples),c['status'],c['controls'])
if c['status']=='collected':
    score=review(stage)
    other=review('online-standing-transfer')
    for label,base,cur in zip(['worlds','postures','summary','commands','planning'],other,score):
        table(out/(label+'.csv'),[dict(condition=cond,**r) for cond,rows in [('reference',base),(arm,cur)] for r in rows])
    roll=[]
    for cond,source in [('reference','online-standing-transfer'),(arm,stage)]:
        for role in roles:
            if source==stage and c['branches'][role]['controls']<1100:continue
            items=analyze(source,role)
            roll.extend(dict(condition=cond,**r) for r in items)
    if roll:table(out/'roll.csv',roll)
