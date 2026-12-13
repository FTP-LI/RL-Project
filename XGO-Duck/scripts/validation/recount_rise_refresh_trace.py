"""Recompute summaries and count cases which first diverge across a control boundary."""
from pathlib import Path
import numpy as np,csv
out=Path(__file__).resolve().parents[2]/'records/reports/rise-refresh-trace'
with (out/'summary.csv').open() as f:rows=list(csv.DictReader(f))
with np.load(out/'differences.npz') as archive:d=dict(archive)
tags=d['tags'].tolist()
assert len(rows)==720 and len(tags)==45
for row in rows:
    v=d[row['mode']+'_'+row['field']][tags.index(row['tag'])]
    assert v.shape==(896,) and np.count_nonzero(v)==int(row['changed'])
    if row['field']=='rate':assert (v>2e-5).sum()==int(row['above'])
    np.testing.assert_allclose([np.median(v),np.quantile(v,.95),v.max()],[float(row[k]) for k in ('median','p95','maximum')],atol=1e-12,rtol=0)
for mode in ('native','sorted'):
    def same(tag,field):return d[mode+'_'+field][tags.index(tag)]==0
    for i in (5,10,15):
        tag='post'+str(i)
        after='after'+str(175+i//5)
        pre='pre'+str(i+1)
        post='post'+str(i+1)
        clean=np.logical_and.reduce([same(tag,x) for x in ('qpos','qvel','qacc','qacc_warmstart','ctrl','qfrc_actuator','qfrc_constraint')])
        new=clean&~same(after,'qacc')
        carried=new&~same(pre,'qacc')&same(pre,'ctrl')&same(pre,'qacc_warmstart')
        print(mode,tag,'equal',clean.sum(),'new_acc',new.sum(),'same_ctrl_warmstart',carried.sum(),'then_vel_diff',(carried&~same(post,'qvel')).sum())
print('Verified',len(rows),'summaries')

with (out/'fixed.csv').open() as f:fixed=list(csv.DictReader(f))
assert len(fixed)==720
for row in fixed:
    for field in list(row)[3:]:
        assert float(row[field])==d[row['mode']+'_'+field][tags.index(row['tag']),int(row['world'])]
print('Verified',len(rows),'summaries and',len(fixed),'fixed rows')
