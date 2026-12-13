"""Evaluate the same 890 admitted rolls for repeated changes in outcome."""
import csv
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]
src=root/'records/evaluations'
out=root/'records/reports/roll-nominal-hip'
samples={}
for a in ['original-a','original-b','candidate-a','candidate-b']:
    branch='roll-nominal-hip' if a.startswith('candidate') else 'roll-nominal-load'
    d=src/branch/a/'selected-first/entry'
    with np.load(d/'boundary.npz') as z,np.load(d/'landing.npz') as l,np.load(d/'window.npz') as w:
        lost=~w['ground_contact']
        score=np.minimum(w['angle'],w['weighted'])
        theta=w['angle']
        increment=np.maximum(np.diff(theta,axis=0,prepend=np.zeros((1,896))),0)
        missed=increment*lost
        peak=score.argmax(axis=0)
        def total(low,high):
            return (missed[low-601:high-600]*(np.arange(low-601,high-600)[:,None]<=peak)).sum(axis=0)
        samples[a]=dict(ready=z['ready'],land=l['landed'],entered=l['entry'],peak=score.max(axis=0),
            early=total(601,622),head=total(623,631),later=total(632,740),step=601+peak)
x,y,p,q=samples.values()
all_ids=x['entered']
assert all(np.array_equal(t['entered'],all_ids) for t in samples.values())
rows=[]
for w in np.flatnonzero(all_ids):
    if all(t['ready'][w] for t in samples.values()):continue
    for a,t in samples.items():
        rows.append(dict(arm=a,world=w,ready=int(t['ready'][w]),landed=int(t['land'][w]),
                         peak=t['peak'][w],step=t['step'][w],before_623=t['early'][w],during_623_631=t['head'][w],
                         after_631=t['later'][w]))
with (out/'changes.csv').open('w',newline='') as fp:
    wr=csv.DictWriter(fp,fieldnames=rows[0],lineterminator='\n')
    wr.writeheader()
    wr.writerows(rows)
for a,t in samples.items():
    bad=all_ids&~t['ready']
    print(a,'miss',int(bad.sum()),'under330',int((t['peak'][bad]<330).sum()),'mean lost',
          *[round(float(t[k][bad].mean()),2) for k in ['early','head','later']])
old=x['ready']&y['ready']
new=p['ready']&q['ready']
print('both controls missed and both candidates ready',np.flatnonzero(all_ids&~x['ready']&~y['ready']&new))
print('both controls ready and both candidates missed',np.flatnonzero(old&~p['ready']&~q['ready']))
print('lost repeatable',np.flatnonzero(old&~new))
print('gained repeatable',np.flatnonzero(new&~old))
