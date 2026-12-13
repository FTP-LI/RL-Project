"""Replay the integral on fixed measured histories. No physics or policy updates."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-integral-memory'
src=root/'records/evaluations/rise-early-integral'
def checked(f,h):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h
    return f
def read(f):return json.loads(f.read_bytes())
def save(name,rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
spec=read(root/'configs/experiments/rise_integral_memory.json')
for path,h in spec['source'].items():checked(root/path,h)
cfg=read(root/'configs/experiments/rise_early_integral.json')
names=cfg['walking']['joint_names']
ids=np.array([i for i,n in enumerate(names) if n.startswith(('left_','right_'))])
limits=np.array(cfg['environment']['joint_limits'],np.float32)
cap,step=spec['limit'],spec['step']
rows=[];summary=[]
for role,branch in read(src/'collection.json')['branches'].items():
    series=read(checked(src/role/'pivot-journal/early.json',branch['early.json']))
    for label,seq in sorted(series.items(),key=lambda x:int(x[0])):
        if not seq:continue
        w=int(label)
        mid,previous=[np.array(seq[0][k],np.float32) for k in ('old','previous')]
        base=mid.copy()
        normal=previous.copy()
        events=[]
        for i,r in enumerate(seq):
            assert r['clock']==335+i and r['k']==seq[0]['k']+i
            goal,meas,old,prev,reported,sent=[np.array(r[k],np.float32) for k in ('goal','measured','old','previous','integral','sent')]
            np.testing.assert_allclose(base,old,atol=2e-7,rtol=0)
            np.testing.assert_allclose(normal,prev,atol=2e-5,rtol=0)
            def apply(val,prior,gain,retention=1.):
                if r['enabled']:val[ids]=np.clip(retention*val[ids]+gain*(goal[ids]-meas),-cap,cap)
                return prior+np.clip(np.clip(goal+val,*limits.T)-prior,-step,step)
            normal=apply(base,prev,r['gain'])
            np.testing.assert_allclose(normal,sent,atol=2e-7,rtol=0)
            np.testing.assert_allclose(base,reported,atol=2e-7,rtol=0)
            previous=apply(mid,previous,spec['gain'],spec['retain'])
            if i==0:
                np.testing.assert_array_equal(old,np.zeros_like(old))
                np.testing.assert_allclose(previous,r['normal'],atol=2e-7,rtol=0)
            assert max(abs(previous-(prev if i==0 else last)))<=step+1e-6
            last=previous.copy()
            j=ids[np.argmax(abs(mid[ids]))]
            events.append(dict(role=role,world=w,k=r['k'],clock=r['clock'],enabled=int(r['enabled']),gain=r['gain'],
                measured_peak=max(abs(base[ids])),retained_peak=abs(mid[j]),joint=names[j],delta=max(abs(normal-previous)),
                original_hit=int(max(abs(base[ids]))>=cap-1e-7),retained_hit=int(abs(mid[j])>=cap-1e-7)))
        def hit(key):return next((r['clock'] for r in events if r[key]),'')
        early=[z for z in events if z['clock']<spec['earliest_jump']]
        summary.append(dict(role=role,world=w,enabled=sum(r['enabled'] for r in events),gain=r['gain'],start=seq[0]['k'],
            controls=len(seq),observed_extra=max(0,len(seq)-17),observed_hit=hit('original_hit'),replay_hit=hit('retained_hit'),
            peak_before_352=max(x['retained_peak'] for x in early),delta=max(x['delta'] for x in events)))
        rows.extend(events)
save('history.csv',rows);save('summary.csv',summary)
select=[x for x in summary if x['world'] in spec['targets']]
assert len(select)==6
print(len(rows),len(summary),'all six histories below cap',all(x['peak_before_352']<cap-1e-7 for x in select))
