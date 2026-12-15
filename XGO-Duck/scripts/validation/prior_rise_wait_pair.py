"""Original 20ms evidence only. Identify the first differences without interpolating contacts."""
import numpy as np
import csv, sys, io
from pathlib import Path
base=Path(__file__).resolve().parents[2]
src=base/'records/reports/rise-wait-floor'
out=base/'records/reports/rise-wait-pair'
def emit(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    if '--write' in sys.argv:(out/name).write_text(buf.getvalue(),encoding='utf8',newline='\n')
    assert (out/name).read_text(encoding='utf8')==buf.getvalue()
with np.load(src/'before.npz') as z:
    roles=z['roles'].tolist()
    rows=[]
    for world in [297,439,677]:
        i=z['worlds'].tolist().index(world)
        a,b=[roles.index(x) for x in ('floor-a','floor-b')]
        for k in range(176,246):
            t=k-176
            va,vb=z['rate'][[a,b],t,i].astype(float)
            v=abs(va-vb)
            delta=abs(z['target'][a,t+1,i]-z['target'][b,t+1,i]).max()
            feet=z['feet'][[a,b],t,i]
            head=z['head'][[a,b],t,i]
            rows.append(dict(world=world,k=k,target_gap=round(float(delta),8),rate_gap=round(float(v.max()),7),
                        axis='xyz'[v.argmax()],a_head=int(head[0]),b_head=int(head[1]),a_left=int(feet[0,0]),
                        b_left=int(feet[1,0]),a_right=int(feet[0,1]),b_right=int(feet[1,1])))
        points=[r for r in rows if r['world']==world]
        print(world,'first rate gap > 0.05, head split, feet split',
            next(r['k'] for r in points if r['rate_gap']>.05),next(r['k'] for r in points if r['a_head']!=r['b_head']),
            next(r['k'] for r in points if r['a_left']!=r['b_left'] or r['a_right']!=r['b_right']))
emit('early.csv',rows)
with (src/'loads.csv').open() as f:loads=list(csv.DictReader(f))
with (src/'handoff.csv').open() as f:receipts=list(csv.DictReader(f))
rows=[]
for entry in receipts:
    arm=entry['role'];w=int(entry['world'])
    if arm not in ('floor-a','floor-b') or w not in (297,439,677):continue
    k=int(entry['eligible'])
    seq=[r for r in loads if r['role']==arm and int(r['world'])==w and k-4<=int(r['k'])<=k]
    assert len(seq)==5
    low,t,side=min((float(r[foot+'_bw']),int(r['k']),foot) for r in seq for foot in ('left','right'))
    assert abs(low-float(entry['minimum']))<1e-7
    assert int(entry['delay'])==(4 if low>=.40 else 1)
    rows.append(dict(world=w,arm=arm,k=k,foot=side,minimum_k=t,minimum=round(low,8),
                     delta_pp=round((low-.4)*100,6),wait=entry['delay'],entry=entry['entry']))
emit('prior.csv',rows)
print('Verified 210 historical observations and 6 five-sample decisions')
