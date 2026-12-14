"""Ideal point sampling of the same solved force sequence. No synthetic board signal."""
import csv,sys,json
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2]
cfg=json.loads((base/'configs/experiments/stand_head_sampling.json').read_bytes())
assert [cfg[x] for x in ('span_ms','solver_ms','read_ms','threshold')]==[40,4,20,0]
out=base/'records/reports/stand-head-sampling'
src=out.parent/cfg['source']
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def check(file,rows):
    if '--write' in sys.argv:
        with (out/file).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
    assert read(out/file)==[{k:str(v) for k,v in r.items()} for r in rows]
with np.load(src/'handoff-traces.npz') as z:roles=z['roles'].tolist();ids=z['worlds'].tolist()
with np.load(src/'intervals.npz') as z:force=z['bw'][:,:,:,0]
series=[];stats=[]
for row in read(src/'intervals.csv'):
    role=row['role'];w=int(row['world']);k=int(row['first']);p=5*(k-342)
    h=force[roles.index(role),p:p+10,ids.index(w)]
    assert len(h)==10 and (h>0).sum()==int(row['positive40'])
    active=h>0
    events=int(active[0])+int((active[1:]&~active[:-1]).sum())
    item=dict(role=role,world=w,k=k,positive=int(active.any()),events=events,hit_ticks=int(active.sum()),
              peak=round(float(h.max()),7),bits=''.join(str(int(t)) for t in active))
    for n in range(5):
        item['at'+str((n+1)*4)]=int(active[n] or active[n+5])
    item['contact']=int('1' in row['bits'][1:3])
    series.append(item)
for role in ['all',*roles]:
    rows=[r for r in series if role=='all' or r['role']==role]
    for signal in ['at4','at8','at12','at16','at20','contact']:
        events=[r for r in rows if r['positive']]
        stats.append(dict(role=role,signal=signal,n=len(rows),positive=len(events),
            seen=sum(r[signal] for r in events),missed=sum(1-r[signal] for r in events),
            extra=sum(r[signal] for r in rows if not r['positive'])))
check('paths.csv',series);check('summary.csv',stats)
print('Verified',len(series),'40ms windows and',5*len(series),'point-sampling pairs')
