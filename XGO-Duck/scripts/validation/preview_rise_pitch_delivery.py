"""Test one causal output rule on stored commands. Never change later observations."""
from pathlib import Path
import numpy as np
import csv,io,sys,json
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-pitch-delivery'
prev=out.parent/'rise-after-transfer'
def rows(p):return list(csv.DictReader(p.read_text(encoding='utf8').splitlines()))
def emit(name,seq):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(seq[0]),lineterminator='\n')
    w.writeheader();w.writerows(seq)
    if '--write' in sys.argv:(out/name).write_text(buf.getvalue(),encoding='utf8',newline='')
    assert (out/name).read_text(encoding='utf8')==buf.getvalue(),name
t=rows(prev/'traces.csv')
hist=[r for r in rows(out.parent/'handoff-path-origin/history.csv') if r['role'].startswith('selected-')]
outcomes=[]
for batch,meta,file in [('recent',t,'signals.npz'),('history',hist,'history.npz')]:
    with np.load(prev/file) as z:target=z['target']
    assert target.shape==(len(meta),49,14)
    for i,row in enumerate(meta):
        a,b,c=map(float,target[i,:3,2])
        reverse=b<a and c>b+2e-5
        new=max(-np.pi/2,b+max(-.04,b-a)) if reverse else c
        assert abs(new-b)<=.040002
        result=int(row['stable']=='150') if batch=='recent' else int(row['passed'])
        outcomes.append(dict(batch=batch,index=i,source=row['source'],arm=row['role'],world=row['world'],passed=result,
                             t0=a,t1=b,t2=c,reverse=int(reverse),proposal=new,delta=new-c))
emit('preview.csv',outcomes)
for tag in ['recent','history']:
    for w in ('297','439','677'):
        print(tag,w,[(sum(x['reverse'] for x in ys),len(ys)) for ok in [0,1] for ys in [[x for x in outcomes if x['batch']==tag and x['passed']==ok and x['world']==w]]])
with np.load(prev/'signals.npz') as z:head=z['target'][:,:,8];pose=z['angle'][:,:,8]
seq=[]
for offset in range(49):
    rr,=[r for r in rows(prev/'frames.csv') if int(r['offset'])==offset and r['passed']=='6' and r['missed']=='15']
    seq.append(dict(k=353+offset,left=rr['left'],right=rr['right'],head_roll_command=float(head[15,offset]-head[6,offset]),
        head_roll_angle=float(pose[15,offset]-pose[6,offset]),speed=rr['speed']))
emit('head.csv',seq)
print('Verified',len(outcomes),'offline replay decisions and',len(seq),'head roll samples')
