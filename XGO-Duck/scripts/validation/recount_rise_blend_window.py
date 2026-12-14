"""Align the first 24 standing blend ticks without pooling diagnostic arms with controls."""
from pathlib import Path
import csv,sys,json,hashlib
import numpy as np
base=Path(__file__).resolve().parents[2]
cfg=json.loads((base/'configs/experiments/rise_blend_window.json').read_bytes())
dest=base/'records/reports'/cfg['stage']
hist=dest.parent/'rise-return-axes'
recent=dest.parent/'rise-pitch-sum'
for p,h in cfg['inputs'].items():
    data=(base/p).read_bytes()
    assert hashlib.sha256(data.replace(b'\r\n',b'\n') if p.endswith('.csv') else data).hexdigest()==h
def table(f):
    with f.open() as h:return list(csv.DictReader(h))
with np.load(hist/'paths.npz') as a:old=dict(a)
with np.load(recent/'timing.npz') as a:new=dict(a)
events=table(recent/'projection.csv')
assert min(int(r['offset']) for r in events)==24
motion={(r['role'],int(r['world']),int(r['k'])):r for r in table(recent/'motion.csv')}
steps=[];rows=[]
def trace(r,q,v,u,load,feet):
    w=int(r['world']);en=int(r['entry'])
    role=r['role'];stage=r.get('stage','rise-pitch-sum')
    item=dict(stage=stage,role=role,world=w,entry=en,complete=int(r['complete']))
    k=np.arange(en,en+24);t=k-330
    assert t.min()>=1 and t.max()<101
    assert abs(np.diff(u[t[0]-1:t[-1]+1],axis=0)).max()<.04001
    quat=q[t,3:7].astype(float)
    a,b,c,d=(quat/np.linalg.norm(quat,axis=-1,keepdims=True)).T
    axis=np.stack([2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)],axis=-1)
    yaw=(v[t,3:6]*axis).sum(axis=-1)
    sent=u[t,2].astype(float)+u[t,11]
    measured=q[t,9].astype(float)+q[t,18]
    bw=load[t,1:3];has=bool(np.isfinite(bw).all())
    assert has or np.isnan(bw).all()
    if feet is None:
        feet=np.array([[int(motion[role,w,i][side]) for side in ['left','right']] for i in k])
        np.testing.assert_allclose(np.linalg.norm(v[t,3:6],axis=1),[float(motion[role,w,i]['speed_rad_s']) for i in k],atol=2e-6)
    else:feet=feet[t]
    for n,i in enumerate(k):
        steps.append(dict(**item,k=i,offset=n,yaw=yaw[n],sent=sent[n],measured=measured[n],
                    left=int(feet[n,0]),right=int(feet[n,1]),left_bw=bw[n,0] if has else '',right_bw=bw[n,1] if has else ''))
    fast=abs(yaw)>cfg['yaw_rad_s'];large=abs(sent)>cfg['pitch_sum_rad']
    weak=bw.min(1)<cfg['foot_bw']
    def first(x):return int(np.argmax(x)) if x.any() else ''
    rows.append(dict(**item,first_fast=first(fast),first_large=first(large),fast_early=int(fast[:12].sum()),
        fast_late=int(fast[12:].sum()),fast_end=int(fast[-1]),large_end=int(large[-1]),
        first_weak=first(weak) if has else '',has_load=int(has),first_contact_loss=first(~feet.astype(bool).all(1)),
        yaw_end=yaw[-1],sent_end=sent[-1],measured_end=measured[-1]))
for n,r in enumerate(table(hist/'screen.csv')):
    i,j=divmod(n,3)
    assert int(r['world'])==cfg['worlds'][j+1] and r['role']==cfg['arms'][i%2]
    trace(r,old['qpos'][i,:,j],old['qvel'][i,:,j],old['actual'][i,1:,j],old['loads'][i,:,j],old['original_feet'][i,:,j])
for r in table(recent/'focus.csv'):
    if int(r['world']) not in cfg['worlds']:continue
    i=cfg['arms'].index(r['role']);j=cfg['worlds'].index(int(r['world']))
    trace(r,*(new[k][i,:,j] for k in ['q','v','target','loads']),None)
assert len(rows)==48 and len(steps)==1152
for f,data in [('ticks.csv',steps),('events.csv',rows)]:
    if '--write' in sys.argv:
        with (dest/f).open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(data[0]),lineterminator='\n');wr.writeheader();wr.writerows(data)
    seen=table(dest/f);assert len(data)==len(seen)
    for r,s in zip(data,seen):
        for k,x in r.items():
            if isinstance(x,str):assert x==s[k]
            else:assert abs(float(s[k])-x)<1e-6
for candidate,complete in [(0,1),(0,0),(1,0)]:
    group=[r for r in rows if (r['role']=='pitch-sum')==candidate and r['complete']==complete]
    print('candidate',candidate,'passed',complete,'n',len(group),{k:sum(r[k]!='' for r in group) for k in ['first_fast','first_large','first_contact_loss','first_weak']},
        {k:sum(r[k] for r in group) for k in ['fast_end','large_end','has_load']})
print('Verified 48 blend windows and 1152 aligned ticks')
