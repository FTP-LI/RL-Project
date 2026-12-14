"""Align force readings with measured angular motion and the original hold score, without replay."""
from pathlib import Path
import sys,csv,hashlib,json
import numpy as np
base=Path(__file__).resolve().parents[2]
src=base/'records/reports/rise-wait-confirm'
out=src.parent/'rise-support-return'
cfg=json.loads((base/'configs/experiments/rise_support_return.json').read_bytes())
for path,digest in cfg['files'].items():
    assert hashlib.sha256((src/path).read_bytes()).hexdigest()==digest,path
def read(f):
    with f.open() as h:return list(csv.DictReader(h))
def check(name,rows):
    if '--extract' in sys.argv:
        with (out/name).open('w',newline='') as h:
            writer=csv.DictWriter(h,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader();writer.writerows(rows)
    assert read(out/name)==[{key:str(value) for key,value in row.items()} for row in rows]
with np.load(src/'handoff-traces.npz') as z:a=dict(z)
with np.load(src/'conditions.npz') as z:flags=z['flags']
H={(r['role'],int(r['world'])):r for r in read(src/'handoff.csv')}
M={(r['role'],int(r['world']),int(r['k'])):r for r in read(src/'motion.csv')}
F={(r['role'],int(r['world'])):r for r in read(src/'focus.csv')}
on={int(r['world']):r for r in read(src/'onsets.csv')}
assert a['bw'].shape==(3,114,10,3)
records=[];overview=[];paired=[]
for j,w0 in enumerate(a['worlds']):
    w=int(w0)
    for left,right,label in [(0,1,'ab'),(0,2,'ac'),(1,2,'bc')]:
        first={}
        for key,data,tol in [('body',a['v'][:,:,j,3:6],2e-5),('target',a['u'][:,:,j],2e-5),('support',a['bw'][:,:,j],.10)]:
            idx=np.flatnonzero(abs(data[left]-data[right]).max(axis=1)>tol)
            first[key]=str(317+idx[0]) if len(idx) else ''
            if key!='support':assert first[key]==on[w][label+'_'+key]
        paired.append(dict(world=w,pair=label,**first,own_effect=on[w]['effect']))
    for i,role in enumerate(a['roles']):
        k0=H[role,w]['entry']
        stable=int((flags[i,300:,w]==0).sum())
        assert stable==int(F[role,w]['stable_controls'])
        if not k0:
            assert w in (235,836)
            continue
        k=int(k0);t=k-317
        b=a['bw'][i,t:,j];v=a['v'][i,t:,j,3:6];q=a['q'][i,t:,j];u=a['u'][i,t:,j]
        speed=np.linalg.norm(v,axis=1)
        def first(mask):
            idx=np.flatnonzero(mask)
            return int(idx[0]) if len(idx) else ''
        def rnd(val):return round(float(val),5)
        checks=flags[i,300:,w]
        overview.append(dict(role=role,world=w,entry=k,first_fast=first(speed>1),first_z_negative=first(v[:,2]<-1),
            left_light=first(b[:,1]<.1),right_light=first(b[:,2]<.1),head_returns=first(b[:,0]>0),
            right_ankle_move=rnd(u[4,13]-a['u'][i,t-1,j,13]),z_7=rnd(v[7,2]),
            tilt_401=rnd(M[role,w,401]['tilt_deg']),speed_401=rnd(speed[401-k]),
            first_miss=401+first(checks) if checks.any() else '',good=stable))
        for l in range(len(v)):
            state=M[role,w,k+l]
            assert abs(speed[l]-float(state['speed_rad_s']))<1e-5
            records.append(dict(role=role,world=w,k=k+l,offset=l,head=rnd(b[l,0]),left=rnd(b[l,1]),right=rnd(b[l,2]),
                x=rnd(v[l,0]),y=rnd(v[l,1]),z=rnd(v[l,2]),speed=rnd(speed[l]),tilt=rnd(state['tilt_deg']),
                right_ankle_target=rnd(u[l,13]),right_ankle=rnd(q[l,20]),left_knee_target=rnd(u[l,3]),
                left_knee=rnd(q[l,10]),right_knee_target=rnd(u[l,12]),right_knee=rnd(q[l,19])))
assert len(overview)==24 and len(paired)==30
check('pairs.csv',paired);check('timeline.csv',records);check('events.csv',overview)
print('Verified 30 paired onsets, 24 handoffs and',len(records),'post-handoff states')
