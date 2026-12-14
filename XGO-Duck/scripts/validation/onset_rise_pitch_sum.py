"""Find out whether a command could have caused the first observed acceleration."""
from pathlib import Path
import csv,sys,numpy as np
out=Path(__file__).resolve().parents[2]/'records/reports/rise-pitch-sum'
def rows(f):
    with (out/f).open() as h:return list(csv.DictReader(h))
with np.load(out/'timing.npz') as z:states=dict(z)
with np.load(out/'targets.npz') as z:proof=z['data']
cmd=states['target'].astype(float);v=states['v'].astype(float)
q=states['q'].astype(float)[...,3:7];q/=np.linalg.norm(q,axis=-1,keepdims=True)
w,x,y,z=np.moveaxis(q,-1,0)
yaw=(np.stack([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],axis=-1)*v[...,3:6]).sum(-1)
speed=np.linalg.norm(v[...,3:6],axis=-1)
results=[]
for j,world in enumerate([223,297,439,677]):
    for ix,role in enumerate(['selected-first','selected-repeat','pitch-sum']):
        focus=next(x for x in rows('focus.csv') if x['role']==role and int(x['world'])==world)
        en=int(focus['entry'])
        times=np.arange(en,en+65)
        sums=cmd[ix,:,j,2]+cmd[ix,:,j,11]
        hit=[k for k in times if abs(yaw[ix,k-330,j])>1]
        above=[k for k in times if abs(sums[k-330])>.45002]
        effects=[(k,x) for k,x in enumerate(rows('projection.csv')) if int(x['world'])==world and ix==2 and int(x['effective'])]
        first=int(effects[0][1]['k']) if effects else None
        for n,event in effects:
            t=int(event['k'])-330
            np.testing.assert_allclose(proof[n,3],cmd[ix,t,j],atol=1e-7)
            np.testing.assert_allclose(proof[n,1],cmd[ix,t-1,j],atol=2e-5,rtol=0)
        results.append(dict(world=world,role=role,entry=en,first_yaw_gt1=hit[0] if hit else None,
            first_sent_abs_gt045=above[0] if above else None,first_effect=first,
            delayed_ms=(first-hit[0])*20 if first and hit else None,
            speed_before_edit=speed[ix,first-330,j] if first else None,
            before_sum=float(effects[0][1]['before']) if effects else None,after_sum=float(effects[0][1]['after']) if effects else None,
            applied=len(effects),hold=focus['stable_controls']))
        if ix==2:print(results[-1])
f=out/'onsets.csv'
if '--write' in sys.argv:
    with f.open('w',newline='') as h:
        wr=csv.DictWriter(h,fieldnames=list(results[0]),lineterminator='\n');wr.writeheader();wr.writerows(results)
check=rows(f.name);assert len(check)==len(results)
for a,b in zip(results,check):
    for name,value in a.items():
        if value is None:assert b[name]==''
        elif isinstance(value,str):assert value==b[name]
        else:assert abs(float(b[name])-value)<1e-7
print('Verified',len(results),'entry and intervention timelines')
