"""Measure responses in each solver step around the first effective hip-only motor request."""
from pathlib import Path
import csv,sys,json,numpy as np
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-pitch-only'
def readrows(file):
    with (out/file).open() as f:return list(csv.DictReader(f))
def check(file,items):
    if '--extract' in sys.argv:
        with (out/file).open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=items[0],lineterminator='\n')
            wr.writeheader();wr.writerows(items)
    for a,b in zip(readrows(file),items,strict=True):
        for k,v in b.items():
            if isinstance(v,float):assert abs(v-float(a[k]))<1e-6
            else:assert str(v)==a[k]
with np.load(out/'handoff-traces.npz') as f:tr=dict(f)
roles=tr['roles'].tolist();ids=tr['worlds'].tolist()
dest=out/'response.npz'
if '--extract' in sys.argv:
    from review_standing_transfer_repeatability import verified,read
    node=read(root/'project.json')['goal_execution']['rise_pitch_only']
    path=verified(root/node['collection'],node['collection_sha256']);data=read(path)
    stack=[]
    for role in roles:
        h=data['branches'][role]['substeps']
        with np.load(verified(path.parent/role/'substeps.npz',h)) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            stack.append(dict(torque=z['qfrc_actuator'][:,:,8],pitch=z['pre_qpos'][:,:,9],
              speed=z['pre_qvel'][:,:,8],angular=z['pre_qvel'][:,:,3:6],load=z['post_bw'][:,:,1:]))
    np.savez_compressed(dest,**{k:np.stack([d[k] for d in stack]) for k in stack[0]})
with np.load(dest) as z:p=dict(z)
np.testing.assert_array_equal(p['pitch'][:,::5],tr['q'][:,:-1,:,9])
np.testing.assert_array_equal(p['speed'][:,::5],tr['v'][:,:-1,:,8])
np.testing.assert_array_equal(p['angular'][:,::5],tr['v'][:,:-1,:,3:6])
# Contact is solved from the pre-integration pose, then refreshed before a new control.
assert np.isfinite(p['load']).all() and p['load'].shape==(3,440,10,3)
np.testing.assert_array_less(-1.e-5,p['load'])
rows=[];paths=[]
effects={(int(r['world']),int(r['k'])):r for r in readrows('effects.csv') if r['role']==roles[-1]}
for hand in readrows('handoff.csv'):
    if not hand['first_effect']:continue
    w=int(hand['world']);h=ids.index(w);k=int(hand['first_effect'])
    s=(k-342)*5
    diff=float(effects[w,k]['pitch_motor'])-float(effects[w,k]['pitch_reference'])
    assert abs(diff)>2e-5
    cut=slice(s-5,s+96)
    body=np.linalg.norm(p['angular'][:,cut,h].astype(float),axis=-1)
    signals=dict(hip=p['pitch'][:,cut,h],hip_rate=p['speed'][:,cut,h],
                 hip_torque=p['torque'][:,cut,h],trunk=body,head=p['load'][:,cut,h,0],
                 left=p['load'][:,cut,h,1],right=p['load'][:,cut,h,2])
    times=np.arange(-20,384,4)
    assert body.shape==(3,len(times))
    for i,role in enumerate(roles):
        for j,t in enumerate(times):
            rows.append(dict(world=w,role=role,first=k,ms=int(t),**{a:float(x[i,j]) for a,x in signals.items()}))
    summary=dict(world=w,k=k,delta=diff)
    for key,limit in [('hip',.001),('hip_rate',.1),('trunk',.1),('head',.05),('left',.05),('right',.05)]:
        a,b,c=signals[key].astype(float)
        outside=np.maximum(c-np.maximum(a,b),np.minimum(a,b)-c)
        idx=np.flatnonzero((outside>abs(a-b))&(outside>=limit))
        summary[key]=int(times[idx[0]]) if len(idx) else ''
    paths.append(summary)
check('response.csv',rows);check('response-onsets.csv',paths)
print('Verified',len(rows),'4ms responses and',len(paths),'onset groups')
