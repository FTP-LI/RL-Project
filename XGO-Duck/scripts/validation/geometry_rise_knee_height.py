"""Exact geometric split of base height using the two recorded sole heights and leg kinematics."""
import csv,json,hashlib,itertools,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2];out=base/'records/reports/rise-knee-height'
with np.load(out.parent/'rise-blend-ramp/handoff-traces.npz') as z:a=dict(z)
with (out/'events.csv').open() as h:events=list(csv.DictReader(h))
assert len(events)==24
f=out/'soles.npz'
if '--geometry' in sys.argv:
    import mujoco as mj
    file=base/'records/evaluations/rise-blend-ramp/selected-first/pivot-journal/native-planner.mjb'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads((base/'configs/experiments/stand_head_clearance.json').read_bytes())['model']
    model=mj.MjModel.from_binary_path(str(file));d=mj.MjData(model)
    ids=[model.geom('robot/'+key+'_collision').id for key in ('left_foot','right_foot')]
    points=np.empty((24,16,2,3))
else:
    with np.load(f) as z:points=z['points']
items=[]
groups=[[3,4,5,6],[7,8,9,16,17,18],[10,19],[11,20]]
def rnd(x):return round(float(x),6)
for idx,row in enumerate(events):
    i=list(a['roles']).index(row['role']);j=list(a['worlds']).index(int(row['world']));k=int(row['entry'])-341
    initial,last=a['q'][i,[k,k+2],j].astype(float)
    feet=a['bw'][i,k:k+3,j,1:]
    height=[]
    for mask in range(16):
        pose=initial.copy()
        for key,fields in enumerate(groups):
            if mask&(1<<key):pose[fields]=last[fields]
        s,x,y,z=pose[3:7]/np.linalg.norm(pose[3:7])
        up=np.array([2*(x*z-s*y),2*(s*x+y*z),1-2*(x*x+y*y)])
        if '--geometry' in sys.argv:
            d.qpos[:7]=[0,0,0,1,0,0,0];d.qpos[7:]=pose[7:]
            mj.mj_fwdPosition(model,d)
            for foot,g in enumerate(ids):
                mesh=model.geom_dataid[g];start=model.mesh_vertadr[mesh];size=model.mesh_vertnum[mesh]
                assert mesh>=0 and size>0
                verts=model.mesh_vert[start:start+size];rot=d.geom_xmat[g].reshape(3,3)
                pt=verts[np.argmin(verts@(rot.T@up))]
                points[idx,mask,foot]=d.geom_xpos[g]+rot@pt
        height.append((points[idx,mask]@up)*1000)
    parts=np.zeros((4,2))
    for order in itertools.permutations(range(4)):
        n=0
        for key in order:
            m=n|(1<<key)
            parts[key]+=(height[n]-height[m])/24;n=m
    delta=(last[2]-initial[2])*1000
    foot_delta=delta+height[15]-height[0]
    np.testing.assert_allclose(foot_delta+parts.sum(0),[delta]*2,atol=1e-9,rtol=0)
    assert abs(delta-float(row['height_40']))<1e-6
    items.append(dict(role=row['role'],world=row['world'],entry=row['entry'],min_foot_bw=rnd(feet.min()),
        rotation_mm=rnd(parts[0].mean()),hip_mm=rnd(parts[1].mean()),knee_mm=rnd(parts[2].mean()),ankle_mm=rnd(parts[3].mean()),
        sole_mm=rnd(foot_delta.mean()),total_mm=rnd(delta),knee_left_mm=rnd(parts[2,0]),knee_right_mm=rnd(parts[2,1])))
if '--geometry' in sys.argv:np.savez_compressed(f,points=points)
if '--write' in sys.argv:
    with (out/'height.csv').open('w',newline='') as h:
        wr=csv.DictWriter(h,fieldnames=list(items[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(items)
with (out/'height.csv').open() as h:saved=list(csv.DictReader(h))
assert len(saved)==len(items)
for row,actual in zip(saved,items):
    assert row['role']==actual['role']
    for key in actual.keys()-{'role'}:assert abs(float(row[key])-float(actual[key]))<1.1e-6,key
print('Verified 24 height changes via both feet, all 24 substitution orders per case')
