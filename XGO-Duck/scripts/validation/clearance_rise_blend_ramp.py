"""Decompose actual clearance using all six orders of attitude, neck and head substitution."""
import csv,sys,json,hashlib,itertools
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[2];out=base/'records/reports/rise-blend-ramp'
def table(x):
    with (out/x).open() as h:return list(csv.DictReader(h))
def rnd(value):return round(float(value),6)
events=[x for x in table('handoff.csv') if x['entry']]
assert len(events)==24
with np.load(out/'handoff-traces.npz') as z:a=dict(z)
with np.load(out/'blend.npz') as z:pack=z['pack'];names=z['names']
np.testing.assert_array_equal(names[[3,5,6,7,8,12]],['left_knee','neck_pitch','head_pitch','head_yaw','head_roll','right_knee'])
gate=table('gate.csv')
f=out/'head-points.npz'
if '--geometry' in sys.argv:
    import mujoco as mj
    model=base/'records/evaluations/rise-blend-ramp/selected-first/pivot-journal/native-planner.mjb'
    assert hashlib.sha256(model.read_bytes()).hexdigest()==json.loads((base/'configs/experiments/stand_head_clearance.json').read_bytes())['model']
    m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m)
    g=m.geom('robot/head_collision').id
    assert m.geom_bodyid[g]==m.body('robot/jaw_soft').id
    mesh=m.geom_dataid[g];start=m.mesh_vertadr[mesh];size=m.mesh_vertnum[mesh]
    assert mesh>=0 and size>0
    verts=m.mesh_vert[start:start+size]
    pts=np.empty((24,2,8,3))
else:
    with np.load(f) as z:pts=z['points']
rows=[]
for idx,r in enumerate(events):
    k=int(r['entry']);w=int(r['world']);role=r['role']
    i=list(a['roles']).index(role);j=list(a['worlds']).index(w)
    u=next(n for n,v in enumerate(gate) if v['role']==role and int(v['world'])==w)
    initial=a['q'][i,k-341,j].astype(float)
    for h in [1,2]:
        last=a['q'][i,k+h-341,j].astype(float)
        changes=last-initial
        values=[]
        for mask in range(8):
            pose=initial.copy()
            if mask&1:pose[3:7]=last[3:7]
            if mask&2:pose[12]=last[12]
            if mask&4:pose[13:16]=last[13:16]
            s,x,y,z=pose[3:7]/np.linalg.norm(pose[3:7])
            up=np.array([2*(x*z-s*y),2*(s*x+y*z),1-2*(x*x+y*y)])
            if '--geometry' in sys.argv:
                d.qpos[:7]=[0,0,0,1,0,0,0];d.qpos[7:]=pose[7:]
                mj.mj_fwdPosition(m,d)
                rot=d.geom_xmat[g].reshape(3,3)
                vertex=verts[np.argmin(verts@(rot.T@up))]
                pts[idx,h-1,mask]=d.geom_xpos[g]+rot@vertex
            values.append(1000*float(pts[idx,h-1,mask]@up))
        parts=np.zeros(3)
        for order in itertools.permutations(range(3)):
            m0=0
            for key in order:
                new=m0|(1<<key);parts[key]+=(values[new]-values[m0])/6;m0=new
        begin=values[0]+initial[2]*1000;end=values[7]+last[2]*1000
        assert abs(begin+changes[2]*1000+sum(parts)-end)<1e-8
        diff=pack[u,4]-pack[u,5]
        bw=a['bw'][i,k+h-341,j]
        rows.append(dict(role=role,world=w,entry=k,k=k+h,offset=h,initial_mm=rnd(begin),final_mm=rnd(end),
            base_mm=rnd(changes[2]*1000),rotation_mm=rnd(parts[0]),neck_mm=rnd(parts[1]),head_mm=rnd(parts[2]),
            head_bw=rnd(bw[0]),left_bw=rnd(bw[1]),right_bw=rnd(bw[2]),
            neck_cmd_delta=rnd(diff[5]),left_knee_cmd_delta=rnd(diff[3]),right_knee_cmd_delta=rnd(diff[12]),
            neck_motion=rnd(changes[12]),left_knee_motion=rnd(changes[10]),right_knee_motion=rnd(changes[19])))
if '--geometry' in sys.argv:np.savez_compressed(f,points=pts)
if '--write' in sys.argv:
    with (out/'head.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
saved=table('head.csv')
assert len(saved)==48
for left,right in zip(rows,saved):
    assert left['role']==right['role']
    for key in left.keys()-{'role'}:assert abs(float(left[key])-float(right[key]))<1.1e-6,key
for role in a['roles']:
    rows1=[v for v in rows if v['role']==role]
    print(role,len(set(v['world'] for v in rows1 if v['head_bw']>0)),'of 8 with renewed head force')
print('Verified 48 clearance decompositions and',sum((r['head_bw']>0)==(r['final_mm']<=0) for r in rows),'force/sign matches')
