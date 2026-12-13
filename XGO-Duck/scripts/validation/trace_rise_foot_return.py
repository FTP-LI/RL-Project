"""Check the contact sensor and the collision geometry at the same saved pose without taking a step."""
from pathlib import Path
import numpy as np,mujoco as mj
import csv,hashlib,json
root=Path(__file__).resolve().parents[2]
cfg=json.loads((root/'configs/experiments/rise_foot_return.json').read_bytes())
out=root/'records/reports/rise-foot-return'
src=root/'records/evaluations/rise-early-integral'
def check(f,h):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h
    return f
for key,h in cfg['source'].items():check(root/key,h)
branches=json.loads((src/'collection.json').read_bytes())['branches']
with (out.parent/'rise-yaw-window/events.csv').open() as f:events=list(csv.DictReader(f))
rows=[]
def save(name,items):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0],lineterminator='\n')
        w.writeheader()
        w.writerows(items)
hashes={}
for role,b in branches.items():
    folder=src/role
    f=folder/'pivot-journal/native-planner.mjb'
    hashes[role]=hashlib.sha256(f.read_bytes()).hexdigest()
    model=mj.MjModel.from_binary_path(str(f))
    assert model.geom(0).name=='terrain' and model.geom_type[0]==mj.mjtGeom.mjGEOM_PLANE
    d=mj.MjData(model)
    vertices={}
    for j,name in [(12,'robot/left_foot_collision'),(30,'robot/right_foot_collision')]:
        assert model.geom(j).name==name and model.geom_type[j]==mj.mjtGeom.mjGEOM_MESH
        assert model.geom_gap[j]==model.geom_margin[j]==0.
        obj=model.geom_dataid[j]
        a=model.mesh_vertadr[obj]
        vertices[j]=model.mesh_vert[a:a+model.mesh_vertnum[obj]].astype(float)
    with np.load(check(folder/'endpoint-contact.npz',b['contact_sha256'])) as z:
        flags=z['fresh'];cached=z['cached'];points=z['constraint_points']
        np.testing.assert_array_equal(flags,points>0)
        np.testing.assert_array_equal(z['control'],np.arange(601))
    chunks=[f for f in b['chunks'] if 301<=f['first']<=401]
    signals={}
    for block in chunks:
        with np.load(check(folder/block['file'],block['sha256'])) as z:
            for key in ['qpos','original_feet','angular_velocity','head_contact']:
                signals.setdefault(key,[]).append(z[key][:,cfg['worlds']])
    data={k:np.concatenate(v) for k,v in signals.items()}
    for i,w in enumerate(cfg['worlds']):
        event=next(x for x in events if x['role']==role and int(x['world'])==w)
        entry=int(event['entry'])
        for k in range(entry-5,entry+81):
            q=data['qpos'][k-301,i]
            d.qpos[:]=q
            mj.mj_kinematics(model,d)
            mj.mj_fwdPosition(model,d)
            assert abs(d.geom_xpos[0,2])<1e-10 and d.geom_xmat[0,-1]>.999999
            np.testing.assert_array_equal(data['original_feet'][k-301,i],cached[k,w,2:])
            assert bool(data['head_contact'][k-301,i])==bool(cached[k,w,1])
            tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[4:6].astype(float)**2).sum(),-1,1)))
            xyz=data['angular_velocity'][k-301,i]
            row=dict(role=role,world=w,k=k,offset=k-entry,head=int(flags[k,w,1]),tilt_deg=tilt,speed=np.linalg.norm(xyz),wz=xyz[2])
            for j,label,sensor in [(12,'left',2),(30,'right',3)]:
                z=vertices[j]@d.geom_xmat[j].reshape(3,3)[2]+d.geom_xpos[j,2]
                row[label+'_mm']=float(z.min()*1000)
                row[label+'_points']=points[k,w,sensor]
                row[label+'_fresh']=int(flags[k,w,sensor])
                row[label+'_cached']=int(cached[k,w,sensor])
            rows.append(row)
save('contact.csv',rows)
(out/'geometry.json').write_text(json.dumps(hashes,indent=2)+'\n')
print('rows',len(rows),'cached differences',sum(x[s+'_cached']!=x[s+'_fresh'] for x in rows for s in ('left','right')))

from recount_rise_foot_return import summarize
save('events.csv',summarize())
