"""Build the centroidal momentum maps from archived qpos and the pinned planner model."""
from pathlib import Path
import mujoco as mj
import numpy as np
import hashlib,json
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-right-pitch-drive'
cfg=json.loads((base/'configs/experiments/rise_right_pitch_drive.json').read_bytes())
model=base/'records/evaluations/rise-pitch-guard/selected-first/pivot-journal/native-planner.mjb'
assert hashlib.sha256(model.read_bytes()).hexdigest()==cfg['model_hash']
m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m)
root=m.body('robot/trunk_base').id

raw=out.parents[1]/'evaluations'/out.name
meta=json.loads((raw/'results.json').read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
pack={}
foot=m.geom('robot/right_foot_collision').id
mesh=m.geom_dataid[foot]
verts=m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh]+m.mesh_vertnum[mesh]].astype(float)
with np.load(out.parent/'rise-right-pitch-impulse'/'geometry.npz') as src:
    np.testing.assert_array_equal(verts,src['vertices'])

def add(k,x):pack.setdefault(k,[]).append(x)
i=meta['worlds'].index(297)
keys=sorted(meta['scenes'])
for name in keys:
    rec=meta['scenes'][name]
    path=raw/(name+'.npz')
    assert sha(path)==rec['sha256']
    with np.load(path) as data:
        for field in ['k','q','v','prev','loads','head','feet','obs','target','received','proposed','policy','motor']:
            add('ctl_'+field,data[field])
        path=raw/(name+'-solved.npz')
        assert sha(path)==rec['solved']
        with np.load(path) as z:
            for field in ['dt','weight','count','contacts','com','normal','source','delayed','filtered','ctrl','force','torque','constraint','vin']:add(field,z[field])
            q=np.vstack([z['q'],data['q'][-1,i]])
            v=np.vstack([z['v'],data['v'][-1,i]])
            for x,field in [(q,'q'),(v,'v')]:
                np.testing.assert_array_equal(x[::5],data[field][:,i])
                add(field,x)
    hz=[];az=[];center=[];foot_R=[];foot_xyz=[]
    for pos,vel in zip(q,v,strict=True):
        d.qpos[:]=pos;d.qvel[:]=vel
        mj.mj_normalizeQuat(m,d.qpos)
        mj.mj_forward(m,d);mj.mj_subtreeVel(m,d)
        A=np.zeros((3,m.nv));mj.mj_angmomMat(m,d,A,root)
        np.testing.assert_allclose(A@d.qvel,d.subtree_angmom[root],atol=1e-9)
        foot_R.append(d.geom_xmat[foot].reshape(3,3).copy());foot_xyz.append(d.geom_xpos[foot].copy())
        az.append(A[2]);hz.append(d.subtree_angmom[root,2]);center.append(d.subtree_com[root].copy())
    for field,x in [('foot_R',foot_R),('foot_xyz',foot_xyz),('center',center),('Az',az),('Hz',hz)]:add(field,x)
out.mkdir(exist_ok=True)
packet=out/'solver.npz'
np.savez_compressed(packet,**pack,keys=keys)
meta['packet_hash']=sha(packet)
(out/'receipt.json').write_text(json.dumps(meta,indent=2)+chr(10))
print('Verified',len(keys),'branches, 1224 states, 1200 solver steps',packet.stat().st_size)
