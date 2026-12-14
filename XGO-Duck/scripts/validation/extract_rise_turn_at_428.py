"""Build the centroidal momentum maps from archived qpos and the pinned planner model."""
from pathlib import Path
import mujoco as mj
import numpy as np
import hashlib,json
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-turn-at-428'
cfg=json.loads((base/'configs/experiments/rise_turn_at_428.json').read_bytes())
model=base/'records/evaluations/rise-hip-slew/entry-wait/pivot-journal/native-planner.mjb'
assert hashlib.sha256(model.read_bytes()).hexdigest()==cfg['model_sha256']
m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m)
root=m.body('robot/trunk_base').id
names=[m.joint(i).name.split('/')[-1] for i in range(1,m.njnt)]
assert names[0]=='left_hip_yaw' and names[9]=='right_hip_yaw'
assert m.nv==20 and list(m.jnt_dofadr[1:])==list(range(6,20))
src=base/'records/evaluations'/cfg['source']
def checked(path,sha):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    return path
rec=json.loads(checked(src/'collection.json',cfg['source_sha256']).read_bytes())
arrays=[]
for role in cfg['roles']:
    with np.load(checked(src/role/'substeps.npz',rec['branches'][role]['substeps'])) as z:
        ix=[z['ids'].tolist().index(w) for w in cfg['worlds']]
        data={}
        for k,f in [('q','qpos'),('v','qvel')]:
            np.testing.assert_array_equal(z['pre_'+f][1:],z['post_'+f][:-1])
            data[k]=np.concatenate([z['pre_'+f][:1],z['post_'+f]])[:,ix].transpose(1,0,2)
        for k,f in [('act','qfrc_actuator'),('constraint','qfrc_constraint'),('u','target'),('bw','post_bw')]:
            data[k]=z[f][:,ix].transpose(1,0,2)
        arrays.append(data)
data={k:np.stack([item[k] for item in arrays]) for k in arrays[0]}
# Reconstruct the centroidal maps only. Use the recorded GPU constraint wrench.
M=[];R=[];H=[];C=[]
for q,v in zip(data['q'].reshape(-1,m.nq),data['v'].reshape(-1,m.nv)):
    d.qpos[:]=q;d.qvel[:]=v
    mj.mj_normalizeQuat(m,d.qpos)
    mj.mj_forward(m,d);mj.mj_subtreeVel(m,d)
    A=np.zeros((3,m.nv));mj.mj_angmomMat(m,d,A,root)
    np.testing.assert_allclose(A@d.qvel,d.subtree_angmom[root],atol=1e-9)
    M.append(A);R.append(d.xmat[root].reshape(3,3).copy());H.append(d.subtree_angmom[root].copy())
    C.append(d.subtree_com[root].copy())
np.savez_compressed(out/'turn.npz',mat=M,rotation=R,total=H,com=C,names=names,**data)
print('Mapped',len(M),'poses',names)
