"""Build the centroidal momentum maps from archived qpos and the pinned planner model."""
from pathlib import Path
import mujoco as mj
import numpy as np
import hashlib,json
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-yaw-momentum'
cfg=json.loads((base/'configs/experiments/rise_yaw_momentum.json').read_bytes())
model=base/'records/evaluations/rise-hip-slew/entry-wait/pivot-journal/native-planner.mjb'
assert hashlib.sha256(model.read_bytes()).hexdigest()==cfg['model_sha256']
m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m)
root=m.body('robot/trunk_base').id
names=[m.joint(i).name.split('/')[-1] for i in range(1,m.njnt)]
assert names[0]=='left_hip_yaw' and names[9]=='right_hip_yaw'
assert m.nv==20 and list(m.jnt_dofadr[1:])==list(range(6,20))
M=[];R=[];H=[]
for stage in ['rise-slew-fork','rise-yaw-fork']:
    path=out.parent/stage/'states.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg['sources'][path.relative_to(base).as_posix()]
    with np.load(path) as z:
        for q,v in zip(z['q'].reshape(-1,m.nq),z['v'].reshape(-1,m.nv)):
            d.qpos[:]=q;d.qvel[:]=v
            mj.mj_normalizeQuat(m,d.qpos)
            mj.mj_forward(m,d);mj.mj_subtreeVel(m,d)
            A=np.zeros((3,m.nv));mj.mj_angmomMat(m,d,A,root)
            np.testing.assert_allclose(A@d.qvel,d.subtree_angmom[root],atol=1e-9)
            M.append(A);R.append(d.xmat[root].reshape(3,3).copy());H.append(d.subtree_angmom[root].copy())
np.savez_compressed(out/'maps.npz',mat=M,rotation=R,total=H,names=names)
print('Mapped',len(M),'poses',names)
