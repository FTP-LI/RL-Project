"""Build the centroidal momentum maps from archived qpos and the pinned planner model."""
from pathlib import Path
import mujoco as mj
import numpy as np
import hashlib,json
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-right-pitch-momentum'
cfg=json.loads((base/'configs/experiments/rise_right_pitch_momentum.json').read_bytes())
model=base/'records/evaluations/rise-pitch-guard/selected-first/pivot-journal/native-planner.mjb'
assert hashlib.sha256(model.read_bytes()).hexdigest()==cfg['model_sha256']
m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m)
root=m.body('robot/trunk_base').id
names=[m.joint(i).name.split('/')[-1] for i in range(1,m.njnt)]
assert names[0]=='left_hip_yaw' and names[9]=='right_hip_yaw'
assert m.nv==20 and list(m.jnt_dofadr[1:])==list(range(6,20))
M=[];R=[];H=[]
src=out.parent/'rise-right-pitch-response'
receipt=json.loads((src/'receipt.json').read_bytes())
idx=receipt['worlds'].index(297)
path=src/'states.npz'
assert hashlib.sha256(path.read_bytes()).hexdigest()==cfg['packet_hash']==receipt['packet_hash']
keys=sorted(receipt['scenes'])
with np.load(path) as z:
    for key in keys:
        for q,v in zip(z[key+'_q'][:,idx],z[key+'_v'][:,idx],strict=True):
            d.qpos[:]=q;d.qvel[:]=v
            mj.mj_normalizeQuat(m,d.qpos)
            mj.mj_forward(m,d);mj.mj_subtreeVel(m,d)
            A=np.zeros((3,m.nv));mj.mj_angmomMat(m,d,A,root)
            np.testing.assert_allclose(A@d.qvel,d.subtree_angmom[root],atol=1e-9)
            M.append(A);R.append(d.xmat[root].reshape(3,3).copy());H.append(d.subtree_angmom[root].copy())
np.savez_compressed(out/'maps.npz',mat=M,rotation=R,total=H,names=names,keys=keys)
print('Mapped',len(M),'poses',names)
