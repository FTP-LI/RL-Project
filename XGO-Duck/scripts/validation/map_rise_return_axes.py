"""Compute exact centroidal angular momentum and trunk-rate partition on recorded poses."""
from pathlib import Path
import numpy as np
import mujoco as mj
import hashlib,json
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-return-axes'
path=base/'records/evaluations/rise-hip-slew/entry-wait/pivot-journal/native-planner.mjb'
assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((base/'configs/experiments/rise_yaw_momentum.json').read_bytes())['model_sha256']
m=mj.MjModel.from_binary_path(str(path));d=mj.MjData(m)
root=m.body('robot/trunk_base').id
joint_names=[m.joint(i).name.split('/')[-1] for i in range(1,m.njnt)]
assert joint_names==json.loads((base/'configs/experiments/rise_return_axes.json').read_bytes())['joint_names']
with np.load(out/'paths.npz') as z:q=z['qpos'];v=z['qvel']
A=np.empty((3,m.nv))
rows=[]
for p,s in zip(q.reshape(-1,m.nq),v.reshape(-1,m.nv)):
    d.qpos[:]=p;d.qvel[:]=s;mj.mj_normalizeQuat(m,d.qpos)
    mj.mj_forward(m,d);mj.mj_subtreeVel(m,d)
    mj.mj_angmomMat(m,d,A,root)
    H=d.subtree_angmom[root];R=d.xmat[root].reshape(3,3)
    np.testing.assert_allclose(A@s,H,atol=1e-9)
    I=A[:,3:6]@R.T
    np.testing.assert_allclose(I,I.T,atol=1e-10)
    inv=np.linalg.inv(I)
    rows.append(np.r_[H[2]*1000,(inv@H)[2],-(inv@A[:,6:])[2],A[2]])
np.savez_compressed(out/'momentum.npz',values=np.array(rows).reshape(*q.shape[:-1],-1))
print('MuJoCo centroidal momenta and inertia matrices verified',len(rows))
