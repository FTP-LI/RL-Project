"""Save solver data together with MuJoCo's independent angular momentum maps."""
from pathlib import Path
import mujoco as mj
import numpy as np
import hashlib,json
base=Path(__file__).resolve().parents[2]
import sys
stage='rise-right-roll' if '--right-roll' in sys.argv else 'rise-yaw-impulse'
out=base/'records/reports'/stage
cfg=json.loads((base/'configs/experiments/rise_yaw_momentum.json').read_bytes())
model=base/'records/evaluations/rise-hip-slew/entry-wait/pivot-journal/native-planner.mjb'
assert hashlib.sha256(model.read_bytes()).hexdigest()==cfg['model_sha256']
m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m)
root=m.body('robot/trunk_base').id
with np.load(base/'records/evaluations'/stage/'solved.npz') as z:data=dict(z)
M=[];H=[];C=[]
for q,v in zip(data['q'].reshape(-1,m.nq),data['v'].reshape(-1,m.nv)):
    d.qpos[:]=q;d.qvel[:]=v
    mj.mj_normalizeQuat(m,d.qpos)
    mj.mj_forward(m,d);mj.mj_subtreeVel(m,d)
    A=np.zeros((3,m.nv));mj.mj_angmomMat(m,d,A,root)
    np.testing.assert_allclose(A@d.qvel,d.subtree_angmom[root],atol=1e-9)
    M.append(A[2]);H.append(d.subtree_angmom[root,2]);C.append(d.subtree_com[root].copy())
data['contacts']=data['contacts'][:,:,:int(data['count'].max())]
np.savez_compressed(out/'solver.npz',**data,Az=np.array(M).reshape(3,250,-1),Hz=np.array(H).reshape(3,250),center=np.array(C).reshape(3,250,3))
print('Substeps',len(H),'max center discrepancy',np.max(abs(data['com'].reshape(-1,3)-C)))
