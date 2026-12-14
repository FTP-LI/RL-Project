"""Recover foot frame and spatial Jacobian at the exact saved solver inputs."""
from pathlib import Path
import json,hashlib
import numpy as np
import mujoco as mj
base=Path(__file__).resolve().parents[2]
import sys
comparison='--right-roll' in sys.argv
out=base/'records/reports'/('rise-right-roll' if comparison else 'rise-right-edge')
src=out if comparison else out.parent/'rise-yaw-impulse'
cfg=json.loads((base/'configs/experiments/rise_right_edge.json').read_bytes())
for path,digest in cfg['sources'].items():
    assert hashlib.sha256((base/path).read_bytes()).hexdigest()==digest
model=base/'records/evaluations/rise-hip-slew/entry-wait/pivot-journal/native-planner.mjb'
assert hashlib.sha256(model.read_bytes()).hexdigest()==json.loads((base/'configs/experiments/rise_yaw_momentum.json').read_bytes())['model_sha256']
m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m)
foot=m.geom('robot/right_foot_collision').id
with np.load(src/'solver.npz') as z:q=z['q'];v=z['v']
frames=[]
for pos,vel in zip(q.reshape(-1,m.nq),v.reshape(-1,m.nv)):
    d.qpos[:]=pos;d.qvel[:]=vel
    mj.mj_normalizeQuat(m,d.qpos);mj.mj_forward(m,d)
    J=np.zeros((6,m.nv))
    mj.mj_jacGeom(m,d,J[3:],J[:3],foot)
    w=np.zeros(6)
    mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_GEOM,foot,w,0)
    np.testing.assert_allclose(w,J@vel,atol=1e-10)
    frames.append((d.geom_xpos[foot].copy(),d.geom_xmat[foot].reshape(3,3).copy(),J,w))
names=['vx','vy','vz','wx','wy','wz']+[m.joint(i).name.split('/')[-1] for i in range(1,m.njnt)]
np.savez_compressed(out/'foot.npz',names=names,**{k:np.stack(arr) for k,arr in zip(['origin','rotation','jac','motion'],zip(*frames))})
print('Verified',len(frames),'spatial velocities',names)
