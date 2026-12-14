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
# Evaluate every vertex in the archived collision mesh in the plane frame.
foot=m.geom('robot/right_foot_collision').id
plane=np.flatnonzero(m.geom_type==mj.mjtGeom.mjGEOM_PLANE).item()
mesh=m.geom_dataid[foot]
assert m.geom_type[foot]==mj.mjtGeom.mjGEOM_MESH
start=m.mesh_vertadr[mesh]
verts=m.mesh_vert[start:start+m.mesh_vertnum[mesh]].astype(float)
with np.load(out/'solver.npz') as z:
    q=z['q']
height=[];direction=[];center=[]
for pos in q.reshape(-1,m.nq):
    d.qpos[:]=pos
    mj.mj_normalizeQuat(m,d.qpos);mj.mj_forward(m,d)
    n=d.geom_xmat[plane].reshape(3,3)[:,2]
    np.testing.assert_allclose(n,[0,0,1])
    height.append((d.geom_xpos[foot]-d.geom_xpos[plane])@n)
    direction.append(n@d.geom_xmat[foot].reshape(3,3))
    center.append(d.subtree_com[root].copy())
np.savez_compressed(out/'geometry.npz',vertices=verts,normal=direction,origin=height,center=center)
print('Mesh points',len(verts),'plane',d.geom_xpos[plane])
