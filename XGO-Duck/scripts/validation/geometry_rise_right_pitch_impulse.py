"""Compute the collision mesh pose and angular Jacobian from archived qpos and the pinned planner model."""
from pathlib import Path
import mujoco as mj
import numpy as np
import hashlib,json
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-right-pitch-impulse'
cfg=json.loads((base/'configs/experiments/rise_right_pitch_impulse.json').read_bytes())
model=base/'records/evaluations/rise-pitch-guard/selected-first/pivot-journal/native-planner.mjb'
assert hashlib.sha256(model.read_bytes()).hexdigest()==cfg['model_hash']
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
omega=[];jac=[]
assert [m.joint(k).name.split("/")[-1] for k in range(10,15)]==["right_hip_yaw","right_hip_roll","right_hip_pitch","right_knee","right_ankle"]
orig=[];rot=[];height=[];direction=[];center=[]
for pos in q.reshape(-1,m.nq):
    d.qpos[:]=pos
    mj.mj_normalizeQuat(m,d.qpos);mj.mj_forward(m,d)
    n=d.geom_xmat[plane].reshape(3,3)[:,2]
    np.testing.assert_allclose(n,[0,0,1])
    orig.append(d.geom_xpos[foot]-d.geom_xpos[plane]);rot.append(d.geom_xmat[foot].reshape(3,3).copy())
    J=np.empty((3,m.nv));mj.mj_jacGeom(m,d,None,J,foot)
    jac.append(J)
    height.append((d.geom_xpos[foot]-d.geom_xpos[plane])@n)
    direction.append(n@d.geom_xmat[foot].reshape(3,3))
    center.append(d.subtree_com[root].copy())
np.savez_compressed(out/'geometry.npz',jac=jac,xyz=orig,R=rot,vertices=verts,normal=direction,origin=height,center=center)
print('Mesh points',len(verts),'plane',d.geom_xpos[plane])
