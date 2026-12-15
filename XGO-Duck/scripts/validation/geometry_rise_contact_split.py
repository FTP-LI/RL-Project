"""Static MuJoCo geometry for the saved poses. No dynamic step."""
from pathlib import Path
import mujoco as mj
import numpy as np,hashlib,json
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-contact-split'
model=root/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
spec=json.loads((root/'configs/experiments/rise_wait_pair.json').read_bytes())
assert hashlib.sha256(model.read_bytes()).hexdigest()==spec['model_hash']
m=mj.MjModel.from_binary_path(str(model))
d=mj.MjData(m)
gid=m.geom('robot/head_collision').id
assert gid==20 and m.geom(0).type[0]==mj.mjtGeom.mjGEOM_PLANE and m.geom(0).pos[2]==0
mesh=m.mesh(m.geom(gid).dataid[0])
pts=m.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0]+mesh.vertnum[0]].astype(float)
names=['root_x','root_y','root_z','rotation_x','rotation_y','rotation_z']+[m.joint(i).name for i in range(1,m.njnt)]
assert len(names)==m.nv
poses=[];jac=[];up=[];z0=[]
for i in range(1,5):
    with np.load(out/f'repeat-{i}.npz') as z:
        for tag in ['start']+['post'+str(n) for n in range(10)]:
            d.qpos[:]=z[tag+'_qpos']
            mj.mj_normalizeQuat(m,d.qpos)
            mj.mj_fwdPosition(m,d)
            vz=d.geom_xmat[gid,6:]
            j=int(np.argmin(pts@vz))
            pos=d.geom_xpos[gid]+d.geom_xmat[gid].reshape(3,3)@pts[j]
            jp=np.empty((3,m.nv))
            mj.mj_jac(m,d,jp,None,pos,m.geom(gid).bodyid[0])
            poses.append(d.qpos.copy());jac.append(jp[2]);up.append(vz.copy());z0.append(d.geom_xpos[gid,2])
np.savez_compressed(out/'head.npz',q=poses,points=pts,jac=jac,up=up,z0=z0,names=names)
print(gid,names,len(poses))
