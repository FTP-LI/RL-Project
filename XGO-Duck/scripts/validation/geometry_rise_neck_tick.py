"""Static MuJoCo geometry for the saved poses. No dynamic step."""
from pathlib import Path
import mujoco as mj
import numpy as np,hashlib,json
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-neck-tick'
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
positions=[];axes=[];origins=[];index=[]
for tag in ['297-low','297-high','439','677']:
    with np.load(out/(tag+'.npz')) as z:
        for group,(a,b) in enumerate([(0,1),(3,2)]):
            for t in range(3):
                for mask in range(16):
                    q=z['q'][a,t].copy();other=z['q'][b,t]
                    if mask&1:q[:3]=other[:3]
                    if mask&2:q[3:7]=other[3:7]
                    if mask&4:q[12]=other[12]
                    if mask&8:q[7:12]=other[7:12];q[13:]=other[13:]
                    d.qpos[:]=q
                    mj.mj_normalizeQuat(m,d.qpos)
                    mj.mj_fwdPosition(m,d)
                    axes.append(d.geom_xmat[gid,6:].copy())
                    origins.append(d.geom_xpos[gid,2]);positions.append(q)
                    index.append([tag,str(group),str(t),str(mask)])
np.savez_compressed(out/'mesh.npz',poses=positions,up=axes,z=origins,points=pts,index=index)
print('Saved',len(positions),'static head poses')
