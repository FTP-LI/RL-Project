"""Static MuJoCo geometry for the saved poses. No dynamic step."""
from pathlib import Path
import mujoco as mj
import numpy as np,hashlib,json
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-feedback-head'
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
source=out.parent/'rise-knee-feedback'
meta=json.loads((source/'receipt.json').read_bytes())
assert names[11:15]==['robot/neck_pitch','robot/head_pitch','robot/head_yaw','robot/head_roll']
def state(q):
    d.qpos[:]=q
    mj.mj_normalizeQuat(m,d.qpos)
    mj.mj_fwdPosition(m,d)
    R=d.geom_xmat[gid].reshape(3,3);origin=d.geom_xpos[gid]
    heights=pts@R[2]+origin[2]
    return heights,origin.copy(),R.copy()
data={}
for t,s in meta['snapshots'].items():
    p=source/(t+'.npz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==meta['traces'][t]
    zero=min(meta['arms'][t+'-'+arm]['entry'] for arm in meta['order'][1:3])
    n=5*(zero-s['clock'])+1
    with np.load(p) as z:pair=z['sub'][1:3,:n,:21].astype(float)
    grids=[];jac=[];up=[];z0=[];quats=[]
    for a,b in pair.transpose(1,0,2):
        grid=[]
        for mask in range(16):
            q=a.copy()
            for j,f in enumerate([slice(2,3),slice(3,7),slice(12,13),slice(13,16)]):
                if mask&(1<<j):q[f]=b[f]
            grid.append(state(q)[0].min())
        grids.append(grid)
        for idx,x in enumerate((a,b)):
            h,o,R=state(x)
            np.testing.assert_allclose(h.min(),grid[15*idx],atol=1e-12,rtol=0)
            pos=o+R@pts[h.argmin()]
            jp=np.empty((3,m.nv))
            mj.mj_jac(m,d,jp,None,pos,m.geom(gid).bodyid[0])
            jac.append(jp[2]);up.append(R[2]);z0.append(o[2]);quats.append(d.qpos.copy())
    for field,y in [('grid',grids),('jac',jac),('up',up),('z0',z0),('q',quats)]:data[t+'_'+field]=np.asarray(y)
np.savez_compressed(out/'head.npz',points=pts,names=names,**data)
print('Static queries',sum(len(data[t+'_grid'])*16 for t in meta['snapshots']))
