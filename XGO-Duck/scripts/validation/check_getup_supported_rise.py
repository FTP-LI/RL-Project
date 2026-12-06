"""Test whether the supported pivot endpoint can reach the scored standing height with fixed feet."""
import json
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from mjlab.scene import Scene
from check_getup_planted_shift import ROOT,configured,save

OUT=ROOT/'records/reports/getup-planted-pivot'


def rise(model,data,ref,addresses,height):
    ids=[model.geom('robot/'+name+'_collision').id for name in ('left_foot','right_foot','head')]
    root=model.body('robot/trunk_base').id
    meshes=[]
    for g in ids:
        i=model.geom_dataid[g];a=model.mesh_vertadr[i];meshes.append(model.mesh_vert[a:a+model.mesh_vertnum[i]].copy())
    def vertices(i):
        g=ids[i];return meshes[i]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
    data.qpos[:]=ref;mujoco.mj_forward(model,data)
    start_pos=data.geom_xpos[ids[:2]].copy();start_mat=data.geom_xmat[ids[:2]].reshape(2,3,3).copy()
    initial_height=float(data.qpos[2]);initial_com=data.subtree_com[root,:2].copy()
    low=[vertices(i) for i in range(2)];xy=np.concatenate([v[v[:,2]<=v[:,2].min()+.001,:2] for v in low])
    hull=ConvexHull(xy);centroid=xy[hull.vertices].mean(0);start_head=vertices(2)[:,2].min()
    initial_up=data.xmat[root].reshape(3,3)[:,2].copy()
    bound=np.full(model.nv,np.pi);bound[:3]=.12;bound[3:6]=1.3
    lo,hi=-bound,bound.copy()
    for j in range(1,model.njnt):
        dof=model.jnt_dofadr[j];a=model.jnt_qposadr[j]
        if model.jnt_limited[j]:
            limits=model.jnt_range[j]-ref[a]
            lo[dof]=max(lo[dof],min(limits[0],-.00001));hi[dof]=min(hi[dof],max(limits[1],.00001))
    seed=np.zeros(model.nv);poses=[ref.copy()];rows=[]
    for t in range(1,21):
        f=t/20
        def residual(delta):
            q=ref.copy();mujoco.mj_integratePos(model,q,delta,1.)
            data.qpos[:]=q;mujoco.mj_forward(model,data)
            xyz=(data.geom_xpos[ids[:2]]-start_pos).ravel()/.00025
            rot=data.geom_xmat[ids[:2]].reshape(2,3,3)@start_mat.transpose(0,2,1)
            lift=(data.qpos[2]-((1-f)*initial_height+f*height))/.0008
            up=(data.xmat[root].reshape(3,3)[:2,2]-(1-f)*initial_up[:2])/.03
            com=(data.subtree_com[root,:2]-((1-f)*initial_com+f*centroid))/.002
            clear=min(0.,vertices(2)[:,2].min()-((1-f)*start_head+f*max(start_head,.01)))/.0008
            return np.r_[xyz,Rotation.from_matrix(rot).as_rotvec().ravel()/.003,lift,up,com,clear,.23*delta]
        opt=least_squares(residual,seed,bounds=(lo,hi),max_nfev=100)
        seed=opt.x.copy();residual(seed);q=data.qpos.copy()
        feet=[vertices(i) for i in range(2)]
        h=ConvexHull(np.concatenate([v[v[:,2]<=v[:,2].min()+.001,:2] for v in feet])).equations
        rows.append(dict(waypoint=t,height_m=q[2],tilt_deg=np.degrees(np.arccos(np.clip(data.xmat[root].reshape(3,3)[2,2],-1,1))),
            margin_mm=-1000*np.max(h[:,:2]@data.subtree_com[root,:2]+h[:,2]),
            head_clearance_mm=1000*vertices(2)[:,2].min(),foot_drift_mm=1000*np.linalg.norm(data.geom_xpos[ids[:2]]-start_pos,axis=1).max(),
            joint_step_rad=np.max(abs(q[addresses]-poses[-1][addresses]))))
        poses.append(q)
    return np.array(poses),rows


def main():
    src=ROOT/'records/reports/getup-planted-shift'
    cfg=json.loads((ROOT/'configs/experiments/getup_planted_pivot.json').read_bytes())
    model=Scene(configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    addr=[model.jnt_qposadr[model.joint('robot/'+n).id] for n in cfg['walking']['joint_names']]
    c=cfg['environment']['criteria'];rows=[];ends=[];paths={}
    with np.load(src/'waypoint-poses.npz') as z:
        for w in z.files:
            ref=z[w][-1];poses,waypoints=rise(model,data,ref,addr,c['nominal_height_m'])
            last=waypoints[-1];duration=max(1.,20*max(r['joint_step_rad'] for r in waypoints)/2)
            passed=abs(last['height_m']-c['nominal_height_m'])<=c['height_tolerance_m'] and last['tilt_deg']<=c['tilt_max_deg'] and min(r['margin_mm'] for r in waypoints)>=5 and max(r['foot_drift_mm'] for r in waypoints)<=.5 and last['head_clearance_mm']>=5
            rows.extend(dict(scene=w,**v) for v in waypoints);ends.append(dict(scene=w,initial_height_m=ref[2],duration_s=duration,geometry_pass=int(passed),**last))
            paths[w]=poses
    save(OUT,'rise-waypoints.csv',rows);save(OUT,'rise-endpoints.csv',ends);np.savez_compressed(OUT/'rise-poses.npz',**paths)
    print(ends)


if __name__=='__main__':main()
