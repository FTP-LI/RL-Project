"""Extend a supported but low stance with both measured foot poses held fixed."""
import csv
import json
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from screen_getup_upright_stance import ROOT,OUT,checked,geometry


def extend(model,data,start,lower,count=12):
    ids=[model.geom('robot/'+n+'_collision').id for n in ('left_foot','right_foot','head')]
    meshes=[]
    for g in ids:
        m=model.geom_dataid[g];a=model.mesh_vertadr[m];meshes.append(model.mesh_vert[a:a+model.mesh_vertnum[m]])
    root=model.body('robot/trunk_base').id;data.qpos[:]=start;mujoco.mj_forward(model,data)
    pos=data.geom_xpos[ids].copy();rot=data.geom_xmat[ids].reshape(3,3,3).copy()
    feet=[meshes[i]@rot[i].T+pos[i] for i in (0,1)]
    hull=ConvexHull(np.concatenate([v[v[:,2]<=.001,:2] for v in feet])).equations
    edge=lambda: np.max(hull[:,:2]@data.subtree_com[root,:2]+hull[:,2])
    initial_margin=-edge()
    height=max(lower+.003,start[2]);output=[start];start_margin=min(initial_margin,.009)
    for t in range(1,count+1):
        frac=t/count;prev=output[-1];target_h=start[2]+frac*(height-start[2]);margin=start_margin+frac*(.009-start_margin)
        lo=np.full(model.nv,-.4);hi=-lo;lo[:3]=-.03;hi[:3]=.03
        for j in range(1,model.njnt):
            if model.jnt_limited[j]:
                adr=model.jnt_dofadr[j];qadr=model.jnt_qposadr[j];limits=model.jnt_range[j]-prev[qadr]
                lo[adr]=max(lo[adr],min(limits[0],-1e-8));hi[adr]=min(hi[adr],max(limits[1],1e-8))
        def residual(d):
            q=prev.copy();mujoco.mj_integratePos(model,q,d,1.);data.qpos[:]=q;mujoco.mj_forward(model,data)
            mats=data.geom_xmat[ids[:2]].reshape(2,3,3)
            tilt=np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1))
            head=(meshes[2]@data.geom_xmat[ids[2]].reshape(3,3).T+data.geom_xpos[ids[2]])[:,2].min()
            return np.r_[((data.geom_xpos[ids[:2]]-pos[:2])/.00015).ravel(),(Rotation.from_matrix(mats@rot[:2].transpose(0,2,1)).as_rotvec()/.002).ravel(),
                (q[2]-target_h)/.0002,max(0.,edge()+margin)/.0003,max(0.,tilt-np.deg2rad(13.5))/.003,
                min(0.,head-.004)/.0003,(q[7:]-start[7:])/.4,d/.25]
        res=least_squares(residual,np.zeros(model.nv),bounds=(lo,hi),max_nfev=70);residual(res.x)
        output.append(data.qpos.copy())
    return np.array(output[1:])


def main():
    node=json.loads((ROOT/'project.json').read_bytes())['goal_execution']['neck_contact_full_route']
    src=checked(ROOT/node['collection'],node['collection_sha256']);col=json.loads(src.read_bytes())
    cfg=json.loads(checked(src.parent/'protocol.json',col['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    crit=cfg['environment']['criteria'];lower=crit['nominal_height_m']-crit['height_tolerance_m']
    results={}
    with np.load(OUT/'clearance-waypoints.npz') as paths:
        for name in paths:
            q=paths[name]
            if q[-1,2]<lower:
                extra=extend(model,data,q[-1],lower);q=np.concatenate([q,extra])
            results[name]=q;print(name,len(q),q[-1,2],flush=True)
    np.savez_compressed(OUT/'standing-waypoints.npz',**results)


if __name__=='__main__':main()
