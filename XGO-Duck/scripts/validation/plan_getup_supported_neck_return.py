"""Unfold the neck toward standing HOME while solving the legs for two fixed feet and a supported COM."""
import argparse
import json
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from screen_getup_terminal_height_reserve import ROOT,checked,geometry,SelfContact,inspect,balance,write_rows
from check_getup_waypoint_segments import retime


def solve(model,data,start,neck_index,goal,active):
    feet=[model.geom('robot/'+s+'_foot_collision').id for s in ('left','right')]
    guard=SelfContact(model,data,start)
    centers=data.geom_xpos[feet].copy();rot=data.geom_xmat[feet].reshape(2,3,3).copy()
    patches=[]
    for g in feet:
        mesh=model.geom_dataid[g];a=model.mesh_vertadr[mesh]
        v=model.mesh_vert[a:a+model.mesh_vertnum[mesh]]@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
        patches.append(v[v[:,2]<=.001,:2])
    planes=ConvexHull(np.concatenate(patches)).equations;root=model.body('robot/trunk_base').id
    margin=lambda:-max(planes[:,:2]@data.subtree_com[root,:2]+planes[:,2])
    target_margin=max(.009,margin());out=[start];moves=np.zeros(model.nv)
    for neck in np.linspace(start[neck_index],goal,19)[1:]:
        prev=out[-1];lo=np.full(model.nv,-.35);hi=-lo;lo[:3]=-.025;hi[:3]=.025
        for j in range(1,model.njnt):
            if model.jnt_limited[j]:
                v=model.jnt_dofadr[j];diff=model.jnt_range[j]-prev[model.jnt_qposadr[j]]
                lo[v]=max(lo[v],min(-1e-8,diff[0]));hi[v]=min(hi[v],max(1e-8,diff[1]))
        def residual(x):
            q=prev.copy();moves[active]=x;mujoco.mj_integratePos(model,q,moves,1.)
            q[neck_index]=neck;data.qpos[:]=q;mujoco.mj_forward(model,data)
            orient=data.geom_xmat[feet].reshape(2,3,3)@rot.transpose(0,2,1)
            tilt=np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1))
            return np.r_[((data.geom_xpos[feet]-centers)/.00015).ravel(),(Rotation.from_matrix(orient).as_rotvec()/.002).ravel(),
                         (q[2]-start[2])/.0003,min(0.,margin()-target_margin)/.00025,
                         max(0.,tilt-np.deg2rad(8))/.003,np.maximum(0,guard.depths()-guard.allow)/.00018,
                         (q[7:]-start[7:])/.5,x/.3]
        fit=least_squares(residual,np.zeros(len(active)),bounds=(lo[active],hi[active]),max_nfev=60)
        residual(fit.x);out.append(data.qpos.copy())
    return retime(np.array(out),limit=.035)[0]


def main(worlds):
    key='getup_settled_target';node=json.loads((ROOT/'project.json').read_bytes())['goal_execution'][key]
    f=checked(ROOT/node['collection'],node['collection_sha256']);col=json.loads(f.read_bytes())
    cfg=json.loads(checked(ROOT/node['protocol'],node['protocol_sha256']).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();d=mujoco.MjData(model)
    role=cfg['standing_pair']['roles'][-1];names=cfg['walking']['joint_names'];ix=names.index('neck_pitch')
    addr=col['qpos_joint_addresses'];neck=addr[ix];goal=cfg['switch_policies']['stand']['home'][ix]
    # Free base and actuated legs can move. Other head axes and passive joints keep their source values.
    active=np.array(list(range(6))+[addr[i]-1 for i,n in enumerate(names) if n.startswith(('left_','right_'))])
    out=ROOT/'records/reports/getup-supported-neck-return';out.mkdir(exist_ok=True)
    for w in worlds:
        with np.load(f.parent/role/'pivot-journal'/f'supported-rise-{w}.npz') as z:start=z['planned_qpos'][-1]
        path=solve(model,d,start,neck,goal,active);guard=SelfContact(model,d,start);rows=[]
        initial=inspect(model,d,start)
        sole_floor=min(initial['left_floor_mm'],initial['right_floor_mm'])
        for k,q in enumerate(path):
            # Re-seat the interpolated floating base at the original sole floor. Joint targets stay identical.
            raw=inspect(model,d,q)
            q[2]+=max(0.,sole_floor-min(raw['left_floor_mm'],raw['right_floor_mm']))/1000
            geom=inspect(model,d,q);load=balance(model,d,q,.8)
            rows.append(dict(world=w,offset=k,neck_rad=q[neck],additional_self_mm=1000*np.maximum(0,guard.depths()-guard.initial).max(),
                static_ok=int(load['feasible']),peak_motor_fraction=load['peak_fraction'],**geom))
        write_rows(out/f'world-{w}.csv',rows);np.savez_compressed(out/f'world-{w}.npz',planned_qpos=path)
        print(w,len(rows),sum(r['static_ok'] for r in rows),min(r['head_floor_mm'] for r in rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('worlds',nargs='+',type=int);main(p.parse_args().worlds)
