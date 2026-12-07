"""Test one extra waypoint residual: require ground support while the COM lies outside the feet."""
from contextlib import contextmanager
from unittest.mock import patch
import argparse
import csv
import json
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull,QhullError
from plan_getup_collision_aware import OUT,ROOT,geometry,SelfContact
import plan_getup_support_waypoints as solver
import finish_getup_stance_height as finish
from check_getup_waypoint_segments import inspect,retime
from check_getup_stance_torque import balance
from screen_getup_upright_stance import solve


@contextmanager
def keep_support(module,model,data,guard):
    ids=[model.geom('robot/'+n+'_collision').id for n in ('left_foot','right_foot','head')]
    meshes=[]
    for g in ids:
        m=model.geom_dataid[g];a=model.mesh_vertadr[m]
        meshes.append(model.mesh_vert[a:a+model.mesh_vertnum[m]])
    root=model.body('robot/trunk_base').id
    def wrapped(fun,seed,**kw):
        def residual(x):
            base=fun(x)
            clouds=[v@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g] for v,g in zip(meshes,ids)]
            # Relative sole patches keep the polygon defined when finite differencing the floating base.
            patches=[v[v[:,2]<=v[:,2].min()+.001,:2] for v in clouds[:2]]
            try:planes=ConvexHull(np.concatenate(patches)).equations
            except QhullError:outside=.01
            else:outside=np.max(planes[:,:2]@data.subtree_com[root,:2]+planes[:,2])
            required=np.clip((outside+.002)/.003,0.,1.)
            head_gap=max(0.,clouds[2][:,2].min()-.0002)
            return np.r_[base,np.maximum(0.,guard.depths()-guard.allow)/.00018,required*head_gap/.00010]
        return least_squares(residual,seed,**kw)
    with patch.object(module,'least_squares',wrapped):yield


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', default='records/evaluations/getup-support-path-physical')
    parser.add_argument('--source-role',default='supported-rise')
    parser.add_argument('--output',default='records/reports/getup-head-release-balance')
    args=parser.parse_args()
    base=ROOT/args.collection
    cfg=json.loads((base/'protocol.json').read_bytes())
    col=json.loads((base/'collection.json').read_bytes())
    selected=json.loads((base/'supported-selection.json').read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    crit=cfg['environment']['criteria'];lower=crit['nominal_height_m']-crit['height_tolerance_m']
    rows=[];paths={}
    for w in (223,428):
        with np.load(base/args.source_role/'pivot-journal'/f'supported-rise-{w}.npz') as z:q=z['planned_qpos'][0]
        guard=SelfContact(model,data,q)
        item=next(r for r in selected if r['world']==w and r['activated'] and r.get('role',args.source_role)==args.source_role)
        _,end=solve(model,data,q,col['qpos_joint_addresses'],np.array(cfg['left_hip']['pivot']['sole_normal_local']),
            np.array(cfg['policy_home']['stand-and-base']),crit['nominal_height_m'],
            adapt_height=True,adapt_pitch=True,adapt_roll=True,mobile_foot=item['mobile_foot'])
        with keep_support(solver,model,data,guard):_,path=solver.solve_path(model,data,q,end,clearance=True)
        last=inspect(model,data,path[-1])
        if last['height_mm']<1000*lower or (last['margin_mm'] or 0)<5:
            with keep_support(finish,model,data,guard):path=np.concatenate([path,finish.extend(model,data,path[-1],lower)])
        poses,_=retime(path);paths[str(w)]=poses
        for k,q in enumerate(poses):
            b=balance(model,data,q,.8,include_head=True);m=inspect(model,data,q)
            rows.append(dict(world=w,offset=k,last=len(poses)-1,equilibrium=b['feasible'],min_head_load_bw=b['min_head_load_bw'],
                self_mm=1000*guard.depths().max(),**m))
        print(w,'controls',len(poses)-1,'unsupported',sum(not r['equilibrium'] for r in rows if r['world']==w),'endpoint',rows[-1],flush=True)
    folder=ROOT/args.output;folder.mkdir(parents=True,exist_ok=True)
    with (folder/'waypoints.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    np.savez_compressed(folder/'paths.npz',**paths)


if __name__=='__main__':main()
