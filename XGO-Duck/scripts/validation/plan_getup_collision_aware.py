"""Add the measured self-contact constraint to the existing supported-rise solver."""
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
import csv
import json
import mujoco
import numpy as np
from scipy.optimize import least_squares
import plan_getup_support_waypoints as path_solver
import finish_getup_stance_height as finish_solver
from check_getup_waypoint_segments import inspect,retime
from screen_getup_upright_stance import solve,ROOT,geometry

OUT=ROOT/'records/reports/getup-self-contact-path'


class SelfContact:
    def __init__(self,model,data,q):
        self.model=model;self.data=data
        geoms=[g for g in range(model.ngeom) if model.geom_type[g]!=mujoco.mjtGeom.mjGEOM_PLANE and (model.geom_contype[g] or model.geom_conaffinity[g])]
        self.pairs={p:i for i,p in enumerate(combinations(geoms,2)) if model.geom_bodyid[p[0]]!=model.geom_bodyid[p[1]]}
        self.size=max(self.pairs.values())+1
        data.qpos[:]=q;mujoco.mj_forward(model,data)
        self.initial=self.depths()
        self.allow=np.maximum(.0002,self.initial)
    def depths(self):
        ans=np.zeros(self.size)
        for c in self.data.contact:
            if c.dist>=0:continue
            i=self.pairs.get(tuple(sorted(map(int,c.geom))))
            if i is not None:ans[i]=max(ans[i],-c.dist)
        return ans
    @contextmanager
    def apply(self,module):
        def solver(fun,seed,**kw):
            def guarded(d):
                original=fun(d)
                return np.r_[original,np.maximum(0.,self.depths()-self.allow)/.00018]
            return least_squares(guarded,seed,**kw)
        with patch.object(module,'least_squares',solver):yield


def main():
    base=ROOT/'records/evaluations/getup-support-path-physical';cfg=json.loads((base/'protocol.json').read_bytes())
    col=json.loads((base/'collection.json').read_bytes());selection=json.loads((base/'supported-selection.json').read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile();data=mujoco.MjData(model)
    lower=cfg['environment']['criteria']['nominal_height_m']-cfg['environment']['criteria']['height_tolerance_m']
    rows=[];raw_paths={};OUT.mkdir(exist_ok=True)
    for world in (223,428):
        item=next(r for r in selection if r['world']==world and r['activated'])
        with np.load(base/'supported-rise/pivot-journal'/f'supported-rise-{world}.npz') as z:original=z['planned_qpos']
        start=original[0];guard=SelfContact(model,data,start)
        endpoint,target=solve(model,data,start,col['qpos_joint_addresses'],np.array(cfg['left_hip']['pivot']['sole_normal_local']),
            np.array(cfg['policy_home']['stand-and-base']),cfg['environment']['criteria']['nominal_height_m'],
            adapt_height=True,adapt_pitch=True,adapt_roll=True,mobile_foot=item['mobile_foot'])
        assert endpoint['eligible']
        with guard.apply(path_solver):
            _,path=path_solver.solve_path(model,data,start,target,clearance=True)
        last=inspect(model,data,path[-1])
        if last['height_mm']<1000*lower or (last['margin_mm'] or 0)<5:
            with guard.apply(finish_solver):extension=finish_solver.extend(model,data,path[-1],lower)
            path=np.concatenate([path,extension])
        corrected,_=retime(path);raw_paths[str(world)]=corrected
        for name,poses in [('original',original),('self-contact-aware',corrected)]:
            for k,q in enumerate(poses):
                m=inspect(model,data,q);depth=guard.depths()
                rows.append(dict(world=world,variant=name,control_offset=k,controls=len(poses)-1,
                    max_self_mm=1000*depth.max(),max_excess_over_start_mm=1000*np.maximum(depth-guard.allow,0).max(),**m))
            print(world,name,len(poses)-1,'maximum excess',max(r['max_excess_over_start_mm'] for r in rows if r['world']==world and r['variant']==name),rows[-1],flush=True)
    with (OUT/'geometry.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    np.savez_compressed(OUT/'joint-paths.npz',**raw_paths)


if __name__=='__main__':main()
