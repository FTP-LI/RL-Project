"""Test ankle leveling only during an active get-up pivot, beginning before overload."""
from pathlib import Path
from unittest.mock import patch
import fcntl
import mujoco
import numpy as np
import torch
import test_roll_entry_knee_pulse as base

route=base.route
KEY='getup_pivot_ankle_level'
STAGE=KEY.replace('_','-')
PLAN=route.ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=route.ROOT/'records/reports'/STAGE
ROLES=(*route.ROLES,'pivot-ankle-level')
LABELS=dict(route.reference.LABELS,**{ROLES[-1]:'双踝脚底调平'})
END=601


def collect(env,cfg,actors,folder,observer,watch,ledger):
    setup=cfg['ankle_level']
    records=[]
    class Level(route.PlantedShift):
        def __call__(self,env,k,action,previous,meter):
            result=super().__call__(env,k,action,previous,meter)
            if result is None or self.folder.parent.name!=ROLES[-1] or k<setup['start']:return result
            ids,sent=result
            names=cfg['walking']['joint_names']
            for i,w in enumerate(ids):
                _,duration,_,_=self.paths[w]
                if k>=self.plan['control']+duration+self.plan['hold_controls']:continue
                self.data.qpos[:]=env.sim.data.qpos[w].detach().cpu().numpy()
                mujoco.mj_forward(self.model,self.data)
                for side,side_name in enumerate(('left','right')):
                    j=names.index(side_name+'_ankle');joint=self.model.joint('robot/'+side_name+'_ankle').id
                    geom=self.model.geom('robot/'+side_name+'_foot_collision').id
                    normal=self.data.geom_xmat[geom].reshape(3,3)@self.normals[side]
                    axis=self.data.xaxis[joint]
                    # Signed rotation around the actual ankle axis which maximizes vertical sole normal.
                    error=np.arctan2(np.cross(axis,normal)[2],normal[2]-normal.dot(axis)*axis[2])
                    delta=float(np.clip(error,-setup['cap_rad'],setup['cap_rad']))
                    nominal=sent[i,j]+self.home[j]
                    wanted=(nominal+delta).clamp(self.limits[j,0],self.limits[j,1])
                    actual=previous[w,j]+(wanted-previous[w,j]).clamp(-.04,.04)
                    records.append(dict(world=w,control=k,side=side_name,error_rad=float(error),applied_rad=float(actual-nominal)))
                    sent[i,j]=actual-self.home[j]
            return ids,sent
    with patch.object(route,'PlantedShift',Level),patch.object(route,'ROLES',ROLES):
        route.collect(env,cfg,actors,folder,observer,watch,ledger)
    path=folder/'ankle-receipts.json';route.write(path,records)
    ledger['ankle_receipts_sha256']=route.sha(path)
    print('ANKLE_RECEIPTS',len(records),sorted({r['world'] for r in records}),flush=True)


def main():
    if not PLAN.exists():
        project=route.read(route.PROJECT);node=project['goal_execution'][route.KEY]
        cfg=route.read(route.PLAN,node['protocol_sha256'])
        for key,field in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            slots=cfg[key][field];slots[ROLES[-1]]=slots[ROLES[0]]
        cap=100+len(ROLES)*(END-100)
        cfg.update(stage=STAGE,record='records/evaluations/'+STAGE,maximum_unique_controls=cap,
            maximum_physics_substeps=5*cap,maximum_control_transitions=896*cap,ankle_level=dict(start=206,cap_rad=.08))
        cfg['standing_pair']['roles']=list(ROLES);cfg['composition']['maximum_controls']=END
        cfg['environment']['run_id']=STAGE
        cfg['solver_comparison']['maximum_solver_launches']=500+len(ROLES)*route.matched.solve_count(END)
        for f in (Path(__file__).resolve(),route.ROOT/'records/reports/getup-pivot-pressure-response/pressure-by-control.csv',
                  route.ROOT/'records/reports/getup-pivot-pressure-response/ankle-screen.csv'):
            cfg['references'][route.rel(f)]=route.sha(f)
        REPORT.mkdir(exist_ok=True);route.write(PLAN,cfg)
        project['goal_execution'][KEY]=dict(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,project)
    with patch.multiple(base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        base.main()


if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
