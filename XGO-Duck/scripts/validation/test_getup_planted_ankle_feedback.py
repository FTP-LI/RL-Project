"""Test one planted-ankle fore/aft tracking loop with identical nominal paths in all three arms."""
from contextlib import nullcontext
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import warp as wp

import test_getup_terminal_height_reserve as height
from measure_getup_support_rotation import tilt_components

physical=height.physical
route=height.route
KEY='getup_planted_ankle_feedback'
STAGE=KEY.replace('_','-')
PLAN=route.ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=route.ROOT/'records/reports'/STAGE
ROLES=(height.ROLES[0],'open-loop-first','open-loop-repeat','planted-ankle-feedback')
LABELS=dict(route.reference.LABELS,**dict(zip(ROLES[1:],('原路径第一遍','原路径第二遍','支撑踝俯仰反馈'))))


def collect(env,cfg,actors,folder,observer,watch,ledger):
    run=route.collect
    evidence=[]
    def with_feedback(*args):
        controller=route.PlantedShift
        class Feedback(controller):
            def __call__(self,env,k,action,previous,meter):
                role=self.folder.parent.name
                if role!=ROLES[-1] or k<=175 or not getattr(self,'support_paths',{}):
                    return super().__call__(env,k,action,previous,meter)
                if not hasattr(self,'tilt_references'):
                    self.tilt_references={}
                    for w in self.support_paths:
                        with np.load(self.folder/f'supported-rise-{w}.npz') as src:
                            q=src['planned_qpos']
                        qw,qx,qy,qz=q[0,3:7]
                        yaw=np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
                        forward=np.array([np.cos(yaw),np.sin(yaw)])
                        up=tilt_components(q[:,3:7])
                        self.tilt_references[w]=(forward,np.arctan2(up[:,:2]@forward,up[:,2]))
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                    meter.capture()
                loads=wp.to_torch(meter.normal)[:,2:4]/meter.weight
                original=[]
                try:
                    for w,(path,preload) in self.support_paths.items():
                        if action.mode[w]!=0:continue
                        idx=min(k-175,len(path)-1)
                        forward,tr=self.tilt_references[w]
                        q=env.sim.data.qpos[w,3:7].detach().cpu().numpy()
                        up=tilt_components(q[None])[0]
                        # Compare current measured pose with the preceding expected state.
                        error=np.arctan2(up[:2]@forward,up[2])-tr[min(k-176,len(tr)-1)]
                        correction=float(np.clip(.5*error,-.12,.12))
                        strengths=loads[w].detach().cpu().numpy()
                        joints=[cfg['walking']['joint_names'].index(side+'_ankle') for side in ('left','right')]
                        old=path[idx,joints].clone()
                        original.append((path,idx,joints,old))
                        adjustment=np.where(strengths>=.1,np.array([1.,-1.])*correction,0.)
                        path[idx,joints]=old+torch.as_tensor(adjustment,device=old.device,dtype=old.dtype)
                        if abs(adjustment).max()>1e-5:
                            evidence.append(dict(control=k,world=w,error_rad=float(error),load_bw=strengths.tolist(),offset_rad=adjustment.tolist()))
                    return super().__call__(env,k,action,previous,meter)
                finally:
                    for path,idx,joints,old in original:path[idx,joints]=old
        with patch.object(route,'PlantedShift',Feedback):return run(*args)
    # The height experiment uses the outer guard to select +8 mm. Here all arms use its zero-height solver.
    with (patch.object(height,'ROLES',ROLES),patch.object(route,'collect',with_feedback),
          patch.object(physical.SelfContact,'apply',lambda self,module:nullcontext())):
        height.collect(env,cfg,actors,folder,observer,watch,ledger)
    p=folder/'ankle-feedback.json';route.write(p,evidence);ledger['ankle_feedback_sha256']=route.sha(p)


def main():
    if not PLAN.exists():
        project=route.read(route.PROJECT);n=project['goal_execution'][height.KEY]
        assert n['status']=='reviewed' and not route.read(route.ROOT/n['result'],n['result_sha256'])['continue_training']
        cfg=route.read(height.PLAN,n['protocol_sha256'])
        for a,b in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            slots=cfg[a][b];slots.update(dict.fromkeys(ROLES,slots[ROLES[0]]))
        cfg.update(stage=STAGE,record='records/evaluations/'+STAGE);cfg['environment']['run_id']=STAGE
        cfg['standing_pair']['roles']=list(ROLES)
        cfg['support_path'].update(prior_controller_repeats=list(ROLES[1:3]),only_change='fore/aft error to loaded ankles',gain=.5,cap_rad=.12,minimum_foot_bw=.1)
        for p in (Path(__file__).resolve(),height.REPORT/'planted-ankle-direction.csv',height.REPORT/'first-actual-height-change.csv'):
            cfg['references'][route.rel(p)]=route.sha(p)
        REPORT.mkdir(exist_ok=True);route.write(PLAN,cfg)
        project['goal_execution'][KEY]=dict(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,project)
    with patch.multiple(physical.base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        physical.base.main()

if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
