"""Evaluate a single twenty-millisecond left-knee offset from a shared roll entrance."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import measure_roll_entry_response as probe
import run_getup_guidance_full_route as route
from check_nominal_pre_roll_standing_snapshot import StandingFork
from nominal_skill_composition_controller import ROLLING
from local_getup_scale import gpu_sample

KEY='roll_entry_knee_pulse'
STAGE=KEY.replace('_','-')
PLAN=route.ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=route.ROOT/'records/reports'/STAGE
ROLES=(*route.ROLES,'left-knee-pulse')
LABELS=dict(route.reference.LABELS,**{ROLES[-1]:'滚翻第2拍左膝单项对照'})
END=1126


def collect(env,plan,actors,folder,observer,watch,ledger):
    saved=None
    proofs={}
    role_iter=iter(ROLES)
    term=env.action_manager.get_term('joint_pos')
    index=plan['walking']['joint_names'].index('left_knee')
    limit=plan['environment']['joint_limits'][index]
    class Candidate(route.release.recorder.Composition):
        def action(self,k,sensed,previous):
            nonlocal saved
            if k==100:
                self.role=next(role_iter)
            if k==600:
                if saved is None:
                    gpu=gpu_sample()
                    cap=plan['composition']['observer']['gpu_memory_fraction_limit']
                    saved=StandingFork(env,self,actors['getup'],int((gpu['total_mib']*cap-gpu['used_mib'])*1024**2))
                proof=saved.restore()
                assert proof['physical']['counters']==[600,3000]
                assert all(value==proof for value in proofs.values())
                proofs[self.role]=proof
                sensed.copy_(env.obs_buf['actor'])
                previous.copy_(term.previous_target)
                route.write(folder/self.role/'roll-snapshot.json',proof)
            return super().action(k,sensed,previous)
        def apply(self,term,previous,k,action):
            super().apply(term,previous,k,action)
            if k!=601:return
            rolling=torch.as_tensor(action.mode==ROLLING,device=env.device)
            origin=term._processed_actions[:,index].clone()
            if self.role==ROLES[-1]:
                # The paired reference requested about 0.096 rad less at this beat.
                # Test half that difference on this beat only, in all rolling worlds.
                proposed=(origin[rolling]-.048).clamp(*limit)
                for key in ('requested_target','projected_destination','previous_target','_processed_actions'):
                    getattr(term,key)[rolling,index]=proposed
            path=folder/self.role/'knee-target.npz'
            np.savez_compressed(path,rolling=rolling.cpu().numpy(),before=origin.cpu().numpy(),
                                after=term._processed_actions[:,index].cpu().numpy())
    with patch.object(route.release.recorder,'Composition',Candidate),patch.object(route,'ROLES',ROLES):
        route.collect(env,plan,actors,folder,observer,watch,ledger)
    assert tuple(proofs)==ROLES
    ledger['roll_fork']=proofs


def main():
    project=route.read(route.PROJECT)
    if not PLAN.exists():
        node=project['goal_execution'][route.KEY]
        cfg=route.read(route.PLAN,node['protocol_sha256'])
        for p in [Path(__file__).resolve(),probe.REPORT/'response-onsets.csv',probe.REPORT/'collection-meta.json']:
            cfg['references'][route.rel(p)]=route.sha(p)
        for key,field in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            slots=cfg[key][field];slots[ROLES[-1]]=slots[ROLES[0]]
        cfg['standing_pair']['roles']=list(ROLES)
        cap=100+len(ROLES)*(END-100)
        cfg['composition']['maximum_controls']=END
        cfg.update(stage=STAGE,record='records/evaluations/'+STAGE,maximum_unique_controls=cap,
                   maximum_physics_substeps=cap*5,maximum_control_transitions=cap*896,
                   knee_test=dict(fork=600,command=601,offset_rad=-.048,duration_ms=20))
        cfg['environment']['run_id']=STAGE
        cfg['solver_comparison']['maximum_solver_launches']=500+len(ROLES)*route.matched.solve_count(END)
        REPORT.mkdir(exist_ok=True);route.write(PLAN,cfg)
        project['goal_execution'][KEY]=dict(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,project)
    cfg=route.read(PLAN)
    with (patch.multiple(route.driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT/'formal-observer',ROLES=ROLES,collect=collect),
          patch.multiple(route.parent,config=route.release.base.configured,PLAN=PLAN,RecordedObserver=route.matched.forward.RetryObserver),
          patch.multiple(route.matched,KEY=KEY,STAGE=STAGE,ROLES=ROLES,PLAN=PLAN,REPORT=REPORT,REFERENCES=ROLES[:2],CANDIDATES=ROLES[2:],MODEL_SLOTS=cfg['getup_weight_comparison']['model_by_role'],LABELS=LABELS),
          patch.multiple(route.cross,ROLES=ROLES,ROLL_BY_ROLE=cfg['cross_comparison']['roll_by_role']),
          patch.object(route.release.comparison.feedback,'components',route.driver.isolated_components)):
        route.driver.sample()


if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
