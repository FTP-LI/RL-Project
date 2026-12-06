"""Compare one fixed neck-pitch target offset around the observed mid-roll contact gap."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import test_roll_entry_knee_pulse as prior
from local_getup_scale import gpu_sample
from nominal_skill_composition_controller import ROLLING

route=prior.route
KEY='roll_midpoint_neck_contact'
STAGE=KEY.replace('_','-')
PLAN=route.ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=route.ROOT/'records/reports'/STAGE
ROLES=(*route.ROLES,'mid-roll-neck-pitch')
LABELS=dict(route.reference.LABELS,**{ROLES[-1]:'滚翻中段颈部俯仰单项对照'})


def collect(env,cfg,actors,folder,observer,watch,ledger):
    term=env.action_manager.get_term('joint_pos')
    settings=cfg['neck_test']
    index=cfg['walking']['joint_names'].index('neck_pitch')
    limits=cfg['environment']['joint_limits'][index]
    roles=iter(ROLES);fork=None;proofs={};journal={role:[] for role in ROLES}
    class Control(route.release.recorder.Composition):
        def action(self,k,sensed,previous):
            nonlocal fork
            if k==100:self.role=next(roles)
            if k==600:
                if fork is None:
                    memory=gpu_sample();fraction=cfg['composition']['observer']['gpu_memory_fraction_limit']
                    cap=int((memory['total_mib']*fraction-memory['used_mib'])*1024**2)
                    fork=prior.StandingFork(env,self,actors['getup'],cap)
                proof=fork.restore();assert proof['physical']['counters']==[600,3000]
                assert all(p==proof for p in proofs.values());proofs[self.role]=proof
                sensed.copy_(env.obs_buf['actor']);previous.copy_(term.previous_target)
                route.write(folder/self.role/'roll-snapshot.json',proof)
            return super().action(k,sensed,previous)
        def apply(self,term,previous,k,action):
            super().apply(term,previous,k,action)
            if not settings['first']<=k<settings['stop']:return
            ids=torch.as_tensor(action.mode==ROLLING,device=env.device)
            before=term._processed_actions[:,index].clone()
            if self.role==ROLES[-1]:
                # Make one bounded correction during the head-support interval.
                # The controller uses elapsed roll time and mode, available without a contact sensor.
                target=(before[ids]+settings['offset_rad']).clamp(*limits)
                for key in ('requested_target','projected_destination','previous_target','_processed_actions'):
                    getattr(term,key)[ids,index]=target
            journal[self.role].append((k,ids.cpu().numpy(),before.cpu().numpy(),term._processed_actions[:,index].cpu().numpy().copy()))
    with patch.object(route.release.recorder,'Composition',Control),patch.object(route,'ROLES',ROLES):
        route.collect(env,cfg,actors,folder,observer,watch,ledger)
    assert tuple(proofs)==ROLES
    ledger['roll_fork']=proofs
    for role,entries in journal.items():
        steps,mask,before,after=zip(*entries)
        assert list(steps)==list(range(settings['first'],settings['stop']))
        path=folder/role/'neck-target.npz';np.savez_compressed(path,controls=steps,rolling=mask,before=before,after=after)
        ledger['branches'][role]['neck_target_sha256']=route.sha(path)


def main():
    if not PLAN.exists():
        project=route.read(route.PROJECT)
        node=project['goal_execution'][prior.KEY]
        result=route.read(route.ROOT/node['result'],node['result_sha256'])
        assert not result['original_route_still_reachable']
        cfg=route.read(prior.PLAN,node['protocol_sha256'])
        cfg.pop('knee_test')
        cfg.update(stage=STAGE,record='records/evaluations/'+STAGE,
                   neck_test=dict(first=627,stop=632,offset_rad=.02,duration_ms=100))
        for name,key in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            slots=cfg[name][key];slots[ROLES[-1]]=slots.pop(prior.ROLES[-1])
        cfg['standing_pair']['roles']=list(ROLES);cfg['environment']['run_id']=STAGE
        for p in [Path(__file__).resolve(),prior.REPORT/'decision.json',prior.REPORT/'head-approach.csv',prior.REPORT/'same-scene-decomposition.csv']:
            cfg['references'][route.rel(p)]=route.sha(p)
        REPORT.mkdir(exist_ok=True);route.write(PLAN,cfg)
        project['goal_execution'][KEY]=dict(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,project)
    with patch.multiple(prior,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        prior.main()


if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
