"""Move the entire 100 ms neck pulse 40 ms earlier, from the same roll entrance."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from nominal_skill_composition_controller import ROLLING
import test_roll_midpoint_neck_contact as old
import run_neck_contact_full_route as full

dev,runner=old.route,old.prior
KEY='roll_neck_pulse_timing'
STAGE=KEY.replace('_','-')
PLAN=dev.ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=dev.ROOT/'records/reports'/STAGE
ROLES=(*dev.ROLES,'neck-40ms-earlier')
LABELS=dict(dev.reference.LABELS,**{ROLES[-1]:'颈部脉冲提前40ms'})


def collect(env,cfg,actors,folder,observer,watch,ledger):
    term=env.action_manager.get_term('joint_pos')
    idx=cfg['walking']['joint_names'].index('neck_pitch');limit=cfg['environment']['joint_limits'][idx]
    tuning=cfg['neck_timing'];duration=tuning['duration_controls'];gain=tuning['offset_rad']
    entries=iter(ROLES);snapshot=None;proofs={};journal={role:[] for role in ROLES}
    class Timed(dev.release.recorder.Composition):
        def action(self,k,sensed,previous):
            nonlocal snapshot
            if k==100:self.role=next(entries)
            if k==600:
                if snapshot is None:
                    memory=old.gpu_sample();fraction=cfg['composition']['observer']['gpu_memory_fraction_limit']
                    cap=int((memory['total_mib']*fraction-memory['used_mib'])*1024**2)
                    snapshot=runner.StandingFork(env,self,actors['getup'],cap)
                proof=snapshot.restore()
                assert proof['physical']['counters']==[600,3000] and all(v==proof for v in proofs.values())
                proofs[self.role]=proof
                sensed.copy_(env.obs_buf['actor']);previous.copy_(term.previous_target)
                dev.write(folder/self.role/'roll-snapshot.json',proof)
            return super().action(k,sensed,previous)
        def apply(self,term,previous,k,action):
            super().apply(term,previous,k,action)
            if not 625<=k<632:return
            active=torch.as_tensor(action.mode==ROLLING,device=env.device)
            first=tuning['first_by_role'][self.role]
            before=term._processed_actions[:,idx].clone()
            if first<=k<first+duration:
                # The earlier leading edge gives the measured joint time to move before the 540 ms contact gap.
                target=(before[active]+gain).clamp(*limit)
                for field in ('requested_target','projected_destination','previous_target','_processed_actions'):
                    getattr(term,field)[active,idx]=target
            journal[self.role].append((k,active.cpu().numpy(),(term._processed_actions[:,idx]-before).cpu().numpy()))
    with patch.object(dev.release.recorder,'Composition',Timed),patch.object(dev,'ROLES',ROLES):
        dev.collect(env,cfg,actors,folder,observer,watch,ledger)
    assert tuple(proofs)==ROLES;ledger['roll_fork']=proofs
    for role,events in journal.items():
        steps,active,delta=zip(*events);assert list(steps)==list(range(625,632))
        first=tuning['first_by_role'][role];mask=np.array(active);d=np.array(delta)
        for i,k in enumerate(steps):
            if first<=k<first+duration:
                assert d[i].max()>.019 and d[i].min()>=0 and d[i].max()<=.02001 and not d[i,~mask[i]].any()
            else:assert not d[i].any()
        path=folder/role/'neck-timing.npz';np.savez_compressed(path,controls=steps,active=active,delta_rad=delta)
        ledger['branches'][role]['timing_sha256']=dev.sha(path)


def main():
    if not PLAN.exists():
        project=dev.read(dev.PROJECT);node=project['goal_execution'][full.KEY]
        proof=dev.read(dev.ROOT/node['decision'],node['decision_sha256'])
        assert not proof['both_passed'] and all(v['command_admission']['strafe-left']<122 for v in proof['roles'].values())
        cfg=dev.read(old.PLAN,project['goal_execution'][old.KEY]['protocol_sha256'])
        original=cfg.pop('neck_test')
        assert (original['first'],original['stop'],original['offset_rad'])==(627,632,.02)
        cfg.update(stage=STAGE,record='records/evaluations/'+STAGE,neck_timing=dict(
                   first_by_role=dict(zip(ROLES,(627,627,625))),duration_controls=5,offset_rad=.02))
        for key,field in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            values=cfg[key][field];values[ROLES[-1]]=values.pop(old.ROLES[-1])
        cfg['standing_pair']['roles']=list(ROLES);cfg['environment']['run_id']=STAGE
        for p in [Path(__file__).resolve(),dev.ROOT/node['decision'],full.REPORT/'case777-windows.csv',old.REPORT/'turn-profile.csv']:
            cfg['references'][dev.rel(p)]=dev.sha(p)
        REPORT.mkdir(exist_ok=True);dev.write(PLAN,cfg)
        project['goal_execution'][KEY]=dict(status='sample-ready',protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN),run_id=STAGE)
        project['staged_training_request'].update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True)
        dev.write(dev.PROJECT,project)
    with patch.multiple(runner,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        runner.main()

if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
