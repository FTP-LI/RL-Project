"""From the same roll entrance compare two learned references and one posture-routed official actor."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import test_roll_entry_knee_pulse as driver
from check_nominal_pre_roll_standing_snapshot import StandingFork
from local_getup_scale import gpu_sample
from roll_stand_walk_sequence import ROLL

route=driver.route
KEY='supine_release_roll_actor'
STAGE=KEY.replace('_','-')
PLAN=route.ROOT/'configs/experiments'/f'{KEY}.json'
REPORT=route.ROOT/'records/reports'/STAGE
ROLES=(*route.ROLES,'official-roll-after-supine')
LABELS=dict(route.reference.LABELS,**{ROLES[-1]:'实际仰卧后使用官方滚翻'})


def collect(env,cfg,actors,folder,observer,watch,ledger):
    saved=None;proofs={};order=iter(ROLES);rows=[]
    start=cfg['composition']['roll_start_control'];stop=cfg['composition']['roll_to_base_stand_control']
    term=env.action_manager.get_term('joint_pos')
    official=actors['official-forward-roll']
    class Routed(route.release.recorder.Composition):
        def action(self,k,sensed,previous):
            nonlocal saved
            if k==100:self.roll_role=next(order)
            if k==start:
                if saved is None:
                    gpu=gpu_sample();cap=cfg['composition']['observer']['gpu_memory_fraction_limit']
                    saved=StandingFork(env,self,actors['getup'],int((gpu['total_mib']*cap-gpu['used_mib'])*1024**2))
                proof=saved.restore()
                assert all(p==proof for p in proofs.values()) and proof['physical']['counters']==[start,5*start]
                proofs[self.roll_role]=proof;sensed.copy_(env.obs_buf['actor']);previous.copy_(term.previous_target)
            if getattr(self,'roll_role',None)!=ROLES[-1] or not start<=k<stop:return super().action(k,sensed,previous)
            ids=np.flatnonzero(self.roll_route.phase==ROLL)
            active=self.supine[ids].cpu().numpy()
            learned=self.roll.networks['roll']
            def choose(obs):
                raw=learned(obs);comparison=official(obs)
                assert raw.shape==comparison.shape==(len(ids),14)
                take=torch.as_tensor(active,device=raw.device)
                mixed=torch.where(take[:,None],comparison,raw)
                rows.append((k,ids.copy(),active.copy(),(comparison-raw).abs().amax(dim=1).cpu().numpy()))
                return mixed
            with patch.dict(self.roll.networks,roll=choose):
                return super().action(k,sensed,previous)
    with patch.object(route.release.recorder,'Composition',Routed),patch.object(route,'ROLES',ROLES):
        route.collect(env,cfg,actors,folder,observer,watch,ledger)
    assert tuple(proofs)==ROLES
    with np.load(folder/'release-poses.npz') as z:actual=z['poses']=='supine'
    records=[]
    for k,ids,active,delta in rows:
        np.testing.assert_array_equal(active,actual[ids])
        records.extend((k,w,a,d) for w,a,d in zip(ids,active,delta))
    dtype=[('control','i4'),('world','i4'),('official','?'),('actor_difference','f4')]
    journal=np.array(records,dtype=dtype)
    assert journal['official'].any() and (~journal['official']).any()
    log=folder/'actor-routing.npz';np.savez_compressed(log,rows=journal)
    ledger.update(roll_fork=proofs,actor_routing_sha256=route.sha(log))


def main():
    if not PLAN.exists():
        project=route.read(route.PROJECT)
        assert not project['staged_training_request']['simulation_running']
        source=project['goal_execution'][driver.KEY]
        cfg=route.read(driver.PLAN,source['protocol_sha256'])
        cfg.pop('knee_test');cfg.update(stage=STAGE,record='records/evaluations/'+STAGE)
        cfg['environment']['run_id']=STAGE;cfg['standing_pair']['roles']=list(ROLES)
        for a,b in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            slots=cfg[a][b];slots[ROLES[-1]]=slots.pop(driver.ROLES[-1])
        cfg['roll_actor_comparison']=dict(official_posture='supine',same_entrance_control=600,
            original='trained-solved-load-roll',alternative='official-forward-roll',learning_updates=0)
        for p in (Path(__file__).resolve(),route.ROOT/'records/reports/roll-policy-entry-screen/matched-entrances.csv'):
            cfg['references'][route.rel(p)]=route.sha(p)
        REPORT.mkdir(exist_ok=True);route.write(PLAN,cfg)
        project['goal_execution'][KEY]=dict(status='sample-ready',protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project['staged_training_request'].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,project)
    with patch.multiple(driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        driver.main()


if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
