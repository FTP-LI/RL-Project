"""Isolate one extra 20 ms packet of joint velocity delay in the accepted roll route."""
import fcntl,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import run_walk_speed_tracking as base
from analyze_walk_speed_tracking import ROOT,ROLES,read,digest,dump
STAGE='roll-velocity-delay'
SPEC=ROOT/'configs/experiments/roll_velocity_delay.json'
OUT=ROOT/'records/evaluations'/STAGE
def main():
    cfg=read(SPEC)
    goals=read(ROOT/'project.json')['goal_execution']
    assert digest(SPEC)==goals['roll_velocity_delay']['protocol_sha256']
    assert not cfg['hardware_io'] and cfg['learning_updates']==0
    for p,h in cfg['files'].items():assert digest(ROOT/p)==h
    node=goals[cfg['source']]
    plan,ledger=[base.route.read(ROOT/node[k],node[k+'_sha256']) for k in ('protocol','collection')]
    assert plan['environment']['seed']==1257 and plan['neck_test']['first']==627
    role=sys.argv[1]
    assert role in ROLES and ledger['branches'][role]['full_snapshot_sha256']==cfg['snapshots'][role]
    original=base.cmp.Composition.action
    observe=base.cmp.Composition.observe_roll
    with base.setup(plan) as (env,actors):
        for arm in cfg['arms']:
            folder=OUT/arm/role/'entry'
            if (folder/'receipt.json').exists():
                print('ALREADY_ARCHIVED',arm,role,flush=True);continue
            assert not folder.exists() or not any(folder.iterdir())
            memory={};records=[];readbacks=[]
            def action(self,k,sensed,previous):
                # Read before modifying the policy input. Never feed a delayed packet back into the delay queue.
                fresh=sensed[:,20:34].clone()
                prior=memory.get('fresh',fresh)
                memory['fresh']=fresh
                data=sensed.clone()
                if arm=='extra' and k>600:
                    data[:,20:34]=prior
                result=original(self,k,data,previous)
                assert torch.equal(sensed[:,:20],data[:,:20]) and torch.equal(sensed[:,34:],data[:,34:])
                if k<1100:
                    active=result.mode==base.cmp.ROLLING
                    actual=np.asarray(result.actor_input) if not torch.is_tensor(result.actor_input) else base.cpu(result.actor_input)
                    delta=base.cpu(data[:,20:34]-sensed[:,20:34])
                    sent=base.cpu(data[:,20:34])
                    if active.any():
                        np.testing.assert_allclose(actual[active,20:34],sent[active],atol=1e-6,rtol=0)
                    readbacks.append((k,active.copy(),base.cpu(fresh),actual[:,20:34].copy(),np.max(abs(delta),axis=1)))
                    if k in (600,601):
                        np.savez(folder/f'input-{k}.npz',sensed=base.cpu(sensed),actor=actual,raw=base.cpu(result.raw),previous=base.cpu(previous))
                return result
            def capture(self,k,frame):
                observe(self,k,frame)
                latch=self.roll_route.roll_latch
                records.append((k,frame['head_penetration_m'].copy(),frame['foot_contact'].copy(),frame['angular_velocity'].copy(),
                    np.minimum(latch.angle,latch.supported).copy(),latch.dwell.copy(),latch.finished.copy(),
                    self.roll_route.stand_at.copy(),frame['qpos'][[77,196,775,782,750]].copy()))
            def save():
                if records:
                    np.savez_compressed(folder/'observations.npz',**dict(zip(('k','depth','feet','gyro','angle','dwell','early','landing','poses'),map(np.stack,zip(*records)))))
                if readbacks:
                    np.savez_compressed(folder/'packets.npz',**dict(zip(('k','active','fresh','actor','change'),map(np.stack,zip(*readbacks)))))
            print('BEGIN',role,arm,cfg['snapshots'][role],flush=True)
            try:
                with patch.object(base,'RAW',OUT/arm),patch.object(base.cmp.Composition,'action',action),patch.object(base.cmp.Composition,'observe_roll',capture):
                    base.trial(env,actors,plan,ledger,cfg,role,'entry')
            finally:save()
            entry=read(folder/'entry-file.json')
            assert entry['source']==cfg['snapshots'][role]
            info={p.name:digest(p) for p in folder.iterdir() if p.suffix in ('.npz','.json')}
            dump(folder/'receipt.json',dict(arm=arm,role=role,source=entry['source'],files=info))
            print('VERIFIED',role,arm,len(records),len(readbacks),flush=True)
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
