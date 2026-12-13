"""Short, matched simulation only. Fork before the timer signal, preserving the observer and protection checks."""
import fcntl, time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch,numpy as np
from run_roll_boundary_77 import ROOT,read,dump,digest,base
from candidate_roll_stance_amplitude import apply_change
from roll_contact_clock_capture import ContactClock
replay=base.replay
cmp=base.cmp
STAGE='roll-switch-support'
SPEC=ROOT/'configs/experiments/roll_switch_support.json'
OUT=ROOT/'records/evaluations'/STAGE
class ForkReached(Exception):pass
def main():
    goals=read(ROOT/'project.json')['goal_execution']
    assert digest(SPEC)==goals['roll_switch_support']['protocol_sha256']
    cfg=read(SPEC)
    for p,h in cfg['files'].items():assert digest(ROOT/p)==h,p
    node=goals[cfg['source']]
    plan,ledger=[base.route.read(ROOT/node[n],node[n+'_sha256']) for n in ('protocol','collection')]
    role='selected-first'
    assert ledger['branches'][role]['full_snapshot_sha256']==cfg['snapshot']
    assert cfg['arms']==['timer-a','timer-b','event']
    assert not cfg['learning_updates'] and not cfg['hardware_io']
    assert plan['roll_route']['cross_model_bridge_controls']==0 and plan['roll_route']['bridge_slew_rad_s']==cfg['rate']==2.
    assert plan['walking']['joint_names'][7]=='head_yaw'
    OUT.mkdir(parents=True,exist_ok=False)
    with base.setup(plan) as (env,actors):
        hold={};prefix=[]
        orig=cmp.Composition.observe_roll
        class Clock(replay.SolverClock):
            def __init__(self,*args):
                super().__init__(*args);hold['clock']=self
        def stop(self,k,f):
            orig(self,k,f)
            if 660<=k<=685:
                prefix.append(tuple(f[n].copy() for n in ('qpos','qvel','foot_contact','angular_velocity','head_contact')))
            if k==685:
                hold['ctl']=self;hold['f']=f
                raise ForkReached()
        try:
            with patch.object(base,'RAW',OUT/'prefix'),patch.object(replay,'SolverClock',Clock),patch.object(cmp.Composition,'observe_roll',stop),apply_change(env,OUT/'prefix'/role/'entry'):
                base.trial(env,actors,plan,ledger,cfg,role,'entry')
        except ForkReached:hold['clock'].select(1)
        ctl=hold['ctl'];begin=hold['f']
        assert len(prefix)==26
        np.savez_compressed(OUT/'approach.npz',**dict(zip(('qpos','qvel','feet','gyro','head'),map(np.stack,zip(*prefix)))))
        assert env.common_step_counter==685 and ctl.roll_route.roll_latch.step==85
        fork=base.make_fork(env,ctl,actors,plan)
        record=dict(physical=fork.plant.verify(),controller_sha256=fork.expected)
        dump(OUT/'fork.json',record)
        print('FORK',record,flush=True)
        robot=env.scene['robot']
        joints,_=robot.find_joints(plan['walking']['joint_names'],preserve_order=True)
        feet,_=robot.find_sites(('left_foot','right_foot'),preserve_order=True)
        head=robot.find_bodies('jaw_soft')[0][0]
        bounds=np.array(plan['environment']['joint_limits'])
        tol=np.deg2rad(plan['roll_route']['roll']['actual_joint_limit_tolerance_deg'])
        idx=ledger['qpos_joint_addresses'][7]
        term=env.action_manager.get_term('joint_pos')
        process=term.process_actions
        old=cmp.PolicyControl.next
        for arm in cfg['arms']:
            out=OUT/arm;out.mkdir()
            assert fork.restore()==record
            np.testing.assert_array_equal(base.cpu(env.sim.data.qpos),begin['qpos'])
            np.testing.assert_array_equal(base.cpu(env.sim.data.qvel),begin['qvel'])
            initial=ctl.roll_entry.copy()
            np.testing.assert_array_equal(initial,ctl.roll_route.phase==cmp.ROLL)
            early=ctl.roll_route.roll_latch.finished.copy()
            alive=begin['active'].copy()
            print('RESTORED',arm,int(initial.sum()),int(early.sum()),flush=True)
            endpoint=replay.EndpointReadback(env,out);endpoint.rows=[None]*686
            clock=replay.SolverClock(env,out,plan);clock.select(2)
            trace=[];selects=[];tic=time.monotonic()
            meter=ContactClock(env,dict(capture_seconds=(0,1),maximum_batched_substeps=2000,load_threshold_nominal_weight_fraction=.01))
            forces=[];solver=clock.solve
            def solve():
                solver()
                if clock.executed<200:
                    _,normal=meter.read_contacts()
                    forces.append((normal[:,2:4]/meter.weight).astype('float32'))
            clock.solve=solve
            def select(self,step,obs,sequence):
                active=initial&(sequence.phase!=cmp.FAILED)
                alternate=SimpleNamespace(phase=np.where(active,cmp.STAND_LANDING,sequence.phase),
                    phase_changed=np.where(active,685,sequence.phase_changed))
                last=self.previous.clone()
                # In this arm the roll controller retains its own phase and landing dwell.
                target,row=old(self,step,obs,sequence if arm=='event' else alternate)
                if arm!='event':
                    assert (row['history_reset'][active]==(step==686)).all() and not row['bridge'].any()
                demand=target[:,7].clone()
                selects.append(base.cpu(torch.stack((last[:,7],demand,target[:,7]),1)))
                if step==686:
                    np.savez(out/'decision.npz',obs=row['actor_input'],raw=row['raw_policy_actions'],old=base.cpu(last),before=row['applied_targets'],after=base.cpu(target))
                return target,row
            def apply(raw):
                process(raw);ctl.apply(term,previous,k,action)
            def reset(*a,**kw):raise RuntimeError('unexpected reset')
            pose=[begin['qpos']];vel=[begin['qvel'][:,idx-1]]
            try:
                with patch.object(cmp.PolicyControl,'next',select),patch.object(term,'process_actions',apply),patch.object(env.sim,'step',clock.step),patch.object(cmp,'check_state',replay.recording_guard(out/'protected')),patch.object(env,'_reset_idx',reset):
                    for k in range(685,815):
                        previous=term.previous_target.clone()
                        action=ctl.action(k,env.obs_buf['actor'].clone(),previous)
                        _,_,done,timeout,_=env.step(action.raw)
                        assert not timeout.any() and env.common_step_counter==k+1 and env._sim_step_counter==5*(k+1)
                        np.testing.assert_array_equal(selects[-1][:,2],base.cpu(term._processed_actions[:,7]))
                        alive &= ~base.cpu(done)
                        endpoint.capture();assert not endpoint.first_mismatches
                        f=replay.capture(env,endpoint,alive,joints,head,feet,bounds,tol)
                        assert np.isfinite(f['qpos']).all() and np.isfinite(f['qvel']).all()
                        ctl.observe_roll(k+1,f);ctl.observe_base_stand(k+1,f)
                        pose.append(f['qpos']);vel.append(f['qvel'][:,idx-1])
                        trace.append((k+1,f['angular_velocity'],f['foot_contact'],f['head_penetration_m'],ctl.roll_route.roll_latch.dwell.copy()))
                        if (k+1-685)%25==0 or k+1==815:
                            print('SUPPORT',arm,k+1,int((ctl.roll_route.stand_at>=0).sum()),round(time.monotonic()-tic,2),flush=True)
                        assert time.monotonic()-tic<plan['composition']['observer']['sampling_wall_seconds']
            finally:clock.select(1)
            np.savez_compressed(out/'response.npz',initial=initial,early=early,force=np.stack(forces),qpos=np.stack(pose),joint=idx,speed=np.stack(vel),
                targets=np.stack(selects),landed=ctl.roll_route.stand_at>=0,**dict(zip(('k','gyro','feet','depth','dwell'),map(np.stack,zip(*trace)))))
            dump(out/'receipt.json',dict(snapshot=record,solver=clock.executed,response=digest(out/'response.npz'),decision=digest(out/'decision.npz')))
            print('VERIFIED',arm,clock.executed,flush=True)
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
