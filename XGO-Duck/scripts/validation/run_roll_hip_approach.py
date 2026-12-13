"""Short, matched simulation only. Fork before one 20ms mirrored hip adjustment, preserving the observer and protection checks."""
import fcntl, time
from pathlib import Path
import sys
from unittest.mock import patch
import torch,numpy as np
from run_roll_boundary_77 import ROOT,read,dump,digest,base
from candidate_roll_stance_amplitude import apply_change
from roll_contact_clock_capture import ContactClock
replay=base.replay
cmp=base.cmp
STAGE='roll-hip-approach'
SPEC=ROOT/'configs/experiments/roll_hip_approach.json'
OUT=ROOT/'records/evaluations'/STAGE/sys.argv[1]
class ForkReached(Exception):pass
def main():
    goals=read(ROOT/'project.json')['goal_execution']
    assert digest(SPEC)==goals['roll_hip_approach']['protocol_sha256']
    cfg=read(SPEC)
    for p,h in cfg['files'].items():assert digest(ROOT/p)==h,p
    node=goals[cfg['source']]
    plan,ledger=[base.route.read(ROOT/node[n],node[n+'_sha256']) for n in ('protocol','collection')]
    role=sys.argv[1]
    assert ledger['branches'][role]['full_snapshot_sha256']==cfg['snapshots'][role]
    assert cfg['arms']==['control-a','control-b','approach']
    assert not cfg['learning_updates'] and not cfg['hardware_io']
    assert plan['walking']['joint_names'][5]=='neck_pitch' and cfg['delta']==.02
    OUT.mkdir(parents=True,exist_ok=False)
    with base.setup(plan) as (env,actors):
        hold={}
        orig=cmp.Composition.observe_roll
        class Clock(replay.SolverClock):
            def __init__(self,*args):
                super().__init__(*args);hold['clock']=self
        def stop(self,k,f):
            orig(self,k,f)
            if k==639:
                hold['ctl']=self;hold['f']=f
                raise ForkReached()
        try:
            with patch.object(base,'RAW',OUT/'prefix'),patch.object(replay,'SolverClock',Clock),patch.object(cmp.Composition,'observe_roll',stop):
                base.trial(env,actors,plan,ledger,cfg,role,'entry')
        except ForkReached:hold['clock'].select(1)
        ctl=hold['ctl'];begin=hold['f']
        assert env.common_step_counter==639 and ctl.roll_route.roll_latch.step==39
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
        assert [plan['walking']['joint_names'][i] for i in (2,11)]==['left_hip_pitch','right_hip_pitch']
        term=env.action_manager.get_term('joint_pos');process=term.process_actions
        for arm in cfg['arms']:
            out=OUT/arm;out.mkdir()
            assert fork.restore()==record
            np.testing.assert_array_equal(base.cpu(env.sim.data.qpos),begin['qpos'])
            np.testing.assert_array_equal(base.cpu(env.sim.data.qvel),begin['qvel'])
            initial=ctl.roll_entry.copy()
            np.testing.assert_array_equal(initial,ctl.roll_route.phase==cmp.ROLL)
            alive=begin['active'].copy()
            print('RESTORED',role,arm,int(initial.sum()),flush=True)
            endpoint=replay.EndpointReadback(env,out);endpoint.rows=[None]*640
            clock=replay.SolverClock(env,out,plan);clock.select(4)
            meter=ContactClock(env,dict(capture_seconds=(0,1),maximum_batched_substeps=2000,load_threshold_nominal_weight_fraction=.01))
            forces=[];solver=clock.solve
            def solve():
                solver()
                if clock.executed<180:
                    count,normal=meter.read_contacts()
                    forces.append((normal[:,2:4]/meter.weight).astype('float32'))
            clock.solve=solve
            trace=[];tic=time.monotonic()
            # Trigger only on current joint speed. Both the neck and landing controller are preserved.
            measured=begin['qvel'][:,ledger['qpos_joint_addresses'][2]-1]
            eligible=initial&(measured>cfg['threshold'])
            def apply(raw):
                process(raw);ctl.apply(term,previous,k,action)
                if k!=639:return
                pre=term._processed_actions.clone()
                mask=torch.as_tensor(eligible,device=env.device)
                if arm=='approach':
                    np.testing.assert_array_equal(action.mode==cmp.ROLLING,initial)
                    for j,sign in [(2,-1),(11,1)]:
                        dest=pre[mask,j]+sign*cfg['delta']
                        assert (dest>bounds[j,0]).all() and (dest<bounds[j,1]).all()
                        for key in ('requested_target','projected_destination','previous_target','_processed_actions'):
                            getattr(term,key)[mask,j]=dest
                np.savez(out/'decision.npz',obs=action.actor_input,raw=base.cpu(action.raw),before=base.cpu(pre),after=base.cpu(term._processed_actions),eligible=eligible)
            def reset(*a,**kw):raise RuntimeError('unexpected reset')
            def sample(k,f):
                latch=ctl.roll_route.roll_latch
                trace.append((k,f['qpos'].copy(),f['qvel'].copy(),f['angular_velocity'].copy(),f['ground_contact'].copy(),f['foot_contact'].copy(),f['head_contact'].copy(),f['head_penetration_m'].copy(),
                    np.rad2deg(latch.angle),np.rad2deg(latch.supported),latch.finished.copy(),base.cpu(term._processed_actions)))
            sample(639,begin)
            try:
                with apply_change(env,out),patch.object(term,'process_actions',apply),patch.object(env.sim,'step',clock.step),patch.object(cmp,'check_state',replay.recording_guard(out/'protected')),patch.object(env,'_reset_idx',reset):
                    for k in range(639,700):
                        if k==660:clock.select(2)
                        previous=term.previous_target.clone()
                        action=ctl.action(k,env.obs_buf['actor'].clone(),previous)
                        _,_,done,timeout,_=env.step(action.raw)
                        assert not timeout.any() and env.common_step_counter==k+1 and env._sim_step_counter==5*(k+1)
                        alive &= ~base.cpu(done)
                        endpoint.capture();assert not endpoint.first_mismatches
                        f=replay.capture(env,endpoint,alive,joints,head,feet,bounds,tol)
                        assert np.isfinite(f['qpos']).all() and np.isfinite(f['qvel']).all()
                        ctl.observe_roll(k+1,f);ctl.observe_base_stand(k+1,f);sample(k+1,f)
                        if k+1 in (640,643,646,670,700):
                            print('HIP_APPROACH',role,arm,k+1,int((initial&f['ground_contact']).sum()),int(ctl.roll_route.roll_latch.finished.sum()),round(time.monotonic()-tic,2),flush=True)
                        assert time.monotonic()-tic<plan['composition']['observer']['sampling_wall_seconds']
            finally:clock.select(1)
            np.savez_compressed(out/'response.npz',initial=initial,load=np.stack(forces),
                **dict(zip(('k','qpos','qvel','gyro','ground','feet','head','depth','angle','supported','finished','target'),map(np.stack,zip(*trace)))))
            dump(out/'receipt.json',dict(snapshot=record,solver=clock.executed,response=digest(out/'response.npz'),decision=digest(out/'decision.npz'),hip=digest(out/'hip.npz')))
            print('VERIFIED',role,arm,clock.executed,flush=True)
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
