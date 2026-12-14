"""Replay 31 recorded command frames without adapting to divergent observations."""
from pathlib import Path
import fcntl,hashlib,json
from unittest.mock import patch
import numpy as np,torch
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork
root=Path(__file__).resolve().parents[2]
out=root/'records/evaluations/rise-fixed-input'
def check(f,h):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h,f
    return f
def read(f):return json.loads(f.read_bytes())
def main():
    project=read(root/'project.json')
    task=project['staged_training_request']
    assert task['simulation_running'] and task['current_stage']==out.name and not task['learning_running'] and not task['deployment_authorized_now']
    node=project['goal_execution']['rise_fixed_input']
    spec=read(check(root/node['protocol'],node['protocol_sha256']))
    for k,h in spec['source'].items():check(root/k,h)
    plan=read(root/'configs/experiments/rise_knee_clock.json')
    folder=root/plan['record']
    ledger=read(folder/'collection.json')
    proof=read(folder/'handoff.json')
    assert proof['control']==175
    assert plan['environment']['seed']==1257 and plan['composition']['foot_friction']==1.
    s=folder/'selected-first/pre-roll-standing.npz'
    with np.load(check(s,ledger['branches']['selected-first']['standing_sha256'])) as z:
        raw,target=z['raw'][75:106],z['actual_target'][75:106]
    watch=spec['fixed']
    with base.setup(plan) as (env,actors):
        ctl=base.cmp.Composition(plan,actors,env.device)
        fork=base.make_fork(env,ctl,actors,plan)
        term=env.action_manager.get_term('joint_pos')
        process=term.process_actions
        solve=env.sim.step
        data=env.sim.wp_data
        path=Path.home()/'XGO-Duck/rise-nominal-reserve/physical.pt.gz'
        got=load_fork(fork,path,proof['sha256'])
        assert got==proof['proof']
        assert env.cfg.decimation==5 and env.step_dt==.02
        assert np.allclose(env.sim.wp_model.opt.timestep.numpy(),spec['dt'],atol=1e-9,rtol=0)
        assert np.all(base.cpu(env.sim.model.geom_friction)[:,[12,30],0]==1.)
        print('RESTORE_CONFIRMED',got['physical']['state_sha256'],flush=True)
        def recorded(action):
            process(action)
            dest=torch.as_tensor(target[index],device=env.device)
            term._processed_actions.copy_(dest)
            term.previous_target.copy_(dest)
        def no_reset(*args,**kw):
            raise AssertionError('Unexpected reset')
        from run_rise_restore_steps import Taps,IDS
        assert IDS==watch and raw.shape==target.shape==(31,896,14)
        tap=Taps(env,term,out)
        # The 0.04 rad slew cap applies to the three tracked planned paths. Other worlds retain their own original controls.
        assert np.max(np.abs(np.diff(target[:,[297,439,677]],axis=0)))<=.04001
        for role in ('first','repeat'):
            if role=='repeat':assert fork.restore()==got
            assert (env.common_step_counter,env._sim_step_counter)==(175,875)
            dest=out/(role+'.npz')
            assert not dest.exists()
            tap.start(role)
            full=[]
            with patch.object(term,'process_actions',recorded),patch.object(env.sim,'step',tap.step),patch.object(env,'_reset_idx',no_reset):
                for index in range(31):
                    tap.before(175+index)
                    _,_,_,timeout,_=env.step(torch.tensor(raw[index],device=env.device))
                    assert not timeout.any()
                    assert (env.common_step_counter,env._sim_step_counter)==(176+index,880+index*5)
                    sent=base.cpu(term._processed_actions)
                    np.testing.assert_array_equal(sent,target[index])
                    full.append(hashlib.sha256(sent.tobytes()).hexdigest())
                    if index in (0,9,19,28,30):
                        print('FIXED_INPUT',role,176+index,tap.pending,full[-1],flush=True)
            tap.before(206)
            assert tap.pending==155
            tap.meter.check()
            data={k:torch.stack(v).cpu().numpy() for k,v in tap.rows.items()}
            assert all(np.isfinite(v).all() for v in data.values())
            tap.role=None
            np.savez_compressed(dest,ids=IDS,full=full,**data)
            print('SAVED',role,hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
