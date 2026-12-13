"""One recorded-action step from a verified full-state restore. No reset or controller update beyond k176."""
from pathlib import Path
import fcntl,hashlib,json
from unittest.mock import patch
import numpy as np,torch
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork
root=Path(__file__).resolve().parents[2]
out=root/'records/evaluations/rise-first-solver'
def check(f,h):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h,f
    return f
def read(f):return json.loads(f.read_bytes())
def main():
    project=read(root/'project.json')
    task=project['staged_training_request']
    assert task['simulation_running'] and task['current_stage']==out.name and not task['learning_running'] and not task['deployment_authorized_now']
    node=project['goal_execution']['rise_first_solver']
    spec=read(check(root/node['protocol'],node['protocol_sha256']))
    for k,h in spec['source'].items():check(root/k,h)
    plan=read(root/'configs/experiments/rise_memory_pair.json')
    folder=root/plan['record']
    ledger=read(folder/'collection.json')
    proof=read(folder/'handoff.json')
    assert proof['control']==175
    assert plan['environment']['seed']==1257 and plan['composition']['foot_friction']==1.
    s=folder/'selected-first/pre-roll-standing.npz'
    with np.load(check(s,ledger['branches']['selected-first']['standing_sha256'])) as z:
        raw,target=z['raw'][75],z['actual_target'][75]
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
            dest=torch.as_tensor(target,device=env.device)
            term._processed_actions.copy_(dest)
            term.previous_target.copy_(dest)
        def no_reset(*args,**kw):
            raise AssertionError('Unexpected reset')
        for role in ['first','repeat']:
            if role=='repeat':assert fork.restore()==got
            assert (env.common_step_counter,env._sim_step_counter)==(175,875)
            assert not (out/(role+'.npz')).exists()
            rows={};done=[]
            def capture(tag,contacts=False):
                for key in ('qpos','qvel','qacc','qacc_warmstart','ctrl','qfrc_smooth','qfrc_actuator','qfrc_constraint','solver_niter','nefc','qfrc_applied','xfrc_applied'):
                    arr=getattr(data,key).numpy().copy()
                    assert np.isfinite(arr).all(),(tag,key)
                    rows[tag+'_'+key]=arr
                if contacts:
                    n=int(data.nacon.numpy()[0])
                    worlds=data.contact.worldid.numpy()[:n]
                    for w in watch:
                        prefix=tag+'_'+str(w)+'_'
                        ix=np.flatnonzero(worlds==w)
                        for key in ('geom','pos','dist','efc_address'):
                            rows[prefix+key]=getattr(data.contact,key).numpy()[ix].copy()
                        m=int(data.nefc.numpy()[w])
                        for key in ('id','type','J','D','aref','vel','force'):
                            rows[prefix+'row_'+key]=getattr(data.efc,key).numpy()[w,:m].copy()
            def tick():
                i=len(done)+1
                assert i<=5
                np.testing.assert_array_equal(base.cpu(term._processed_actions),target)
                capture('pre'+str(i))
                solve()
                capture('post'+str(i),True)
                done.append(i)
                print('SOLVE',role,i,env.common_step_counter,env._sim_step_counter,flush=True)
            capture('restore')
            with patch.object(term,'process_actions',recorded),patch.object(env.sim,'step',tick),patch.object(env,'_reset_idx',no_reset):
                env.step(torch.tensor(raw,device=env.device))
            assert len(done)==5 and (env.common_step_counter,env._sim_step_counter)==(176,880)
            capture('refresh',True)
            np.testing.assert_array_equal(rows['post5_qvel'],rows['refresh_qvel'])
            np.savez_compressed(out/(role+'.npz'),**rows)
            print('SAVED',role,len(rows),flush=True)
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
