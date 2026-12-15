"""Keep the real command path and log two identical action packets over twelve disk restores."""
from pathlib import Path
import fcntl,hashlib,json
from unittest.mock import patch
import numpy as np,torch
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-motor-replay'
exp=root/'records/experiments'/out.name
def read(f):return json.loads(f.read_bytes())
def check(f,h):
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h,f
    return f
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def log(*args):
    text=' '.join(map(str,args))
    print(text,flush=True)
    with (exp/'progress.log').open('a') as fp:fp.write(text+'\n')
    (exp/'monitor.md').write_text('# 297号电机输入对照\n\n[方案](protocol.md) · [进度](progress.log)\n\n'+text+'\n')
def main():
    project=read(root/'project.json');task=project['staged_training_request']
    assert task['simulation_running'] and task['current_stage']==out.name and not task['learning_running'] and not task['deployment_authorized_now']
    node=project['goal_execution']['rise_motor_replay']
    spec=read(check(root/node['protocol'],node['protocol_sha256']))
    for k,h in spec['sources'].items():check(root/k,h)
    prior=read(root/'records/evaluations/rise-wait-transfer/results.json')
    snap=prior['snapshots']['297-high']
    ids=prior['worlds'];w=297;h=ids.index(w)
    assert snap['playback']=='floor-a' and snap['clock']==348
    plan=read(root/'configs/experiments/rise_wait_floor.json')
    assert plan['environment']['seed']==1257 and plan['composition']['foot_friction']==1.
    ledger=read(root/plan['record']/'collection.json')
    with np.load(check(root/plan['record']/'floor-a/pre-roll-standing.npz',ledger['branches']['floor-a']['standing_sha256'])) as z:
        raws=z['raw'][248:250].copy()
        targets=z['actual_target'][248:250].copy()
    with np.load(check(root/'records/evaluations/rise-wait-transfer/297-high-original-a.npz',prior['arms']['297-high-original-a']['sha256'])) as z:
        assert z['k'][:2].tolist()==[348,349]
        raws[:,ids]=z['target'][:2]-np.array(plan['environment']['model_home'],np.float32)
        targets[:,ids]=z['received'][:2]
        initial=z['q'][0];velocity=z['v'][0];previous=z['prev'][0]
    assert raws.shape==targets.shape==(2,896,14)
    state=Path.home()/'XGO-Duck/rise-wait-pair'/spec['attempt']/'297-high.pt.gz'
    packet=dict(raw_sha=digest(raws),snapshot=snap['proof']['physical'],replays=[],world=w,seed=1257,
                physics_ms=4,controls=24,hardware_io=False,learning_updates=0)
    with base.setup(plan) as (env,actors):
        ctl=base.cmp.Composition(plan,actors,env.device)
        fork=base.make_fork(env,ctl,actors,plan)
        term=env.action_manager.get_term('joint_pos')
        solve=env.sim.step
        data=env.sim.wp_data
        assert env.cfg.decimation==5 and env.step_dt==.02
        assert np.allclose(env.sim.wp_model.opt.timestep.numpy(),.004,atol=1e-9,rtol=0)
        assert np.all(base.cpu(env.sim.model.geom_friction)[:,[12,30],0]==1.)
        def no_reset(*a,**kw):raise AssertionError('unexpected reset')
        ref=None
        # Preserve the original actuator calculation. Compare its output with a
        # recorded input only for the focal world, immediately before physics.
        sources={}
        for track in (1,3):
            with np.load(out.parent/'rise-contact-split'/f'repeat-{track}.npz') as z:
                sources[track]=np.stack([z[f'pre{k}_ctrl'] for k in range(10)])
        assert len(spec['order'])==12
        for repeat,track in enumerate(spec['order']):
            assert load_fork(fork,state,snap['physical_sha256'])==snap['proof']
            assert (env.common_step_counter,env._sim_step_counter)==(348,1740)
            for key,value in [(env.sim.data.qpos,initial),(env.sim.data.qvel,velocity),(term.previous_target,previous)]:
                np.testing.assert_array_equal(base.cpu(key[ids]),value)
            rows={};done=[];recorded=[]
            def capture(tag,contacts=False):
                for key in ('qpos','qvel','qacc_warmstart','ctrl','qfrc_smooth','qfrc_actuator','qfrc_constraint','nefc','qacc'):
                    arr=getattr(data,key).numpy()[w].copy()
                    assert np.isfinite(arr).all()
                    rows[tag+'_'+key]=arr
                if contacts:
                    n=int(data.nacon.numpy()[0])
                    ix=np.flatnonzero(data.contact.worldid.numpy()[:n]==w)
                    for key in ('geom','pos','dist','efc_address'):
                        rows[tag+'_'+key]=getattr(data.contact,key).numpy()[ix].copy()
                    m=int(data.nefc.numpy()[w])
                    for key in ('id','type','J','D','aref','vel','force'):
                        rows[tag+'_row_'+key]=getattr(data.efc,key).numpy()[w,:m].copy()
            def tick():
                n=len(done);assert n<10
                cmd=base.cpu(term._processed_actions).copy()
                np.testing.assert_allclose(cmd,targets[n//5],atol=2e-5,rtol=0)
                if n%5==0:recorded.append(cmd)
                else:np.testing.assert_array_equal(cmd,recorded[-1])
                original=base.cpu(env.sim.data.ctrl[w]).copy()
                rows[f'native{n}']=original
                expected=sources[track][n] if track else original
                if track:
                    env.sim.data.ctrl[w].copy_(torch.as_tensor(expected,device=env.device))
                capture('pre'+str(n))
                np.testing.assert_array_equal(rows[f'pre{n}_ctrl'],expected)
                solve()
                capture('post'+str(n),True)
                np.testing.assert_array_equal(rows[f'post{n}_ctrl'],expected)
                done.append(n)
            capture('start')
            for j in range(2):
                with patch.object(env.sim,'step',tick),patch.object(env,'_reset_idx',no_reset):
                    _,_,terminated,truncated,_=env.step(torch.as_tensor(raws[j],device=env.device))
                assert not terminated.any() and not truncated.any()
                assert (env.common_step_counter,env._sim_step_counter)==(349+j,5*(349+j))
                tag='refresh'+str(j)
                capture(tag,True)
                np.testing.assert_array_equal(rows[tag+'_qvel'],rows['post'+str(5*j+4)+'_qvel'])
                rows[tag+'_head']=np.array(bool(env.scene['head_ground_contact'].data.found[w].any().item()))
                rows[tag+'_feet']=base.cpu(env.scene['feet_ground_contact'].data.found[w]).reshape(2,-1).any(-1)
                log('RUN',repeat+1,'track',track,'end_ms',20*(j+1),'head',int(rows[tag+'_head']))
            assert len(done)==10
            sent=np.stack(recorded)
            if ref is None:ref=sent.copy()
            np.testing.assert_array_equal(ref,sent)
            rows['received']=sent[:,w]
            dst=out/f'repeat-{repeat+1}.npz'
            assert not dst.exists()
            np.savez_compressed(dst,**rows)
            packet['replays'].append(dict(track=track,file=dst.name,sha=hashlib.sha256(dst.read_bytes()).hexdigest(),
                received=digest(sent),physical=snap['proof']['physical']['state_sha256']))
    (out/'receipt.json').write_text(json.dumps(packet,indent=2)+'\n')
    log('CLOSED',len(packet['replays']),packet['controls'])
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
