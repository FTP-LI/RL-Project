"""Replay archived targets with measured boundary corrections. Simulation diagnostics only."""
from pathlib import Path
import fcntl,hashlib,json
from unittest.mock import patch
import numpy as np,torch,warp as wp
import getup_floor_wrench_trace as recorder
from getup_support_credit_device import SolvedFloorLoad
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-early-wrench'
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
    (exp/'monitor.md').write_text('# 接手初期足底力矩复查\n\n[方案](protocol.md) · [进度](progress.log)\n\n'+text+'\n')
def main():
    project=read(root/'project.json');task=project['staged_training_request']
    assert task['simulation_running'] and task['current_stage']==out.name and not task['learning_running'] and not task['deployment_authorized_now']
    node=project['goal_execution']['rise_early_wrench']
    spec=read(check(root/node['protocol'],node['protocol_sha256']))
    for k,h in spec['sources'].items():check(root/k,h)
    plan=read(root/spec['source_plan'])
    folder=root/plan['record']
    ledger=read(check(folder/'collection.json',spec['ledger']))
    proof=read(check(folder/'handoff.json',ledger['handoff_sha256']))
    assert plan['environment']['seed']==1257 and plan['composition']['foot_friction']==1.
    assert proof['control']==175
    state=Path.home()/'XGO-Duck/rise-nominal-reserve/physical.pt.gz'
    report=dict(seed=1257,controls=0,physics_steps=0,hardware_io=False,learning_updates=0,targets={},files={},records={})
    with base.setup(plan) as (env,actors):
        ctl=base.cmp.Composition(plan,actors,env.device)
        fork=base.make_fork(env,ctl,actors,plan)
        term=env.action_manager.get_term('joint_pos')
        process=term.process_actions
        solve=env.sim.step
        data=env.sim.wp_data
        assert env.cfg.decimation==5 and env.step_dt==.02
        assert np.allclose(env.sim.wp_model.opt.timestep.numpy(),.004,atol=1e-9,rtol=0)
        assert np.all(base.cpu(env.sim.model.geom_friction)[:,[12,30],0]==1.)
        got=load_fork(fork,state,proof['sha256'])
        assert got==proof['proof']
        report['physical']=got['physical']['state_sha256']
        model=env.sim.mj_model
        report['geoms']={str(i):model.body(model.geom(i).bodyid[0]).name for i in range(model.ngeom)}
        log('RESTORED',report['physical'])
        def no_reset(*a,**kw):raise AssertionError('unexpected reset')
        meter=SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
        report['weight']=meter.weight
        for role,times in spec['windows'].items():
            assert fork.restore()==got
            b=ledger['branches'][role];part=b['chunks'][2]
            with np.load(check(folder/role/part['file'],part['sha256'])) as z:
                assert np.array_equal(z['control'],np.arange(301,401))
                q,v=z['qpos'],z['qvel']
            with np.load(check(folder/role/'pre-roll-standing.npz',b['standing_sha256'])) as z:
                raw,target=z['raw'],z['actual_target']
            windows={int(w):k for w,k in times.items()}
            end=max(windows.values())+10
            assert end<=400
            ids=sorted(windows)
            assert ids==[297,439,465,677]
            store={};samples=[]
            with patch.object(recorder,'WORLDS',ids):
                capture=recorder.hook(env,None,store,window=(300,401))
            def recorded(action):
                process(action)
                # Replay the exact delivered targets even if feedback after the initial
                # restore diverges. Never replace the computed motor control.
                dest=torch.as_tensor(target[k-100],device=env.device)
                term._processed_actions.copy_(dest)
                term.previous_target.copy_(dest)
            def tick():
                nonlocal steps
                n=steps%5
                if watch:
                    q0=env.sim.data.qpos[ids].clone()
                    v0=env.sim.data.qvel[ids].clone()
                solve()
                steps+=1
                if not watch:return
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                    meter.capture()
                capture(role,k,meter,.004)
                samples.append((q0,v0,env.sim.data.qpos[ids].clone(),env.sim.data.qvel[ids].clone(),
                                wp.to_torch(data.qfrc_constraint)[ids].clone(),wp.to_torch(data.ctrl)[ids].clone()))
            steps=0
            log('BEGIN',role,windows)
            with patch.object(term,'process_actions',recorded),patch.object(env.sim,'step',tick),patch.object(env,'_reset_idx',no_reset):
                for k in range(175,end):
                    watch=[w for w,u in windows.items() if u-3<=k<=u+9]
                    assert (env.common_step_counter,env._sim_step_counter)==(k,k*5)
                    if k>=301:
                        for a,x in [(env.sim.data.qpos,q[k-301]),(env.sim.data.qvel,v[k-301])]:
                            a.copy_(torch.as_tensor(x,device=env.device))
                            if watch:np.testing.assert_array_equal(base.cpu(a[watch]),x[watch])
                    _,_,stop,timeout,_=env.step(torch.as_tensor(raw[k-100],device=env.device))
                    assert not stop.any() and not timeout.any()
                    np.testing.assert_array_equal(base.cpu(term._processed_actions),target[k-100])
                    assert steps==(k-174)*5
                    if k%40==0 or watch:log('REPLAY',role,k,watch)
            report['targets'][role]=digest(target[75:end-100]);report['controls']+=end-175
            report['physics_steps']+=steps
            meter.check()
            tick_id,*columns=zip(*store[role])
            data_all={key:torch.stack(col).cpu().numpy() for key,col in zip(
                ['count','contacts','com','rot','normal','q0','v0','q1','v1','constraint','ctrl'],
                [*columns,*zip(*samples)])}
            assert data_all['count'].max()<=64
            for w,u in windows.items():
                path=out/f'{role}-{w}.npz'
                assert not path.exists()
                mask=(np.asarray(tick_id)>=u-3)&(np.asarray(tick_id)<u+10)
                np.testing.assert_array_equal(np.asarray(tick_id)[mask],np.repeat(np.arange(u-3,u+10),5))
                rows={key:value[mask,ids.index(w)] for key,value in data_all.items()}
                np.testing.assert_array_equal(rows['q0'][::5],q[u-304:u-291,w])
                np.testing.assert_array_equal(rows['v0'][::5],v[u-304:u-291,w])
                np.savez_compressed(path,q=q[u-304:u-290,w],v=v[u-304:u-290,w],
                    targets=target[u-104:u-90,w],**rows)
                report['files'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
                report['records'][path.name]=dict(entry=u,world=w,role=role)
    assert report['controls']==spec['controls'] and report['physics_steps']==spec['controls']*5
    (out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n')
    log('CLOSED',report['controls'],report['physics_steps'])
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
