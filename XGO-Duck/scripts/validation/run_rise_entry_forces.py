"""Replay archived targets with measured boundary corrections. Simulation diagnostics only."""
from pathlib import Path
import fcntl,hashlib,json
from unittest.mock import patch
import numpy as np,torch
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-entry-forces'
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
    (exp/'monitor.md').write_text('# 右膝与右踝接手动力学\n\n[方案](protocol.md) · [进度](progress.log)\n\n'+text+'\n')
def main():
    project=read(root/'project.json');task=project['staged_training_request']
    assert task['simulation_running'] and task['current_stage']==out.name and not task['learning_running'] and not task['deployment_authorized_now']
    node=project['goal_execution']['rise_entry_forces']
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
        for role,times in spec['windows'].items():
            assert fork.restore()==got
            b=ledger['branches'][role];part=b['chunks'][2]
            with np.load(check(folder/role/part['file'],part['sha256'])) as z:
                assert np.array_equal(z['control'],np.arange(301,401))
                q,v=z['qpos'],z['qvel']
            with np.load(check(folder/role/'pre-roll-standing.npz',b['standing_sha256'])) as z:
                raw,target=z['raw'],z['actual_target']
            windows={int(w):k for w,k in times.items()}
            end=max(windows.values())+5
            assert end<=400
            fields={w:{} for w in windows}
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
                solve()
                steps+=1
                if not watch:return
                ids=list(watch)
                m=data.nacon.numpy()[0]
                which=data.contact.worldid.numpy()[:m]
                fixed={z:getattr(data,z).numpy()[ids].copy() for z in
                       ('qpos','qvel','qfrc_smooth','qfrc_actuator','qfrc_constraint','qacc','qM','ctrl','nefc')}
                geo={z:getattr(data.contact,z).numpy()[:m] for z in ('geom','efc_address')}
                # Copy only the rows of interest from the full batch.
                cons={z:getattr(data.efc,z).numpy()[ids].copy() for z in ('J','force','type','id')}
                for j,w in enumerate(ids):
                    name=f'{(k-windows[w]+1)*5+n}_'
                    info=fields[w]
                    for key,x in fixed.items():info[name+key]=x[j]
                    for key,x in geo.items():info[name+key]=x[which==w].copy()
                    count=int(fixed['nefc'][j])
                    for key,x in cons.items():info[name+key]=x[j,:count].copy()
            steps=0
            log('BEGIN',role,windows)
            with patch.object(term,'process_actions',recorded),patch.object(env.sim,'step',tick),patch.object(env,'_reset_idx',no_reset):
                for k in range(175,end):
                    watch=[w for w,u in windows.items() if u-1<=k<=u+4]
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
            for w,u in windows.items():
                path=out/f'{role}-{w}.npz'
                assert not path.exists()
                np.savez_compressed(path,q=q[u-302:u-295,w],v=v[u-302:u-295,w],
                    targets=target[u-102:u-95,w],**fields[w])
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
