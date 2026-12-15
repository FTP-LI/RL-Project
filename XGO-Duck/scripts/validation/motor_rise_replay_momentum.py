"""Replay two archived target sequences from a fresh disk-backed fork. No policy updates."""
from pathlib import Path
import copy,fcntl,json,hashlib,time
from unittest.mock import patch
import numpy as np
import torch,warp as wp
import getup_floor_wrench_trace as recorder
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork,save_fork
from getup_release_fork_state import digest,signature
from getup_support_credit_device import SolvedFloorLoad
ROOT=Path(__file__).resolve().parents[2]
STAGE="rise-replay-momentum"
RAW=ROOT/"records/evaluations"/STAGE/'motor'
EXP=ROOT/"records/experiments"/STAGE
OUT=ROOT/"records/reports"/STAGE
LOCAL=Path.home()/"XGO-Duck"/STAGE
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def read(f):return json.loads(f.read_bytes())
def save(f,v):f.write_text(json.dumps(v,indent=2)+'\n')
def check(f,h):
    assert sha(f)==h,f
    return f
def state_hash(x):return digest(signature(x))
def watch(*data):
    line=" ".join(map(str,data))
    print(line,flush=True)
    (EXP/'monitor.md').write_text('# 逐次固定执行器输入\n\n[试验条件](protocol.md) · [运行日志](motor.log) · [逐段进度](motor-progress.log)\n\n'+line+'\n\nRESTORE依次为编号、分组、顺序、目标序列和起始步。END记录已完成遍次。\n')
    with (EXP/'motor-progress.log').open('a') as f:f.write(line+'\n')

def main():
    task=read(ROOT/'project.json')
    s=task['staged_training_request']
    assert s['simulation_running'] and s['current_stage']==STAGE and not s['learning_running'] and not s['deployment_authorized_now']
    n=task['goal_execution']['rise_replay_momentum']
    spec=read(check(ROOT/n['motor'],n['motor_sha256']))
    for path,h in spec['sources'].items():check(ROOT/path,h)
    plan=read(ROOT/spec['source_plan'])
    assert plan['environment']['seed']==1257 and plan['composition']['foot_friction']==1.
    assert plan['floor']['samples']==3 and plan['floor']['tilt_deg']==15 and plan['support_delay']['threshold_bw']==.4
    src=ROOT/plan['record'];ledger=read(src/'collection.json')
    role='selected-first';meta=ledger['branches'][role];folder=src/role
    j=folder/'pivot-journal'
    check(j/'native-planner.mjb',spec['model_hash'])
    recorded=check(folder/'pre-roll-standing.npz',meta['standing_sha256'])
    with np.load(recorded) as z:raws,targets,modes=z['raw'],z['actual_target'],z['mode']
    proof=read(check(src/'handoff.json',ledger['handoff_sha256']))
    selected=read(check(j/'measured-selection.json',meta['measured-selection.json']))
    paths={}
    for rec in selected:
        if rec['status']=='planned':
            w=rec['world']
            with np.load(check(j/f'measured-path-{w}.npz',rec['path_sha256'])) as z:paths[w]=z['planned_qpos']
    ids=sorted(paths);ix=ids.index(297)
    assert len(ids)==10 and np.all(modes[75:450,ids]==0)
    assert set([677,439,297,167])<=set(ids)
    with np.load(check(j/'measured-entry.npz',meta['measured-entry.npz'])) as z:
        start={int(w):i for i,w in enumerate(z['worlds'])}
        ref_q=z['qpos'][[start[w] for w in ids]]
        ref_prev=z['previous'][[start[w] for w in ids]]
    home=np.array(plan['environment']['model_home'],np.float32)
    assert np.max(abs(raws[75:450,ids]+home-targets[75:450,ids]))<2e-5
    pos=Path.home()/'XGO-Duck/rise-nominal-reserve/physical.pt.gz'
    run=Path.home()/'XGO-Duck/rise-load-timing'/spec['parent_attempt']
    parent=read(check(ROOT/spec['parent'],spec['parent_hash']))
    assert run.is_dir() and parent['worlds']==ids and parent['seed']==1257
    assert not (RAW/'progress.json').exists() and not (RAW/'results.json').exists()
    measures=dict(worlds=ids,seed=1257,simulated=896,other_playback=886,hardware_io=False,learning_updates=0,
        starts=[],arms={},elapsed_controls=0)
    with base.setup(plan) as (env,actors):
        ctl=base.cmp.Composition(plan,actors,env.device)
        initial=base.make_fork(env,ctl,actors,plan)
        restored=load_fork(initial,pos,proof['sha256'])
        assert restored==proof['proof']
        del initial
        assert env.cfg.decimation==5 and env.step_dt==.02
        assert np.all(base.cpu(env.sim.model.geom_friction)[:,[12,30],0]==1.)
        term=env.action_manager.get_term("joint_pos")
        meter=SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
        rings=env.observation_manager._group_obs_term_delay_buffer['actor']
        def inputs():
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                meter.capture()
            ages=np.stack([base.cpu(rings[key]._current_lags[ids]) for key in ('base_ang_vel','projected_gravity')],-1)
            return dict(ages=ages,q=base.cpu(env.sim.data.qpos[ids]),v=base.cpu(env.sim.data.qvel[ids]),
                obs=base.cpu(env.obs_buf['actor'][ids]),prev=base.cpu(term.previous_target[ids]),
                loads=base.cpu(wp.to_torch(meter.normal)[ids,1:4]/meter.weight),
                head=base.cpu(env.scene["head_ground_contact"].data.found[ids]).reshape(len(ids),-1).any(1),
                feet=base.cpu(env.scene["feet_ground_contact"].data.found[ids]).reshape(len(ids),2,-1).any(-1))
        def no_reset(*a,**kw):raise AssertionError("unexpected reset")
        batch_hashes=[]
        def step(k,z,cmd):
            raw=raws[k-100].copy()
            raw[ids]=cmd['target']-home
            assert abs(cmd['target']-z['prev']).max()<=.040002
            assert (env.common_step_counter,env._sim_step_counter)==(k,k*5)
            _,_,done,timeout,_=env.step(torch.as_tensor(raw,device=env.device))
            assert not done.any() and not timeout.any()
            measures['elapsed_controls']+=1
            assert (env.common_step_counter,env._sim_step_counter)==(k+1,5*(k+1))
            sent=base.cpu(term._processed_actions)
            np.testing.assert_allclose(sent[ids],cmd['target'],atol=2e-5,rtol=0)
            batch_hashes.append(hashlib.sha256(sent.tobytes()).hexdigest())
            other=np.ones(len(sent),bool);other[ids]=False
            np.testing.assert_allclose(sent[other],targets[k-100,other],atol=2e-5,rtol=0)
            assert np.isfinite(sent).all() and np.isfinite(z['v']).all() and np.isfinite(z['q']).all()
            return dict(k=k,**z,**cmd,received=sent[ids],motor=base.cpu(env.sim.data.ctrl[ids]))
        def record(file,rows):
            np.savez_compressed(file,**{n:np.stack([x[n] for x in rows]) for n in rows[0]})
        archives=ROOT/spec['previous']
        history=read(check(archives/'results.json',spec['previous_hash']))
        assert history['worlds']==ids and history['seed']==1257
        selected=spec['meter_ids']
        measures.update(order=spec['order'],fixed=896,snapshots={})
        save(RAW/'progress.json',measures)
        with patch.object(env,'_reset_idx',no_reset):
            for tag in spec['tags']:
                snap=history['snapshots'][tag]
                measures['snapshots'][tag]=snap
                who=int(tag);loc=ids.index(who);start=snap['clock']
                assert snap['playback']==role=='selected-first'
                assert len(selected)==4 and who in selected
                fixed={}
                for suffix in ('a','b'):
                    n=tag+'-alternate-'+suffix
                    with np.load(check(archives/(n+'.npz'),history['arms'][n]['sha256'])) as old:
                        np.testing.assert_array_equal(old['k'][:10],np.arange(start,start+10))
                        fixed[suffix]=old['target'][:10].copy()
                np.testing.assert_array_equal(fixed['a'][0,loc],fixed['b'][0,loc])
                # Use the first logged drive stream for each of the two archived targets.
                with np.load(check(OUT/(tag+'.npz'),spec['streams'][tag])) as saved:
                    streams=torch.as_tensor(saved['ctrl'][:2,:,:14],device=env.device)
                assert list(spec['order'][0])[:2]==['a','b']
                split=base.make_fork(env,ctl,actors,plan)
                path=run/(snap['stem']+'.pt.gz')
                mem=torch.load(check(run/(snap['stem']+'.pt'),snap['memory_sha256']),map_location='cpu',weights_only=False)
                assert state_hash(mem)==snap['controller_inputs']
                for block,sequence in enumerate(spec['order'],1):
                    for number,code in enumerate(sequence,1):
                        proof=load_fork(split,path,snap['physical_sha256']) if number==1 else split.restore()
                        assert proof['physical']==snap['proof']['physical']
                        obs=inputs()
                        for field,value in mem['inputs'].items():
                            if field=='loads':
                                np.testing.assert_array_max_ulp(obs[field],value,maxulp=8)
                            else:np.testing.assert_array_equal(obs[field],value,err_msg=field)
                        label=f'{tag}-{block}-{number}-{code}'
                        watch('RESTORE',label,start)
                        planned=range(start,start+10)
                        trial=label
                        rows=[];sub=[];ticks=[];forces=[];capture_rows={};controls=[];post=[]
                        with patch.object(recorder,'WORLDS',selected):
                            capture=recorder.hook(env,None,capture_rows,window=[start,start+10])
                        expected=streams[0 if code=='a' else 1]
                        requested=[];reaction=[]
                        solve=env.sim.step
                        def probe():
                            data=env.sim.data
                            def value(field):return wp.to_torch(getattr(env.sim.wp_data,field))[who]
                            sub.append(torch.cat([data.qpos[who],data.qvel[who]]))
                            requested.append(data.ctrl[who].clone())
                            data.ctrl[who].copy_(expected[len(controls)])
                            controls.append(torch.cat([data.ctrl[who],value('qacc_warmstart')]))
                            solve()
                            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                                meter.capture()
                            reaction.append(torch.cat([value('qfrc_constraint'),value('qfrc_actuator'),value('qacc')]))
                            ticks.append(k)
                            capture(trial,k,meter,.004)
                            forces.append(value('qfrc_constraint')[:6].clone())
                            post.append(torch.cat([data.qpos[who],data.qvel[who],value('qfrc_actuator'),value('qacc')]))
                        for k in planned:
                            z=inputs()
                            u=fixed['a'][k-start].copy()
                            u[loc]=fixed[code][k-start,loc]
                            with patch.object(env.sim,'step',probe):
                                rows.append(step(k,z,dict(target=u)))
                        assert torch.equal(torch.stack(controls)[:,:14],expected)
                        end=inputs()
                        packet=RAW/(label+'.npz')
                        tail=RAW/(label+'-solves.npz')
                        record(packet,rows)
                        steps,*cols=zip(*capture_rows[trial])
                        np.testing.assert_array_equal(steps,np.repeat(list(planned),5))
                        wrench={n:torch.stack(x)[:,selected.index(who)].cpu().numpy() for n,x in
                            zip(['count','contacts','com','rot','load_newton'],cols)}
                        assert max(wrench['count'])<=64
                        wrench['contacts']=wrench['contacts'][:,:max(wrench['count'])]
                        np.savez_compressed(tail,**end,**wrench,constraint=torch.stack(forces).cpu().numpy(),
                            sub=torch.stack(sub).cpu().numpy(),ctrl=torch.stack(controls).cpu().numpy(),
                            post=torch.stack(post).cpu().numpy(),ticks=ticks,requested=torch.stack(requested).cpu().numpy(),reaction=torch.stack(reaction).cpu().numpy())
                        measures['arms'][label]=dict(physical=proof['physical'],sha256=sha(packet),tail=sha(tail),
                            sent=state_hash(np.stack([x['received'] for x in rows])),batch=digest(batch_hashes[-10:]))
                        watch('END',label,start+10,measures['elapsed_controls'])
                        save(RAW/'progress.json',measures)

                for code in ('a','b'):
                    copies=[x for name,x in measures['arms'].items() if name.startswith(tag+'-') and name.endswith('-'+code)]
                    assert len(copies)==8
                    for key in ('physical','sent','batch'):assert all(x[key]==copies[0][key] for x in copies)
                del split
            meter.check()
            assert len(measures['arms'])==48
        assert measures['elapsed_controls']==spec['max_controls']==480
        measures['physics_steps']=5*measures['elapsed_controls']
        save(RAW/'results.json',measures)
        watch('CLOSED',measures['elapsed_controls'],len(measures['arms']))
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
