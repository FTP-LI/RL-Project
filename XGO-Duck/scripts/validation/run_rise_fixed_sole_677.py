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
STAGE="rise-fixed-sole-677"
RAW=ROOT/"records/evaluations"/STAGE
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
    (EXP/'monitor.md').write_text('# 677号左脚接触与固定目标回放\n\n[试验条件](protocol.md) · [运行日志](run.log) · [逐段进度](progress.log)\n\n'+line+'\n\nSAVED依次为组别、起点、与历史摘要是否相同、位置最大差和速度最大差。END记录已完成遍次。\n')
    with (EXP/'progress.log').open('a') as f:f.write(line+'\n')

def main():
    task=read(ROOT/'project.json')
    s=task['staged_training_request']
    assert s['simulation_running'] and s['current_stage']==STAGE and not s['learning_running'] and not s['deployment_authorized_now']
    n=task['goal_execution']['rise_fixed_sole_677']
    spec=read(check(ROOT/n['protocol'],n['protocol_sha256']))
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
        # Replay the complete batch. Only world 677 may switch from archived A to B after the fork.
        src0=ROOT/spec['previous']
        history=read(check(src0/'results.json',spec['previous_hash']))
        assert history['worlds']==ids and history['seed']==1257
        snap=history['snapshots']['run2']
        assert snap['clock']==347 and snap['playback']==role
        who=677;loc=ids.index(who)
        selected=spec['meter_ids']
        assert len(selected)==4 and who in selected
        LOCAL.mkdir(exist_ok=True)
        assert not list(LOCAL.iterdir())
        def restore_observation(expected):
            obs=inputs()
            for field,value in expected.items():
                if field=='loads':
                    np.testing.assert_array_max_ulp(obs[field],value,maxulp=8)
                    for bound in (.01,.1,.4):np.testing.assert_array_equal(obs[field]>=bound,value>=bound)
                else:np.testing.assert_array_equal(obs[field],value,err_msg=field)
            return obs
        measures.update(order=spec['order'],origin=snap['proof'],fixed=896)
        save(RAW/'progress.json',measures)
        with patch.object(env,'_reset_idx',no_reset):
            for tag in spec['tags']:
                assert history['snapshots'][tag]==snap
                fixed={}
                for suffix in ('a','b'):
                    n=tag+'-original-'+suffix
                    with np.load(check(src0/(n+'.npz'),history['arms'][n]['sha256'])) as old:
                        np.testing.assert_array_equal(old['k'][:40],np.arange(347,387))
                        fixed[suffix]=old['target'][:40].copy()
                        if suffix=='a':
                            ref={x:old[x][16].copy() for x in ('q','v')}
                            initial_q=old['q'][0].copy()
                np.testing.assert_array_equal(fixed['a'][:16],fixed['b'][:16])
                np.testing.assert_array_equal(fixed['a'][16:18,loc],fixed['b'][16:18,loc])
                late=base.make_fork(env,ctl,actors,plan)
                assert load_fork(late,run/(snap['stem']+'.pt.gz'),snap['physical_sha256'])==snap['proof']
                del late
                watch('PREFIX',tag,347)
                pre=[]
                for k in range(347,363):
                    obs=inputs()
                    if k==347:np.testing.assert_array_equal(obs['q'],initial_q)
                    pre.append(step(k,obs,dict(target=fixed['a'][k-347])))
                record(RAW/(tag+'-prefix.npz'),pre)
                shared=inputs()
                split=base.make_fork(env,ctl,actors,plan)
                before=split.plant.verify()
                assert before['counters']==[363,1815]
                path=LOCAL/(tag+'.pt.gz')
                saved=save_fork(split,path)
                prev,=[x for x in history['starts'] if x['tag']==tag]
                same=before==prev['physical']
                dq=float(abs(ref['q'][loc]-shared['q'][loc]).max())
                dv=float(abs(ref['v'][loc]-shared['v'][loc]).max())
                measures['starts'].append(dict(tag=tag,k=363,physical=before,archive=saved,original=prev['physical'],
                    same=same,dq_max=dq,dv_max=dv,prefix=sha(RAW/(tag+'-prefix.npz'))))
                watch('SAVED',tag,363,int(same),dq,dv)
                for ii,role in enumerate(spec['order']):
                    # The first restore reloads the on-disk snapshot. Later restores use those same loaded arrays.
                    proof=load_fork(split,path,saved) if ii==0 else split.restore()
                    assert proof['physical']==before
                    restore_observation(shared)
                    watch('RESTORE',tag,role,363)
                    rows=[];sub=[];ticks=[];forces=[];capture_rows={};controls=[];post=[]
                    planned=range(363,387)
                    with patch.object(recorder,'WORLDS',selected):
                        capture=recorder.hook(env,None,capture_rows,window=[363,387])
                    solve=env.sim.step
                    def probe():
                        data=env.sim.data
                        def value(field):return wp.to_torch(getattr(env.sim.wp_data,field))[who]
                        sub.append(torch.cat([data.qpos[who],data.qvel[who]]))
                        controls.append(torch.cat([data.ctrl[who],value('qacc_warmstart')]))
                        solve()
                        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                            meter.capture()
                        ticks.append(k)
                        capture(role,k,meter,.004)
                        forces.append(value('qfrc_constraint')[:6].clone())
                        post.append(torch.cat([data.qpos[who],data.qvel[who],value('qfrc_actuator'),value('qacc')]))
                    for k in planned:
                        z=inputs()
                        u=fixed['a'][k-347].copy()
                        u[loc]=fixed[role[0]][k-347,loc]
                        with patch.object(env.sim,'step',probe):
                            rows.append(step(k,z,dict(target=u)))
                    end=inputs()
                    label=tag+'-'+role
                    packet=RAW/(label+'.npz')
                    tail=RAW/(label+'-solves.npz')
                    record(packet,rows)
                    steps,*cols=zip(*capture_rows[role])
                    np.testing.assert_array_equal(steps,np.repeat(list(planned),5))
                    wrench={n:torch.stack(x)[:,selected.index(who)].cpu().numpy() for n,x in
                        zip(['count','contacts','com','rot','load_newton'],cols)}
                    assert max(wrench['count'])<=64
                    wrench['contacts']=wrench['contacts'][:,:max(wrench['count'])]
                    np.savez_compressed(tail,**end,**wrench,constraint=torch.stack(forces).cpu().numpy(),
                        sub=torch.stack(sub).cpu().numpy(),ctrl=torch.stack(controls).cpu().numpy(),
                        post=torch.stack(post).cpu().numpy(),ticks=ticks)
                    measures['arms'][label]=dict(physical=proof['physical'],sha256=sha(packet),tail=sha(tail),
                        sent=state_hash(np.stack([x['received'] for x in rows])),batch=digest(batch_hashes[-24:]))
                    watch('END',tag,role,387,measures['elapsed_controls'])
                    save(RAW/'progress.json',measures)
                for a,b in [('a1','a2'),('b1','b2')]:
                    left,right=[measures['arms'][tag+'-'+arm] for arm in (a,b)]
                    for key in ('physical','sent','batch'):assert left[key]==right[key]
                del split
            meter.check()
            assert len(measures['arms'])==16
        assert measures['elapsed_controls']==spec['max_controls']==448
        measures['physics_steps']=5*measures['elapsed_controls']
        save(RAW/'results.json',measures)
        watch('CLOSED',measures['elapsed_controls'],len(measures['arms']))
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
