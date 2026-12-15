"""Resolve each 4ms solver pass after handoff. Replay the archived states and policies unchanged."""
from pathlib import Path
from schedule_rise_pivot_contact import schedule
import copy,fcntl,json,hashlib,time
from unittest.mock import patch
import numpy as np
import torch,warp as wp
import getup_floor_wrench_trace as recorder
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork,save_fork
from getup_release_fork_state import digest,signature
from getup_support_credit_device import SolvedFloorLoad
from getup_live_measured_shift import guarded_actor
from test_standing_transfer_repeatability import NeckRelease
ROOT=Path(__file__).resolve().parents[2]
import sys
# Same physics and commands. Only the order of independent restores differs.
swap='--swap' in sys.argv
holdout='--holdout' in sys.argv
assert not (swap and holdout)
alternate=['baseline-a','probe-a','baseline-b','probe-b']
STAGE='rise-second-spin' if holdout else 'rise-spin-order' if swap else 'rise-spin-steps'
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
    (EXP/'monitor.md').write_text('# 677号逐次求解复查\n\n[试验条件](protocol.md) · [运行日志](run.log) · [逐段进度](progress.log)\n\n'+line+'\n\nRESTORE为读取旧快照。LIVE依次记录场景、遍次、步号和躯干转速。\n')
    with (EXP/'progress.log').open('a') as f:f.write(line+'\n')
from run_rise_second_knee import freeze,thaw,KneeReplay

def main():
    task=read(ROOT/'project.json')
    s=task['staged_training_request']
    assert s['simulation_running'] and s['current_stage']==STAGE and not s['learning_running'] and not s['deployment_authorized_now']
    n=task['goal_execution'][STAGE.replace('-','_')]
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
        branches={},arms={},elapsed_controls=0)
    with base.setup(plan) as (env,actors):
        ctl=base.cmp.Composition(plan,actors,env.device)
        initial=base.make_fork(env,ctl,actors,plan)
        restored=load_fork(initial,pos,proof['sha256'])
        assert restored==proof['proof']
        assert env.cfg.decimation==5 and env.step_dt==.02
        assert np.all(base.cpu(env.sim.model.geom_friction)[:,[12,30],0]==1.)
        term=env.action_manager.get_term("joint_pos")
        meter=SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
        model=env.sim.mj_model;names=plan['walking']['joint_names']
        cfg=dict(model=model,addr=np.asarray([model.jnt_qposadr[model.joint('robot/'+n).id] for n in names]),
            names=names,home=home,stand=np.array(plan['policy_home']['stand-and-base'],np.float32),
            limits=np.array(plan['environment']['joint_limits'],np.float32),gate=plan['upright_transfer'],
            actor=guarded_actor(plan['models']['stand-and-base'],'cpu'),legs=[i for i,n in enumerate(names) if n.startswith(('left_','right_'))])
        assert names[2]=='left_hip_pitch'
        # The live handoff controller overwrites history and command fields before querying the actor.
        # The other 886 worlds receive their recorded motor stream to preserve batch geometry.
        rings=env.observation_manager._group_obs_term_delay_buffer['actor']
        class LocalRise(NeckRelease):
            def __init__(self,*args):
                super().__init__(*args)
                self.cmds=[]
        def inputs():
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                meter.capture()
            ages=np.stack([base.cpu(rings[key]._current_lags[ids]) for key in ('base_ang_vel','projected_gravity')],-1)
            return dict(ages=ages,q=base.cpu(env.sim.data.qpos[ids]),v=base.cpu(env.sim.data.qvel[ids]),
                obs=base.cpu(env.obs_buf['actor'][ids]),prev=base.cpu(term.previous_target[ids]),
                loads=base.cpu(wp.to_torch(meter.normal)[ids,1:4]/meter.weight),
                head=base.cpu(env.scene["head_ground_contact"].data.found[ids]).reshape(len(ids),-1).any(1),
                feet=base.cpu(env.scene["feet_ground_contact"].data.found[ids]).reshape(len(ids),2,-1).any(-1))
        def command(ctrl,k,z):
            commands=[];offsets=[];h=[];delay=[];ready=[]
            for i,w in enumerate(ids):
                r=ctrl[w]
                sent=r.step(k-175,z['q'][i],z['v'][i],z['obs'][i],z['prev'][i],z['loads'][i,1:],bool(z['head'][i]))
                rp=r.replay
                commands.append(sent);h.append(rp.history.copy())
                offsets.append(k-rp.entry if rp.entry is not None else -1)
                delay.append(getattr(rp,'delay',-1))
                ready.append(getattr(rp,'first_ready',-1))
            return dict(target=np.stack(commands),offset=np.array(offsets),policy=np.stack(h),
                        delay=np.array(delay),first_ready=np.array(ready))
        def no_reset(*a,**kw):raise AssertionError("unexpected reset")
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
            other=np.ones(len(sent),bool);other[ids]=False
            np.testing.assert_allclose(sent[other],targets[k-100,other],atol=2e-5,rtol=0)
            assert np.isfinite(sent).all() and np.isfinite(z['v']).all() and np.isfinite(z['q']).all()
            return dict(k=k,**z,**cmd,received=sent[ids],motor=base.cpu(env.sim.data.ctrl[ids]))
        def record(file,rows):
            np.savez_compressed(file,**{n:np.stack([x[n] for x in rows]) for n in rows[0]})
        def fresh():
            return {w:LocalRise(cfg,paths[w],ref_prev[i]) for i,w in enumerate(ids)}
        def snapshot(ctrl):
            fixed=freeze(ctrl)
            for w,r in ctrl.items():
                fixed[w]['gate_memory']=copy.deepcopy({key:getattr(r.replay,key)
                    for key in ('support','outside','delay','first_ready','filtered') if hasattr(r.replay,key)})
            return fixed
        def rebuild(memory):
            agents=fresh()
            for w,r in agents.items():
                for name,value in memory[w]['gate_memory'].items():setattr(r.replay,name,copy.deepcopy(value))
            thaw(agents,{w:{k:v for k,v in x.items() if k!='gate_memory'} for w,x in memory.items()})
            assert state_hash(snapshot(agents))==state_hash(memory)
            return agents
        records={}
        for name in ('selected-first','selected-repeat'):
            item=ledger['branches'][name]
            source=src/name
            with np.load(check(source/'pre-roll-standing.npz',item['standing_sha256'])) as z:
                records[name]=(z['raw'],z['actual_target'])
            for rec in read(check(source/'pivot-journal/measured-selection.json',item['measured-selection.json'])):
                if rec['world'] not in ids:continue
                with np.load(check(source/'pivot-journal'/('measured-path-%d.npz'%rec['world']),rec['path_sha256'])) as z:
                    np.testing.assert_array_equal(z['planned_qpos'],paths[rec['world']])
        keys=[str(w) for w in spec['focus']]
        assert names[12:14]==['right_knee','right_ankle'] and cfg['addr'][12:].tolist()==[19,20]
        assert cfg['addr'][3]==10 and names[3]=='left_knee'

        saved=read(ROOT/spec['source_fork'])
        tag='677';who=677;loc=ids.index(who)
        assert keys==[tag] and saved['worlds']==ids and saved['order']==spec['order']
        info=saved['branches'][tag];snap=saved['snapshots'][tag]
        start,entry,origin=info['first'],info['entry'],info['origin']
        assert (start,entry,origin)==(356,355,347) and info['eligible']
        raws,targets=records[snap['playback']]
        storage=LOCAL.parent/'rise-second-knee'/tag
        memory=torch.load(check(storage/'memory.pt',info['memory_sha256']),map_location='cpu',weights_only=False)
        before,start_obs=memory['robots'],memory['inputs']
        assert state_hash(before)==info['robots'] and state_hash(start_obs)==info['inputs']
        fork=base.make_fork(env,ctl,actors,plan)
        proof=load_fork(fork,storage/'fork.pt.gz',info['physical_sha256'])
        assert proof==info['proof']
        def install(agents):
            rp=agents[who].replay
            policy=KneeReplay(rp.r)
            vars(policy).update(vars(rp))
            policy.start=origin;policy.cap=spec['max_wait'];policy.minimum=np.deg2rad(spec['degrees'])
            agents[who].replay=policy
        sequence=spec.get('execution',spec['order'])
        assert sequence==(alternate if holdout else ['probe-a','baseline-a','baseline-b','probe-b'] if swap else saved['order'])
        if swap or holdout:measures['execution']=sequence
        measures.update(branch=info,order=spec['order'],groups=spec['groups'],window=spec['window'])
        save(RAW/'progress.json',measures)
        expected=None;eligible=True
        with patch.object(env,'_reset_idx',no_reset):
            for group in range(1,spec['groups']+1):
                for role in sequence:
                    assert fork.restore()==proof
                    current=inputs()
                    for key in start_obs:
                        if key=='loads':
                            np.testing.assert_allclose(current[key],start_obs[key],rtol=0,atol=2e-6)
                            for edge in (.01,.10,.4):np.testing.assert_array_equal(current[key]>=edge,start_obs[key]>=edge)
                        else:np.testing.assert_array_equal(current[key],start_obs[key])
                    agents=rebuild(before);install(agents)
                    assert state_hash(snapshot(agents))==info['robots']
                    assert agents[who].replay.entry==entry
                    trace=str(group)+"-"+role
                    rows=[];sub=[];ticks=[];cohort=[]
                    solve=env.sim.step
                    def probe():
                        data=env.sim.data
                        q0=data.qpos[who].clone();v0=data.qvel[who].clone()
                        solve()
                        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                            meter.capture()
                        def value(n):return wp.to_torch(getattr(env.sim.wp_data,n))[who]
                        # A solved force and the updated velocity are co-timed. Keep both sides of integration.
                        sub.append(torch.cat([q0,v0,data.qpos[who],data.qvel[who],
                            wp.to_torch(meter.normal)[who,1:4]/meter.weight,
                            value('qfrc_constraint'),value('qfrc_actuator'),value('qacc'),data.ctrl[who]]))
                        if holdout:
                            # Copy this solve's left-foot force before the next forward refresh.
                            cohort.append((wp.to_torch(meter.normal)[ids,2]/meter.weight).clone())
                        ticks.append(k)
                    for k in range(start,550):
                        z=start_obs if k==start else inputs()
                        cmd=command(agents,k,z)
                        if k==start:
                            assert cmd['offset'][loc]==1
                            if expected is None:expected=state_hash(cmd)
                            assert expected==state_hash(cmd)
                            prev=float(z['prev'][loc,12]);normal=float(cmd['target'][loc,12])
                            # Reduce one positive increment, never reverse the sign or change model history.
                            if eligible and role.startswith('probe'):
                                cmd['target'][loc,12]-=min(spec['reduction_rad'],max(0.,normal-prev))
                            changed=float(cmd['target'][loc,12])
                            assert cfg['limits'][12,0]<=changed<=cfg['limits'][12,1]
                            watch('RESTORE',tag,trace,k,round(normal-prev,7),round(changed-prev,7))
                        if spec['window'][0]<=k<=spec['window'][1]:
                            with patch.object(env.sim,'step',probe):row=step(k,z,cmd)
                        else:row=step(k,z,cmd)
                        rows.append(row)
                        if k%40==0:watch('LIVE',tag,trace,k,round(float(np.linalg.norm(z['v'][loc,3:6])),4))
                    end=inputs()
                    label=trace
                    path=RAW/(label+'.npz');tail=RAW/(label+'-550.npz')
                    np.testing.assert_array_equal(ticks,np.arange(start,spec['window'][1]+1).repeat(5))
                    record(path,rows)
                    data_sub=torch.stack(sub).cpu().numpy()
                    assert data_sub.shape==(350,159) and np.isfinite(data_sub).all(),data_sub.shape
                    if holdout:
                        end['solved_left']=torch.stack(cohort).cpu().numpy()
                        assert end['solved_left'].shape==(350,10)
                        np.testing.assert_array_equal(end['solved_left'][:,loc],data_sub[:,83])
                    np.savez_compressed(tail,**end,sub=data_sub,ticks=ticks)
                    measures['arms'][label]=dict(restore=proof,unmodified_cmd=expected,sha256=sha(path),tail=sha(tail),
                         normal=normal,changed=changed,prev=prev,first=start,last=k,entry=entry)
                    save(RAW/'progress.json',measures)
                    watch('END',label,measures['elapsed_controls'])
                meter.check()
            del fork
            assert len(measures['arms'])==8
        total=measures['elapsed_controls']
        assert total==spec['max_controls']==8*(550-start)
        measures['physics_steps']=total*5
        save(RAW/'results.json',measures)
        watch('CLOSED',total,8)
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
