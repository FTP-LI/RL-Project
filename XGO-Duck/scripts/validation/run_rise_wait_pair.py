"""Compare 1 and 4 control waits after the same first eligible state. Offline simulation only."""
from pathlib import Path
import copy,fcntl,json,hashlib,time
from unittest.mock import patch
import numpy as np
import torch,warp as wp
import run_walk_speed_tracking as base
from getup_disk_fork import load_fork,save_fork
from getup_release_fork_state import digest,signature
from getup_support_credit_device import SolvedFloorLoad
from getup_live_measured_shift import guarded_actor
from test_standing_transfer_repeatability import NeckRelease
ROOT=Path(__file__).resolve().parents[2]
STAGE="rise-wait-pair"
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
    (EXP/'monitor.md').write_text('# 起身等待时长复核\n\n[试验条件](protocol.md) · [运行日志](run.log) · [逐段进度](progress.log)\n\n'+line+'\n\nPREFIX为共同前段，SNAPSHOT为保存快照，LIVE依次记录场景组、遍次、最短等待、步号、交接后经过的拍数和躯干转速。负数表示尚未交接。\n')
    with (EXP/'progress.log').open('a') as f:f.write(line+'\n')
def freeze(agents):
    return copy.deepcopy({w:dict(path=r.path,preload=r.preload,advance=r.advance,gap=r.gap,history=r.replay.history,
           count=r.replay.count,entry=r.replay.entry,first_lift=getattr(r,"first_lift",None),
           integral=r.replay.integral,reference=r.replay.law.reference,cmds=r.cmds,events=r.events) for w,r in agents.items()})
def thaw(agents,snap):
    for w,m in copy.deepcopy(snap).items():
        r=agents[w]
        for k in ('path','preload','advance','gap','cmds','events'):setattr(r,k,m[k])
        for k in ('count','entry','history','integral'):setattr(r.replay,k,m[k])
        if m["first_lift"] is not None:r.first_lift=m["first_lift"]
        elif hasattr(r,'first_lift'):delattr(r,'first_lift')
        r.replay.law.reference=m['reference']
    assert state_hash(freeze(agents))==state_hash(snap)
def main():
    task=read(ROOT/'project.json')
    s=task['staged_training_request']
    assert s['simulation_running'] and s['current_stage']==STAGE and not s['learning_running'] and not s['deployment_authorized_now']
    n=task['goal_execution']['rise_wait_pair']
    spec=read(check(ROOT/n['protocol'],n['protocol_sha256']))
    for path,h in spec['sources'].items():check(ROOT/path,h)
    plan=read(ROOT/spec['source_plan'])
    assert plan['environment']['seed']==1257 and plan['composition']['foot_friction']==1.
    assert plan['floor']['samples']==3 and plan['floor']['tilt_deg']==15 and plan['support_delay']['threshold_bw']==.4
    src=ROOT/plan['record'];ledger=read(src/'collection.json')
    role='floor-a';meta=ledger['branches'][role];folder=src/role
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
    LOCAL.mkdir(parents=True,exist_ok=True)
    run=LOCAL/spec['attempt'];run.mkdir()
    measures=dict(worlds=ids,seed=1257,simulated=896,other_playback=886,hardware_io=False,learning_updates=0,
        starts=[],arms={},elapsed_controls=0)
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
        from run_rise_wait_floor import WaitReplay
        rings=env.observation_manager._group_obs_term_delay_buffer['actor']
        class LocalRise(NeckRelease):
            def __init__(self,*args):
                super().__init__(*args)
                self.cmds=[]
                self.replay=WaitReplay(self.config)
                self.replay.filtered=True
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
        for name in ('floor-a','floor-b'):
            item=ledger['branches'][name]
            source=src/name
            with np.load(check(source/'pre-roll-standing.npz',item['standing_sha256'])) as z:
                records[name]=(z['raw'],z['actual_target'])
            for rec in read(check(source/'pivot-journal/measured-selection.json',item['measured-selection.json'])):
                if rec['world'] not in ids:continue
                with np.load(check(source/'pivot-journal'/('measured-path-%d.npz'%rec['world']),rec['path_sha256'])) as z:
                    np.testing.assert_array_equal(z['planned_qpos'],paths[rec['world']])
        keys=['297-low','297-high','439','677']
        snaps=measures['snapshots']={}
        watch('RESTORE175',restored['physical']['state_sha256'],ids)
        with patch.object(env,'_reset_idx',no_reset):
            for attempt in range(spec['prefixes']):
                arm=['floor-a','floor-b'][attempt%2]
                raws,targets=records[arm]
                assert initial.restore()==restored
                z=inputs()
                np.testing.assert_array_equal(z['q'],ref_q)
                np.testing.assert_array_equal(z['prev'],ref_prev)
                agents=fresh()
                prefix=[]
                for k in range(175,385):
                    cmd=command(agents,k,z)
                    prefix.append(step(k,z,cmd))
                    z=inputs()
                    if k%30==0:watch('PREFIX',attempt+1,arm,k,list(snaps))
                    for who in (297,439,677):
                        loc=ids.index(who)
                        if k<330 or cmd['first_ready'][loc]!=k or cmd['delay'][loc] not in (1,4):continue
                        original=int(cmd['delay'][loc])
                        tag=('297-low' if original==1 else '297-high') if who==297 else str(who)
                        if tag in snaps:continue
                        # Both minima preserve the same first command. Capture the next state
                        # before either variant can make a different decision. Freeze the loaded
                        # leg feedback, wait latch, sensor delay queues and physical warm start.
                        rp=agents[who].replay
                        assert rp.entry is None and len(rp.support)==5 and all(rp.outside)
                        low=min(rp.support)
                        assert original==(4 if low>=.4 else 1)
                        assert low==min(float(p['loads'][loc,1:].min()) for p in prefix[-5:])
                        late=base.make_fork(env,ctl,actors,plan)
                        physical=run/(tag+'.pt.gz');memory=run/(tag+'.pt')
                        assert not physical.exists() and not memory.exists()
                        state=dict(physical=late.plant.verify(),controller_sha256=late.expected)
                        assert state['physical']['counters']==[k+1,(k+1)*5]
                        mem=dict(robots=snapshot(agents),inputs=z,ids=ids)
                        torch.save(mem,memory)
                        snaps[tag]=dict(world=who,attempt=attempt+1,playback=arm,first=k,clock=k+1,
                            original=original,minimum=low,proof=state,physical_sha256=save_fork(late,physical),
                            memory_sha256=sha(memory),controller_inputs=state_hash(mem),motion=state_hash(mem['robots']))
                        del late
                        save(RAW/'snapshots.json',snaps)
                        watch('SNAPSHOT',tag,k+1,low,original)
                    if len(snaps)==len(keys):break
                dst=RAW/f'prefix-{attempt+1}.npz';record(dst,prefix)
                measures['starts'].append(dict(attempt=attempt+1,playback=arm,last_control=k,sha256=sha(dst)))
                save(RAW/'progress.json',measures)
                if len(snaps)==len(keys):break
            # Local, single-world diagnostic. No scene ID is introduced into the policy.
            measures['order']=spec['order']
            for tag in keys:
                if tag not in snaps:continue
                snap=snaps[tag]
                who=snap['world'];loc=ids.index(who);start=snap['clock']
                raws,targets=records[snap['playback']]
                late=base.make_fork(env,ctl,actors,plan)
                physical=run/(tag+'.pt.gz');memory=run/(tag+'.pt')
                for role in spec['order']:
                    assert load_fork(late,physical,snap['physical_sha256'])==snap['proof']
                    mem=torch.load(check(memory,snap['memory_sha256']),map_location='cpu',weights_only=False)
                    assert state_hash(mem)==snap['controller_inputs']
                    agents=rebuild(mem['robots'])
                    length=snap['original'] if role.startswith('original') else 5-snap['original']
                    assert agents[who].replay.delay==snap['original']
                    obs=inputs()
                    for field in obs:
                        if field=='loads':
                            np.testing.assert_array_max_ulp(obs[field],mem['inputs'][field],maxulp=8)
                            for bound in (.01,.1,.4):
                                np.testing.assert_array_equal(obs[field]>=bound,mem['inputs'][field]>=bound)
                        else:np.testing.assert_array_equal(obs[field],mem['inputs'][field],err_msg=field)
                    proof=dict(motion=state_hash(snapshot(agents)),physical=late.plant.verify(),
                               max_load_delta=float(abs(obs['loads']-mem['inputs']['loads']).max()))
                    assert proof['motion']==snap['motion'] and proof['physical']==snap['proof']['physical']
                    agents[who].replay.delay=length
                    rows=[]
                    for k in range(start,550):
                        z=mem['inputs'] if k==start else inputs()
                        cmd=command(agents,k,z)
                        rows.append(step(k,z,cmd))
                        if k==start or k%25==0:watch('LIVE',tag,role,length,k,int(cmd['offset'][loc]),
                            round(float(np.linalg.norm(z['v'][loc,3:6])),5))
                    end=inputs()
                    label=tag+'-'+role
                    path=RAW/(label+'.npz');tail=RAW/(label+'-550.npz')
                    record(path,rows);np.savez_compressed(tail,**end)
                    measures['arms'][label]=dict(restore=proof,sha256=sha(path),tail=sha(tail),wait=length,
                        entry=agents[who].replay.entry,first=start,last=k)
                    save(RAW/'progress.json',measures)
                del late
            meter.check()
            assert len(measures['arms'])==4*len(snaps)
        assert measures['elapsed_controls']<=spec['max_controls']
        measures['physics_steps']=5*measures['elapsed_controls']
        save(RAW/'results.json',measures)
        watch('CLOSED',measures['elapsed_controls'],len(measures['arms']))
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
