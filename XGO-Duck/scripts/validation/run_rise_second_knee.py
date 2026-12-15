"""Compare one command from the same post-handoff snapshot in an offline simulation."""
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
STAGE="rise-second-knee"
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
    (EXP/'monitor.md').write_text('# 交接第二拍右膝增量\n\n[试验条件](protocol.md) · [运行日志](run.log) · [逐段进度](progress.log)\n\n'+line+'\n\nRESTORE为读取旧快照。LIVE依次记录场景、遍次、步号、首拍是否干预和躯干转速。\n')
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
from check_getup_early_settled_dwell import Replay
from getup_value_bootstrap import td
from run_rise_knee_feedback import KneeReplay

def main():
    task=read(ROOT/'project.json')
    s=task['staged_training_request']
    assert s['simulation_running'] and s['current_stage']==STAGE and not s['learning_running'] and not s['deployment_authorized_now']
    n=task['goal_execution']['rise_second_knee']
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
        snaps=measures['snapshots']={}
        for tag in keys:
            snap=copy.deepcopy(parent['snapshots'][tag])
            assert snap['first']==snap['clock'] and snap['original']==0
            snap.update(order=spec['order'],wait=0)
            snaps[tag]=snap
            for suffix,key in [('.pt.gz','physical_sha256'),('.pt','memory_sha256')]:
                check(run/(snap['stem']+suffix),snap[key])
        measures['parent']=spec['parent_hash']
        measures['order']=spec['order']
        save(RAW/'progress.json',measures)
        # Build the shared trajectory once. Branch only at the second standing command.
        with patch.object(env,'_reset_idx',no_reset):
            for tag in keys:
                snap=snaps[tag]
                who=int(tag);loc=ids.index(who);origin=snap['clock']
                raws,targets=records[snap['playback']]
                pre=base.make_fork(env,ctl,actors,plan)
                assert load_fork(pre,run/(snap['stem']+'.pt.gz'),snap['physical_sha256'])==snap['proof']
                del pre
                mem=torch.load(check(run/(snap['stem']+'.pt'),snap['memory_sha256']),map_location='cpu',weights_only=False)
                assert state_hash(mem)==snap['controller_inputs']
                agents=rebuild(mem['robots'])
                eligible=bool(snap['eligible'] and snap['minimum']<.4)
                assert eligible==(who!=465)
                def install(branch):
                    if eligible:
                        rp=branch[who].replay
                        policy=KneeReplay(rp.r)
                        vars(policy).update(vars(rp))
                        policy.start=origin;policy.cap=spec['max_wait'];policy.minimum=np.deg2rad(spec['degrees'])
                        branch[who].replay=policy
                install(agents)
                assert agents[who].replay.entry is None
                prefix=[]
                for k in range(origin,origin+25):
                    z=mem['inputs'] if k==origin else inputs()
                    cmd=command(agents,k,z)
                    prefix.append(step(k,z,cmd))
                    if agents[who].replay.entry is not None:break
                entry=agents[who].replay.entry
                assert entry==k and cmd['offset'][loc]==0
                start=entry+1
                dst=RAW/(tag+'-prefix.npz');record(dst,prefix)
                start_obs=inputs()
                before=snapshot(agents)
                fork=base.make_fork(env,ctl,actors,plan)
                proof=dict(physical=fork.plant.verify(),controller_sha256=fork.expected)
                assert proof['physical']['counters']==[start,start*5]
                storage=LOCAL/tag;storage.mkdir(parents=True,exist_ok=False)
                physical=storage/'fork.pt.gz';memory=storage/'memory.pt'
                torch.save(dict(inputs=start_obs,robots=before),memory)
                info=dict(first=start,entry=entry,origin=origin,eligible=eligible,proof=proof,inputs=state_hash(start_obs),
                          robots=state_hash(before),prefix=sha(dst),physical_sha256=save_fork(fork,physical),memory_sha256=sha(memory))
                measures['branches'][tag]=info
                watch('FORK',tag,entry,start)
                expected=None
                for role in spec['order']:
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
                    rows=[];sub=[];ticks=[]
                    solve=env.sim.step
                    def probe():
                        data=env.sim.data
                        q0=data.qpos[who].clone();v0=data.qvel[who].clone()
                        solve()
                        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                            meter.capture()
                        def value(n):return wp.to_torch(getattr(env.sim.wp_data,n))[who]
                        sub.append(torch.cat([q0,v0,data.ctrl[who,12:13],value('qfrc_actuator')[18:19],
                             value('qfrc_constraint')[18:19],value('qacc')[18:19],data.qpos[who,19:20],
                             data.qvel[who,18:19],wp.to_torch(meter.normal)[who,1:4]/meter.weight]))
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
                            watch('RESTORE',tag,role,k,round(normal-prev,7),round(changed-prev,7))
                        if k<start+5:
                            with patch.object(env.sim,'step',probe):row=step(k,z,cmd)
                        else:row=step(k,z,cmd)
                        rows.append(row)
                        if k%40==0:watch('LIVE',tag,role,k,round(float(np.linalg.norm(z['v'][loc,3:6])),4))
                    end=inputs()
                    label=tag+'-'+role
                    path=RAW/(label+'.npz');tail=RAW/(label+'-550.npz')
                    np.testing.assert_array_equal(ticks,np.arange(start,start+5).repeat(5))
                    record(path,rows)
                    np.savez_compressed(tail,**end,sub=torch.stack(sub).cpu().numpy(),ticks=ticks)
                    measures['arms'][label]=dict(restore=proof,unmodified_cmd=expected,sha256=sha(path),tail=sha(tail),
                         normal=normal,changed=changed,prev=prev,first=start,last=k,entry=entry)
                    save(RAW/'progress.json',measures)
                    watch('END',label,measures['elapsed_controls'])
                del fork
            meter.check()
            assert len(measures['arms'])==16
        total=sum(x['first']-x['origin']+4*(550-x['first']) for x in measures['branches'].values())
        assert total==measures['elapsed_controls']<=spec['max_controls']
        measures['physics_steps']=total*5
        save(RAW/'results.json',measures)
        watch('CLOSED',total,16)
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
