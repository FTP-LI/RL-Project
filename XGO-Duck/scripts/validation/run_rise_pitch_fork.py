"""Late event branch: three restores before the first change in world 297. PC simulation only."""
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
STAGE="rise-pitch-fork"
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
    (EXP/'monitor.md').write_text('# 297号左髋局部对照\n\n[试验条件](protocol.md) · [运行日志](run.log) · [逐段进度](progress.log)\n\n'+line+'\n\nPREFIX为共同前段，FORK为保存快照，LIVE依次记录组别、控制步号和297号躯干转速，单位为rad/s。\n')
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
    n=task['goal_execution']['rise_pitch_fork']
    spec=read(check(ROOT/n['protocol'],n['protocol_sha256']))
    for path,h in spec['sources'].items():check(ROOT/path,h)
    plan=read(ROOT/spec['source_plan'])
    assert plan['environment']['seed']==1257 and plan['composition']['foot_friction']==1.
    assert plan['pitch_guard']==dict(offset=2,threshold=2e-5,slew=.04,prior_sensed_gate=19.,scoring_deg=15.)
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
        class LocalRise(NeckRelease):
            def __init__(self,*args):
                super().__init__(*args)
                self.cmds=[]
        def inputs():
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                meter.capture()
            return dict(q=base.cpu(env.sim.data.qpos[ids]),v=base.cpu(env.sim.data.qvel[ids]),
                obs=base.cpu(env.obs_buf['actor'][ids]),prev=base.cpu(term.previous_target[ids]),
                loads=base.cpu(wp.to_torch(meter.normal)[ids,1:4]/meter.weight),
                head=base.cpu(env.scene["head_ground_contact"].data.found[ids]).reshape(len(ids),-1).any(1),
                feet=base.cpu(env.scene["feet_ground_contact"].data.found[ids]).reshape(len(ids),2,-1).any(-1))
        def command(ctrl,k,z,limited):
            commands=[];requests=[];bounds=[];offsets=[];h=[]
            for i,w in enumerate(ids):
                r=ctrl[w]
                # Only the focus world can be perturbed. Neighbours give a repeatability reference.
                out=r.step(k-175,z['q'][i],z['v'][i],z['obs'][i],z['prev'][i],z['loads'][i,1:],bool(z['head'][i]))
                t=k-r.replay.entry if r.replay.entry is not None else -1
                pre=out.copy();candidate=out[2]
                if t>=0:
                    assert len(r.cmds)==t
                    if t==2:
                        t0=r.cmds[0];t1=float(z['prev'][i,2])
                        if t1<t0 and float(pre[2])>t1+2e-5:
                            candidate=np.float32(np.clip(t1+max(t1-t0,-.04),*cfg['limits'][2]))
                            if limited and w==297:out[2]=candidate
                    r.cmds.append(float(out[2]))
                bounds.append(candidate);offsets.append(t);requests.append(pre)
                commands.append(out);h.append(r.replay.history.copy())
            return dict(target=np.stack(commands),proposed=np.stack(requests),limit=np.array(bounds),offset=np.array(offsets),policy=np.stack(h))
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
        watch('RESTORE175',restored['physical']['state_sha256'],ids)
        with patch.object(env,'_reset_idx',no_reset):
            for attempt in range(spec['prefixes']):
                assert initial.restore()==restored
                first=inputs()
                np.testing.assert_array_equal(first['q'],ref_q)
                np.testing.assert_array_equal(first['prev'],ref_prev)
                agents={w:LocalRise(cfg,paths[w],ref_prev[i]) for i,w in enumerate(ids)}
                prefix=[];trigger=None
                for k in range(175,431):
                    z=inputs()
                    entry=agents[297].replay.entry
                    check_now=entry is not None and k-entry==2
                    if check_now:before=freeze(agents)
                    cmd=command(agents,k,z,False)
                    if cmd['proposed'][ix,2]-cmd['limit'][ix]>2e-5:
                        assert check_now
                        trigger=k;break
                    prefix.append(step(k,z,cmd))
                    if k%25==0:watch('PREFIX',attempt+1,k,entry)
                    if entry is not None and k-entry>=2:break
                fp=RAW/f'prefix-{attempt+1}.npz'
                record(fp,prefix)
                measures['starts'].append(dict(attempt=attempt+1,entry=entry,trigger=trigger,last_control=prefix[-1]['k'],trace=sha(fp)))
                save(RAW/'progress.json',measures)
                watch('ENTRY',attempt+1,entry,trigger)
                if trigger is not None:break
            if trigger is not None:
                # Physics has not advanced. Rewind only the CPU controller dry run, then save both.
                thaw(agents,before)
                late=base.make_fork(env,ctl,actors,plan)
                physical=run/'physical.pt.gz';memory=run/'controller.pt'
                assert not physical.exists()
                proof=dict(physical=late.plant.verify(),controller_sha256=late.expected)
                assert proof['physical']['counters']==[trigger,trigger*5]
                mem=dict(robots=before,inputs=z,original=cmd,ids=ids)
                torch.save(mem,memory)
                snap=dict(proof=proof,physical_sha256=save_fork(late,physical),memory_sha256=sha(memory),
                    controller_inputs=state_hash(mem),clock=trigger)
                save(RAW/'snapshot.json',snap);measures['snapshot']=snap
                watch('FORK',trigger,proof['physical']['state_sha256'])
                for role in ['original-a','original-b','pitch']:
                    assert load_fork(late,physical,snap['physical_sha256'])==proof
                    mem=torch.load(check(memory,snap['memory_sha256']),map_location='cpu',weights_only=False)
                    assert state_hash(mem)==snap['controller_inputs']
                    thaw(agents,mem['robots'])
                    rows=[]
                    assert state_hash(freeze(agents))==state_hash(before)
                    measures.setdefault('restores',{})[role]=dict(physical=late.plant.verify(),motion=state_hash(freeze(agents)))
                    for k in range(trigger,550):
                        z=inputs()
                        if k==trigger:
                            for field in z:
                                if field=='loads':
                                    np.testing.assert_array_max_ulp(z[field],mem['inputs'][field],maxulp=8)
                                    for thresh in (.01,.10):np.testing.assert_array_equal(z[field]>=thresh,mem['inputs'][field]>=thresh)
                                    measures['restores'][role]['load_delta']=float(abs(z[field]-mem['inputs'][field]).max())
                                    # Replay the already-read decision packet at this one boundary.
                                    z[field]=mem['inputs'][field].copy()
                                else:np.testing.assert_array_equal(z[field],mem['inputs'][field],err_msg=field)
                        cmd=command(agents,k,z,role=='pitch')
                        if k==trigger:
                            for name in ['proposed','limit','offset','policy']:np.testing.assert_array_equal(cmd[name],mem['original'][name])
                            diff=np.argwhere(cmd['target']!=mem['original']['target']).tolist()
                            assert diff==([[ix,2]] if role=='pitch' else [])
                        rows.append(step(k,z,cmd))
                        if (k-trigger)%10==0:watch('LIVE',role,k,round(float(np.linalg.norm(z['v'][ix,3:6])),5))
                    # Keep the endpoint at k550. No extra action and no extra physics step.
                    end=inputs()
                    dest=RAW/(role+'.npz');record(dest,rows)
                    tail=RAW/(role+'-550.npz')
                    np.savez_compressed(tail,**end)
                    measures['restores'][role]['tail']=sha(tail)
                    measures['arms'][role]=dict(sha256=sha(dest),first=trigger,last=k,restored=True)
                    save(RAW/'progress.json',measures)
            meter.check()
            assert trigger is None or len(measures['arms'])==3
        assert measures['elapsed_controls']<=spec['max_controls']
        measures['physics_steps']=5*measures['elapsed_controls']
        save(RAW/'results.json',measures)
        watch('CLOSED',measures['elapsed_controls'],len(measures['arms']))
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
