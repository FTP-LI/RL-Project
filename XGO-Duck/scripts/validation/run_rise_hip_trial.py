"""Same-state right hip roll increment test. PC simulation only."""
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
STAGE="rise-hip-trial"
RAW=ROOT/"records/evaluations"/STAGE
EXP=ROOT/"records/experiments"/STAGE
OUT=ROOT/"records/reports"/STAGE
LOCAL=Path.home()/"XGO-Duck"/"rise-pitch-fork"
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
    (EXP/'monitor.md').write_text('# 297号右髋侧摆对照\n\n[试验条件](protocol.md) · [运行日志](run.log) · [逐段进度](progress.log)\n\n'+line+'\n\nPREFIX为共同前段，SAVED为新快照。DONE依次列出组别、触发步、实际调整步和评分期最大总转速。a、b保持原输出，cap仅在当拍有足够增量时执行。\n')
    with (EXP/'progress.log').open('a') as f:f.write(line+'\n')
from run_rise_pitch_fork import freeze,thaw

def main():
    task=read(ROOT/'project.json')
    s=task['staged_training_request']
    assert s['simulation_running'] and s['current_stage']==STAGE and not s['learning_running'] and not s['deployment_authorized_now']
    n=task['goal_execution']['rise_hip_trial']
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
        ref_prev=z['previous'][[start[w] for w in ids]]
    home=np.array(plan['environment']['model_home'],np.float32)
    assert np.max(abs(raws[75:450,ids]+home-targets[75:450,ids]))<2e-5
    run=LOCAL/spec['attempt']
    snap=read(RAW.parent/'rise-pitch-fork'/'snapshot.json')
    assert snap==read(RAW.parent/'rise-pitch-fork'/'results.json')['snapshot']
    assert snap['clock']==349 and spec['cap']==.02
    physical=run/'physical.pt.gz'
    memory=run/'controller.pt'
    measures=dict(worlds=ids,seed=1257,simulated=896,other_playback=886,hardware_io=False,learning_updates=0,
        elapsed_controls=0,snapshot=snap)
    with base.setup(plan) as (env,actors):
        ctl=base.cmp.Composition(plan,actors,env.device)
        late=base.make_fork(env,ctl,actors,plan)
        proof=snap['proof']
        assert proof['physical']['counters']==[349,1745]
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
        # Each prefix originates at 349, sharing the validated left pitch intervention.
        # Save the physical state before the test command. Dry-running the CPU controller
        # does not advance physics; restore its pre-command memory for every comparison.
        from preview_rise_right_pitch_response import rate,room,support
        assert names[10]=='right_hip_roll' and names[0]=='left_hip_yaw'
        branch_dir=LOCAL.parent/STAGE/spec['series']
        branch_dir.mkdir(parents=True,exist_ok=False)
        def fresh(memory):
            agents={w:LocalRise(cfg,paths[w],ref_prev[i]) for i,w in enumerate(ids)}
            thaw(agents,memory)
            return agents
        def matched(z,ref):
            for field in z:
                if field!='loads':np.testing.assert_array_equal(z[field],ref[field],err_msg=field)
            np.testing.assert_array_max_ulp(z['loads'],ref['loads'],maxulp=8)
            for limit in (.01,.10):np.testing.assert_array_equal(z['loads']>=limit,ref['loads']>=limit)
            delta=float(np.max(abs(z['loads']-ref['loads'])))
            z['loads']=ref['loads'].copy()
            return delta
        incoming=torch.load(check(memory,snap['memory_sha256']),map_location='cpu',weights_only=False)
        assert state_hash(incoming)==snap['controller_inputs'] and incoming['ids']==ids
        measures.update(triggers=[],starts=[],scenes={})
        from getup_floor_wrench_trace import hook,WORLDS
        assert WORLDS[0]==297
        sim=env.sim
        recorder=SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
        solve=sim.step
        def capture(*args,**kwargs):
            if k<362:return solve(*args,**kwargs)
            q=sim.data.qpos[297].clone();v=sim.data.qvel[297].clone()
            result=solve(*args,**kwargs)
            solved.append((q,v,sim.data.qfrc_actuator[297,6:].clone(),sim.data.qfrc_constraint[297,6:].clone()))
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                recorder.capture()
            sampler(arm,k,recorder,.004)
            return result
        with patch.object(env,'_reset_idx',no_reset),patch.object(sim,'step',capture):
            for n in range(1,5):
                assert load_fork(late,physical,snap['physical_sha256'])==proof
                agents=fresh(incoming['robots'])
                saves=[];armed=False;prefix=[]
                watch('PREFIX',n,349)
                for k in range(349,363):
                    z=inputs()
                    if k==349:
                        delta=matched(z,incoming['inputs'])
                    omega=rate(z['obs'][ix])
                    if k>=362:armed|=omega>1.
                    hit=k==362
                    if hit:before=freeze(agents)
                    cmd=command(agents,k,z,True)
                    if k==349:
                        for key in ('proposed','limit','offset','policy'):np.testing.assert_array_equal(cmd[key],incoming['original'][key])
                        assert np.argwhere(cmd['target']!=incoming['original']['target']).tolist()==[[ix,2]]
                    elif k>=350:np.testing.assert_array_equal(cmd['target'],cmd['proposed'])
                    if hit:
                        tag=f'p{n}'
                        fork=base.make_fork(env,ctl,actors,plan)
                        frozen=dict(physical=fork.plant.verify(),controller_sha256=fork.expected)
                        assert frozen['physical']['counters']==[k,k*5]
                        m=dict(robots=before,inputs=z,original=cmd,ids=ids)
                        location=branch_dir/tag
                        location.mkdir()
                        torch.save(m,location/'controller.pt')
                        change=float(cmd['target'][ix,10]-z['prev'][ix,10])
                        arms=['a','b','cap']
                        arms=arms[(n-1)%3:]+arms[:(n-1)%3]
                        event=dict(tag=tag,k=k,estimate=omega,proof=frozen,controller_inputs=state_hash(m),
                            physical_sha256=save_fork(fork,location/'physical.pt.gz'),memory_sha256=sha(location/'controller.pt'),
                            motion=state_hash(before),arms=arms,nominal_change=change)
                        measures['triggers'].append(event)
                        saves.append(event)
                        watch('SAVED',tag,k,round(omega,4),arms)
                        # Keep the verified copies in memory for paired restores.
                    if k<362:prefix.append(step(k,z,cmd))
                fp=RAW/f'prefix-{n}.npz'
                record(fp,prefix)
                measures['starts'].append(dict(n=n,sha256=sha(fp),load_delta=delta,count=len(saves)))
                save(RAW/'progress.json',measures)
                for event in saves:
                    tag=event['tag'];start=event['k'];loc=branch_dir/tag
                    m=torch.load(check(loc/'controller.pt',event['memory_sha256']),map_location='cpu',weights_only=False)
                    assert state_hash(m)==event['controller_inputs']
                    for arm in event['arms']:
                        # Restore using the existing graph's buffers, then verify the live hashes.
                        actual=fork.restore()
                        assert actual==event['proof']
                        agents=fresh(m['robots'])
                        assert state_hash(freeze(agents))==event['motion']
                        rows=[];crossed=None;fired=None;solved=[];samples={}
                        sampler=hook(env,None,samples,window=(362,420))
                        for k in range(start,420):
                            z=inputs()
                            if k==start:delta=matched(z,m['inputs'])
                            cmd=command(agents,k,z,False)
                            if k==start:
                                for key in cmd:np.testing.assert_array_equal(cmd[key],m['original'][key])
                                # Test one joint once. Identical eligibility is logged for all arms.
                                old=z['prev'][ix];goal=cmd['target'][ix]
                                if (rate(z['obs'][ix]) < -1 and support(z['head'][ix],z['loads'][ix])
                                    and goal[0]>old[0]+2e-5 and goal[10]>old[10]+.02002):
                                    crossed=k
                                    if arm=='cap':
                                        goal[10]=old[10]+.02
                                        fired=k
                            rows.append(step(k,z,cmd))
                        end=inputs()
                        name=tag+'-'+arm
                        fp=RAW/(name+'.npz')
                        np.savez_compressed(fp,**{key:np.stack([r[key] for r in rows]+([end[key]] if key in end else [])) for key in rows[0]})
                        assert len(solved)==len(samples[arm])==290
                        ticks,*cols=zip(*samples[arm])
                        np.testing.assert_array_equal(ticks,np.repeat(np.arange(362,420),5))
                        fields={field:torch.stack(values)[:,0].cpu().numpy() for field,values in zip(('count','contacts','com','rot','normal'),cols)}
                        for field,values in zip(('q','v','torque','constraint'),zip(*solved)):fields[field]=torch.stack(values).cpu().numpy()
                        assert fields['count'].max()<=64
                        fsol=RAW/(name+'-solved.npz')
                        np.savez_compressed(fsol,**fields)
                        measures['scenes'][name]=dict(sha256=sha(fp),solved=sha(fsol),load_delta=delta,proof=actual,motion=event['motion'],crossed=crossed,fired=fired)
                        watch('DONE',name,crossed,fired,round(max(float(np.linalg.norm(r['v'][ix,3:6])) for r in (rows[39:]+[end])),5))
                        save(RAW/'progress.json',measures)
                del fork
            meter.check();recorder.check()
        assert measures['elapsed_controls']==4*13+58*len(measures['scenes'])==spec['max_controls']==748
        measures['physics_steps']=5*measures['elapsed_controls']
        save(RAW/'results.json',measures)
        watch('CLOSED',measures['elapsed_controls'],len(measures['scenes']))
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
