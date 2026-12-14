"""Revisit saved trigger snapshots and sample drive commands, actuator torques and floor wrenches every 4 ms. PC simulation only."""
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
STAGE="rise-right-pitch-drive"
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
    (EXP/'monitor.md').write_text('# 297号右髋执行器复核\n\n[试验条件](protocol.md) · [运行日志](run.log) · [逐段进度](progress.log)\n\n'+line+'\n\n复用上轮8个触发快照。DONE依次列出组别、起点、右髋实发角和60ms后总转速。a、b保持原输出，minus减小，plus增大。\n')
    with (EXP/'progress.log').open('a') as f:f.write(line+'\n')
from run_rise_pitch_fork import freeze,thaw

def main():
    task=read(ROOT/'project.json')
    s=task['staged_training_request']
    assert s['simulation_running'] and s['current_stage']==STAGE and not s['learning_running'] and not s['deployment_authorized_now']
    n=task['goal_execution']['rise_right_pitch_drive']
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
    assert snap['clock']==349 and spec['thresholds']==[-.6,-1.6]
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
        assert names[11]=='right_hip_pitch'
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
        from getup_floor_wrench_trace import hook,WORLDS
        branch_dir=LOCAL.parent/'rise-right-pitch-response'/spec['series']
        events=read(RAW.parent/'rise-right-pitch-response'/'results.json')['triggers']
        assert len(events)==8 and len({event['tag'] for event in events})==8
        measures.update(triggers=events,scenes={})
        sim=env.sim
        dt=sim.mj_model.opt.timestep
        assert abs(dt-.004)<1e-9 and WORLDS[0]==297
        recorder=SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
        solve=sim.step
        (act,)=env.scene["robot"].actuators
        mapping=[act._target_names.index(n) for n in names]
        motors=[int(act._global_ctrl_ids[j]) for j in mapping]
        joints=np.array([model.joint("robot/"+n).id for n in names])
        np.testing.assert_array_equal(model.actuator_trnid[motors,0],joints)
        np.testing.assert_array_equal(model.jnt_qposadr[joints],np.arange(7,21))
        np.testing.assert_array_equal(model.jnt_dofadr[joints],np.arange(6,20))
        assert model.nu==14 and list(term._target_names)==names
        assert (model.actuator_gear[motors,0]==1).all()
        inner=act._bam_model.actuator
        delay=act.apply_delay
        measures["layout"]=dict(names=names,motors=motors,step_limit=float(inner.model.max_velocity.value)*dt)
        def record_delay(command):
            out=delay(command)
            delayed.append(out.position_target[297,mapping].clone())
            return out
        def capture(*args,**kwargs):
            assert len(delayed)==len(qs)+1
            drive.append(dict(source=term._processed_actions[297].clone(),
                filtered=inner.q_target_smooth[297,mapping].clone(),ctrl=sim.data.ctrl[297,motors].clone(),
                vin=inner.vin[297].clone()))
            qs.append(sim.data.qpos[297].clone())
            vs.append(sim.data.qvel[297].clone())
            result=solve(*args,**kwargs)
            drive[-1].update(force=sim.data.actuator_force[297,motors].clone(),
                torque=sim.data.qfrc_actuator[297,6:].clone(),constraint=sim.data.qfrc_constraint[297,6:].clone())
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                recorder.capture()
            sampler(arm,k,recorder,dt)
            return result
        with patch.object(env,'_reset_idx',no_reset),patch.object(act,'apply_delay',record_delay),patch.object(sim,'step',capture):
            for event in events:
                tag=event['tag'];start=event['k'];loc=branch_dir/tag
                m=torch.load(check(loc/'controller.pt',event['memory_sha256']),map_location='cpu',weights_only=False)
                assert state_hash(m)==event['controller_inputs']
                for arm in event['arms']:
                    # Restore using the existing graph's buffers, then verify the live hashes.
                    actual=load_fork(late,loc/'physical.pt.gz',event['physical_sha256'])
                    assert actual==event['proof']
                    agents=fresh(m['robots'])
                    assert state_hash(freeze(agents))==event['motion']
                    rows=[];qs=[];vs=[];samples={};drive=[];delayed=[]
                    sampler=hook(env,None,samples,window=(start,start+10))
                    for k in range(start,start+10):
                        z=inputs()
                        if k==start:delta=matched(z,m['inputs'])
                        cmd=command(agents,k,z,False)
                        if k==start:
                            for key in cmd:np.testing.assert_array_equal(cmd[key],m['original'][key])
                            if arm in ('minus','plus'):
                                cmd['target'][ix,11]+=-.02 if arm=='minus' else .02
                                lo,hi=cfg['limits'][11]
                                assert lo<=cmd['target'][ix,11]<=hi
                        rows.append(step(k,z,cmd))
                    end=inputs()
                    name=tag+'-'+arm
                    fp=RAW/(name+'.npz')
                    np.savez_compressed(fp,**{key:np.stack([r[key] for r in rows]+([end[key]] if key in end else [])) for key in rows[0]})
                    assert len(qs)==len(vs)==len(samples[arm])==50
                    ticks,*cols=zip(*samples[arm])
                    np.testing.assert_array_equal(ticks,np.repeat(np.arange(start,start+10),5))
                    fields={field:torch.stack(values)[:,0].cpu().numpy() for field,values in zip(('count','contacts','com','rot','normal'),cols)}
                    assert fields['count'].max()<=64
                    fields["delayed"]=torch.stack(delayed).cpu().numpy()
                    for key in drive[0]:fields[key]=torch.stack([row[key] for row in drive]).cpu().numpy()
                    fsol=RAW/(name+'-solved.npz')
                    np.savez_compressed(fsol,q=torch.stack(qs).cpu().numpy(),v=torch.stack(vs).cpu().numpy(),dt=dt,weight=recorder.weight,**fields)
                    measures['scenes'][name]=dict(sha256=sha(fp),solved=sha(fsol),load_delta=delta,proof=actual,motion=event['motion'])
                    watch('DONE',name,start,round(float(rows[0]['received'][ix,11]),6),round(float(np.linalg.norm(rows[3]['v'][ix,3:6])),5))
                    save(RAW/'progress.json',measures)
            meter.check()
            recorder.check()
        assert measures['elapsed_controls']==10*len(measures['scenes'])==spec['max_controls']
        measures['physics_steps']=5*measures['elapsed_controls']
        save(RAW/'results.json',measures)
        watch('CLOSED',measures['elapsed_controls'],len(measures['scenes']))
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
