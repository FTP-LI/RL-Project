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
STAGE="rise-hip-order"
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
    (EXP/'monitor.md').write_text('# 297号接手后髋部与双脚\n\n[试验条件](protocol.md) · [运行日志](run.log) · [逐段进度](progress.log)\n\n'+line+'\n\n从第349步恢复4次。LIVE为当前组别、控制步和297号总转速，DONE为完成的求解步数。\n')
    with (EXP/'progress.log').open('a') as f:f.write(line+'\n')
from run_rise_pitch_fork import freeze,thaw

def main():
    task=read(ROOT/'project.json')
    s=task['staged_training_request']
    assert s['simulation_running'] and s['current_stage']==STAGE and not s['learning_running'] and not s['deployment_authorized_now']
    n=task['goal_execution']['rise_hip_order']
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
        import getup_floor_wrench_trace as ground
        focus=spec['observed']
        assert focus==[297,167,223,465]
        mem=torch.load(check(memory,snap['memory_sha256']),map_location='cpu',weights_only=False)
        assert state_hash(mem)==snap['controller_inputs'] and mem['ids']==ids
        measures.update(observed=focus,scenes={})
        sim=env.sim
        dt=sim.mj_model.opt.timestep
        assert abs(dt-.004)<1e-9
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
            delayed.append(out.position_target[focus][:,mapping].clone())
            return out
        def capture(*args,**kwargs):
            assert len(delayed)==len(qs)+1
            drive.append(dict(source=term._processed_actions[focus].clone(),
                filtered=inner.q_target_smooth[focus][:,mapping].clone(),ctrl=sim.data.ctrl[focus][:,motors].clone(),
                vin=inner.vin[focus].clone()))
            qs.append(sim.data.qpos[focus].clone())
            vs.append(sim.data.qvel[focus].clone())
            result=solve(*args,**kwargs)
            drive[-1].update(force=sim.data.actuator_force[focus][:,motors].clone(),
                torque=sim.data.qfrc_actuator[focus][:,6:].clone(),constraint=sim.data.qfrc_constraint[focus][:,6:].clone())
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                recorder.capture()
            sampler(arm,k,recorder,dt)
            return result
        with patch.object(env,'_reset_idx',no_reset),patch.object(act,'apply_delay',record_delay),patch.object(sim,'step',capture):
            for n in range(1,5):
                arm='batch'+str(n)
                actual=load_fork(late,physical,snap['physical_sha256'])
                assert actual==proof
                agents=fresh(mem['robots'])
                assert state_hash(freeze(agents))==state_hash(mem['robots'])
                rows=[];qs=[];vs=[];samples={};drive=[];delayed=[]
                with patch.object(ground,'WORLDS',focus):
                    sampler=ground.hook(env,None,samples,window=(349,386))
                for k in range(349,386):
                    z=inputs()
                    if k==349:delta=matched(z,mem['inputs'])
                    cmd=command(agents,k,z,True)
                    if k==349:
                        for key in ('proposed','limit','offset','policy'):np.testing.assert_array_equal(cmd[key],mem['original'][key])
                        assert np.argwhere(cmd['target']!=mem['original']['target']).tolist()==[[ix,2]]
                    else:np.testing.assert_array_equal(cmd['target'],cmd['proposed'])
                    rows.append(step(k,z,cmd))
                    if k in [349,365,385]:watch('LIVE',arm,k,round(float(np.linalg.norm(z['v'][ix,3:6])),5))
                end=inputs()
                fp=RAW/(arm+'.npz')
                np.savez_compressed(fp,**{key:np.stack([r[key] for r in rows]+([end[key]] if key in end else [])) for key in rows[0]})
                assert len(qs)==len(vs)==len(samples[arm])==185
                ticks,*cols=zip(*samples[arm])
                np.testing.assert_array_equal(ticks,np.repeat(np.arange(349,386),5))
                fields={field:torch.stack(values).cpu().numpy() for field,values in zip(('count','contacts','com','rot','normal'),cols)}
                assert fields['count'].max()<=64
                fields['delayed']=torch.stack(delayed).cpu().numpy()
                for key in drive[0]:fields[key]=torch.stack([row[key] for row in drive]).cpu().numpy()
                fsol=RAW/(arm+'-solved.npz')
                np.savez_compressed(fsol,q=torch.stack(qs).cpu().numpy(),v=torch.stack(vs).cpu().numpy(),dt=dt,weight=recorder.weight,**fields)
                measures['scenes'][arm]=dict(sha256=sha(fp),solved=sha(fsol),load_delta=delta,proof=actual,motion=state_hash(mem['robots']))
                watch('DONE',arm,len(qs))
                save(RAW/'progress.json',measures)
            meter.check()
            recorder.check()
        assert measures['elapsed_controls']==37*len(measures['scenes'])==spec['max_controls']==148
        measures['physics_steps']=5*measures['elapsed_controls']
        save(RAW/'results.json',measures)
        watch('CLOSED',measures['elapsed_controls'],len(measures['scenes']))
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
