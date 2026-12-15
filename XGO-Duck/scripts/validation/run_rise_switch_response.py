"""Paired live gyro prediction from control 353. Simulation only."""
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
STAGE="rise-switch-response"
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
    (EXP/'monitor.md').write_text('# 临界修正幅度对照\n\n[试验条件](protocol.md) · [运行日志](run.log) · [逐段进度](progress.log)\n\n'+line+'\n\noriginal为原控制，selective为分路预测，gradual为渐增方案。LIVE依次记录组别、控制步号、677号躯干转速和累计应用次数。\n')
    with (EXP/'progress.log').open('a') as f:f.write(line+'\n')
from run_rise_pitch_fork import freeze,thaw
from filter_rise_prediction_axes import correct
from filter_rise_gyro_fork import selective
from filter_rise_switch_response import gradual

def main():
    task=read(ROOT/'project.json')
    s=task['staged_training_request']
    assert s['simulation_running'] and s['current_stage']==STAGE and not s['learning_running'] and not s['deployment_authorized_now']
    n=task['goal_execution']['rise_switch_response']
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
    assert snap['clock']==349 and len(spec['order'])==len(set(spec['order']))==6
    physical=run/'physical.pt.gz'
    memory=run/'controller.pt'
    measures=dict(worlds=ids,seed=1257,simulated=896,other_playback=886,hardware_io=False,learning_updates=0,
        order=spec['order'],arms={},elapsed_controls=0,snapshot=snap)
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
        np.testing.assert_array_equal(cfg['addr'],np.arange(7,21))
        # The live handoff controller overwrites history and command fields before querying the actor.
        # The other 886 worlds receive their recorded motor stream to preserve batch geometry.
        class LocalRise(NeckRelease):
            def __init__(self,*args):
                super().__init__(*args)
                self.cmds=[]
        # Lags belong to the observation just consumed, not the next simulation step.
        rings=env.observation_manager._group_obs_term_delay_buffer['actor']
        def delays():
            return np.stack([base.cpu(rings[label]._current_lags[ids]) for label in
                             ('base_ang_vel','projected_gravity')],axis=-1).astype(np.int32)
        def inputs():
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                meter.capture()
            return dict(q=base.cpu(env.sim.data.qpos[ids]),v=base.cpu(env.sim.data.qvel[ids]),
                obs=base.cpu(env.obs_buf['actor'][ids]),prev=base.cpu(term.previous_target[ids]),
                loads=base.cpu(wp.to_torch(meter.normal)[ids,1:4]/meter.weight),
                head=base.cpu(env.scene["head_ground_contact"].data.found[ids]).reshape(len(ids),-1).any(1),
                feet=base.cpu(env.scene["feet_ground_contact"].data.found[ids]).reshape(len(ids),2,-1).any(-1))
        def command(ctrl,k,z,role):
            lag=delays()
            assert lag.shape==(len(ids),2) and np.all(lag>=0)
            window.append((z['obs'].copy(),lag.copy()))
            del window[:-3]
            sensed=z['obs'].copy()
            used=np.zeros(len(ids),bool)
            ready=used.copy();gains=np.zeros(len(ids))
            commands=[];offsets=[];h=[]
            for i,w in enumerate(ids):
                r=ctrl[w]
                if len(window)==3 and r.replay.entry is not None and k-r.replay.entry>=3:
                    seq=np.stack([frame[i] for frame,_ in window])
                    ages=[l[i] for _,l in window]
                    if role.startswith('gradual'):
                        alt,ready[i],gains[i]=gradual(seq,ages)
                    else:
                        alt,ready[i]=selective(seq,ages)
                        gains[i]=float(ready[i])
                    if ready[i] and not role.startswith('original'):
                        sensed[i]=alt
                        used[i]=True
                out=r.step(k-175,z['q'][i],z['v'][i],sensed[i],z['prev'][i],z['loads'][i,1:],bool(z['head'][i]))
                t=k-r.replay.entry if r.replay.entry is not None else -1
                if t>=0:
                    assert len(r.cmds)==t
                    r.cmds.append(float(out[2]))
                offsets.append(t);commands.append(out);h.append(r.replay.history.copy())
            return dict(target=np.stack(commands),offset=np.array(offsets),policy=np.stack(h),
                        ages=lag,sensed=sensed,used=used,ready=ready,gain=gains)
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
        watch('RESTORE349',proof['physical']['state_sha256'],ids)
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
        source=LOCAL.parent/'rise-gyro-fork'/spec['series']
        receipt=read(OUT.parent/'rise-gyro-fork/receipt.json')
        stamp=receipt['fork']
        trigger=stamp['clock']
        assert trigger==353 and stamp['proof']['physical']['counters']==[353,1765]
        cold=torch.load(check(source/'controller.pt',stamp['memory_sha256']),map_location='cpu',weights_only=False)
        assert state_hash(cold)==stamp['controller_inputs']
        measures['fork']=stamp
        proof2=stamp['proof']
        actual=load_fork(late,source/'physical.pt.gz',stamp['physical_sha256'])
        assert actual==proof2
        watch('VERIFIED353',proof2['physical']['state_sha256'])
        sim=env.sim;solve=sim.step
        recorder=SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
        pick=[677,346]
        def capture(*args,**kwargs):
            if not (353<=k<=365 or 401<=k<=411):return solve(*args,**kwargs)
            q=sim.data.qpos[pick].clone();v=sim.data.qvel[pick].clone()
            ctrl=sim.data.ctrl[pick].clone()
            ret=solve(*args,**kwargs)
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                recorder.capture()
            loads=wp.to_torch(recorder.normal)[pick,1:4].clone()/recorder.weight
            solved.append((q,v,ctrl,sim.data.qfrc_actuator[pick,6:].clone(),sim.data.qfrc_constraint[pick,6:].clone(),
                           loads,sim.data.qpos[pick].clone(),sim.data.qvel[pick].clone()))
            return ret
        with patch.object(env,'_reset_idx',no_reset),patch.object(sim,'step',capture):
            for index,role in enumerate(spec['order'],1):
                watch('RESTORING',index,role)
                actual=late.restore()
                assert actual==proof2
                agents=fresh(cold['robots'])
                window=copy.deepcopy(cold['window']);rows=[];solved=[]
                measures.setdefault('restores',{})[role]=dict(physical=actual['physical'],
                    motion=state_hash(freeze(agents)),window=state_hash(window))
                for k in range(trigger,550):
                    z=inputs()
                    if k==trigger:
                        measures['restores'][role]['load_delta']=matched(z,cold['inputs'])
                        np.testing.assert_array_equal(delays(),cold['ages'])
                    cmd=command(agents,k,z,role)
                    if k==trigger:
                        if index==1:original=copy.deepcopy(cmd)
                        if role.startswith('original'):
                            for key in original:np.testing.assert_array_equal(cmd[key],original[key])
                        else:
                            assert cmd['used'][ids.index(677)]
                            np.testing.assert_array_equal(cmd['target'][~cmd['used']],original['target'][~cmd['used']])
                            assert abs(cmd['target'][ids.index(677)]-original['target'][ids.index(677)]).max()>2e-5
                    rows.append(step(k,z,cmd))
                    if (k-trigger)%20==0:watch('LIVE',str(index)+'/6',role,k,round(float(np.linalg.norm(z['v'][ids.index(677),3:6])),5),sum(int(r['used'].sum()) for r in rows))
                # Keep the endpoint at k550. No extra action and no extra physics step.
                end=inputs()
                dest=RAW/(role+'.npz');record(dest,rows)
                tail=RAW/(role+'-550.npz')
                np.savez_compressed(tail,**end)
                assert len(solved)==120
                archive=RAW/(role+'-solved.npz')
                fields={key:torch.stack(items).cpu().numpy() for key,items in
                        zip(('q','v','ctrl','actuator','constraint','load','after_q','after_v'),zip(*solved))}
                np.savez_compressed(archive,**fields)
                measures['restores'][role]['solved']=sha(archive)
                measures['restores'][role]['tail']=sha(tail)
                measures['arms'][role]=dict(sha256=sha(dest),first=trigger,last=k,restored=True)
                save(RAW/'progress.json',measures)
            meter.check();recorder.check()
            assert len(measures['arms'])==6
        assert measures['elapsed_controls']==spec['max_controls']
        measures['physics_steps']=5*measures['elapsed_controls']
        save(RAW/'results.json',measures)
        watch('CLOSED',measures['elapsed_controls'],len(measures['arms']))
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
