"""Fork on the first rapid knee reversal after a common ankle intervention. Offline simulation only."""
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
STAGE="rise-knee-brake-probe"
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
    (EXP/'monitor.md').write_text('# 右膝反向下调对照\n\n[试验条件](protocol.md) · [运行日志](run.log) · [逐段进度](progress.log)\n\n'+line+'\n\nRESTORE为读取旧快照。LIVE依次记录场景、遍次、步号、右膝是否干预和躯干转速。\n')
    with (EXP/'progress.log').open('a') as f:f.write(line+'\n')
# Reuse the exact controller and state layout of the knee comparison.
from run_rise_knee_phase import freeze,thaw,KneeReplay

def main():
    task=read(ROOT/'project.json')
    s=task['staged_training_request']
    assert s['simulation_running'] and s['current_stage']==STAGE and not s['learning_running'] and not s['deployment_authorized_now']
    n=task['goal_execution']['rise_knee_brake_probe']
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
        with patch.object(env,'_reset_idx',no_reset):
            for tag in keys:
                snap=snaps[tag]
                who=snap['world'];loc=ids.index(who);start=snap['clock']
                raws,targets=records[snap['playback']]
                late=base.make_fork(env,ctl,actors,plan)
                physical=run/(snap['stem']+'.pt.gz');memory=run/(snap['stem']+'.pt')
                assert load_fork(late,physical,snap['physical_sha256'])==snap['proof']
                mem=torch.load(check(memory,snap['memory_sha256']),map_location='cpu',weights_only=False)
                assert state_hash(mem)==snap['controller_inputs']
                agents=rebuild(mem['robots'])
                assert agents[who].replay.entry is None
                watch('RESTORE',tag,'shared',start)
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
                eligible=bool(snap['eligible'] and snap['minimum']<.4)
                applied=eligible
                if applied:
                    rp=agents[who].replay
                    policy=KneeReplay(rp.r)
                    vars(policy).update(vars(rp))
                    policy.start=start;policy.cap=spec['max_wait']
                    policy.minimum=np.deg2rad(spec['degrees'])
                    agents[who].replay=policy
                # Advance once. Retain all histories and the exact observation before sending the first shared proposal.
                common=[];ankle=None
                for k in range(start,401):
                    z=mem['inputs'] if k==start else inputs()
                    entry=agents[who].replay.entry
                    cmd=command(agents,k,z)
                    if entry is not None and k-entry==9:
                        # Both roles retain the same ankle treatment, conditional on actual admission delay.
                        old=float(z['prev'][loc,13]);planned=float(cmd['target'][loc,13])
                        if eligible and entry>start and planned>old:cmd['target'][loc,13]=old+.5*(planned-old)
                        ankle=dict(k=k,previous=old,planned=planned,requested=float(cmd['target'][loc,13]))
                    if entry is not None and 10<=k-entry<=29:
                        # Observe the delayed, policy-visible speed. Never trigger on latent simulator velocity.
                        hit=bool(z['obs'][loc,32]>spec['rate'] and cmd['target'][loc,12]-z['prev'][loc,12]<=-.04+2e-6)
                        if hit or k-entry==29:
                            first=copy.deepcopy(cmd)
                            break
                    if k==start and not eligible:assert state_hash(cmd)==snap['command']
                    common.append(step(k,z,cmd))
                else:raise AssertionError("no early transfer")
                fork_step=k;shared=copy.deepcopy(z);frozen=snapshot(agents)
                del late
                split=base.make_fork(env,ctl,actors,plan)
                before=split.plant.verify()
                assert before['counters']==[k,5*k]
                deferred=bool(eligible and entry>start)
                watch("FORK",tag,start,entry,k,int(deferred))
                measures["starts"].append(dict(tag=tag,k=k,entry=entry,physical=before,controller=state_hash(frozen),
                    input_hash=state_hash(shared),deferred=deferred,ankle=ankle,hit=hit,origin=proof))
                for role in snap['order']:
                    assert split.restore()['physical']==before
                    agents=rebuild(frozen)
                    if eligible:
                        # With entry fixed, readiness no longer changes admission. Preserve the exact class nonetheless.
                        rp=agents[who].replay
                        policy=KneeReplay(rp.r);vars(policy).update(vars(rp))
                        policy.start=start;policy.cap=spec['max_wait'];policy.minimum=np.deg2rad(spec['degrees'])
                        agents[who].replay=policy
                    obs=inputs()
                    for field in obs:
                        if field=='loads':
                            np.testing.assert_array_max_ulp(obs[field],shared[field],maxulp=8)
                            for bound in (.01,.1,.4):
                                np.testing.assert_array_equal(obs[field]>=bound,shared[field]>=bound)
                        else:np.testing.assert_array_equal(obs[field],shared[field],err_msg=field)
                    watch("RESTORE",tag,role,fork_step)
                    rows=common.copy();sub=[];ticks=[];forces=[];capture_rows={}
                    planned=range(fork_step,fork_step+spec['samples'])
                    selected=spec["meter_ids"]
                    with patch.object(recorder,'WORLDS',selected):
                        capture=recorder.hook(env,None,capture_rows,window=[planned.start,planned.stop])
                    solve=env.sim.step
                    def probe():
                        data=env.sim.data
                        # Right knee has qpos address 19 and velocity address 18.
                        q0=data.qpos[who].clone();v0=data.qvel[who].clone()
                        solve()
                        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                            meter.capture()
                        def value(field):return wp.to_torch(getattr(env.sim.wp_data,field))[who]
                        sub.append(torch.cat([q0,v0,data.ctrl[who,12:13],value('qfrc_actuator')[18:19],
                            value('qfrc_constraint')[18:19],value('qacc')[18:19],data.qpos[who,19:20],
                            data.qvel[who,18:19],wp.to_torch(meter.normal)[who,1:4]/meter.weight,
                            data.ctrl[who,3:4],value('qfrc_actuator')[9:10],value('qfrc_constraint')[9:10],value('qacc')[9:10],
                            data.qpos[who,10:11],data.qvel[who,9:10]]))
                        ticks.append(k)
                        if k in planned:
                            capture(role,k,meter,.004)
                            forces.append(value('qfrc_constraint')[:6].clone())
                    for k in range(fork_step,550):
                        z=copy.deepcopy(shared) if k==fork_step else inputs()
                        # The frozen controller already consumed this first observation, exactly once.
                        cmd=copy.deepcopy(first) if k==fork_step else command(agents,k,z)
                        if k==fork_step:
                            assert 10<=cmd['offset'][loc]<=29 and state_hash(z)==state_hash(shared)
                            original=state_hash(cmd)
                            if role==snap['order'][0]:common_hash=original
                            assert original==common_hash
                            previous=float(z['prev'][loc,12]);proposal=float(cmd['target'][loc,12])
                            applied=bool(role.startswith('alternate') and hit)
                            # Only the first rate-limited right knee reversal changes. Convex interpolation preserves limits.
                            if applied:cmd['target'][loc,12]=previous+.5*(proposal-previous)
                            requested=float(cmd['target'][loc,12])
                            watch('COMMAND',tag,role,previous,proposal,requested)
                        if k in planned:
                            with patch.object(env.sim,'step',probe):row=step(k,z,cmd)
                        else:row=step(k,z,cmd)
                        rows.append(row)
                        if k==fork_step or k%25==0:watch('LIVE',tag,role,k,int(applied),round(float(np.linalg.norm(z['v'][loc,3:6])),5))
                    end=inputs()
                    label=tag+'-'+role
                    path=RAW/(label+'.npz');tail=RAW/(label+'-550.npz')
                    assert start<391 and len(sub)==5*len(planned)
                    np.testing.assert_array_equal(ticks,np.repeat(list(planned),5))
                    record(path,rows)
                    steps,*cols=zip(*capture_rows[role])
                    np.testing.assert_array_equal(steps,np.repeat(list(planned),5))
                    wrench={n:torch.stack(x)[:,selected.index(who)].cpu().numpy() for n,x in
                        zip(['count','contacts','com','rot','load_newton'],cols)}
                    assert max(wrench['count'])<=64
                    wrench['contacts']=wrench['contacts'][:,:max(wrench['count'])]
                    np.savez_compressed(tail,**end,**wrench,constraint=torch.stack(forces).cpu().numpy(),weight=meter.weight,sub=torch.stack(sub).cpu().numpy(),ticks=ticks)
                    measures['arms'][label]=dict(restore=proof,sha256=sha(path),tail=sha(tail),applied=applied,eligible=eligible,fork=fork_step,prior=previous,proposal=proposal,requested=requested,command_hash=original,
                        entry=agents[who].replay.entry,first=start,last=k)
                    save(RAW/'progress.json',measures)
                del split
            meter.check()
            assert len(measures['arms'])==sum(len(x['order']) for x in snaps.values())
        expected=sum(b['k']-snaps[b['tag']]['clock']+len(spec['order'])*(550-b['k']) for b in measures['starts'])
        assert expected==measures['elapsed_controls']<=spec['max_controls']
        measures['physics_steps']=5*measures['elapsed_controls']
        save(RAW/'results.json',measures)
        watch('CLOSED',measures['elapsed_controls'],len(measures['arms']))
if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
