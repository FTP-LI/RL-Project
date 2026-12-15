"""Hold measured pitch for one command during renewed head contact after the same first eligible state. Offline simulation only."""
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
STAGE="rise-neck-hold"
RAW=ROOT/"records/evaluations"/STAGE
EXP=ROOT/"records/experiments"/STAGE
OUT=ROOT/"records/reports"/STAGE
from run_rise_wait_pair import freeze,thaw,sha,read,save,check,state_hash
def watch(*data):
    line=" ".join(map(str,data))
    print(line,flush=True)
    (EXP/'monitor.md').write_text('# 颈部实测角保持对照\n\n[试验条件](protocol.md) · [运行日志](run.log) · [逐段进度](progress.log)\n\n'+line+'\n\nLIVE依次记录场景组、遍次、最短等待、步号、交接后经过的拍数和躯干转速。负数表示尚未交接。\n')
    with (EXP/'progress.log').open('a') as f:f.write(line+'\n')
def main():
    task=read(ROOT/'project.json')
    s=task['staged_training_request']
    assert s['simulation_running'] and s['current_stage']==STAGE and not s['learning_running'] and not s['deployment_authorized_now']
    n=task['goal_execution']['rise_neck_hold']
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
    run=Path.home()/'XGO-Duck/rise-wait-pair'/spec['attempt']
    assert run.is_dir()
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
        # Select the previously saved physical state, not a reconstruction from joint angles.
        previous=read(ROOT/'records/reports/rise-wait-pair/receipt.json')
        keys=spec['tags']
        snaps=measures['snapshots']={tag:previous['snapshots'][tag] for tag in keys}
        assert [(snaps[t]['clock'],snaps[t]['original']) for t in keys]==[(348,1),(348,4),(356,4),(352,1)]
        assert sum(4*(550-x['clock']) for x in snaps.values())==spec['max_controls']
        with patch.object(env,'_reset_idx',no_reset):
            # Local, single-world diagnostic. No scene ID is introduced into the policy.
            measures['order']=spec['order']
            for tag in keys:
                assert tag in snaps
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
                    # Both branches use the same three-tick condition. Only the neck target can differ.
                    length=spec['wait']
                    assert spec['neck_mode']=='measured_one_command' and length==3 and names[5]=='neck_pitch' and cfg['addr'][5]==12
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
                    rows=[];sub=[];applied=[]
                    solve=env.sim.step
                    def probe():
                        solve()
                        data=env.sim.data
                        sub.append(np.array([float(data.qpos[who,12]),float(data.qvel[who,11]),
                            float(data.ctrl[who,5]),float(env.sim.wp_data.qfrc_actuator.numpy()[who,11])]))
                    for k in range(start,550):
                        z=mem['inputs'] if k==start else inputs()
                        cmd=command(agents,k,z)
                        # Hold the sensed joint angle for one command to remove the instantaneous position error.
                        # Use measured head contact and the previous permission clock, never the outcome.
                        base_neck=float(cmd['target'][loc,5])
                        lo,hi=cfg['limits'][5]
                        eligible=(k==cmd['first_ready'][loc]+1 and cmd['offset'][loc]<0 and
                                  bool(z['head'][loc]) and abs(base_neck-lo)<=2e-6)
                        if role.startswith('alternate') and eligible:
                            prev=float(z['prev'][loc,5])
                            cmd['target'][loc,5]=np.clip(z['q'][loc,12],
                                max(lo,prev-.04),min(hi,prev+.04))
                            applied.append(k)
                        if k<start+3:
                            with patch.object(env.sim,'step',probe):row=step(k,z,cmd)
                        else:row=step(k,z,cmd)
                        row['base_neck']=base_neck
                        row['eligible_neck']=eligible
                        rows.append(row)
                        if k==start or k%25==0:watch('LIVE',tag,role,length,k,int(cmd['offset'][loc]),
                            round(float(np.linalg.norm(z['v'][loc,3:6])),5))
                    end=inputs()
                    label=tag+'-'+role
                    path=RAW/(label+'.npz');tail=RAW/(label+'-550.npz')
                    assert len(sub)==15 and applied in ([],[start])
                    record(path,rows);np.savez_compressed(tail,**end,sub=np.stack(sub))
                    measures['arms'][label]=dict(restore=proof,sha256=sha(path),tail=sha(tail),wait=length,applied=applied,
                        entry=agents[who].replay.entry,first=start,last=k)
                    save(RAW/'progress.json',measures)
                del late
                watch('FINISHED',tag,measures['elapsed_controls'])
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
