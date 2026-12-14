"""Load the already verified, pre-action disk fork. Compare one right hip roll change."""
from run_rise_slew_fork import (np,torch,wp,ROOT,base,read,save,check,sha,state_hash,thaw,
    GuardedRise,NeckRelease,load_fork,guarded_actor,SolvedFloorLoad,fcntl,patch,Path)
STAGE='rise-right-roll'
out=ROOT/'records/evaluations'/STAGE
def report(*data):
    text=' '.join(map(str,data))
    print(text,flush=True)
    with (ROOT/'records/experiments'/STAGE/'progress.log').open('a') as f:f.write(text+'\n')
def main():
    project=read(ROOT/'project.json')
    task=project['staged_training_request']
    assert task['simulation_running'] and task['current_stage']==STAGE and not task['learning_running'] and not task['deployment_authorized_now']
    node=project['goal_execution'][STAGE.replace('-','_')]
    config=read(check(ROOT/node['protocol'],node['protocol_sha256']))
    for f,h in config['sources'].items():check(ROOT/f,h)
    exp=read(ROOT/'configs/experiments/rise_slew_fork.json')
    snap=read(out.parent/'rise-slew-fork/snapshot.json')
    folder=Path.home()/'XGO-Duck/rise-slew-fork'/exp['attempt']
    mem=torch.load(check(folder/'controller.pt',snap['memory_sha256']),weights_only=False,map_location='cpu')
    assert state_hash(mem)==snap['controller_inputs']
    plan=read(ROOT/exp['source_plan'])
    assert plan['environment']['seed']==1257 and plan['composition']['foot_friction']==1.
    parent=ROOT/plan['record']
    meta=read(parent/'collection.json')['branches']['entry-wait']
    with np.load(check(parent/'entry-wait/pre-roll-standing.npz',meta['standing_sha256'])) as z:
        actions=z['raw'];dest=z['actual_target']
    ids=mem['ids'];j=ids.index(677)
    info=dict(worlds=ids,seed=1257,simulated=896,other_playback=886,hardware_io=False,learning_updates=0,
              snapshot=snap,arms={},elapsed_controls=0)
    with base.setup(plan) as (env,actors):
        ctl=base.cmp.Composition(plan,actors,env.device)
        fork=base.make_fork(env,ctl,actors,plan)
        meter=SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
        model=env.sim.mj_model;names=plan['walking']['joint_names']
        home=np.array(plan['environment']['model_home'],np.float32)
        cfg=dict(model=model,addr=np.array([model.jnt_qposadr[model.joint('robot/'+n).id] for n in names]),
            names=names,home=home,stand=np.array(plan['policy_home']['stand-and-base'],np.float32),
            limits=np.array(plan['environment']['joint_limits'],np.float32),gate=plan['upright_transfer'],
            actor=guarded_actor(plan['models']['stand-and-base'],'cpu'),legs=[i for i,n in enumerate(names) if n.startswith(('left_','right_'))])
        assert names[10]=='right_hip_roll' and snap['clock']==388
        robots={}
        for w,stored in mem['robots'].items():
            temp=np.zeros((len(stored['path']),model.nq));temp[:,cfg['addr']]=stored['path']
            robots[w]=GuardedRise(cfg,temp,np.zeros(14,np.float32))
        term=env.action_manager.get_term('joint_pos')
        other=np.ones(896,bool);other[ids]=False
        def no_reset(*a,**kw):raise AssertionError('unexpected reset')
        for role in ('wait-a','wait-b','limit'):
            assert load_fork(fork,folder/'physical.pt.gz',snap['physical_sha256'])==snap['proof']
            thaw(robots,mem['robots'])
            rows=[]
            for k in range(388,438):
                assert (env.common_step_counter,env._sim_step_counter)==(k,k*5)
                with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
                    meter.capture()
                z=dict(q=base.cpu(env.sim.data.qpos[ids]),v=base.cpu(env.sim.data.qvel[ids]),
                    obs=base.cpu(env.obs_buf['actor'][ids]),prev=base.cpu(term.previous_target[ids]),
                    loads=base.cpu(wp.to_torch(meter.normal)[ids,1:4]/meter.weight),
                    head=base.cpu(env.scene["head_ground_contact"].data.found[ids]).reshape(len(ids),-1).any(1),
                    feet=base.cpu(env.scene["feet_ground_contact"].data.found[ids]).reshape(len(ids),2,-1).any(-1))
                if k==388:
                    for field in z:
                        if field=='loads':
                            np.testing.assert_array_max_ulp(z[field],mem['inputs'][field],maxulp=8)
                            for t in (.01,.1):np.testing.assert_array_equal(z[field]>=t,mem['inputs'][field]>=t)
                            z[field]=mem['inputs'][field].copy()
                        else:np.testing.assert_array_equal(z[field],mem['inputs'][field])
                commands=[];proposed=[];offsets=[];history=[];limits=[]
                for i,w in enumerate(ids):
                    r=robots[w]
                    y=NeckRelease.step(r,k-175,z['q'][i],z['v'][i],z['obs'][i],z['prev'][i],z['loads'][i,1:],bool(z['head'][i]))
                    t=k-r.replay.entry if r.replay.entry is not None else -1
                    proposed.append(y.copy());offsets.append(t);history.append(r.replay.history.copy())
                    # Reduce negative right hip roll increments before the observed unload. No left hip edits.
                    bound=y[10]
                    if 28<=t<=48 and min(z['loads'][i,1:])>=.1:
                        bound=max(float(bound),float(z['prev'][i,10])-.02)
                        if role=='limit' and w==677:y[10]=bound
                    if t>=0:r.cmds.append(float(y[1]))
                    limits.append(bound);commands.append(y)
                z.update(target=np.stack(commands),proposed=np.stack(proposed),offset=np.array(offsets),
                         policy=np.stack(history),limit=np.array(limits))
                if k==388:
                    for field in ['proposed','offset','policy']:np.testing.assert_array_equal(z[field],mem['original'][field])
                    assert np.argwhere(z['target']!=mem['original']['target']).tolist()==([[j,10]] if role=='limit' else [])
                raw=actions[k-100].copy();raw[ids]=z['target']-home
                assert np.isfinite(raw).all() and abs(z['target']-z['prev']).max()<=.040002
                with patch.object(env,'_reset_idx',no_reset):
                    _,_,done,timeout,_=env.step(torch.as_tensor(raw,device=env.device))
                assert not done.any() and not timeout.any()
                sent=base.cpu(term._processed_actions)
                np.testing.assert_allclose(sent[ids],z['target'],atol=2e-5,rtol=0)
                np.testing.assert_allclose(sent[other],dest[k-100,other],atol=2e-5,rtol=0)
                rows.append(dict(k=k,**z,received=sent[ids],motor=base.cpu(env.sim.data.ctrl[ids])))
                if (k-388)%10==0:report('LIVE',role,k,float(np.linalg.norm(z['v'][j,3:6])))
                info['elapsed_controls']+=1
            fp=out/(role+'.npz')
            np.savez_compressed(fp,**{n:np.stack([x[n] for x in rows]) for n in rows[0]})
            info['arms'][role]=dict(first=388,last=437,restored=True,sha256=sha(fp))
            save(out/'progress.json',info)
        meter.check()
        assert info['elapsed_controls']==150
        info['physics_steps']=750
        save(out/'results.json',info);report('CLOSED',150,3)
if __name__=='__main__':
    from run_rise_yaw_impulse import recording,y
    y.STAGE=STAGE
    y.out=out
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode(),patch.object(base,'setup',recording):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1)
        main()
