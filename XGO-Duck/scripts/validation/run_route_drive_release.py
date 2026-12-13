"""Check motor delay and load-dependent supply at the first policy command, simulation only."""
from matched_route_drive_preflight import (low,cfg,layout,configure,physical_arrays,feedback,isolated_components,
        root,parent,patch,torch,np,fcntl,Path,sys,out as initial,spec as initial_config)
from run_nominal_route_voltage_delay import MotorClock
spec=root/'configs/experiments/route_drive_release.json'
out=root/'records/evaluations/route-drive-release'
settings=low.read(spec)

def sample(env,plan,actors,folder,arm,watch):
    clock=MotorClock(env,folder,plan)
    clock.window_end=104
    assert clock.window_begin==99 and clock.start==100
    ctl=parent.Composition(plan,actors,env.device)
    term=env.action_manager.get_term('joint_pos')
    endpoint=parent.EndpointReadback(env,folder)
    poses=None
    snapshots=[]
    d=plan['composition']
    actuator=clock.actuator
    process=term.process_actions
    def dispatch(raw):
        process(raw)
        ctl.apply(term,previous,k,action)
    def check():
        endpoint.capture()
        assert not endpoint.first_mismatches
        assert torch.isfinite(env.sim.data.qpos).all() and torch.isfinite(env.sim.data.qvel).all()
    check()
    with patch.object(term,'process_actions',dispatch),patch.object(actuator,'apply_delay',clock.apply_delay),patch.object(env.sim,'step',clock.step):
        for k in range(settings['controls']):
            watch.check()
            assert env.common_step_counter==k and env._sim_step_counter==5*k
            sensed=env.obs_buf['actor'].clone()
            previous=term.previous_target.clone()
            action=ctl.action(k,sensed,previous)
            _,_,done,truncated,_=clock.control_step(action.raw)
            check()
            assert not done.any() and not truncated.any() and (env.episode_length_buf==k+1).all()
            if k in (49,99,103):
                print('RELEASE_CHECK',arm,k+1,clock.executed,flush=True)
            if k>=98:snapshots.append(parent.cpu(env.sim.data.qpos).copy())
            if k==99:
                poses=np.array(parent.classify_release(parent.projected_gravity(snapshots[-1][:,3:7]),
                    plan['environment']['criteria']['release_alignment_min']))
                counts={name:int((poses==name).sum()) for name in (*parent.POSES,'other')}
                assert sum(counts.values())==896
                limit=d['qualification']
                assert counts['right-side']>=limit['minimum_actual_right_side_releases'] and not counts['other']
                assert min(counts[name] for name in parent.POSES)>=limit['minimum_each_other_actual_release']
    clock.leave()
    assert env.common_step_counter==104 and env._sim_step_counter==520 and clock.executed==540
    assert len(clock.motor_rows)==25 and clock.pending is None
    assert len(clock.audit_rows)==4
    endpoint.save(105)
    path=folder/'motor.npz'
    np.savez_compressed(path,poses=poses,qpos=snapshots,
            **{name:np.stack([row[name] for row in clock.motor_rows]) for name in clock.motor_rows[0]})
    low.write(folder/'release.json',dict(arm=arm,motor_sha256=low.sha(path),supply_floor=float(actuator.cfg.vin_min),
        clock=clock.audit_rows,pose_counts=counts,controls=104,motor_ticks=520,solves=540,hardware_io=False,learning_updates=0))
    print('RECORDED',arm,counts,flush=True)

def inspect(arm):
    project=low.read(low.PROJECT)
    assert not any(project['staged_training_request'][k] for k in ('simulation_running','learning_running','deployment_authorized_now'))
    assert low.sha(spec)==project['goal_execution']['route_drive_release']['protocol_sha256']
    for name,h in settings['source'].items():assert low.sha(root/name)==h
    plan=low.read(root/cfg['source'],cfg['sha256'])
    assert plan['composition']['foot_friction']==.8 and plan['environment']['seed']==1257
    for item in plan['models'].values():assert low.sha(root/item['model'])==item['model_sha256']
    volts,ticks=cfg['arms'][arm]
    plan.update(drive_probe=arm)
    plan['composition']['voltage_v']=volts
    folder=out/arm
    assert not folder.exists()
    preload=initial/('matched-'+arm)
    source=low.read(root/'records/reports/route-drive-preflight/sources.json')['evidence'][arm]
    watch=parent.MemoryWatch(plan['composition']['observer']['gpu_memory_fraction_limit'])
    with watch.active(),patch.object(feedback,'components',isolated_components),patch.multiple(parent,config=configure,PLAN=spec):
        env=parent.cuda_env(plan)
        try:
            watch.sample()
            obs,_=env.reset(seed=1257)
            actors=parent.load_actors(plan,env.device,lambda:env.common_step_counter)
            proof=parent.qualify(env,obs,plan,actors,folder)
            assert proof['physical_substeps']==0 and env.common_step_counter==env._sim_step_counter==0
            actuator,channels=layout(env,plan['walking']['joint_names'])
            assert actuator.cfg.delay_min_lag==actuator.cfg.delay_max_lag==ticks
            if arm=='supply':actuator.vin_tensor.fill_(volts)
            for f,key in [('reset.npz','reset'),('drive.npz','fields')]:
                assert low.sha(preload/f)==source[key]
            with np.load(preload/'reset.npz') as prev,np.load(folder/'reset.npz') as current:
                for name in current.files:np.testing.assert_array_equal(current[name],prev[name])
            with np.load(preload/'drive.npz') as prev:
                fields=physical_arrays(env)
                fields.update(ceiling=env.sim.mj_model.actuator_forcerange,prior=parent.cpu(actuator._prev_motor_torque),
                        supply=parent.cpu(actuator.vin_tensor),drop_gain=parent.cpu(actuator.vin_drop_gain))
                for name,x in fields.items():np.testing.assert_array_equal(x,prev[name])
            sample(env,plan,actors,folder,arm,watch)
        finally:env.close()

if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for arm in (sys.argv[1:] or list(cfg['arms'])):inspect(arm)
