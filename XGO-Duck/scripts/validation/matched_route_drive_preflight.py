"""Zero-motion comparison of the accepted low-friction actors, supply and actuator lag."""
from pathlib import Path
from unittest.mock import patch
import fcntl,sys
import numpy as np
import torch
import preflight_nominal_timestep_low_friction as low
from run_nominal_roll_support_transfer import layout
from recover_nominal_skill_composition_zero import feedback,isolated_components
from run_nominal_route_voltage_delay import physical_arrays

parent=low.parent
root=low.ROOT
spec=root/'configs/experiments/route_drive_preflight.json'
cfg=low.read(spec)
out=root/'records/evaluations/route-drive-preflight'

def configure(plan):
    setup=low.configured(plan)
    motor,=setup.scene.entities['robot'].articulation.actuators
    voltage,ticks=cfg['arms'][plan['drive_probe']]
    assert setup.events['foot_friction'].params['ranges']==(.8,.8)
    assert motor.vin_range==(7.7,7.7) and motor.delay_min_lag==motor.delay_max_lag==1
    # Keep the same actuator torque ceiling and reset control. Voltage changes after qualification.
    assert motor.vin_range==(7.7,7.7)
    motor.delay_min_lag=motor.delay_max_lag=ticks
    return setup

def inspect(arm):
    project=low.read(low.PROJECT)
    assert not any(project['staged_training_request'][key] for key in ('simulation_running','learning_running','deployment_authorized_now'))
    assert low.sha(spec)==project['goal_execution']['route_drive_preflight']['protocol_sha256']
    plan=low.read(root/cfg['source'],cfg['sha256'])
    assert plan['composition']['foot_friction']==.8 and plan['environment']['seed']==1257
    assert len({x['model_sha256'] for x in plan['models'].values()})==9
    for item in plan['models'].values():assert low.sha(root/item['model'])==item['model_sha256']
    voltage,ticks=cfg['arms'][arm]
    plan.update(drive_probe=arm)
    plan['composition']['voltage_v']=voltage
    folder=out/('matched-'+arm)
    assert not folder.exists()
    watch=parent.MemoryWatch(plan['composition']['observer']['gpu_memory_fraction_limit'])
    with watch.active(),patch.object(feedback,"components",isolated_components),patch.multiple(parent,config=configure,PLAN=spec):
        env=parent.cuda_env(plan)
        try:
            watch.sample()
            obs,_=env.reset(seed=1257)
            actors=parent.load_actors(plan,env.device,lambda:env.common_step_counter)
            proof=parent.qualify(env,obs,plan,actors,folder)
            assert proof['physical_substeps']==0 and env.common_step_counter==env._sim_step_counter==0
            actuator,channels=layout(env,plan['walking']['joint_names'])
            assert len(channels['joint_names'])==14 and env.num_envs==896
            assert actuator.cfg.delay_min_lag==actuator.cfg.delay_max_lag==ticks
            assert actuator._delay_buffer is not None and env.physics_dt==.004 and env.step_dt==.02
            nominal=parent.cpu(actuator.vin_tensor).copy()
            np.testing.assert_allclose(nominal,7.7,atol=5e-7,rtol=0)
            if arm=='supply':actuator.vin_tensor.fill_(voltage)
            vin=parent.cpu(actuator.vin_tensor)
            prior=parent.cpu(actuator._prev_motor_torque)
            ceiling=np.asarray(env.sim.mj_model.actuator_forcerange)
            assert ceiling.shape==(14,2)
            with np.load(folder/'reset.npz') as z:
                for key in ('ctrl','qpos','qvel'):
                    np.testing.assert_array_equal(z[key],parent.cpu(getattr(env.sim.data,key)))
                np.testing.assert_array_equal(z['actor'],parent.cpu(env.obs_buf['actor']))
            assert env.common_step_counter==env._sim_step_counter==0
            gain=parent.cpu(actuator.vin_drop_gain)
            assert vin.shape==gain.shape==(896,1) and (gain>0).all()
            np.testing.assert_allclose(vin,voltage,rtol=0,atol=5e-7)
            fields=physical_arrays(env)
            np.testing.assert_array_equal(fields['expanded_geom_friction'][:,[12,30],0],np.full((896,2),.8,np.float32))
            arrays=folder/'drive.npz'
            np.savez_compressed(arrays,**fields,supply=vin,drop_gain=gain,nominal=nominal,ceiling=ceiling,prior=prior)
            watch.sample()
            low.write(folder/'probe.json',dict(group=arm,ticks=ticks,voltage=voltage,physics_dt=env.physics_dt,
                  step_dt=env.step_dt,channels=channels,setup_sha256=low.sha(spec),actor_sha256=low.sha(folder/'proof.json'),
                  fields_sha256=low.sha(arrays),physics_steps=0,hardware_io=False))
            print('MATCHED_DRIVE',arm,voltage,ticks,max(proof['max_abs_model_errors'].values()),flush=True)
        finally:env.close()

if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as f,torch.inference_mode():
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for arm in (sys.argv[1:] or list(cfg['arms'])):inspect(arm)
