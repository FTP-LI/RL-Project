"""Evaluate the accepted low-friction route with two motor intervals of delay at the reference voltage."""
from pathlib import Path
from unittest.mock import patch
import fcntl
import torch
import numpy as np
import run_online_standing_transfer as accepted
import score_route_lag_full as lag
import run_nominal_roll_closed_loop_timestep as timer
from run_nominal_roll_support_transfer import layout
from run_nominal_route_voltage_delay import physical_arrays

dev=accepted.dev
ROOT=dev.ROOT
KEY='route_lag_full'
STAGE=KEY.replace('_','-')
PLAN=ROOT/'configs/experiments'/(KEY+'.json')
REPORT=ROOT/'records/reports'/STAGE
EXP=ROOT/'records/experiments'/STAGE
PROBE='lag'
PRIOR=ROOT/'records/evaluations/route-drive-preflight'/('matched-'+PROBE)
BASE_SETUP=dev.release.base.configured
BASE_ZERO=dev.parent.qualify

def freeze():
    proj=dev.read(dev.PROJECT)
    g=proj['goal_execution'];s=proj['staged_training_request']
    assert not any(s[k] for k in ('simulation_running','learning_running','deployment_authorized_now'))
    assert g[KEY]['status']=='queued' and g['route_drive_release']['status']=='reviewed'
    cfg=dev.read(accepted.PLAN,g[accepted.KEY]['protocol_sha256'])
    assert cfg['composition']['voltage_v']==7.7 and cfg['composition']['foot_friction']==.8
    assert cfg['environment']['seed']==1257 and cfg['composition']['maximum_controls']==2125
    assert g[accepted.KEY]['both_repeats_passed'] and cfg['independent_seed_reserved']==2247
    cfg.update(stage=STAGE,record='records/evaluations/'+STAGE,drive_probe=PROBE)
    cfg['environment']['run_id']=STAGE
    assert cfg['composition']['voltage_v']==7.7
    cfg['drive_setup']=dict(reset_v=7.7,applied_v=7.7,delay_ticks=2,
            read_controls=[99,100,101,102,103,310,320,400,549,600,601,650,700,810,1100,1125,1126,1500,2124])
    prior=dev.read(ROOT/'records/reports/route-drive-preflight/sources.json')['evidence'][PROBE]
    assert dev.sha(PRIOR/'drive.npz')==prior['fields'] and dev.sha(PRIOR/'reset.npz')==prior['reset']
    for f in (Path(__file__).resolve(),EXP/'protocol.md',EXP/'run.sh',accepted.PLAN,Path(lag.__file__).resolve(),Path(timer.__file__).resolve(),Path(dev.matched.__file__).resolve(),
          ROOT/g['route_drive_preflight']['result'],ROOT/g['route_drive_release']['result'],PRIOR/'drive.npz',PRIOR/'reset.npz'):
        cfg['references'][dev.rel(f)]=dev.sha(f)
    dev.write(PLAN,cfg)
    g[KEY].update(status='sample-ready',development_seed=1257,protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN),worlds=896)
    g.update(current_protocol=dev.rel(PLAN),current_protocol_execution='sample-ready')
    s.update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True,current_protocol_execution='sample-ready')
    proj['current_phase']=STAGE
    dev.write(dev.PROJECT,proj)

def setup(plan):
    cfg=BASE_SETUP(plan)
    servo,=cfg.scene.entities['robot'].articulation.actuators
    assert servo.vin_range==(7.7,7.7) and servo.delay_min_lag==servo.delay_max_lag==1
    assert cfg.events['foot_friction'].params['ranges']==(.8,.8)
    # Only the simulated lag changes. The control and physics clocks keep their original schedule.
    servo.delay_min_lag=servo.delay_max_lag=2
    return cfg

def qualify(env,obs,plan,actors,folder):
    proof=BASE_ZERO(env,obs,plan,actors,folder)
    act,channels=layout(env,plan['walking']['joint_names'])
    assert env.common_step_counter==env._sim_step_counter==0
    assert act.cfg.delay_min_lag==act.cfg.delay_max_lag==plan['drive_setup']['delay_ticks']
    assert act.cfg.vin_min==7.
    np.testing.assert_allclose(dev.parent.cpu(act.vin_tensor),7.7,atol=5e-7,rtol=0)
    # Keep the archived initial voltage. The delayed target is read back in collect().
    assert plan['drive_setup']['applied_v']==7.7
    with np.load(folder/'reset.npz') as actual,np.load(PRIOR/'reset.npz') as prior:
        for name in actual.files:np.testing.assert_array_equal(actual[name],prior[name])
    with np.load(PRIOR/'drive.npz') as prior:
        fields=physical_arrays(env)
        fields.update(ceiling=env.sim.mj_model.actuator_forcerange,prior=dev.parent.cpu(act._prev_motor_torque),
            drop_gain=dev.parent.cpu(act.vin_drop_gain),supply=dev.parent.cpu(act.vin_tensor))
        for name,x in fields.items():np.testing.assert_array_equal(x,prior[name])
    print('DRIVE_RESET_VERIFIED',PROBE,plan['drive_setup'],flush=True)
    return proof

def collect(env,plan,actors,folder,observer,watch,ledger):
    actuator,channels=layout(env,plan['walking']['joint_names'])
    selected=set(plan['drive_setup']['read_controls'])
    delay=actuator.apply_delay
    compute=actuator.compute
    rows=[]
    def record_delay(command):
        k=env.common_step_counter
        if k not in selected:return delay(command)
        idx=channels['actuator_columns']
        target=dev.parent.cpu(command.position_target[:,idx]).copy()
        prev=dev.parent.cpu(actuator._prev_motor_torque).copy()
        outcome=delay(command)
        rows.append(dict(k=k,tick=env._sim_step_counter,command=target,received=dev.parent.cpu(outcome.position_target[:,idx]).copy(),prior=prev))
        return outcome
    def motor(*args,**kwargs):
        x=compute(*args,**kwargs)
        if env.common_step_counter in selected:
            row=rows[-1]
            assert row['tick']==env._sim_step_counter and 'supply' not in row
            row['supply']=dev.parent.cpu(actuator._bam_model.actuator.vin).copy()
            expected=plan['drive_setup']['applied_v']-dev.parent.cpu(actuator.vin_drop_gain)*abs(row['prior']).sum(axis=-1,keepdims=True)
            np.testing.assert_allclose(row['supply'],expected.clip(min=actuator.cfg.vin_min),rtol=0,atol=1e-6)
        return x
    try:
        with patch.object(actuator,'apply_delay',record_delay),patch.object(actuator,'compute',motor):
            accepted.collect(env,plan,actors,folder,observer,watch,ledger)
    finally:
        if rows and all('supply' in r for r in rows):
            saved=folder/'drive-live.npz'
            np.savez_compressed(saved,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
            ledger.update(drive_sha256=dev.sha(saved),drive_samples=len(rows))
            print('DRIVE_RECORD',len(rows),flush=True)

if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not PLAN.exists():freeze()
        driver=accepted.origin.online.previous.live.neck
        with patch.multiple(driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,collect=collect),patch.object(
                dev.release.base,'configured',setup),patch.object(dev.parent,'qualify',qualify),patch.object(
                timer.SolverClock,'control_step',lag.control_step),patch.object(dev.matched,'score',lag.score):
            driver.main()
