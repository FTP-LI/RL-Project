"""Separate solved normal force, sensor time, and the read used by the controller."""
from pathlib import Path
from unittest.mock import patch
import fcntl
import torch,warp as wp,numpy as np
import test_standing_pitch_brake as original
from getup_support_credit_device import SolvedFloorLoad

prev=original.previous
dev=prev.route
KEY='standing_support_clock'
STAGE=KEY.replace('_','-')
PLAN=dev.ROOT/'configs/experiments'/(KEY+'.json')
REPORT=dev.ROOT/'records/reports'/STAGE
ROLES=original.ROLES
END=414
original_collect=prev.collect

def collect(env,cfg,actors,folder,observer,watch,ledger):
    meter=SolvedFloorLoad(env,single_foot_minimum=.1,both_feet_minimum=.65)
    sensors=[]
    for side in ('left','right'):
        for kind in ('found','force'):
            sensor=env.sim.mj_model.sensor(f'feet_ground_contact_{side}_foot_collision_{kind}')
            adr=int(sensor.adr[0]);sensors.extend(range(adr,adr+int(sensor.dim[0])))
    assert len(sensors)==8
    ids=torch.as_tensor(sensors,device=env.device)
    step,forward=env.sim.step,env.sim.forward
    original_pivot=prev.current.Record.__call__
    active=None
    stage=0
    buf={key:{} for key in ROLES}
    labels=iter(ROLES)
    focus=[439,672,677,531]
    def keep(key,value):
        buf[active].setdefault(key,[]).append(value.clone())
    def sample(name):
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
            meter.capture()
        keep(name+'_loads',wp.to_torch(meter.normal)[:,1:]/meter.weight)
        keep(name+'_sensor',env.sim.data.sensordata.index_select(1,ids))
    def solve(*a,**kw):
        nonlocal stage
        result=step(*a,**kw)
        if active is not None:
            stage+=1
            sample('solve')
            keep('velocity',env.sim.data.qvel[focus,3:6])
        return result
    def refresh(*a,**kw):
        if active is not None and stage:
            sample('before')
            result=forward(*a,**kw)
            sample('after')
            return result
        return forward(*a,**kw)
    def decision(pivot,env,k,action,previous,live):
        nonlocal active,stage
        if k==330:
            active=next(labels)
        if 330<=k<END:
            stage=0
            sample('decision')
            keep('found',env.scene['feet_ground_contact'].data.found.reshape(896,2,-1).any(dim=-1))
        value=original_pivot(pivot,env,k,action,previous,live)
        if 330<=k<END:
            keep('read',wp.to_torch(live.normal)[:,1:]/live.weight)
        return value
    class Phase(dev.release.recorder.Composition):
        def action(self,k,sensed,previous):
            nonlocal active,stage
            if k==100:active=None;stage=0
            return super().action(k,sensed,previous)
    with patch.object(env.sim,'step',solve),patch.object(env.sim,'forward',refresh),patch.object(prev.current.Record,'__call__',decision),patch.object(dev.release.recorder,'Composition',Phase):
        original_collect(env,cfg,actors,folder,observer,watch,ledger)
    meter.check()
    for role,rows in buf.items():
        lengths={k:len(v) for k,v in rows.items()}
        print("CLOCK_ROWS",role,lengths,flush=True)
        saved=folder/role/'support-clock.npz'
        np.savez_compressed(saved,focus=focus,**{k:torch.stack(v).cpu().numpy() for k,v in rows.items()})
        ledger["branches"][role]["timing_sha256"]=dev.sha(saved)

def main():
    p=dev.read(dev.PROJECT)
    if not PLAN.exists():
        n=p["goal_execution"][original.KEY]
        assert n["status"]=="reviewed" and not p["staged_training_request"]["simulation_running"]
        cfg=dev.read(original.PLAN,n["protocol_sha256"])
        assert cfg["environment"]["seed"]==1257 and cfg["composition"]["foot_friction"]==.8
        cap=100+len(ROLES)*(END-100)
        cfg.update(stage=STAGE,record='records/evaluations/'+STAGE,maximum_unique_controls=cap,
            maximum_physics_substeps=5*cap,maximum_control_transitions=896*cap)
        cfg["environment"]["run_id"]=STAGE
        cfg["composition"]["maximum_controls"]=END
        cfg["solver_comparison"]["maximum_solver_launches"]=500+len(ROLES)*dev.matched.solve_count(END)
        for f in [Path(__file__).resolve(),original.PLAN,dev.ROOT/'records/experiments'/STAGE/'protocol.md']:
            cfg["references"][dev.rel(f)]=dev.sha(f)
        dev.write(PLAN,cfg)
        p["goal_execution"][KEY]=dict(status="sample-ready",run_id=STAGE,protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN))
        p["staged_training_request"].update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True)
        dev.write(dev.PROJECT,p)
    with patch.object(prev.s,"put",original.put_all),patch.multiple(prev,KEY=KEY,STAGE=STAGE,PLAN=PLAN,
            REPORT=REPORT,ROLES=ROLES,LABELS=original.LABELS,NeckRelease=original.PitchBrake,collect=collect):
        prev.main()

if __name__=='__main__':
    with (Path.home()/'XGO-Duck/training.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
