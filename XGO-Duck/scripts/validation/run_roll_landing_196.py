"""Replay the frozen speed-route roll entry with read-only solver loads and landing frames."""
from pathlib import Path
from contextlib import contextmanager
import fcntl,sys,time
from unittest.mock import patch
import numpy as np
import torch
import run_walk_speed_tracking as base
from analyze_walk_speed_tracking import ROOT,digest,read,dump
from roll_contact_clock_capture import ContactClock
STAGE="roll-landing-196"
KEY=STAGE.replace("-","_")
OUT=ROOT/"records/evaluations"/STAGE
CFG=ROOT/"configs/experiments"/(KEY+".json")
def main(role,arms):
    goals=read(ROOT/"project.json")["goal_execution"]
    assert digest(CFG)==goals[KEY]["protocol_sha256"]
    cfg=read(CFG);node=goals[cfg["source"]]
    assert not cfg["hardware_io"] and not cfg["learning_updates"] and role in base.ROLES
    plan,ledger=[base.route.read(ROOT/node[n],node[n+"_sha256"]) for n in ("protocol","collection")]
    assert plan["environment"]["seed"]==1257 and plan["neck_test"]["offset_rad"]==.02
    assert ledger["branches"][role]["full_snapshot_sha256"]==cfg["snapshots"][cfg["source"]+"/"+role]
    branch=ROOT/plan["record"]/role
    with np.load(branch/"trace-0501-0600.npz") as f:
        qvel=f["qvel"][-1]
    with base.setup(plan) as (env,actors):
        for arm in arms:
            assert arm in cfg["arms"] or arm in ("candidate-a","candidate-b")
            folder=OUT/arm/role/"entry"
            assert not folder.exists(),folder
            print("BEGIN",role,arm,time.ctime(),flush=True)
            samples=[];states=[];motor=[]
            old=base.replay.SolverClock
            robot=env.scene["robot"]
            head=robot.find_bodies("jaw_soft")[0][0]
            class Clock(old):
                def __init__(self,env,path,plan):
                    super().__init__(env,path,plan)
                    np.testing.assert_array_equal(base.cpu(env.sim.data.qvel),qvel)
                    dump(folder/"start.json",dict(source=cfg["snapshots"][cfg["source"]+"/"+role],restored=True,role=role,arm=arm))
                    meter=ContactClock(env,dict(capture_seconds=(0,1),maximum_batched_substeps=2000,load_threshold_nominal_weight_fraction=.01))
                    solve=self.solve
                    def capture():
                        i=self.executed
                        solve()
                        if 760<=i<2000:
                            dt=1 if i<1200 else 2
                            assert self.factor*dt==4
                            _,normal=meter.read_contacts()
                            samples.append((i+1 if dt==1 else 1200+2*(i-1199),dt,(normal/meter.weight).astype(np.float32)))
                    self.solve=capture
            orig=base.cmp.Composition.observe_roll
            fields=("qpos","qvel","ground_contact","head_contact","foot_contact","angular_velocity","height","head_penetration_m","active")
            def save():
                if not samples:return
                step,z,ang,eff,hold,*values=map(np.stack,zip(*states))
                ms,dt,loads=map(np.stack,zip(*samples))
                assert np.all(np.diff(ms)==dt[1:]) and np.isfinite(loads).all()
                np.savez(folder/"window.npz",ms=ms,dt=dt,load=loads,k=step,head_z=z,angle=ang,weighted=eff,
                    dwell=hold,actual=np.stack(motor),**dict(zip(fields,values)))
                print("WINDOW",role,arm,step[-1],ms[-1],flush=True)
            def observe(self,k,f):
                if k<=740:
                    states.append([k,base.cpu(robot.data.body_link_pos_w[:,head,2]),*[np.full(896,np.nan) for _ in range(3)],*[f[a].copy() for a in fields]])
                    motor.append(base.cpu(env.action_manager.get_term("joint_pos")._processed_actions))
                try:orig(self,k,f)
                except AssertionError as exc:
                    save();dump(folder/"stop.json",dict(k=k,reason=str(exc)))
                    raise
                if k<=740:
                    u=self.roll_route.roll_latch
                    states[-1][2:5]=[np.rad2deg(u.angle),np.rad2deg(u.supported),u.dwell.copy()]
                    if k in (670,700,740):save()
                if k==1050:
                    u=self.roll_route.roll_latch
                    np.savez(folder/"landing.npz",landed=self.roll_route.stand_at>=0,entry=self.roll_entry,
                             done=u.finished,intact=u.intact,hold=u.dwell)
            with adjustment(plan,arm,folder),patch.object(base,"RAW",OUT/arm),patch.object(base.replay,"SolverClock",Clock),patch.object(base.cmp.Composition,"observe_roll",observe):
                base.trial(env,actors,plan,ledger,cfg,role,"entry")
            rec=read(folder/"entry-file.json")
            assert rec["source"]==ledger["branches"][role]["full_snapshot_sha256"]
            dump(folder/"proof.json",{n:digest(folder/n) for n in ("window.npz","landing.npz","entry-file.json","boundary.npz")})
            print("DONE",arm,role,rec["admission"],flush=True)
@contextmanager
def adjustment(plan,arm,folder):
    if arm.startswith("original-"):
        yield
    elif arm=="history":
        from run_roll_contact_775 import adjustment as previous
        with previous(plan,arm,folder):
            yield
    else:
        from candidate_roll_landing_196 import adjust
        with adjust(plan,arm,folder):
            yield
if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(sys.argv[1],sys.argv[2:])
