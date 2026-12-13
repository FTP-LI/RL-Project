"""Replay the frozen speed-route roll entry with read-only 1 ms measurements."""
from pathlib import Path
from contextlib import contextmanager
import fcntl,sys,time
from unittest.mock import patch
import numpy as np
import torch
import run_walk_speed_tracking as base
from analyze_walk_speed_tracking import ROOT,digest,read,dump
from roll_contact_clock_capture import ContactClock
STAGE="roll-contact-775"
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
            samples=[];states=[];motor=[];latch=[]
            old=base.replay.SolverClock
            class Clock(old):
                def __init__(self,env,path,plan):
                    super().__init__(env,path,plan)
                    np.testing.assert_array_equal(base.cpu(env.sim.data.qvel),qvel)
                    meter=ContactClock(env,dict(capture_seconds=(0,1),maximum_batched_substeps=1000,load_threshold_nominal_weight_fraction=.01))
                    solve=self.solve
                    def capture():
                        i=self.executed
                        solve()
                        if 360<=i<1000:
                            assert self.factor==4
                            _,normal=meter.read_contacts()
                            samples.append((i+1,(normal/meter.weight).astype(np.float32),base.cpu(self.sim.data.qvel[:,2])))
                    self.solve=capture
            orig=base.cmp.Composition.observe_roll
            def observe(self,k,f):
                orig(self,k,f)
                if k<=670:
                    states.append((k,*[f[a].copy() for a in ("qpos","qvel","ground_contact","head_contact","foot_contact")]))
                    u=self.roll_route.roll_latch
                    latch.append((u.angle.copy(),u.supported.copy(),u.finished.copy()))
                    motor.append(base.cpu(env.action_manager.get_term("joint_pos")._processed_actions))
                if k==670:
                    ms,load,vz=map(np.stack,zip(*samples))
                    np.testing.assert_array_equal(ms,np.arange(361,1001))
                    assert np.isfinite(load).all()
                    angle,weighted,finished=map(np.stack,zip(*latch))
                    step,pos,vel,on,head,feet=map(np.stack,zip(*states))
                    np.savez(folder/"window.npz",ms=ms,load=load,vz=vz,k=step,qpos=pos,qvel=vel,ground=on,head=head,feet=feet,
                             actual=np.stack(motor),angle=np.rad2deg(angle),weighted=np.rad2deg(weighted),finished=finished)
                    print("WINDOW",role,arm,float(np.rad2deg(weighted[:,775]).max()),flush=True)
                if k==1050:
                    u=self.roll_route.roll_latch
                    np.savez(folder/"landing.npz",landed=self.roll_route.stand_at>=0,entry=self.roll_entry,
                             done=u.finished,intact=u.intact,hold=u.dwell)
            spec=plan
            with adjustment(plan,arm,folder),patch.object(base,"RAW",OUT/arm),patch.object(base.replay,"SolverClock",Clock),patch.object(base.cmp.Composition,"observe_roll",observe):
                # base.trial branches as RAW / role / entry.
                base.trial(env,actors,spec,ledger,cfg,role,"entry")
            rec=read(folder/"entry-file.json")
            assert rec["source"]==ledger["branches"][role]["full_snapshot_sha256"]
            dump(folder/"proof.json",{n:digest(folder/n) for n in ("window.npz","landing.npz","entry-file.json","boundary.npz")})
            print("DONE",arm,role,rec["admission"],flush=True)
@contextmanager
def adjustment(plan,arm,folder):
    if arm.startswith("original-"):
        yield
        return
    # At k624 and k630, lowering head pitch reduces the collision gap locally.
    # Leave the existing neck, the contact evaluator and the motor clock intact.
    spec=read(CFG.with_name("roll_contact_775_candidate.json"))
    assert (spec["joint"],spec["change_rad"],spec["start"],spec["stop"])==("head_pitch",-.002,622,630)
    joint=plan["walking"]["joint_names"].index(spec["joint"])
    lo,hi=plan["environment"]["joint_limits"][joint]
    packets=[]
    original=base.cmp.Composition.apply
    def apply(self,term,previous,k,action):
        if spec["start"]<k<=spec["stop"]:
            m=packets[-1][1]
            np.testing.assert_allclose(base.cpu(previous[:,joint])[m],packets[-1][3][m],rtol=0,atol=3e-5)
        original(self,term,previous,k,action)
        if spec["start"]<=k<spec["stop"]:
            m=action.mode==base.cmp.ROLLING
            before=base.cpu(term._processed_actions[:,joint])
            ids=torch.as_tensor(m,device=term._processed_actions.device)
            val=(term._processed_actions[ids,joint]+spec["change_rad"]).clamp(lo,hi)
            for name in ("requested_target","projected_destination","previous_target","_processed_actions"):
                getattr(term,name)[ids,joint]=val
            packets.append((k,m.copy(),before,base.cpu(term._processed_actions[:,joint])))
    with patch.object(base.cmp.Composition,"apply",apply):
        yield
    assert len(packets)==8
    k,mask,before,after=map(np.stack,zip(*packets))
    np.savez(folder/"targets.npz",k=k,mask=mask,before=before,after=after)
if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(sys.argv[1],sys.argv[2:])
