"""Observe all 920 solves of world 77 without changing the original closed loop."""
from pathlib import Path
from contextlib import contextmanager
import fcntl,sys,time
from unittest.mock import patch
import numpy as np
import torch
import run_walk_speed_tracking as base
from analyze_walk_speed_tracking import ROOT,digest,read,dump
from roll_contact_clock_capture import ContactClock
STAGE="roll-solver-77"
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
            samples=[];states=[];motor=[];solver=[];shapes=[]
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
                    raw=env.sim.wp_data
                    def item(n):return getattr(raw,n).numpy()[77].copy()
                    info=dict(iterations=int(env.sim.mj_model.opt.iterations),tolerance=float(env.sim.mj_model.opt.tolerance),
                        solver=int(env.sim.mj_model.opt.solver),cone=int(env.sim.mj_model.opt.cone),
                        weight=meter.weight,arm=arm,device=str(env.device))
                    print("MODEL",info,flush=True);dump(folder/"settings.json",info)
                    def snap():
                        return {n:item(n) for n in ("qvel","qpos","ctrl","qacc_warmstart","qfrc_applied","xfrc_applied")}
                    np.savez(folder/"restored.npz",**snap())
                    def capture():
                        i=self.executed
                        if i==0:np.savez(folder/"start.npz",**snap())
                        solve()
                        if i<920:
                            assert self.factor==4
                            counts,normal=meter.read_contacts()
                            row={n:item(n) for n in ("ctrl","qvel","qpos","qacc","qacc_smooth","qfrc_smooth","qfrc_constraint","qfrc_actuator","qacc_warmstart","nefc","solver_niter")}
                            row.update(ms=i+1,points=counts[77],load=normal[77]/meter.weight)
                            solver.append(row)
                            if i<20:
                                num=int(raw.nacon.numpy()[0])
                                ix=np.where(raw.contact.worldid.numpy()[:num]==77)[0]
                                shapes.append({n:getattr(raw.contact,n).numpy()[ix].tolist() for n in ("geom","efc_address","pos","dist","frame")})
                            samples.append((i+1,1,normal[77]/meter.weight))
                            if i in (19,919):
                                np.savez(folder/"solver.npz",**{n:np.stack([x[n] for x in solver]) for n in row})
                                dump(folder/"contacts.json",shapes)
                                print("SOLVED",arm,i+1,flush=True)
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
            with adjustment(env,arm,folder),patch.object(base,"RAW",OUT/arm),patch.object(base.replay,"SolverClock",Clock),patch.object(base.cmp.Composition,"observe_roll",observe):
                base.trial(env,actors,plan,ledger,cfg,role,"entry")
            rec=read(folder/"entry-file.json")
            assert rec["source"]==ledger["branches"][role]["full_snapshot_sha256"]
            dump(folder/"proof.json",{n:digest(folder/n) for n in ("window.npz","landing.npz","entry-file.json","boundary.npz","solver.npz","start.npz","restored.npz","contacts.json","settings.json")})
            print("DONE",arm,role,rec["admission"],flush=True)
@contextmanager
def adjustment(env,arm,folder):
    if arm.startswith("original-"):
        yield
    else:
        from candidate_roll_solver_77 import adjust
        with adjust(env,folder):
            yield
if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(sys.argv[1],sys.argv[2:])
