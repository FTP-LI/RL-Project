"""Read forward refresh and integration separately. Save all three sites before any guard exit."""
from pathlib import Path
from contextlib import contextmanager
import fcntl,sys,time
from unittest.mock import patch
import numpy as np
import torch
import run_walk_speed_tracking as base
from analyze_walk_speed_tracking import ROOT,digest,read,dump
from roll_contact_clock_capture import ContactClock
STAGE="roll-boundary-77"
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
            samples=[];states=[];motor=[];solver=[];detail={};watch=[77,196,775]
            clocks=[]
            class ProbeEnd(Exception):pass
            def frame(tag):
                raw=env.sim.wp_data
                for key in ("qvel","qpos","ctrl","qacc","qfrc_smooth","qfrc_constraint","qacc_smooth","qacc_warmstart","solver_niter","nefc","qfrc_actuator"):
                    detail[tag+"_"+key]=getattr(raw,key).numpy()[watch].copy()
                detail[tag+"_target"]=base.cpu(env.action_manager.get_term("joint_pos")._processed_actions)[watch]
                num=int(raw.nacon.numpy()[0])
                ix=np.where(raw.contact.worldid.numpy()[:num]==77)[0]
                for key in ("geom","pos","efc_address","dist","frame"):
                    detail[tag+"_"+key]=getattr(raw.contact,key).numpy()[ix].copy()
                n=int(raw.nefc.numpy()[77])
                for key in ("id","type","J","D","aref","vel","force","frictionloss"):
                    detail[tag+"_row_"+key]=getattr(raw.efc,key).numpy()[77,:n].copy()
            forward=env.sim.forward
            def observe_forward(*a,**kw):
                idx=len(solver)
                if idx in (20,40):frame("before_refresh"+str(idx))
                result=forward(*a,**kw)
                if idx in (20,40):frame("after_refresh"+str(idx))
                return result
            old=base.replay.SolverClock
            robot=env.scene["robot"]
            head=robot.find_bodies("jaw_soft")[0][0]
            class Clock(old):
                def __init__(self,env,path,plan):
                    super().__init__(env,path,plan)
                    clocks.append(self)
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
                        if i in (0,20,40):frame("pre"+str(i+1))
                        solve()
                        if i<1600:
                            dt=1 if i<1200 else 2
                            assert self.factor*dt==4
                            if i<60:frame("post"+str(i+1))
                            counts,normal=meter.read_contacts()
                            ms=i+1 if dt==1 else 1200+2*(i-1199)
                            row=dict(ms=ms,points=counts[watch],load=normal[watch]/meter.weight,
                                qvel=raw.qvel.numpy()[watch].copy(),ctrl=raw.ctrl.numpy()[watch].copy())
                            solver.append(row)
                            samples.append((ms,dt,row['load']))
                            if i in (59,919,1599):
                                if i==59:np.savez_compressed(folder/"boundary-read.npz",**detail)
                                print("SOLVED",arm,ms,flush=True)
                    self.solve=capture
            orig=base.cmp.Composition.observe_roll
            fields=("qpos","qvel","ground_contact","head_contact","foot_contact","angular_velocity","height","head_penetration_m","active")
            def save():
                if not samples:return
                np.savez_compressed(folder/"solver.npz",**{n:np.stack([x[n] for x in solver]) for n in solver[0]})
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
                    if k==603 and arm.startswith("sorted"):
                        save()
                        clocks[0].select(1)  # restore the outer 4ms clock before the next fork
                        raise ProbeEnd()
                    if k in (670,700,740):save()
                if k==1050:
                    u=self.roll_route.roll_latch
                    np.savez(folder/"landing.npz",landed=self.roll_route.stand_at>=0,entry=self.roll_entry,
                             done=u.finished,intact=u.intact,hold=u.dwell)
            try:
                with adjustment(env,arm,folder),patch.object(base,"RAW",OUT/arm),patch.object(base.replay,"SolverClock",Clock),patch.object(base.cmp.Composition,"observe_roll",observe),patch.object(env.sim,"forward",observe_forward):
                    base.trial(env,actors,plan,ledger,cfg,role,"entry")
            except ProbeEnd:
                assert arm.startswith("sorted") and len(solver)==60
                dump(folder/"diagnostic.json",dict(last=603,scored=False,boundary=digest(folder/"boundary-read.npz")))
                print("DIAGNOSTIC",arm,603,flush=True)
                continue
            rec=read(folder/"entry-file.json")
            assert rec["source"]==ledger["branches"][role]["full_snapshot_sha256"]
            dump(folder/"proof.json",{n:digest(folder/n) for n in ("window.npz","landing.npz","entry-file.json","boundary.npz","solver.npz","start.npz","restored.npz","boundary-read.npz","settings.json")})
            print("DONE",arm,role,rec["admission"],flush=True)
@contextmanager
def adjustment(env,arm,folder):
    if arm.startswith("original-"):
        yield
    elif arm.startswith("sorted"):
        from candidate_roll_solver_77 import adjust
        with adjust(env,folder):
            yield
    else:
        from candidate_roll_boundary_77 import adjust
        with adjust(env,folder):
            yield
if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(sys.argv[1],sys.argv[2:])
