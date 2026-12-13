"""Freeze all 896 motor targets, including the first post-fork packet, and read the actual solver."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import torch,warp as wp,numpy as np
import capture_online_handoff_snapshot as stage
from getup_support_credit_device import SolvedFloorLoad
from getup_disk_fork import load_fork
from local_getup_scale import gpu_sample

route=stage.route
base=stage.base
KEY="handoff_substeps"
STAGE=KEY.replace("_","-")
PLAN=route.ROOT/"configs/experiments"/(KEY+".json")
REPORT=route.ROOT/"records/reports"/STAGE
END=332
ROLES=stage.ROLES

def collect(env,cfg,actors,folder,observer,watch,ledger):
    source=cfg["packet"]
    parent=route.ROOT/source["dir"]
    receipt=route.read(parent/"handoff.json",source["receipt"])
    with np.load(parent/"selected-first/pre-roll-standing.npz") as z:
        targets=torch.as_tensor(z["actual_target"][230:232],device=env.device)
    assert route.sha(parent/"selected-first/pre-roll-standing.npz")==source["targets"]
    meter=SolvedFloorLoad(env,single_foot_minimum=.10,both_feet_minimum=.2)
    term=env.action_manager.get_term("joint_pos")
    state=stage.LOCAL/"physical.pt.gz"
    raw=env.sim.step
    role_it=iter(ROLES)
    dumps={r:{} for r in ROLES}
    active=None
    def solve(*a,**kw):
        if active is None:return raw(*a,**kw)
        buf=dumps[active]
        data=env.sim.data
        def keep(name,t):buf.setdefault(name,[]).append(t.clone())
        keep("before_ctrl",data.ctrl)
        keep("before_qvel",data.qvel)
        keep("before_qpos",data.qpos)
        keep("target",term._processed_actions)
        result=raw(*a,**kw)
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(env.device)),sync_enter=True,sync_exit=True):
            meter.capture()
        keep("loads",wp.to_torch(meter.normal)/meter.weight)
        for name in ("qpos","qvel","qfrc_actuator","qfrc_constraint","qacc"):
            keep(name,getattr(data,name))
        return result
    class Replay(route.release.recorder.Composition):
        def action(self,k,sensed,previous):
            nonlocal active
            if k==100:self.role=next(role_it);active=None
            if k==330:
                gpu=gpu_sample()
                cap=int((gpu["total_mib"]*.85-gpu["used_mib"])*1024**2)
                fork=base.StandingFork(env,self,actors["getup"],cap)
                proof=load_fork(fork,state,receipt["sha256"])
                assert proof==receipt["proof"]
                sensed.copy_(env.obs_buf["actor"]);previous.copy_(term.previous_target)
                active=self.role
                print("SUBSTEP_RESTORE",active,proof["physical"]["state_sha256"],flush=True)
            return super().action(k,sensed,previous)
        def apply(self,term,previous,k,action):
            super().apply(term,previous,k,action)
            if k>=330:
                for field in ("requested_target","projected_destination","previous_target","_processed_actions"):
                    getattr(term,field).copy_(targets[k-330])
    # No planning here. Replay one recorded sequence twice, including the same second target.
    with patch.object(env.sim,"step",solve),patch.object(route.release.recorder,"Composition",Replay):
        route.cross.collect(env,cfg,actors,folder,observer,watch,ledger)
    meter.check()
    for key,buf in dumps.items():
        assert len(buf["qpos"])==10
        torch.testing.assert_close(torch.stack(buf["target"]),targets.repeat_interleave(5,dim=0),atol=0,rtol=0)
        p=folder/key/"substeps.npz"
        np.savez_compressed(p,**{k:torch.stack(v).cpu().numpy() for k,v in buf.items()})
        ledger["branches"][key]["substeps_sha256"]=route.sha(p)
    print("SUBSTEP_PACKETS_VERIFIED",flush=True)

def main():
    if not PLAN.exists():
        project=route.read(route.PROJECT)
        n=project["goal_execution"][stage.KEY]
        cfg=route.read(stage.PLAN,n["protocol_sha256"])
        src=route.ROOT/n["collection"]
        record=route.read(src,n["collection_sha256"])
        cfg["packet"]=dict(dir=route.rel(src.parent),receipt=record["handoff_sha256"],targets=record["branches"][ROLES[0]]["standing_sha256"],start=330,end=END)
        cap=100+2*(END-100)
        cfg.update(stage=STAGE,record="records/evaluations/"+STAGE,maximum_unique_controls=cap,maximum_physics_substeps=cap*5,maximum_control_transitions=cap*896)
        cfg["composition"]["maximum_controls"]=END
        cfg["environment"]["run_id"]=STAGE
        cfg["solver_comparison"]["maximum_solver_launches"]=500+2*route.matched.solve_count(END)
        f=Path(__file__).resolve();cfg["references"][route.rel(f)]=route.sha(f)
        route.write(PLAN,cfg)
        REPORT.mkdir(exist_ok=True)
        project["goal_execution"][KEY]=dict(status="sample-ready",run_id=STAGE,protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN))
        project["staged_training_request"].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,project)
    with patch.multiple(base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=route.reference.LABELS,collect=collect):
        base.main()
if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
