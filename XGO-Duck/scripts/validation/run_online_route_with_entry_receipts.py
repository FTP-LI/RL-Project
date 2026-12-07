"""Run the online low-friction route and preserve each live entry before the roll policy acts."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import torch
import run_live_first_support_route as previous
import nominal_skill_composition_controller as composition
from run_recorded_entry_native_return import archive,StandingFork,gpu_sample
from capture_route_guard_frame import recording_guard

dev=previous.dev
KEY="online_route_with_entry_receipts"
STAGE=KEY.replace("_","-")
PLAN=dev.ROOT/"configs/experiments"/(KEY+".json")
REPORT=dev.ROOT/"records/reports"/STAGE


def freeze():
    project=dev.read(dev.PROJECT);nodes=project["goal_execution"]
    base=nodes[previous.KEY];cfg=dev.read(dev.ROOT/base["protocol"],base["protocol_sha256"])
    assert cfg["composition"]["worlds"]==896 and cfg["environment"]["seed"]==1257
    cfg.update(stage=STAGE,record="records/evaluations/"+STAGE)
    cfg["environment"]["run_id"]=STAGE
    for name in ("run_online_route_with_entry_receipts.py","run_recorded_entry_native_return.py","capture_route_guard_frame.py"):
        p=Path(__file__).with_name(name);cfg["references"][dev.rel(p)]=dev.sha(p)
    cfg["entry_capture"]=dict(control=600,states="one full native state per independently observed roll entry")
    REPORT.mkdir(exist_ok=True,parents=True);dev.write(PLAN,cfg)
    nodes[KEY]=dict(status="sample-ready",run_id=STAGE,protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN),development_seed=1257,independent_seed_reserved=2247)
    project["staged_training_request"].update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True)
    dev.write(dev.PROJECT,project)


def collect(env,plan,actors,folder,observer,watch,ledger):
    roles=iter(dev.ROLES)
    class Capture(dev.release.recorder.Composition):
        def action(self,k,sensed,previous_target):
            if k==100:self.saved_role=next(roles)
            if k==600:
                gpu=gpu_sample();cap=plan["composition"]["observer"]["gpu_memory_fraction_limit"]
                fork=StandingFork(env,self,actors["getup"],int((gpu["total_mib"]*cap-gpu["used_mib"])*1024**2))
                sub=folder/self.saved_role;path=sub/"roll-entry-state.pt"
                archive(fork,path)
                receipt=dict(physical=fork.plant.verify(),controller_sha256=fork.expected)
                dev.write(sub/"roll-snapshot.json",receipt)
                # The base collector merges its branch ledger only after returning.
                # Store the receipt beside the state immediately, including on a later protective stop.
                dev.write(sub/"entry-file.json",dict(file=path.name,sha256=dev.sha(path),restore=receipt))
                del fork
            return super().action(k,sensed,previous_target)
    with patch.object(composition,"check_state",recording_guard(folder/"protected-frames")),patch.object(dev.release.recorder,"Composition",Capture):
        previous.collect(env,plan,actors,folder,observer,watch,ledger)
    for role,branch in ledger["branches"].items():
        branch["full_snapshot_sha256"]=dev.read(folder/role/"entry-file.json")["sha256"]


if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not PLAN.exists():freeze()
        with patch.multiple(previous.live.neck,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,collect=collect):
            previous.live.neck.main()
