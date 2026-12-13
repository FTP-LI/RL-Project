"""Two development routes from the same release with an unchanged actor set."""
from pathlib import Path
import fcntl
from unittest.mock import patch
import torch
import run_online_second_dwell_route as origin
import test_standing_transfer_repeatability as neck
import test_standing_right_hip_lead as hip

dev=origin.dev
KEY="online_standing_transfer"
STAGE=KEY.replace("_","-")
PLAN=dev.ROOT/"configs/experiments"/(KEY+".json")
REPORT=dev.ROOT/"records/reports"/STAGE
CONTROLLER="neck-release"
def freeze():
    project=dev.read(dev.PROJECT)
    nodes=project["goal_execution"]
    assert not project["staged_training_request"]["simulation_running"]
    src=nodes[origin.KEY]
    cfg=dev.read(origin.PLAN,src["protocol_sha256"])
    assert not src["both_repeats_passed"] and cfg["environment"]["seed"]==1257 and cfg["independent_seed_reserved"]==2247
    assert cfg["composition"]["maximum_controls"]==2125 and cfg["composition"]["foot_friction"]==.8
    assert set(cfg["seven_command"]["minimum_by_command"].values())=={122} and cfg["seven_command"]["minimum_overall"]==852
    for key in (hip.KEY,neck.KEY):
        obj=nodes[key]
        decision=dev.ROOT/obj["comparison"]
        stats=dev.read(decision,obj["comparison_sha256"])
        assert obj["status"]=="reviewed" and not stats["learning_updates"] and not stats["reserved_seed_used"]
        cfg["references"][dev.rel(decision)]=dev.sha(decision)
    for path in (Path(__file__).resolve(),Path(hip.__file__).resolve(),Path(neck.__file__).resolve(),dev.ROOT/"records/experiments"/STAGE/"protocol.md"):
        cfg["references"][dev.rel(path)]=dev.sha(path)
    cfg.update(stage=STAGE,record="records/evaluations/"+STAGE)
    cfg["environment"]["run_id"]=STAGE
    cfg["live_getup"].update(controller=CONTROLLER,neck_release_timeout_controls=8,hip_lead_cap_rad=.08 if CONTROLLER=="hip-lead" else None)
    REPORT.mkdir(exist_ok=True,parents=True)
    dev.write(PLAN,cfg)
    nodes[KEY]=dict(status="sample-ready",run_id=STAGE,protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN),
                    development_seed=1257,independent_seed_reserved=2247,controller=CONTROLLER)
    project["staged_training_request"].update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True)
    dev.write(dev.PROJECT,project)

def collect(env,plan,actors,folder,observer,watch,ledger):
    assert plan["live_getup"]["controller"]==CONTROLLER
    implementation={"neck-release":neck.NeckRelease,"hip-lead":hip.LimitLead}[CONTROLLER]
    with patch.object(origin,"Rise",implementation):
        origin.collect(env,plan,actors,folder,observer,watch,ledger)

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not PLAN.exists():freeze()
        with patch.multiple(origin.online.previous.live.neck,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,collect=collect):
            origin.online.previous.live.neck.main()
