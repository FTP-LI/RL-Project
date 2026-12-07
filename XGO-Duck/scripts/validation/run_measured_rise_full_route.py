"""Rehearse the full development route with sensor-selected get-up paths and unchanged weights."""
import fcntl
from pathlib import Path
from functools import partial
from unittest.mock import patch
import numpy as np
import torch
import run_neck_contact_full_route as neck
from getup_live_measured_shift import LiveMeasuredShift

dev=neck.dev
KEY="measured_rise_live_planning_route"
STAGE=KEY.replace("_","-")
PLAN=dev.ROOT/"configs/experiments"/(KEY+".json")
REPORT=dev.ROOT/"records/reports"/STAGE
neck_collect=neck.collect

def freeze():
    project=dev.read(dev.PROJECT);nodes=project["goal_execution"]
    base=nodes[neck.KEY]
    cfg=dev.read(dev.ROOT/base["protocol"],base["protocol_sha256"])
    assert cfg["environment"]["seed"]==1257 and cfg["independent_seed_reserved"]==2247
    assert cfg["route_selection"]=="admitted-pivot-getup"
    src=nodes["getup_measured_fork_paths"]
    measured=dev.read(dev.ROOT/src["protocol"],src["protocol_sha256"])
    assert cfg["models"]==measured["models"]
    assert cfg["walking"]["joint_names"]==measured["walking"]["joint_names"]
    assert cfg["policy_home"]==measured["policy_home"] and cfg["environment"]["criteria"]==measured["environment"]["criteria"]
    cfg["upright_transfer"]=measured["upright_transfer"]
    cfg.update(stage=STAGE,record="records/evaluations/"+STAGE)
    cfg["environment"]["run_id"]=STAGE
    cfg["composition"]["observer"]["sampling_wall_seconds"]+=2*900
    cfg["live_getup"]=dict(planning_wall_seconds_per_release=900,entry=175,end_exclusive=550,source=src["protocol_sha256"],
        treatment="Plan from measured pose and normal loads at the native control boundary; retain the validated leg feedback and standing handoff.")
    for p in (Path(__file__).resolve(),Path(__file__).with_name("getup_live_measured_shift.py"),
              Path(__file__).with_name("getup_measured_route_control.py"),Path(__file__).with_name("plan_measured_getup_path.py"),
              dev.ROOT/src["result"],dev.ROOT/base["decision"]):
        cfg["references"][dev.rel(p)]=dev.sha(p)
    REPORT.mkdir(exist_ok=True);dev.write(PLAN,cfg)
    nodes[KEY]=dict(status="sample-ready",run_id=STAGE,development_seed=1257,independent_seed_reserved=2247,
                    protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN),worlds=896)
    project["staged_training_request"].update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True)
    dev.write(dev.PROJECT,project)

def collect(env,plan,actors,folder,observer,watch,ledger):
    assert plan["environment"]["seed"]==1257
    with patch.object(dev,"PlantedShift",partial(LiveMeasuredShift,observer=observer)):
        neck_collect(env,plan,actors,folder,observer,watch,ledger)
    for role in plan["standing_pair"]["roles"]:
        sub=folder/role/"pivot-journal";branch=ledger["branches"][role]
        for name in ("measured-entry.npz","measured-selection.json","measured-targets.npz"):
            branch[name]=dev.sha(sub/name)
        # Cross-check the actual, indexed motor targets that were sent on this continuous release.
        with np.load(sub/"measured-targets.npz") as z:
            controls,worlds,target=z["control"],z["world"],z["target"]
        if len(controls):
            with np.load(folder/role/"pre-roll-standing.npz") as z:
                actual=z["actual_target"][controls-100,worlds]
            np.testing.assert_allclose(target,actual,rtol=0,atol=2e-5)
        branch["measured_target_count"]=len(controls)

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not PLAN.exists():freeze()
        with patch.multiple(neck,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,collect=collect):
            neck.main()
