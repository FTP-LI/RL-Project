"""Separate lateral range study, admitted only by two completed 0.22 comparisons."""
import sys,fcntl
from pathlib import Path
from analyze_walk_speed_tracking import CFG,ROOT,EXP,RAW,OUT,ROLES,NAMES,dump,digest,read,sources
import csv
LATERAL=CFG.with_name("walk_speed_lateral.json")
KEY="walk_speed_tracking"

def freeze():
    checks={}
    for role in ROLES:
        files=[RAW/role/arm/"result.json" for arm in ("original-a","original-b","lateral-022")]
        a,b,c=[read(p) for p in files]
        assert a["snapshot_sha256"]==b["snapshot_sha256"]==c["snapshot_sha256"]
        assert all(c["commands"][k]["steady"]<min(x["commands"][k]["steady"] for x in [a,b]) and
                   max(x["commands"][k]["steady"] for x in [a,b])<.08 for k in NAMES[1:])
        checks[role]=[digest(p) for p in files]
    with (OUT/"lateral-probe.csv").open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==32 and all(int(r['changed'])==int(r['n']) and 0<float(r["max_change"])<float("inf") for r in rows)
    assert not LATERAL.exists()
    dump(LATERAL,dict(earlier_protocol_sha256=digest(CFG),same_state_checks=checks,proposal_sha256=digest(EXP/"lateral-protocol.md"),
        probe_sha256=digest(OUT/"lateral-probe.csv"),input_source_sha256=digest(OUT/"input-origin.json"),
        arms={"lateral-028":{"absolute_y_input":.28}},criteria=read(CFG)["criteria"],learning_updates=0,hardware_io=False))
    p=ROOT/"project.json";project=read(p)
    project["goal_execution"][KEY].update(status="lateral-simulation",lateral_protocol=LATERAL.relative_to(ROOT).as_posix(),lateral_protocol_sha256=digest(LATERAL))
    project["staged_training_request"].update(current_protocol=LATERAL.relative_to(ROOT).as_posix(),simulation_running=True)
    dump(p,project)
    print("FROZEN",digest(LATERAL))

def run():
    import run_walk_speed_tracking as native
    import score_walk_speed_tracking as scoring
    import torch
    cfg=read(LATERAL);plan,ledger=sources()
    assert cfg["earlier_protocol_sha256"]==digest(CFG)
    assert digest(LATERAL)==read(ROOT/"project.json")["goal_execution"][KEY]["lateral_protocol_sha256"]
    assert cfg["arms"]=={"lateral-028":{"absolute_y_input":.28}}
    with torch.inference_mode(),native.setup(plan) as (env,actors):
        for role in ROLES:
            arm="lateral-028";folder=RAW/role/arm
            if not (folder/"receipt.json").exists():native.trial(env,actors,plan,ledger,cfg,role,arm)
            scoring.audit(plan,ledger,role,arm)
if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not LATERAL.exists():freeze()
        run()
