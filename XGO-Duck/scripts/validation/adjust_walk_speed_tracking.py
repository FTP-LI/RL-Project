"""Check one smaller common forward plateau after a measured yaw regression."""
import fcntl
from pathlib import Path
from analyze_walk_speed_tracking import CFG,ROOT,EXP,RAW,OUT,ROLES,dump,digest,read,sources
from extend_walk_speed_tracking import KEY
PLAN=CFG.with_name("walk_speed_forward.json")
def freeze():
    cases=[]
    for a in ("original-a","original-b","forward-014"):
        src=RAW/ROLES[1]/a/"result.json"
        result=read(src)["commands"]["forward"]["original_command_score"]
        episode,=[x for x in result["episode_scores"] if x["world"]==801]
        cases.append(dict(arm=a,result_sha256=digest(src),**episode))
    assert all(v["success"] for v in cases[:2]) and cases[2]["failed_checks"]==["yaw_error"]
    assert cases[2]["yaw_error"]>.20
    dump(PLAN,dict(earlier_protocol_sha256=digest(CFG),proposal_sha256=digest(EXP/"forward-protocol.md"),basis=cases,
        arms={"forward-0135":{"internal_input_m_s":.135}},criteria=read(CFG)["criteria"],hardware_io=False,learning_updates=0))
    p=ROOT/"project.json";project=read(p)
    project["goal_execution"][KEY].update(status="forward-yaw-simulation",forward_protocol=PLAN.relative_to(ROOT).as_posix(),forward_protocol_sha256=digest(PLAN))
    project["staged_training_request"].update(current_protocol=PLAN.relative_to(ROOT).as_posix(),simulation_running=True)
    dump(p,project)
    print("FROZEN",digest(PLAN))
def run():
    import run_walk_speed_tracking as native
    import score_walk_speed_tracking as scoring
    import torch
    cfg=read(PLAN);plan,ledger=sources()
    assert cfg["earlier_protocol_sha256"]==digest(CFG)
    assert digest(PLAN)==read(ROOT/"project.json")["goal_execution"][KEY]["forward_protocol_sha256"]
    assert cfg["arms"]=={"forward-0135":{"internal_input_m_s":.135}}
    with torch.inference_mode(),native.setup(plan) as (env,actors):
        for role in reversed(ROLES):
            arm="forward-0135";folder=RAW/role/arm
            if not (folder/"receipt.json").exists():native.trial(env,actors,plan,ledger,cfg,role,arm)
            scoring.audit(plan,ledger,role,arm)
if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not PLAN.exists():freeze()
        run()
