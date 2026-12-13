"""Confirm the development-qualified neck handoff once on a separate release.
Importing this module does not generate a release. Freeze requires two full passes.
"""
from pathlib import Path
from functools import partial
from unittest.mock import patch
import fcntl
import numpy as np
import torch
import confirm_getup_guidance_full_route as trial
import run_online_standing_transfer as live
dev=live.dev
seed=trial.SEED
role=trial.ROLE
KEY="standing_transfer_independent"
STAGE=KEY.replace("_","-")
PLAN=dev.ROOT/"configs/experiments"/(KEY+".json")
REPORT=dev.ROOT/"records/reports"/STAGE

def measured(env,plan,actors,folder,observer,watch,ledger):
    # The existing live planner's development entry is restricted to 1257.
    # Use its unchanged planner, support sensing, standing controller and roll policy here.
    low=live.origin.online.previous.live
    assert plan["environment"]["seed"]==plan["composition"]["seed"]==seed==2247
    assert plan["standing_pair"]["roles"]==[role]
    with patch.object(dev,"PlantedShift",partial(low.LiveMeasuredShift,observer=observer)):
        low.neck_collect(env,plan,actors,folder,observer,watch,ledger)
    sub=folder/role/"pivot-journal"
    branch=ledger["branches"][role]
    for name in ("measured-entry.npz","measured-selection.json","measured-targets.npz"):
        branch[name]=dev.sha(sub/name)
    with np.load(sub/"measured-targets.npz") as z:
        k,w,t=z["control"],z["world"],z["target"]
    if len(k):
        with np.load(folder/role/"pre-roll-standing.npz") as z:
            np.testing.assert_allclose(z["actual_target"][k-100,w],t,rtol=0,atol=2e-5)
    branch["measured_target_count"]=len(k)

def collect(env,plan,actors,folder,observer,watch,ledger):
    assert not ledger.get("learning_updates",0)
    ledger['reserved_seed_used']=True
    with patch.object(live.origin.online.previous.live,"collect",measured):
        live.collect(env,plan,actors,folder,observer,watch,ledger)

def main():
    project=dev.read(dev.PROJECT);src=project["goal_execution"][live.KEY]
    assert src["both_repeats_passed"] and dev.read(dev.ROOT/src["decision"],src["decision_sha256"])["both_passed"]
    assert KEY not in project["goal_execution"] and not PLAN.exists()
    with patch.multiple(dev,KEY=live.KEY,ROLES=(role,)),patch.multiple(trial,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT):
        # The freeze function reads the original roles to identify selected actors.
        with patch.object(dev,"ROLES",("selected-first","selected-repeat")):
            trial.freeze()
        plan=dev.read(PLAN)
        independent=trial.independent
        with (patch.multiple(independent,KEY=KEY,STAGE=STAGE,SEED=seed,PLAN=PLAN,REPORT=REPORT),
              patch.multiple(dev.parent,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,config=dev.release.base.configured,RecordedObserver=dev.matched.forward.RetryObserver),
              patch.multiple(dev.driver,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT/"formal-observer",ROLES=(role,),collect=collect),
              patch.multiple(dev.cross,ROLES=(role,),ROLL_BY_ROLE=plan["cross_comparison"]["roll_by_role"]),
              patch.multiple(dev.matched,ROLES=(role,),MODEL_SLOTS=plan["getup_weight_comparison"]["model_by_role"],LABELS={"shared":"共同释放",role:"独立路线验收"}),
              patch.object(dev.release.comparison.feedback,"components",dev.driver.isolated_components)):
            independent.zero()
            fields=dev.ROOT/plan["friction_development"]["startup_fields"]
            proof=dev.read(fields.with_name("friction.json"))
            assert proof["hash"]==dev.sha(fields) and proof["readback_entries"]==1792 and proof["seed"]==seed
            dev.driver.sample()
            trial.score()

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
