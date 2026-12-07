"""Run the frozen sensor-planned route on the reserved seed only after both full development passes."""
import fcntl
from pathlib import Path
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch
import torch
import confirm_neck_contact_full_route as check
import run_measured_rise_full_route as develop
from getup_live_measured_shift import LiveMeasuredShift

KEY="measured_rise_independent"
STAGE=KEY.replace("_","-")
PLAN=develop.dev.ROOT/"configs/experiments"/(KEY+".json")
REPORT=develop.dev.ROOT/"records/reports"/STAGE

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        node=develop.dev.read(develop.dev.PROJECT)["goal_execution"][develop.KEY]
        decision=develop.dev.read(develop.dev.ROOT/node["decision"],node["decision_sha256"])
        assert decision["both_passed"] and len(decision["roles"])==2
        assert all(r["controls"]==2125 for r in decision["roles"].values())
        def collect(env,plan,actors,folder,observer,watch,ledger):
            with patch.object(develop.dev,"PlantedShift",partial(LiveMeasuredShift,observer=observer)):
                develop.neck_collect(env,plan,actors,folder,observer,watch,ledger)
        base=SimpleNamespace(KEY=develop.KEY,PLAN=develop.PLAN,collect=collect)
        with patch.multiple(check,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,full=base):
            check.main()
