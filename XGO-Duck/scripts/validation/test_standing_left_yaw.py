"""Check left hip yaw tracking at the second body yaw excursion."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import test_standing_transfer_repeatability as previous

route=previous.route
KEY="standing_left_yaw"
STAGE=KEY.replace("_","-")
PLAN=route.ROOT/"configs/experiments"/(KEY+".json")
REPORT=route.ROOT/"records/reports"/STAGE
ROLES=(*previous.s.ROLES,"left-yaw")
LABELS={"shared":"共同跌倒与释放",ROLES[0]:"延后颈部回升首遍",ROLES[1]:"延后颈部回升复遍",ROLES[2]:"左髋偏航目标调整"}
Parent=previous.NeckRelease
restore=previous.s.put

def put_all(controller,payload):
    restore(controller,payload)
    for obj in controller.rises.values():obj.__class__=Parent

class LeftYaw(Parent):
    """Test one hip axis only. A body turn may occur before the right foot loses contact."""
    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        sent=super().step(elapsed,qpos,qvel,sensed,previous,feet,head)
        k=175+elapsed
        entry=self.replay.entry
        if entry is None or not 25<=k-entry<=35 or head or min(feet)<.10:
            return sent
        idx=self.config["names"].index("left_hip_yaw")
        angle=float(qpos[self.config["addr"][idx]])
        rate=float(qvel[5])
        if rate>=-1 or angle<=.14:return sent
        old=float(sent[idx])
        # Keep the original servo slew cap even if the proposed change is clipped away.
        goal=np.clip(old-.02,*self.config["limits"][idx])
        sent[idx]=previous[idx]+np.clip(goal-previous[idx],-.04,.04)
        self.events.append(dict(control=k,entry=False,knees=False,skip=0,hip_rad=0.,
            rate=rate,angle=angle,original=old,delivered=float(sent[idx]),feet=list(map(float,feet)),
            prior=float(previous[idx]),head=bool(head)))
        return sent

def main():
    p=route.read(route.PROJECT)
    if not PLAN.exists():
        last=p["goal_execution"][previous.KEY]
        assert last["status"]=="reviewed" and not p["staged_training_request"]["simulation_running"]
        cfg=route.read(previous.PLAN,last["protocol_sha256"])
        assert cfg["environment"]["seed"]==1257 and cfg["independent_seed_reserved"]==2247
        assert cfg["standing_pair"]["roles"][:2]==list(ROLES[:2])
        cfg.update(stage=STAGE,record="records/evaluations/"+STAGE)
        cfg["environment"]["run_id"]=STAGE
        cfg["entry_capture"].update(roles=ROLES,study="Keep delayed neck in all arms. For relative ticks 25..35, dual loads >=.10 BW, no head, yaw rate < -1, left hip yaw >.14, reduce left hip yaw target by .02 rad.")
        cfg["standing_pair"]["roles"]=list(ROLES)
        for k,f in [("getup_weight_comparison","model_by_role"),("cross_comparison","roll_by_role")]:
            slots=cfg[k][f]
            cfg[k][f]=dict.fromkeys(ROLES,slots[ROLES[0]])
        for path in [Path(__file__).resolve(),previous.REPORT/"comparison.json",route.ROOT/"records/reports/rise-stance-handoff/sample.npz",route.ROOT/"records/experiments/standing-left-yaw/protocol.md"]:
            cfg["references"][route.rel(path)]=route.sha(path)
        REPORT.mkdir(parents=True,exist_ok=True)
        route.write(PLAN,cfg)
        p["goal_execution"][KEY]=dict(status="sample-ready",run_id=STAGE,protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN))
        p["staged_training_request"].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,p)
    with patch.object(previous.s,"put",put_all),patch.multiple(previous,KEY=KEY,STAGE=STAGE,PLAN=PLAN,
        REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,NeckRelease=LeftYaw):
        previous.main()

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
