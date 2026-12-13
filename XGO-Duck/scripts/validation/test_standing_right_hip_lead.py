"""Compare one right hip yaw tracking rule after the matched neck-release handoff."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import test_standing_transfer_repeatability as previous

route=previous.route
KEY="standing_right_hip_lead"
STAGE=KEY.replace("_","-")
PLAN=route.ROOT/"configs/experiments"/(KEY+".json")
REPORT=route.ROOT/"records/reports"/STAGE
ROLES=(*previous.s.ROLES,"hip-lead")
LABELS={"shared":"共同跌倒与释放",ROLES[0]:"延后颈部回升首遍",ROLES[1]:"延后颈部回升复遍",ROLES[2]:"右髋偏航目标领先量限制"}
Parent=previous.NeckRelease
restore=previous.s.put

def put_all(controller,payload):
    restore(controller,payload)
    for obj in controller.rises.values():obj.__class__=Parent

class LimitLead(Parent):
    """Preserve the existing neck rule in all arms, change only right hip yaw here."""
    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        sent=super().step(elapsed,qpos,qvel,sensed,previous,feet,head)
        k=elapsed+175
        if self.replay.entry is None or k-self.replay.entry<self.config["gate"]["blend_controls"]-1:
            return sent
        i=self.config["names"].index("right_hip_yaw")
        j=self.config["addr"][i]
        angle=qpos[j];speed=qvel[j-1];yaw=qvel[5]
        # Command k uses the pre-command state k. No look-ahead and no case ID filter.
        # Two original slew intervals limit excess positive lead, even when a hip lags.
        if not head and min(feet)>=.10 and yaw<-.30 and speed>0 and sent[i]>angle+.08:
            before=float(sent[i])
            capped=max(angle+.08,previous[i]-.04,self.config["limits"][i,0])
            if before-capped>1e-5:
                sent[i]=capped
                assert abs(sent[i]-previous[i])<=.040002
                self.events.append(dict(control=k,entry=False,knees=False,skip=0,hip_rad=0.,
                    original=before,delivered=float(sent[i]),measured=float(angle),hip_speed=float(speed),
                    yaw=float(yaw),feet=list(map(float,feet)),prior=float(previous[i]),head=bool(head)))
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
        cfg["entry_capture"].update(roles=ROLES,study="Delayed neck in all arms. After full handoff, limit positive right hip yaw lead to 0.08 rad during opposing body yaw; retain slew and joint limits.")
        cfg["standing_pair"]["roles"]=list(ROLES)
        for k,f in [("getup_weight_comparison","model_by_role"),("cross_comparison","roll_by_role")]:
            slots=cfg[k][f]
            cfg[k][f]=dict.fromkeys(ROLES,slots[ROLES[0]])
        for path in [Path(__file__).resolve(),previous.REPORT/"comparison.json",route.ROOT/"records/reports/standing-yaw-onset/durations.csv"]:
            cfg["references"][route.rel(path)]=route.sha(path)
        REPORT.mkdir(parents=True,exist_ok=True)
        route.write(PLAN,cfg)
        p["goal_execution"][KEY]=dict(status="sample-ready",run_id=STAGE,protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN))
        p["staged_training_request"].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,p)
    with patch.object(previous.s,"put",put_all),patch.multiple(previous,KEY=KEY,STAGE=STAGE,PLAN=PLAN,
        REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,NeckRelease=LimitLead):
        previous.main()

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
