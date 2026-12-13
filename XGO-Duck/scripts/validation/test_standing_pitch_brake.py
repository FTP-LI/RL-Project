"""Evaluate a mirrored ankle correction when the body pitches forward during stand handoff."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import test_standing_transfer_repeatability as previous

route=previous.route
KEY="standing_pitch_brake"
STAGE=KEY.replace("_","-")
PLAN=route.ROOT/"configs/experiments"/(KEY+".json")
REPORT=route.ROOT/"records/reports"/STAGE
ROLES=(*previous.s.ROLES,"pitch-brake")
LABELS={"shared":"共同跌倒与释放",ROLES[0]:"延后颈部回升首遍",ROLES[1]:"延后颈部回升复遍",ROLES[2]:"双踝俯仰修正"}
Parent=previous.NeckRelease
restore=previous.s.put

def put_all(controller,payload):
    restore(controller,payload)
    for obj in controller.rises.values():obj.__class__=Parent

class PitchBrake(Parent):
    """The two ankle axes have opposite signs. Counter forward pitch only with both feet loaded."""
    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        sent=super().step(elapsed,qpos,qvel,sensed,previous,feet,head)
        k=175+elapsed
        entry=self.replay.entry
        if entry is None or not 24<=k-entry<40 or head or min(feet)<.10:
            return sent
        w,x,y,z=map(float,qpos[3:7])
        forward=2*(w*y-x*z)
        rate=float(qvel[4])
        if forward<=0 or rate<=.30:return sent
        ids=[self.config["names"].index(side+"_ankle") for side in ("left","right")]
        old=sent[ids].copy()
        delta=min(.04,rate*.02)
        goal=np.clip(old+np.array([delta,-delta]),*self.config["limits"][ids].T)
        sent[ids]=previous[ids]+np.clip(goal-previous[ids],-.04,.04)
        self.events.append(dict(control=k,entry=False,knees=False,skip=0,hip_rad=0.,pitch_sin=forward,
            rate=rate,original=old.tolist(),delivered=sent[ids].tolist(),feet=list(map(float,feet)),
            prior=previous[ids].tolist(),head=bool(head)))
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
        cfg["entry_capture"].update(roles=ROLES,study="Delayed neck in all arms. Apply mirrored ankle pitch correction only on dual support, positive pitch and body pitch rate >0.30 rad/s at relative ticks 24:40.")
        cfg["standing_pair"]["roles"]=list(ROLES)
        for k,f in [("getup_weight_comparison","model_by_role"),("cross_comparison","roll_by_role")]:
            slots=cfg[k][f]
            cfg[k][f]=dict.fromkeys(ROLES,slots[ROLES[0]])
        for path in [Path(__file__).resolve(),previous.REPORT/"comparison.json",route.ROOT/"records/reports/rise-stance-handoff/sample.npz",route.ROOT/"records/experiments/standing-pitch-brake/protocol.md"]:
            cfg["references"][route.rel(path)]=route.sha(path)
        REPORT.mkdir(parents=True,exist_ok=True)
        route.write(PLAN,cfg)
        p["goal_execution"][KEY]=dict(status="sample-ready",run_id=STAGE,protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN))
        p["staged_training_request"].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,p)
    with patch.object(previous.s,"put",put_all),patch.multiple(previous,KEY=KEY,STAGE=STAGE,PLAN=PLAN,
        REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,NeckRelease=PitchBrake):
        previous.main()

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
