"""Exercise the established first-qualified-sample handoff inside the online, full development route."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import mjlab.tasks
import run_measured_rise_full_route as live

dev=live.dev
KEY="live_first_support_full_route"
STAGE=KEY.replace("_","-")
PLAN=dev.ROOT/"configs/experiments"/(KEY+".json")
REPORT=dev.ROOT/"records/reports"/STAGE


class LoggedFirstSupport(live.LiveMeasuredShift):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.handoffs={}

    def __call__(self,env,k,action,previous,meter):
        result=super().__call__(env,k,action,previous,meter)
        for w,rise in self.rises.items():
            if rise.replay.entry is not None and w not in self.handoffs:
                self.handoffs[w]=dict(world=w,control=k,path_entry=rise.replay.entry,
                                      consecutive=rise.replay.count,observed_speed=float(np.linalg.norm(action.actor_input[w,:3].cpu().numpy())))
        return result

    def save(self):
        super().save()
        dev.write(self.folder/"live-standing-handoffs.json",list(self.handoffs.values()))


def freeze():
    project=dev.read(dev.PROJECT)
    nodes=project["goal_execution"]
    node=nodes[live.KEY]
    cfg=dev.read(dev.ROOT/node["protocol"],node["protocol_sha256"])
    assert cfg["environment"]["seed"]==1257 and cfg["independent_seed_reserved"]==2247
    assert cfg["upright_transfer"]["consecutive"]==2
    cfg["upright_transfer"]["consecutive"]=1
    cfg["live_getup"]["treatment"]="Start the 25-control standing blend on the first qualified measured support sample."
    cfg.update(stage=STAGE,record="records/evaluations/"+STAGE)
    cfg["environment"]["run_id"]=STAGE
    for p in (Path(__file__).resolve(),dev.ROOT/nodes["getup_first_pitch_packet"]["report"]):
        cfg["references"][dev.rel(p)]=dev.sha(p)
    REPORT.mkdir(exist_ok=True,parents=True)
    dev.write(PLAN,cfg)
    nodes[KEY]=dict(status="sample-ready",run_id=STAGE,development_seed=1257,independent_seed_reserved=2247,
                    protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN),worlds=896)
    project["staged_training_request"].update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True)
    dev.write(dev.PROJECT,project)


def collect(env,cfg,actors,folder,observer,watch,ledger):
    with patch.object(live,"LiveMeasuredShift",LoggedFirstSupport):
        live.collect(env,cfg,actors,folder,observer,watch,ledger)
    for role,branch in ledger["branches"].items():
        receipt=folder/role/"pivot-journal/live-standing-handoffs.json"
        branch["handoff_sha256"]=dev.sha(receipt)


if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not PLAN.exists():freeze()
        with patch.multiple(live.neck,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,collect=collect):
            live.neck.main()
