"""Independent live releases, retaining the selected motor policy and roll guard."""
from pathlib import Path
from unittest.mock import patch
import fcntl
import numpy as np
import torch
import run_online_route_with_entry_receipts as online
import getup_live_measured_shift as support
from standing_yaw_damping import correction
from getup_measured_route_control import MeasuredRise

dev=online.dev
KEY="online_second_dwell_route"
STAGE=KEY.replace("_","-")
PLAN=dev.ROOT/"configs/experiments"/(KEY+".json")
REPORT=dev.ROOT/"records/reports"/STAGE

class Rise(MeasuredRise):
    def __init__(self,config,path,previous):
        super().__init__(dict(config,gate=dict(config["gate"],tilt_deg=19.)),path,previous)
        self.events=[]
        self.gap=[]
        self.knees=[config["names"].index(side+"_knee") for side in ("left","right")]
        self.hip=config["names"].index("right_hip_pitch")
    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        k=elapsed+175
        clock=k+self.advance
        cfg=self.config
        skip=0
        if 352<=clock<375:
            plateau=self.path[clock-180:200]
            if abs(plateau-plateau[-1]).max()<1e-7 and min(feet)>=.10 and abs(qvel[cfg["addr"]-1]).max()<=.10:
                skip=375-clock
                self.advance+=skip
        replace=len(self.gap)==3 and bool((np.diff(self.gap,axis=0)>.04).all(axis=0).any())
        if replace:self.replay.history[self.knees]=previous[self.knees]-cfg["stand"][self.knees]
        sent=super().step(elapsed,qpos,qvel,sensed,previous,feet,head)
        delta=0.
        entry=self.replay.entry
        if entry is not None:
            if not head and min(feet)>=.10:
                rate=(-sensed[5]*sensed[1]+sensed[4]*sensed[2])/max(1e-6,np.hypot(sensed[4],sensed[5]))
                old=sent[self.hip]
                dest=np.clip(old+correction(rate,.02),*cfg["limits"][self.hip])
                sent[self.hip]=previous[self.hip]+np.clip(dest-previous[self.hip],-.04,.04)
                delta=float(sent[self.hip]-old)
            if k-entry>=24:
                self.gap.append(abs((cfg["stand"]+self.replay.history-sent)[self.knees]))
                del self.gap[:-3]
        if skip or replace or delta or k==entry:
            self.events.append(dict(control=k,skip=skip,hip_rad=delta,knees=replace,entry=k==entry))
        return sent

class Record(online.previous.LoggedFirstSupport):
    def save(self):
        super().save()
        dev.write(self.folder/"dwell-events.json",{str(w):s.events for w,s in self.rises.items()})

def collect(env,plan,actors,folder,observer,watch,ledger):
    with patch.object(support,"MeasuredRise",Rise),patch.object(online.previous,"LoggedFirstSupport",Record):
        online.collect(env,plan,actors,folder,observer,watch,ledger)
    for role,branch in ledger["branches"].items():
        p=folder/role/"pivot-journal/dwell-events.json"
        branch["dwell_events_sha256"]=dev.sha(p)

def freeze():
    p=dev.read(dev.PROJECT)
    nodes=p["goal_execution"]
    old=nodes[online.KEY]
    cfg=dev.read(dev.ROOT/old["protocol"],old["protocol_sha256"])
    training=nodes["getup_second_dwell_training"]
    source=nodes["getup_second_dwell"]
    assert dev.read(dev.ROOT/source["gate"],source["gate_sha256"])["eligible"]
    assert not dev.read(dev.ROOT/training["decision"],training["decision_sha256"])["replace"]
    assert cfg["environment"]["seed"]==1257 and cfg["independent_seed_reserved"]==2247
    assert cfg["upright_transfer"]["tilt_deg"]==cfg["environment"]["criteria"]["tilt_max_deg"]==15.
    assert cfg["composition"]["foot_friction"]==.8 and cfg["neck_test"]["offset_rad"]==.02
    cfg.update(stage=STAGE,record="records/evaluations/"+STAGE)
    cfg["environment"]["run_id"]=STAGE
    cfg["live_getup"].update(standing_start_deg=19.,single_knee_history=True,second_wait=[352,375],hip_gain=.02,
                              treatment="Qualified support-based dwell and handoff with original deployed simulation weights.")
    for f in (Path(__file__).resolve(),Path(__file__).with_name("standing_yaw_damping.py"),dev.ROOT/training["decision"],dev.ROOT/source["gate"]):
        cfg["references"][dev.rel(f)]=dev.sha(f)
    REPORT.mkdir(parents=True,exist_ok=True)
    dev.write(PLAN,cfg)
    nodes[KEY]=dict(status="sample-ready",run_id=STAGE,protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN),development_seed=1257,independent_seed_reserved=2247)
    p["staged_training_request"].update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True)
    dev.write(dev.PROJECT,p)

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not PLAN.exists():freeze()
        with patch.multiple(online.previous.live.neck,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,collect=collect):
            online.previous.live.neck.main()
