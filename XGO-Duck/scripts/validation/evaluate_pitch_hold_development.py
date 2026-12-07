"""Evaluate one predictive pitch correction on the archived 896-world development release."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import warp as wp
import mjlab.tasks  # Load registered environments before the robot constants import.
from getup_pitch_rate_hold import PitchRateHold
from record_loaded_contact_points import read_points
import test_getup_first_supported_handoff as source

route=source.route
KEY="getup_pitch_hold_development";STAGE=KEY.replace("_","-")
PLAN=route.ROOT/"configs/experiments"/(KEY+".json")
REPORT=route.ROOT/"records/reports"/STAGE
ROLES=(source.ROLES[0],"first-support-a","first-support-b","predictive-pitch")
LABELS=dict(source.LABELS,**dict(zip(ROLES,("现用路线","首拍接管原控制第一遍","首拍接管原控制第二遍","预测俯仰转速修正"))))


class ContactHistory:
    def __init__(self,env):
        self.env=env;self.ids=[];self.last_points={};self.buffer=None;self.meter=None
    def start(self,worlds,policies,meter):
        self.ids=list(worlds);self.policies=policies;self.meter=meter;self.sample=0;self.last_points={}
        self.index=torch.tensor(self.ids,device=self.env.device)
        self.selected=torch.zeros(meter.worlds,dtype=torch.bool,device=self.env.device)
        self.selected[self.index]=True
        if self.buffer is None:self.buffer=wp.zeros((meter.capacity,5),dtype=float,device=meter.device)
    def capture(self):
        if self.meter is None:return
        meter=self.meter
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.env.device)),sync_enter=True,sync_exit=True):
            meter.capture()
            q=self.env.sim.data.qpos[self.index]
            normal=wp.to_torch(meter.normal)[self.index,1:4]/meter.weight
            state=torch.cat((q[:,2:7],normal),dim=1).cpu().numpy()
            self.sample+=1
            if self.sample%5==0:
                d=meter.sim.wp_data;c=d.contact
                wp.launch(read_points,dim=meter.capacity,inputs=[meter.sim.wp_model.opt.cone,meter.floor,d.nacon,c.geom,c.worldid,
                    meter.kinds,c.pos,c.frame,c.friction,c.dim,c.efc_address,d.efc.force,d.njmax,self.buffer],device=meter.device)
                val=wp.to_torch(self.buffer);ids=wp.to_torch(c.worldid).reshape(-1)[:len(val)]
                mask=(val[:,0]>0)&self.selected[ids.clamp(0,meter.worlds-1).long()]
                pts=val[mask].cpu().numpy().copy();pts[:,4]/=meter.weight;world=ids[mask].cpu().numpy()
                self.last_points={w:pts[world==w] for w in self.ids}
                for n,w in enumerate(self.ids):
                    group=self.last_points[w]
                    sums=[group[group[:,0]==foot,4].sum() for foot in (2,3)]
                    np.testing.assert_allclose(sums,state[n,-2:],rtol=5e-6,atol=5e-6)
        for w,row in zip(self.ids,state):
            height,qw,qx,qy,qz,*loads=row
            tilt=np.degrees(np.arccos(np.clip(1-2*(qx*qx+qy*qy),-1,1)))
            self.policies[w].observe(0,np.array(loads),height,tilt)


def collect(env,cfg,actors,folder,observer,watch,ledger):
    base_collect=route.collect;meter_state=ContactHistory(env)
    model=source.geometry.Scene(source.geometry.configured(cfg).scene,device="cpu").compile()
    crit=cfg["environment"]["criteria"]
    config=dict(model=model,names=cfg["walking"]["joint_names"],limits=np.asarray(cfg["environment"]["joint_limits"]),
        control_dt=crit["step_dt"],angular_limit=crit["angular_speed_max_rad_s"],
        hold_first_state=550-round(crit["hold_seconds"]/crit["step_dt"])+1)
    changes={};warnings=[];native=env.sim.step
    def measured(*args,**kwargs):
        value=native(*args,**kwargs);meter_state.capture();return value
    def with_candidate(*args,**kwargs):
        original=route.PlantedShift
        class Hold(original):
            def __call__(self,env,k,action,last,meter):
                result=super().__call__(env,k,action,last,meter)
                role=self.folder.parent.name
                if role==ROLES[0] or k<source.LATE or k>550:
                    meter_state.meter=None
                    return result
                if k==source.LATE:
                    self.pitch={w:PitchRateHold(config) for w in self.selected_paths}
                    meter_state.start(self.selected_paths,self.pitch,meter)
                    return result
                if result is None:return result
                worlds,values=result
                commands=values.clone()
                for row,w in enumerate(worlds):
                    w=int(w)
                    if w not in self.pitch or int(action.mode[w])!=0:continue
                    if w not in meter_state.last_points:raise ValueError("Missing completed physical packet")
                    pos=env.sim.data.qpos[w].cpu().numpy().copy();vel=env.sim.data.qvel[w].cpu().numpy().copy()
                    orig=(values[row]+self.home).cpu().numpy().copy();cmd=orig.copy()
                    event=self.pitch[w].adjust(k,pos,vel,last[w].cpu().numpy(),cmd,meter_state.last_points[w],w in self.transfer)
                    if event is None:continue
                    warnings.append(dict(role=role,world=w,control=k,joint=int(event[0]),predicted_pitch=event[1],
                                   torque_Nm=event[2],feasible_shift_m=event[3],peak_target_delta_rad=abs(event[4])))
                    if role==ROLES[-1]:
                        changes[(role,w,k)]=cmd.tolist()
                        commands[row]=torch.as_tensor(cmd,device=env.device)-self.home
                return worlds,commands
        with patch.object(route,"PlantedShift",Hold),patch.object(env.sim,"step",measured):
            return base_collect(*args,**kwargs)
    with patch.object(source,"ROLES",ROLES),patch.object(route,"collect",with_candidate):
        source.collect(env,cfg,actors,folder,observer,watch,ledger)
    receipts=route.read(folder/"supported-receipts.json",ledger["support_receipts_sha256"])
    patched=set()
    for r in receipts:
        key=(r["role"],r["world"],r["control"])
        if key in changes:
            r["uncorrected_target_rad"]=r["target_rad"];r["target_rad"]=changes[key];patched.add(key)
    assert patched==set(changes)
    route.write(folder/"supported-receipts.json",receipts);ledger["support_receipts_sha256"]=route.sha(folder/"supported-receipts.json")
    route.write(folder/"pitch-warnings.json",warnings);ledger["pitch_warnings_sha256"]=route.sha(folder/"pitch-warnings.json")


def main():
    if not PLAN.exists():
        proj=route.read(route.PROJECT);node=proj["goal_execution"][source.KEY]
        cfg=route.read(route.ROOT/node["protocol"],node["protocol_sha256"])
        # Both comparator runs reproduce the qualified first-support controller. The incumbent is scored separately.
        cfg["upright_transfer"]["consecutive"]=1;cfg["upright_transfer"]["candidate_consecutive"]=1
        for key,field in (("getup_weight_comparison","model_by_role"),("cross_comparison","roll_by_role")):
            slots=cfg[key][field];slots.update(dict.fromkeys(ROLES,slots[ROLES[0]]))
        cfg.update(stage=STAGE,record="records/evaluations/"+STAGE)
        cfg["environment"]["run_id"]=STAGE;cfg["standing_pair"]["roles"]=list(ROLES)
        cfg["support_path"].update(prior_controller_repeats=list(ROLES[1:3]),secondary_fork=source.LATE,
            only_change="apply bounded vertical-load pitch-rate correction before predicted hold-window overspeed")
        for script in ("evaluate_pitch_hold_development.py","getup_pitch_rate_hold.py","getup_braking_moment.py"):
            p=Path(__file__).with_name(script);cfg["references"][route.rel(p)]=route.sha(p)
        REPORT.mkdir(parents=True,exist_ok=True);route.write(PLAN,cfg)
        proj["goal_execution"][KEY]=dict(status="sample-ready",protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        proj["staged_training_request"].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,proj)
    with patch.multiple(source.base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        source.base.main()


if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX);main()
