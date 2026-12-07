"""At the shared roll-start snapshot change only the first projected-gravity observation."""
import fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import test_roll_neck_pulse_timing as prior
from nominal_skill_composition_controller import ROLLING

dev,runner=prior.dev,prior.runner
KEY="roll_entry_gravity_comparison"
STAGE=KEY.replace("_","-")
PLAN=dev.ROOT/"configs/experiments"/(KEY+".json")
REPORT=dev.ROOT/"records/reports"/STAGE
ROLES=(*dev.ROLES,"three-sample-gravity")
LABELS=dict(dev.reference.LABELS,**{ROLES[-1]:"滚翻首拍三次重力观测均值"})

def collect(env,cfg,actors,folder,observer,watch,ledger):
    term=env.action_manager.get_term("joint_pos")
    idx=cfg["walking"]["joint_names"].index("neck_pitch")
    limit=cfg["environment"]["joint_limits"][idx]
    rule=cfg["neck_test"]
    entries=iter(ROLES);snap=None;proofs={};past=[];evidence={}
    class Filtered(dev.release.recorder.Composition):
        def action(self,k,sensed,previous):
            nonlocal snap
            if k==100:self.role=next(entries)
            if k in (598,599) and self.role==ROLES[0]:
                past.append(sensed[:,3:6].clone())
            if k!=600:return super().action(k,sensed,previous)
            if snap is None:
                gpu=prior.old.gpu_sample();fraction=cfg["composition"]["observer"]["gpu_memory_fraction_limit"]
                cap=int((gpu["total_mib"]*fraction-gpu["used_mib"])*1024**2)
                snap=runner.StandingFork(env,self,actors["getup"],cap)
            proof=snap.restore()
            assert proof["physical"]["counters"]==[600,3000] and all(p==proof for p in proofs.values())
            proofs[self.role]=proof;dev.write(folder/self.role/"roll-snapshot.json",proof)
            sensed.copy_(env.obs_buf["actor"]);previous.copy_(term.previous_target)
            native=sensed.clone();desired=native.clone()
            hist=torch.stack(past)
            valid=(torch.linalg.vector_norm(hist,dim=-1)>.85).all(dim=0)
            if self.role==ROLES[-1]:
                desired[valid,3:6]=(hist[:,valid].sum(0)+native[valid,3:6])/3
            row=super().action(k,desired,previous)
            active=torch.as_tensor(row.mode==ROLLING,device=env.device)
            evidence[self.role]=dict(history=hist.cpu().numpy(),observed=native[:,3:6].cpu().numpy(),
                gravity=row.actor_input[active.cpu().numpy(),3:6],worlds=torch.where(active)[0].cpu().numpy(),
                valid=valid.cpu().numpy())
            return row
        def apply(self,term,previous,k,action):
            super().apply(term,previous,k,action)
            if rule["first"]<=k<rule["stop"]:
                mask=torch.as_tensor(action.mode==ROLLING,device=env.device)
                target=(term._processed_actions[mask,idx]+rule["offset_rad"]).clamp(*limit)
                for field in ("requested_target","projected_destination","previous_target","_processed_actions"):
                    getattr(term,field)[mask,idx]=target
    with patch.object(dev.release.recorder,"Composition",Filtered),patch.object(dev,"ROLES",ROLES):
        dev.collect(env,cfg,actors,folder,observer,watch,ledger)
    assert tuple(proofs)==ROLES;ledger["roll_fork"]=proofs
    for role,data in evidence.items():
        w=data["worlds"];valid=data["valid"][w];expected=data["observed"][w].copy()
        if role==ROLES[-1]:
            expected[valid]=(data["history"][:,w[valid]].sum(0)+expected[valid])/3
        np.testing.assert_allclose(data["gravity"],expected,rtol=0,atol=2e-6)
        path=folder/role/"gravity-entry.npz";np.savez_compressed(path,**data)
        ledger["branches"][role]["gravity_entry_sha256"]=dev.sha(path)

def main():
    if not PLAN.exists():
        project=dev.read(dev.PROJECT);oldnode=project["goal_execution"][prior.old.KEY]
        cfg=dev.read(prior.old.PLAN,oldnode["protocol_sha256"])
        for key,field in (("getup_weight_comparison","model_by_role"),("cross_comparison","roll_by_role")):
            slots=cfg[key][field];slots[ROLES[-1]]=slots.pop(prior.old.ROLES[-1])
            assert len(set(slots[r] for r in ROLES))==1
        cfg["standing_pair"]["roles"]=list(ROLES);cfg["environment"]["run_id"]=STAGE
        cfg.update(stage=STAGE,record="records/evaluations/"+STAGE,gravity_entry=dict(control=600,
            history=[598,599],minimum_prior_norm=.85,weights=[1/3]*3))
        for p in [Path(__file__).resolve(),dev.ROOT/"records/reports/measured-rise-live-planning-route/gravity-screen.csv",
                dev.ROOT/"records/reports/measured-rise-live-planning-route/roll-input-replay.csv"]:
            cfg["references"][dev.rel(p)]=dev.sha(p)
        REPORT.mkdir(exist_ok=True);dev.write(PLAN,cfg)
        project["goal_execution"][KEY]=dict(status="sample-ready",protocol=dev.rel(PLAN),protocol_sha256=dev.sha(PLAN),run_id=STAGE)
        project["staged_training_request"].update(current_stage=STAGE,current_protocol=dev.rel(PLAN),current_protocol_frozen=True)
        dev.write(dev.PROJECT,project)
    with patch.multiple(runner,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        runner.main()

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
