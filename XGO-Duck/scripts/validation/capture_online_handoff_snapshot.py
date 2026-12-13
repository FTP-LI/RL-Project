"""Checkpoint the live, measured controller and motor state before standing transfer."""
from pathlib import Path
import copy,fcntl
from functools import partial
from unittest.mock import patch
import torch
import numpy as np
import run_online_second_dwell_route as current
import test_roll_entry_knee_pulse as base
from getup_disk_fork import save_fork,load_fork
from getup_release_fork_state import signature,digest
from local_getup_scale import gpu_sample

route=current.dev
KEY="online_handoff_snapshot"
STAGE=KEY.replace("_","-")
PLAN=route.ROOT/"configs/experiments"/(KEY+".json")
REPORT=route.ROOT/"records/reports"/STAGE
ROLES=tuple(route.ROLES)
FORK=330
END=600
LOCAL=Path.home()/"XGO-Duck"/STAGE
FIELDS=("paths","stopped","stand_history","entries","handoffs")
def extra(ctl):
    d={key:copy.deepcopy(getattr(ctl,key)) for key in FIELDS}
    d["rises"]={}
    for w,r in ctl.rises.items():
        a=r.replay
        d["rises"][w]=dict(path=r.path,preload=r.preload,advance=r.advance,gap=r.gap,events=r.events,
            integral=a.integral,history=a.history,count=a.count,entry=a.entry,reference=a.law.reference)
    return copy.deepcopy(d)

def put(ctl,payload):
    d=copy.deepcopy(payload)
    for name in FIELDS:setattr(ctl,name,d[name])
    ctl.rises={}
    for w,f in d["rises"].items():
        data=np.zeros((len(f["path"]),ctl.model.nq))
        data[:,ctl.addr]=f["path"]
        r=current.Rise(ctl.config,data,np.zeros(14,dtype=np.float32))
        for name in ("path","preload","advance","events","gap"):setattr(r,name,f[name])
        for name in ("integral","history","count","entry"):setattr(r.replay,name,f[name])
        r.replay.law.reference=f["reference"]
        ctl.rises[w]=r
    assert digest(signature(extra(ctl)))==digest(signature(payload))

def collect(env,cfg,actors,folder,observer,watch,ledger):
    roles=iter(ROLES);proofs={}
    term=env.action_manager.get_term("joint_pos")
    state=LOCAL/"physical.pt.gz";memory=LOCAL/"paths.pt"
    receipt=folder/"handoff.json"
    class Pivot(current.Record):
        def __call__(self,env,k,action,previous,meter):
            # Before restoration the repeat has no independent path solver. Its prefix is excluded.
            if self.folder.parent.name!=ROLES[0] and k<FORK:return None
            return super().__call__(env,k,action,previous,meter)
    class Entry(route.release.recorder.Composition):
        def action(self,k,sensed,previous):
            if k==100:self.role=next(roles)
            if k==FORK:
                gpu=gpu_sample()
                limit=cfg["composition"]["observer"]["gpu_memory_fraction_limit"]
                cap=int((gpu["total_mib"]*limit-gpu["used_mib"])*1024**2)
                fork=base.StandingFork(env,self,actors["getup"],cap)
                if self.role==ROLES[0]:
                    assert not state.exists() and not memory.exists()
                    payload=extra(self.pivot)
                    assert payload["rises"] and all(v["entry"] is None for v in payload["rises"].values())
                    torch.save(payload,memory)
                    obj=dict(control=FORK,proof=fork.restore(),sha256=save_fork(fork,state),
                        paths_sha256=route.sha(memory),memory=digest(signature(payload)),worlds=sorted(map(int,payload["rises"])))
                    route.write(receipt,obj)
                obj=route.read(receipt)
                assert obj["paths_sha256"]==route.sha(memory)
                payload=torch.load(memory,weights_only=False,map_location=env.device)
                assert digest(signature(payload))==obj["memory"]
                put(self.pivot,payload)
                proof=load_fork(fork,state,obj["sha256"])
                assert proof==obj["proof"] and proof["physical"]["counters"]==[FORK,5*FORK]
                proofs[self.role]=dict(physical=proof,planner=obj["memory"])
                sensed.copy_(env.obs_buf["actor"]);previous.copy_(term.previous_target)
                print("RESTORED_HANDOFF",self.role,obj["worlds"],proof["physical"]["state_sha256"],flush=True)
            return super().action(k,sensed,previous)
    pool=current.support.ProcessPoolExecutor
    def workers(max_workers,mp_context):
        return pool(max_workers=min(8,max(1,2*max_workers)),mp_context=mp_context)
    with patch.object(current.support,"ProcessPoolExecutor",workers),patch.object(current.support,"MeasuredRise",current.Rise),patch.object(route.release.recorder,"Composition",Entry),patch.object(route,"PlantedShift",partial(Pivot,observer=observer)),patch.object(route,"ROLES",ROLES):
        route.collect(env,cfg,actors,folder,observer,watch,ledger)
    assert len(proofs)==2 and proofs[ROLES[0]]==proofs[ROLES[1]]
    ledger.update(early_restore=proofs,handoff_sha256=route.sha(receipt))
    for role,b in ledger["branches"].items():
        p=folder/role/"pivot-journal"
        for f in ("dwell-events.json","live-standing-handoffs.json","measured-targets.npz"):
            b[f]=route.sha(p/f)
        with np.load(p/"measured-targets.npz") as z:
            controls,worlds,goal=z["control"],z["world"],z["target"]
        with np.load(p.parent/"pre-roll-standing.npz") as z:
            np.testing.assert_allclose(z["actual_target"][controls-100,worlds],goal,atol=2e-5,rtol=0)
    print("MATCHED_HANDOFF_RECEIPTS",flush=True)

def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    if not PLAN.exists():
        p=route.read(route.PROJECT)
        node=p["goal_execution"][current.KEY]
        assert not node["both_repeats_passed"] and not p["staged_training_request"]["simulation_running"]
        cfg=route.read(current.PLAN,node["protocol_sha256"])
        assert tuple(cfg["standing_pair"]["roles"])==ROLES and cfg["environment"]["seed"]==1257
        cap=100+len(ROLES)*(END-100)
        cfg["composition"]["maximum_controls"]=END
        cfg["environment"]["run_id"]=STAGE
        cfg.update(stage=STAGE,record="records/evaluations/"+STAGE,maximum_unique_controls=cap,
            maximum_physics_substeps=cap*5,maximum_control_transitions=896*cap,
            entry_capture=dict(control=FORK,roles=ROLES,study="repeatability only",score_from=FORK+1))
        cfg["solver_comparison"]["maximum_solver_launches"]=500+len(ROLES)*route.matched.solve_count(END)
        for f in (Path(__file__).resolve(),Path(__file__).with_name("getup_disk_fork.py")):
            cfg["references"][route.rel(f)]=route.sha(f)
        REPORT.mkdir(parents=True,exist_ok=True)
        route.write(PLAN,cfg)
        p["goal_execution"][KEY]=dict(status="sample-ready",run_id=STAGE,protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN))
        p["staged_training_request"].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,p)
    with patch.multiple(base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=route.reference.LABELS,collect=collect):
        base.main()

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
