"""Restore the same k330 controller, path memory and physics for three tests."""
from pathlib import Path
import fcntl, torch
from unittest.mock import patch
from functools import partial
import numpy as np
import capture_online_handoff_snapshot as s
from getup_disk_fork import load_fork
from getup_release_fork_state import signature,digest
from local_getup_scale import gpu_sample
route,base,current=s.route,s.base,s.current
KEY="standing_transfer_repeatability"
STAGE=KEY.replace("_","-")
PLAN=route.ROOT/"configs/experiments"/(KEY+".json")
REPORT=route.ROOT/"records/reports"/STAGE
ROLES=(*s.ROLES,"neck-release")
LABELS={**route.reference.LABELS,ROLES[-1]:"站立接手前延后颈部回升"}
FORK,END=s.FORK,s.END

class NeckRelease(current.Rise):
    """Avoid winding the neck target ahead of the measured angle before entry."""
    def step(self,elapsed,qpos,qvel,sensed,previous,feet,head):
        sent=super().step(elapsed,qpos,qvel,sensed,previous,feet,head)
        i=self.config["names"].index("neck_pitch")
        k=175+elapsed
        # Only postpone leaving the lower stop. The original slew and limits still apply.
        if self.replay.entry is None and k+self.advance>=375 and previous[i]<=self.config["limits"][i,0]+1e-5 and sent[i]>previous[i]+1e-5:
            if not hasattr(self,"first_lift"):self.first_lift=k
            if k-self.first_lift<8:
                self.events.append(dict(control=k,entry=False,knees=False,skip=0,hip_rad=0.,
                    proposed=float(sent[i]),held=float(previous[i]),angle=float(qpos[self.config["addr"][i]])))
                sent[i]=previous[i]
        return sent

def collect(env,cfg,actors,folder,observer,watch,ledger):
    roles=iter(ROLES);proofs={}
    term=env.action_manager.get_term("joint_pos")
    state=s.LOCAL/"physical.pt.gz";memory=s.LOCAL/"paths.pt"
    obj=route.read(route.ROOT/cfg["entry_capture"]["receipt"],cfg["entry_capture"]["sha256"])
    receipt=folder/"handoff.json"
    route.write(receipt,obj)
    class Pivot(current.Record):
        def __call__(self,env,k,action,previous,meter):
            # Ignore bootstrap steps before the one and only scored initial state.
            if k<FORK:return None
            return super().__call__(env,k,action,previous,meter)
    class Entry(route.release.recorder.Composition):
        def action(self,k,sensed,previous):
            if k==100:self.role=next(roles)
            if k==FORK:
                gpu=gpu_sample()
                limit=cfg["composition"]["observer"]["gpu_memory_fraction_limit"]
                cap=int((gpu["total_mib"]*limit-gpu["used_mib"])*1024**2)
                fork=base.StandingFork(env,self,actors["getup"],cap)
                assert obj["paths_sha256"]==route.sha(memory)
                payload=torch.load(memory,weights_only=False,map_location=env.device)
                assert digest(signature(payload))==obj["memory"]
                s.put(self.pivot,payload)
                if self.role==ROLES[-1]:
                    for r in self.pivot.rises.values():r.__class__=NeckRelease
                proof=load_fork(fork,state,obj["sha256"])
                assert proof==obj["proof"] and proof["physical"]["counters"]==[FORK,5*FORK]
                proofs[self.role]=dict(physical=proof,planner=obj["memory"])
                sensed.copy_(env.obs_buf["actor"]);previous.copy_(term.previous_target)
                print("RESTORED_HANDOFF",self.role,obj["worlds"],proof["physical"]["state_sha256"],flush=True)
            return super().action(k,sensed,previous)
    with patch.object(route.release.recorder,"Composition",Entry),patch.object(route,"PlantedShift",partial(Pivot,observer=observer)),patch.object(route,"ROLES",ROLES):
        route.collect(env,cfg,actors,folder,observer,watch,ledger)
    assert tuple(proofs)==ROLES and all(p==proofs[ROLES[0]] for p in proofs.values())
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
    if not PLAN.exists():
        p=route.read(route.PROJECT)
        node=p["goal_execution"][s.KEY]
        assert not p["staged_training_request"]["simulation_running"]
        cfg=route.read(s.PLAN,node["protocol_sha256"])
        src=route.ROOT/node["collection"];c=route.read(src,node["collection_sha256"])
        assert cfg["environment"]["seed"]==1257 and cfg["independent_seed_reserved"]==2247
        cap=100+len(ROLES)*(END-100)
        cfg["environment"]["run_id"]=STAGE
        cfg.update(stage=STAGE,record="records/evaluations/"+STAGE,maximum_unique_controls=cap,
            maximum_physics_substeps=cap*5,maximum_control_transitions=896*cap,
            entry_capture=dict(control=FORK,roles=ROLES,study="neck pitch release at standing entry, max 8 packets",
                score_from=FORK+1,receipt=route.rel(src.parent/"handoff.json"),sha256=c["handoff_sha256"]))
        cfg["solver_comparison"]["maximum_solver_launches"]=500+len(ROLES)*route.matched.solve_count(END)
        for key,field in [('getup_weight_comparison','model_by_role'),('cross_comparison','roll_by_role')]:
            slots=cfg[key][field];slots[ROLES[-1]]=slots[ROLES[0]]
        cfg["standing_pair"]["roles"]=list(ROLES)
        cfg["references"][route.rel(Path(__file__).resolve())]=route.sha(Path(__file__).resolve())
        REPORT.mkdir(parents=True,exist_ok=True)
        route.write(PLAN,cfg)
        p["goal_execution"][KEY]=dict(status="sample-ready",run_id=STAGE,protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN))
        p["staged_training_request"].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,p)
    with patch.multiple(base,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,ROLES=ROLES,LABELS=LABELS,collect=collect):
        base.main()

if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
