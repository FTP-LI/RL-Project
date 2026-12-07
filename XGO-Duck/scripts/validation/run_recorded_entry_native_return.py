"""Replay the recorded 896-world pre-roll motor targets and fork the resulting live state twice."""
from pathlib import Path
from unittest.mock import patch
import fcntl
import numpy as np
import torch
import warp as wp
import mjlab.tasks
import measure_roll_entry_response as probe
import nominal_skill_composition_controller as composition
from capture_route_guard_frame import recording_guard
from check_nominal_pre_roll_standing_snapshot import StandingFork
from getup_release_fork_state import signature,digest
from local_getup_scale import gpu_sample

route=probe.route
KEY="recorded_entry_native_return"
STAGE=KEY.replace("_","-")
PLAN=route.ROOT/"configs/experiments"/(KEY+".json")
REPORT=route.ROOT/"records/reports"/STAGE
END=709


def archive(fork,path):
    plant=fork.plant
    values=[v.numpy() if isinstance(v,wp.array) else v for v in plant.values]
    payload=dict(names=[s[0] for s in plant.slots],values=values,rng=plant.rng,controller=fork.fields)
    tmp=path.with_suffix(".partial")
    torch.save(payload,tmp)
    check=torch.load(tmp,map_location="cpu",weights_only=False)
    actual=dict(zip(check["names"],map(signature,check["values"]),strict=True),rng=signature(check["rng"]))
    assert actual==plant.expected and digest(signature(check["controller"]))==fork.expected
    tmp.replace(path)


def collect(env,cfg,actors,folder,observer,watch,ledger):
    spec=cfg["recorded_entry"];source=route.ROOT/spec["targets"]
    assert route.sha(source)==spec["targets_sha256"]
    with np.load(source) as z:
        targets=torch.as_tensor(z["actual_target"].copy(),device=env.device)
    assert targets.shape==(500,896,14)
    roles=iter(route.ROLES);fork=None
    term=env.action_manager.get_term("joint_pos")
    rule=cfg["neck_test"]
    neck=cfg["walking"]["joint_names"].index("neck_pitch")
    class Replay(route.release.recorder.Composition):
        def action(self,k,sensed,previous):
            nonlocal fork
            if k==100:self.role=next(roles)
            if k==600:
                if fork is None:
                    gpu=gpu_sample();limit=cfg["composition"]["observer"]["gpu_memory_fraction_limit"]
                    fork=StandingFork(env,self,actors["getup"],int((gpu["total_mib"]*limit-gpu["used_mib"])*1024**2))
                    archive(fork,folder/"roll-entry-state.pt")
                    ledger["full_snapshot_sha256"]=route.sha(folder/"roll-entry-state.pt")
                receipt=fork.restore()
                assert receipt["physical"]["counters"]==[600,3000]
                route.write(folder/self.role/"roll-snapshot.json",receipt)
                sensed.copy_(env.obs_buf["actor"]);previous.copy_(term.previous_target)
            return super().action(k,sensed,previous)
        def apply(self,term,previous,k,action):
            super().apply(term,previous,k,action)
            if 100<=k<600:
                for field in ("requested_target","projected_destination","previous_target","_processed_actions"):
                    getattr(term,field).copy_(targets[k-100])
            if rule["first"]<=k<rule["stop"]:
                rolling=torch.as_tensor(action.mode==composition.ROLLING,device=env.device)
                dest=(term._processed_actions[rolling,neck]+rule["offset_rad"]).clamp(*cfg["environment"]["joint_limits"][neck])
                for field in ("requested_target","projected_destination","previous_target","_processed_actions"):
                    getattr(term,field)[rolling,neck]=dest
    with patch.object(composition,"check_state",recording_guard(folder/"protected-frames")),patch.object(route.release.recorder,"Composition",Replay):
        route.cross.collect(env,cfg,actors,folder,observer,watch,ledger)
    for role in route.ROLES:
        with np.load(folder/role/"pre-roll-standing.npz") as z:
            np.testing.assert_array_equal(z["actual_target"],targets.cpu().numpy())


def main():
    if not PLAN.exists():
        project=route.read(route.PROJECT);nodes=project["goal_execution"]
        prev=nodes["live_first_support_full_route"]
        cfg=route.read(route.ROOT/prev["protocol"],prev["protocol_sha256"])
        src=route.ROOT/prev["collection"];col=route.read(src,prev["collection_sha256"])
        path=src.parent/"selected-first/pre-roll-standing.npz"
        cfg["recorded_entry"]=dict(targets=route.rel(path),targets_sha256=col["branches"]["selected-first"]["standing_sha256"],world=216,source_collection_sha256=prev["collection_sha256"])
        cfg["references"][route.rel(Path(__file__).resolve())]=route.sha(Path(__file__).resolve())
        cfg["references"][route.rel(Path(composition.__file__).with_name("capture_route_guard_frame.py"))]=route.sha(Path(composition.__file__).with_name("capture_route_guard_frame.py"))
        cap=100+len(route.ROLES)*(END-100)
        cfg["composition"]["maximum_controls"]=END
        cfg.update(stage=STAGE,record="records/evaluations/"+STAGE,maximum_unique_controls=cap,maximum_physics_substeps=cap*5,maximum_control_transitions=cap*896)
        cfg["environment"]["run_id"]=STAGE
        cfg["solver_comparison"]["maximum_solver_launches"]=500+len(route.ROLES)*route.matched.solve_count(END)
        REPORT.mkdir(exist_ok=True);route.write(PLAN,cfg)
        nodes[KEY]=dict(status="sample-ready",protocol=route.rel(PLAN),protocol_sha256=route.sha(PLAN),run_id=STAGE)
        project["staged_training_request"].update(current_stage=STAGE,current_protocol=route.rel(PLAN),current_protocol_frozen=True)
        route.write(route.PROJECT,project)
    with patch.multiple(probe,KEY=KEY,STAGE=STAGE,PLAN=PLAN,REPORT=REPORT,END=END,collect=collect):
        probe.main()


if __name__=="__main__":
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
