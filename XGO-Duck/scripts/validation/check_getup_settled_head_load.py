"""Rebuild the full and shortened commands on each arm's measured states."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from check_getup_neck_target_handoff import ROOT,checked,write_rows
from evaluate_getup_dual_pose_route import guarded_actor
from getup_dwell_clock import verify_path
from getup_forward_support_feedback import ForwardSupportFeedback
from getup_value_bootstrap import td
from screen_getup_terminal_height_reserve import geometry


from check_getup_early_settled_dwell import Replay


def main():
    report=ROOT/"records/reports/getup-settled-head-load"
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_settled_head_load"]
    src=checked(ROOT/node["collection"],node["collection_sha256"]);col=json.loads(src.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    score=json.loads((report/"decision.json").read_bytes())
    roles=score["role_order"][1:];worlds=sorted(map(int,cfg["rearward_paths"]))
    names=cfg["walking"]["joint_names"];addr=np.asarray(col["qpos_joint_addresses"])
    r=dict(model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile(),names=names,addr=addr,
           actor=guarded_actor(cfg["models"]["stand-and-base"],"cpu"),gate=cfg["upright_transfer"],
           limits=np.asarray(cfg["environment"]["joint_limits"],np.float32),stand=np.asarray(cfg["policy_home"]["stand-and-base"],np.float32),
           home=np.asarray(cfg["environment"]["model_home"],np.float32),legs=[i for i,n in enumerate(names) if n.startswith(("left_","right_"))])
    packets=json.loads(checked(src.parent/"settled-leg-adjustment.json",col["adjustment_sha256"]).read_bytes())
    measured={(z["role"],z["world"],z["control"]):z for z in packets}
    changes=[];records=[]
    for role in roles:
        folder=src.parent/role;br=col["branches"][role];short=role==roles[-1];states={}
        for part in br["chunks"]:
            lo=max(365,part["first"]);hi=min(549,part["last"])
            if hi<lo:continue
            with np.load(checked(folder/part["file"],part["sha256"])) as z:
                sl=slice(lo-part["first"],hi-part["first"]+1)
                states.update(zip(range(lo,hi+1),zip(z["qpos"][sl,worlds],z["qvel"][sl,worlds],z["head_contact"][sl,worlds])))
        with np.load(checked(folder/"pre-roll-standing.npz",br["standing_sha256"])) as z:
            obs=z["actor_input"][265:450,worlds];targets=z["actual_target"][264:450,worlds]
        if role==roles[0]:common_state=states[365];common_prev=targets[0].copy()
        states[365]=common_state;targets[0]=common_prev
        for j,w in enumerate(worlds):
            with np.load(folder/"pivot-journal"/f"supported-rise-{w}.npz") as z:
                full=z["planned_qpos"];verify_path(full);path=full[:,addr].astype(np.float32)
            gate=r["gate"]
            act=Replay(dict(r,gate=gate));base=Replay(r);ticks=[]
            seed=measured[(roles[0],w,364)]
            advance=seed["path_control"]-364
            act.integral[:]=base.integral[:]=seed["requested_offset_rad"]
            trigger=335-advance
            for i,k in enumerate(range(365,550)):
                q,v,h=states[k];row=measured.get((role,w,k))
                clock=k+advance
                assert (row is not None)==(clock>=335)
                if row:assert row["path_control"]==clock
                feet=row["foot_load_bw"] if row else [0.,0.]
                args=(path,q[j],v[j],obs[i,j],targets[i,j],feet,h[j])
                actual_args=args[:-1]+(bool(row["head_bw"]>cfg["upright_transfer"]["head_limit_bw"]),) if short else args
                actual=act.step(w,k,advance,*actual_args)
                np.testing.assert_allclose(actual,targets[i+1,j],atol=2e-4,rtol=0,err_msg=f"{role} scene {w} step {k}")
                original=base.step(w,k,advance,*args)
                delta=float(abs(actual-original).max())
                if delta>3e-5:
                    ticks.append((k,delta));changes.append(dict(role=role,world=w,control=k,peak_rad=delta))
            if not short:assert not ticks
            records.append(dict(role=role,world=w,first_ready=act.entry,plateau_release=trigger,saved_controls=advance,full_clock_entry_on_same_observations=base.entry,
                                first_changed=ticks[0][0] if ticks else "",changed_controls=len(ticks),peak_rad=max((v for _,v in ticks),default=0)))
    write_rows(report/"actual-target-change.csv",records)
    trace=report/"delivered-transfer.csv"
    with trace.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["role","world","control","peak_rad"]);writer.writeheader();writer.writerows(changes)
    exposed={r["world"] for r in records if r["role"]==roles[-1] and r["changed_controls"]}
    gains=sorted(exposed&set(score["new_over_accepted_and_both"]))
    result=dict(trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),changed_worlds=sorted(exposed),verified_fixed_gains=gains,
                eligible=len(gains)>=2 and score["both_pose_coverage"] and score["maintained_both_repeats"])
    (report/"target-verdict.json").write_text(json.dumps(result,indent=2));print(result,flush=True)


if __name__=="__main__":
    with torch.inference_mode():main()
