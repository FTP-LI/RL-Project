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
    report=ROOT/"records/reports/getup-measured-fork-paths"
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_measured_fork_paths"]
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
        folder=src.parent/role;br=col["branches"][role];short=True;states={}
        for part in br["chunks"]:
            lo=max(300,part["first"]);hi=min(549,part["last"])
            if hi<lo:continue
            with np.load(checked(folder/part["file"],part["sha256"])) as z:
                sl=slice(lo-part["first"],hi-part["first"]+1)
                states.update(zip(range(lo,hi+1),zip(z["qpos"][sl,worlds],z["qvel"][sl,worlds],z["head_contact"][sl,worlds])))
        with np.load(checked(folder/"pre-roll-standing.npz",br["standing_sha256"])) as z:
            obs=z["actor_input"][200:450,worlds];targets=z["actual_target"][199:450,worlds]
        for j,w in enumerate(worlds):
            with np.load(folder/"pivot-journal"/f"supported-rise-{w}.npz") as z:
                full=z["planned_qpos"];verify_path(full);path=full[:,addr].astype(np.float32)
            with np.load(src.parent/roles[0]/"pivot-journal"/f"supported-rise-{w}.npz") as z:
                prior_path=z["planned_qpos"][:,addr].astype(np.float32)
            with np.load(checked(folder/"pre-roll-standing.npz",br["standing_sha256"])) as z:
                sent=z["actual_target"][75:200,w]
            def prefix(target_path):
                # At control 175 the preload makes the first sent command equal to the restored previous target.
                preload=sent[0]-target_path[0]
                history=[sent[0]]
                for t in range(1,125):
                    goal=target_path[t]+preload*max(0.,1-t/20)
                    goal=np.clip(goal,r["limits"][:,0],r["limits"][:,1])
                    history.append(history[-1]+np.clip(goal-history[-1],-.04,.04))
                return np.asarray(history)
            rebuilt=prefix(path)
            np.testing.assert_allclose(rebuilt,sent,atol=3e-5,rtol=0)
            changed=abs(rebuilt-prefix(prior_path)).max(axis=1)
            np.testing.assert_allclose(path[:200],prior_path[:200],atol=3e-5,rtol=0)
            act=Replay(r);baseline=Replay(r);ticks=[(175+t,float(v)) for t,v in enumerate(changed) if v>3e-5];advance=0;trigger=None
            for i,k in enumerate(range(300,550)):
                q,v,h=states[k];row=measured.get((role,w,k))
                if short and k<335 and row and not advance:
                    assert row["path_control"]==335 and min(row["foot_load_bw"])>=.10
                    assert abs(v[j][addr-1]).max()<=.100001
                    plateau=path[k-175-5:335-175]
                    assert abs(plateau-plateau[-1]).max()<1e-7
                    advance=335-k
                    trigger=k
                clock=k+advance
                assert (row is not None)==(clock>=335)
                if row:assert row["path_control"]==clock
                feet=row["foot_load_bw"] if row else [0.,0.]
                args=(path,q[j],v[j],obs[i,j],targets[i,j],feet,h[j])
                actual=act.step(w,k,advance,*args)
                np.testing.assert_allclose(actual,targets[i+1,j],atol=2e-4,rtol=0,err_msg=f"{role} scene {w} step {k}")
                # Both paths share the plateau and entry clock. Recompute the old law
                # on the candidate's measured motion, including its own integral and actor history.
                shadow=baseline.step(w,k,advance,prior_path,*args[1:])
                delta=float(abs(actual-shadow).max())
                if delta>3e-5:ticks.append((k,delta))
            for k,delta in ticks:
                changes.append(dict(role=role,world=w,control=k,peak_rad=delta))
            if role!=roles[-1]:assert not ticks
            records.append(dict(role=role,world=w,first_ready=act.entry,plateau_release=trigger,saved_controls=advance,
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
