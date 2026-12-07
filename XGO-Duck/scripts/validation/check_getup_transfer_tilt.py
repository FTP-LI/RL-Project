"""Independently recompute readiness, policy history, and each delivered standing command."""
import csv
import hashlib
import json
import numpy as np
import torch

from check_getup_neck_target_handoff import ROOT, checked, write_rows
from evaluate_getup_dual_pose_route import guarded_actor
from getup_value_bootstrap import td


def audit_role(role):
    key = "getup_transfer_tilt"
    node = json.loads((ROOT / "project.json").read_bytes())["goal_execution"][key]
    file = checked(ROOT / node["collection"], node["collection_sha256"])
    raw = json.loads(file.read_bytes())
    cfg = json.loads(checked(ROOT / node["protocol"], node["protocol_sha256"]).read_bytes())
    report = ROOT / "records/reports/getup-transfer-tilt"
    decision = json.loads((report / "decision.json").read_bytes())
    branch = raw["branches"][role]
    folder = file.parent / role
    worlds = sorted(map(int, cfg["rearward_paths"]))
    gate = cfg["upright_transfer"]
    read_log = lambda name, h: json.loads(checked(file.parent / name, raw[h]).read_bytes())
    actual_log = read_log("standing-transfer.json", "standing_transfer_sha256")
    actual_log = [r for r in actual_log if r["role"]==role]
    events = {(r["world"],r["control"]): r for r in actual_log}
    assert len(events) == len(actual_log)
    loads = {(r["world"],r["control"]): r["foot_load_bw"] for r in
             read_log("settled-leg-adjustment.json","adjustment_sha256") if r["role"] == role}
    with np.load(checked(folder / "pre-roll-standing.npz",branch["standing_sha256"])) as z:
        obs = z["actor_input"][300:450,worlds].copy()
        targets = z["actual_target"][299:450,worlds]
    states = {}
    for part in branch["chunks"]:
        lo, hi = max(400, part["first"]), min(549, part["last"])
        if hi < lo: continue
        with np.load(checked(folder / part["file"],part["sha256"])) as z:
            sl = slice(lo-part["first"], hi-part["first"]+1)
            states.update(zip(range(lo,hi+1),zip(z["height"][sl,worlds],z["head_contact"][sl,worlds])))
    refrole=decision["role_order"][1]
    # State 400 recorded by later roles predates the in-place rewind. The actor's
    # input and the solved loads were read after rewind; pair them with the shared frame.
    common_part=next(v for v in raw["branches"][refrole]["chunks"] if v["first"]<=400<=v["last"])
    with np.load(checked(file.parent/refrole/common_part["file"],common_part["sha256"])) as z:
        index=400-common_part["first"]
        states[400]=(z["height"][index,worlds],z["head_contact"][index,worlds])
    with np.load(checked(file.parent/refrole/"pre-roll-standing.npz",raw["branches"][refrole]["standing_sha256"])) as z:
        common_previous = z["actual_target"][299,worlds]
    model = cfg["models"]["stand-and-base"]
    checked(ROOT / model["model"],model["model_sha256"])
    actor = guarded_actor(model,"cpu")
    home = np.array(cfg["environment"]["model_home"],dtype=np.float32)
    stand = np.array(cfg["policy_home"]["stand-and-base"],dtype=np.float32)
    limits = np.array(cfg["environment"]["joint_limits"])
    summary, delivered, seen = [], [], set()
    for j,w in enumerate(worlds):
        history = np.zeros_like(home)
        count = strict_count = 0
        strict_first = None
        strict_history = np.zeros_like(home)
        first = None
        deltas = []
        for t in range(150):
            k = t+400
            x = obs[t,j].copy()
            head = states[k][1][j]
            norm = np.linalg.norm(x[3:6])
            shared = (not head and min(loads[w,k]) >= gate["min_foot_bw"] and states[k][0][j] >= gate["min_height_m"]
                     and norm > 0
                     and np.linalg.norm(x[:3]) <= gate["speed_rad_s"])
            ready=shared and -x[5]>=norm*np.cos(np.deg2rad(gate["tilt_by_role"][role]))
            strict_ready=shared and -x[5]>=norm*np.cos(np.deg2rad(8.))
            strict_count=strict_count+1 if strict_ready else 0
            if strict_first is None and strict_count==gate["consecutive"]:strict_first=k
            count = count+1 if ready else 0
            if count == gate["consecutive"] and first is None: first=k
            if first is None:
                assert (w,k) not in events,(role,w,k,count,ready,head,states[k][0][j],loads[w,k],x[:6])
                continue
            event = events[w,k]
            seen.add((w,k))
            alpha = min(1.,(k-first+1)/gate["blend_controls"])
            assert event["first"]==first and abs(event["alpha"]-alpha)<1e-9
            x[6:20] += home-stand
            x[34:48] = history
            x[48:] = 0.
            history = actor(td("actor",torch.from_numpy(x[None])))[0].detach().numpy()
            policy = stand + history
            np.testing.assert_allclose(policy,event["standing_target"],atol=2e-4,rtol=0)
            nominal = np.array(event["original_target"])
            previous = targets[t,j] if t else common_previous[j]
            np.testing.assert_allclose(previous,event["previous"],atol=2e-5,rtol=0)
            blended = np.clip(nominal + alpha*(policy-nominal),limits[:,0],limits[:,1])
            expected = previous+np.clip(blended-previous,-.04,.04)
            np.testing.assert_allclose(expected, targets[t+1,j], atol=2e-4,rtol=0)
            strict_target=nominal
            if strict_first is not None:
                x[34:48]=strict_history
                strict_history=actor(td("actor",torch.from_numpy(x[None])))[0].detach().numpy()
                strict_alpha=min(1.,(k-strict_first+1)/gate["blend_controls"])
                strict_mix=np.clip(nominal+strict_alpha*(stand+strict_history-nominal),limits[:,0],limits[:,1])
                strict_target=previous+np.clip(strict_mix-previous,-.04,.04)
            delta=float(np.max(abs(expected-strict_target)))
            if delta > 3e-5:
                delivered.append(dict(role=role,world=w,control=k,peak_rad=delta))
                deltas.append((k,delta))
        summary.append(dict(role=role,world=w,first_ready=first,strict_entry_on_same_observations=strict_first,first_changed=deltas[0][0] if deltas else "",
                            changed_controls=len(deltas),peak_rad=max((d for k,d in deltas),default=0.)))
    assert set(events)==seen
    return summary,delivered

def main():
    report=ROOT/"records/reports/getup-transfer-tilt"
    decision=json.loads((report/"decision.json").read_bytes())
    roles=decision["role_order"][1:]
    summary=[];delivered=[]
    for role in roles:
        arm,trace=audit_role(role)
        if role!=roles[-1]:assert not trace
        summary.extend(arm);delivered.extend(trace)
    write_rows(report / "actual-target-change.csv",summary)
    path = report / "delivered-transfer.csv"
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["role","world","control","peak_rad"])
        writer.writeheader()
        writer.writerows(delivered)
    exposed={r["world"] for r in summary if r["role"]==roles[-1] and r["changed_controls"]}
    gains=sorted(exposed & set(decision["new_over_accepted_and_both"]))
    verdict=dict(trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), changed_worlds=sorted(exposed),
                 verified_fixed_gains=gains, eligible=len(gains)>=2 and decision["both_pose_coverage"] and decision["maintained_both_repeats"])
    (report / "target-verdict.json").write_text(json.dumps(verdict,indent=2))
    print(verdict)


if __name__=="__main__":
    with torch.inference_mode():
        main()
