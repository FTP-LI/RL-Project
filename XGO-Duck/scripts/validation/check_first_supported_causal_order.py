"""Compare each restored arm through the first independently reconstructed motor change."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STAGE = "getup-first-supported-handoff"
FORK = 365
LIMIT = 549

def first(mask, start):
    indices = np.flatnonzero(mask)
    return int(start + indices[0]) if indices.size else None

def main():
    report = ROOT / "records/reports" / STAGE
    raw = ROOT / "records/evaluations" / STAGE
    with (report/"actual-target-change.csv").open(newline="") as stream:
        candidates = [r for r in csv.DictReader(stream) if r["role"] == "first-supported"]
    worlds = [int(r["world"]) for r in candidates]
    ledger = json.loads((raw/"collection.json").read_bytes())
    arms = {}
    for role in ("early-first","early-repeat","first-supported"):
        folder = raw/role
        data = {key: [] for key in ("qpos","qvel","head_contact")}
        for part in ledger["branches"][role]["chunks"]:
            lo, hi = max(FORK+1, part["first"]), min(LIMIT, part["last"])
            if lo > hi:
                continue
            with np.load(folder/part["file"]) as chunk:
                for key in data:
                    data[key].append(chunk[key][lo-part["first"]:hi-part["first"]+1,worlds])
        arm = {key:np.concatenate(arrays) for key,arrays in data.items()}
        assert all(len(a)==LIMIT-FORK for a in arm.values())
        with np.load(folder/"pre-roll-standing.npz") as trace:
            arm["target"]=trace["actual_target"][FORK-100:LIMIT-100+1,worlds]
        arms[role]=arm
    cand=arms["first-supported"]
    rows=[]
    for j,r in enumerate(candidates):
        for role in ("early-first","early-repeat"):
            ctrl=arms[role]
            head=(ctrl["head_contact"][:,j]!=cand["head_contact"][:,j]).reshape(LIMIT-FORK,-1).any(axis=1)
            target=np.abs(ctrl["target"][:,j]-cand["target"][:,j]).max(axis=1)
            joint=np.abs(ctrl["qpos"][:,j,7:]-cand["qpos"][:,j,7:]).max(axis=1)
            speed=np.abs(ctrl["qvel"][:,j]-cand["qvel"][:,j]).max(axis=1)
            state_events=[first(head,FORK+1),first(joint>1e-5,FORK+1),first(speed>1e-3,FORK+1)]
            intervention=int(r["first_changed"]) if r["first_changed"] else None
            rows.append(dict(world=int(r["world"]),original=role,own_first_intervention=intervention,
                first_delivered_difference=first(target>3e-5,FORK),first_head_difference=state_events[0],
                first_joint_difference=state_events[1],first_velocity_difference=state_events[2],
                preexisting_physical_difference=any(k is not None and k<=intervention for k in state_events)
                if intervention is not None else None))
    with (report/"causal-order.csv").open("w",newline="") as stream:
        out=csv.DictWriter(stream,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    print("Compared",len(rows),"pairs from the shared restored control",FORK)

if __name__=="__main__":
    main()
