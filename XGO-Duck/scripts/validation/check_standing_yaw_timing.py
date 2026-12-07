"""Separate physical divergence after restore from the first intervention delivered to each world."""
import csv
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]
directory=root/"records/evaluations/getup-standing-yaw-hold"
out=root/"records/reports/getup-standing-yaw-hold"
col=json.loads((directory/"collection.json").read_bytes())
roles=("early-first","early-repeat","path-hip-yaw")
worlds=(176,223,404,428,677)
k0=365
motion={};signals={}
for role in roles:
    folder=directory/role
    data=np.load(folder/"trace-0301-0400.npz")
    motion[role]={key:data[key][365-301+1:400-301+1][:,worlds] for key in ("qpos","qvel","head_contact")}
    with np.load(folder/"pre-roll-standing.npz") as z:
        signals[role]=z["actual_target"][k0-100:400-100+1,worlds]
adjust=list(csv.DictReader((out/"actual-target-change.csv").open()))
transfers=json.loads((directory/"standing-transfer.json").read_bytes())
def first(x,start):
    where=np.flatnonzero(x)
    return int(start+where[0]) if len(where) else None

rows=[]
for j,w in enumerate(worlds):
    for role in roles[:2]:
        a=motion[role];b=motion[roles[2]]
        pos=abs(a["qpos"][:,j,7:]-b["qpos"][:,j,7:]).max(axis=1)
        vel=abs(a["qvel"][:,j]-b["qvel"][:,j]).max(axis=1)
        targets=abs(signals[role][:,j]-signals[roles[2]][:,j]).max(axis=1)
        rows.append(dict(world=w,original=role,first_original_entry=next(r["first"] for r in transfers if r["role"]==role and r["world"]==w),
            first_candidate_entry=next(r["first"] for r in transfers if r["role"]==roles[2] and r["world"]==w),
            first_candidate_change=int(next(r["first_changed"] for r in adjust if r["role"]==roles[2] and int(r["world"])==w)),
            first_recorded_target_difference=first(targets>3e-5,k0),
            first_joint_difference=first(pos>1e-5,k0+1),first_velocity_difference=first(vel>1e-3,k0+1),
            first_head_flag_difference=first(a["head_contact"][:,j]!=b["head_contact"][:,j],k0+1)))
with (out/"restore-and-yaw-timing.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
for r in rows:
    if r["world"]==223:print(r)
