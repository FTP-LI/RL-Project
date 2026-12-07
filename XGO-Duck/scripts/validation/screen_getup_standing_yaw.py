"""Align hip yaw targets and the three observed trunk rates on the standing takeover."""
import csv
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]
src=root/"records/evaluations/getup-settled-head-load"
report=root/"records/reports/getup-settled-head-load"
cfg=json.loads((src/"protocol.json").read_bytes())
names=cfg["walking"]["joint_names"]
yaw=[names.index(s+"_hip_yaw") for s in ("left","right")]
transfers=json.loads((src/"standing-transfer.json").read_bytes())
rows=[]
for role in ("early-first","early-repeat"):
    with np.load(src/role/"pre-roll-standing.npz") as z:obs=z["actor_input"]
    for r in transfers:
        if r["role"]!=role or r["control"]-r["first"]>75:continue
        k,w=r["control"],r["world"]
        o=obs[k-100,w]
        delta=(np.asarray(r["original_target"])-np.asarray(r["actual"]))[yaw]
        rows.append(dict(role=role,world=w,control=k,elapsed=k-r["first"],alpha=r["alpha"],
            roll_rate=o[0],pitch_rate=o[1],yaw_rate=o[2],left_bw=r["feet_bw"][0],right_bw=r["feet_bw"][1],
            tilt_deg=r["observed_tilt_deg"],path_minus_sent_left_yaw=delta[0],path_minus_sent_right_yaw=delta[1]))
with (report/"standing-yaw-screen.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
for w in (176,223,404,428):
    s=[r for r in rows if r["world"]==w and r["role"]=="early-repeat" and r["elapsed"]<40]
    print(w,[round(float(max(abs(r[k]) for r in s)),2) for k in ("roll_rate","pitch_rate","yaw_rate","path_minus_sent_right_yaw")])
