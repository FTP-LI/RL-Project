"""Align both original repeats and the force-gated arm at the standing handoff."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]
stage="getup-settled-head-load"
folder=root/"records/evaluations"/stage
report=root/"records/reports"/stage
col=json.loads((folder/"collection.json").read_bytes())
packets=folder/"settled-leg-adjustment.json"
assert hashlib.sha256(packets.read_bytes()).hexdigest()==col["adjustment_sha256"]
forces={(r["role"],r["world"],r["control"]):r for r in json.loads(packets.read_bytes())}
rows=[]
for role in ("early-first","early-repeat","head-load-gated"):
    branch=col["branches"][role]
    d=folder/role
    with np.load(d/"pre-roll-standing.npz") as z:
        observations=z["actor_input"][:,[404,428]]
    for part in branch["chunks"]:
        lo,hi=max(366,part["first"]),min(410,part["last"])
        if hi<lo:continue
        with np.load(d/part["file"]) as z:
            sl=slice(lo-part["first"],hi-part["first"]+1)
            heads=z["head_contact"][sl][:,[404,428]]
            heights=z["qpos"][sl][:,[404,428],2]
        for j,w in enumerate((404,428)):
            for k in range(lo,hi+1):
                a=forces[role,w,k]
                o=observations[k-100,j];g=o[3:6]
                tilt=float(np.rad2deg(np.arccos(np.clip(-g[2]/np.linalg.norm(g),-1,1))))
                rows.append(dict(world=w,role=role,control=k,path_control=a["path_control"],head_touch=int(heads[k-lo,j]),
                    head_bw=a["head_bw"],left_bw=a["foot_load_bw"][0],right_bw=a["foot_load_bw"][1],
                    tilt_deg=tilt,speed_rad_s=float(np.linalg.norm(o[:3])),height_mm=1000*float(heights[k-lo,j])))
rows.sort(key=lambda r:(r["world"],r["role"],r["control"]))
assert len(rows)==2*3*45
with (report/"head-handoff-signals.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys())
    w.writeheader();w.writerows(rows)
for r in rows:
    if r["control"]==369:print(r["world"],r["role"],round(r["head_bw"],3),r["head_touch"],round(r["tilt_deg"],1),round(r["speed_rad_s"],2))
