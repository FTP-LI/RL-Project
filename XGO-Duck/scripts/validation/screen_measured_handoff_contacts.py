"""Replay each individual standing handoff criterion through the first actual transfer."""
import csv
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]
source=root/"records/evaluations/getup-standing-yaw-hold"
out=root/"records/reports/getup-standing-yaw-hold"
col=json.loads((source/"collection.json").read_bytes())
cfg=json.loads((source/"protocol.json").read_bytes());gate=cfg["upright_transfer"]
packets={(r["role"],r["world"],r["control"]):r for r in json.loads((source/"settled-leg-adjustment.json").read_bytes())}
entries={(r["role"],r["world"]):r["first"] for r in json.loads((source/"standing-transfer.json").read_bytes())}
roles=("early-first","early-repeat","path-hip-yaw")
worlds=sorted(map(int,cfg["rearward_paths"]))
rows=[]
for role in roles:
    with np.load(source/role/"pre-roll-standing.npz") as z:obs=z["actor_input"]
    with np.load(source/role/"trace-0301-0400.npz") as z:
        h=z["head_contact"][:,worlds];height=z["qpos"][:,worlds,2]
    if role==roles[0]:
        common_h=h[365-301].copy();common_height=height[365-301].copy()
    h[365-301]=common_h;height[365-301]=common_height
    for j,w in enumerate(worlds):
        entered=entries[role,w];assert entered<=400
        valid=[]
        for k in range(365,entered+1):
            d=packets[role,w,k];o=obs[k-100,w];g=o[3:6]
            tilt=float(np.rad2deg(np.arccos(np.clip(-g[2]/np.linalg.norm(g),-1,1))))
            feet=d["foot_load_bw"];speed=float(np.linalg.norm(o[:3]))
            conditions=dict(clock=d["path_control"]>=400,head=not h[k-301,j],feet=min(feet)>=gate["min_foot_bw"],
                height=height[k-301,j]>=gate["min_height_m"],speed=speed<=gate["speed_rad_s"],tilt=tilt<=gate["tilt_deg"])
            row=dict(role=role,world=w,control=k,actual_entry=entered,head_bw=d["head_bw"],left_bw=feet[0],right_bw=feet[1],
                     tilt_deg=tilt,speed_rad_s=speed,blocked_by="+".join(key for key,ok in conditions.items() if not ok))
            valid.append(all(conditions.values()));rows.append(row)
        first=next((365+i for i in range(1,len(valid)) if valid[i-1] and valid[i]),None)
        assert first==entered,(role,w,first,entered)
with (out/"before-standing-entry.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
for role in roles:
    for w in (176,223,677):
        group=[r for r in rows if r["role"]==role and r["world"]==w]
        single=next(r for r in group if not r["blocked_by"])
        print(role,w,single["control"],group[-1]["actual_entry"],"first clear; actual")
