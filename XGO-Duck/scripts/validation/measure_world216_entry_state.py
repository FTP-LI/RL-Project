"""Tabulate the measured state at the roll transition before interpreting crossover arms."""
import csv
import json
import numpy as np
from compare_world216_entry import ROOT,REPORT,STAGES,verified


def main():
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    records=[]
    for stage in STAGES:
        node=nodes[stage];src=verified(ROOT/node["collection"],node["collection_sha256"])
        cfg=json.loads(verified(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
        for role,branch in json.loads(src.read_bytes())["branches"].items():
            key=cfg["cross_comparison"]["roll_by_role"][role]
            p,=[p for p in branch["chunks"] if p["first"]<=600<=p["last"]]
            with np.load(verified(src.parent/role/p["file"],p["sha256"])) as z:
                ix=600-p["first"];q=z["qpos"][ix,216].astype(float);v=z["qvel"][ix,216].astype(float)
            w,x,y,h=q[3:7]/np.linalg.norm(q[3:7])
            rows=dict(height_mm=1000*q[2],pitch_deg=np.rad2deg(np.arcsin(np.clip(2*(w*y-h*x),-1,1))),
                roll_deg=np.rad2deg(np.arctan2(2*(w*x+y*h),1-2*(x*x+y*y))),
                yaw_deg=np.rad2deg(np.arctan2(2*(w*h+x*y),1-2*(y*y+h*h))),
                linear_speed_m_s=np.linalg.norm(v[:3]),angular_speed_rad_s=np.linalg.norm(v[3:6]))
            for j,name in enumerate(cfg["walking"]["joint_names"]):
                rows[name+"_rad"]=q[7+j];rows[name+"_rad_s"]=v[6+j]
            records.append(dict(stage=stage,role=role,actor_sha256=cfg["models"][key]["model_sha256"],**rows))
    assert len({r["actor_sha256"] for r in records})==1
    with (REPORT/"world216-entry-kinematics.csv").open("w",newline="") as f:
        cols=list(records[0]);w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(records)
    for r in records:print(r["stage"],r["role"],[round(r[k],4) for k in ("height_mm","pitch_deg","roll_deg","yaw_deg","angular_speed_rad_s","head_yaw_rad","right_knee_rad")])
    refs=records[:-1];cur=records[-1]
    for suffix in ("_rad","_rad_s"):
        keys=[k for k in cur if k.endswith(suffix) and not k.startswith("angular_speed")]
        print(sorted(((min(abs(cur[k]-r[k]) for r in refs),k) for k in keys),reverse=True)[:3])


if __name__=="__main__":main()
