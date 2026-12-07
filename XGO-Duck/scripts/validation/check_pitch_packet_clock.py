"""Identify which saved physical state supplied the angular-rate forecast for each delivered packet."""
import csv
import json
import numpy as np
import mujoco
from pathlib import Path
from render_getup_self_contact_physical import configured, Scene
from review_roll_landing_net_progress import read_window


def main():
    root=Path.cwd()
    stage="getup-pitch-hold-development"
    src=root/"records/evaluations"/stage
    out=root/"records/reports"/stage
    read=lambda p:json.loads(p.read_bytes())
    cfg=read(src/"protocol.json")
    col=read(src/"collection.json")
    model=Scene(configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model)
    trunk=model.body("robot/trunk_base").id
    packets=read(src/"pitch-warnings.json")
    rows=[]
    for role in sorted({p["role"] for p in packets}):
        events=[p for p in packets if p["role"]==role]
        worlds=sorted({p["world"] for p in events})
        lo=min(p["control"] for p in events)-2
        hi=max(p["control"] for p in events)
        trace=read_window(src,dict(prefix=col["prefix"],role=role,branch=col["branches"][role]),worlds,lo,hi,("qpos","qvel"))
        for p in events:
            k=p["control"]
            j=worlds.index(p["world"])
            row=dict(role=role,world=p["world"],command=k,recorded=p["predicted_pitch"])
            for lag in (0,1):
                i=k-lo-lag
                data.qpos[:]=trace["qpos"][i,j]
                mujoco.mj_forward(model,data)
                horizon=np.sqrt(data.subtree_com[trunk,2]/abs(model.opt.gravity[2]))
                current,previous=trace["qvel"][[i,i-1],j,4].astype(float)
                row[f"state_k_minus_{lag}"]=current+horizon*(current-previous)/cfg["environment"]["criteria"]["step_dt"]
            rows.append(row)
    for lag in (0,1):
        print("lag",lag,"max error",max(abs(r[f"state_k_minus_{lag}"]-r["recorded"]) for r in rows))
    with (out/"forecast-clock.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    main()
