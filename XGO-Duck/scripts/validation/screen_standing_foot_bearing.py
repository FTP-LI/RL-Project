"""Replay the right-foot bearing command on unchanged original states and check delivered exposure."""
import csv
import json
import numpy as np
from classify_online_roll_failures import ROOT,checked
from render_getup_self_contact_physical import configured,Scene
from standing_foot_bearing import StandingFootBearing


def main(stage):
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    source=checked(ROOT/node["collection"],node["collection_sha256"]);col=json.loads(source.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    tr=json.loads(checked(source.parent/"standing-transfer.json",col["standing_transfer_sha256"]).read_bytes())
    model=Scene(configured(cfg).scene,device="cpu").compile()
    joint=cfg["walking"]["joint_names"].index("right_hip_pitch")
    lower,upper=cfg["environment"]["joint_limits"][joint]
    rows=[]
    for role in cfg["standing_pair"]["roles"][1:3]:
        sensor=StandingFootBearing(model)
        frames=[r for r in tr if r["role"]==role]
        ws=sorted(set(r["world"] for r in frames))
        qs={}
        for part in col["branches"][role]["chunks"]:
            if part["last"]<365 or part["first"]>550:continue
            with np.load(checked(source.parent/role/part["file"],part["sha256"])) as z:
                qs.update((int(k),arr) for k,arr in zip(z["control"],z["qpos"][:,ws]))
        for r in frames:
            w,k=r["world"],r["control"]
            ang,start,offset=sensor.read(w,k,r["first"],qs[k][ws.index(w)])
            if r["head"] or min(r["feet_bw"])<.1:offset=0.
            base=r["actual"][joint];last=r["previous"][joint]
            new=last+np.clip(np.clip(base+offset,lower,upper)-last,-.04,.04)
            rows.append(dict(role=role,world=w,step=k,elapsed_ms=20*(k-r["first"]),bearing_rad=ang,
                             reference_rad=start,request_rad=offset,deliverable_rad=new-base))
    out=ROOT/"records/reports/getup-standing-rotation-axes"
    with (out/(stage+"-bearing-screen.csv")).open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    for r in cfg["standing_pair"]["roles"][1:3]:
        for w in (176,677):
            a=[x for x in rows if x["role"]==r and x["world"]==w and abs(x["deliverable_rad"])>3e-5]
            print(r,w,len(a),a[0] if a else None)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("stage");main(p.parse_args().stage)
