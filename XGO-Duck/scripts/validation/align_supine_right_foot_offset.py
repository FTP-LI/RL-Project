"""Compare COM ahead of the right foot in failed and successful supine recoveries."""
import argparse
import csv
import json
import mujoco
import numpy as np
from classify_online_roll_failures import ROOT,checked
from render_getup_self_contact_physical import Scene,configured


def main(stage):
    out=ROOT/"records/reports"/stage
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    collection=checked(ROOT/node["collection"],node["collection_sha256"])
    meta=json.loads(collection.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    transfers=json.loads(checked(collection.parent/"standing-transfer.json",meta["standing_transfer_sha256"]).read_bytes())
    first={(r["role"],r["world"]):r["first"] for r in transfers}
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    trunk=model.body("robot/trunk_base").id;sole=model.geom("robot/right_foot_collision").id
    with (out/"world-results.csv").open() as f:results=list(csv.DictReader(f))
    rows=[]
    for role in cfg["standing_pair"]["roles"][1:]:
        br=meta["branches"][role]
        peers=[int(r["world"]) for r in results if r["role"]==role and r["requested"]==r["actual"]=="supine" and int(r["path_applied"]) and int(r["complete"]) and (role,int(r["world"])) in first]
        ws=sorted(set(peers+[176,677]))
        states={}
        # The native restore at k365 establishes the first original's prefix for all forks.
        for input_role,lo,hi in ((cfg["standing_pair"]["roles"][1],340,meta["late_control"]),(role,meta["late_control"]+1,500)):
            col=meta["branches"][input_role]
            for part in col["chunks"]:
                if part["last"]<340 or part["first"]>500:continue
                with np.load(checked(collection.parent/input_role/part["file"],part["sha256"])) as z:
                    for k,qset in zip(z["control"],z["qpos"][:,ws]):
                        if not lo<=k<=hi:continue
                        for w,q in zip(ws,qset):
                            d.qpos[:]=q;mujoco.mj_kinematics(model,d);mujoco.mj_comPos(model,d)
                            axis=d.xmat[trunk].reshape(3,3)[:2,0].copy();axis/=np.linalg.norm(axis)
                            lever=(d.subtree_com[trunk,:2]-d.geom_xpos[sole,:2])@axis
                            states[w,int(k)]=float(1000*lever)
        for w in (176,677):
            if (role,w) not in first:continue
            for offset in range(-10,26):
                k=first[role,w]+offset
                # A late snapshot makes the prior shared prefix unavailable in some per-arm chunks.
                if (w,k) not in states:continue
                ps=[p for p in peers if p!=w and (p,first[role,p]+offset) in states]
                if not ps:continue
                vals=[states[p,first[role,p]+offset] for p in ps]
                rows.append(dict(role=role,world=w,control=k,relative_ms=20*offset,
                    com_ahead_mm=states[w,k],peers=" ".join(map(str,ps)),peer_min_mm=min(vals),
                    peer_median_mm=np.median(vals),peer_max_mm=max(vals),outside_max_mm=states[w,k]-max(vals)))
    with (out/"same-supine-right-foot.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print([r for r in rows if r["relative_ms"]==0])


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage");main(parser.parse_args().stage)
