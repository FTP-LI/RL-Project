"""Check whether dominant yaw in failed standing windows was visible to the controller."""
import argparse
import csv
import json
import numpy as np
from compare_world216_entry import ROOT, verified


def main(stage):
    out=ROOT/"records/reports"/stage
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    path=verified(ROOT/node["collection"],node["collection_sha256"]);col=json.loads(path.read_bytes())
    receipt=verified(path.parent/"standing-transfer.json",col["standing_transfer_sha256"])
    transfers=json.loads(receipt.read_bytes())
    with (out/"first-miss-gyro.csv").open() as f:
        physical={(r["role"],int(r["world"]),int(r["step"])):r for r in csv.DictReader(f)}
    rows=[]
    for role,branch in col["branches"].items():
        sub=path.parent/role
        es=[e for e in transfers if e["role"]==role and (role,e["world"],e["control"]) in physical]
        if not es:continue
        with np.load(verified(sub/"pre-roll-standing.npz",branch["standing_sha256"])) as z:
            obs=z["actor_input"][:,:,:3]
        for e in es:
            k=e["control"];w=e["world"];s=obs[k-100,w]
            r=physical[(role,w,k)]
            rows.append(dict(role=role,world=w,step=k,ms=r["ms"],measured_yaw_rad_s=s[2],
                physical_yaw_rad_s=r["yaw_rad_s"],measured_speed_rad_s=np.linalg.norm(s),
                physical_speed_rad_s=r["speed_rad_s"],yaw_largest_observed=int(abs(s).argmax()==2),
                left_bw=e["feet_bw"][0],right_bw=e["feet_bw"][1],head=int(e["head"])))
    with (out/"observable-yaw.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    for r in rows:
        if r["ms"]=="0":print(r["role"],r["world"],round(float(r["measured_yaw_rad_s"]),2),round(float(r["physical_yaw_rad_s"]),2),r["yaw_largest_observed"],round(min(r["left_bw"],r["right_bw"]),2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage");main(p.parse_args().stage)
