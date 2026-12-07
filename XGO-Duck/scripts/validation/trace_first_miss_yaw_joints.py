"""Align joint target and actual yaw motion with the first missed standing criterion."""
import csv
import json
import numpy as np
from compare_world216_entry import ROOT, verified


def main():
    stage="getup-blend-one-packet"
    out=ROOT/"records/reports"/stage
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    path=verified(ROOT/node["collection"],node["collection_sha256"]);col=json.loads(path.read_bytes())
    cfg=json.loads(verified(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    with (out/"observable-yaw.csv").open() as f: obs=list(csv.DictReader(f))
    names=cfg["walking"]["joint_names"];rows=[];paired=[]
    transfer=json.loads(verified(path.parent/"standing-transfer.json",col["standing_transfer_sha256"]).read_bytes())
    tmap={(e["role"],e["world"],e["control"]):e for e in transfer}
    first={(e["role"],e["world"]):e["first"] for e in transfer}
    for role,branch in col["branches"].items():
        items=[e for e in obs if e["role"]==role]
        if not items:continue
        ids=sorted({404,428}|{int(e["world"]) for e in items})
        lo=366;hi=450
        sub=path.parent/role
        with np.load(verified(sub/"pre-roll-standing.npz",branch["standing_sha256"])) as z:
            targets=z["actual_target"][:,ids]
        frames={}
        for part in branch["chunks"]:
            if part["last"]<lo or part["first"]>hi:continue
            with np.load(verified(sub/part["file"],part["sha256"])) as z:
                take=(z["control"]>=lo)&(z["control"]<=hi)
                frames.update((k,(q,v)) for k,q,v in zip(z["control"][take],z["qpos"][take][:,ids],z["qvel"][take][:,ids]))
        for e in items:
            k=int(e["step"]);w=int(e["world"]);i=ids.index(w)
            q,v=frames[k]
            for name in ("left_hip_yaw","right_hip_yaw","head_yaw"):
                j=names.index(name);addr=col["qpos_joint_addresses"][j]
                rows.append(dict(role=role,world=w,step=k,ms=e["ms"],joint=name,body_yaw_rad_s=e["physical_yaw_rad_s"],
                    measured_body_yaw_rad_s=e["measured_yaw_rad_s"],left_bw=e["left_bw"],right_bw=e["right_bw"],
                    target_rad=targets[k-100,i,j],previous_target_rad=targets[k-101,i,j],angle_rad=q[i,addr],
                    target_error_rad=targets[k-100,i,j]-q[i,addr],joint_speed_rad_s=v[i,addr-1]))
        for e in items:
            if e["ms"]!="0":continue
            w=int(e["world"]);offset=int(e["step"])-first[(role,w)]
            for peer in (w,404,428):
                k=first[(role,peer)]+offset;i=ids.index(peer)
                q,v=frames[k];j=names.index("head_yaw");addr=col["qpos_joint_addresses"][j]
                loads=tmap[role,peer,k]["feet_bw"]
                paired.append(dict(role=role,failed_reference=w,world=peer,step=k,ms_after_handoff=20*offset,
                    head_yaw_speed_rad_s=v[i,addr-1],target_change_rad=targets[k-100,i,j]-targets[k-101,i,j],
                    trunk_yaw_rad_s=v[i,5],left_bw=loads[0],right_bw=loads[1]))
    with (out/"head-yaw-success-pairs.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=paired[0]);writer.writeheader();writer.writerows(paired)
    with (out/"yaw-target-tracking.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print("Aligned",len(rows),"joint samples")
    for r in rows:
        if r["role"]=="blend-one-packet" and r["ms"]=="0": print(r["world"],r["joint"],round(r["target_error_rad"],3),round(r["joint_speed_rad_s"],3))


if __name__=="__main__":main()
