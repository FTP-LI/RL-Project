"""Separate delivered target changes, measured joint angles and trunk angular velocity."""
import csv
import json
import sys

import numpy as np
from check_getup_early_blend_timing import ROOT,checked
from roll_metrics import rotation

def main(stage):
    report=ROOT/"records/reports"/stage
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    src=checked(ROOT/node["collection"],node["collection_sha256"])
    meta=json.loads(src.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    journal=json.loads(checked(src.parent/"standing-transfer.json",meta["standing_transfer_sha256"]).read_bytes())
    roles=cfg["standing_pair"]["roles"][1:]
    indices=[cfg["walking"]["joint_names"].index(s+"_knee") for s in ("left","right")]
    worlds=[176,223,404,677]
    with (report/"terminal-components.csv").open() as f:
        scores={(r["role"],int(r["world"])):r for r in csv.DictReader(f)}
    with (report/"history-delivery.csv").open() as f:
        delivery={(r["role"],int(r["world"]),int(r["control"])):int(r["delivered"]) for r in csv.DictReader(f)}
    obs={(p["role"],p["world"],p["control"]):p for p in journal}
    assert meta["late_control"]==392
    rows=[]
    for role in roles:
        data=[]
        for p in meta["branches"][role]["chunks"]:
            if p["last"]<392 or p["first"]>550:continue
            with np.load(checked(src.parent/role/p["file"],p["sha256"])) as z:
                mask=(z["control"]>=392)&(z["control"]<=550)
                data.append({n:z[n][mask][:,worlds] for n in ("quaternion","angular_velocity","joint_positions")})
        arrays={n:np.concatenate([a[n] for a in data]) for n in data[0]}
        if role==roles[0]:
            common={n:v[0].copy() for n,v in arrays.items()}
        for n in arrays:arrays[n][0]=common[n]
        R=rotation(arrays["quaternion"])
        forward=R[...,:2,0].copy()
        forward/=np.maximum(np.linalg.norm(forward,axis=-1,keepdims=True),1e-9)
        # Rotation must be applied before flattening the heading vector.
        omega=arrays["angular_velocity"]
        global_rate=np.einsum("...ij,...j->...i",R,omega)
        side=np.stack((-forward[...,1],forward[...,0]),axis=-1)
        roll=(global_rate[...,:2]*forward).sum(-1)
        pitch=(global_rate[...,:2]*side).sum(-1)
        yaw=global_rate[...,2]
        speed=np.linalg.norm(omega,axis=-1)
        np.testing.assert_allclose(speed,np.sqrt(roll**2+pitch**2+yaw**2),atol=5e-6)
        assert speed.shape==(159,len(worlds))
        for i,w in enumerate(worlds):
            assert int((speed[9:,i]>1).sum())==int(scores[role,w]["speed_fails"])
            for j,k in enumerate(range(392,426)):
                key=role,w,k
                r=obs.get(key)
                row=dict(role=role,world=w,control=k,trigger=int(r["gap_trigger"]) if r else "",
                         replaced=int(r["history_replaced"]) if r else "",held=int(r.get("held",False)) if r else "",
                         delivered=delivery.get(key,0),roll_rad_s=roll[j,i],pitch_rad_s=pitch[j,i],
                         yaw_rad_s=yaw[j,i],speed_rad_s=speed[j,i])
                for s,idx in zip(("left","right"),indices):
                    row[s+"_gap_rad"]=abs(r["standing_target"][idx]-r["actual"][idx]) if r else ""
                    row[s+"_sent_rad"]=r["actual"][idx] if r else ""
                    row[s+"_angle_rad"]=arrays["joint_positions"][j,i,idx]
                rows.append(row)
            first=np.flatnonzero(speed[9:,i]>1)
            if len(first):
                j=first[0]+9
                print(role,w,'first',j+392,'roll/pitch/yaw',np.round([roll[j,i],pitch[j,i],yaw[j,i]],3))
    if stage=="getup-standing-knee-carry":
        with (report/"motion.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return rows

if __name__=="__main__":main(sys.argv[1])
