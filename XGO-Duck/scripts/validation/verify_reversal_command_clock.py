"""Read yaw independently from the state at each command boundary and inspect the intervention window."""
import csv
import json
from collections import defaultdict
import numpy as np
from compare_world216_entry import ROOT, verified


def vertical_rate(q, v):
    a,b,c,d=q[3:7]
    return np.dot([2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)],v[3:6])


def main():
    stage="getup-reversal-yaw-damping"
    out=ROOT/"records/reports"/stage
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    src=verified(ROOT/node["collection"],node["collection_sha256"])
    run=json.loads(src.read_bytes())
    signals=json.loads(verified(src.parent/"reversal-observer.json",run["reversal_observer_sha256"]).read_bytes())
    with (out/"corrected-targets.csv").open() as f:
        changes={(int(r["world"]),int(r["control"])):float(r["signed_right_hip_change_rad"]) for r in csv.DictReader(f)}
    max_error=0.
    samples=[]
    for role in run["late_fork"]:
        grouped=defaultdict(list)
        for r in signals:
            if r["role"]==role:
                grouped[r["control"]].append(r)
        checked=0
        for block in run["branches"][role]["chunks"]:
            if block["last"]<min(grouped) or block["first"]>max(grouped):
                continue
            with np.load(verified(src.parent/role/block["file"],block["sha256"])) as z:
                qpos,qvel=z["qpos"],z["qvel"]
                for i,k in enumerate(z["control"]):
                    for r in grouped.get(int(k),[]):
                        w=r["world"]
                        v=qvel[i,w]
                        yaw=vertical_rate(qpos[i,w],v)
                        err=abs(yaw-r["yaw_world"])
                        max_error=max(max_error,err)
                        assert err<2e-5,(role,k,w,yaw,r["yaw_world"])
                        checked+=1
                        if w in (176,223,404,428,677) and 385<=k<=415:
                            samples.append(dict(role=role,world=w,control=k,source_control=k-1,
                                world_yaw_rad_s=yaw,total_speed_rad_s=np.linalg.norm(v[3:6]),
                                left_mNms=r["left_nms"]*1000,right_mNms=r["right_nms"]*1000,
                                eligible=int(r["eligible"]),right_hip_change_rad=changes.get((w,k),0.) if role=="reversal-yaw-damping" else 0.))
        assert checked==sum(len(v) for v in grouped.values())
    with (out/"intervention-window.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=samples[0]);writer.writeheader();writer.writerows(samples)
    print("Observer yaw versus archived state, max absolute difference",max_error)


if __name__=="__main__":
    main()
