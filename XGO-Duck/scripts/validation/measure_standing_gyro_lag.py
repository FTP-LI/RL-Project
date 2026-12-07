"""Measure observation lag from the saved sensor/physics time series without fitting a controller."""
import argparse
import csv
import json
import numpy as np
from compare_world216_entry import ROOT, verified


def main(stage):
    out=ROOT/"records/reports"/stage
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    path=verified(ROOT/node["collection"],node["collection_sha256"])
    col=json.loads(path.read_bytes())
    scores=[]
    ids=[145,176,218,223,235,404,419,428,677]
    for role in col["late_fork"]:
        branch=col["branches"][role];sub=path.parent/role
        with np.load(verified(sub/"pre-roll-standing.npz",branch["standing_sha256"])) as z:
            x=z["actor_input"][:,ids,:3]
        physical={}
        for c in branch["chunks"]:
            if c["last"]<370 or c["first"]>440:continue
            with np.load(verified(sub/c["file"],c["sha256"])) as z:
                take=(z["control"]>=370)&(z["control"]<=440)
                physical.update(zip(z["control"][take],z["angular_velocity"][take][:,ids]))
        for lo,hi in ((380,400),(401,420),(421,440)):
            times=np.arange(lo,hi+1)
            observed=x[times-100]
            for lag in range(4):
                actual=np.stack([physical[k-lag] for k in times])
                rms=np.sqrt(np.mean((observed-actual)**2,axis=(0,2)))
                for j,w in enumerate(ids):
                    scores.append(dict(role=role,world=w,first_step=lo,last_step=hi,lag_ms=lag*20,axis_rmse_rad_s=rms[j]))
    with (out/"gyro-lag.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=scores[0]);writer.writeheader();writer.writerows(scores)
    for role in col["late_fork"]:
        for w in (176,223,677):
            pts=[r for r in scores if r["role"]==role and r["world"]==w and r["first_step"]==401]
            best=min(pts,key=lambda r:r["axis_rmse_rad_s"])
            print(role,w,best["lag_ms"],round(float(pts[0]["axis_rmse_rad_s"]),4),round(float(best["axis_rmse_rad_s"]),4))


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("stage");main(a.parse_args().stage)
