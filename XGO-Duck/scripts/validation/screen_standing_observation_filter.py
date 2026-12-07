"""Screen a causal gyro/gravity estimate at the fixed standing decision, with physical labels."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
FIXED=(152,176,223,297,404,428,439,677)


def checked(path,digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    return path


def unit(value):
    return value/np.maximum(np.linalg.norm(value,axis=-1,keepdims=True),1e-12)


def main():
    project=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    detail=[];summary=[]
    for key in ("getup_settled_target","getup_reversal_yaw_damping"):
        n=project[key]
        file=checked(ROOT/n["collection"],n["collection_sha256"])
        source=json.loads(file.read_bytes())
        cfg=json.loads(checked(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
        gate=cfg["sequence"]["controller"]
        max_tilt=gate["observed_tilt_max_deg"];max_speed=gate["observed_angular_speed_max_rad_s"]
        dt=cfg["environment"]["criteria"]["step_dt"]
        first=550-gate["standing_dwell_controls"]+1
        out=ROOT/"records/reports"/key.replace("_","-")
        with (out/"world-results.csv").open() as f:
            scores={(r["role"],int(r["world"])):r for r in csv.DictReader(f)}
        for role,b in source["branches"].items():
            folder=file.parent/role
            with np.load(checked(folder/"pre-roll-standing.npz",b["standing_sha256"])) as z:
                obs=z["actor_input"][400:451,:,:6].astype(float) # controls 500..550
                actual_mode=z["mode"][450]==1
            gyro=obs[:,:,:3];g=unit(obs[:,:,3:6])
            smoothed=g.copy()
            gain=1-np.exp(-dt/.1)
            for i in range(1,len(g)):
                # A world-fixed gravity vector rotates oppositely to the body frame.
                pred=unit(smoothed[i-1]-dt*np.cross(gyro[i-1],smoothed[i-1]))
                smoothed[i]=unit((1-gain)*pred+gain*g[i])
            take=slice(first-500,None)
            rates=np.linalg.norm(gyro[take],axis=2)
            angles=[np.degrees(np.arccos(np.clip(-v[take,:,2],-1,1))) for v in (g,smoothed)]
            votes=[((a<=max_tilt)&(rates<=max_speed)).all(axis=0) for a in angles]
            measured,estimate=votes
            np.testing.assert_array_equal(measured,actual_mode)
            physical=np.array([bool(int(scores[role,w]["terminal"])) for w in range(len(measured))])
            gains=estimate&~measured;loss=measured&~estimate
            for w in FIXED:
                detail.append(dict(stage=key,role=role,world=w,physical_three_seconds=int(physical[w]),
                                   measured_admits=int(measured[w]),estimate_admits=int(estimate[w]),
                                   peak_measured_tilt_deg=angles[0][:,w].max(),peak_estimated_tilt_deg=angles[1][:,w].max(),
                                   peak_measured_speed_rad_s=rates[:,w].max()))
            summary.append(dict(stage=key,role=role,scene_count=len(measured),
                                newly_admitted_and_physical=int((gains&physical).sum()),
                                newly_admitted_without_terminal=int((gains&~physical).sum()),
                                removed_and_physical=int((loss&physical).sum()),removed_without_terminal=int((loss&~physical).sum())))
    out=ROOT/"records/reports/full-motion-training-plan"
    for filename,rows in (("standing-observation-filter-screen.csv",summary),("standing-observation-filter-fixed.csv",detail)):
        with (out/filename).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(summary)
    print([r for r in detail if r["estimate_admits"]!=r["measured_admits"]])

if __name__=="__main__":
    main()
