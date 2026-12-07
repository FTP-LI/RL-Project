"""Test a causal standing-entry forecast against the recorded 25-control blend in two releases."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def forecast_tilt(view,seconds):
    g=view[3:6].astype(float)
    g/=np.linalg.norm(g)
    omega=view[:3].astype(float)
    speed=np.linalg.norm(omega)
    normal=omega/max(speed,1e-12)
    theta=-speed*seconds
    rotated=g*np.cos(theta)+np.cross(normal,g)*np.sin(theta)+normal*(normal@g)*(1-np.cos(theta))
    return float(np.rad2deg(np.arccos(np.clip(-rotated[2],-1,1))))


def main():
    out=Path("records/reports/getup-first-pitch-packet")
    rows=[]
    for stage in ("getup-pitch-hold-development","getup-first-pitch-packet"):
        src=Path("records/evaluations")/stage
        cfg=json.loads((src/"protocol.json").read_bytes())
        col=json.loads((src/"collection.json").read_bytes())
        n=cfg["upright_transfer"]["blend_controls"]
        dt=cfg["environment"]["criteria"]["step_dt"]
        entries=json.loads((src/"standing-transfer.json").read_bytes())
        with (Path("records/reports")/stage/"world-results.csv").open() as f:
            success={(x["role"],int(x["world"])):int(x["complete"]) for x in csv.DictReader(f)}
        for role in ("first-support-a","first-support-b","predictive-pitch"):
            path=src/role/"pre-roll-standing.npz"
            assert hashlib.sha256(path.read_bytes()).hexdigest()==col["branches"][role]["standing_sha256"]
            with np.load(path) as z:inputs=z["actor_input"]
            for r in entries:
                k,w=r["control"],r["world"]
                if r["role"]!=role or k!=r["first"] or role!="first-support-a" and k<=col["late_control"]:
                    continue
                views=inputs[k-100:k-100+n+1,w]
                predicted=forecast_tilt(views[0],dt*n)
                angle=np.degrees(np.arccos(np.clip(-views[:,5]/np.linalg.norm(views[:,3:6],axis=1),-1,1)))
                assert abs(angle[0]-r["observed_tilt_deg"])<1e-3
                limit=cfg["upright_transfer"]["tilt_deg"]
                rows.append(dict(stage=stage,role=role,world=w,entry=k,complete=success[role,w],
                                 observed_entry_tilt=angle[0],forecast_end_tilt=predicted,observed_end_tilt=angle[-1],
                                 max_during_blend=angle.max(),forecast_exceeds=int(predicted>limit),
                                 observed_end_exceeds=int(angle[-1]>limit)))
    with (out/"blend-end-forecast.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for stage in sorted(set(r["stage"] for r in rows)):
        flagged=[(r["role"],r["world"],r["complete"],r["observed_end_exceeds"]) for r in rows if r["stage"]==stage and r["forecast_exceeds"]]
        print(stage,flagged)


if __name__=="__main__":
    main()
