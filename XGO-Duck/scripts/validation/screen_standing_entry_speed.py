"""At each recorded first standing handoff, compare a two-sample forecast with the next observed speed."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    root=Path.cwd()
    stage="getup-pitch-hold-development"
    src=root/"records/evaluations"/stage
    out=root/"records/reports"/stage
    col=json.loads((src/"collection.json").read_bytes())
    data=(src/"standing-transfer.json").read_bytes()
    assert hashlib.sha256(data).hexdigest()==col["standing_transfer_sha256"]
    entries=json.loads(data)
    with (out/"world-results.csv").open() as f:
        passed={(r["role"],int(r["world"])):int(r["complete"]) for r in csv.DictReader(f)}
    rows=[]
    threshold=[]
    for role in ("first-support-a","first-support-b","predictive-pitch"):
        path=src/role/"pre-roll-standing.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==col["branches"][role]["standing_sha256"]
        with np.load(path) as z:
            inputs=z["actor_input"]
        for k in range(380,394):
            view=inputs[k-100,677]
            gravity=view[3:6]
            tilt=np.rad2deg(np.arccos(np.clip(-gravity[2]/np.linalg.norm(gravity),-1,1)))
            threshold.append(dict(role=role,world=677,control=k,tilt_deg=tilt,speed_rad_s=np.linalg.norm(view[:3])))
        for r in entries:
            if r["role"]!=role or r["first"]!=r["control"]:
                continue
            k=r["control"]
            w=r["world"]
            # The repeat branches restore the common first-repeat prefix at 365.
            if role!="first-support-a" and k<=col["late_control"]:
                continue
            views=inputs[k-101:k-98,w,:6]
            speed=np.linalg.norm(views[:,:3],axis=1)
            current=views[1,3:6]
            tilt=np.rad2deg(np.arccos(np.clip(-current[2]/np.linalg.norm(current),-1,1)))
            assert abs(speed[1]-r["observed_speed"])<1e-5 and abs(tilt-r["observed_tilt_deg"])<1e-3
            projected=2*speed[1]-speed[0]
            rows.append(dict(role=role,world=w,complete=passed[role,w],first=k,tilt_deg=tilt,
                             before=speed[0],current=speed[1],projected_next=projected,
                             recorded_next=speed[2],would_delay=int(projected>1),observed_next_overspeed=int(speed[2]>1)))
    with (out/"scene677-entry-window.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=threshold[0]);writer.writeheader();writer.writerows(threshold)
    with (out/"first-standing-entry-speed.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for role in ("first-support-a","first-support-b","predictive-pitch"):
        print(role,[(r["world"],r["complete"],round(float(r["projected_next"]),3),round(float(r["recorded_next"]),3)) for r in rows if r["role"]==role and r["would_delay"]])


if __name__=="__main__":
    main()
