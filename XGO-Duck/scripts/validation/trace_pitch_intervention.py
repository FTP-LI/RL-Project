"""Align measured loads and pre-command angular velocity with verified target changes."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def verified_json(path, checksum=None):
    data = path.read_bytes()
    if checksum:
        assert hashlib.sha256(data).hexdigest() == checksum
    return json.loads(data)


def main():
    root = Path.cwd()
    stage = "getup-pitch-hold-development"
    src = root/"records/evaluations"/stage
    out = root/"records/reports"/stage
    gate = verified_json(out/"target-verdict.json")
    ledger = verified_json(src/"collection.json", gate["collection_sha256"])
    doses = verified_json(src/"pitch-warnings.json", ledger["pitch_warnings_sha256"])
    loads = verified_json(src/"settled-leg-adjustment.json", ledger["adjustment_sha256"])
    index = {(v["role"],v["world"],v["control"]):v for v in loads}
    warnings = {(v["role"],v["world"],v["control"]):v for v in doses}
    rows = []
    roles = ("first-support-a","first-support-b","predictive-pitch")
    worlds = [176,404,677]
    for role in roles:
        for part in ledger["branches"][role]["chunks"]:
            lo,hi = max(380,part["first"]),min(415,part["last"])
            if lo>hi:
                continue
            path = src/role/part["file"]
            assert hashlib.sha256(path.read_bytes()).hexdigest()==part["sha256"]
            with np.load(path) as z:
                ticks=z["control"]
                omega=z["angular_velocity"][:,worlds]
            for i,state in enumerate(ticks):
                if not lo<=state<=hi:
                    continue
                k=int(state)
                for j,w in enumerate(worlds):
                    load=index.get((role,w,k))
                    if load is None:
                        continue
                    head=load["head_bw"]
                    left,right=load["foot_load_bw"]
                    warn=warnings.get((role,w,k))
                    dose=warn if role==roles[-1] else None
                    body=omega[i,j]
                    rows.append(dict(role=role,world=w,state=int(state),command=k,
                                     roll_rad_s=body[0],pitch_rad_s=body[1],yaw_rad_s=body[2],speed_rad_s=np.linalg.norm(body),
                                     head_bw=head,left_bw=left,right_bw=right,
                                     endpoint_load_ok=int(head<=.01 and min(left,right)>=.1),
                                     predicted_pitch_if_actionable=warn["predicted_pitch"] if warn else "",
                                     requested_torque_Nm=dose["torque_Nm"] if dose else "",
                                     target_change_rad=dose["peak_target_delta_rad"] if dose else 0))
    assert len({(r["role"],r["world"],r["command"]) for r in rows})==len(rows)
    with (out/"before-pitch-command.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for w in worlds:
        vals=[r for r in rows if r["role"]==roles[-1] and r["world"]==w and r["target_change_rad"]]
        print(w,"first corrected packet in window",vals[0]["command"] if vals else None)
    for r in rows:
        if r["world"]==176 and r["state"]==399 or r["world"]==677 and r["role"]==roles[-1] and 394<=r["command"]<=402:
            print(r["role"],r["world"],r["command"],round(r["pitch_rad_s"],3),round(r["left_bw"],3),round(r["right_bw"],3))


if __name__=="__main__":
    main()
