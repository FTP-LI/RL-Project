"""Decompose measured angular speed at the fixed-eight standing gate in heading-aligned axes."""
import csv
import json
from pathlib import Path

import numpy as np
from roll_metrics import rotation
from classify_online_roll_failures import checked

ROOT=Path(__file__).resolve().parents[2]
FIXED=(152,176,223,297,404,428,439,677)


def main():
    key="getup_reversal_yaw_damping"
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][key]
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    source=checked(ROOT/node["collection"],node["collection_sha256"])
    branches=json.loads(source.read_bytes())["branches"]
    limit=cfg["environment"]["criteria"]["angular_speed_max_rad_s"]
    scores=ROOT/"records/reports/getup-reversal-yaw-damping/terminal-components.csv"
    with scores.open() as f:
        formal={(r["role"],int(r["world"])):r for r in csv.DictReader(f)}
    rows=[];summary=[]
    for arm in ("first-support-a","first-support-b","reversal-yaw-damping"):
        arrays=[]
        for part in branches[arm]["chunks"]:
            if part["last"]<380 or part["first"]>550:continue
            with np.load(checked(source.parent/arm/part["file"],part["sha256"])) as z:
                mask=(z["control"]>=380)&(z["control"]<=550)
                q=z["quaternion"][mask][:,FIXED]
                omega=z["angular_velocity"][mask][:,FIXED]
                R=rotation(q)
                world=np.einsum("...ij,...j->...i",R,omega)
                forward=R[...,:2,0]
                forward=forward/np.linalg.norm(forward,axis=-1,keepdims=True)
                lateral=np.stack((-forward[...,1],forward[...,0]),axis=-1)
                components=np.stack(((world[...,:2]*forward).sum(-1),(world[...,:2]*lateral).sum(-1),world[...,2]),axis=-1)
                np.testing.assert_allclose(np.linalg.norm(components,axis=-1),np.linalg.norm(omega,axis=-1),atol=5e-6)
                arrays.append(components)
        signal=np.concatenate(arrays)
        assert len(signal)==171
        for i,w in enumerate(FIXED):
            if (arm,w) not in formal:continue
            item=formal[arm,w]
            for j,(roll,pitch,yaw) in enumerate(signal[:,i]):
                rows.append(dict(arm=arm,world=w,step=j+380,roll_rad_s=roll,pitch_rad_s=pitch,yaw_rad_s=yaw,
                                 horizontal_speed_rad_s=np.hypot(roll,pitch),speed_rad_s=np.linalg.norm(signal[j,i])))
            terminal=signal[21:,i]
            bad=np.linalg.norm(terminal,axis=1)>limit
            assert int(bad.sum())==int(item["speed_fails"])
            index=np.flatnonzero(bad)
            k=int(index[0]) if len(index) else None
            summary.append(dict(arm=arm,world=w,first_speed_miss=401+k if k is not None else "",
                total_misses=int(bad.sum()),horizontal_alone_above_limit=int((np.linalg.norm(terminal[:,:2],axis=1)>limit).sum()),
                roll_at_miss=terminal[k,0] if k is not None else "",pitch_at_miss=terminal[k,1] if k is not None else "",
                yaw_at_miss=terminal[k,2] if k is not None else "",terminal=int(item["terminal"])))
    out=ROOT/"records/reports/getup-standing-rotation-axes"
    out.mkdir(exist_ok=True,parents=True)
    for name,data in (("rotation-samples.csv",rows),("speed-gate.csv",summary)):
        with (out/name).open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=data[0]);wr.writeheader();wr.writerows(data)
    for r in summary:
        if r["world"] in (176,677):print(r)


if __name__=="__main__":
    main()
