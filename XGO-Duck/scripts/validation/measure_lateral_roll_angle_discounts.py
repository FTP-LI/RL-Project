"""Separate missing ground contact and lateral tilt in the recorded forward-roll angle score."""
import csv
import json
from pathlib import Path
import numpy as np
from roll_metrics import progress

ROOT=Path(__file__).resolve().parents[2]
STAGE="roll-entry-lateral-response"
ARMS=("original-a","original-b","lateral-median")


def main():
    src=ROOT/"records/evaluations/online-route-with-entry-receipts"
    role="selected-repeat"
    col=json.loads((src/"collection.json").read_bytes())
    block,=(r for r in col["branches"][role]["chunks"] if r["first"]<=600<=r["last"])
    with np.load(src/role/block["file"]) as z:
        ix=np.flatnonzero(z["control"]==600).item()
        original_q=z["qpos"][ix,:,3:7]
        original_contact=z["ground_contact"][ix]
    rows=[];peaks=[]
    for arm in ARMS:
        folder=ROOT/"records/evaluations"/STAGE/role/arm
        r=json.loads((folder/"result.json").read_bytes())
        with np.load(folder/"paired-motion.npz") as z:
            ws=z["worlds"]
            q=np.concatenate([original_q[None,ws],z["qpos"][:,:,3:7]])
            ground=np.concatenate([original_contact[None,ws],z["ground_contact"]]).astype(bool)
            states=np.r_[600,z["state"]]
        actual,supported,rot=progress(dict(quaternion=q,ground_contact=ground))
        delta=np.diff(actual,axis=0,prepend=actual[:1])
        forward=np.maximum(delta,0)
        # Allocate all unsupported positive rotation to the airborne term. Apply
        # the scorer's continuous lateral factor only to samples with contact.
        t=np.clip((.866-np.abs(rot[:,:,2,1]))/(.866-.5),0,1)
        airborne=np.cumsum(forward*(~ground),axis=0)
        tilted=np.cumsum(forward*ground*(1-t*t*(3-2*t)),axis=0)
        np.testing.assert_allclose(actual-supported,airborne+tilted,atol=1e-10)
        geom,sup,air,lat=map(np.rad2deg,(actual,supported,airborne,tilted))
        for j,w in enumerate(ws):
            for i,k in enumerate(states):
                row=dict(arm=arm,world=w,state=k,geometric_deg=geom[i,j],supported_deg=sup[i,j],
                         airborne_discount_deg=air[i,j],lateral_discount_deg=lat[i,j],
                         admitted=int(w in r["admitted"]))
                rows.append(row)
            # Fixed 2-second window includes takeoff, head contact and the first return to the feet.
            i=int(np.argmax(sup[states<=700,j]))
            peaks.append(dict(arm=arm,world=w,peak_state=states[i],peak_supported_deg=sup[i,j],
                              geometric_deg=geom[i,j],airborne_discount_deg=air[i,j],
                              lateral_discount_deg=lat[i,j],admitted=int(w in r["admitted"])))
    out=ROOT/"records/reports"/STAGE
    out.mkdir(exist_ok=True,parents=True)
    for name,data in (("angle-discounts.csv",rows),("first-two-second-peaks.csv",peaks)):
        with (out/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=data[0]);writer.writeheader();writer.writerows(data)
    print([(r["world"],round(r["peak_supported_deg"],1),r["admitted"]) for r in peaks if r["arm"]==ARMS[-1]])


if __name__=="__main__":
    main()
