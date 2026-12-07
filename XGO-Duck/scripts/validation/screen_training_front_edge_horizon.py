"""Replay two fixed prediction horizons on training trajectories and the original slew envelope."""
import csv
import mujoco
import numpy as np
from getup_front_edge_hip import FrontEdgeHip
from screen_training_support_edge import ROOT,BANK,OUT,read,geometry,ForwardSupportFeedback

def main():
    nodes=read(ROOT/"project.json")["goal_execution"];node=nodes["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"];addr=np.array([m.jnt_qposadr[m.joint("robot/"+n).id] for n in names])
    with (BANK/"coverage.csv").open() as f:cases=list(csv.DictReader(f))
    rows=[]
    for rec in cases:
        seed,w=int(rec["seed"]),int(rec["world"]);entry=int(rec["entry"])
        with np.load(BANK/f"seed-{seed}"/f"world-{w}.npz") as z:
            a=z["measurements"];q=z["qpos"];targets=z["targets"]
        assert len(targets)==551-entry
        for factor in (1.,1.5):
            law=FrontEdgeHip(ForwardSupportFeedback(m,addr,names),names,addr,horizon_scale=factor)
            first=None;available=None;changed=0
            for i in range(4,len(q)-5,5):
                k=int(a[i,0])+1
                if k<300:continue
                v=np.zeros(m.nv);mujoco.mj_differentiatePos(m,v,.004,q[i-1],q[i])
                event=law.read(q[i],v,a[i,3:6])
                if event is None:continue
                j,offset,gap,jac=event;prior=targets[k-entry-1,j];original=targets[k-entry,j]
                if first is None:first=k
                lo,hi=cfg["environment"]["joint_limits"][j]
                delta=np.clip(original+offset,max(lo,prior-.04),min(hi,prior+.04))-original
                if abs(delta)>3e-5:
                    changed+=1
                    if available is None:available=k
            rows.append(dict(seed=seed,world=w,terminal_stable_ms=rec["slow_support_ms"],horizon_scale=factor,
                first_trigger=first,first_deliverable=available,deliverable_controls=changed))
    with (OUT/"training-edge-horizon-screen.csv").open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    for r in rows:
        if r["world"] in (47,109,121,174):print(r)
if __name__=="__main__":main()
