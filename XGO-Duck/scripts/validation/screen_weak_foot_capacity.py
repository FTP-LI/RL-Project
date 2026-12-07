"""Replay two fixed prediction horizons on training trajectories and the original slew envelope."""
import csv
import mujoco
import numpy as np
from getup_weak_foot_load import WeakFootLoad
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
        law=WeakFootLoad(ForwardSupportFeedback(m,addr,names),names,addr)
        count=0;usable=0;first=None;peak=0
        for i in range(4,len(q)-5,5):
            k=int(a[i,0])+1
            if k<300:continue
            v=np.zeros(m.nv);mujoco.mj_differentiatePos(m,v,.004,q[i-1],q[i])
            hip=law.read(q[i],v,a[i,3:6])
            if hip is None:continue
            def capacity(event):
                j,offset,gap,jac=event;prior=targets[k-entry-1,j];original=targets[k-entry,j]
                lo,hi=cfg["environment"]["joint_limits"][j]
                delta=np.clip(original+offset,max(lo,prior-.04),min(hi,prior+.04))-original
                return abs(delta),-delta*jac*1000
            count+=1
            delta,reduction=capacity(hip)
            if delta>3e-5 and reduction>0:
                usable+=1;peak=max(peak,reduction)
                if first is None:first=k
        rows.append(dict(seed=seed,world=w,terminal_stable_ms=rec["slow_support_ms"],geometric_opportunities=count,
            knee_available=usable,first_knee=first,max_estimated_down_mm=peak))
    with (OUT/"training-weak-foot-availability.csv").open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    for r in rows:
        if r["knee_available"]:print(r)
if __name__=="__main__":main()
