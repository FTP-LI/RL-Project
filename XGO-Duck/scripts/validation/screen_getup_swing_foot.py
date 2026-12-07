"""Measure where the unloaded sole would first touch during a forward support deficit."""
import csv
import mujoco
import numpy as np
from screen_training_support_edge import ROOT,BANK,read,geometry,ForwardSupportFeedback
OUT=ROOT/"records/reports/getup-knee-capacity-training"

def main():
    cfg=read(ROOT/"configs/experiments/getup_dwell_timing.json")
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"];addr=[model.jnt_qposadr[model.joint("robot/"+n).id] for n in names]
    kin=ForwardSupportFeedback(model,addr,names);d=kin.data
    with (BANK/"coverage.csv").open() as stream:bank=list(csv.DictReader(stream))
    rows=[];summary=[]
    for item in bank:
        seed,w=int(item["seed"]),int(item["world"])
        with np.load(BANK/f"seed-{seed}"/f"world-{w}.npz") as z:q=z["qpos"];a=z["measurements"]
        armed=False;times=[]
        for i in range(4,len(a)-5,5):
            k=int(a[i,0])+1
            if k<300:continue
            if a[i,3]<=.01 and min(a[i,4:6])>=.10 and abs(q[i,2]-.139158)<=.02 and a[i,7]<=15:armed=True
            loads=a[i,4:6];side=int(np.argmax(loads));swing=1-side
            if not armed or a[i,3]>.01 or loads[side]<.1 or loads[swing]>=.02 or a[i,7]>25:continue
            d.qpos[:]=q[i];mujoco.mj_differentiatePos(model,d.qvel,.004,q[i-1],q[i])
            mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
            forward=d.xmat[kin.root].reshape(3,3)[:2,0].copy();forward/=np.linalg.norm(forward)
            c=d.subtree_com[kin.root];demand=(c[:2]+d.subtree_linvel[kin.root,:2]*np.sqrt(c[2]/abs(model.opt.gravity[2])))@forward
            clouds=[mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g] for mesh,g in zip(kin.vertices,kin.geoms)]
            planted=clouds[side];contact=planted[planted[:,2]<=.001]
            if not len(contact):continue
            edge=(contact[:,:2]@forward).max();gap=1000*(demand-edge)
            if gap<=2:continue
            foot=clouds[swing];clearance=foot[:,2].min()
            footprint=foot[foot[:,2]<=clearance+.001];potential=(footprint[:,:2]@forward).max()
            rows.append(dict(seed=seed,world=w,control=k,terminal_slow_ms=item["slow_support_ms"],
                swing=("left","right")[swing],clearance_mm=1000*clearance,gap_from_support_mm=gap,
                projected_footprint_vs_support_mm=1000*(potential-edge),required_foot_advance_mm=max(0.,1000*(demand-potential))))
            times.append(k)
        consecutive=0;peak=0;last=-10
        for k in times:
            consecutive=consecutive+1 if k==last+1 else 1;peak=max(peak,consecutive);last=k
        summary.append(dict(seed=seed,world=w,terminal_slow_ms=item["slow_support_ms"],event_samples=len(times),
            longest_consecutive_ms=20*peak,first_control=times[0] if times else None))
    for name,data in (("swing-foot-screen.csv",rows),("swing-foot-worlds.csv",summary)):
        with (OUT/name).open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=data[0]);writer.writeheader();writer.writerows(data)
    print([(r["world"],r["longest_consecutive_ms"]) for r in summary if r["event_samples"]])
if __name__=="__main__":main()
