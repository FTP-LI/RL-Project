"""Measure where the airborne sole would first touch under a vertical translation at its current orientation."""
import argparse
import csv
import numpy as np
import mujoco
from screen_training_support_edge import ROOT,geometry,read,ForwardSupportFeedback

OUT=ROOT/"records/reports/getup-walk-zero-request"


def main(partial=False):
    ref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/ref["protocol"],ref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"]
    kin=ForwardSupportFeedback(m,np.array([m.jnt_qposadr[m.joint("robot/"+n).id] for n in names]),names)
    d=kin.data;rows=[]
    for folder in sorted(OUT.glob("seed-*-world-*")):
        if not (folder/"receipt.json").exists():continue
        receipt=read(folder/"receipt.json")
        for role,request in receipt["capture_request_by_role"].items():
            if request["start"] is None:continue
            with np.load(folder/(role+".npz")) as z:q=z["qpos"];a=z["measurements"]
            start=int(np.flatnonzero(a[:,0]==request["start"])[0])
            d.qpos[:]=q[start-1];mujoco.mj_forward(m,d)
            forward=d.xmat[kin.root].reshape(3,3)[:,0].copy();forward[2]=0;forward/=np.linalg.norm(forward)
            for i in range(start,min(start+250,len(q))):
                if a[i,2]>.01:break
                d.qpos[:]=q[i];mujoco.mj_differentiatePos(m,d.qvel,.004,q[i-1],q[i])
                mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
                c=d.subtree_com[kin.root];v=float(d.subtree_linvel[kin.root]@forward)
                for side,(mesh,g) in enumerate(zip(kin.vertices,kin.geoms)):
                    if a[i,3+side]>=.01 or a[i,4-side]<.10:continue
                    points=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                    gap=points[:,2].min()
                    if gap<=.002:continue
                    first=points[points[:,2]<=gap+.001]
                    front=float(np.max(first@forward))
                    margin=front-float(c@forward)
                    rows.append(dict(seed=receipt["seed"],world=receipt["world"],role=role,foot=("left","right")[side],
                        ms=(i-start+1)*4,sole_gap_mm=1000*gap,tilt_deg=a[i,6],
                        vertical_touch_margin_mm=1000*margin,projected_touch_margin_mm=1000*(margin-v*np.sqrt(c[2]/abs(m.opt.gravity[2])))))
    if not partial:assert len(list(OUT.glob("seed-*/receipt.json")))==6
    path=OUT/("swing-touch-reach-partial.csv" if partial else "swing-touch-reach.csv")
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for role in ("original-a","original-b","zero-speed-walk"):
        r=[v for v in rows if v["world"]==133 and v["role"]==role and v["foot"]=="left"]
        if r:print(role,len(r),r[0],r[-1])


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--partial",action="store_true");main(parser.parse_args().partial)
