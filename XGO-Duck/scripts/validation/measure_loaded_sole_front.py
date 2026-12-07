"""Separate loss of contact at the front of a loaded foot from COM travel beyond its entire projected mesh."""
import argparse
import csv
import mujoco
import numpy as np
from screen_training_support_edge import ROOT,geometry,read,ForwardSupportFeedback

OUT=ROOT/"records/reports/getup-walk-zero-request"


def main(partial=False):
    ref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/ref["protocol"],ref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"]
    kin=ForwardSupportFeedback(m,np.array([m.jnt_qposadr[m.joint("robot/"+n).id] for n in names]),names)
    d=kin.data;rows=[]
    for case in sorted(OUT.glob("seed-*/receipt.json")):
        info=read(case)
        for role,req in info["capture_request_by_role"].items():
            if req["start"] is None:continue
            with np.load(case.parent/(role+".npz")) as z:a=z["measurements"];q=z["qpos"]
            start=np.flatnonzero(a[:,0]==req["start"])[0]
            d.qpos[:]=q[start-1];mujoco.mj_forward(m,d)
            f=d.xmat[kin.root].reshape(3,3)[:,0].copy();f[2]=0;f/=np.linalg.norm(f)
            for i in range(start-1,min(start+150,len(q))):
                if a[i,2]>.01:break
                d.qpos[:]=q[i];mujoco.mj_forward(m,d)
                edges=[];hulls=[]
                for side,(mesh,g) in enumerate(zip(kin.vertices,kin.geoms)):
                    if a[i,3+side]<.01:continue
                    pts=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                    deep=pts[pts[:,2]<=.001]
                    if len(deep):edges.append(float(max(deep@f)))
                    x=pts@f;front=max(x);near=pts[x>=front-.001]
                    hulls.append((front,float(min(near[:,2])),side))
                if not edges or not hulls:continue
                hull,gap,side=max(hulls,key=lambda item:item[0]);base=float(d.subtree_com[kin.root]@f)
                rows.append(dict(world=info["world"],seed=info["seed"],role=role,ms=(i-start+1)*4,
                    loaded_front_margin_mm=1000*(max(edges)-base),whole_loaded_mesh_margin_mm=1000*(hull-base),
                    foremost_foot=("left","right")[side],frontmost_band_height_mm=1000*gap))
    if not partial:assert len(list(OUT.glob("seed-*/receipt.json")))==6
    fn="loaded-sole-front-partial.csv" if partial else "loaded-sole-front.csv"
    with (OUT/fn).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(len(rows),[r for r in rows if r["world"]==133 and r["role"]=="zero-speed-walk" and r["ms"] in (240,320,400,480)])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");main(p.parse_args().partial)
