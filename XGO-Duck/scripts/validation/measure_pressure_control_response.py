"""Track the realized pressure center, 2D capture position and trunk response after the first admissible command."""
import argparse,csv
import numpy as np
import mujoco
from screen_training_support_edge import ROOT,geometry,read

OUT=ROOT/"records/reports/getup-pressure-share"


def main(partial=False,planar=False,patch=False):
    planar=planar or patch
    folder=OUT.with_name("getup-pressure-patch") if patch else OUT.with_name("getup-pressure-planar") if planar else OUT
    candidate="contact-patch-pressure" if patch else "planar-pressure-share" if planar else "pressure-share"
    ref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/ref["protocol"],ref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(m);body=m.body("robot/trunk_base").id
    cases=sorted(folder.glob("seed-*/receipt.json"));rows=[]
    if not partial:assert len(cases)==6
    for case in cases:
        info=read(case);k=info["fork_control"]
        with np.load(case.parent/(candidate+".npz")) as z:changes=z["changes"]
        if not len(changes) and (not planar or k==550):continue
        for role in ("original-a","original-b",candidate):
            with np.load(case.parent/(role+".npz")) as z:q=z["qpos"];a=z["measurements"]
            with np.load(case.parent/(role+"-solved-points.npz")) as z:p=z["points"];offset=z["offsets"]
            begin=np.flatnonzero(a[:,0]==k)[0];d.qpos[:]=q[begin-1];mujoco.mj_forward(m,d)
            front=d.xmat[body].reshape(3,3)[:,0].copy();front[2]=0;front/=np.linalg.norm(front)
            axes=np.stack([front,np.cross([0.,0.,1.],front)]);origin=axes@d.subtree_com[body]
            for j in range(min(201,len(offset)-1)):
                i=begin+j;frame=p[offset[j]:offset[j+1]]
                d.qpos[:]=q[i];mujoco.mj_differentiatePos(m,d.qvel,.004,q[i-1],q[i]);mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
                c=d.subtree_com[body];v=axes@d.subtree_linvel[body];xc=axes@c+v*np.sqrt(c[2]/abs(m.opt.gravity[2]))
                row=dict(world=info["world"],seed=info["seed"],role=role,ms=4*(j+1),head_bw=a[i,2],left_bw=a[i,3],right_bw=a[i,4],tilt_deg=a[i,6],
                    forward_speed=v[0],lateral_speed=v[1],forward_travel_mm=1000*((axes@c)[0]-origin[0]),
                    lateral_travel_mm=1000*((axes@c)[1]-origin[1]),cop_minus_capture_forward_mm="",cop_minus_capture_lateral_mm="",
                    cop_forward_mm="",max_loaded_forward_margin_mm="")
                if len(frame) and sum(frame[:,4])>=.10:
                    x=frame[:,1:4]@axes.T;center=np.average(x,axis=0,weights=frame[:,4])
                    row.update(cop_forward_mm=1000*(center[0]-origin[0]),cop_minus_capture_forward_mm=1000*(center[0]-xc[0]),
                        cop_minus_capture_lateral_mm=1000*(center[1]-xc[1]),max_loaded_forward_margin_mm=1000*(max(x[:,0])-(axes@c)[0]))
                rows.append(row)
    if rows:
        with (folder/("pressure-and-body"+("-partial" if partial else "")+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(len(rows),"aligned frames")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--partial",action="store_true");parser.add_argument("--planar",action="store_true");parser.add_argument("--patch",action="store_true");main(**vars(parser.parse_args()))
