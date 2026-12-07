"""Relate the recorded normal-force distribution to geometry, COM and individual foot motion."""
import argparse
import csv
import numpy as np
import mujoco
from screen_training_support_edge import ROOT,geometry,read,ForwardSupportFeedback

OUT=ROOT/"records/reports/getup-loaded-contact-motion"


def main(partial=False):
    ref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/ref["protocol"],ref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"]
    kin=ForwardSupportFeedback(m,np.array([m.jnt_qposadr[m.joint("robot/"+n).id] for n in names]),names);d=kin.data
    rows=[];summary=[]
    cases=sorted(OUT.glob("original-*/seed-*/receipt.json"))
    if not partial:assert len(cases)==8
    for receipt in cases:
        case=receipt.parent;role=case.parent.name;info=read(receipt)
        with np.load(case/"transfer.npz") as z:a=z["measurements"];q=z["qpos"]
        with np.load(case/"solved-points.npz") as z:ctrl=z["control"];offset=z["offsets"];pts=z["points"]
        idx=np.flatnonzero(a[:,0]>=300)
        np.testing.assert_array_equal(ctrl,a[idx,0]);assert len(offset)==len(idx)+1 and offset[-1]==len(pts)
        good=(a[:,0]>=300)&(a[:,3]<=.01)&(a[:,4:6].min(1)>=.10)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)
        anchors=np.flatnonzero(np.convolve(good.astype(int),np.ones(5,int),"valid")==5)+4
        record=dict(role=role,seed=info["seed"],world=info["world"],anchor_control="",first_mesh_cross_ms="",pressure_at_cross_mm="",mesh_at_cross_mm="")
        summary.append(record)
        if not len(anchors):continue
        first=anchors[0];record["anchor_control"]=int(a[first,0])
        d.qpos[:]=q[first];mujoco.mj_forward(m,d)
        f=d.xmat[kin.root].reshape(3,3)[:,0].copy();f[2]=0;f/=np.linalg.norm(f)
        run=0;window=[]
        for i in range(first,min(len(q),first+251)):
            if a[i,3]>.01:break
            h=i-idx[0];frame=pts[offset[h]:offset[h+1]]
            d.qpos[:]=q[i];mujoco.mj_differentiatePos(m,d.qvel,.004,q[i-1],q[i]);mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
            com=float(d.subtree_com[kin.root]@f);speed=float(d.subtree_linvel[kin.root]@f)
            counts=[];fronts=[];pressure=[]
            for side,(mesh,g) in enumerate(zip(kin.vertices,kin.geoms)):
                cloud=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                p=frame[frame[:,0]==2+side];load=p[:,4].sum()
                np.testing.assert_allclose(load,a[i,4+side],atol=3e-6,rtol=3e-6)
                if load<.01:continue
                near=cloud[cloud[:,2]<=.001];x=p[:,1:4]@f;cop=float(np.average(x,weights=p[:,4]))
                pressure.append((float(load),cop));counts.append(len(p))
                edge=float(max(near@f)) if len(near) else None
                if edge is not None:fronts.append(edge)
                rows.append(dict(role=role,seed=info["seed"],world=info["world"],ms=(i-first)*4,
                    foot=("left","right")[side],points=len(p),load_bw=load,foot_center_m=float(d.geom_xpos[g]@f),
                    com_m=com,com_z_m=d.subtree_com[kin.root,2],forward_speed_m_s=speed,cop_m=cop,farthest_positive_point_m=float(max(x)),mesh_edge_m=edge))
            meshmargin=1000*(max(fronts)-com) if fronts else None
            pressmargin=1000*(sum(w*x for w,x in pressure)/sum(w for w,x in pressure)-com) if pressure else None
            window.append((meshmargin,pressmargin));run=run+1 if meshmargin is not None and meshmargin< -2 else 0
            if run==5 and record["first_mesh_cross_ms"]=="":
                record.update(first_mesh_cross_ms=(i-first-4)*4,mesh_at_cross_mm=window[-5][0],pressure_at_cross_mm=window[-5][1])
    for fn,items in (("loaded-pressure",rows),("crossing-summary",summary)):
        if not items:continue
        dest=OUT/(fn+("-partial" if partial else "")+".csv")
        with dest.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");main(p.parse_args().partial)
