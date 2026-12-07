"""Resolve first sustained front-edge crossing into COM travel, shoe travel, edge motion, and switching feet."""
import csv
import mujoco
import numpy as np
from screen_training_support_edge import ROOT,OUT,BANK,geometry,read,ForwardSupportFeedback


def main():
    ref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/ref["protocol"],ref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"]
    kin=ForwardSupportFeedback(m,np.array([m.jnt_qposadr[m.joint("robot/"+n).id] for n in names]),names)
    d=kin.data;rows=[]
    with (BANK/"coverage.csv").open() as f: cases=list(csv.DictReader(f))
    for case in cases:
        seed,w=case["seed"],case["world"]
        with np.load(BANK/f"seed-{seed}"/f"world-{w}.npz") as z:q=z["qpos"];a=z["measurements"]
        ok=(a[:,0]>=300)&(a[:,3]<=.01)&(a[:,4:6].min(1)>=.10)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)
        anchors=np.flatnonzero(np.convolve(ok.astype(int),np.ones(5,int),"valid")==5)+4
        row=dict(seed=seed,world=w,terminal_ms=case["slow_support_ms"],event="no anchor")
        rows.append(row)
        if not len(anchors):continue
        start=anchors[0]
        d.qpos[:]=q[start];mujoco.mj_forward(m,d)
        f=d.xmat[kin.root].reshape(3,3)[:,0].copy();f[2]=0;f/=np.linalg.norm(f)
        states=[];run=0;row["event"]="no crossing before head or 1s"
        for i in range(start,min(start+251,len(q))):
            if a[i,3]>.01:break
            d.qpos[:]=q[i];mujoco.mj_forward(m,d)
            centers=[];edges=[]
            for side,(mesh,g) in enumerate(zip(kin.vertices,kin.geoms)):
                centers.append(float(d.geom_xpos[g]@f))
                pts=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                low=pts[pts[:,2]<=.001]
                edges.append(float(max(low@f)) if len(low) and a[i,4+side]>=.01 else -np.inf)
            if not np.isfinite(max(edges)):
                states.append(None);run=0;continue
            side=int(np.argmax(edges));com=float(d.subtree_com[kin.root]@f)
            margin=edges[side]-com;states.append((side,centers,edges,com,margin))
            run=run+1 if margin<-.002 else 0
            if run!=5:continue
            t=len(states)-5;b=states[t];side=b[0];begin=max(0,t-25)
            # Use a common continuous history and a real measured contact edge for the eventual supporting foot.
            valid=[j for j in range(begin,t+1) if states[j] is not None and np.isfinite(states[j][2][side]) and all(x is not None for x in states[j:t+1])]
            j=valid[0];base=states[j];shoe=b[1][side]-base[1][side]
            local=(b[2][side]-b[1][side])-(base[2][side]-base[1][side])
            switch=base[2][side]-max(base[2]);travel=b[3]-base[3]
            np.testing.assert_allclose(shoe+local+switch-travel,b[4]-base[4],atol=1e-9)
            row.update(event="crossed",event_ms=t*4,comparison_ms=(t-j)*4,foot=("left","right")[side],
                       start_margin_mm=1000*base[4],end_margin_mm=1000*b[4],com_travel_mm=1000*travel,
                       shoe_travel_mm=1000*shoe,edge_relative_to_shoe_mm=1000*local,change_of_leading_foot_mm=1000*switch)
            break
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/"first-front-loss-decomposition.csv").open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=keys);out.writeheader();out.writerows(rows)
    for r in rows:
        if r["event"]=="crossed":print(r)


if __name__=="__main__":main()
