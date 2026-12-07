"""Check whether forward support-edge excursions also precede poor outcomes on training seeds."""
import csv
from pathlib import Path
import mujoco
import numpy as np
from review_nominal_skill_composition_handoff import read
from screen_getup_terminal_height_reserve import geometry
from getup_forward_support_feedback import ForwardSupportFeedback

ROOT=Path(__file__).resolve().parents[2]
BANK=ROOT/"records/reports/getup-portable-entry-bank"
OUT=ROOT/"records/reports/getup-first-supported-handoff"

def main():
    nodes=read(ROOT/"project.json")["goal_execution"]
    node=nodes["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"]
    addr=[model.jnt_qposadr[model.joint("robot/"+n).id] for n in names]
    kin=ForwardSupportFeedback(model,np.array(addr),names)
    rows=[]
    with (BANK/"coverage.csv").open() as f:
        roster=list(csv.DictReader(f))
    for rec in roster:
        seed=int(rec["seed"]);w=int(rec["world"])
        with np.load(BANK/f"seed-{seed}"/f"world-{w}.npz") as z:
            q=z["qpos"];s=z["measurements"]
        ok=(s[:,0]>=300)&(s[:,3]<=.01)&(s[:,4:6].min(1)>=.10)&(abs(s[:,6]-.139158)<=.02)&(s[:,7]<=15)
        anchors=np.flatnonzero(np.convolve(ok.astype(int),np.ones(5,int),"valid")==5)
        r=dict(seed=seed,world=w,terminal_slow_ms=rec["slow_support_ms"],anchor_control=None,
            first_two_forward_outside_control=None,first_two_rear_outside_control=None,head_free_sample_count=0)
        if len(anchors):
            start=anchors[0]+4;r["anchor_control"]=int(s[start,0])
            prior=[False,False]
            for i in range(start,min(start+251,len(s)),5):
                d=kin.data;d.qpos[:]=q[i]
                mujoco.mj_differentiatePos(model,d.qvel,.004,q[i-1],q[i])
                mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
                forward=d.xmat[kin.root].reshape(3,3)[:2,0].copy();forward/=np.linalg.norm(forward)
                c=d.subtree_com[kin.root];h=np.sqrt(max(c[2],.001)/abs(model.opt.gravity[2]))
                capture=(c[:2]+d.subtree_linvel[kin.root,:2]*h)@forward
                points=[]
                if s[i,3]<=.01:
                    for load,mesh,g in zip(s[i,4:6],kin.vertices,kin.geoms):
                        if load>=.01:
                            cloud=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                            points.extend(cloud[cloud[:,2]<=.001,:2]@forward)
                flagged=[False,False]
                if points:
                    r["head_free_sample_count"]+=1
                    flagged=[capture-max(points)>.002,min(points)-capture>.002]
                for j,key in enumerate(("first_two_forward_outside_control","first_two_rear_outside_control")):
                    if flagged[j] and prior[j] and r[key] is None:r[key]=int(s[i-5,0])
                prior=flagged
        rows.append(r)
    with (OUT/"training-support-edge.csv").open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    for success in (True,False):
        subset=[r for r in rows if (int(r["terminal_slow_ms"])>=500)==success]
        print(success,len(subset),"with anchor",sum(r["anchor_control"] is not None for r in subset),
            "forward events",[(r["seed"],r["world"]) for r in subset if r["first_two_forward_outside_control"] is not None])
if __name__=="__main__":
    main()
