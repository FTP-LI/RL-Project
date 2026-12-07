"""Compare fixed and moving support-front previews on the same 25 frozen, untreated training recoveries."""
import csv
import mujoco
import numpy as np
from screen_training_support_edge import BANK,ROOT,OUT,read,geometry,ForwardSupportFeedback


def main():
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"]
    kin=ForwardSupportFeedback(model,np.array([model.jnt_qposadr[model.joint("robot/"+n).id] for n in names]),names);d=kin.data
    rows=[]
    with (BANK/"coverage.csv").open() as f:
        for case in csv.DictReader(f):
            seed,w=case["seed"],case["world"]
            with np.load(BANK/f"seed-{seed}"/f"world-{w}.npz") as z:a=z["measurements"];q=z["qpos"]
            good=(a[:,0]>=300)&(a[:,3]<=.01)&(a[:,4:6].min(1)>=.1)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)
            anchors=np.flatnonzero(np.convolve(good.astype(int),np.ones(5,int),"valid")==5)+4
            paired={m:dict(first_control="",ms_to_head="") for m in ("fixed","moving")}
            counts=dict(fixed=0,moving=0);history=[]
            if len(anchors):
                for i in range(anchors[0],min(anchors[0]+251,len(a)-5)):
                    if a[i,0]==a[i+1,0]:continue
                    d.qpos[:]=q[i];mujoco.mj_differentiatePos(model,d.qvel,.004,q[i-1],q[i])
                    mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
                    axis=d.xmat[kin.root].reshape(3,3)[:2,0].copy();axis/=np.linalg.norm(axis)
                    v=float(axis@d.subtree_linvel[kin.root,:2]);c=d.subtree_com[kin.root,:2]
                    leading=[]
                    for side,(force,mesh,g) in enumerate(zip(a[i,4:6],kin.vertices,kin.geoms)):
                        if force<.01:continue
                        pts=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                        low=pts[pts[:,2]<=.001,:2]
                        if len(low):leading.append((float(max(low@axis)),side,low[np.argmax(low@axis)].copy()))
                    if not leading or a[i,3]>.01:history.clear();counts=dict(fixed=0,moving=0);continue
                    edge,side,point=max(leading,key=lambda x:x[0])
                    history.append((side,point));toe_v=0.
                    if len(history)>=3 and all(k[0]==side for k in history[-3:]):
                        toe_v=float(axis@(point-history[-3][1])/.04)
                    for mode,rel_speed in (("fixed",v),("moving",v-toe_v)):
                        hit=v>0 and axis@c+.30*rel_speed-edge>.002
                        counts[mode]=counts[mode]+1 if hit else 0
                        if counts[mode]<2 or paired[mode]["first_control"]!="":continue
                        heads=np.flatnonzero(np.convolve((a[i+1:,3]>.01).astype(int),np.ones(5,int),"valid")==5)
                        paired[mode]=dict(first_control=int(a[i+1,0]),ms_to_head=4*(int(heads[0])+1) if len(heads) else "")
            for mode,r in paired.items():rows.append(dict(seed=seed,world=w,ending_ms=case["slow_support_ms"],mode=mode,**r))
    with (OUT/"moving-toe-preview.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    baseline={(r["seed"],r["world"]):r for r in csv.DictReader((OUT/"step-preview-window.csv").open())}
    for r in rows:
        if r["mode"]=="fixed":
            old=baseline[r["seed"],r["world"]]
            assert str(r["first_control"])==old["first_control"] and str(r["ms_to_head"])==old["ms_to_head"]
    for mode in ("fixed","moving"):
        print(mode,[(r["world"],r["ms_to_head"]) for r in rows if r["mode"]==mode and r["first_control"]!=""])


if __name__=="__main__":main()
