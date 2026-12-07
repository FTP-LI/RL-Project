"""Check available head-free time at control boundaries using a preview matched to observed stepping latency."""
import csv
import mujoco
import numpy as np
from screen_training_support_edge import BANK, ROOT, OUT, read, geometry, ForwardSupportFeedback


def main():
    cfgref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/cfgref["protocol"],cfgref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"]
    kin=ForwardSupportFeedback(m,np.array([m.jnt_qposadr[m.joint("robot/"+n).id] for n in names]),names)
    d=kin.data
    with (ROOT/"records/reports/reference-step-020/events.csv").open() as f:
        latency=min(int(r["lift"])*.020 for r in csv.DictReader(f) if r["lift"])
    assert latency==.3
    rows=[]
    with (BANK/"coverage.csv").open() as stream:
        for case in csv.DictReader(stream):
            seed,world=case["seed"],case["world"]
            with np.load(BANK/f"seed-{seed}"/f"world-{world}.npz") as z:
                q=z["qpos"];a=z["measurements"]
            supported=(a[:,0]>=300)&(a[:,3]<=.01)&(a[:,4:6].min(1)>=.1)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)
            anchors=np.flatnonzero(np.convolve(supported.astype(int),np.ones(5,int),"valid")==5)
            row=dict(seed=seed,world=world,ending_ms=case["slow_support_ms"],first_control="",ms_to_head="",observed_ms="")
            streak=0
            if len(anchors):
                start=anchors[0]+4
                for i in range(start,len(q)-5):
                    if a[i,0]==a[i+1,0]:continue
                    if i>start+250:break
                    d.qpos[:]=q[i];mujoco.mj_differentiatePos(m,d.qvel,.004,q[i-1],q[i])
                    mujoco.mj_forward(m,d);mujoco.mj_subtreeVel(m,d)
                    axis=d.xmat[kin.root].reshape(3,3)[:2,0].copy();axis/=np.linalg.norm(axis)
                    speed=d.subtree_linvel[kin.root,:2]@axis
                    points=[]
                    for load,mesh,g in zip(a[i,4:6],kin.vertices,kin.geoms):
                        if load<.01:continue
                        p=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                        points.extend(p[p[:,2]<=.001,:2]@axis)
                    cross=bool(points and speed>0 and a[i,3]<=.01 and
                               d.subtree_com[kin.root,:2]@axis+latency*speed-max(points)>.002)
                    streak=streak+1 if cross else 0
                    if streak<2:continue
                    head=a[i+1:,3]>.01
                    on=np.flatnonzero(np.convolve(head.astype(int),np.ones(5,int),"valid")==5)
                    row.update(first_control=int(a[i+1,0]),ms_to_head=(int(on[0])+1)*4 if len(on) else "",observed_ms=len(head)*4)
                    break
            rows.append(row)
    with (OUT/"step-preview-window.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print([r for r in rows if r["first_control"]])


if __name__=="__main__":main()
