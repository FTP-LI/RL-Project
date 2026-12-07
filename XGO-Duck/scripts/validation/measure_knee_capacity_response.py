"""Decompose the measured forward support gap after each matched knee intervention."""
import csv,json
import mujoco
import numpy as np
from screen_training_support_edge import ROOT,read,geometry,ForwardSupportFeedback
OUT=ROOT/"records/reports/getup-knee-capacity-training"

def main():
    cfg=read(ROOT/"configs/experiments/getup_dwell_timing.json")
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"];addr=np.array([model.jnt_qposadr[model.joint("robot/"+n).id] for n in names])
    kin=ForwardSupportFeedback(model,addr,names);d=kin.data;rows=[];packets=[]
    for path in sorted(OUT.glob("seed-*/receipt.json")):
        folder=path.parent;rec=read(path)
        if not rec["triggered"]:continue
        start=rec["fork_control"]
        with np.load(folder/"front-hip.npz") as z:
            first=z["changes"][0];j=int(first[1]);assert names[j].endswith("_knee")
        with np.load(folder/"original-a.npz") as z:reference=z["qpos"][0].copy()
        d.qpos[:]=reference;mujoco.mj_forward(model,d)
        f=d.xmat[kin.root].reshape(3,3)[:2,0].copy();f/=np.linalg.norm(f);origin=d.subtree_com[kin.root,:2].copy()
        for role in ("original-a","original-b","front-hip"):
            with np.load(folder/(role+".npz")) as z:
                q=z["qpos"];a=z["measurements"];cmd=z["targets"]
                for k,i,gap,jac,asked,sent in z["changes"]:
                    packets.append(dict(seed=rec["seed"],world=rec["world"],role=role,control=int(k),
                        joint=names[int(i)],requested_rad=asked,delivered_rad=sent,estimated_front_gap_mm=gap*1000))
                for n in range(min(len(q),125)):
                    d.qpos[:]=q[n]
                    if n:mujoco.mj_differentiatePos(model,d.qvel,.004,q[n-1],q[n])
                    else:d.qvel[:]=0
                    mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
                    com=d.subtree_com[kin.root];h=np.sqrt(max(com[2],.001)/abs(model.opt.gravity[2]))
                    comdist=1000*((com[:2]-origin)@f);travel=1000*h*(d.subtree_linvel[kin.root,:2]@f)
                    toes=[]
                    for load,mesh,g in zip(a[n,3:5],kin.vertices,kin.geoms):
                        if load>=.01:
                            vec=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g];sel=vec[:,2]<=.001
                            toes.extend(1000*((vec[sel,:2]-origin)@f))
                    front=max(toes) if toes else None
                    rows.append(dict(seed=rec["seed"],world=rec["world"],role=role,ms=4*(n+1),knee_target=cmd[n//5,j],
                        knee_angle=q[n,addr[j]],head_bw=a[n,2],left_bw=a[n,3],right_bw=a[n,4],tilt=a[n,-1],
                        com_mm=comdist,travel_mm=travel if n else None,front_mm=front,
                        gap_mm=comdist+travel-front if n and front is not None and a[n,2]<=.01 else None))
    for name,data in (("knee-response.csv",rows),("knee-packets.csv",packets)):
        if not data:continue
        with (OUT/name).open("w",newline="") as stream:
            out=csv.DictWriter(stream,fieldnames=data[0]);out.writeheader();out.writerows(data)
    print("Verified",len(rows),"physical samples and",len(packets),"event packets")
if __name__=="__main__":main()
