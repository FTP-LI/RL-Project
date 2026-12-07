"""Resolve relative foot velocity around the support midpoint into measured joint motions."""
import csv,json
import numpy as np
import mujoco
from score_standing_yaw_wrench import ROOT,OUT,STAGE,verified,configured,Scene


def main():
    n=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][STAGE.replace("-","_")]
    src=verified(ROOT/n["collection"],n["collection_sha256"]);col=json.loads(src.read_bytes())
    cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    geoms=[model.geom("robot/"+s+"_foot_collision").id for s in ("left","right")]
    bodies=model.geom_bodyid[geoms]
    names=["base_vx","base_vy","base_vz","base_roll","base_pitch","base_yaw"]+[model.joint(model.dof_jntid[i]).name.split("/")[-1] for i in range(6,model.nv)]
    with (OUT/"last-100ms.csv").open() as f:cases=list(csv.DictReader(f))
    measurements=[]
    for role in col["late_fork"]:
        br=col["branches"][role];sub=src.parent/role
        with np.load(verified(sub/"standing-wrench.npz",br["standing_wrench_sha256"])) as z:
            k=z["control"];qs=z["qpos"];vs=z["qvel"];ids=z["worlds"].tolist();c=z["contacts"];count=z["count"];dt=z["dt"]
        for r in cases:
            if r["role"]!=role:continue
            j=ids.index(int(r["world"]))
            samples=[];forces=[];weights=[]
            for t in np.flatnonzero((k>=int(r["first_control"]))&(k<=int(r["last_control"]))):
                contact=c[t,j,:count[t,j]];xy=[];ff=[]
                for label in (2,3):
                    foot=contact[contact[:,0]==label]
                    if foot.size and foot[:,6].sum()>1e-5:
                        xy.append(np.average(foot[:,1:4],weights=foot[:,6],axis=0));ff.append(foot[:,4:6].sum(axis=0))
                if len(xy)!=2:continue
                sep=xy[0][:2]-xy[1][:2];tangent=np.array([-sep[1],sep[0]])/np.linalg.norm(sep)
                d.qpos[:]=qs[t,j];d.qvel[:]=vs[t,j];mujoco.mj_forward(model,d)
                jac=[]
                for point,body in zip(xy,bodies):
                    jacp=np.zeros((3,model.nv));mujoco.mj_jac(model,d,jacp,None,point,body);jac.append(jacp)
                samples.append((tangent@(jac[0]-jac[1])[:2])*d.qvel)
                forces.append(tangent@(ff[0]-ff[1]));weights.append(dt[t,j])
            if not samples:continue
            s=np.array(samples)
            for ix,name in enumerate(names):
                measurements.append(dict(role=role,reference=r["reference"],world=r["world"],component=name,
                    double_support_ms=1000*sum(weights),relative_motion_mm_s=1000*np.average(s[:,ix],weights=weights),
                    abs_relative_motion_mm_s=1000*np.average(abs(s[:,ix]),weights=weights),
                    net_relative_motion_mm_s=1000*np.average(s.sum(axis=1),weights=weights),
                    opposite_force_n=np.average(forces,weights=weights)))
    with (OUT/"relative-foot-motion.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=measurements[0]);writer.writeheader();writer.writerows(measurements)
    for role in ("first-support-a","first-support-b"):
        for w in ("176","223","677"):
            s=[r for r in measurements if r["role"]==role and r["reference"]==w and r["world"]==w and not r["component"].startswith("base")]
            print(role,w,[(r["component"],round(r["relative_motion_mm_s"],1)) for r in sorted(s,key=lambda r:-abs(r["relative_motion_mm_s"]))[:3]])


if __name__=="__main__":main()
