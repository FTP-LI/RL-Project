"""Integrate joint contributions to the loaded foot's pitch/roll angular velocity before its support edge retreats."""
import csv
import mujoco
import numpy as np
from screen_training_support_edge import ROOT,OUT,BANK,geometry,read


def main():
    ref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/ref["protocol"],ref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(m)
    names=cfg["walking"]["joint_names"];base=m.body("robot/trunk_base").id
    dofs=[int(m.jnt_dofadr[m.joint("robot/"+n).id]) for n in names]
    out=[]
    with (OUT/"first-front-loss-decomposition.csv").open() as f:crossings=list(csv.DictReader(f))
    for r in crossings:
        if r["event"]!="crossed" or int(r["comparison_ms"])==0:continue
        case=BANK/f"seed-{r['seed']}"/f"world-{r['world']}.npz"
        with np.load(case) as z:q=z["qpos"];a=z["measurements"]
        good=(a[:,0]>=300)&(a[:,3]<=.01)&(a[:,4:6].min(1)>=.1)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)
        first=np.flatnonzero(np.convolve(good.astype(int),np.ones(5,int),"valid")==5)[0]+4
        end=first+int(r["event_ms"])//4;start=end-int(r["comparison_ms"])//4
        d.qpos[:]=q[first];mujoco.mj_forward(m,d)
        f=d.xmat[base].reshape(3,3)[:,0].copy();f[2]=0;f/=np.linalg.norm(f)
        axes=np.stack((f,np.cross([0.,0.,1.],f)))
        foot=m.geom_bodyid[m.geom("robot/"+r["foot"]+"_foot_collision").id]
        jac=np.zeros((3,m.nv));accum=np.zeros((2,m.nv))
        for i in range(start+1,end+1):
            d.qpos[:]=q[i];mujoco.mj_differentiatePos(m,d.qvel,.004,q[i-1],q[i])
            mujoco.mj_forward(m,d);mujoco.mj_jacBody(m,d,None,jac,foot)
            accum+=.004*(axes@jac)*d.qvel
        accum=np.rad2deg(accum)
        parts={"floating_base":accum[:,:6].sum(axis=1)}
        parts.update({n:accum[:,j] for n,j in zip(names,dofs) if np.any(abs(accum[:,j])>1e-7)})
        np.testing.assert_allclose(sum(parts.values()),accum.sum(1),atol=1e-5)
        for name,v in parts.items():
            out.append(dict(seed=r["seed"],world=r["world"],foot=r["foot"],duration_ms=r["comparison_ms"],
                source=name,roll_integral_deg=v[0],pitch_integral_deg=v[1]))
    with (OUT/"loaded-foot-angular-contributions.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    print([r for r in out if r["world"] in ("133","174")])


if __name__=="__main__":main()
