"""Follow the exact sole vertex that formerly set the support front and attribute its vertical travel."""
import csv
import mujoco
import numpy as np
from screen_training_support_edge import ROOT,OUT,BANK,geometry,read,ForwardSupportFeedback


def main():
    ref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/ref["protocol"],ref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"];jids=[m.joint("robot/"+n).id for n in names]
    kin=ForwardSupportFeedback(m,m.jnt_qposadr[jids],names);d=kin.data
    records=[]
    with (OUT/"first-front-loss-decomposition.csv").open() as f:cases=list(csv.DictReader(f))
    for r in cases:
        if r["event"]!="crossed" or float(r["edge_relative_to_shoe_mm"])>=0:continue
        with np.load(BANK/f"seed-{r['seed']}"/f"world-{r['world']}.npz") as z:q=z["qpos"];a=z["measurements"]
        ok=(a[:,0]>=300)&(a[:,3]<=.01)&(a[:,4:6].min(1)>=.1)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)
        first=np.flatnonzero(np.convolve(ok.astype(int),np.ones(5,int),"valid")==5)[0]+4
        end=first+int(r["event_ms"])//4;start=end-int(r["comparison_ms"])//4
        d.qpos[:]=q[first];mujoco.mj_forward(m,d)
        axis=d.xmat[kin.root].reshape(3,3)[:,0].copy();axis[2]=0;axis/=np.linalg.norm(axis)
        side=("left","right").index(r["foot"]);g=kin.geoms[side];mesh=kin.vertices[side];body=m.geom_bodyid[g]
        d.qpos[:]=q[start];mujoco.mj_forward(m,d)
        points=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
        eligible=np.flatnonzero(points[:,2]<=.001);vid=eligible[np.argmax(points[eligible]@axis)]
        initial=points[vid].copy();summed=np.zeros(m.nv);jac=np.zeros((3,m.nv))
        for i in range(start+1,end+1):
            # Midpoint Jacobian for the material point; integrated velocities sum to its observed vertical displacement.
            mujoco.mj_differentiatePos(m,d.qvel,.004,q[i-1],q[i])
            d.qpos[:]=q[i-1];mujoco.mj_integratePos(m,d.qpos,d.qvel,.002);mujoco.mj_forward(m,d)
            pos=d.geom_xmat[g].reshape(3,3)@mesh[vid]+d.geom_xpos[g]
            mujoco.mj_jac(m,d,jac,None,pos,body);summed+=jac[2]*d.qvel*.004
        d.qpos[:]=q[end];mujoco.mj_forward(m,d)
        final=d.geom_xmat[g].reshape(3,3)@mesh[vid]+d.geom_xpos[g]
        delta=final-initial;error=float(1000*(summed.sum()-delta[2]))
        assert abs(error)<.05,(r["world"],error)
        joint={name:1000*summed[m.jnt_dofadr[jid]] for name,jid in zip(names,jids) if name.startswith(r["foot"]+"_")}
        records.append(dict(seed=r["seed"],world=r["world"],foot=r["foot"],vertex=int(vid),
            initial_z_mm=1000*initial[2],final_z_mm=1000*final[2],forward_travel_mm=1000*(delta@axis),
            vertical_travel_mm=1000*delta[2],floating_base_mm=1000*summed[:6].sum(),integration_error_mm=error,
            **{name.removeprefix(r["foot"]+"_")+"_mm":v for name,v in joint.items()}))
    with (OUT/"old-front-vertex-motion.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    print(records)


if __name__=="__main__":main()
