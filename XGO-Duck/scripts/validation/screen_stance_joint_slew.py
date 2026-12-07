"""Quantify the usable hip, knee and ankle target at the exact saved pre-command pose."""
import csv
import mujoco
import numpy as np
from screen_training_support_edge import ROOT,read,geometry,ForwardSupportFeedback
OUT=ROOT/"records/reports/getup-front-edge-horizon-training"

def main():
    cfg=read(ROOT/"configs/experiments/getup_dwell_timing.json")
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();names=cfg["walking"]["joint_names"]
    addr=[m.jnt_qposadr[m.joint("robot/"+n).id] for n in names]
    kin=ForwardSupportFeedback(m,addr,names);d=kin.data;rows=[]
    for seed,w in ((1262,47),(1263,174)):
        folder=OUT/f"seed-{seed}-world-{w}"
        receipt=read(folder/"receipt.json")
        if not receipt["triggered"]:
            folder=OUT.with_name("getup-front-edge-hip-training")/folder.name
            receipt=read(folder/"receipt.json")
        start=receipt["fork_control"]
        with np.load(folder/"front-hip.npz") as z:
            for k,hip,shortage,old_jac,ask,applied in z["changes"]:
                k=int(k);i=k-start
                if i<1:continue
                q=z["qpos"][5*i-1];a=z["measurements"][5*i-1];prev=z["targets"][i-1];original=z["targets"][i].copy()
                original[int(hip)]-=applied
                d.qpos[:]=q;mujoco.mj_forward(m,d)
                f=d.xmat[kin.root].reshape(3,3)[:2,0].copy();f/=np.linalg.norm(f)
                side=names[int(hip)].split("_")[0];ix=("left","right").index(side);g=kin.geoms[ix]
                assert a[3+ix]>=.01
                mesh=kin.vertices[ix];cloud=mesh@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                pts=np.flatnonzero(cloud[:,2]<=.001);toe=mesh[pts[np.argmax(cloud[pts,:2]@f)]]
                def gap(j,step):
                    d.qpos[:]=q;d.qpos[addr[j]]+=step;mujoco.mj_forward(m,d)
                    p=toe@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
                    return (d.subtree_com[kin.root,:2]-p[:2])@f
                for part in ("hip_pitch","knee","ankle"):
                    j=names.index(side+"_"+part);jac=(gap(j,.001)-gap(j,-.001))/.002
                    offset=np.clip(-shortage/jac,-.04,.04) if abs(jac)>1e-5 else 0.
                    lo,hi=cfg["environment"]["joint_limits"][j]
                    available=np.clip(original[j]+offset,max(prev[j]-.04,lo),min(prev[j]+.04,hi))-original[j]
                    if part=="hip_pitch":
                        np.testing.assert_allclose(jac,old_jac,rtol=0,atol=3e-5)
                        np.testing.assert_allclose(available,applied,rtol=0,atol=2e-5)
                    rows.append(dict(stage=folder.parent.name,seed=seed,world=w,control=k,joint=names[j],gap_mm=shortage*1000,
                        sensitivity_mm_per_rad=jac*1000,requested_offset_rad=offset,available_offset_rad=available,
                        estimated_reduction_mm=-available*jac*1000))
    with (OUT/"joint-slew-options.csv").open("w",newline="") as stream:
        out=csv.DictWriter(stream,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    print([(r["world"],r["control"],r["joint"],round(r["estimated_reduction_mm"],2)) for r in rows])
if __name__=="__main__":main()
