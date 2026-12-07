"""Resolve the first official hold miss into body-axis speed and internal joint-motion contributions."""
import csv
import numpy as np
import mujoco
from check_development_support_polygon import ROOT,OUT,geometry,read_window,read
from measure_first_support_balance import write


def main():
    node=read(ROOT/"project.json")["goal_execution"]["getup_first_supported_handoff"]
    src=ROOT/node["collection"];raw=read(src,node["collection_sha256"]);cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    root=model.body("robot/trunk_base").id
    joint=[model.joint(model.dof_jntid[j]).name.split("/")[-1] for j in range(6,model.nv)]
    with (OUT/"braking-deadline.csv").open() as f:deadline=list(csv.DictReader(f))
    rows=[];details=[]
    for role in ("early-first","early-repeat","first-supported"):
        ids=[176,677,223,428]
        lo=375;hi=410
        tr=read_window(src.parent,dict(prefix=raw["prefix"],role=role,branch=raw["branches"][role]),ids,lo,hi,
                       ("qpos","qvel","angular_velocity","original_feet","head_contact"))
        for fail in (176,677):
            miss=int(next(r["first_invalid_state"] for r in deadline if r["role"]==role and int(r["world"])==fail))
            qv=tr["qvel"][miss-lo,ids.index(fail),3:6].astype(float);axis=qv/np.linalg.norm(qv)
            for w in (fail,223,428):
                j=ids.index(w)
                for tick in range(miss-12,miss+3):
                    i=tick-lo;d.qpos[:]=tr["qpos"][i,j];d.qvel[:]=tr["qvel"][i,j]
                    mujoco.mj_forward(model,d);mujoco.mj_subtreeVel(model,d)
                    omega=d.qvel[3:6];reported=np.linalg.norm(tr["angular_velocity"][i,j])
                    np.testing.assert_allclose(np.linalg.norm(omega),reported,rtol=1e-4,atol=1e-5)
                    mat=np.zeros((3,model.nv));mujoco.mj_angmomMat(model,d,mat,root)
                    y=np.linalg.solve(mat[:,3:6].T,axis)
                    total=float(y@d.subtree_angmom[root])
                    translation=float(-(y@mat[:,:3])@d.qvel[:3])
                    contributions=-(y@mat[:,6:])*d.qvel[6:]
                    np.testing.assert_allclose(total+translation+contributions.sum(),omega@axis,rtol=1e-7,atol=1e-7)
                    record=dict(role=role,aligned_failure=fail,world=w,state=tick,ms=(tick-miss)*20,
                        height_m=d.qpos[2],com_height_m=d.subtree_com[root,2],tilt_deg=np.degrees(np.arccos(np.clip(d.xmat[root].reshape(3,3)[2,2],-1,1))),
                        angular_speed_rad_s=reported,roll_rad_s=omega[0],pitch_rad_s=omega[1],yaw_rad_s=omega[2],
                        projected_rad_s=omega@axis,total_momentum_term_rad_s=total,internal_term_rad_s=contributions.sum(),
                        translation_term_rad_s=translation,head_contact=int(tr["head_contact"][i,j]),
                        left_contact=int(tr["original_feet"][i,j,0]),right_contact=int(tr["original_feet"][i,j,1]))
                    rows.append(record)
                    for name,value in zip(joint,contributions):
                        details.append(dict(role=role,aligned_failure=fail,world=w,state=tick,ms=(tick-miss)*20,
                                            joint=name,contribution_rad_s=value))
    write("terminal-angular-components.csv",rows);write("terminal-angular-joints.csv",details)
    print([r for r in rows if r["ms"]==0 and r["world"]==r["aligned_failure"]])


if __name__=="__main__":main()
