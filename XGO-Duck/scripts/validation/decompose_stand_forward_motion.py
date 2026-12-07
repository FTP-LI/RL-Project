"""Resolve measured forward COM speed relative to loaded feet into instantaneous joint contributions."""
import csv
import mujoco
import numpy as np
from review_native_stand_transfer import ROOT, OUT, CASES
from screen_training_support_edge import read, geometry, ForwardSupportFeedback


def main(bank=False):
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    names=cfg["walking"]["joint_names"]
    joints=[model.joint("robot/"+n).id for n in names]
    kin=ForwardSupportFeedback(model,model.jnt_qposadr[joints],names)
    data=kin.data
    rows=[]
    if bank:
        with (OUT/"first-support-speed-25.csv").open() as stream:
            cases=[(int(r["seed"]),int(r["world"])) for r in csv.DictReader(stream) if r["first_supported_control"]]
    else:
        cases=CASES
    for seed,world in cases:
        if bank:
            archive_path=ROOT/f"records/reports/getup-portable-entry-bank/seed-{seed}/world-{world}.npz"
        else:
            folder=OUT/f"seed-{seed}-world-{world}"
            archive_path=folder/"transfer.npz"
        with np.load(archive_path) as archive:
            q=archive["qpos"];a=archive["measurements"]
        if bank:
            supported=(a[:,0]>=300)&(a[:,3]<=.01)&(a[:,4:6].min(1)>=.1)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)
            first=int(np.flatnonzero(np.convolve(supported.astype(int),np.ones(5,int),"valid")==5)[0])+5
            window=range(first-21,first)
        else:
            entry=read(folder/"receipt.json")["standing_control"]
            first=int(np.flatnonzero(a[:,0]==entry)[0])
            window=range(first-51,first+100)
        for i in window:
            data.qpos[:]=q[i];mujoco.mj_differentiatePos(model,data.qvel,.004,q[i-1],q[i])
            mujoco.mj_forward(model,data);mujoco.mj_subtreeVel(model,data)
            axis=data.xmat[kin.root].reshape(3,3)[:,0].copy()
            axis[2]=0;axis/=np.linalg.norm(axis)
            jac=np.zeros((3,model.nv))
            mujoco.mj_jacSubtreeCom(model,data,jac,kin.root)
            measured=float(data.subtree_linvel[kin.root]@axis)
            np.testing.assert_allclose(axis@jac@data.qvel,measured,atol=1e-7)
            foot_jacs=[];weights=[]
            for mesh,g,load in zip(kin.vertices,kin.geoms,a[i,4:6]):
                if load<.01:continue
                cloud=mesh@data.geom_xmat[g].reshape(3,3).T+data.geom_xpos[g]
                vertices=cloud[cloud[:,2]<=.001]
                if len(vertices)==0:continue
                foot=np.zeros_like(jac)
                mujoco.mj_jac(model,data,foot,None,vertices.mean(axis=0),model.geom_bodyid[g])
                foot_jacs.append(foot);weights.append(load)
            if not weights:continue
            support=np.average(foot_jacs,axis=0,weights=weights)
            terms=(axis@(jac-support))*data.qvel
            speed=float(axis@support@data.qvel)
            row=dict(seed=seed,world=world,ms=(i-first+1)*4,com_m_s=measured,
                     foot_anchor_m_s=speed,root_translation=float(terms[:3].sum()),root_rotation=float(terms[3:6].sum()))
            for n,j in zip(names,joints):
                row[n]=float(terms[model.jnt_dofadr[j]])
            np.testing.assert_allclose(sum(row[n] for n in names)+row["root_rotation"]+row["root_translation"]+speed,measured,atol=1e-7)
            rows.append(row)
    with (OUT/("first-support-motion-terms.csv" if bank else "forward-motion-terms.csv")).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--bank",action="store_true")
    main(parser.parse_args().bank)
