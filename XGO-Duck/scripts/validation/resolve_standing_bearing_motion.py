"""Attribute the measured change in COM bearing relative to the right foot to joint and base motion."""
import csv,json
import mujoco
import numpy as np
from classify_online_roll_failures import ROOT,checked
from render_getup_self_contact_physical import Scene,configured

STAGE="getup-standing-yaw-wrench"
OUT=ROOT/"records/reports/getup-standing-rotation-axes"


def main():
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][STAGE.replace("-","_")]
    file=checked(ROOT/node["collection"],node["collection_sha256"]);meta=json.loads(file.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    root=model.body("robot/trunk_base").id;foot=model.geom("robot/right_foot_collision").id
    names=cfg["walking"]["joint_names"]
    dofs=[model.jnt_dofadr[model.joint("robot/"+n).id] for n in names]
    assert sorted(dofs)==list(range(6,model.nv))
    with (OUT/"right-foot-lever-summary.csv").open() as f:groups=list(csv.DictReader(f))
    with (ROOT/"records/reports"/STAGE/"matched-before-miss.csv").open() as f:events=list(csv.DictReader(f))
    pairs=[];parts=[]
    for role,br in meta["branches"].items():
        requests=[r for r in groups if r["role"]==role]
        if not requests:continue
        with np.load(checked(file.parent/role/"standing-wrench.npz",br["standing_wrench_sha256"])) as archive:z=dict(archive)
        for req in requests:
            ref,peer=int(req["reference"]),int(req["peer"]);entries=[]
            for w in (ref,peer):
                controls=[int(r["control"]) for r in events if r["role"]==role and int(r["reference"])==ref and int(r["peer"])==w]
                j=z["worlds"].tolist().index(w);idx=np.flatnonzero(np.isin(z["control"],controls))
                assert len(idx)==25 and idx[0]>0
                position=[];terms=[];residual=0.
                for i in range(idx[0]-1,idx[-1]+1):
                    d.qpos[:]=z["qpos"][i,j];d.qvel[:]=z["qvel"][i,j]
                    mujoco.mj_kinematics(model,d);mujoco.mj_comPos(model,d)
                    jc,jf,jr=(np.zeros((3,model.nv)) for _ in range(3))
                    mujoco.mj_jacSubtreeCom(model,d,jc,root)
                    mujoco.mj_jacGeom(model,d,jf,None,foot)
                    mujoco.mj_jacBody(model,d,None,jr,root)
                    delta=d.subtree_com[root]-d.geom_xpos[foot]
                    front=d.xmat[root].reshape(3,3)[:,0].copy()
                    length=np.linalg.norm(front[:2]);axis=front[:2]/length
                    lateral=np.r_[-axis[1],axis[0],0.]
                    x=delta[:2]@axis;h=delta[2]
                    # Time derivative of the horizontal forward direction from body angular velocity.
                    yaw_jac=(np.cross(front,lateral)@jr)/length
                    dx=axis@(jc-jf)[:2]+(delta@lateral)*yaw_jac
                    db=(h*dx-x*(jc-jf)[2])/(x*x+h*h)
                    terms.append(db*d.qvel)
                    position.append(np.arctan2(x,h))
                # MuJoCo integrates qpos using the updated velocity. Midpoint geometric Jacobians
                # are approximated by the endpoint Jacobian over a 4 ms sample.
                dt=z["dt"][idx,j];integral=np.sum(np.array(terms[1:])*dt[:,None],axis=0)
                measured=position[-1]-position[0];pred=integral.sum()
                row=dict(role=role,reference=ref,peer=peer,world=w,initial_rad=position[0],
                         final_rad=position[-1],change_rad=measured,integrated_rad=pred,
                         integration_error_rad=pred-measured,base_translation_rad=integral[:3].sum(),base_rotation_rad=integral[3:6].sum())
                row.update({n:integral[a] for n,a in zip(names,dofs)})
                np.testing.assert_allclose(sum(row[n] for n in names)+row["base_rotation_rad"]+row["base_translation_rad"],pred,atol=1e-10)
                entries.append(row);parts.append(row)
            miss,good=entries
            row=dict(role=role,reference=ref,peer=peer)
            for field in ("initial_rad","change_rad","integration_error_rad","base_rotation_rad",*names):row[field]=miss[field]-good[field]
            pairs.append(row)
    for name,rows in (("bearing-motion.csv",parts),("bearing-motion-paired.csv",pairs)):
        with (OUT/name).open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    print("max absolute integration error",max(abs(r["integration_error_rad"]) for r in parts))
    for r in pairs:print(r["reference"],r["peer"],r["role"],round(r["initial_rad"],3),round(r["change_rad"],3),sorted(((k,round(r[k],3)) for k in ("base_rotation_rad",*names)),key=lambda kv:abs(kv[1]),reverse=True)[:3])


if __name__=="__main__":main()
