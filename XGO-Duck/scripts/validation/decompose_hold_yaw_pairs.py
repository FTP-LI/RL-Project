"""Resolve body yaw rate into external total momentum and moving joint terms for aligned peers."""
import csv
import json
import numpy as np
import mujoco
from compare_world216_entry import ROOT, verified
from render_getup_self_contact_physical import configured, Scene


def main():
    stage="getup-blend-one-packet";out=ROOT/"records/reports"/stage
    with (out/"head-yaw-success-pairs.csv").open() as f:pairs=list(csv.DictReader(f))
    n=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    src=verified(ROOT/n["collection"],n["collection_sha256"]);col=json.loads(src.read_bytes())
    cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
    model=Scene(configured(cfg).scene,device="cpu").compile();data=mujoco.MjData(model)
    trunk=model.body("robot/trunk_base").id
    names=[model.joint(model.dof_jntid[i]).name.split("/")[-1] for i in range(6,model.nv)]
    result=[]
    for role,b in col["branches"].items():
        points=[r for r in pairs if r["role"]==role]
        if not points:continue
        ids=sorted({int(r["world"]) for r in points})
        wanted={int(r["step"])+offset for r in points for offset in range(-5,1)}
        states={}
        for c in b["chunks"]:
            if not any(c["first"]<=k<=c["last"] for k in wanted):continue
            with np.load(verified(src.parent/role/c["file"],c["sha256"])) as z:
                take=np.isin(z["control"],list(wanted))
                states.update((k,(q,v)) for k,q,v in zip(z["control"][take],z["qpos"][take][:,ids],z["qvel"][take][:,ids]))
        for r in points:
            w=int(r["world"]);j=ids.index(w);k0=int(r["step"])
            for k in range(k0-5,k0+1):
                data.qpos[:]=states[k][0][j];data.qvel[:]=states[k][1][j]
                mujoco.mj_forward(model,data);mujoco.mj_subtreeVel(model,data)
                mat=np.zeros((3,model.nv));mujoco.mj_angmomMat(model,data,mat,trunk)
                vec=np.linalg.solve(mat[:,3:6].T,[0,0,1])
                momentum=float(vec@data.subtree_angmom[trunk])
                translation=float(-(vec@mat[:,:3])@data.qvel[:3])
                terms=-(vec@mat[:,6:])*data.qvel[6:]
                np.testing.assert_allclose(momentum+translation+terms.sum(),data.qvel[5],atol=1e-6)
                groups={group:sum(v for v,name in zip(terms,names) if name.startswith(prefix)) for group,prefix in
                    (("neck_head",("neck","head")),("left_leg",("left",)),("right_leg",("right",)))}
                result.append(dict(role=role,reference=r["failed_reference"],world=w,step=k,ms=20*(k-k0),
                    body_yaw_rad_s=data.qvel[5],total_momentum_term_rad_s=momentum,
                    internal_joint_term_rad_s=terms.sum(),translation_rad_s=translation,**groups))
    with (out/"yaw-momentum-pairs.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=result[0]);writer.writeheader();writer.writerows(result)
    for r in result:
        if r["role"]=="first-support-a" and r["ms"]==0:print(r["reference"],r["world"],*[round(float(r[k]),3) for k in ("body_yaw_rad_s","total_momentum_term_rad_s","internal_joint_term_rad_s","neck_head","left_leg","right_leg")])


if __name__=="__main__":main()
