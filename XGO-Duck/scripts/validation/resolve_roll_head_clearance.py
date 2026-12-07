"""Compare head clearance and its velocity components at equal rotation in paired releases."""
import argparse
import csv
import json
from pathlib import Path
import mujoco
import numpy as np
from render_getup_self_contact_physical import configured,Scene
from trace_full_route_admission import checked,table


def main(stage):
    out=Path("records/reports/live-first-support-full-route")
    with (out/(stage+"-angle-aligned.csv")).open() as f:
        pairs=[r for r in csv.DictReader(f) if int(r["geometric_deg"]) in (120,135,150,165,180,195,210)]
    node=json.loads(Path("project.json").read_bytes())["goal_execution"][stage]
    src=Path(node["collection"]);checked(src,node["collection_sha256"])
    col=json.loads(src.read_bytes())
    cfg=json.loads(Path(node["protocol"]).read_bytes());model=Scene(configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model)
    head=model.geom("robot/head_collision").id
    body=model.geom_bodyid[head]
    mesh=model.geom_dataid[head]
    first=model.mesh_vertadr[mesh]
    vertices=model.mesh_vert[first:first+model.mesh_vertnum[mesh]].astype(float)
    assert model.geom_type[head]==mujoco.mjtGeom.mjGEOM_MESH
    floor=np.flatnonzero(model.geom_type==mujoco.mjtGeom.mjGEOM_PLANE).item()
    joints=("neck_pitch","head_pitch","head_yaw","head_roll")
    dofs=[model.jnt_dofadr[model.joint("robot/"+n).id] for n in joints]
    jac=np.zeros((3,model.nv))
    info={}
    for role,branch in col["branches"].items():
        targets=[]
        for r in pairs:
            prefix="failed" if r["failed_role"]==role else "successful"
            w=int(r["world"]);deg=int(r["geometric_deg"])
            state=600+float(r[prefix+"_time_ms"])/20
            targets.append((w,deg,state))
        needed={(w,k) for w,_,state in targets for k in [int(np.floor(state)),int(np.floor(state))+1]}
        measured={}
        for part in branch["chunks"]:
            keys=[(w,k) for w,k in needed if part["first"]<=k<=part["last"]]
            if not keys:continue
            file=src.parent/role/part["file"];checked(file,part["sha256"])
            with np.load(file) as z:qpos=z["qpos"];qvel=z["qvel"]
            for w,k in keys:
                i=k-part["first"];data.qpos[:]=qpos[i,w];data.qvel[:]=qvel[i,w]
                mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
                R=data.geom_xmat[head].reshape(3,3)
                low=np.argmin(vertices@R[2])
                point=data.geom_xpos[head]+R@vertices[low]
                mujoco.mj_jac(model,data,jac,None,point,body)
                parts=jac[2]*data.qvel
                other=parts[6:].sum()-parts[dofs].sum()
                measured[w,k]=np.array([point[2]-data.geom_xpos[floor,2],parts.sum(),parts[:3].sum(),
                                        parts[3:6].sum(),*parts[dofs],other])
        for w,deg,state in targets:
            k=int(np.floor(state));a=state-k
            info[role,w,deg]=(1-a)*measured[w,k]+a*measured[w,k+1]
    rows=[]
    names=["clearance_mm","vertical_mm_s","translation_mm_s","trunk_rotation_mm_s"]+[j+"_mm_s" for j in joints]+["other_joint_mm_s"]
    for r in pairs:
        w=int(r["world"]);deg=int(r["geometric_deg"])
        fail=info[r["failed_role"],w,deg]*1000;good=info[r["successful_role"],w,deg]*1000
        for v in (fail,good):np.testing.assert_allclose(v[1],v[2:].sum(),atol=1e-6)
        row=dict(world=w,geometric_deg=deg,failed_role=r["failed_role"],successful_role=r["successful_role"])
        for name,a,b in zip(names,fail,good):
            row["failed_"+name]=a;row["successful_"+name]=b;row["difference_"+name]=a-b
        rows.append(row)
    table(out/(stage+"-head-clearance.csv"),rows)
    for deg in (150,165,180,195,210):
        group=[r for r in rows if r["geometric_deg"]==deg]
        print(deg,len(group),{k:round(float(np.mean([r["difference_"+k] for r in group])),2) for k in names[:6]})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage");main(p.parse_args().stage)
