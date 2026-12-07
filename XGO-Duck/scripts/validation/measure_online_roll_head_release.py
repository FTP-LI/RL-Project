"""At the last head contact before a large unsupported turn, measure the local head kinematics."""
import csv
import json
from pathlib import Path

import mujoco
import numpy as np

from classify_online_roll_failures import ROOT, SOURCE, checked
from render_getup_self_contact_physical import configured,Scene
from roll_metrics import progress

KEYS=("qpos","qvel","quaternion","ground_contact","head_contact","foot_contact")
ROLES=("selected-first","selected-repeat")


def take_window(folder,branch,worlds):
    arrays={k:[] for k in KEYS}
    for part in branch["chunks"]:
        if part["last"]<600 or part["first"]>700:
            continue
        with np.load(checked(folder/part["file"],part["sha256"])) as data:
            mask=(data["control"]>=600)&(data["control"]<=700)
            for key in KEYS:
                arrays[key].append(data[key][mask][:,worlds])
    result={k:np.concatenate(v) for k,v in arrays.items()}
    assert len(result["qpos"])==101
    result["angle"]=np.degrees(progress(result)[0])
    return result


def largest_head_gap(t,j):
    angle=t["angle"][:,j]
    ground=t["ground_contact"][:,j].astype(bool)
    choices=[]
    for i in range(1,len(ground)):
        if ground[i] or not ground[i-1] or not t["head_contact"][i-1,j] or t["foot_contact"][i-1,j].any():
            continue
        end=i
        while end+1<len(ground) and not ground[end+1]:
            end+=1
        gain=sum(np.maximum(0,np.diff(angle[i-1:end+1])))
        choices.append((gain,i-1,end))
    return max(choices,default=None)


def main():
    out=ROOT/"records/reports/online-roll-failure-stages"
    with (out/"all-scenes.csv").open() as f:
        status={(r["role"],int(r["world"])):r["stage"] for r in csv.DictReader(f)}
    worlds=[w for w in range(896) if {status[role,w] for role in ROLES}=={"angle","admitted"}]
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["online_route_with_entry_receipts"]
    collection=checked(ROOT/node["collection"],node["collection_sha256"])
    meta=json.loads(collection.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    ts=[take_window(collection.parent/role,meta["branches"][role],worlds) for role in ROLES]
    model=Scene(configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model)
    head=model.geom("robot/head_collision").id
    mesh=model.geom_dataid[head];body=model.geom_bodyid[head]
    v=model.mesh_vertadr[mesh];vertices=model.mesh_vert[v:v+model.mesh_vertnum[mesh]].astype(float)
    joints=("neck_pitch","head_pitch","head_yaw","head_roll")
    dofs=[model.jnt_dofadr[model.joint("robot/"+name).id] for name in joints]
    jac=np.zeros((3,model.nv))
    rows=[]
    for j,w in enumerate(worlds):
        ix=int(status[ROLES[1],w]=="angle")
        miss,good=ts[ix],ts[1-ix]
        gap=largest_head_gap(miss,j)
        if gap is None:
            continue
        gain,start,last=gap
        target=miss["angle"][start,j]
        # First forward crossing of the same geometric angle, independent of contact and joint motion.
        crossing=np.flatnonzero((good["angle"][:-1,j]<target)&(good["angle"][1:,j]>=target))
        if not len(crossing):
            continue
        i=crossing[0]
        match=i+int(abs(good["angle"][i+1,j]-target)<abs(good["angle"][i,j]-target))
        for label,t,k,role in (("miss",miss,start,ROLES[ix]),("pass",good,match,ROLES[1-ix])):
            data.qpos[:]=t["qpos"][k,j];data.qvel[:]=t["qvel"][k,j]
            mujoco.mj_kinematics(model,data);mujoco.mj_comPos(model,data)
            R=data.geom_xmat[head].reshape(3,3)
            point=data.geom_xpos[head]+R@vertices[np.argmin(vertices@R[2])]
            mujoco.mj_jac(model,data,jac,None,point,body)
            parts=jac[2]*data.qvel
            rows.append(dict(world=w,role=role,outcome=label,state=600+k,angle_deg=t["angle"][k,j],
                matching_error_deg=t["angle"][k,j]-target,failed_air_gain_deg=gain,failed_air_last=600+last,
                head_contact=int(t["head_contact"][k,j]),foot_contact=int(t["foot_contact"][k,j].any()),
                head_point_vz_mm_s=1000*parts.sum(),translation_mm_s=1000*parts[:3].sum(),
                trunk_rotation_mm_s=1000*parts[3:6].sum(),neck_lever_mm_per_rad=1000*jac[2,dofs[0]],
                **{name+"_mm_s":1000*parts[dof] for name,dof in zip(joints,dofs)}))
    assert rows
    with (out/"head-release-pairs.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print("paired",len(rows)//2,"eligible",len(worlds),"maximum angle mismatch",max(abs(r["matching_error_deg"]) for r in rows),flush=True)


if __name__=="__main__":
    main()
