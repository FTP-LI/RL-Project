"""Resolve measured rolling angular momentum into body contributions about the robot COM."""
import csv
import json
import mujoco
import numpy as np
from screen_getup_terminal_height_reserve import ROOT, checked, geometry, write_rows


def main():
    source=ROOT/"records/reports/getup-guidance-full-route"
    target=ROOT/"records/reports/roll-supported-momentum"
    target.mkdir(exist_ok=True)
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_guidance_full_route"]
    file=checked(ROOT/node["collection"],node["collection_sha256"])
    raw=json.loads(file.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model)
    root=model.body("robot/trunk_base").id
    groups={}
    roots={int(model.jnt_bodyid[model.joint("robot/"+joint).id]):group for joint,group in
           (("left_hip_yaw","left_leg"),("right_hip_yaw","right_leg"),("neck_pitch","head_neck"))}
    for b in range(root,model.nbody):
        if model.body_rootid[b]!=root or model.body_mass[b]==0:continue
        parent=b
        while parent!=root and parent not in roots:
            parent=model.body_parentid[parent]
        groups[b]=roots.get(parent,"trunk")
    assert set(groups.values())=={"left_leg","right_leg","head_neck","trunk"}
    with (source/"roll-loss-series.csv").open() as f:
        pairing={(r["role"],int(r["ms"])):r for r in csv.DictReader(f) if int(r["miss"])==103}
    totals=[];membership={model.body(b).name:g for b,g in groups.items()}
    for role,br in raw["branches"].items():
        states={}
        for part in br["chunks"]:
            lo,hi=max(600,part["first"]),min(620,part["last"])
            if lo>hi:continue
            with np.load(checked(file.parent/role/part["file"],part["sha256"])) as z:
                sl=slice(lo-part["first"],hi-part["first"]+1)
                states.update(zip(range(lo,hi+1),zip(z["qpos"][sl,[103,874]],z["qvel"][sl,[103,874]],z["ground_contact"][sl,[103,874]],z["head_contact"][sl,[103,874]])))
        for j,w in enumerate((103,874)):
            for k,(qs,vs,ground,head) in sorted(states.items()):
                data.qpos[:]=qs[j];data.qvel[:]=vs[j];mujoco.mj_forward(model,data);mujoco.mj_subtreeVel(model,data)
                if k==600:
                    axis=data.xmat[root].reshape(3,3)[:,1].copy();axis[2]=0;axis/=np.linalg.norm(axis)
                center=data.subtree_com[root]
                parts={g:np.zeros(3) for g in set(groups.values())}
                for b,g in groups.items():
                    linear=np.zeros((3,model.nv));angular=np.zeros_like(linear)
                    mujoco.mj_jacBodyCom(model,data,linear,angular,b)
                    rotation=data.ximat[b].reshape(3,3)
                    spin=rotation@(model.body_inertia[b]*(rotation.T@(angular@data.qvel)))
                    orbital=np.cross(data.xipos[b]-center,model.body_mass[b]*(linear@data.qvel))
                    parts[g]+=spin+orbital
                reconstructed=sum(parts.values())
                np.testing.assert_allclose(reconstructed,data.subtree_angmom[root],atol=1e-8,rtol=1e-6)
                ms=20*(k-600);pair=pairing[role,ms];prefix="miss" if j==0 else "ref"
                assert int(pair["matched"])==874 and bool(int(pair[prefix+"_ground"]))==bool(ground[j])
                totals.append(dict(role=role,world=w,ms=ms,ground=int(ground[j]),head=int(head[j]),
                    supported_deg=pair[prefix+"_supported"],turn_deg=pair[prefix+"_geom"],
                    sagittal_momentum=float(reconstructed@axis),
                    **{g:float(parts[g]@axis) for g in sorted(parts)}))
    write_rows(target/"momentum.csv",totals)
    write_rows(target/"body-groups.csv",[dict(body=b,group=g) for b,g in membership.items()])
    print(membership,flush=True)
    for role in raw["branches"]:
        for t in (0,100,220,400):
            s={r["world"]:r for r in totals if r["role"]==role and r["ms"]==t}
            print(role,t,{k:round(s[874][k]-s[103][k],6) for k in ["sagittal_momentum",*sorted(set(groups.values()))]})


if __name__=="__main__":
    main()
