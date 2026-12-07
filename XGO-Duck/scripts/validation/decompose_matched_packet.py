"""Account for body-rate differences using whole-robot angular momentum and relative joint motion."""
import csv
import json
from pathlib import Path
import mujoco
import numpy as np
from render_getup_self_contact_physical import configured,Scene


def main():
    out=Path("records/reports/getup-first-pitch-packet")
    cfg=json.loads(Path("configs/experiments/getup_first_pitch_packet.json").read_bytes())
    model=Scene(configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model)
    trunk=model.body("robot/trunk_base").id
    names=[model.joint(model.dof_jntid[j]).name.split("/")[-1] for j in range(6,model.nv)]
    rows=[]
    for w in (176,404):
        packet=json.loads((out/f"world-{w}.json").read_bytes())
        for j in range(5):
            values=[]
            for trial in packet["trials"]:
                sample=trial["samples"][j]
                data.qpos[:]=sample["qpos"];data.qvel[:]=sample["qvel"]
                mujoco.mj_forward(model,data);mujoco.mj_subtreeVel(model,data)
                A=np.zeros((3,model.nv))
                mujoco.mj_angmomMat(model,data,A,trunk)
                inv=np.linalg.inv(A[:,3:6])
                H=data.subtree_angmom[trunk].copy()
                shift=-inv@A[:,:3]@data.qvel[:3]
                relative=(-inv@A[:,6:])*data.qvel[6:]
                omega=data.qvel[3:6].copy()
                np.testing.assert_allclose(inv@H+shift+relative.sum(axis=1),omega,atol=1e-7,rtol=0)
                values.append((omega,inv,H,shift,relative))
            v,B,G,u,joint=values[-1]
            for label,(ref,C,H,s,base) in zip(("a","b"),values[:2]):
                impulse=B@(G-H)
                inertia=(B-C)@H
                internal=joint-base
                reconstructed=impulse+inertia+(u-s)+internal.sum(axis=1)
                np.testing.assert_allclose(reconstructed,v-ref,atol=2e-7,rtol=0)
                for axis,name in enumerate(("roll","pitch","yaw")):
                    index=np.argmax(np.abs(internal[axis]))
                    rows.append(dict(world=w,time_ms=(j+1)*4,original=label,axis=name,
                        rate_difference=v[axis]-ref[axis],momentum_difference=impulse[axis],configuration_difference=inertia[axis],
                        translation_difference=(u-s)[axis],relative_joint_difference=internal[axis].sum(),
                        largest_relative_joint=names[index],largest_relative_contribution=internal[axis,index]))
    with (out/"packet-rate-components.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for r in rows:
        if r["axis"]=="yaw" and r["time_ms"]==20 and r["original"]=="a":
            print(r)


if __name__=="__main__":
    main()
