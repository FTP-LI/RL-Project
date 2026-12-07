"""Replay the five measured roll-entry motor samples from one reconstructed state."""
import csv
import json
from pathlib import Path
import mujoco
import numpy as np
from compare_world216_entry import ROOT, REPORT, verified
from render_getup_self_contact_physical import Scene, configured


def collect():
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    def load(stage):
        node=nodes[stage]
        src=verified(ROOT/node["collection"],node["collection_sha256"])
        col=json.loads(src.read_bytes())
        b=col["branches"]["selected-first"]
        packet,= [p for p in b["boundaries"] if p["control"]==600]
        with np.load(verified(src.parent/"selected-first"/packet["file"],packet["sha256"])) as z:
            motor=z["motor"][:,216].copy()
        return src,b,col,motor
    src,branch,col,original=load("live_first_support_full_route")
    reference=load("neck_contact_full_route")[3]
    cfg=json.loads(verified(src.parent/"protocol.json",col["protocol_sha256"]).read_bytes())
    factor,=[t["new_factor"] for t in col["solver_roles"]["selected-first"]["transitions"] if t["control"]==600]
    def state(tick):
        chunk,=[p for p in branch["chunks"] if p["first"]<=tick<=p["last"]]
        with np.load(verified(src.parent/"selected-first"/chunk["file"],chunk["sha256"])) as z:
            i=tick-chunk["first"]
            return z["qpos"][i,216].copy(),z["qvel"][i,216].copy()
    start,velocity=state(600); actual,end_velocity=state(601)
    setup=configured(cfg)
    model=Scene(setup.scene,device="cpu").compile()
    model.opt.timestep=.004/factor
    assert factor==4 and original.shape==(5,model.nu)
    with np.load(ROOT/cfg["friction_development"]["startup_fields"]) as z:
        for name in ("dof_frictionloss","geom_friction","dof_damping"):
            getattr(model,name)[:]=z["expanded_"+name][216]
    names=[model.geom(i).name for i in range(model.ngeom)]
    print("geoms",names,flush=True)
    right={i for i,n in enumerate(names) if "right" in n and ("foot" in n or "sole" in n)}
    assert right
    plane,=np.where(model.geom_type==mujoco.mjtGeom.mjGEOM_PLANE)[0]
    joint=model.joint("robot/head_yaw").id
    motor,=np.where(model.actuator_trnid[:,0]==joint)[0]
    qadr=model.jnt_qposadr[joint]
    rows=[]
    for arm in ("original","repeat","reference-yaw"):
        data=mujoco.MjData(model)
        data.qpos[:]=start;data.qvel[:]=velocity
        mujoco.mj_forward(model,data)
        for i,packet in enumerate(original):
            data.ctrl[:]=packet
            if arm=="reference-yaw":data.ctrl[motor]=reference[i,motor]
            for sub in range(factor):
                mujoco.mj_step(model,data)
                force=0.
                for ix in range(data.ncon):
                    pair=set(data.contact[ix].geom)
                    if plane in pair and pair & right:
                        wrench=np.zeros(6);mujoco.mj_contactForce(model,data,ix,wrench)
                        force+=wrench[0]
                rows.append(dict(arm=arm,ms=(i*factor+sub+1),motor_ctrl=float(data.ctrl[motor]),
                    yaw_rad=float(data.qpos[qadr]),right_normal_n=float(force),
                    trunk_z_m=float(data.qpos[2]),roll_entry_control=600))
        if arm=="original":
            original_end=data.qpos.copy()
            evidence=dict(original_vs_recorded_head_yaw_rad=float(data.qpos[qadr]-actual[qadr]),
                original_vs_recorded_peak_joint_angle_error_rad=float(abs(data.qpos[7:]-actual[7:]).max()),
                original_vs_recorded_height_error_mm=float(1000*(data.qpos[2]-actual[2])),
                original_vs_recorded_peak_joint_velocity_error_rad_s=float(abs(data.qvel[6:]-end_velocity[6:]).max()))
        elif arm=="repeat":np.testing.assert_array_equal(original_end,data.qpos)
    with (REPORT/"world216-motor-replay.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    a,r,b=np.array_split(np.array([[row[k] for k in ("motor_ctrl","yaw_rad","right_normal_n","trunk_z_m")] for row in rows]),3)
    np.testing.assert_array_equal(a,r)
    evidence.update(end_yaw_difference_rad=float(b[-1,1]-a[-1,1]),peak_right_load_difference_n=float(abs(b[:,2]-a[:,2]).max()),
        right_impulse_difference_ns=float((b[:,2]-a[:,2]).sum()*model.opt.timestep),peak_motor_difference=float(abs(a[:,0]-b[:,0]).max()),right_geometries=[names[i] for i in sorted(right)])
    (REPORT/"world216-motor-replay.json").write_text(json.dumps(evidence,indent=2))
    print(evidence)


if __name__=="__main__":collect()
