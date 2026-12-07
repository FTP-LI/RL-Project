"""Shift planned COM rearward before neck motion while preserving its control-by-control schedule."""
import argparse
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from screen_getup_terminal_height_reserve import ROOT,checked,geometry,SelfContact,inspect,balance,write_rows
import json


def plan(model, d, original, addresses, joint_names, head_floor=None):
    ids = [model.geom("robot/" + side + "_foot_collision").id for side in ("left", "right")]
    root = model.body("robot/trunk_base").id
    addr = np.asarray(addresses)
    legs = [i for i, name in enumerate(joint_names) if name.startswith(("left_", "right_"))]
    active = np.r_[np.arange(6), addr[legs] - 1]
    geom = model.geom("robot/head_collision").id
    mesh = model.geom_dataid[geom]
    offset = model.mesh_vertadr[mesh]
    head_vertices = model.mesh_vert[offset:offset+model.mesh_vertnum[mesh]]
    poses=[];rows=[];guess=np.zeros(len(active));guard=SelfContact(model,d,original[0])
    for k in range(375,400+len(original)):
        original_q=original[max(0,k-400)]
        d.qpos[:]=original_q;mujoco.mj_forward(model,d);positions=d.geom_xpos[ids].copy();rot=d.geom_xmat[ids].reshape(2,3,3).copy()
        forward=d.xmat[root].reshape(3,3)[:2,0].copy();forward/=np.linalg.norm(forward)
        # 8 mm covers the observed 5.0–7.8 mm of outward travel at the previous crossing.
        fraction=np.clip((k-375)/25,0,1);distance=.008*fraction**2*(3-2*fraction)
        original_com=d.subtree_com[root,:2].copy();desired=original_com-distance*forward
        lo=np.full(model.nv,-.6);hi=-lo;lo[:3]=-.035;hi[:3]=.035
        for j in range(1,model.njnt):
            if model.jnt_limited[j]:
                dof=model.jnt_dofadr[j];bounds=model.jnt_range[j]-original_q[model.jnt_qposadr[j]]
                lo[dof]=max(lo[dof],min(-1e-8,bounds[0]));hi[dof]=min(hi[dof],max(1e-8,bounds[1]))
        if poses:
            leg_addr=addr[legs]
            center=poses[-1][leg_addr]-original_q[leg_addr]
            lo[leg_addr-1]=np.maximum(lo[leg_addr-1],center-.039)
            hi[leg_addr-1]=np.minimum(hi[leg_addr-1],center+.039)
            assert np.all(hi[active]>lo[active])
        delta=np.zeros(model.nv)
        def residual(x):
            q=original_q.copy();delta[active]=x;mujoco.mj_integratePos(model,q,delta,1.)
            d.qpos[:]=q;mujoco.mj_forward(model,d)
            foot_rot=d.geom_xmat[ids].reshape(2,3,3)@rot.transpose(0,2,1)
            extra_floor = []
            if head_floor is not None:
                # The target may include clearance from the geometry check threshold.
                z = head_vertices @ d.geom_xmat[geom].reshape(3,3)[2] + d.geom_xpos[geom,2]
                extra_floor = [max(0., head_floor - z.min()) / .0001]
            return np.r_[extra_floor, ((d.geom_xpos[ids]-positions)/.00010).ravel(),(Rotation.from_matrix(foot_rot).as_rotvec()/.001).ravel(),
                (d.subtree_com[root,:2]-desired)/.0002,delta[2]/.0003,delta[3:6]/.025,x/.5,
                np.maximum(0.,guard.depths()-guard.allow)/.00018]
        opt=least_squares(residual,np.clip(guess,lo[active]+1e-10,hi[active]-1e-10),bounds=(lo[active],hi[active]),max_nfev=45)
        guess=opt.x;residual(guess);q=d.qpos.copy()
        shift=float((original_com-d.subtree_com[root,:2])@forward)*1000
        measured=inspect(model,d,q);load=balance(model,d,q,.8);extra=1000*np.maximum(0,guard.depths()-guard.initial).max()
        rows.append(dict(control=k,requested_rearward_mm=1000*distance,planned_rearward_mm=shift,
             maximum_joint_step_rad=float(np.max(abs(q[addr]-poses[-1][addr]))) if poses else 0.,
             extra_self_mm=extra,static_ok=int(load['feasible']),**measured))
        poses.append(q)
    np.testing.assert_allclose(poses[0],original[0],atol=1e-7,rtol=0)
    return np.asarray(poses), rows


def main(seed, head_floor=None):
    registry=json.loads((ROOT / "project.json").read_bytes())["goal_execution"]
    bank=registry[f"nominal_low_friction_roll_multi_entry_bank_s{seed}"]
    collection=json.loads(checked(ROOT/bank["collection"],bank["collection_sha256"]).read_bytes())
    current=registry["getup_dwell_timing"]
    cfg=json.loads(checked(ROOT/current["protocol"],current["protocol_sha256"]).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model)
    folder=ROOT/"records/reports/getup-training-neck-screen"
    with np.load(folder/f"seed-{seed}.npz") as sample:
        poses,rows=plan(model,data,sample["planned_qpos"],collection["qpos_joint_addresses"],cfg["walking"]["joint_names"], head_floor)
    out=ROOT/"records/reports"/("getup-training-head-floor-screen" if head_floor == -.0005 else "getup-training-floor-zero-screen" if head_floor == 0. else "getup-training-rearward-screen")
    out.mkdir(exist_ok=True)
    write_rows(out/f"seed-{seed}.csv",rows)
    np.savez_compressed(out/f"seed-{seed}.npz",planned_qpos=poses)
    print(seed,len(rows),sum(r["static_ok"]*r["support_ok"] for r in rows),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int,choices=(1262,1263))
    parser.add_argument("--head-floor",action="store_true")
    parser.add_argument("--floor-zero",action="store_true")
    args=parser.parse_args()
    if args.floor_zero and args.head_floor: parser.error("choose one floor target")
    main(args.seed,0. if args.floor_zero else -.0005 if args.head_floor else None)
