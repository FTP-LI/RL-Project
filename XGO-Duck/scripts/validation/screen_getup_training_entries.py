"""Find independent training-bank poses at control 175 and fit supported standing endpoints."""
import argparse
import hashlib
import json
import mujoco
import numpy as np

from screen_getup_terminal_height_reserve import ROOT,checked,geometry,write_rows
from screen_getup_upright_stance import solve


def main(seed):
    goals=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    source=goals["nominal_low_friction_roll_multi_entry_bank_s"+str(seed)]
    assert seed in (1262,1263) and source["training_entry_seed"]==seed
    src=checked(ROOT/source["collection"],source["collection_sha256"])
    col=json.loads(src.read_bytes())
    assert not col["hardware_io"] and not col["reserved_seed_used"]
    trial=goals["getup_dwell_timing"]
    cfg=json.loads(checked(ROOT/trial["protocol"],trial["protocol_sha256"]).read_bytes())
    source_cfg=json.loads(checked(ROOT/source["protocol"],source["protocol_sha256"]).read_bytes())
    assert source_cfg["walking"]["joint_names"]==cfg["walking"]["joint_names"]
    part=next(p for p in col["chunks"] if p["first"]<=175<=p["last"])
    with np.load(checked(src.parent/part["file"],part["sha256"])) as z:
        i=175-part["first"];assert z["control"][i]==175
        q=z["qpos"][i];mode=z["mode"][i]
        contact=np.column_stack([z["head_contact"][i],z["original_feet"][i]])
    with np.load(checked(src.parent/"release-poses.npz",col["release_sha256"])) as z:posture=z["poses"]
    crit=cfg["environment"]["criteria"]
    tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
    candidates=(mode==0)&contact.all(1)&(tilt>=25)&(tilt<=40)&(abs(q[:,2]-crit["nominal_height_m"])<=crit["height_tolerance_m"])
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model);addr=col["qpos_joint_addresses"]
    assert [model.jnt_qposadr[model.joint("robot/"+n).id] for n in cfg["walking"]["joint_names"]]==addr
    normal=np.array(cfg["left_hip"]["pivot"]["sole_normal_local"])
    stand=np.array(cfg["policy_home"]["stand-and-base"])
    out=ROOT/"records/reports/getup-training-entry-screen";out.mkdir(exist_ok=True)
    rows=[];poses={}
    for w in np.flatnonzero(candidates):
        start=q[w].astype(float)
        # Saved samples contain contact booleans. Check both possible mobile-foot choices
        # if fixed feet fail, so unknown live foot loads cannot silently choose a side.
        for mobile,label in ((None,"both-fixed"),(0,"left-mobile"),(1,"right-mobile")):
            fit,end=solve(model,data,start,addr,normal,stand,crit["nominal_height_m"],
                          adapt_height=True,adapt_pitch=True,adapt_roll=True,mobile_foot=mobile)
            rows.append(dict(seed=seed,world=int(w),actual_pose=posture[w],source_control=175,anchor=label,
                             initial_tilt_deg=tilt[w],initial_height_mm=1000*start[2],**fit))
            if fit["eligible"]:
                poses[f"w{w}_{label}"]=end
                if mobile is None:break
        print(seed,int(w),len(poses),flush=True)
    write_rows(out/f"seed-{seed}.csv",rows)
    np.savez_compressed(out/f"seed-{seed}-endpoints.npz",**poses)
    info=dict(training_seed=seed,worlds=len(q),contact_and_pose_candidates=int(candidates.sum()),
              feasible_worlds=len({r["world"] for r in rows if r["eligible"]}),source_collection_sha256=source["collection_sha256"],
              source_chunk_sha256=part["sha256"],solver_config_sha256=trial["protocol_sha256"],measured_solver_loads_at_175=False)
    (out/f"seed-{seed}.json").write_text(json.dumps(info,indent=2))
    print(info,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("seed",type=int,choices=[1262,1263]);main(parser.parse_args().seed)
