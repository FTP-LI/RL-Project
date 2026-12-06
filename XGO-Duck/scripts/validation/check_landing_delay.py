"""Trace the two feet on a shared clock and around each measured touchdown."""
import argparse
import csv
import json
from pathlib import Path
import mujoco
import numpy as np
from check_rear_inner import HIP,HIP_PLAN
from check_second_switch import PARENT
from check_sole_edge import sole_model
from check_right_landing import touchdown,first_pair
from analyze_first_reference_step import BASE_HASH,load_run,matched_reset
from analyze_first_walk_comparison import write_csv
from analyze_baseline_forward_amplitude import swing_events
from replay_first_walk_comparison import ROOT,sha

HALF=ROOT/"records/experiments/walk-rear-inner/final"


def motion(info,t,e,label):
    m,d,lg,lv,lc,*_=sole_model()
    rg=m.geom("right_foot_collision").id
    mesh=m.geom_dataid[rg]
    start=m.mesh_vertadr[mesh]
    rv=m.mesh_vert[start:start+m.mesh_vertnum[mesh]].astype(float)
    la,ra=[m.site(s+"_foot").id for s in ("left","right")]
    names=info["model_metadata"]["joint_names"].split(",")
    ads=[m.jnt_qposadr[m.joint(n).id] for n in names]
    a=touchdown(t,e)
    data={k:t[k][:,e] for k in ("active","root_quaternion","joint_positions","requested_joint_targets",
          "foot_positions","foot_force_world","contact","velocity")}
    rows=[]
    for i in np.flatnonzero(data["active"]):
        d.qpos[3:7]=data["root_quaternion"][i]
        d.qpos[ads]=data["joint_positions"][i]
        mujoco.mj_kinematics(m,d)
        feet=data["foot_positions"][i]
        assert np.linalg.norm((feet[1]-feet[0])-(d.site_xpos[ra]-d.site_xpos[la]))<1e-5
        shift=feet[0,2]-d.site_xpos[la,2]
        zroot=1000*(d.qpos[2]+shift)
        def world_z(g,points):
            return 1000*(shift+d.geom_xpos[g,2]+points@d.geom_xmat[g].reshape(3,3)[2])
        right=world_z(rg,rv).min()
        center=float(world_z(lg,lc))
        row=dict(group=label,step=int(i)+1,rel=None if a is None else int(i)-a,
                 right_mm=right,left_center_mm=center,left_min_mm=world_z(lg,lv).min(),root_mm=zroot,
                 right_relative_mm=right-zroot,left_relative_mm=center-zroot,
                 left_N=-data["foot_force_world"][i,0,2],right_N=-data["foot_force_world"][i,1,2],
                 left_contact=int(data["contact"][i,0]),right_contact=int(data["contact"][i,1]),
                 lateral_mm_s=1000*data["velocity"][i,1])
        for n in ("left_hip_roll","right_hip_roll","right_knee","right_ankle"):
            j=names.index(n)
            row[n+"_target"]=data["requested_joint_targets"][i,j]
            row[n+"_actual"]=data["joint_positions"][i,j]
        for key in ("right_mm","left_center_mm","root_mm"):
            row[key+"_rate"]=(row[key]-rows[-1][key])/.02 if rows else None
        rows.append(row)
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--probe",type=Path)
    args=ap.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for label,path,e in (("original",PARENT,0),("full",HIP,0),("half",HALF,0),("success",PARENT,1)):
        rep,t,_=load_run(path,1003,"baseline",BASE_HASH)
        rows.extend(motion(rep,t,e,label))
    write_csv(out/"motion.csv",rows)
    fh={r["step"]:r for r in rows if r["group"]=="full"}
    hh={r["step"]:r for r in rows if r["group"]=="half"}
    diff=[]
    for i in range(1,101):
        r=dict(step=i)
        for key in ("right_mm","right_relative_mm","left_center_mm","left_relative_mm","root_mm","left_hip_roll_actual","left_hip_roll_target"):
            r[key]=float(fh[i][key])-float(hh[i][key])
        for foot,world in (("right_relative_mm","right_mm"),("left_relative_mm","left_center_mm")):
            assert abs(r[world]-r[foot]-r["root_mm"])<1e-9
        diff.append(r)
    write_csv(out/"full-minus-half.csv",diff)
    scans=[]
    for key,cut in (("right_mm",.05),("left_center_mm",.05),("root_mm",.05),("left_hip_roll_actual",.002)):
        for scale in (.5,1.,1.5):
            segment=[r for r in diff if 58<=r["step"]<=73]
            idx=first_pair(np.array([r[key] for r in segment]),cut*scale)
            scans.append(dict(signal=key,threshold=cut*scale,first=None if idx is None else segment[idx]["step"]))
    write_csv(out/"onsets.csv",scans)
    full=[r for r in rows if r["group"]=="full"]
    anchor=next(r["step"] for r in full if r["rel"]==0)
    swing_start=anchor-1
    while swing_start>1 and not full[swing_start-2]["right_contact"]:
        swing_start-=1
    plan=json.loads(HIP_PLAN.read_text())
    plan["end"]=swing_start-1
    assert plan["end"]==69
    dest=out/"early-end.json"
    if not args.probe:
        dest.write_text(json.dumps(plan,indent=2)+"\n")
    else:
        assert plan==json.loads(dest.read_text())
        results=[]
        audits=[]
        for seed in (1001,1002,1003):
            datasets={key:load_run(path,seed,"baseline",BASE_HASH) for key,path in
                      (("original",PARENT),("full",HIP),("half",HALF),("early_end",args.probe))}
            full,older,_=datasets["full"]
            info,tr,folder=datasets["early_end"]
            reset=matched_reset(older,tr,full,info)
            assert full["first_step_probe"]==info["first_step_probe"] and full["stance_load_probe"]==info["stance_load_probe"]
            receipt=info["sole_height_probe"]
            assert receipt["plan_sha256"]==sha(dest)
            steps=list(range(plan["start"],plan["end"]+1)) if seed==plan["seed"] else []
            assert receipt["applied_steps"]==steps
            names=info["model_metadata"]["joint_names"].split(",")
            target=tr["policy_joint_targets"].copy()
            lk,rk=names.index("left_knee"),names.index("right_knee")
            end=info["first_step_probe"]["duration_steps"]
            target[:end,:,lk]=older["requested_joint_targets"][:end,:,lk]
            target[:,:,rk]=older["requested_joint_targets"][:,:,rk]
            if steps:
                target[steps[0]-1:steps[-1],plan["env"],names.index(plan["joint"])]+=plan["delta"]
            np.testing.assert_array_equal(target,tr["requested_joint_targets"])
            stop=np.load(folder/"stop-trace.npz")
            np.testing.assert_array_equal(stop["policy_joint_targets"],stop["requested_joint_targets"])
            audits.append(dict(seed=seed,reset_delta=reset,applied_steps=steps,sha256=sha(folder/"forward-trace.npz")))
            for group,(_,tt,_) in datasets.items():
                for e in (0,1):
                    c=tt["contact"][tt["active"][:,e],e]
                    a=touchdown(tt,e)
                    streak=0
                    if a is not None:
                        for l,r in c[a:]:
                            if l or not r: break
                            streak+=1
                    results.append(dict(group=group,seed=seed,env=e,landing=None if a is None else a+1,
                        left_off=streak,confirmed_switch=swing_events(c)[2],steps=len(c),
                        fall=int(tt["fell_over"][:len(c),e].any()),mean_vx=float(tt["velocity"][:len(c),e,0].mean())))
            if seed==1003: rows.extend(motion(info,tr,0,"early_end"))
        write_csv(out/"motion.csv",rows)
        write_csv(out/"outcomes.csv",results)
        (out/"checks.json").write_text(json.dumps(audits,indent=2)+"\n")


if __name__=="__main__":
    main()
