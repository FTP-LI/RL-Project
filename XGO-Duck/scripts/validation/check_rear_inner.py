"""Attribute the height of one material heel point using both touchdown and shared clocks."""
import argparse
import json
import math
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from check_sole_edge import sole_model,geometry
from check_right_landing import touchdown,first_pair
from check_second_switch import PARENT
from analyze_first_reference_step import BASE_HASH,load_run,matched_reset
from analyze_first_walk_comparison import write_csv
from analyze_baseline_forward_amplitude import swing_events
from replay_first_walk_comparison import ROOT,sha

HIP=ROOT/"records/experiments/walk-sole-edge/final"
HIP_PLAN=ROOT/"records/reports/walk-sole-edge/plan.json"
PARTS=("trunk_roll","trunk_pitch_yaw","hip_roll","hip_pitch_yaw","knee","ankle")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--probe",type=Path)
    args=ap.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    info,t,_=load_run(PARENT,1003,"baseline",BASE_HASH)
    ih,h,_=load_run(HIP,1003,"baseline",BASE_HASH)
    names=info["model_metadata"]["joint_names"].split(",")
    m,d,g,v,ref,*_=sole_model()
    ad=[m.jnt_qposadr[m.joint(n).id] for n in names]
    groups=[[names.index("left_"+j) for j in joints] for joints in (("hip_roll",),("hip_pitch","hip_yaw"),("knee",),("ankle",))]
    cases={}
    material=None
    rows=[]
    for label,trace,e,report in (("original",t,0,info),("hip",h,0,ih),("success",t,1,info)):
        geo,z,_=geometry(trace,report)
        anchor=touchdown(trace,e)
        assert anchor=={"original":72,"hip":73,"success":54}[label]
        if material is None:
            material=int(z[anchor,e].argmin())
        q=trace["joint_positions"][:,e]
        rot=Rotation.from_quat(trace["root_quaternion"][:,e][:,[1,2,3,0]]).as_euler("xyz")
        targets=trace["requested_joint_targets"][:,e]
        cases[label]=(anchor,q,rot)
        for i in range(len(q)):
            r=geo[i,e]
            row=dict(group=label,step=i+1,rel=i-anchor,center_mm=r["center_mm"],minimum_mm=r["minimum_mm"],
                     rear_abs_mm=z[i,e][material],rear_rel_mm=z[i,e][material]-r["center_mm"],lowest_id=z[i,e].argmin(),
                     rear_id=material,left_N=r["left_N"],roll_deg=np.degrees(rot[i,0]),pitch_deg=np.degrees(rot[i,1]))
            for j in (n for n in names if n.startswith("left_")):
                row[j+"_actual"]=q[i,names.index(j)]
                row[j+"_target"]=targets[i,names.index(j)]
            rows.append(row)
    write_csv(out/"aligned.csv",rows)
    # Exact symmetric attribution over six groups: average marginal contributions across all replacement orders.
    diff=[]
    for mode,l0,l1 in (("event","original","hip"),("clock","original","hip"),("reference","hip","success")):
        a,qa,ra=cases[l0]
        b,qb,rb=cases[l1]
        for k in range(-30,9):
            i=a+k
            j=i if mode=="clock" else b+k
            values=[]
            for mask in range(64):
                angles=ra[i].copy()
                if mask&1: angles[0]=rb[j,0]
                if mask&2: angles[1:]=rb[j,1:]
                q=qa[i].copy()
                for n,ids in enumerate(groups,2):
                    if mask&(1<<n): q[ids]=qb[j,ids]
                d.qpos[3:7]=Rotation.from_euler("xyz",angles).as_quat()[[3,0,1,2]]
                d.qpos[ad]=q
                mujoco.mj_kinematics(m,d)
                values.append(1000*(v[material]-ref)@d.geom_xmat[g].reshape(3,3)[2])
            contrib={}
            for n,name in enumerate(PARTS):
                total=0.
                for mask in range(64):
                    if mask&(1<<n): continue
                    size=mask.bit_count()
                    total+=(values[mask|(1<<n)]-values[mask])/(6*math.comb(5,size))
                contrib[name]=total
            assert abs(sum(contrib.values())-(values[-1]-values[0]))<1e-9
            actual=[next(r["rear_rel_mm"] for r in rows if r["group"]==l and r["step"]==s+1) for l,s in ((l0,i),(l1,j))]
            np.testing.assert_allclose([values[0],values[-1]],actual,atol=.0001)
            diff.append(dict(mode=mode,relative=k,step_a=i+1,step_b=j+1,total=values[-1]-values[0],**contrib))
    write_csv(out/"orientation.csv",diff)

    clock=[r for r in diff if r["mode"]=="clock" and r["step_a"]>=58]
    onsets=[]
    for threshold in (.025,.05,.075):
        for part in PARTS:
            idx=first_pair(np.array([r[part] for r in clock]),threshold)
            seq=np.array([r[part] for r in clock])
            down=np.flatnonzero((seq[:-1]<=-threshold)&(seq[1:]<=-threshold))
            onsets.append(dict(first_down_step=None if not len(down) else clock[down[0]]["step_a"],part=part,threshold_mm=threshold,start_step=None if idx is None else clock[idx]["step_a"],
                               signed_mm=None if idx is None else clock[idx][part]))
    write_csv(out/"onsets.csv",onsets)
    negative=[r for r in onsets if r["threshold_mm"]==.05 and r["first_down_step"] is not None]
    assert min(negative,key=lambda r:r["first_down_step"])["part"]=="hip_roll"
    plan=json.loads(HIP_PLAN.read_text())
    plan["delta"]*=.5
    dest=out/"half-hip.json"
    if not args.probe:
        dest.write_text(json.dumps(plan,indent=2)+"\n")

    else:
        assert plan==json.loads(dest.read_text())
        results=[]
        audit=[]
        for seed in (1001,1002,1003):
            ori,base,_=load_run(PARENT,seed,"baseline",BASE_HASH)
            full,older,_=load_run(HIP,seed,"baseline",BASE_HASH)
            rep,tr,folder=load_run(args.probe,seed,"baseline",BASE_HASH)
            reset=matched_reset(older,tr,full,rep)
            receipt=rep["sole_height_probe"]
            assert receipt["plan_sha256"]==sha(dest)
            assert rep["stance_load_probe"]==full["stance_load_probe"] and rep["first_step_probe"]==full["first_step_probe"]
            expected=tr["policy_joint_targets"].copy()
            right=names.index("right_knee")
            left=names.index("left_knee")
            length=full["first_step_probe"]["duration_steps"]
            expected[:,:,right]=older["requested_joint_targets"][:,:,right]
            expected[:length,:,left]=older["requested_joint_targets"][:length,:,left]
            steps=list(range(plan["start"],plan["end"]+1)) if seed==plan["seed"] else []
            assert receipt["applied_steps"]==steps
            if steps:
                expected[steps[0]-1:steps[-1],plan["env"],names.index(plan["joint"])]+=plan["delta"]
            np.testing.assert_array_equal(expected,tr["requested_joint_targets"])
            stop=np.load(folder/"stop-trace.npz")
            np.testing.assert_array_equal(stop["requested_joint_targets"],stop["policy_joint_targets"])
            audit.append(dict(seed=seed,reset_max_error=reset,applied_steps=steps,trace_sha256=sha(folder/"forward-trace.npz")))
            for label,trace in (("original",base),("hip",older),("half",tr)):
                for e in (0,1):
                    c=trace["contact"][trace["active"][:,e],e]
                    a=touchdown(trace,e)
                    n=0
                    if a is not None:
                        for l,r in c[a:]:
                            if l or not r: break
                            n+=1
                    results.append(dict(seed=seed,env=e,group=label,landing=None if a is None else a+1,
                        left_off=n,confirmed_switch=swing_events(c)[2],steps=len(c),
                        falls=int(trace["fell_over"][:len(c),e].any()),mean_vx=float(trace["velocity"][:len(c),e,0].mean())))
            if seed==1003:
                geo,z,_=geometry(tr,rep)
                a=touchdown(tr,0)
                for i in range(len(tr["active"])):
                    r=geo[i,0]
                    row=dict(group="half",step=i+1,rel=None if a is None else i-a,center_mm=r["center_mm"],
                        minimum_mm=r["minimum_mm"],rear_abs_mm=z[i,0][material],rear_rel_mm=z[i,0][material]-r["center_mm"],
                        lowest_id=z[i,0].argmin(),rear_id=material,left_N=r["left_N"])
                    angles=Rotation.from_quat(tr["root_quaternion"][i,0,[1,2,3,0]]).as_euler("xyz",degrees=True)
                    row.update(roll_deg=angles[0],pitch_deg=angles[1])
                    for joint in (n for n in names if n.startswith("left_")):
                        row[joint+"_actual"]=tr["joint_positions"][i,0,names.index(joint)]
                        row[joint+"_target"]=tr["requested_joint_targets"][i,0,names.index(joint)]
                    rows.append(row)
        write_csv(out/"aligned.csv",rows)
        write_csv(out/"outcomes.csv",results)
        (out/"checks.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    main()
