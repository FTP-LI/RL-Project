"""Verify the one additional stance target and report real foot loads for every paired case."""
import argparse
from pathlib import Path

import numpy as np

from analyze_walk_load_transfer import LABELS, data_for, com_right, swing_events, matched_reset
from analyze_first_walk_comparison import write_csv,read,tilt_degrees
from replay_first_walk_comparison import sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    planfile=args.output/"candidate-plan.json"
    plan=read(planfile)
    episodes,anchor_rows,extra=[],[],[]
    for seed in (1001,1002,1003):
        ds={role:data_for(args.root,seed,role) for role in (*LABELS,"candidate")}
        report,t,folder,ratio=ds["candidate"]
        rr,ref,_,_=ds["official"]
        rk,knee,_,_=ds["knee"]
        matched_reset(knee,t,rk,report)
        assert report["stance_load_probe"]["plan_sha256"]==sha(planfile)
        names=report["model_metadata"]["joint_names"].split(",")
        j=names.index(plan["joint"])
        kj=names.index("left_knee")
        target=t["requested_joint_targets"]
        raw=t["policy_joint_targets"]
        other=[i for i in range(14) if i not in (j,kj)]
        np.testing.assert_array_equal(target[:,:,other],raw[:,:,other])
        np.testing.assert_array_equal(target[:,:,j],ref["requested_joint_targets"][:len(target),:,j])
        kd=report["first_step_probe"]["duration_steps"]
        np.testing.assert_array_equal(target[:kd,:,kj],knee["requested_joint_targets"][:kd,:,kj])
        np.testing.assert_array_equal(target[kd:,:,kj],raw[kd:,:,kj])
        stop=np.load(folder/"stop-trace.npz")
        np.testing.assert_array_equal(stop["requested_joint_targets"],stop["policy_joint_targets"])
        for e in (0,1):
            anchor=swing_events(ref["contact"][:,e])[0]
            for role,(report,t,d,ratio) in ds.items():
                mask=t["active"][:,e]
                ff=-t["foot_force_world"][mask,e,:,2]
                c=t["contact"][mask,e]
                lift,alt,stable=swing_events(c)
                left_off=np.flatnonzero(~c[:,0]&c[:,1])
                outcome=read(d/"forward.json")["episodes"][e]
                axis=com_right(t,e)
                episodes.append(dict(seed=seed,env=e,model=role,first_swing=lift,first_left_off=int(left_off[0])+1 if len(left_off) else None,
                    alternation=alt,confirmed_alternation=stable,steps=len(c),outcome=outcome["outcome"],
                    mean_vx=float(t["velocity"][mask,e,0].mean()),max_tilt_deg=float(tilt_degrees(t["root_quaternion"][mask,e]).max())))
                if anchor and len(ff)>=anchor:
                    i=anchor-1
                    anchor_rows.append(dict(seed=seed,env=e,step=anchor,model=role,left_N=float(ff[i,0]),right_N=float(ff[i,1]),
                        com_right_mm=float(axis[i]),left_knee_rad=float(t["joint_positions"][i,e,kj]),
                        right_joint_target_rad=float(t["requested_joint_targets"][i,e,j]),right_joint_angle_rad=float(t["joint_positions"][i,e,j]),
                        left_foot_rise_mm=float(1000*(t["foot_positions"][i,e,0,2]-t["foot_positions"][0,e,0,2]))))
                if role=="candidate":
                    for i,(l,r) in enumerate(ff):
                        extra.append(dict(seed=seed,env=e,model=role,step=i+1,rel_step=i+1-anchor if anchor else "",
                            left_N=round(float(l),5),right_N=round(float(r),5),right_share=round(float(r/max(l+r,1e-9)),6),
                            com_right_mm=round(float(axis[i]),4),left_knee_rad=round(float(t["joint_positions"][i,e,kj]),6),
                            left_foot_rise_mm=round(float(1000*(t["foot_positions"][i,e,0,2]-t["foot_positions"][0,e,0,2])),4),
                            left_contact=int(c[i,0]),right_contact=int(c[i,1])))
    write_csv(args.output/"candidate-loads.csv",extra)
    write_csv(args.output/"at-reference-lift.csv",anchor_rows)
    write_csv(args.output/"outcomes.csv",episodes)


if __name__=="__main__":
    main()
