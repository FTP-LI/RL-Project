"""Align the archived candidate, freeze one right-knee substitution, then verify its replay."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from analyze_first_reference_step import BASE_HASH, load_run, matched_reset
from analyze_first_walk_comparison import write_csv
from analyze_baseline_forward_amplitude import swing_events
from replay_first_walk_comparison import ROOT, sha

PARENT=ROOT/"records/experiments/walk-load-transfer/candidate"
PARENT_PLAN=ROOT/"records/reports/walk-load-transfer/candidate-plan.json"


def stages(trace,e):
    contact=trace["contact"][trace["active"][:,e],e]
    lift=np.flatnonzero(~contact[:,0] & contact[:,1])
    if not len(lift):
        return None,None
    i=int(lift[0])
    land=np.flatnonzero(contact[i+1:,0])
    return i, int(i+1+land[0]) if len(land) else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--replay",type=Path)
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    plan=json.loads(PARENT_PLAN.read_text())
    source,ref,folder=load_run(PARENT,1003,"baseline",BASE_HASH)
    names=source["model_metadata"]["joint_names"].split(",")
    j=names.index("right_knee")
    a,b=stages(ref,0),stages(ref,1)
    # Use the first two consecutive post-touchdown target differences >=0.05 rad
    # on the same joint with the same sign, before the successful second switch.
    sections=[ref["requested_joint_targets"][land:land+17,e] for e,(_,land) in enumerate((a,b))]
    delta=sections[1]-sections[0]
    hits=np.argwhere((abs(delta[:-1])>=.05)&(abs(delta[1:])>=.05)&(delta[:-1]*delta[1:]>0))
    offset=int(hits[0,0])
    assert hits[hits[:,0]==offset,1].tolist()==[j]
    endpoint=swing_events(ref["contact"][:,1])[2]-1
    template=ref["requested_joint_targets"][b[1]+offset:endpoint+1,1,j]
    evidence=[]
    for k in range(-8,34):
        for e,(lift,land) in enumerate((a,b)):
            i=lift+k
            force=-ref["foot_force_world"][i,e,:,2]
            row=dict(env=e,rel_step=k,step=i+1,left_N=float(force[0]),right_N=float(force[1]),
                     left_contact=int(ref["contact"][i,e,0]),right_contact=int(ref["contact"][i,e,1]))
            for col,key in (("target","requested_joint_targets"),("actual","joint_positions")):
                row.update({n+"_"+col:float(v) for n,v in zip(names,ref[key][i,e])})
            evidence.append(row)
    windows=[]
    episodes=[]
    paired=[]
    for seed in (1001,1002,1003):
        info,t,_=load_run(PARENT,seed,"baseline",BASE_HASH)
        assert info["stance_load_probe"]["plan_sha256"]==sha(PARENT_PLAN)
        for e in (0,1):
            lift,land=stages(t,e)
            if land is not None:
                start=land+offset
                track=plan["reference_targets"][str(seed)]
                for k,v in enumerate(template[:len(track)-start]):
                    track[start+k][e]=float(v)
                windows.append(dict(seed=seed,env=e,lift=lift+1,land=land+1,start=start+1,end=min(start+len(template),len(track))))
        if args.replay:
            ir,tr,_=load_run(args.replay,seed,"baseline",BASE_HASH)
            matched_reset(t,tr,info,ir)
            assert ir["stance_load_probe"]["plan_sha256"]==sha(out/"probe-plan.json")
            assert ir["first_step_probe"]==info["first_step_probe"]
            target=tr["requested_joint_targets"]
            np.testing.assert_array_equal(target[:,:,j],np.array(plan["reference_targets"][str(seed)],np.float32))
            other=[h for h in range(len(names)) if h not in (j,names.index("left_knee"))]
            np.testing.assert_array_equal(target[:,:,other],tr["policy_joint_targets"][:,:,other])
            left=names.index("left_knee")
            duration=info["first_step_probe"]["duration_steps"]
            np.testing.assert_array_equal(target[:duration,:,left],t["requested_joint_targets"][:duration,:,left])
            np.testing.assert_array_equal(target[duration:,:,left],tr["policy_joint_targets"][duration:,:,left])
            for e in (0,1):
                if seed==1003:
                    i0=stages(t,e)[0]
                    for i in range(i0-1,min(len(target),i0+34)):
                        for label,trace in (("parent",t),("probe",tr)):
                            f=-trace["foot_force_world"][i,e,:,2]
                            paired.append(dict(env=e,group=label,step=i+1,rel_step=i-i0,left_N=float(f[0]),right_N=float(f[1]),
                                left_contact=int(trace["contact"][i,e,0]),right_contact=int(trace["contact"][i,e,1]),
                                knee_target=float(trace["requested_joint_targets"][i,e,j]),knee_actual=float(trace["joint_positions"][i,e,j])))
                assert stages(tr,e)==stages(t,e)
                for group,trace in (("parent",t),("probe",tr)):
                    c=trace["contact"][trace["active"][:,e],e]
                    alternation=swing_events(c)[2]
                    lift,land=stages(trace,e)
                    episodes.append(dict(seed=seed,env=e,group=group,left_lift=lift+1 if lift is not None else None,
                        touchdown=land+1 if land is not None else None,confirmed_switch=alternation,
                        mean_vx=float(trace["velocity"][:len(c),e,0].mean()),steps=len(c),fall=int(trace["fell_over"][:len(c),e].any())))
    if not args.replay:
        write_csv(out/"aligned.csv",evidence)
        write_csv(out/"windows.csv",windows)
        (out/"probe-plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    else:
        assert plan==json.loads((out/"probe-plan.json").read_text())
        write_csv(out/"outcomes.csv",episodes)
        write_csv(out/"intervention.csv",paired)


if __name__=="__main__":
    main()
