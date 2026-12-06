"""Use signed vertical ground reaction forces to align matched trials at left toe-off."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_first_reference_step import BASE_HASH, OFFICIAL_HASH, load_run, matched_reset
from analyze_first_walk_comparison import write_csv, read
from analyze_baseline_forward_amplitude import swing_events
from replay_first_walk_comparison import ROOT, sha

LABELS = ("baseline", "official", "knee")
KNEE_PLAN = ROOT/"records/reports/reference-step-020/probe-plan.json"


def data_for(root, seed, role):
    official = role == "official"
    report,t,folder = load_run(root/role, seed, "official" if official else "baseline",
                               OFFICIAL_HASH if official else BASE_HASH)
    spec = report["load_sensor"]
    assert spec["order"] == ["left_foot_collision","right_foot_collision"]
    assert spec["reduction"] == "netforce" and spec["frame"] == "world"
    stop = np.load(folder/"stop-trace.npz")
    weight = spec["robot_weight_N"]
    ratio = np.median(-stop["foot_force_world"][...,2].sum(axis=2))/weight
    assert 0.90 < ratio < 1.10, (seed,role,ratio)
    force = -t["foot_force_world"][...,2]
    assert np.isfinite(force).all() and force.min() >= -1e-5
    np.testing.assert_allclose(force[~t["contact"]],0,atol=1e-5)
    if role in ("knee","candidate"):
        assert report["first_step_probe"]["plan_sha256"]==sha(KNEE_PLAN)
    return report,t,folder,float(ratio)


def first_pair(flags):
    idx=np.flatnonzero(flags[1:] & flags[:-1])
    return int(idx[0]+1) if len(idx) else None


def through_lift(flags):
    if not flags[-1]:
        return None
    misses=np.flatnonzero(~flags)
    return int(misses[-1]+2) if len(misses) else 1


def com_right(t,env):
    feet=t["foot_positions"][:,env,:,:2]
    lateral=feet[0,1]-feet[0,0]
    lateral=lateral/np.linalg.norm(lateral)
    return 1000*((t["robot_com_world"][:,env,:2]-feet.mean(axis=1))@lateral)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    rows,events,checks,ranks,targets=[],[],[],[],{}
    for seed in (1001,1002,1003):
        ds={k:data_for(args.root,seed,k) for k in LABELS}
        rr,r,_,_=ds["official"]
        rb,b,_,_=ds["baseline"]
        rk,k,_,_=ds["knee"]
        names=rr["model_metadata"]["joint_names"].split(",")
        right=[i for i,n in enumerate(names) if n.startswith("right_")]
        knee=names.index("left_knee")
        targets[str(seed)]=r["requested_joint_targets"]
        for role,(report,t,folder,ratio) in ds.items():
            reset_error=matched_reset(b,t,rb,report)
            prev_root={"official":"reference-step-020/replay","knee":"reference-step-020/probe",
                       "baseline":"baseline-forward-020/replay"}[role]
            prev,= (ROOT/"records/experiments"/prev_root/f"{seed}-{'official' if role=='official' else 'baseline'}"/"records/evaluations").glob("*preflight*")
            orig=np.load(prev/"forward-trace.npz")
            orig_lifts=[swing_events(orig["contact"][:,e])[0] for e in range(2)]
            current_lifts=[swing_events(t["contact"][:,e])[0] for e in range(2)]
            assert orig_lifts==current_lifts,(role,seed,orig_lifts,current_lifts)
            checks.append(dict(seed=seed,model=role,trace_sha256=sha(folder/"forward-trace.npz"),
                weight_N=report["load_sensor"]["robot_weight_N"],stop_force_to_weight=ratio,
                initial_observation_max_delta=reset_error,original_lifts=orig_lifts,
                recorded_lifts=current_lifts))
        bw=rr["load_sensor"]["robot_weight_N"]
        for env in range(2):
            tc={role:-data[1]["foot_force_world"][:,env,:,2] for role,data in ds.items()}
            shares={role:f[:,1]/np.maximum(f.sum(axis=1),1e-9) for role,f in tc.items()}
            anchor,_,_=swing_events(r["contact"][:,env])
            if anchor:
                assert not r["contact"][anchor-1,env,0]
            horizon=anchor or len(tc["official"])
            ev=dict(seed=seed,env=env,lift=anchor)
            for level in (.5,.55,.60):
                ev[f"right_share_{int(level*100)}_until_lift"]=through_lift(shares["official"][:horizon]>level) if anchor else None
            for other in ("baseline","knee"):
                left=(tc[other][:horizon,0]-tc["official"][:horizon,0])/bw
                right_gain=(tc["official"][:horizon,1]-tc[other][:horizon,1])/bw
                for threshold in (.03,.05,.10):
                    ev[f"both_vs_{other}_{int(threshold*100)}pct"]=first_pair((left>=threshold)&(right_gain>=threshold)) if anchor else None
            events.append(ev)
            if anchor:
                gap=r["joint_positions"][:anchor-1,env][:,right]-k["joint_positions"][:anchor-1,env][:,right]
                cmd=r["requested_joint_targets"][:anchor-1,env][:,right]-k["requested_joint_targets"][:anchor-1,env][:,right]
                ranks.append((np.sqrt(np.mean(gap**2,axis=0)),np.sqrt(np.mean(cmd**2,axis=0))))
            for role,(report,t,_,_) in ds.items():
                axis=com_right(t,env)
                z=t["foot_positions"][:,env,0,2]
                for i in np.flatnonzero(t["active"][:,env]):
                    l,rt=tc[role][i]
                    rows.append(dict(seed=seed,env=env,model=role,step=int(i+1),
                        rel_step=(int(i+1-anchor) if anchor else ""),left_N=round(float(l),5),right_N=round(float(rt),5),
                        right_share=round(float(shares[role][i]),6),com_right_mm=round(float(axis[i]),4),
                        left_knee_rad=round(float(t["joint_positions"][i,env,knee]),6),
                        left_foot_rise_mm=round(float((z[i]-z[0])*1000),4),
                        left_contact=int(t["contact"][i,env,0]),right_contact=int(t["contact"][i,env,1])))
    assert len(ranks)>0
    angles=np.median([v[0] for v in ranks],axis=0)
    commands=np.median([v[1] for v in ranks],axis=0)
    eligible=commands>=.03
    assert eligible.any()
    best=int(np.argmax(np.where(eligible,angles,-1)))
    j=right[best]
    plan=dict(joint=names[j],baseline_hash=BASE_HASH,reference_hash=OFFICIAL_HASH,
              parent_plan_sha256=sha(KNEE_PLAN),duration_steps=100,
              ranking=[dict(joint=names[i],median_angle_rms_rad=float(a),median_target_rms_rad=float(c))
                       for i,a,c in zip(right,angles,commands)],
              reference_targets={s:t[:100,:,j].tolist() for s,t in targets.items()})
    write_csv(args.output/"loads.csv",rows)
    write_csv(args.output/"events.csv",events)
    for name,data in (("candidate-plan",plan),("checks",checks)):
        (args.output/(name+".json")).write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    main()
