"""Align three seed pairs at reference toe-off and freeze a one-channel replay probe."""
import argparse
import json
from pathlib import Path

import numpy as np

from analyze_first_walk_comparison import read, write_csv, tilt_degrees
from analyze_baseline_forward_amplitude import swing_events
from replay_first_walk_comparison import ROOT, REFERENCE, OFFICIAL_HASH, sha

BASE = ROOT/"records/experiments/baseline-forward-020/replay"
BASE_HASH = read(REFERENCE)["runs"]["baseline"]["onnx_sha256"]


def load_run(replay, seed, label, expected):
    folder, = (replay/f"{seed}-{label}/records/evaluations").glob("*preflight*")
    r = read(folder/"evaluation.json")
    v = read(folder/"verification.json")
    assert v["status"] == "passed" and v["report_sha256"] == sha(folder/"evaluation.json")
    assert r["model_sha256"] == expected and r["seed"] == seed and r["step_dt"] == .02
    assert read(folder/"forward.json")["command"] == [.2,0,0]
    return r,np.load(folder/"forward-trace.npz"),folder


def matched_reset(a,b,ra,rb):
    for key in ("initial_xy","initial_joint_positions"):
        np.testing.assert_array_equal(a[key],b[key])
    # Convert the model-relative obs angles back to absolute joint positions.
    x,y = [t["observations"][0].copy() for t in (a,b)]
    for obs,report in ((x,ra),(y,rb)):
        obs[:,6:20] += np.asarray(report["policy_home"])
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-6)
    return float(np.abs(x-y).max())


def first_signal(values, threshold):
    # Two adjacent samples on the same joint must exceed the cutoff in the same direction.
    flags = (np.abs(values[1:]) >= threshold) & (np.abs(values[:-1]) >= threshold) & (values[1:]*values[:-1]>0)
    steps = np.flatnonzero(flags.any(axis=1))
    return int(steps[0]+1) if len(steps) else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    episodes,detail,rank,checks,targets=[],[],[],[],{}
    for seed in (1001,1002,1003):
        rb,b,bd=load_run(BASE,seed,"baseline",BASE_HASH)
        rr,r,rd=load_run(args.replay,seed,"official",OFFICIAL_HASH)
        names=rr["model_metadata"]["joint_names"].split(",")
        assert rb["model_metadata"]["joint_names"].split(",")==names
        for key in ("packages","source_sha256","simulation_home","simulation_action_scale"):
            assert rb[key]==rr[key],key
        err=matched_reset(b,r,rb,rr)
        targets[str(seed)]=r["requested_joint_targets"]
        checks.append(dict(seed=seed,initial_max_delta=err,baseline=sha(bd/"forward-trace.npz"),reference=sha(rd/"forward-trace.npz")))
        leg=[i for i,n in enumerate(names) if any(t in n for t in ("hip","knee","ankle"))]
        for env in range(2):
            length=int(r["active"][:,env].sum())
            assert length<=int(b["active"][:,env].sum())
            c=r["contact"][:length,env]
            lift,alt,confirmed=swing_events(c)
            T=r["requested_joint_targets"][:length,env]-b["requested_joint_targets"][:length,env]
            A=r["joint_positions"][:length,env]-b["joint_positions"][:length,env]
            horizon=lift or length
            events={}
            for name,array in (("target",T),("angle",A)):
                for tol in (.015,.03,.06):
                    events[f"{name}_{int(tol*1000)}"]=first_signal(array[:horizon,leg],tol)
            different=np.flatnonzero((c!=b["contact"][:length,env]).any(axis=1))
            eq=read(rd/"forward.json")["episodes"][env]
            episodes.append(dict(seed=seed,env=env,lift=lift,first_swing_side=("right" if c[lift-1,0] else "left") if lift else "",
                alternation=alt,confirmed=confirmed,support_gap=int(different[0]+1) if len(different) else None,
                ref_vx=float(r["velocity"][:length,env,0].mean()),ref_outcome=eq["outcome"],**events))
            if lift and lift>2:
                # Select the largest median absolute measured difference on the last pre-lift step.
                # Only joints already showing a sustained target gap before lift are eligible.
                eligible=[first_signal(T[:lift-1, [j]],.03) is not None for j in leg]
                rank.append((np.abs(A[lift-2,leg]),eligible))
            for i in range(length):
                row=dict(seed=seed,env=env,step=i+1,rel_step=(i+1-lift if lift else ""),
                    base_left=int(b["contact"][i,env,0]),base_right=int(b["contact"][i,env,1]),
                    ref_left=int(c[i,0]),ref_right=int(c[i,1]))
                for j in leg:
                    row["target_delta_"+names[j]]=round(float(T[i,j]),6)
                    row["angle_delta_"+names[j]]=round(float(A[i,j]),6)
                detail.append(row)
    assert rank,"The reference did not take a step."
    medians=np.median([entry[0] for entry in rank],axis=0)
    eligible=np.all([entry[1] for entry in rank],axis=0)
    assert eligible.any(),"No joint shared an early target difference"
    best=int(np.argmax(np.where(eligible,medians,-1)))
    j=leg[best]
    duration=int(np.ceil(np.median([e["lift"] for e in episodes if e["lift"]])))
    plan=dict(joint=names[j],duration_steps=duration,baseline_hash=BASE_HASH,reference_hash=OFFICIAL_HASH,
              ranking=[dict(joint=names[k],median_gap_rad=float(m),eligible=bool(ok)) for k,m,ok in zip(leg,medians,eligible)],
              reference_targets={s:t[:duration,:,j].tolist() for s,t in targets.items()})
    write_csv(args.output/"events.csv",episodes)
    write_csv(args.output/"joint-differences.csv",detail)
    (args.output/"probe-plan.json").write_text(json.dumps(plan,indent=2)+"\n")
    (args.output/"pair-checks.json").write_text(json.dumps(checks,indent=2)+"\n")


if __name__=="__main__":
    main()
