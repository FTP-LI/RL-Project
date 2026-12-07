"""Compare the physical samples before and after the planned head-clearance change."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "records/reports"


def first(mask, control):
    selected = np.flatnonzero(mask)
    return int(control[selected[0]]) if len(selected) else None


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return int(max(edges[1::2]-edges[::2],default=0))


def review(seed, entry):
    folder = REPORTS / ("getup-training-floor-entry-dynamics" if entry else "getup-training-floor-dynamics")
    arms = ("original","original-repeat","floor-zero")
    traces = [np.genfromtxt(folder/f"seed-{seed}-{arm}.csv",names=True,delimiter=",") for arm in arms]
    assert all(np.array_equal(traces[0]["physics_step"], t["physics_step"]) for t in traces[1:])
    exact = all(np.array_equal(traces[0][k],traces[1][k]) for k in traces[0].dtype.names)
    with np.load(REPORTS/"getup-training-rearward-screen"/f"seed-{seed}.npz") as orig, np.load(REPORTS/"getup-training-floor-zero-screen"/f"seed-{seed}.npz") as new:
        addr=json.loads((REPORTS/"getup-training-floor-entry-dynamics"/"joint-addresses.json").read_bytes())[str(seed)]["qpos_joint_addresses"]
        delta=np.abs(new["planned_qpos"][:,addr]-orig["planned_qpos"][:,addr]).max(axis=1)
    change=first(delta>1e-5,np.arange(375,375+len(delta)))
    meta=json.loads((folder/f"seed-{seed}.json").read_bytes())
    output={"first_target_difference_control_over_1e-5_rad":change,"peak_joint_target_difference_rad":float(delta.max()),"exact_original_repeat":exact}
    for arm,trace in zip(arms,traces):
        dt=meta[arm]["physics_dt"]
        assert len(trace)==meta[arm]["steps"] and np.all(np.diff(trace["physics_step"])==1)
        end=int(trace["control"][-1])
        mask=(trace["head_bw"]<=.01)&(np.minimum(trace["left_bw"],trace["right_bw"])>=.10)
        post=trace["control"]>=375
        output[arm]=dict(last_control=end,first_30deg_after_375=first(post&(trace["tilt_deg"]>30),trace["control"]),
            first_head_load_after_375=first(post&(trace["head_bw"]>.01),trace["control"]),
            longest_head_free_bilateral_ms=round(longest(mask&post)*dt*1000,3),
            tilt_at_375_deg=float(trace["tilt_deg"][np.flatnonzero(post)[0]]) if post.any() else None,
            end_tilt_deg=float(trace["tilt_deg"][-1]))
    (folder/f"seed-{seed}-review.json").write_text(json.dumps(output,indent=2))
    print(seed, output, flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("seed",type=int)
    parser.add_argument("--from-entry",action="store_true")
    args=parser.parse_args()
    review(args.seed,args.from_entry)
