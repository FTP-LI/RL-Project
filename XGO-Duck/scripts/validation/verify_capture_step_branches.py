"""Validate the common physics prefix, exact first changed packet and qualifying gains across all six entries."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
CASES=((1262,47),(1262,133),(1262,109),(1263,174),(1263,406),(1263,121))


def main(official=False, available=False,runtime=False):
    out=ROOT/"records/reports"/("getup-official-capture-step" if official else "getup-capture-step-training")
    role="official-forward-capture" if official else "forward-capture-step"
    rows=[]
    if runtime:out=out.with_name("getup-runtime-capture-step")
    if runtime:role="runtime-forward-capture"
    for seed,w in CASES:
        case=out/f"seed-{seed}-world-{w}"
        if available and not (case/"receipt.json").exists():continue
        info=json.loads((case/"receipt.json").read_bytes())
        k=info["fork_control"];i=k-300;n=info["common_prefix_physics_samples"]
        assert n==5*i
        with np.load(case/(role+".npz")) as z:
            candidate=z["targets"];pose=z["qpos"];a=z["measurements"];changes=z["changes"]
        receipt=info["capture_request"]
        assert len(changes)==receipt["requested_packets"]
        if receipt["start"] is not None:
            assert k==receipt["start"]==changes[0,0]
            np.testing.assert_array_equal(changes[:,0],np.arange(k,k+len(changes)))
        else:assert not len(changes) and k==550
        observed=len(set(changes[abs(changes[:,-1])>3e-5,0]))
        assert info["arms"][role]["changed_controls"]==observed
        deltas=[]
        for original in ("original-a","original-b"):
            with np.load(case/(original+".npz")) as z:
                np.testing.assert_array_equal(pose[:n],z["qpos"][:n])
                np.testing.assert_array_equal(a[:n],z["measurements"][:n])
                np.testing.assert_array_equal(candidate[:i],z["targets"][:i])
                difference=candidate[i]-z["targets"][i]
            if len(changes):
                assert abs(float(changes[0,-1])-difference[int(changes[0,1])])<2e-5
                np.testing.assert_allclose(abs(changes[0,-1]),max(abs(difference)),atol=2e-5,rtol=0)
            else:np.testing.assert_allclose(difference,0,atol=2e-5,rtol=0)
            deltas.append(float(max(abs(difference))))
        rows.append(dict(seed=seed,world=w,common_physics_steps=n,request_control=receipt["start"],
                         requested_packets=len(changes),changed_packets=observed,max_first_rad=max(deltas)))
    if not available:
        with (out/"branch-witness.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--official",action="store_true");p.add_argument("--available",action="store_true")
    p.add_argument("--runtime",action="store_true")
    args=p.parse_args();main(args.official,args.available,args.runtime)
