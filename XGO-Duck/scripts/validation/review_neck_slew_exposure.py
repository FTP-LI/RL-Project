"""Distinguish actual neck interventions from fork-to-fork drift before the first changed command."""
import argparse
import csv
from pathlib import Path
import numpy as np
from review_native_stand_transfer import OUT, CASES


def main(available=False,exact=False):
    out=OUT.with_name("getup-neck-event-replay" if exact else "getup-supported-neck-slew-training")
    rows=[]
    for seed,world in (((1262,133),(1262,109)) if exact else CASES):
        folder=out/f"seed-{seed}-world-{world}"
        if available and not (folder/"receipt.json").exists():continue
        with np.load(folder/"supported-neck-slew.npz") as z:
            mod=z["changes"];qs=z["qpos"];targets=z["targets"];samples=z["measurements"]
        first=int(samples[0,0])
        start=int(mod[0,0]) if len(mod) else first+len(targets)
        n=start-first
        for role in ("original-a","original-b"):
            with np.load(folder/(role+".npz")) as z:
                ref=z["qpos"];cmd=z["targets"]
            delta=np.max(abs(qs[:n*5]-ref[:n*5]),axis=1)
            ix=np.flatnonzero(delta>1e-5)
            if exact:
                assert mod.size and delta.max()==0 and np.array_equal(targets[:n],cmd[:n])
                np.testing.assert_allclose(targets[n]-cmd[n],np.eye(14)[int(mod[0,1])]*mod[0,-1],atol=2e-5,rtol=0)
            rows.append(dict(seed=seed,world=world,reference=role,changed_controls=len(mod),
                first_change_control=start if len(mod) else "",first_neck_delta_rad=float(mod[0,-1]) if len(mod) else "",
                pre_change_physics_samples=n*5,pre_change_max_position_component=float(delta.max()) if len(delta) else 0.,
                first_position_gap_over_1e_minus5_ms=4*(int(ix[0])+1) if len(ix) else "",
                pre_change_max_target_delta_rad=float(abs(targets[:n]-cmd[:n]).max()) if n else 0.))
    if not available:
        with (out/"paired-exposure.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    for r in rows:print(r)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--available",action="store_true");p.add_argument("--exact",action="store_true")
    args=p.parse_args();main(args.available,args.exact)
