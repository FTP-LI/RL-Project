"""Read three physics branches from one common standing entry per training case."""
import csv
from pathlib import Path
import numpy as np
from review_native_stand_transfer import CASES, OUT


def first_run(mask, duration):
    hits = np.flatnonzero(np.convolve(mask.astype(int), np.ones(duration, int), mode="valid") == duration)
    return "" if len(hits) == 0 else int((hits[0] + 1) * 4)


def main(com_wait=False):
    root = OUT.with_name("getup-stand-forward-speed-training" if com_wait else "getup-stand-history-training")
    candidate="wait-forward-speed" if com_wait else "first-stand-history"
    rows = []
    for seed, world in CASES:
        folder = root / f"seed-{seed}-world-{world}"
        for role in ("original-a", "original-b", candidate):
            with np.load(folder / (role + ".npz")) as data:
                samples = data["measurements"]
                targets = data["targets"]
            assert samples.shape == (len(targets)*5, 7)
            head, left, right = samples[:,2:5].T
            both = np.minimum(left,right) >= .10
            if role == "original-a":
                first = targets[0].copy()
            rows.append(dict(seed=seed,world=world,role=role,first_changed_joints=int((abs(targets[0]-first)>3e-5).sum()),
                             first_20ms_head_load_ms=first_run(head>.01,5),
                             first_20ms_loss_of_bilateral_support_ms=first_run(~both,5),
                             first_20ms_tilt_over_15deg_ms=first_run(samples[:,6]>15,5),
                             bilateral_support_first_400ms=int(4*both[:100].sum())))
    with (root/"support-events.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--com-wait",action="store_true")
    main(parser.parse_args().com_wait)
