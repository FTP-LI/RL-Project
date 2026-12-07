"""Count the final consecutive supported settling time on paired physics releases."""
import csv
import json
import numpy as np
from review_native_stand_transfer import CASES, OUT


def main(com_wait=False,neck_slew=False,capture_step=False,exact_neck=False,official_step=False,runtime=False,moving_edge=False,zero_speed=False,pressure_share=False,pressure_planar=False,pressure_patch=False,path_window=False,outward_force=False,counter_moment=False,pitch_hold=False):
    folder = OUT.with_name("getup-stand-forward-speed-training" if com_wait else "getup-stand-history-training")
    candidate = "wait-forward-speed" if com_wait else "first-stand-history"
    if neck_slew:
        folder=OUT.with_name("getup-supported-neck-slew-training");candidate="supported-neck-slew"
    if capture_step:
        folder=OUT.with_name("getup-capture-step-training");candidate="forward-capture-step"
    if exact_neck:
        folder=OUT.with_name("getup-neck-event-replay");candidate="supported-neck-slew"
    if official_step:
        folder=OUT.with_name("getup-official-capture-step");candidate="official-forward-capture"
    if runtime:folder=OUT.with_name("getup-runtime-capture-step");candidate="runtime-forward-capture"
    if moving_edge:folder=folder.with_name("getup-moving-edge-capture");candidate="moving-front-preview"
    if zero_speed:folder=folder.with_name("getup-walk-zero-request");candidate="zero-speed-walk"
    if pressure_share:folder=folder.with_name("getup-pressure-share");candidate="pressure-share"
    if pressure_planar:folder=folder.with_name("getup-pressure-planar");candidate="planar-pressure-share"
    if pressure_patch:folder=folder.with_name("getup-pressure-patch");candidate="contact-patch-pressure"
    if path_window:folder=folder.with_name("getup-path-window");candidate="path-window"
    if outward_force:folder=OUT.with_name("getup-outward-force");candidate="outward-force"
    if counter_moment:folder=OUT.with_name("getup-braking-moment");candidate="braking-moment"
    if pitch_hold:folder=OUT.with_name("getup-predictive-pitch");candidate="predictive-pitch"
    results = []
    for seed, world in (((1262,133),(1262,109)) if exact_neck else CASES):
        case = folder / f"seed-{seed}-world-{world}"
        receipt = json.loads((case/"receipt.json").read_bytes())
        assert receipt["triggered"]
        for role in ("original-a", "original-b", candidate):
            with np.load(case/(role+".npz")) as data:
                poses, measurements = data["qpos"], data["measurements"]
                first = data["targets"][receipt["fork_control"]-int(measurements[0,0])]
            if role == "original-a":
                original = first.copy()
            if role == "original-b":
                np.testing.assert_allclose(first, original, atol=2e-5, rtol=0)
            quaternion = poses[:,3:7].astype(float)
            quaternion /= np.linalg.norm(quaternion, axis=1, keepdims=True)
            rotation = np.abs((quaternion[1:] * quaternion[:-1]).sum(axis=1))
            speed = np.r_[np.inf, 2*np.arccos(np.clip(rotation,0,1))/.004]
            good = ((measurements[:,2] <= .01) & (measurements[:,3:5].min(axis=1) >= .1)
                    & (abs(measurements[:,5]-.139158) <= .02) & (measurements[:,6] <= 15) & (speed <= 1))
            ending = 4*(len(good)-1-np.flatnonzero(~good)[-1])
            results.append(dict(seed=seed,world=world,role=role,fork_control=receipt["fork_control"],
                                first_max_joint_change_rad=np.max(abs(first-original)),ending_slow_ms=ending))
    with (folder/"results.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    print(results,flush=True)


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--com-wait",action="store_true")
    parser.add_argument("--neck-slew",action="store_true")
    parser.add_argument("--capture-step",action="store_true")
    parser.add_argument("--exact-neck",action="store_true")
    parser.add_argument("--official-step",action="store_true")
    parser.add_argument("--runtime",action="store_true")
    parser.add_argument("--moving-edge",action="store_true")
    parser.add_argument("--zero-speed",action="store_true")
    parser.add_argument("--pressure-share",action="store_true")
    parser.add_argument("--pressure-planar",action="store_true")
    parser.add_argument("--pressure-patch",action="store_true")
    parser.add_argument("--path-window",action="store_true")
    parser.add_argument("--outward-force",action="store_true")
    parser.add_argument("--counter-moment",action="store_true")
    parser.add_argument("--pitch-hold",action="store_true")
    args=parser.parse_args();main(args.com_wait,args.neck_slew,args.capture_step,args.exact_neck,args.official_step,args.runtime,args.moving_edge,args.zero_speed,args.pressure_share,args.pressure_planar,args.pressure_patch,args.path_window,args.outward_force,args.counter_moment,args.pitch_hold)
