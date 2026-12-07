"""Isolate the head-yaw output of the median-gravity actor call at roll entry."""
import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import replay_disk_roll_lateral_median as replay
from common_walk_startup import td
from roll_stand_walk_sequence import ROLL

STAGE = "roll-entry-head-yaw-only"


def main(role, arm):
    make_env = replay.route.parent.cuda_env
    action = replay.composition.Composition.action
    cfg = replay.route.read(replay.ROOT/"configs/experiments/online_route_with_entry_receipts.json")
    yaw = cfg["walking"]["joint_names"].index("head_yaw")
    env = None
    calls = 0

    def create(plan):
        nonlocal env
        env = make_env(plan)
        return env

    def select_output(controller, step, sensed, previous):
        if step != 600 or arm != "lateral-median":
            return action(controller,step,sensed,previous)
        rolling = controller.roll_route.phase == ROLL
        original_y = env.obs_buf["actor"][rolling,4].clone()
        network = controller.roll.networks["roll"]

        def yaw_only(observations):
            nonlocal calls
            calls += 1
            modified_input = observations["actor"]
            original_input = modified_input.clone()
            original_input[:,4] = original_y
            baseline = network(td(original_input)).clone()
            candidate = network(td(modified_input))
            baseline[:,yaw] = candidate[:,yaw]
            return baseline

        with patch.dict(controller.roll.networks,roll=yaw_only):
            return action(controller,step,sensed,previous)

    with patch.object(replay,"STAGE",STAGE), patch.object(replay.route.parent,"cuda_env",create), patch.object(replay.composition.Composition,"action",select_output):
        replay.run(role,arm)
    assert calls == int(arm=="lateral-median")
    folder = replay.ROOT/"records/evaluations"/STAGE/role/arm
    with np.load(folder/"entry.npz") as data:
        delta = data["target"]-data["original"]
        others = np.delete(delta,yaw,axis=1)
        assert np.max(abs(others)) < 3e-5
        changed = int(np.sum(abs(delta[:,yaw])>3e-5))
        assert (changed>0)==(arm=="lateral-median")
        replay.route.write(folder/"target-check.json", dict(joint="head_yaw", changed=changed,
            other_max_rad=float(np.max(abs(others))), yaw_max_rad=float(np.max(abs(delta[:,yaw])))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("role",choices=("selected-first","selected-repeat"))
    parser.add_argument("arm",choices=("original-a","original-b","lateral-median"))
    args=parser.parse_args()
    with (Path.home()/"XGO-Duck/training.lock").open("a") as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(args.role,args.arm)
