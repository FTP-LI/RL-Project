"""Replay the recorded roll latch for scene 553 and locate the first unfinished condition."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from roll_landing_latch import RollLandingLatch
from roll_metrics import rotation

ROOT = Path(__file__).resolve().parents[2]
STAGE = "roll-entry-repeated-loss"
WORLD = 553
FIELDS = ("active", "quaternion", "head_quaternion", "height", "angular_velocity",
          "ground_contact", "head_contact", "foot_contact", "head_penetration_m", "joint_envelope_ok")


def main(arm):
    entry = ROOT / "records/evaluations/online-route-with-entry-receipts"
    branch = json.loads((entry / "collection.json").read_bytes())["branches"]["selected-repeat"]
    chunk, = [part for part in branch["chunks"] if part["first"] <= 600 <= part["last"]]
    path = entry / "selected-repeat" / chunk["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == chunk["sha256"]
    with np.load(path) as data:
        i = np.flatnonzero(data["control"] == 600).item()
        initial = {key: data[key][i, WORLD:WORLD + 1] for key in FIELDS}
    folder = ROOT / "records/evaluations" / STAGE / "selected-repeat" / arm
    result = json.loads((folder / "result.json").read_bytes())
    plan = json.loads((ROOT / "configs/experiments/online_route_with_entry_receipts.json").read_bytes())
    route = plan["roll_route"]
    latch = RollLandingLatch(route["roll"]["criteria"], 1)
    assert WORLD in result["entered"] and result["guard"] is None
    rows = []
    with np.load(folder / "paired-motion.npz") as data:
        np.testing.assert_array_equal(data["worlds"], [WORLD])
        for i in range(route["roll_controls"] + 1):
            state = initial if i == 0 else {key: data[key][i-1] for key in FIELDS}
            fire = latch.advance(state)
            feet = state["foot_contact"][0]
            tilt = np.rad2deg(np.arccos(np.clip(rotation(state["quaternion"])[0,2,2],-1,1)))
            speed = np.linalg.norm(state["angular_velocity"][0])
            rows.append(dict(state=600+i, geometric_deg=float(np.rad2deg(latch.angle[0])),
                             supported_deg=float(np.rad2deg(latch.supported[0])), head=int(latch.seen_head[0]),
                             finished=int(latch.finished[0]), intact=int(latch.intact[0]), stable_steps=int(latch.dwell[0]),
                             left_contact=int(feet[0]),right_contact=int(feet[1]),head_contact=int(state["head_contact"][0]),
                             actual_tilt_deg=float(tilt),height_m=float(state["height"][0]),angular_speed_rad_s=float(speed)))
            if fire.item():
                break
    assert (latch.first_ready.item() >= 0) == (WORLD in result["landed"])
    out = ROOT / "records/reports" / STAGE
    out.mkdir(exist_ok=True, parents=True)
    with (out / (arm + ".csv")).open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(arm, "landed", WORLD in result["landed"], "head",max(r["head"] for r in rows),
          "finished",max(r["finished"] for r in rows),"peak supported",max(r["supported_deg"] for r in rows),
          "hold",max(r["stable_steps"] for r in rows), "last step",rows[-1]["state"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("original-a", "original-b", "lateral-median"))
    main(parser.parse_args().arm)
