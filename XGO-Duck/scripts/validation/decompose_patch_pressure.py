"""Separate between-branch double-support COP movement into foot motion and load redistribution."""
import csv
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "records/reports/getup-pressure-patch"


def read_feet(path):
    with np.load(path) as z:
        points, offsets = z["points"], z["offsets"]
    feet = []
    for start, stop in zip(offsets[:50], offsets[1:51]):
        frame = points[start:stop]
        centers, loads = [], []
        for side in (2, 3):
            foot = frame[frame[:, 0] == side].astype(float)
            weight = foot[:, 4].sum()
            if weight < .10:
                break
            loads.append(weight)
            centers.append(np.average(foot[:, 1:3], axis=0, weights=foot[:, 4]))
        feet.append((np.array(loads)/sum(loads), np.array(centers)) if len(loads)==2 else None)
    return feet


def compare(path, role):
    base = read_feet(path / "original-a-solved-points.npz")
    test = read_feet(path / (role + "-solved-points.npz"))
    rows = []
    for i, (a, b) in enumerate(zip(base, test)):
        if a is None or b is None:
            continue
        wa, xa = a
        wb, xb = b
        foot = ((wa+wb)/2) @ (xb-xa) * 1000
        share = (wb-wa) @ ((xa+xb)/2) * 1000
        total = (wb@xb-wa@xa) * 1000
        np.testing.assert_allclose(total, foot + share, atol=1e-10)
        rows.append(dict(world=path.name.split("-")[-1], role=role, ms=4*(i+1),
                         left_center_shift_mm=1000*np.linalg.norm(xb[0]-xa[0]),
                         right_center_shift_mm=1000*np.linalg.norm(xb[1]-xa[1]),
                         weighted_foot_motion_mm=np.linalg.norm(foot), redistribution_mm=np.linalg.norm(share),
                         whole_cop_change_mm=np.linalg.norm(total)))
    return rows


def main():
    rows = []
    with (OUT / "branch-verification.csv").open() as f:
        for case in csv.DictReader(f):
            if int(case["actual_packets"]) == 0:
                continue
            folder = OUT / f"seed-{case['seed']}-world-{case['world']}"
            for role in ("original-b", "contact-patch-pressure"):
                rows.extend(compare(folder, role))
    with (OUT/"within-foot-motion.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    for world in sorted({r["world"] for r in rows}):
        for role in ("original-b","contact-patch-pressure"):
            subset=[r for r in rows if r["world"]==world and r["role"]==role and r["ms"]<=100]
            print(world, role, len(subset), {k:round(max(r[k] for r in subset),3)
                  for k in ("left_center_shift_mm","right_center_shift_mm","weighted_foot_motion_mm","redistribution_mm","whole_cop_change_mm")})


if __name__ == "__main__":
    main()
