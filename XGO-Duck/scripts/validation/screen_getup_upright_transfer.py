"""Locate upright, loaded opportunities to hand control to the standing policy."""
import csv
import json
from pathlib import Path
import numpy as np
from check_getup_neck_target_handoff import ROOT, checked, write_rows


def main():
    report = ROOT / "records/reports/getup-rearward-reserve"
    stage = json.loads((ROOT / "project.json").read_bytes())["goal_execution"]["getup_rearward_reserve"]
    file = checked(ROOT / stage["collection"], stage["collection_sha256"])
    run = json.loads(file.read_bytes())
    cfg = json.loads(checked(ROOT / stage["protocol"], stage["protocol_sha256"]).read_bytes())
    role = cfg["standing_pair"]["roles"][-1]
    branch = run["branches"][role]
    folder = file.parent / role
    worlds = sorted(map(int, cfg["rearward_paths"]))
    with (report / "rearward-traces.csv").open() as stream:
        samples = {(int(r["world"]), int(r["control"])): r for r in csv.DictReader(stream) if r["role"] == role}
    with np.load(checked(folder / "pre-roll-standing.npz", branch["standing_sha256"])) as z:
        obs = z["actor_input"][300:450,worlds,:6]
    norm = np.linalg.norm(obs[:,:,3:6], axis=2)
    tilt = np.rad2deg(np.arccos(np.clip(-obs[:,:,5] / norm, -1, 1)))
    speed = np.linalg.norm(obs[:,:,:3], axis=2)
    heights = {}
    for part in branch["chunks"]:
        left, right = max(400, part["first"]), min(549, part["last"])
        if left > right:
            continue
        with np.load(checked(folder / part["file"], part["sha256"])) as z:
            heights.update(zip(range(left, right+1), z["height"][left-part["first"]:right-part["first"]+1,worlds]))
    rows = []
    for j, w in enumerate(worlds):
        longest = count = 0
        entry = None
        for k in range(400,550):
            row = samples[w,k]
            ok = (not int(row["head"]) and float(row["left_load_bw"]) >= .10 and float(row["right_load_bw"]) >= .10
                  and heights[k][j] >= .11916 and tilt[k-400,j] <= 8. and speed[k-400,j] <= 1.)
            count = count + 1 if ok else 0
            longest = max(longest, count)
            if count == 2 and entry is None:
                entry = k
        row = samples[w,entry] if entry is not None else None
        rows.append(dict(world=w, first_two_sample_entry=entry, longest_samples=longest,
                         height_mm=1000*heights[entry][j] if row else None,
                         observed_tilt_deg=tilt[entry-400,j] if row else None,
                         observed_speed_rad_s=speed[entry-400,j] if row else None,
                         left_bw=row["left_load_bw"] if row else None, right_bw=row["right_load_bw"] if row else None))
    write_rows(report / "upright-windows.csv", rows)
    print([(r["world"],r["first_two_sample_entry"],r["longest_samples"]) for r in rows])


if __name__ == "__main__":
    main()
