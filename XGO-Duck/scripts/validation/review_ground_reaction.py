"""Compare the measured horizontal impulse with the change in whole-robot COM velocity."""
import argparse
import csv
import numpy as np
import mujoco
from screen_training_support_edge import ROOT, geometry, read

OUT = ROOT / "records/reports/getup-ground-reaction"


def write(name, rows):
    if rows:
        with (OUT / name).open("w", newline="") as f:
            table = csv.DictWriter(f, fieldnames=rows[0])
            table.writeheader()
            table.writerows(rows)


def analyze(path, model):
    info = read(path)
    with np.load(path.parent / "transfer.npz") as z:
        measures = z["measurements"]
        keep = measures[:, 0] >= 300
        q = z["qpos"][keep]
        controls = measures[keep, 0]
    with np.load(path.parent / "solved-points.npz") as z:
        np.testing.assert_array_equal(z["control"], controls)
        velocity, points, offsets = z["qvel"], z["points"], z["offsets"]
    data = mujoco.MjData(model)
    body = model.body("robot/trunk_base").id
    n = len(controls)
    speed = np.empty((n, 2))
    forward = np.empty_like(speed)
    com_z = np.empty(n)
    tilt_deg = np.empty(n)
    forces = np.zeros((n, 4, 3))
    for i in range(n):
        data.qpos[:] = q[i]
        data.qvel[:] = velocity[i]
        mujoco.mj_forward(model, data)
        mujoco.mj_subtreeVel(model, data)
        speed[i] = data.subtree_linvel[body, :2]
        com_z[i] = data.subtree_com[body, 2]
        tilt_deg[i] = np.rad2deg(np.arccos(np.clip(data.xmat[body].reshape(3,3)[2,2], -1, 1)))
        forward[i] = data.xmat[body].reshape(3, 3)[:2, 0]
        frame = points[offsets[i]:offsets[i + 1]]
        np.add.at(forces[i], frame[:, 0].astype(int), frame[:, 5:8])
    dt = .004
    dv = dt * abs(model.opt.gravity[2]) * forces[:, :, :2]
    summed = dv.sum(axis=1)
    change = np.diff(speed, axis=0)
    residual = change - summed[1:]
    base = dict(seed=info["seed"], world=info["world"], role=path.parents[1].name)
    audit = dict(**base, frames=n, rms_m_s=np.sqrt(np.mean(residual**2)),
                 inverted_rms_m_s=np.sqrt(np.mean((change + summed[1:])**2)),
                 preceding_frame_rms_m_s=np.sqrt(np.mean((change - summed[:-1])**2)),
                 max_200ms_error_m_s=np.max(np.linalg.norm(speed[50:] - speed[:-50] -
                     (np.cumsum(summed, axis=0)[50:] - np.cumsum(summed, axis=0)[:-50]), axis=1)))
    entry = info["standing_control"]
    head = forces[:, 1, 2] > .01
    before = np.flatnonzero(head & (controls < entry)) if entry is not None else []
    windows = []
    if len(before):
        anchor = before[-1] + 1
        if anchor < n and not head[anchor]:
            axis = forward[anchor] / np.linalg.norm(forward[anchor])
            lateral = np.array([-axis[1], axis[0]])
            for ticks in range(1, 151):
                end = anchor + ticks
                if end >= n:
                    continue
                by_kind = dv[anchor + 1:end + 1].sum(axis=0) @ axis
                windows.append(dict(**base, release_control=int(controls[anchor]), standing_control=entry,
                                    ms=ticks*4, head_returns=int(head[anchor:end+1].any()),
                                    initial_m_s=speed[anchor] @ axis, final_m_s=speed[end] @ axis,
                                    lateral_m_s=speed[end] @ lateral, height_m=com_z[end], tilt_deg=tilt_deg[end],
                                    predicted_delta_m_s=sum(by_kind), other_m_s=by_kind[0],
                                    head_m_s=by_kind[1], left_m_s=by_kind[2], right_m_s=by_kind[3]))
    return audit, windows


def main(partial):
    node = read(ROOT / "project.json")["goal_execution"]["getup_dwell_timing"]
    cfg = read(ROOT / node["protocol"], node["protocol_sha256"])
    model = geometry.Scene(geometry.configured(cfg).scene, device="cpu").compile()
    receipts = sorted(OUT.glob("original-*/seed-*/receipt.json"))
    if not partial and len(receipts) != 8:
        raise ValueError(f"Expected eight recordings, found {len(receipts)}")
    audits, windows = [], []
    for path in receipts:
        audit, rows = analyze(path, model)
        audits.append(audit)
        windows.extend(rows)
    suffix = "-partial.csv" if partial else ".csv"
    write("momentum-check" + suffix, audits)
    write("head-release-impulse" + suffix, windows)
    print(len(audits), "recordings;", len(windows), "aligned windows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    main(parser.parse_args().partial)
