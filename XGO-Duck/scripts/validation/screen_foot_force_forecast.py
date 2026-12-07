"""Compare causal tangential-speed forecasts against holding the last solved force."""
import csv
import json
import numpy as np
import mujoco
from score_standing_yaw_wrench import ROOT, OUT, STAGE, verified, configured, Scene


def bilateral_samples(z, model):
    data = mujoco.MjData(model)
    bodies = [model.geom("robot/" + side + "_foot_collision").bodyid.item()
              for side in ("left", "right")]
    worlds = z["worlds"].tolist()
    qpos, qvel, contacts, counts = (z[k] for k in ("qpos", "qvel", "contacts", "count"))
    streams = {}
    for j, world in enumerate(worlds):
        stream = np.full((len(counts), 2), np.nan)
        for i in range(len(counts)):
            contact = contacts[i, j, :counts[i, j]]
            feet = [contact[contact[:, 0] == label] for label in (2, 3)]
            if min(foot[:, 6].sum() for foot in feet) <= 1e-5:
                continue
            centres = [np.average(foot[:, 1:4], weights=foot[:, 6], axis=0) for foot in feet]
            dx, dy = (centres[0] - centres[1])[:2]
            tangent = np.array([-dy, dx]) / np.hypot(dx, dy)
            data.qpos[:] = qpos[i, j]
            data.qvel[:] = qvel[i, j]
            mujoco.mj_forward(model, data)
            speeds = []
            for point, body in zip(centres, bodies):
                jac = np.zeros((3, model.nv))
                mujoco.mj_jac(model, data, jac, None, point, body)
                speeds.append(tangent @ jac[:2] @ data.qvel)
            forces = [tangent @ foot[:, 4:6].sum(axis=0) for foot in feet]
            stream[i] = speeds[0] - speeds[1], forces[0] - forces[1]
        streams[world] = stream
    return streams


def pairs(stream, horizon, mask):
    starts = np.flatnonzero(mask) 
    starts = starts[starts + horizon < len(stream)]
    # Every intervening solve must preserve bilateral contact.
    valid = np.isfinite(stream[starts[:, None] + np.arange(horizon + 1), 0]).all(axis=1)
    i = starts[valid]
    return stream[i, 0], stream[i + horizon, 1] - stream[i, 1]


def main():
    stage = json.loads((ROOT / "project.json").read_bytes())["goal_execution"][STAGE.replace("-", "_")]
    src = verified(ROOT / stage["collection"], stage["collection_sha256"])
    col = json.loads(src.read_bytes())
    cfg = json.loads(verified(ROOT / stage["protocol"], stage["protocol_sha256"]).read_bytes())
    model = Scene(configured(cfg).scene, device="cpu").compile()
    streams, controls = {}, {}
    for role in col["late_fork"]:
        path = verified(src.parent / role / "standing-wrench.npz", col["branches"][role]["standing_wrench_sha256"])
        with np.load(path) as z:
            np.testing.assert_allclose(z["dt"], 0.004, atol=1e-6)
            streams[role] = bilateral_samples(z, model)
            controls[role] = z["control"]
    with (OUT / "last-100ms.csv").open() as f:
        cases = list(csv.DictReader(f))
    rows = []
    for case in cases:
        role, world = case["role"], int(case["world"])
        if str(world) != case["reference"]:
            continue
        for horizon in (1, 2, 5):
            train = []
            for other in streams:
                if other == role:
                    continue
                for success in (404, 428):
                    if any(r["role"] == other and int(r["world"]) == success and r["complete"] == "1" for r in cases):
                        train.append(pairs(streams[other][success], horizon, controls[other] >= 365))
            x, y = np.concatenate([a for a,b in train]), np.concatenate([b for a,b in train])
            gain = (x @ y) / (x @ x)
            k = controls[role]
            mask = (k >= int(case["first_control"])) & (k <= int(case["last_control"]))
            # Keep both observation and forecast inside the pre-miss window.
            mask[:-horizon] &= mask[horizon:].copy()
            mask[-horizon:] = False
            v, delta = pairs(streams[role][world], horizon, mask)
            rms = lambda arr: float(np.sqrt(np.mean(arr**2))) if len(arr) else None
            rows.append(dict(role=role, world=world, horizon_ms=horizon*4, bilateral_pairs=len(v),
                             train_pairs=len(x), gain_n_per_m_s=gain, persistence_rmse_n=rms(delta),
                             velocity_rmse_n=rms(delta-gain*v)))
    with (OUT / "foot-force-forecast.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    for r in rows:
        if r["horizon_ms"] == 20:
            print(r)


if __name__ == "__main__":
    main()
