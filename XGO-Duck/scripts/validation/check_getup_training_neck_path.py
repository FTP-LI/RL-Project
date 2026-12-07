"""Check a supported neck return from a training seed's own planned standing pose."""
import argparse
import json
import mujoco
import numpy as np
from plan_getup_supported_neck_return import solve
from screen_getup_terminal_height_reserve import ROOT, checked, geometry, inspect, balance, write_rows


def main(seed):
    registry = json.loads((ROOT / "project.json").read_bytes())["goal_execution"]
    source = registry[f"nominal_low_friction_roll_multi_entry_bank_s{seed}"]
    collection = json.loads(checked(ROOT / source["collection"], source["collection_sha256"]).read_bytes())
    current = registry["getup_dwell_timing"]
    config = json.loads(checked(ROOT / current["protocol"], current["protocol_sha256"]).read_bytes())
    inputs = ROOT / "records/reports/getup-training-entry-screen"
    with np.load(inputs / f"seed-{seed}-example.npz") as archive:
        start = archive["planned_qpos"][-1].copy()
    names = config["walking"]["joint_names"]
    addresses = collection["qpos_joint_addresses"]
    neck_index = names.index("neck_pitch")
    active = np.array(list(range(6)) + [pos - 1 for pos, name in zip(addresses, names)
                                        if name.startswith(("left_", "right_"))])
    model = geometry.Scene(geometry.configured(config).scene, device="cpu").compile()
    data = mujoco.MjData(model)
    neck_path = solve(model, data, start, addresses[neck_index],
                      config["switch_policies"]["stand"]["home"][neck_index], active)
    initial = inspect(model, data, start)
    floor = min(initial["left_floor_mm"], initial["right_floor_mm"])
    rows = []
    for offset, q in enumerate(neck_path):
        raw = inspect(model, data, q)
        q[2] += max(0., floor - min(raw["left_floor_mm"], raw["right_floor_mm"])) / 1000
        measured = inspect(model, data, q)
        static = balance(model, data, q, .8)
        rows.append(dict(offset=offset, static_ok=int(static["feasible"]), **measured))
    np.testing.assert_allclose(neck_path[0], start, atol=1e-7, rtol=0)
    out = ROOT / "records/reports/getup-training-neck-screen"
    out.mkdir(exist_ok=True)
    write_rows(out / f"seed-{seed}.csv", rows)
    np.savez_compressed(out / f"seed-{seed}.npz", planned_qpos=neck_path)
    print(seed, len(rows), sum(r["static_ok"] for r in rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=(1262, 1263))
    main(parser.parse_args().seed)
