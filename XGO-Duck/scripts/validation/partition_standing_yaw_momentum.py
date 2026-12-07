"""Partition world-vertical angular momentum about the whole robot's centre of mass."""
import csv
import json

import mujoco
import numpy as np

from score_standing_yaw_wrench import OUT, ROOT, STAGE, Scene, configured, verified, write


def parts(model, data, trunk, groups):
    mujoco.mj_forward(model, data)
    mujoco.mj_subtreeVel(model, data)
    centre = data.subtree_com[trunk]
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros_like(jacp)
    mujoco.mj_jacBodyCom(model, data, jacp, jacr, trunk)
    omega = jacr @ data.qvel
    rotation = data.ximat[trunk].reshape(3, 3)
    spin = rotation @ (model.body_inertia[trunk] * (rotation.T @ omega))
    orbital = np.cross(data.xipos[trunk] - centre, model.body_mass[trunk] * (jacp @ data.qvel))
    result = {"trunk": (spin + orbital)[2]}
    for label, body in groups.items():
        p = model.body_subtreemass[body] * data.subtree_linvel[body]
        result[label] = (data.subtree_angmom[body] + np.cross(data.subtree_com[body] - centre, p))[2]
    total = data.subtree_angmom[trunk, 2]
    np.testing.assert_allclose(sum(result.values()), total, atol=1e-10)
    return dict(**result, whole=total), omega[2]


def main():
    node = json.loads((ROOT / "project.json").read_bytes())["goal_execution"][STAGE.replace("-", "_")]
    src = verified(ROOT / node["collection"], node["collection_sha256"])
    collection = json.loads(src.read_bytes())
    cfg = json.loads(verified(ROOT / node["protocol"], node["protocol_sha256"]).read_bytes())
    model = Scene(configured(cfg).scene, device="cpu").compile()
    data = mujoco.MjData(model)
    trunk = model.body("robot/trunk_base").id
    groups = {label: model.body("robot/" + name).id for label, name in
              (("left_leg", "yaw2roll"), ("right_leg", "bearing_roll"), ("head_neck", "neck"))}
    assert set(groups.values()) == set(np.flatnonzero(model.body_parentid == trunk))
    with (OUT / "impulses.csv").open() as f:
        packets = {(r["role"], int(r["world"]), int(r["control"])): r for r in csv.DictReader(f)}
    rows = []
    for role in collection["late_fork"]:
        br = collection["branches"][role]
        with np.load(verified(src.parent / role / "standing-wrench.npz", br["standing_wrench_sha256"])) as z:
            steps, worlds = z["control"], z["worlds"]
            qpos, qvel = z["qpos"], z["qvel"]
        for j, world in enumerate(worlds):
            for k in np.unique(steps)[1:]:
                packet = packets[role, world, k]
                before = np.flatnonzero(steps == k)[0] - 1
                after = np.flatnonzero(steps == k)[-1]
                values = []
                for i in (before, after):
                    data.qpos[:] = qpos[i, j]
                    data.qvel[:] = qvel[i, j]
                    values.append(parts(model, data, trunk, groups))
                a, b = values[0][0], values[1][0]
                delta = {key + "_delta_mNms": 1000*(b[key]-a[key]) for key in a}
                impulses = {name+"_mNms": 1000*float(packet[name+"_impulse_nms"])
                            for name in ("head", "left", "right", "other")}
                rows.append(dict(role=role, world=world, control=k, ms_from_handoff=packet["ms_from_handoff"],
                                 yaw_world_before=values[0][1], yaw_world_after=values[1][1],
                                 **delta, **impulses, residual_mNms=delta["whole_delta_mNms"]-sum(impulses.values())))
    write("body-momentum-packets.csv", rows)
    # Common 80ms interval after the end of the handoff packet, including the
    # first speed crossing in 223. Use identical relative times for the peers.
    totals = []
    for role in collection["late_fork"]:
        for world in worlds:
            sub = [r for r in rows if r["role"] == role and r["world"] == world and 0<int(r["ms_from_handoff"])<=80]
            if len(sub) != 4:
                continue
            sums = {key: sum(r[key] for r in sub) for key in sub[0] if key.endswith("_mNms")}
            totals.append(dict(role=role, world=world, first_control=sub[0]["control"], last_control=sub[-1]["control"],
                               yaw_world_before=sub[0]["yaw_world_before"], yaw_world_after=sub[-1]["yaw_world_after"], **sums))
    write("body-momentum-first-80ms.csv", totals)
    for r in totals:
        if r["role"] == "first-support-a":
            print(r)


if __name__ == "__main__":
    main()
