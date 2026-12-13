"""Shortlist archived supine actors using within-run paired admission."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from roll_stand_walk_sequence import ROLL


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "records/reports/nominal-skill-composition/low-friction-getup-weight-comparison"
KEY = "nominal_low_friction_getup_weight_comparison"
ARCHIVES = (
    "getup_friction_exposure_pair_action",
    "nominal_low_friction_loaded_upright_ppo_action",
    "nominal_low_friction_support_ppo_action",
)
IMPORTANT = ("forward", "turn-left")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path, expected=None):
    data = path.read_bytes()
    if expected is not None:
        assert sha256(data).hexdigest() == expected, path
    return json.loads(data)


def record(path, expected, fields):
    assert digest(path) == expected, path
    with np.load(path, allow_pickle=False) as saved:
        return {field: saved[field] for field in fields}


def tilt_degrees(quaternion):
    q = quaternion.astype(np.float64)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return np.rad2deg(np.arccos(np.clip(1 - 2 * np.square(q[..., 1:3]).sum(axis=-1), -1, 1)))


def first_head_free_upright(trace, start, deadline):
    """Return the start of five consecutive 20 ms samples by the deadline."""
    samples = (trace["control"] > start) & (trace["control"] <= deadline)
    feet = trace["foot_contact"][samples].all(axis=-1)
    good = feet & ~trace["head_contact"][samples] & (tilt_degrees(trace["quaternion"][samples]) <= 15.)
    sustained = np.lib.stride_tricks.sliding_window_view(good, 5, axis=0).all(axis=-1)
    return np.where(sustained.any(axis=0), sustained.argmax(axis=0) + start + 1, -1)


def read_branch(folder, branch, start, roll, deadline):
    fields = ("control", "quaternion", "foot_contact", "head_contact", "roll_phase")
    blocks = [record(folder / chunk["file"], chunk["sha256"], fields) for chunk in branch["chunks"]]
    trace = {key: np.concatenate([block[key] for block in blocks]) for key in fields}
    np.testing.assert_array_equal(trace["control"], np.arange(start + 1, roll + 1))
    return trace["roll_phase"][-1] == ROLL, first_head_free_upright(trace, start, deadline)


def main():
    goals = read(ROOT / "project.json")["goal_execution"]
    current = goals[KEY]
    assert current["status"] == "comparing-archived-release-evidence"
    previous = goals["nominal_low_friction_forward_input_route"]
    prior_route = read(ROOT / previous["protocol"], previous["protocol_sha256"])
    prior = read(ROOT / current["source"], current["source_sha256"])
    scope = prior_route["composition"]
    start, roll = (scope[key] for key in ("release_control", "roll_start_control"))
    reference = ROOT / prior_route["record"]
    old_raw = read(ROOT / previous["collection"], previous["collection_sha256"])
    old_poses = record(reference / "release-poses.npz", old_raw["release_sha256"], ("poses",))["poses"]
    first = old_raw["prefix"]["chunks"][0]
    old_qpos = record(reference / "shared" / first["file"], first["sha256"], ("qpos",))["qpos"][-1]
    observed = np.array([item["scene"] for item in prior["worlds"]])
    groups = prior_route["seven_command"]["groups"]
    important = np.isin(np.arange(len(old_poses)), np.concatenate([groups[cmd] for cmd in IMPORTANT]))
    assert len(observed) == 15 and (start, roll, scope["worlds"]) == (100, 600, 896)
    studies, eligible = {}, []
    for key in ARCHIVES:
        node = goals[key]
        score = read(ROOT / node["result"], node["result_sha256"])
        plan = read(ROOT / node["protocol"], node["protocol_sha256"])
        raw = read(ROOT / node["collection"], node["collection_sha256"])
        folder = ROOT / plan["record"]
        assert (score["seed"], score["foot_sliding_friction"]) == (1257, .8) and not score["heldout_used"]
        assert (score["release_fork_control"], score["original_roll_entry_control"]) == (start, roll)
        assert raw["initial_sha256"] == old_raw["initial_sha256"]
        assert plan["seven_command"] == prior_route["seven_command"]
        actual = record(folder / "release-poses.npz", raw["release_sha256"], ("poses",))["poses"]
        masks = record(folder / "release-routing.npz", raw["release_routing_sha256"], ("right", "latched_supine"))
        selected = masks["latched_supine"] & ~masks["right"]
        common = raw["prefix"]["chunks"][0]
        own_qpos = record(folder / "shared" / common["file"], common["sha256"], ("qpos",))["qpos"][-1]
        overlap = observed[(actual[observed] == old_poses[observed]) & selected[observed]]
        target = np.isin(np.arange(len(actual)), overlap)
        settings = plan["environment"]["criteria"]
        deadline = round(settings["deadline_seconds"] / settings["step_dt"])
        branches = {
            role: read_branch(folder / role, row, start, roll, deadline)
            for role, row in raw["branches"].items()
        }
        entered, head_free = branches["parent-policy"]
        audits = {}
        for role, (passed, early) in branches.items():
            results = score["roles"][role]
            counts = {cmd: int(passed[ids].sum()) for cmd, ids in groups.items()}
            assert int(passed.sum()) == results["roll_entry"]
            assert counts == score["pre_roll_passes_by_future_command"][role]
            gained, lost = passed & ~entered, entered & ~passed
            source = plan["models"][plan["upright_band_comparison"]["model_by_role"][role]]
            assert digest(ROOT / source["model"]) == source["model_sha256"]
            row = dict(model=source, full_pose_gate=results["getup"]["functional_coverage_gate"],
                       timely_and_terminal_getup=results["timely_and_terminal_getup"], group_entry=counts,
                       roll_entry=int(passed.sum()), gained=np.flatnonzero(gained).tolist(),
                       lost=np.flatnonzero(lost).tolist(), recovered_prior_failures=np.flatnonzero(gained & target).tolist(),
                       newly_lost_prior_failures=np.flatnonzero(lost & target).tolist(),
                       forward_and_left_net=int(gained[important].sum() - lost[important].sum()),
                       targeted_forward_and_left_net=int((gained & target & important).sum() - (lost & target & important).sum()),
                       non_target_pose_losses=int(lost[~selected].sum()),
                       first_head_free_upright_by_scene={str(i): int(early[i]) for i in observed},
                       newly_early_upright_prior_failures=np.flatnonzero(target & (early >= 0) & (head_free < 0)).tolist())
            audits[role] = row
            if role != "parent-policy" and row["full_pose_gate"] and min(counts.values()) >= 122:
                order = (row["targeted_forward_and_left_net"],
                         len(row["recovered_prior_failures"]) - len(row["newly_lost_prior_failures"]),
                         row["forward_and_left_net"], int(passed.sum() - entered.sum()),
                         -row["non_target_pose_losses"])
                eligible.append((order, key, role))
        difference = np.abs(own_qpos[overlap] - old_qpos[overlap])
        studies[key] = dict(protocol=node["protocol"], protocol_sha256=node["protocol_sha256"],
            score=node["result"], score_sha256=node["result_sha256"], matching_release_labels=int((actual == old_poses).sum()),
            bitwise_identical_release_qpos=int(np.all(own_qpos == old_qpos, axis=1).sum()), study_snapshot=raw["fork_sha256"],
            matching_targeted_supine_scenes=overlap.tolist(), selected_release_qpos_maximum_difference=float(difference.max()),
            roles=audits)
    ranked = sorted(eligible, reverse=True)
    result = dict(status="verified-archived-within-run-admission", seed=1257, friction=.8,
                  original_failure_scenes=observed.tolist(), source=current["source"], source_sha256=current["source_sha256"],
                  priority_commands=list(IMPORTANT), studies=studies,
                  ranked=[dict(criteria=list(order), archive=key, role=role, model=studies[key]["roles"][role]["model"])
                          for order, key, role in ranked],
                  comparison="Compare scores within each archived release; matching scene IDs across archives is used only for shortlist selection.",
                  physical_steps=0, learning_updates=0, reserved_seed_used=False)
    REPORT.mkdir(exist_ok=True)
    out = REPORT / "archived-weight-readback.json"
    assert not out.exists()
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("GETUP_ARCHIVED_WEIGHTS_VERIFIED", digest(out), flush=True)
    for row in result["ranked"]:
        print(row["archive"], row["role"], row["criteria"], flush=True)


if __name__ == "__main__":
    main()
