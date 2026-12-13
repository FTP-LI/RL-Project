"""Compare archived get-up weights through the original low-friction route."""

from argparse import ArgumentParser
from datetime import datetime
import fcntl
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import torch

import run_nominal_low_friction_forward_input_route as forward
import run_nominal_low_friction_release_integrator as release
from nominal_skill_composition_controller import COMMAND
from review_nominal_low_friction_getup_weights import KEY, REPORT, first_head_free_upright, record
from roll_stand_walk_sequence import ROLL


ROOT, PROJECT, read, rel, sha, write = release.ROOT, release.PROJECT, release.read, release.rel, release.sha, release.write
driver, parent, verifier = release.driver, release.parent, release.verifier
original, comparison, clock_source = release.original, release.comparison, forward.baseline
STAGE = KEY.replace("_", "-")
PLAN = ROOT / "configs/experiments" / f"{KEY}.json"
REFERENCES = ("original-supine-first", "original-supine-repeat")
CANDIDATES = ("archived-original-reward", "archived-friction-distribution")
ROLES = (*REFERENCES, *CANDIDATES)
LABELS = dict(zip(("shared", *ROLES), (
    "共同跌倒与释放", "原仰卧权重第一遍", "原仰卧权重第二遍", "归档原奖励续训权重", "归档摩擦分布续训权重",
), strict=True))
MODEL_SLOTS = dict(zip(CANDIDATES, ("getup-supine-archived-original-reward",
                                  "getup-supine-archived-friction-distribution"), strict=True))
START, ENTRY, END = 100, forward.ENTRY, forward.END
CLOCK_CHANGES = clock_source.PREFIX_CLOCK


def solve_count(last):
    boundaries = list(CLOCK_CHANGES) + [END]
    return 5 * sum((max(0, min(last, stop) - start)) * CLOCK_CHANGES[start]
                   for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True))


def freeze():
    project = read(PROJECT)
    goals, task = project["goal_execution"], project["staged_training_request"]
    node, previous = goals[KEY], goals[forward.KEY]
    assert parent.allowed(project, STAGE) and node["status"] == "comparing-archived-release-evidence"
    assert not task["simulation_running"] and not PLAN.exists() and not torch.cuda.is_initialized()
    shortlist = REPORT / "archived-weight-readback.json"
    ranked = read(shortlist)
    selected = ranked["ranked"][:len(CANDIDATES)]
    assert [row["role"] for row in selected] == ["original-reward", "distributed-friction"]
    source = ROOT / previous["protocol"]
    plan = read(source, previous["protocol_sha256"])
    design, seven = plan["composition"], plan["seven_command"]
    assert (plan["environment"]["seed"], design["foot_friction"], design["worlds"]) == (1257, .8, 896)
    assert (design["release_control"], design["command_entry_control"], design["maximum_controls"]) == (START, ENTRY, END)
    assert design["existing_low_friction_reserved_seed"] == 2246 and not ranked["reserved_seed_used"]
    assert (seven["minimum_overall"], set(seven["minimum_by_command"].values())) == (852, {122})
    assert plan["roll_route"]["minimum_roll_completion"] == 812
    records = [source, shortlist, Path(__file__).resolve(), Path(release.__file__).resolve()]
    for role, item in zip(CANDIDATES, selected, strict=True):
        model = item["model"]
        path = ROOT / model["model"]
        assert sha(path) == model["model_sha256"]
        plan["models"][MODEL_SLOTS[role]] = model
        plan["policy_home"][MODEL_SLOTS[role]] = plan["policy_home"]["getup-supine"]
        records.extend((path, ROOT / ranked["studies"][item["archive"]]["protocol"],
                        ROOT / ranked["studies"][item["archive"]]["score"]))
    plan["references"].update({rel(path): sha(path) for path in records})
    controls = START + len(ROLES) * (END - START)
    launches = 5 * START + len(ROLES) * solve_count(END)
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%dT%H%M%S")
    run = f"duck-getup-archived-weights-friction080-s1257-{stamp}"
    plan["environment"]["run_id"] = run
    plan["standing_pair"].update(roles=list(ROLES), common_snapshot_control=START)
    plan["solver_comparison"].update(fine_solver_interval=[START, END], maximum_solver_launches=launches)
    plan.update(stage=STAGE, record=f"records/evaluations/{run}", maximum_unique_controls=controls,
                maximum_control_transitions=controls * design["worlds"], maximum_physics_substeps=5 * controls,
                maximum_sampling_wall_seconds=design["observer"]["sampling_wall_seconds"],
                getup_weight_comparison=dict(roles=list(ROLES), model_by_role={**dict.fromkeys(REFERENCES, "getup-supine"),
                    **MODEL_SLOTS}, shortlist=rel(shortlist), shortlist_sha256=sha(shortlist),
                    selection="Replace only the supine actor selected by the existing observation latch.",
                    assessed_previous_failures=ranked["original_failure_scenes"]))
    parent.base.shared.assert_sources(plan)
    view = parent.preflight()
    write(PLAN, plan)
    ticket = REPORT / "preflight.json"
    write(ticket, dict(protocol_sha256=sha(PLAN), observer=view, physical_substeps=0,
        common_release_control=START, maximum_controls=controls, maximum_solver_launches=launches,
        learning_updates=0, reserved_seed_used=False, hardware_io=False))
    node.update(status="sample-ready", protocol=rel(PLAN), protocol_sha256=sha(PLAN), preflight=rel(ticket),
        run_id=run, shortlist=rel(shortlist), shortlist_sha256=sha(shortlist))
    info = dict(current_protocol_execution=STAGE + "-frozen", current_evidence=rel(ticket))
    task.update(info, current_protocol=rel(PLAN), current_protocol_frozen=True,
                next_gate="Score the original timed holds, roll and seven commands from the matched release.")
    project.update(info)
    write(PROJECT, project)
    print("GETUP_ARCHIVED_WEIGHTS_FROZEN", run, sha(PLAN), controls, launches, flush=True)


def collect(env, plan, actors, folder, observer, watch, ledger):
    clock = None
    base_input = forward.controller.SevenCommandTurnFeedbackController
    original_getup = actors["getup"].parent.candidate
    usual_policy = original_getup.forward
    tuning = plan["forward_input_route"]
    evidence = {}

    class Clock(release.ReleaseClock):
        def __init__(self, *args):
            nonlocal clock
            super().__init__(*args)
            clock = self

    def choose_policy(obs):
        slot = MODEL_SLOTS.get(clock.role)
        # The release latch still owns selection. Only change its supine actor.
        return usual_policy(obs) if slot is None else actors[slot](obs)

    class ForwardInput(base_input):
        def advance(self, control, sensed):
            inputs, bridge = super().advance(control, sensed)
            begin = ENTRY + tuning["delay_controls"]
            if control > begin:
                updates = self.forward_worlds & (self.mode == COMMAND)
                inputs[updates, 48] = float(forward.modeled_x(tuning, control))
                if control in (begin + 1, begin + tuning["ramp_controls"]):
                    actual = parent.cpu(inputs[updates, 48])
                    assert len(actual) > 0 and np.all(actual == actual[0])
                    evidence.setdefault(clock.role, []).append(dict(control=control, worlds=len(actual), actual=float(actual[0])))
            return inputs, bridge

    native = observer.publish

    def publish(path, values):
        native(path, dict(values, purpose=f"低摩擦起身权重对照｜{LABELS[values['phase']]}"))

    with (patch.multiple(release, ROLES=ROLES, LABELS=LABELS, ReleaseClock=Clock,
                         schedule=lambda plan, role: CLOCK_CHANGES),
          patch.object(forward.controller, "SevenCommandTurnFeedbackController", ForwardInput),
          patch.object(original_getup, "forward", choose_policy), patch.object(observer, "publish", publish)):
        release.collect(env, plan, actors, folder, observer, watch, ledger)
    ledger["forward_input_readback"] = evidence


def release_boundary(plan, folder, branch, trajectory):
    mark, = (row for row in branch["boundaries"] if row["control"] == START)
    path = folder / mark["file"]
    assert sha(path) == mark["sha256"]
    with np.load(path, allow_pickle=False) as data:
        first = dict(data)
    np.testing.assert_array_equal(first["mode"], trajectory["mode"][START])
    return dict(common_release_control=START, model=plan["getup_weight_comparison"]["model_by_role"][folder.name]), first


def physical_readback(plan, folder, raw, role, poses, first, selected):
    branch = raw["branches"][role]
    c = plan["environment"]["criteria"]
    deadline = round(c["deadline_seconds"] / c["step_dt"])
    fields = ("control", "quaternion", "foot_contact", "head_contact", "roll_phase")
    last = plan["composition"]["roll_start_control"]
    blocks = []
    for chunk in branch["chunks"]:
        if chunk["first"] > last:
            break
        block = record(folder / role / chunk["file"], chunk["sha256"], fields)
        blocks.append({key: values[:last - chunk["first"] + 1] for key, values in block.items()})
    trace = {key: np.concatenate([block[key] for block in blocks]) for key in fields}
    np.testing.assert_array_equal(trace["control"], np.arange(START + 1, last + 1))
    early = first_head_free_upright(trace, START, deadline)
    slot = plan["getup_weight_comparison"]["model_by_role"][role]
    model = plan["models"][slot]
    ort = parent.onnx_session(ROOT / model["model"])
    actual = first["raw"][selected]
    expected = np.stack([ort.run(None, {"obs": row[None]})[0][0] for row in first["actor_input"][selected]])
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
    return dict(supine_selected=int(selected.sum()), release_actor_maximum_error=float(np.max(np.abs(actual - expected))),
        early_head_free_upright=int((early >= 0).sum()),
        early_head_free_upright_by_actual_pose={p: int(((early >= 0) & (poses == p)).sum()) for p in parent.POSES}), trace, early


def score():
    project, plan = driver.checked("score-pending")
    node = project["goal_execution"][KEY]
    folder = ROOT / plan["record"]
    raw = read(folder / "collection.json", node["collection_sha256"])
    assert (raw["status"], raw["actual_slide_friction"], raw["resets"]) == ("collected", .8, 1)
    assert raw["actor_weights_unchanged"] and not any(raw[k] for k in ("learning_updates", "hardware_io", "reserved_seed_used"))
    assert sha(folder / "protocol.json") == sha(PLAN) and sha(folder / "zero/proof.json") == raw["process_local_zero_sha256"]
    assert raw["prefix"]["controls"] == START and tuple(raw["branches"]) == ROLES
    assert raw["controls"] == START + sum(row["controls"] - START for row in raw["branches"].values())
    assert raw["physics_substeps"] == 5 * raw["controls"] and raw["transitions"] == raw["controls"] * plan["composition"]["worlds"]
    assert raw["solver_launches"] == 5 * START + sum(solve_count(row["controls"]) for row in raw["branches"].values())
    fork = read(folder / "fork.json", raw["fork_sha256"])
    assert fork["physical"]["counters"] == [START, 5 * START] and fork["physical"]["fields"] == len(fork["fields"])
    initial = record(folder / "initial.npz", raw["initial_sha256"], ("qpos", "requested_pose"))
    poses = record(folder / "release-poses.npz", raw["release_sha256"], ("poses",))["poses"]
    routed = record(folder / "release-routing.npz", raw["release_routing_sha256"], ("latched_supine", "right", "gravity"))
    selected = routed["latched_supine"] & ~routed["right"]
    assert selected.any() and (~selected).any()
    common = dict(raw["prefix"], qpos_joint_addresses=raw["qpos_joint_addresses"], camera_command=raw["camera_command"])
    prefix = comparison.read_trace(folder / "shared", common["chunks"], 1, START, comparison.EVIDENCE_FIELDS, sha)
    outcomes, populations, diagnostics, firsts, entries = {}, {}, {}, {}, {}
    focused = plan["getup_weight_comparison"]["assessed_previous_failures"]
    tune = plan["forward_input_route"]
    for role, branch in raw["branches"].items():
        controls = branch["controls"]
        clock = raw["solver_roles"][role]
        assert clock["start_time_s"] == raw["solver_roles"]["shared"]["end_time_s"]
        assert (clock["motor_ticks"], clock["solver_launches"]) == (5 * (controls - START), solve_count(controls))
        assert [(row["control"], row["new_factor"]) for row in clock["transitions"]] == [
            (k, v) for k, v in CLOCK_CHANGES.items() if k < controls]
        audit = read(folder / role / "closed-loop-clock.json", clock["audit_sha256"])
        assert audit["controls"] == clock["controls"] and audit["motor_delay_ticks"] == 1
        for event in audit["controls"]:
            original.check_control(event, CLOCK_CHANGES[START])
        is_full = controls == END
        with patch.object(verifier, "standing_checks", release_boundary):
            outcome, populations[role], first = verifier.verify_branch(plan, folder / role, branch, prefix, common, initial, fork)
        outcome["candidate"] = role in CANDIDATES
        outcomes[role], firsts[role] = outcome, first
        np.testing.assert_array_equal(first["actor_input"][:, 3:6], routed["gravity"])
        period, trace, early = physical_readback(plan, folder, raw, role, poses, first, selected)
        entered = trace["roll_phase"][-1] == ROLL
        entries[role] = entered
        assert not (populations[role]["roll"] & ~entered).any()
        diagnostics[role] = dict(**period, roll_entry=int(entered.sum()),
            roll_entry_by_command={name: int(entered[ids].sum()) for name, ids in plan["seven_command"]["groups"].items()},
            previous_failures=[dict(scene=scene, release_pose=str(poses[scene]), supine_actor_selected=bool(selected[scene]),
                first_head_free_upright_control=int(early[scene]), entered_roll=bool(entered[scene])) for scene in focused])
        if is_full:
            seen = raw["forward_input_readback"][role]
            times = [ENTRY + tune["delay_controls"] + k for k in (1, tune["ramp_controls"])]
            np.testing.assert_array_equal([item["control"] for item in seen], times)
            np.testing.assert_array_equal([item["actual"] for item in seen], [forward.modeled_x(tune, k) for k in times])
            assert all(item["worlds"] == outcome["command_admission"]["forward"] for item in seen)
        else:
            assert role not in raw["forward_input_readback"]
    first = firsts[REFERENCES[0]]
    for role in ROLES[1:]:
        for field in ("observed", "actor_input", "mode", "previous_target"):
            np.testing.assert_array_equal(firsts[role][field], first[field], err_msg=field)
        for field in ("raw", "actual_target"):
            mask = np.ones_like(selected) if role in REFERENCES else ~selected
            np.testing.assert_array_equal(firsts[role][field][mask], first[field][mask], err_msg=field)
        np.testing.assert_array_equal(firsts[role]["motor"][0], first["motor"][0])
        diagnostics[role]["first_supine_target_maximum_change_rad"] = float(
            np.max(np.abs(firsts[role]["actual_target"][selected] - first["actual_target"][selected])))
    groups = plan["seven_command"]["groups"]
    paired = {}
    for candidate in CANDIDATES:
        paired[candidate] = {}
        for reference in REFERENCES:
            gained, lost = entries[candidate] & ~entries[reference], entries[reference] & ~entries[candidate]
            paired[candidate][reference] = dict(
                roll_entry_gained=np.flatnonzero(gained).tolist(), roll_entry_lost=np.flatnonzero(lost).tolist(),
                previous_failures_gained=int(gained[focused].sum()), previous_failures_lost=int(lost[focused].sum()),
                outside_supine_actor_losses=int(lost[~selected].sum()),
                route=verifier.compare(populations[candidate], populations[reference], groups))
    passed = [role for role in ROLES if outcomes[role]["passed_development_gate"]]
    output = REPORT / "analysis.json"
    assert not output.exists()
    write(output, dict(status="verified-matched-getup-weight-comparison", protocol_sha256=sha(PLAN),
        collection_sha256=node["collection_sha256"], seed=plan["environment"]["seed"], friction=.8,
        matched_fork=fork["physical"], results=outcomes, diagnostics=diagnostics, paired=paired,
        passing_roles=passed, forward_input_readback=raw["forward_input_readback"],
        transitions=raw["transitions"], solver_launches=raw["solver_launches"],
        peak_gpu_mib=max(row["used_mib"] for row in raw["gpu_samples"]), learning_updates=0,
        reserved_seed_used=False, hardware_io=False))
    node.update(status="reviewed", result=rel(output), result_sha256=sha(output), passing_roles=passed)
    info = dict(current_protocol_execution=STAGE + "-reviewed", current_evidence=rel(output))
    project["staged_training_request"].update(info)
    project.update(info)
    write(PROJECT, project)
    print("GETUP_ARCHIVED_WEIGHTS_SCORED", sha(output), passed,
          {role: (row["roll_complete"], row["command_admission"], row["complete"]) for role, row in outcomes.items()},
          flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "sample", "score"))
    option = parser.parse_args().action
    with ((Path.home() / "XGO-Duck/training.lock").open("a") as lock, torch.inference_mode(),
          patch.multiple(driver, KEY=KEY, STAGE=STAGE, PLAN=PLAN, REPORT=REPORT, ROLES=ROLES, collect=collect),
          patch.multiple(parent, config=release.base.configured, PLAN=PLAN, RecordedObserver=forward.RetryObserver),
          patch.object(comparison.feedback, "components", driver.isolated_components)):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {"freeze": freeze, "sample": driver.sample, "score": score}[option]()
