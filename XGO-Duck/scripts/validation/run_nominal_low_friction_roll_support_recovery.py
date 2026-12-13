"""Score an archived low-friction roll actor after the same qualifying get-up."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime
import fcntl
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import torch

import run_nominal_low_friction_forward_input_route as forward
import run_nominal_low_friction_getup_weight_comparison as getup
from nominal_skill_composition_controller import COMMAND, ROLLING
from review_nominal_low_friction_roll_recovery_source import KEY, PRIOR, REPORT
from review_nominal_skill_composition_handoff import replay
from roll_contact_clock_capture import ContactClock


ROOT, PROJECT, read, rel, sha, write = forward.ROOT, forward.PROJECT, forward.read, forward.rel, forward.sha, forward.write
window, driver, parent, comparison = forward.window, forward.driver, forward.parent, forward.comparison
original, verifier = forward.original, forward.verifier
STAGE = KEY.replace("_", "-")
PLAN = ROOT / "configs/experiments" / f"{KEY}.json"
REFERENCES = ("official-roll-first", "official-roll-repeat")
CANDIDATE = "archived-low-friction-roll"
ROLES = (*REFERENCES, CANDIDATE)
LABELS = dict(zip(("shared", *ROLES), ("共同跌倒、起身及站立", "官方滚翻第一遍", "官方滚翻第二遍", "低摩擦加权训练滚翻"), strict=True))
START, ENTRY, END = 600, forward.ENTRY, forward.END
FINE_END, ROLL_END = 660, 1050
LOAD_FIRST, LOAD_LAST = 623, 640
SLOT = "archived-low-friction-roll"


def arm_solves(last):
    return 5 * (last - START + (FINE_END - START) * 3 + min(last, ROLL_END) - FINE_END)


def freeze():
    project = read(PROJECT)
    goals, task = project["goal_execution"], project["staged_training_request"]
    node, previous = goals[KEY], goals[PRIOR]
    assert parent.allowed(project, STAGE) and node["status"] == "reviewing-saved-roll-support"
    assert not task["simulation_running"] and not PLAN.exists()
    source_path = REPORT / "saved-roll-support-readback.json"
    source = read(source_path)
    assert source["source_result_sha256"] == previous["result_sha256"] and not source["heldout_used"]
    archived = source["archived_roll"]
    candidate = node["getup_model"]
    assert candidate["getup_pose_gate_passed"] and not candidate["complete_route_gate_passed"]
    for receipt in (archived, candidate):
        for name in ("model", "checkpoint"):
            assert sha(ROOT / receipt[name]) == receipt[name + "_sha256"]
    previous_path = ROOT / previous["protocol"]
    plan = read(previous_path, previous["protocol_sha256"])
    d = plan["composition"]
    assert (d["foot_friction"], plan["environment"]["seed"], d["existing_low_friction_reserved_seed"]) == (.8, 1257, 2246)
    assert (d["roll_start_control"], d["command_entry_control"], d["maximum_controls"]) == (START, ENTRY, END)
    assert d["roll_deadline_control"] == ROLL_END and plan["roll_route"]["minimum_roll_completion"] == 812
    assert plan["solver_comparison"]["prefix_changes"] == [[100, 2], [160, 1], [START, 4], [FINE_END, 2], [ROLL_END, 1]]
    assert plan["seven_command"]["minimum_overall"] == 852 and set(plan["seven_command"]["minimum_by_command"].values()) == {122}
    assert 360 - plan["roll_route"]["roll"]["criteria"]["completion_tolerance_deg"] == 330
    model = plan["models"]
    model["getup-supine"] = dict(model=candidate["model"], model_sha256=candidate["model_sha256"], seed=1257)
    model[SLOT] = dict(model=archived["model"], model_sha256=archived["model_sha256"], seed=1257)
    plan["policy_home"][SLOT] = plan["policy_home"]["official-forward-roll"]
    for item in getup.MODEL_SLOTS.values():
        del model[item]
        del plan["policy_home"][item]
    expected = parent.onnx_session(ROOT / model["official-forward-roll"]["model"]).get_modelmeta().custom_metadata_map
    actual = parent.onnx_session(ROOT / model[SLOT]["model"]).get_modelmeta().custom_metadata_map
    assert expected == actual
    del plan["getup_weight_comparison"]
    controls = START + len(ROLES) * (END - START)
    launches = 5 * (START + 60) + len(ROLES) * arm_solves(END)
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%dT%H%M%S")
    run = f"duck-roll-archive-friction080-s1257-{stamp}"
    plan["environment"]["run_id"] = run
    plan["standing_pair"].update(roles=list(ROLES), common_snapshot_control=START)
    plan["solver_comparison"].update(fine_solver_interval=[START, END], maximum_solver_launches=launches)
    records = [previous_path, source_path, Path(__file__).resolve(), ROOT / node["source"],
               ROOT / archived["export"], ROOT / archived["route_evidence"],
               *(ROOT / m[key] for m in (candidate, archived) for key in ("model", "checkpoint"))]
    plan["references"].update({rel(path): sha(path) for path in records})
    plan.update(stage=STAGE, record=f"records/evaluations/{run}", maximum_unique_controls=controls,
                maximum_control_transitions=controls * d["worlds"], maximum_physics_substeps=5 * controls,
                roll_actor_recovery=dict(source_readback=rel(source_path), source_readback_sha256=sha(source_path),
                    candidate_role=CANDIDATE, candidate_model_slot=SLOT, capture_controls=[LOAD_FIRST, LOAD_LAST],
                    focused_scenes=[row["scene"] for row in source["scenes"] if row["command"] == "strafe-left"]),
                contact_load=dict(capture_seconds=[LOAD_FIRST*.02, LOAD_LAST*.02], maximum_batched_substeps=launches,
                    load_threshold_nominal_weight_fraction=.02))
    parent.base.shared.assert_sources(plan)
    observer = parent.preflight()
    write(PLAN, plan)
    ticket = REPORT / "preflight.json"
    write(ticket, dict(protocol_sha256=sha(PLAN), observer=observer, physical_substeps=0, common_roll_control=START,
        maximum_batched_controls=controls, maximum_solver_launches=launches, roll_onnx_metadata_matches=True,
        hardware_io=False, learning_updates=0, reserved_seed_used=False))
    node.update(status="sample-ready", protocol=rel(PLAN), protocol_sha256=sha(PLAN), preflight=rel(ticket),
                run_id=run, saved_support_readback=rel(source_path), saved_support_readback_sha256=sha(source_path))
    info = dict(current_protocol_execution=STAGE + "-frozen", current_evidence=rel(ticket))
    task.update(info, current_protocol=rel(PLAN), current_protocol_frozen=True,
                next_gate="Compare the official and archived low-friction roll actors on original support, standing and command scores.")
    project.update(info)
    write(PROJECT, project)
    print("ROLL_SUPPORT_RECOVERY_FROZEN", run, sha(PLAN), controls, launches, flush=True)


def collect(env, plan, actors, folder, observer, watch, ledger):
    sensor = ContactClock(env, plan["contact_load"])
    clock = None
    network = actors["official-forward-roll"]
    original_actor = network.forward
    inputs = forward.controller.SevenCommandTurnFeedbackController
    settings = plan["forward_input_route"]
    measures = {role: [] for role in ROLES}
    speed_readback = {}

    class Clock(original.SolverClock):
        def __init__(self, *args):
            nonlocal clock
            super().__init__(*args)
            clock = self
            self.rows["shared"]["transitions"] = []
            self.solve_original = self.solve
            self.solve = self.read_solve

        def enter(self, role):
            self.role = role
            self.rows[role] = dict(self.new_arm(), transitions=[[START, 4]])
            self.select(4)

        def control_step(self, action):
            control = env.common_step_counter
            changes = {100: 2, 160: 1} if self.role == "shared" else {FINE_END: 2, ROLL_END: 1}
            if control in changes:
                self.select(changes[control])
                self.rows[self.role]["transitions"].append([control, self.factor])
            return super().control_step(action)

        def read_solve(self):
            self.solve_original()
            control = env.common_step_counter
            if self.role != "shared" and LOAD_FIRST <= control < LOAD_LAST:
                assert self.factor == 4
                measures[self.role].append(sensor.read_contacts()[1].astype(np.float32))

    def choose(obs):
        if clock.role == CANDIDATE:
            return actors[SLOT](obs)
        return original_actor(obs)

    class ForwardInput(inputs):
        def advance(self, control, sensed):
            actual, bridge = super().advance(control, sensed)
            begin = ENTRY + settings["delay_controls"]
            if control > begin:
                active = self.forward_worlds & (self.mode == COMMAND)
                actual[active, 48] = float(forward.modeled_x(settings, control))
                if control in (begin + 1, begin + settings["ramp_controls"]):
                    recorded = parent.cpu(actual[active, 48])
                    assert len(recorded) > 0 and np.all(recorded == recorded[0])
                    speed_readback.setdefault(clock.role, []).append(dict(control=control, worlds=len(recorded), value=float(recorded[0])))
            return actual, bridge

    publish = observer.publish

    def label(path, state):
        publish(path, dict(state, purpose=f"低摩擦滚翻权重对照｜{LABELS[state['phase']]}"))

    with (patch.multiple(window, WindowClock=Clock, ROLES=ROLES, LABELS=LABELS),
          patch.object(network, "forward", choose),
          patch.object(forward.controller, "SevenCommandTurnFeedbackController", ForwardInput),
          patch.object(observer, "publish", label)):
        window.collect(env, plan, actors, folder, observer, watch, ledger)
    paths = {}
    for role, samples in measures.items():
        if samples:
            path = folder / role / "early-roll-normal-load.npz"
            np.savez_compressed(path, normal_force_n=np.stack(samples))
            paths[role] = dict(path=rel(path), sha256=sha(path), samples=len(samples))
    ledger.update(early_roll_load=paths, load_threshold_n=sensor.threshold, forward_input_readback=speed_readback)


def entry_boundary(plan, folder, record, trajectory):
    entry, = (row for row in record["boundaries"] if row["control"] == START)
    path = folder / entry["file"]
    assert sha(path) == entry["sha256"]
    with np.load(path, allow_pickle=False) as saved:
        first = dict(saved)
    np.testing.assert_array_equal(first["mode"], trajectory["mode"][START])
    rolling = first["mode"] == ROLLING
    assert rolling.any() and not first["actor_input"][rolling, 34:].any()
    return dict(matched_roll_control=START, rolling=int(rolling.sum()),
                roll_model_sha256=plan["models"]["official-forward-roll"]["model_sha256"]), first


def score():
    project, plan = driver.checked("score-pending")
    node = project["goal_execution"][KEY]
    folder = ROOT / plan["record"]
    raw = read(folder / "collection.json", node["collection_sha256"])
    assert (raw["status"], raw["actual_slide_friction"], raw["resets"]) == ("collected", .8, 1)
    assert raw["actor_weights_unchanged"] and not any(raw[k] for k in ("hardware_io", "learning_updates", "reserved_seed_used"))
    assert sha(folder / "protocol.json") == sha(PLAN) and sha(folder / "zero/proof.json") == raw["process_local_zero_sha256"]
    assert raw["prefix"]["controls"] == START and tuple(raw["branches"]) == ROLES
    assert raw["controls"] == START + sum(row["controls"] - START for row in raw["branches"].values())
    assert raw["transitions"] == raw["controls"] * plan["composition"]["worlds"] and raw["physics_substeps"] == 5 * raw["controls"]
    assert raw["solver_launches"] == 5 * (START + 60) + sum(arm_solves(row["controls"]) for row in raw["branches"].values())
    assert raw["solver_roles"]["shared"]["transitions"] == [[100, 2], [160, 1]]
    fork = read(folder / "fork.json", raw["fork_sha256"])
    assert fork["physical"]["counters"] == [START, 5*START]
    assert sha(folder / "initial.npz") == raw["initial_sha256"]
    with np.load(folder / "initial.npz", allow_pickle=False) as saved:
        initial = dict(saved)
    common = dict(raw["prefix"], qpos_joint_addresses=raw["qpos_joint_addresses"], camera_command=raw["camera_command"])
    prefix = comparison.read_trace(folder / "shared", common["chunks"], 1, START, comparison.EVIDENCE_FIELDS, sha)
    outcomes, populations, starts, status, loads = {}, {}, {}, {}, {}
    for role, branch in raw["branches"].items():
        clock = raw["solver_roles"][role]
        assert clock["solver_launches"] == arm_solves(branch["controls"]) and clock["motor_ticks"] == 5*(branch["controls"]-START)
        assert clock["transitions"] == [row for row in ([START, 4], [FINE_END, 2], [ROLL_END, 1])
                                        if row[0] < branch["controls"]]
        audit = read(folder / role / "closed-loop-clock.json", clock["audit_sha256"])
        for event in audit["controls"]:
            original.check_control(event, 4)
        spec = plan if role in REFERENCES else dict(plan, models=dict(plan["models"], **{"official-forward-roll": plan["models"][SLOT]}))
        with patch.object(verifier, "standing_checks", entry_boundary):
            outcome, populations[role], starts[role] = verifier.verify_branch(spec, folder / role, branch, prefix, common, initial, fork)
        outcome["candidate"] = role == CANDIDATE
        pieces = [dict(row, file=f"{directory}/{row['file']}")
                  for directory, part in (("shared", common), (role, branch)) for row in part["chunks"]]
        _, entered, passed, reasons, peaks, _ = replay(plan, folder, dict(chunks=pieces))
        np.testing.assert_array_equal(passed, populations[role]["roll"])
        np.testing.assert_array_equal(entered, starts[role]["mode"] == ROLLING)
        status[role] = dict(entered=entered, passed=passed, reasons=reasons, supported=peaks[1])
        outcome.update(roll_entry=int(entered.sum()), roll_reasons=dict(Counter(reasons)))
        outcomes[role] = outcome
        proof = raw["early_roll_load"][role]
        assert sha(ROOT / proof["path"]) == proof["sha256"] and proof["samples"] == (LOAD_LAST-LOAD_FIRST)*20
        with np.load(ROOT / proof["path"], allow_pickle=False) as archive:
            force = archive["normal_force_n"]
        assert force.shape == (proof["samples"], len(entered), 4) and np.isfinite(force).all() and (force >= 0).all()
        loaded = force > raw["load_threshold_n"]
        loads[role] = dict(any_ms=loaded[..., 0].sum(axis=0), head_ms=loaded[..., 1].sum(axis=0),
                           feet_ms=loaded[..., 2:].any(axis=2).sum(axis=0))
        if branch["controls"] == END:
            seen = raw["forward_input_readback"][role]
            assert len(seen) == 2 and all(item["value"] == float(forward.modeled_x(plan["forward_input_route"], item["control"])) for item in seen)
        else:
            assert role not in raw["forward_input_readback"]
    common_first = starts[REFERENCES[0]]
    for role in ROLES[1:]:
        first = starts[role]
        for name in ("observed", "actor_input", "mode", "previous_target"):
            np.testing.assert_array_equal(first[name], common_first[name], err_msg=name)
        np.testing.assert_array_equal(first["motor"][0], common_first["motor"][0])
        if role in REFERENCES:
            for name in ("raw", "actual_target"):
                np.testing.assert_array_equal(first[name], common_first[name])
    test = status[CANDIDATE]
    used = test["entered"]
    np.testing.assert_array_equal(used, status[REFERENCES[0]]["entered"])
    np.testing.assert_array_equal(used, status[REFERENCES[1]]["entered"])
    target = plan["roll_actor_recovery"]["focused_scenes"]
    pairs = {}
    for reference in REFERENCES:
        control = status[reference]
        gained, lost = test["passed"] & ~control["passed"], control["passed"] & ~test["passed"]
        delta = test["supported"] - control["supported"]
        pairs[reference] = dict(gained=np.flatnonzero(gained).tolist(), lost=np.flatnonzero(lost).tolist(),
            median_supported_angle_difference_deg=float(np.median(delta[used])),
            median_early_load_difference_ms={k: float(np.median((loads[CANDIDATE][k] - loads[reference][k])[used]))
                                             for k in loads[CANDIDATE]},
            transfer=verifier.compare(populations[CANDIDATE], populations[reference], plan["seven_command"]["groups"]))
    passed = [role for role in ROLES if outcomes[role]["passed_development_gate"]]
    output = REPORT / "analysis.json"
    assert not output.exists()
    write(output, dict(status="verified-low-friction-roll-actor-comparison", seed=plan["environment"]["seed"], friction=.8,
        protocol_sha256=sha(PLAN), collection_sha256=node["collection_sha256"], matched_fork=fork["physical"],
        results=outcomes, paired=pairs, passing_roles=passed,
        first_rolling_target_maximum_change_rad=float(np.max(np.abs(starts[CANDIDATE]["actual_target"][used] - common_first["actual_target"][used]))),
        focused_scenes={r: [dict(scene=w, reason=str(data["reasons"][w]), supported_deg=float(data["supported"][w]),
            **{key: int(value[w]) for key, value in loads[r].items()}) for w in target] for r, data in status.items()},
        early_roll_load=raw["early_roll_load"], actual_load_threshold_n=raw["load_threshold_n"],
        forward_input_readback=raw["forward_input_readback"], transitions=raw["transitions"], solver_launches=raw["solver_launches"],
        peak_gpu_mib=max(row["used_mib"] for row in raw["gpu_samples"]), learning_updates=0, hardware_io=False, reserved_seed_used=False))
    node.update(status="reviewed", result=rel(output), result_sha256=sha(output), passing_roles=passed)
    info = dict(current_protocol_execution=STAGE + "-reviewed", current_evidence=rel(output))
    project["staged_training_request"].update(info)
    project.update(info)
    write(PROJECT, project)
    print("ROLL_SUPPORT_RECOVERY_SCORED", sha(output), passed,
          {role: (row["roll_complete"], row["command_admission"], row["complete"]) for role, row in outcomes.items()}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "sample", "score"))
    option = parser.parse_args().action
    with ((Path.home() / "XGO-Duck/training.lock").open("a") as lock, torch.inference_mode(),
          patch.multiple(driver, KEY=KEY, STAGE=STAGE, PLAN=PLAN, REPORT=REPORT, ROLES=ROLES, collect=collect),
          patch.multiple(parent, config=window.base.configured, PLAN=PLAN, RecordedObserver=forward.RetryObserver),
          patch.object(comparison.feedback, "components", driver.isolated_components)):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {"freeze": freeze, "sample": driver.sample, "score": score}[option]()
