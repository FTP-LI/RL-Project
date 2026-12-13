"""Original release clock and score with a two-interval witness for the lag arm. Other criteria stay fixed."""
from run_nominal_low_friction_getup_weight_comparison import (
    driver,ROOT,read,sha,START,record,comparison,solve_count,CLOCK_CHANGES,original,
    END,patch,verifier,release_boundary,np,physical_readback,ROLL,write,rel,PROJECT,ENTRY,forward)
import run_nominal_low_friction_getup_weight_comparison as active


from contextlib import ExitStack
import torch
from run_nominal_roll_closed_loop_timestep import (
    MOTOR_PERIOD,CONTROL_PERIOD,CLOCK_TOLERANCE,AUDIT_CONTROLS,ROLES,check_control)

def control_step(self, action):
    k = self.env.common_step_counter
    if self.role == ROLES[-1] and k == self.stop:
        # Restore the native integrator before subsequent standing and commands.
        self.select(1)
    if self.role == 'shared' or not self.start <= k < self.start + AUDIT_CONTROLS:
        return self.environment_step(action)
    env = self.env
    actuator, = env.scene['robot'].actuators
    assert actuator.cfg.delay_min_lag == actuator.cfg.delay_max_lag == 2
    entry = dict(control=k, events=[], elapsed_solver_s_world_0=[])
    begin = self.sim.data.time.clone()
    self.audit = entry
    calls = (
        (env.action_manager, 'process_action', 'action'),
        (env.action_manager, 'apply_action', 'apply'),
        (env.scene, 'write_data_to_sim', 'write'),
        (actuator, 'apply_delay', 'delay'),
        (actuator, 'compute', 'motor'),
        (env.scene, 'update', 'scene'),
        (env.sim, 'forward', 'forward'),
        (env.sim, 'sense', 'sense'),
        (env.observation_manager, 'compute', 'history'),
    )

    def record(method, label):
        def call(*args, **kwargs):
            entry['events'].append(label)
            if label == 'history':
                assert kwargs['update_history'] is True
            if label == 'scene':
                assert kwargs['dt'] == MOTOR_PERIOD
            return method(*args, **kwargs)
        return call

    try:
        with ExitStack() as stack:
            for obj, method, label in calls:
                stack.enter_context(patch.object(obj, method, record(getattr(obj, method), label)))
            result = self.environment_step(action)
    finally:
        self.audit = None
    elapsed = self.sim.data.time.clone() - begin
    torch.testing.assert_close(elapsed, torch.full_like(elapsed, CONTROL_PERIOD), atol=5 * CLOCK_TOLERANCE, rtol=0)
    entry['elapsed_control_s_world_0'] = float(elapsed[0].item())
    check_control(entry, self.factor)
    assert env.common_step_counter == k + 1 and env._sim_step_counter == 5 * (k + 1)
    arm = self.rows[self.role]
    arm['controls'].append(entry)
    if len(arm['controls']) == AUDIT_CONTROLS:
        path = self.folder / self.role / 'closed-loop-clock.json'
        write(path, dict(role=self.role, controls=arm['controls'], worlds=self.env.num_envs,
            checked_every_world_clock=True, unchanged_motor_input_between_solver_launches=True,
            motor_delay_ticks=2, host_simulation_step_s=MOTOR_PERIOD, actor_observation_step_s=CONTROL_PERIOD))
        arm['audit_sha256'] = sha(path)
        print('ROLL_TIMESTEP_CLOCK_VERIFIED', self.role, k + 1, arm['audit_sha256'], flush=True)
    return result

def score():
    KEY,STAGE,PLAN,REPORT=active.KEY,active.STAGE,active.PLAN,active.REPORT
    ROLES,REFERENCES,CANDIDATES=active.ROLES,active.REFERENCES,active.CANDIDATES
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
        assert audit["controls"] == clock["controls"] and audit["motor_delay_ticks"] == 2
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
