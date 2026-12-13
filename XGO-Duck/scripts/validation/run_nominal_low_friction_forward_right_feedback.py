"""Compare extra right-support yaw feedback from a shared low-friction command state."""

from argparse import ArgumentParser
from datetime import datetime
import fcntl
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import torch

import nominal_skill_composition_controller as controller
import run_nominal_low_friction_full_roll_clock as previous
from walking_actuator_yaw_feedback import projected_feedback_target


window, driver, parent = previous.window, previous.driver, previous.parent
original, recorder, verifier, comparison = previous.original, window.recorder, previous.verifier, previous.comparison
ROOT, PROJECT, read, rel, sha, write = previous.ROOT, previous.PROJECT, previous.read, previous.rel, previous.sha, previous.write
KEY, STAGE = 'nominal_low_friction_forward_right_feedback', 'nominal-low-friction-forward-right-feedback'
PLAN = ROOT/'configs/experiments'/f'{KEY}.json'
REPORT = previous.REPORT.with_name('low-friction-forward-right-feedback')
ROLES = ('forward-reference-first', 'forward-reference-repeat', 'forward-right-feedback')
LABELS = dict(zip(('shared', *ROLES), ('共同起身、滚翻、站稳', '原前进反馈一', '原前进反馈二', '右脚单支撑附加反馈'), strict=True))
ENTRY, END, FOOT = 1125, 2125, 2
PREFIX_CLOCK = {100: 2, 160: 1, 600: 4, 660: 2, 1050: 1}
PREFIX_LAUNCHES = 5*(ENTRY + 60 + 60*3 + (1050-660))


def adjusted_yaw(base, phase, logit, threshold, delta, cap):
    eligible = (phase==FOOT) & (logit>=threshold)
    return np.where(eligible, np.clip(base-delta, -cap, cap), base).astype(np.float32)


def freeze():
    project = read(PROJECT)
    goal, task = project['goal_execution'], project['staged_training_request']
    assert parent.allowed(project, previous.STAGE) and not task['simulation_running']
    assert not PLAN.exists() and not REPORT.exists() and not torch.cuda.is_initialized()
    prior = goal[previous.KEY]
    assert prior['status']=='reviewed' and prior['preferred'] is None
    plan = read(ROOT/prior['protocol'], prior['protocol_sha256'])
    result = read(ROOT/prior['result'], prior['result_sha256'])
    yaw_record = prior['forward_yaw_readback']
    yaw = read(ROOT/yaw_record['path'], yaw_record['sha256'])
    assert yaw['analysis_sha256']==prior['result_sha256'] and not result['reserved_seed_used']
    row = result['results']['early-1ms-repeat']
    assert row['controls']==END and row['commands']['forward']['complete']==117
    terminal = yaw['results']['early-1ms-repeat']
    misses = [s for s in terminal['scenes'] if not s['original_success']]
    assert terminal['admitted']==123 and len(misses)==6 and all(s['failed_checks']==['yaw_error'] for s in misses)
    assert all(s['support']['right_only']['mean_signed_yaw_rad_s']>0 for s in misses)
    d, walking, seven = plan['composition'], plan['walking'], plan['seven_command']
    assert (plan['environment']['seed'], d['worlds'], d['foot_friction'], d['existing_low_friction_reserved_seed'])==(1257, 896, .8, 2246)
    assert (d['command_entry_control'], d['maximum_controls'], d['control_period_s'], d['physics_period_s'])==(ENTRY, END, .02, .004)
    assert len(seven['groups'])==7 and all(len(ids)==128 for ids in seven['groups'].values())
    assert seven['minimum_by_command']['forward']==122 and seven['minimum_overall']==852
    assert (walking['feedback']['maximum_yaw_input_rad_s'], walking['feedback']['maximum_joint_correction_rad'])==(.12, .03)
    assert walking['shared_prefix_controls']==84 and walking['criteria']['yaw_error_max']==.20
    np.testing.assert_allclose(adjusted_yaw(np.array([-.12, -.11, .04, .04]), np.array([2,2,1,2]),
        np.array([1.,1.,1.,-1.]), .5, .02, .12), [-.12,-.12,.04,.04], atol=1e-7, rtol=0)
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S')
    run = f'duck-forward-right-feedback-friction080-s1257-{stamp}'
    controls = ENTRY+len(ROLES)*(END-ENTRY)
    launches = PREFIX_LAUNCHES+5*(controls-ENTRY)
    plan['environment']['run_id'] = run
    plan['standing_pair'].update(common_snapshot_control=ENTRY, roles=list(ROLES))
    plan['solver_comparison'] = dict(fine_solver_interval=[ENTRY, END], maximum_solver_launches=launches,
                                     prefix_changes=[list(row) for row in PREFIX_CLOCK.items()])
    d['observer']['sampling_wall_seconds'] = 1200
    plan.update(stage=STAGE, record=f'records/evaluations/{run}', maximum_unique_controls=controls,
        maximum_physics_substeps=5*controls, maximum_control_transitions=controls*d['worlds'],
        forward_right_feedback=dict(delta_rad_s=.02, development_margin_rad_s=.002, parent_missed_scenes=[x['scene'] for x in misses],
            correction='On confident right-only support and predicted positive yaw, subtract 0.02 rad/s from the current bounded feedback.',
            diagnostic_recording='Measure admitted command groups for 20 s even when an upstream group is below the unchanged acceptance gate.'))
    for field in ('protocol', 'result'):
        plan['references'][prior[field]] = prior[field+'_sha256']
    plan['references'][yaw_record['path']] = yaw_record['sha256']
    for path in (Path(__file__).resolve(), Path(projected_feedback_target.__code__.co_filename).resolve()):
        plan['references'][rel(path)] = sha(path)
    parent.base.shared.assert_sources(plan)
    observer = parent.preflight()
    REPORT.mkdir()
    write(PLAN, plan)
    receipt = REPORT/'preflight.json'
    write(receipt, dict(protocol_sha256=sha(PLAN), observer=observer, physical_substeps=0,
        matched_command_control=ENTRY, maximum_batched_controls=controls, maximum_scene_transitions=controls*d['worlds'],
        maximum_solver_launches=launches, learning_updates=0, reserved_seed_used=False))
    goal[KEY] = dict(status='sample-ready', protocol=rel(PLAN), protocol_sha256=sha(PLAN), preflight=rel(receipt),
                     run_id=run, hardware_io=False)
    goal['full_motion_training_plan'].update(status='low-friction-forward-comparison', active_stage=KEY)
    info = dict(current_protocol_execution=STAGE+'-frozen', current_evidence=rel(receipt))
    task.update(info, current_stage=STAGE, current_protocol=rel(PLAN), current_protocol_frozen=True,
                next_gate='Score the matched terminal command trajectories and verify actual correction delivery.')
    project.update(info)
    write(PROJECT, project)
    print('FORWARD_RIGHT_FEEDBACK_FROZEN', sha(PLAN), run, controls, launches, flush=True)


def collect(env, plan, actors, folder, observer, watch, ledger):
    role = 'shared'
    rows = {r: [] for r in ROLES}
    first, latest = {}, {}
    delta = plan['forward_right_feedback']['delta_rad_s']

    class Clock(original.SolverClock):
        def __init__(self, env, folder, plan):
            super().__init__(env, folder, plan)
            self.rows['shared']['transitions'] = []

        def enter(self, branch):
            nonlocal role
            self.role = role = branch
            self.rows[branch] = self.new_arm()
            self.check_model_step(1)

        def control_step(self, action):
            k = self.env.common_step_counter
            if self.role=='shared' and k in PREFIX_CLOCK:
                self.select(PREFIX_CLOCK[k])
                self.rows['shared']['transitions'].append([k, self.factor])
            return super().control_step(action)

    class Feedback(controller.ForwardFeedback):
        def advance(self, x, ids, step):
            baseline = super().advance(x, ids, step)
            if step<=self.direction_start:
                return baseline
            history = self.history[ids].reshape(len(ids), -1)
            phase, logit = self.observer.predict(x), self.predict(history)
            proposal = adjusted_yaw(baseline, phase, logit, self.thresholds[FOOT], delta, self.law.cap)
            sensor = env.scene['feet_ground_contact'].data.found.reshape(env.num_envs, 2, -1).any(dim=-1)
            left, right = parent.cpu(sensor)[ids].T
            applied = proposal if role==ROLES[-1] else baseline
            fields = dict(step=np.full(len(ids), step), world=ids.copy(), phase=phase, logit=logit,
                actual_support=left.astype(np.int8)+2*right.astype(np.int8), baseline=baseline,
                proposal=proposal, applied=applied)
            rows[role].append(fields)
            latest.update(fields)
            return applied

    class AuditedComposition(recorder.Composition):
        def apply(self, term, previous_target, control, action):
            super().apply(term, previous_target, control, action)
            if role!=ROLES[-1] or first or not latest or not np.any(latest['applied']!=latest['baseline']):
                return
            assert control==ENTRY+int(latest['step'][0])-1
            ids = torch.as_tensor(latest['world'], device=env.device)
            changed = latest['applied']!=latest['baseline']
            bank = self.commands
            home, limits = bank.homes[controller.COMMAND], bank.limits
            normal = (action.raw[ids]+home).clamp(min=limits[:,0], max=limits[:,1])
            ref_obs = action.actor_input[ids].clone()
            ref_obs[:,50] = torch.as_tensor(latest['baseline'], device=env.device)
            ref_action = actors['forward-official'](parent.base.shared.td('actor', ref_obs))
            reference, _ = projected_feedback_target(normal, ref_action, home, limits, bank.feedback.maximum_target_change)
            applied, _ = projected_feedback_target(normal, action.alternate[ids], home, limits, bank.feedback.maximum_target_change)
            assert not action.bridge[ids].any()
            torch.testing.assert_close(applied, term._processed_actions[ids], rtol=0, atol=0)
            target_changes = np.abs(parent.cpu(applied-reference))
            assert target_changes[changed].max()>0 and np.all(target_changes[~changed]<=1e-6)
            first.update(control=control, changed_worlds=latest['world'][changed].tolist(),
                         maximum_applied_target_difference_rad=float(target_changes.max()))
            write(folder/'first-target-effect.json', first)

    # Score with the original plan. The diagnostic collector records even when
    # an upstream group lacks enough worlds to pass the final route gate.
    seven = plan['seven_command']
    recording_plan = dict(plan, seven_command=dict(seven, minimum_overall=0,
                          minimum_by_command={name:0 for name in seven['groups']}))
    publish = observer.publish

    def publish_feedback(directory, state):
        publish(directory, dict(state, purpose=f'低摩擦前进反馈对照｜{LABELS[state["phase"]]}'))

    with (patch.multiple(window, WindowClock=Clock, ROLES=ROLES, LABELS=LABELS),
          patch.object(recorder, 'Composition', AuditedComposition), patch.object(controller, 'ForwardFeedback', Feedback),
          patch.object(observer, 'publish', publish_feedback)):
        window.collect(env, recording_plan, actors, folder, observer, watch, ledger)
    filename = folder/'feedback-readback.npz'
    tables = {f'{r}/{name}':np.concatenate([chunk[name] for chunk in table])
              for r, table in rows.items() if table for name in table[0]}
    if tables:
        np.savez_compressed(filename, **tables)
        ledger['feedback_readback_sha256'] = sha(filename)
    ledger['first_target_effect_sha256'] = sha(folder/'first-target-effect.json') if first else None


def command_first(plan, folder, record, trajectory):
    crumb, = (row for row in record['boundaries'] if row['control']==ENTRY)
    file = folder/crumb['file']
    assert sha(file)==crumb['sha256']
    with np.load(file, allow_pickle=False) as data:
        first = dict(data)
    np.testing.assert_array_equal(first['mode'], trajectory['mode'][ENTRY])
    return dict(matched_snapshot_control=ENTRY, worlds_entered=int((first['mode']==controller.COMMAND).sum())), first


def verify_feedback(plan, folder, raw, first):
    filename = folder/'feedback-readback.npz'
    assert sha(filename)==raw['feedback_readback_sha256']
    x = controller.ForwardFeedback(plan['walking'], plan['composition']['worlds'])
    evidence = {}
    with np.load(filename, allow_pickle=False) as data:
        for r in ROLES:
            table = {name: data[f'{r}/{name}'] for name in ('step','world','phase','logit','actual_support','baseline','proposal','applied')}
            assert np.isfinite(table['logit']).all()
            changes = adjusted_yaw(table['baseline'], table['phase'], table['logit'], x.thresholds[FOOT],
                                   plan['forward_right_feedback']['delta_rad_s'], x.law.cap)
            np.testing.assert_array_equal(table['proposal'], changes)
            applied = table['applied']
            np.testing.assert_array_equal(applied, changes if r==ROLES[-1] else table['baseline'])
            expected_ids = np.flatnonzero(first[r]['mode']==controller.COMMAND)
            ids = np.intersect1d(expected_ids, plan['seven_command']['groups']['forward'])
            steps = np.arange(x.direction_start+1, END-ENTRY+1)
            np.testing.assert_array_equal(table['step'], np.repeat(steps, len(ids)))
            np.testing.assert_array_equal(table['world'], np.tile(ids, len(steps)))
            changed = applied!=table['baseline']
            on_right = int((changed&(table['actual_support']==FOOT)).sum())
            evidence[r] = dict(forward_worlds=len(ids), support_samples=len(applied), input_changes=int(changed.sum()),
                               actual_right_changes=on_right, other_actual_support_changes=int(changed.sum())-on_right)
    if evidence[ROLES[-1]]['input_changes']:
        effect = read(folder/'first-target-effect.json', raw['first_target_effect_sha256'])
        assert effect['control']>=ENTRY+x.direction_start and effect['maximum_applied_target_difference_rad']>0
        evidence[ROLES[-1]]['first_target_effect'] = effect
    return evidence


def score():
    project, plan = driver.checked('score-pending')
    node = project['goal_execution'][KEY]
    folder = ROOT/plan['record']
    raw = read(folder/'collection.json', node['collection_sha256'])
    assert (raw['status'], raw['actual_slide_friction'], raw['resets'])==('collected', .8, 1)
    assert raw['actor_weights_unchanged'] and not (raw['learning_updates'] or raw['reserved_seed_used'] or raw['hardware_io'])
    assert raw['transitions']==plan['maximum_control_transitions'] and raw['solver_launches']==plan['solver_comparison']['maximum_solver_launches']
    assert sha(folder/'zero/proof.json')==raw['process_local_zero_sha256'] and sha(folder/'protocol.json')==sha(PLAN)
    assert raw['prefix']['controls']==ENTRY and tuple(raw['branches'])==ROLES
    clock = raw['solver_roles']
    assert clock['shared']['transitions']==[list(row) for row in PREFIX_CLOCK.items()]
    assert clock['shared']['solver_launches']==PREFIX_LAUNCHES
    fork = read(folder/'fork.json', raw['fork_sha256'])
    assert fork['physical']['counters']==[ENTRY,5*ENTRY]
    assert sha(folder/'initial.npz')==raw['initial_sha256'] and sha(folder/'release-poses.npz')==raw['release_sha256']
    with np.load(folder/'initial.npz', allow_pickle=False) as stored:
        initial = dict(stored)
    common = dict(raw['prefix'], qpos_joint_addresses=raw['qpos_joint_addresses'], camera_command=raw['camera_command'])
    prefix = comparison.read_trace(folder/'shared', common['chunks'], 1, ENTRY, comparison.EVIDENCE_FIELDS, sha)
    outcomes, populations, first = {}, {}, {}
    for role, branch in raw['branches'].items():
        metrics = clock[role]
        assert metrics['motor_ticks']==metrics['solver_launches']==5*(END-ENTRY)
        assert metrics['start_time_s']==clock['shared']['end_time_s']
        audit = read(folder/role/'closed-loop-clock.json', metrics['audit_sha256'])
        assert audit['motor_delay_ticks']==1 and len(audit['controls'])==original.AUDIT_CONTROLS
        for row in audit['controls']:
            original.check_control(row, 1)
        with patch.object(verifier, 'standing_checks', command_first):
            outcomes[role], populations[role], first[role] = verifier.verify_branch(
                plan, folder/role, branch, prefix, common, initial, fork)
        for field in ('observed','actor_input','mode','raw','previous_target','actual_target'):
            np.testing.assert_array_equal(first[role][field], first[ROLES[0]][field], err_msg=field)
        np.testing.assert_array_equal(first[role]['motor'][0], first[ROLES[0]]['motor'][0])
    audit = verify_feedback(plan, folder, raw, first)
    groups = plan['seven_command']['groups']
    errors = {r:{item['world']:item['yaw_error'] for item in outcome['commands']['forward']['original_command_score']['episode_scores']}
              for r, outcome in outcomes.items()}
    candidate = ROLES[-1]
    pairs = {}
    for a,b in ((candidate, ROLES[0]), (candidate, ROLES[1]), (ROLES[1], ROLES[0])):
        assert errors[a].keys()==errors[b].keys()
        reduction = np.asarray([errors[b][i]-value for i,value in errors[a].items()])
        pairs[f'{a}-vs-{b}'] = dict(terminal=verifier.compare(populations[a], populations[b], groups),
            mean_paired_forward_yaw_reduction_rad_s=float(reduction.mean()), forward_scenes_improved=int((reduction>0).sum()))
    candidate_pairs = list(pairs.values())[:2]
    margin = plan['forward_right_feedback']['development_margin_rad_s']
    covers = audit[candidate]['input_changes'] and audit[candidate]['actual_right_changes']>audit[candidate]['other_actual_support_changes']
    forward_admitted = bool(covers and outcomes[candidate]['commands']['forward']['complete']>=122 and
        all(item['mean_paired_forward_yaw_reduction_rad_s']>=margin and
            item['terminal']['complete']['net_by_assigned_command']['forward']>0 for item in candidate_pairs))
    full_route_admitted = forward_admitted and outcomes[candidate]['passed_development_gate']
    output = REPORT/'analysis.json'
    assert not output.exists()
    write(output, dict(status='verified-forward-right-feedback', protocol_sha256=sha(PLAN), seed=plan['environment']['seed'],
        collection_sha256=node['collection_sha256'], matched_fork=fork['physical'], results=outcomes, pairs=pairs,
        feedback_readback=audit, forward_admitted=forward_admitted, full_route_admitted=full_route_admitted,
        transitions=raw['transitions'], peak_gpu_mib=max(x['used_mib'] for x in raw['gpu_samples']),
        learning_updates=0, reserved_seed_used=False, hardware_io=False))
    node.update(status='reviewed', result=rel(output), result_sha256=sha(output),
                forward_admitted=forward_admitted, full_route_admitted=full_route_admitted)
    info = dict(current_protocol_execution=STAGE+'-reviewed', current_evidence=rel(output))
    project['staged_training_request'].update(info, next_gate='Check matched support rotation and final route readiness.')
    project.update(info)
    write(PROJECT, project)
    print('FORWARD_RIGHT_FEEDBACK_SCORED', sha(output), forward_admitted, full_route_admitted,
          {role:(r['complete'],r['commands']['forward']['complete']) for role,r in outcomes.items()}, flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('freeze','sample','score'))
    action = cli.parse_args().action
    with ((Path.home()/'XGO-Duck/training.lock').open('a') as lock, torch.inference_mode(),
          patch.multiple(driver, KEY=KEY, STAGE=STAGE, PLAN=PLAN, REPORT=REPORT, ROLES=ROLES, collect=collect),
          patch.multiple(parent, config=window.base.configured, PLAN=PLAN),
          patch.object(comparison.feedback, 'components', driver.isolated_components)):
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        {'freeze':freeze, 'sample':driver.sample, 'score':score}[action]()
