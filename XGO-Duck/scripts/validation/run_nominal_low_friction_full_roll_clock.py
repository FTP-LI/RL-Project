"""Evaluate a full 1 ms roll at friction 0.8 from a matched start."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime
import fcntl
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import torch

import run_nominal_low_friction_roll_window as window


ROOT, PROJECT = window.ROOT, window.PROJECT
read, rel, sha, write = window.read, window.rel, window.sha, window.write
driver, parent, comparison = window.driver, window.parent, window.comparison
verifier, original = window.verifier, window.original
KEY = 'nominal_low_friction_full_roll_clock'
STAGE = KEY.replace('_', '-')
PLAN = ROOT/'configs/experiments'/f'{KEY}.json'
REPORT = window.REPORT.with_name('low-friction-full-roll-clock')
ROLES = ('early-1ms-first', 'early-1ms-repeat', 'full-roll-1ms')
LABELS = dict(zip(('shared', *ROLES), ('共同跌倒、释放与站稳', '首1.2秒1ms参照一',
              '首1.2秒1ms参照二', '整段1ms滚翻候选'), strict=True))
MOTOR_TICKS = window.MOTOR_TICKS
RELEASE_START, RELEASE_END = 100, 160
ROLL_START, EARLY_END, ROLL_END = 600, 660, 1050


def roll_factor(control, role, start, switch, end):
    if not start <= control < end:
        return 1
    return 4 if control < switch or role == ROLES[-1] else 2


def branch_launches(controls, role):
    return MOTOR_TICKS*sum(roll_factor(k, role, ROLL_START, EARLY_END, ROLL_END)
                           for k in range(ROLL_START, controls))


PREFIX_LAUNCHES = MOTOR_TICKS*(ROLL_START + RELEASE_END - RELEASE_START)


class Clock(window.WindowClock):
    def __init__(self, env, folder, plan):
        super().__init__(env, folder, plan)
        self.rows['shared']['release_transitions'] = []

    def control_step(self, action):
        k = self.env.common_step_counter
        if self.role == 'shared' and k in (RELEASE_START, RELEASE_END):
            previous = self.factor
            self.select(2 if k == RELEASE_START else 1)
            self.rows['shared']['release_transitions'].append(dict(
                control=k, prior_factor=previous, new_factor=self.factor,
                engine_clock_s=float(self.sim.data.time[0].item())))
        return super().control_step(action)


def freeze():
    project = read(PROJECT)
    goal, task = project['goal_execution'], project['staged_training_request']
    assert parent.allowed(project, 'getup-first-bilateral-load-transfer') and not task['simulation_running']
    assert KEY not in goal and not PLAN.exists() and not REPORT.exists() and not torch.cuda.is_initialized()
    roll = goal[window.KEY]
    support = goal['nominal_low_friction_right_support_trial']
    plan = read(ROOT/roll['protocol'], roll['protocol_sha256'])
    prior = read(ROOT/support['protocol'], support['protocol_sha256'])
    earlier_roll = read(ROOT/roll['result'], roll['result_sha256'])
    earlier_support = read(ROOT/support['result'], support['result_sha256'])
    assert not earlier_roll['reserved_seed_used'] and not earlier_support['reserved_seed_used']
    assert [earlier_support['roles'][r]['roll_entry'] for r in ('original-first', 'original-repeat')]==[884, 884]
    assert earlier_roll['results']['early-1ms-candidate']['roll_complete']==870
    d, seven, clock = plan['composition'], plan['seven_command'], plan['solver_comparison']
    assert (d['release_control'], d['roll_start_control'], d['roll_deadline_control'])==(RELEASE_START, ROLL_START, ROLL_END)
    assert clock['candidate_early_solver_interval']==[ROLL_START, EARLY_END]
    assert (plan['environment']['seed'], d['existing_low_friction_reserved_seed'], d['worlds'])==(1257, 2246, 896)
    assert (d['physics_period_s'], d['control_period_s'], d['foot_friction'])==(.004, .02, .8)
    assert plan['standing_pair']['archived_initial']==prior['standing_pair']['archived_initial']
    assert (d['command_entry_control'], d['maximum_controls'])==(1125, 2125)
    assert plan['roll_route']['minimum_roll_completion']==812 and seven['minimum_overall']==852
    assert len(seven['groups'])==7 and all(len(ids)==128 and seven['minimum_by_command'][k]==122
                                          for k, ids in seven['groups'].items())

    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S')
    run = f'duck-full-roll-clock-friction080-s1257-{stamp}'
    controls = ROLL_START+len(ROLES)*(d['maximum_controls']-ROLL_START)
    launches = PREFIX_LAUNCHES+sum(branch_launches(d['maximum_controls'], r) for r in ROLES)
    plan['environment']['run_id'] = run
    plan['standing_pair'].update(roles=list(ROLES))
    clock.update(roles=list(ROLES), maximum_solver_launches=launches,
                 solver_seconds_by_role={r: .001 if r==ROLES[-1] else .002 for r in ROLES})
    plan['roll_window'].update(promotion='Promote both passing early-only repeats, otherwise promote a '
        'full-roll 1 ms arm that passes the original complete-route gates. Keep the independent seed '
        'untouched until this decision. The sole branch variable is solver timing after the first 1.2 s of roll.')
    plan.update(stage=STAGE, record=f'records/evaluations/{run}', maximum_unique_controls=controls,
                maximum_physics_substeps=MOTOR_TICKS*controls, maximum_control_transitions=controls*d['worlds'],
                shared_release_clock=dict(start=RELEASE_START, end=RELEASE_END, solver_s=.002,
                                          solver_launches=PREFIX_LAUNCHES))
    for source in (roll, support):
        for field in ('protocol', 'result'):
            plan['references'][source[field]] = source[field+'_sha256']
    for path in (Path(__file__), Path(window.__file__)):
        plan['references'][rel(path.resolve())] = sha(path)
    parent.base.shared.assert_sources(plan)
    observer = parent.preflight()
    REPORT.mkdir()
    write(PLAN, plan)
    receipt = REPORT/'preflight.json'
    write(receipt, dict(protocol_sha256=sha(PLAN), observer=observer, physical_substeps=0,
        matched_entry_control=ROLL_START, worlds=d['worlds'], maximum_batched_controls=controls,
        maximum_solver_launches=launches, maximum_scene_transitions=controls*d['worlds'], learning_updates=0))
    goal[KEY] = dict(status='sample-ready', protocol=rel(PLAN), protocol_sha256=sha(PLAN), run_id=run,
                     preflight=rel(receipt), hardware_io=False)
    goal['full_motion_training_plan'].update(status='low-friction-development', active_stage=KEY)
    info = dict(current_protocol_execution=STAGE+'-frozen', current_evidence=rel(receipt))
    task.update(info, current_stage=STAGE, current_protocol=rel(PLAN), current_protocol_frozen=True,
                next_gate='Score the three matched conditions with the original continuous-route gates.')
    project.update(info)
    write(PROJECT, project)
    print('FULL_ROLL_CLOCK_FROZEN', sha(PLAN), run, controls, launches, flush=True)


def verify_clock(folder, raw, plan):
    clocks = raw['solver_roles']
    shared = clocks['shared']
    assert shared['motor_ticks']==MOTOR_TICKS*ROLL_START and shared['solver_launches']==PREFIX_LAUNCHES
    events = shared['release_transitions']
    assert [(x['control'], x['prior_factor'], x['new_factor']) for x in events]==[(100, 1, 2), (160, 2, 1)]
    np.testing.assert_allclose([x['engine_clock_s'] for x in events], [2., 3.2], rtol=0, atol=.002)
    assert raw['solver_launches']==sum(x['solver_launches'] for x in clocks.values())
    assert raw['solver_launches']<=plan['solver_comparison']['maximum_solver_launches']
    for role in ROLES:
        clock, controls = clocks[role], raw['branches'][role]['controls']
        assert clock['start_time_s']==shared['end_time_s'] and clock['motor_ticks']==MOTOR_TICKS*(controls-ROLL_START)
        assert clock['solver_launches']==branch_launches(controls, role) and clock['early_window_wall_s']>0
        audit = read(folder/role/'closed-loop-clock.json', clock['audit_sha256'])
        assert audit['role']==role and audit['worlds']==plan['composition']['worlds']
        assert audit['motor_delay_ticks']==1 and audit['checked_every_world_clock']
        assert audit['unchanged_motor_input_between_solver_launches'] and audit['controls']==clock['controls']
        assert [row['control'] for row in audit['controls']]==list(range(ROLL_START, ROLL_START+original.AUDIT_CONTROLS))
        for row in audit['controls']:
            original.check_control(row, 4)
        points = (ROLL_START, ROLL_END) if role==ROLES[-1] else (ROLL_START, EARLY_END, ROLL_END)
        assert [event['control'] for event in clock['transitions']]==[k for k in points if k<controls]
        for event in clock['transitions']:
            k = event['control']
            assert event['prior_factor']==roll_factor(k-1, role, ROLL_START, EARLY_END, ROLL_END)
            assert event['new_factor']==roll_factor(k, role, ROLL_START, EARLY_END, ROLL_END)


def score():
    project, plan = driver.checked('score-pending')
    goal, task = project['goal_execution'], project['staged_training_request']
    node, folder = goal[KEY], ROOT/plan['record']
    raw = read(folder/'collection.json', node['collection_sha256'])
    assert raw['status']=='collected' and raw['resets']==1 and raw['actor_weights_unchanged']
    assert raw['actual_slide_friction']==.8 and not (raw['hardware_io'] or raw['learning_updates'] or raw['reserved_seed_used'])
    assert sha(folder/'protocol.json')==sha(PLAN) and sha(folder/'zero/proof.json')==raw['process_local_zero_sha256']
    assert raw['prefix']['controls']==ROLL_START and tuple(raw['branches'])==ROLES
    assert raw['controls']==ROLL_START+sum(row['controls']-ROLL_START for row in raw['branches'].values())
    assert raw['physics_substeps']==MOTOR_TICKS*raw['controls']
    verify_clock(folder, raw, plan)
    fork = read(folder/'fork.json', raw['fork_sha256'])
    assert fork['physical']['counters']==[ROLL_START, MOTOR_TICKS*ROLL_START]
    assert fork['physical']['fields']==len(fork['fields']) and fork['fields']==sorted(fork['field_signatures'])
    assert sha(folder/'initial.npz')==raw['initial_sha256'] and sha(folder/'release-poses.npz')==raw['release_sha256']
    with np.load(folder/'initial.npz', allow_pickle=False) as stored:
        initial = dict(stored)
    common = dict(raw['prefix'], qpos_joint_addresses=raw['qpos_joint_addresses'], camera_command=raw['camera_command'])
    prefix = comparison.read_trace(folder/'shared', common['chunks'], 1, ROLL_START, comparison.EVIDENCE_FIELDS, sha)
    outcomes, populations, entries = {}, {}, {}
    groups = plan['seven_command']['groups']
    for role, branch in raw['branches'].items():
        with patch.object(verifier, 'standing_checks', comparison.branch_first):
            outcome, populations[role], entries[role] = verifier.verify_branch(
                plan, folder/role, branch, prefix, common, initial, fork)
        stitched = [dict(part, file=f'{name}/{part["file"]}') for name, segment in (
            ('shared', raw['prefix']), (role, branch)) for part in segment['chunks']]
        _, entered, passed, reasons, peak, _ = window.replay(plan, folder, dict(chunks=stitched))
        np.testing.assert_array_equal(passed, populations[role]['roll'])
        np.testing.assert_array_equal(entered, entries[role]['mode']==comparison.ROLLING)
        outcome.update(roll_entry=int(entered.sum()), roll_reasons=dict(Counter(reasons)),
            by_command_before_roll={k: int(entered[indices].sum()) for k, indices in groups.items()},
            archived_roll_losses=[dict(scene=k, reason=reasons[k], supported_deg=float(peak[1, k]))
                                   for k in plan['roll_window']['archived_support_loss_worlds']])
        outcomes[role] = outcome
    for role in ROLES[1:]:
        for field in ('observed', 'actor_input', 'mode', 'raw', 'previous_target', 'actual_target'):
            np.testing.assert_array_equal(entries[role][field], entries[ROLES[0]][field], err_msg=field)
        np.testing.assert_array_equal(entries[role]['motor'][0], entries[ROLES[0]]['motor'][0])
    results = [outcomes[r]['passed_development_gate'] for r in ROLES]
    preferred = ROLES[0] if all(results[:2]) else ROLES[-1] if results[-1] else None
    output = REPORT/'analysis.json'
    assert not output.exists()
    write(output, dict(status='verified-full-roll-clock', seed=plan['environment']['seed'],
        protocol_sha256=sha(PLAN), collection_sha256=node['collection_sha256'], verified_fork=fork['physical'],
        development_gate=bool(preferred), preferred_for_independent_check=preferred, results=outcomes,
        candidate_paired={r: verifier.compare(populations[ROLES[-1]], populations[r], groups) for r in ROLES[:2]},
        reference_drift=verifier.compare(populations[ROLES[1]], populations[ROLES[0]], groups),
        actual_clock=raw['solver_roles'], transitions=raw['transitions'], solver_launches=raw['solver_launches'],
        peak_gpu_mib=max(x['used_mib'] for x in raw['gpu_samples']), learning_updates=0,
        hardware_io=False, reserved_seed_used=False))
    node.update(status='reviewed', result=rel(output), result_sha256=sha(output), preferred=preferred)
    info = dict(current_protocol_execution=STAGE+'-reviewed', current_evidence=rel(output))
    task.update(info, next_gate='Freeze the independent full-route check.' if preferred else
                'Verify the remaining first-loss phase against the paired traces before freezing new learning.')
    project.update(info)
    write(PROJECT, project)
    print('FULL_ROLL_CLOCK_SCORED', sha(output), preferred,
          {role: (r['roll_entry'], r['roll_complete'], r['command_admission'], r['complete'])
           for role, r in outcomes.items()}, flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('freeze', 'sample', 'score'))
    action = cli.parse_args().action
    with ((Path.home()/'XGO-Duck/training.lock').open('a') as lock, torch.inference_mode(),
          patch.multiple(driver, KEY=KEY, STAGE=STAGE, PLAN=PLAN, REPORT=REPORT, ROLES=ROLES, collect=window.collect),
          patch.multiple(parent, config=window.base.configured, PLAN=PLAN),
          patch.multiple(window, WindowClock=Clock, ROLES=ROLES, LABELS=LABELS, factor_at=roll_factor),
          patch.object(comparison.feedback, 'components', driver.isolated_components)):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {'freeze': freeze, 'sample': driver.sample, 'score': score}[action]()
