"""Confirm the development-qualified low-friction route on the reserved seed."""

from argparse import ArgumentParser
from datetime import datetime
import fcntl
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import torch

import evaluate_nominal_low_friction_roll_load_pair as development
from selective_friction_guard import RESET_FIELDS, resolve_foot_geometry_ids


ROOT, PROJECT = development.ROOT, development.PROJECT
read, rel, sha, write = development.read, development.rel, development.sha, development.write
source = development.source
parent, driver, verifier = source.parent, source.driver, source.verifier
KEY = 'nominal_low_friction_roll_independent_route'
STAGE = KEY.replace('_', '-')
PLAN = ROOT / 'configs/experiments/nominal_low_friction_roll_independent_route.json'
REPORT = development.REPORT.with_name('independent-route')
ROLE = 'independent-low-friction'
LABELS = {'shared': '独立场景的跌倒与起身', ROLE: '低摩擦连续路线独立验收'}
SEED = 2246


def freeze():
    project = read(PROJECT)
    goals, task = project['goal_execution'], project['staged_training_request']
    node, candidate = goals[KEY], goals[development.KEY]
    assert parent.allowed(project, STAGE) and not task['simulation_running']
    assert node['status'] == 'preparing' and node['independent_seed'] == SEED
    assert not PLAN.exists() and not REPORT.exists() and not torch.cuda.is_initialized()
    assert candidate['status'] == 'reviewed' and candidate['passing_roles'] == [node['source_role']]
    result = ROOT / candidate['result']
    score = read(result, candidate['result_sha256'])
    assert score['results'][node['source_role']]['passed_development_gate'] and not score['reserved_seed_used']
    for directory in (ROOT / 'records/evaluations', ROOT / 'records/experiments'):
        assert not any(f'-s{SEED}-' in path.name or f'_s{SEED}_' in path.name for path in directory.iterdir())
    archived = ROOT / candidate['protocol']
    plan = read(archived, candidate['protocol_sha256'])
    d, env, route = plan['composition'], plan['environment'], plan['seven_command']
    controls, worlds = d['maximum_controls'], d['worlds']
    assert (env['seed'], controls, worlds, d['foot_friction'], d['voltage_v']) == (1257, 2125, 896, .8, 7.7)
    assert d['existing_low_friction_reserved_seed'] == SEED
    assert score['protocol_sha256'] == sha(archived)
    assert (d['roll_start_control'], d['command_entry_control']) == (600, 1125)
    assert route['minimum_overall'] == 852 and set(route['minimum_by_command'].values()) == {122}
    assert plan['roll_route']['minimum_roll_completion'] == 812
    assert 360 - plan['roll_route']['roll']['criteria']['completion_tolerance_deg'] == 330
    pose_counts = [d['requested_pose_counts'][pose] for pose in parent.POSES]
    codes = np.random.default_rng(SEED).permutation(np.repeat(range(4), pose_counts))
    groups = parent.balanced_groups(codes, route['commands'], SEED + 70000)
    assert groups != route['groups'] and all(len(group) == 128 for group in groups.values())
    assert sorted(i for group in groups.values() for i in group) == list(range(worlds))
    route['groups'] = groups
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S')
    run_id = f'duck-roll-independent-friction080-s{SEED}-{stamp}'
    env.update(seed=SEED, run_id=run_id, split=dict(pose_codes=codes.tolist(),
        groups={pose:np.flatnonzero(codes == i).tolist() for i, pose in enumerate(parent.POSES)}))
    d['seed'] = SEED
    for slot in development.SLOTS.values():
        del plan['models'][slot], plan['policy_home'][slot]
    for model in plan['models'].values():
        assert sha(ROOT / model['model']) == model['model_sha256']
        model['seed'] = SEED
    solve_budget = 5 * (source.START + 60) + source.arm_solves(controls)
    plan['standing_pair'].update(roles=[ROLE], archived_initial=rel(REPORT / 'zero/proof.json'))
    plan['friction_development']['startup_fields'] = rel(REPORT / 'zero/physical-fields.npz')
    plan['contact_load']['maximum_batched_substeps'] = solve_budget
    plan['solver_comparison']['maximum_solver_launches'] = solve_budget
    del plan['roll_actor_recovery']
    plan.update(stage=STAGE, record=f'records/evaluations/{run_id}', maximum_unique_controls=controls,
                maximum_control_transitions=worlds*controls, maximum_physics_substeps=controls*5,
                independent_confirmation=dict(seed=SEED, selected_development_role=node['source_role'],
                                               selection_result=rel(result), selection_result_sha256=sha(result)))
    plan['references'].update({rel(path):sha(path) for path in (archived, result, Path(__file__).resolve())})
    parent.base.shared.assert_sources(plan)
    observer = parent.preflight()
    REPORT.mkdir()
    write(PLAN, plan)
    proof = REPORT / 'preflight.json'
    write(proof, dict(seed=SEED, worlds=worlds, maximum_controls=controls, maximum_solver_launches=solve_budget,
                      source_score=rel(result), protocol_sha256=sha(PLAN), observer=observer, physical_substeps=0))
    node.update(status='zero-ready', protocol=rel(PLAN), protocol_sha256=sha(PLAN), run_id=run_id)
    task.update(current_protocol=rel(PLAN), current_protocol_frozen=True, current_evidence=rel(proof),
                current_protocol_execution=STAGE + '-frozen')
    project.update(current_evidence=rel(proof), current_protocol_execution=task['current_protocol_execution'])
    write(PROJECT, project)
    print('INDEPENDENT_LOW_FRICTION_ROUTE_FROZEN', run_id, sha(PLAN), flush=True)


def zero():
    original = parent.qualify

    def qualify(env, observations, plan, actors, folder):
        proof = original(env, observations, plan, actors, folder)
        expanded = {name:parent.cpu(getattr(env.sim.model, name)) for name in RESET_FIELDS}
        feet = resolve_foot_geometry_ids(env.sim.mj_model)
        coefficient = expanded['geom_friction'][:, feet, 0]
        np.testing.assert_array_equal(coefficient, np.full_like(coefficient, plan['composition']['foot_friction']))
        path = folder / 'physical-fields.npz'
        np.savez_compressed(path, **{'expanded_' + name: array for name, array in expanded.items()})
        assert env.common_step_counter == env._sim_step_counter == 0
        write(folder / 'friction.json', dict(seed=SEED, foot_friction=.8, readback_entries=int(coefficient.size),
                                            hash=sha(path), physical_substeps=0))
        return proof

    with patch.object(parent, 'qualify', qualify):
        parent.zero()


def collect(env, plan, actors, folder, observer, watch, ledger):
    ledger['reserved_seed_used'] = True
    source.collect(env, plan, actors, folder, observer, watch, ledger)


def sample():
    _, plan = driver.checked('sample-ready')
    fields = ROOT / plan['friction_development']['startup_fields']
    receipt = read(fields.with_name('friction.json'))
    assert receipt['hash'] == sha(fields) and receipt['readback_entries'] == 2*plan['composition']['worlds']
    assert receipt['seed'] == plan['environment']['seed'] == SEED
    driver.sample()


def score():
    project, plan = driver.checked('score-pending')
    node, task = project['goal_execution'][KEY], project['staged_training_request']
    folder = ROOT / plan['record']
    raw = read(folder / 'collection.json', node['collection_sha256'])
    assert raw['reserved_seed_used'] and not raw['learning_updates'] and not raw['hardware_io']
    assert raw['status'] == 'collected' and raw['actor_weights_unchanged'] and raw['resets'] == 1
    assert raw['actual_slide_friction'] == .8 and sha(folder / 'protocol.json') == sha(PLAN)
    assert sha(folder / 'zero/proof.json') == raw['process_local_zero_sha256']
    branch = raw['branches'][ROLE]
    assert raw['controls'] == branch['controls'] and raw['prefix']['controls'] == source.START
    assert raw['physics_substeps'] == 5*raw['controls'] and raw['transitions'] == raw['controls']*896
    assert raw['solver_launches'] == 5*(source.START + 60) + source.arm_solves(raw['controls'])
    fork = read(folder / 'fork.json', raw['fork_sha256'])
    assert fork['physical']['counters'] == [source.START, 5*source.START]
    audit = read(folder / ROLE / 'closed-loop-clock.json', raw['solver_roles'][ROLE]['audit_sha256'])
    for event in audit['controls']:
        source.original.check_control(event, 4)
    initial_file = folder / 'initial.npz'
    assert sha(initial_file) == raw['initial_sha256'] and sha(folder / 'release-poses.npz') == raw['release_sha256']
    with np.load(initial_file, allow_pickle=False) as stored:
        initial = dict(stored)
    common = dict(raw['prefix'], qpos_joint_addresses=raw['qpos_joint_addresses'], camera_command=raw['camera_command'])
    prefix = source.comparison.read_trace(folder / 'shared', common['chunks'], 1, source.START,
                                          source.comparison.EVIDENCE_FIELDS, sha)
    with patch.object(verifier, 'standing_checks', source.entry_boundary):
        outcome, _, _ = verifier.verify_branch(plan, folder / ROLE, branch, prefix, common, initial, fork)
    if branch['controls'] == plan['composition']['maximum_controls']:
        actual = raw['forward_input_readback'][ROLE]
        assert len(actual) == 2 and all(row['value'] == float(source.forward.modeled_x(
            plan['forward_input_route'], row['control'])) for row in actual)
    path = REPORT / 'analysis.json'
    assert not path.exists()
    write(path, dict(status='verified-independent-low-friction-route', protocol=rel(PLAN), protocol_sha256=sha(PLAN),
                     collection=rel(folder / 'collection.json'), collection_sha256=node['collection_sha256'],
                     seed=SEED, worlds=896, foot_friction=.8, controls=raw['controls'], transitions=raw['transitions'],
                     solver_launches=raw['solver_launches'], peak_gpu_mib=max(x['used_mib'] for x in raw['gpu_samples']),
                     verified_fork=fork['physical'], result=outcome, passed=outcome['passed_development_gate'],
                     learning_updates=0, hardware_io=False, reserved_seed_consumed=True))
    node.update(status='reviewed', reserved_seed_consumed=True, passed=outcome['passed_development_gate'],
                result=rel(path), result_sha256=sha(path))
    task.update(current_evidence=rel(path), current_protocol_execution=STAGE + '-reviewed',
                next_gate=('Verify and index the selected models, restore points and complete simulation media.'
                           if node['passed'] else 'Analyze the recorded independent route gate and preserve the holdout.'))
    project.update(current_evidence=rel(path), current_protocol_execution=task['current_protocol_execution'])
    write(PROJECT, project)
    print('INDEPENDENT_LOW_FRICTION_ROUTE_SCORED', sha(path), node['passed'], outcome['complete'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'zero', 'sample', 'score'))
    action = parser.parse_args().action
    with ((Path.home() / 'XGO-Duck/training.lock').open('a') as lock, torch.inference_mode(),
          patch.multiple(source, ROLES=(ROLE,), LABELS=LABELS, CANDIDATE=None),
          patch.multiple(parent, KEY=KEY, STAGE=STAGE, PLAN=PLAN, REPORT=REPORT, config=source.window.base.configured,
                         RecordedObserver=source.forward.RetryObserver),
          patch.multiple(driver, KEY=KEY, STAGE=STAGE, PLAN=PLAN, REPORT=REPORT, ROLES=(ROLE,), collect=collect),
          patch.object(source.comparison.feedback, 'components', driver.isolated_components)):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {'freeze': freeze, 'zero': zero, 'sample': sample, 'score': score}[action]()
