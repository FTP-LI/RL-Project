"""Compare two learned roll actors and repeat the official actor from one real entry."""

from argparse import ArgumentParser
from datetime import datetime
import fcntl
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import torch

import run_nominal_low_friction_roll_load_pair as training
import run_nominal_low_friction_roll_support_recovery as source


ROOT, PROJECT, read, rel, sha, write = source.ROOT, source.PROJECT, source.read, source.rel, source.sha, source.write
KEY = 'nominal_low_friction_roll_load_route'
STAGE = KEY.replace('_', '-')
PLAN = ROOT / 'configs/experiments/nominal_low_friction_roll_load_route.json'
REPORT = training.preflight.REPORT / 'continuous-route'
REFERENCES = source.REFERENCES
ARCHIVED_SLOT = source.SLOT
LEARNED_ORIGINAL, LEARNED_LOAD = 'trained-original-reward', 'trained-solved-load-reward'
ROLES = (*REFERENCES, LEARNED_ORIGINAL, LEARNED_LOAD)
LABELS = dict(zip(('shared', *ROLES), ('共同跌倒、起身及站立', '原厂滚翻第一遍', '原厂滚翻第二遍',
                                      '原奖励训练滚翻', '承重转角奖励训练滚翻'), strict=True))
SLOTS = {LEARNED_ORIGINAL: 'trained-original-roll', LEARNED_LOAD: 'trained-solved-load-roll'}


def freeze():
    project = read(PROJECT)
    goals, task = project['goal_execution'], project['staged_training_request']
    state, learned = goals[KEY], goals[training.KEY]
    assert source.parent.allowed(project, STAGE) and state['status'] == 'preparing' and not task['simulation_running']
    assert learned['status'] == 'action-evaluation-ready' and not PLAN.exists() and not REPORT.exists()
    original = goals['nominal_low_friction_roll_support_recovery']
    archived_protocol = ROOT / original['protocol']
    plan = read(archived_protocol, original['protocol_sha256'])
    d = plan['composition']
    start, entry, end = d['roll_start_control'], d['command_entry_control'], d['maximum_controls']
    assert (start, entry, end) == (600, 1125, 2125)
    assert (d['foot_friction'], plan['environment']['seed'], d['existing_low_friction_reserved_seed']) == (.8, 1257, 2246)
    assert 360 - plan['roll_route']['roll']['criteria']['completion_tolerance_deg'] == 330
    assert plan['roll_route']['minimum_roll_completion'] == 812
    assert plan['seven_command']['minimum_overall'] == 852 and set(plan['seven_command']['minimum_by_command'].values()) == {122}
    inputs = plan['forward_input_route']
    assert (inputs['external_command_m_s'], inputs['internal_input_m_s']) == (.15, .115)
    assert (inputs['delay_controls'], inputs['ramp_controls']) == (200, 15)
    assert ARCHIVED_SLOT in plan['models']
    del plan['models'][ARCHIVED_SLOT], plan['policy_home'][ARCHIVED_SLOT]
    result_path = ROOT / learned['training_results']
    results = read(result_path, learned['training_results_sha256'])['results']
    files = [archived_protocol, result_path, Path(__file__).resolve(), Path(source.__file__).resolve(),
             ROOT / learned['protocol'], Path(source.verifier.__file__).resolve()]
    for role, rn in zip((LEARNED_ORIGINAL, LEARNED_LOAD), training.ROLES, strict=True):
        receipt = results[rn]
        policy = ROOT / receipt['model']
        checkpoint = ROOT / receipt['checkpoint']
        assert receipt['export']['metadata_preserved'] and receipt['updates'] == 30 and receipt['actor_updates'] == 15
        assert sha(policy) == receipt['model_sha256'] and sha(checkpoint) == receipt['checkpoint_sha256']
        slot = SLOTS[role]
        plan['models'][slot] = dict(model=receipt['model'], model_sha256=receipt['model_sha256'], seed=1257)
        plan['policy_home'][slot] = plan['policy_home']['official-forward-roll']
        files.extend((policy, checkpoint))
    control_budget = start + len(ROLES) * (end - start)
    solve_budget = 5 * (start + 60) + len(ROLES) * source.arm_solves(end)
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S')
    run_id = f'duck-roll-reward-pair-route-friction080-s1257-{stamp}'
    plan['environment']['run_id'] = run_id
    plan['standing_pair'].update(roles=list(ROLES), common_snapshot_control=start)
    plan['roll_actor_recovery'].update(candidate_role=LEARNED_LOAD, candidate_model_slot=SLOTS[LEARNED_LOAD],
                                      model_slots=SLOTS)
    plan['solver_comparison'].update(maximum_solver_launches=solve_budget)
    plan['contact_load'].update(maximum_batched_substeps=solve_budget)
    plan['references'].update({rel(path): sha(path) for path in files})
    plan.update(stage=STAGE, record=f'records/evaluations/{run_id}', maximum_unique_controls=control_budget,
                maximum_control_transitions=control_budget*d['worlds'], maximum_physics_substeps=5*control_budget)
    source.parent.base.shared.assert_sources(plan)
    observer = source.parent.preflight()
    REPORT.mkdir()
    write(PLAN, plan)
    ticket = REPORT / 'preflight.json'
    write(ticket, dict(protocol_sha256=sha(PLAN), observer=observer, physical_substeps=0,
                       common_roll_control=start, maximum_batched_controls=control_budget,
                       maximum_solver_launches=solve_budget, training_results_sha256=sha(result_path),
                       learning_updates=0, hardware_io=False, reserved_seed_used=False))
    state.update(status='sample-ready', protocol=rel(PLAN), protocol_sha256=sha(PLAN),
                 preflight=rel(ticket), run_id=run_id)
    task.update(current_protocol=rel(PLAN), current_protocol_frozen=True,
                current_protocol_execution=STAGE+'-frozen', current_evidence=rel(ticket))
    project.update(current_protocol_execution=task['current_protocol_execution'], current_evidence=rel(ticket))
    write(PROJECT, project)
    print('LEARNED_ROLL_ROUTE_COMPARISON_FROZEN', run_id, sha(PLAN), control_budget, solve_budget, flush=True)


def collect(env, plan, actors, folder, observer, watch, ledger):
    fork = source.window.recorder.StandingFork
    roles = iter(ROLES)
    fixed_or_dispatch = actors['official-forward-roll']
    activations = {}

    class AssignRollPolicy(fork):
        def restore(self):
            result = super().restore()
            role = next(roles)
            # The shared collector already dispatches the load-reward actor
            # from the official model slot. Assign the additional learned
            # original-reward branch after the same fork restore.
            actor = actors[SLOTS[role]] if role == LEARNED_ORIGINAL else fixed_or_dispatch
            self.control.roll.networks['roll'] = actor
            slot = SLOTS.get(role, 'official-forward-roll')
            activations[role] = plan['models'][slot]['model_sha256']
            return result

    with patch.object(source.window.recorder, 'StandingFork', AssignRollPolicy):
        source.collect(env, plan, actors, folder, observer, watch, ledger)
    assert tuple(activations) == ROLES
    ledger['roll_model_hashes'] = activations


def score():
    project, plan = source.driver.checked('score-pending')
    node = project['goal_execution'][KEY]
    raw = read(ROOT / node['collection'], node['collection_sha256'])
    assert raw['roll_model_hashes'] == {r: plan['models'][SLOTS.get(r, 'official-forward-roll')]['model_sha256'] for r in ROLES}
    original_verify = source.verifier.verify_branch
    populations = {}

    def use_correct_model(spec, folder, *args):
        if folder.name == LEARNED_ORIGINAL:
            spec = dict(spec, models=dict(spec['models'], **{'official-forward-roll': plan['models'][SLOTS[LEARNED_ORIGINAL]]}))
        result, population, first = original_verify(spec, folder, *args)
        populations[folder.name] = population
        return result, population, first

    with patch.object(source.verifier, 'verify_branch', use_correct_model):
        source.score()
    project = read(PROJECT)
    state, task = project['goal_execution'][KEY], project['staged_training_request']
    receipt = read(ROOT / state['result'], state['result_sha256'])
    detail = REPORT / 'training-reward-comparison.json'
    groups = plan['seven_command']['groups']
    effect = source.verifier.compare(populations[LEARNED_LOAD], populations[LEARNED_ORIGINAL], groups)
    write(detail, dict(status='verified-learned-reward-route-comparison', protocol_sha256=sha(PLAN),
                       source_score=state['result'], source_score_sha256=state['result_sha256'],
                       comparisons=effect, model_hashes=raw['roll_model_hashes'], passing_roles=receipt['passing_roles'],
                       development_seed=1257, confirmation_seed_reserved=2246, learning_updates=0, hardware_io=False))
    state.update(paired_learning_comparison=rel(detail), paired_learning_comparison_sha256=sha(detail))
    task.update(current_evidence=rel(detail), next_gate=('Confirm the eligible policy with the reserved seed.'
        if receipt['passing_roles'] else 'Analyze the per-action stationarity, roll support and admissible command counts.'))
    project.update(current_evidence=rel(detail))
    write(PROJECT, project)
    print('LEARNED_ROLL_ORIGINAL_GATE_SCORE', sha(detail), receipt['passing_roles'], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'sample', 'score'))
    action = parser.parse_args().action
    with ((Path.home() / 'XGO-Duck/training.lock').open('a') as lock, torch.inference_mode(),
          patch.multiple(source, KEY=KEY, STAGE=STAGE, PLAN=PLAN, REPORT=REPORT, ROLES=ROLES,
                         LABELS=LABELS, CANDIDATE=LEARNED_LOAD, SLOT=SLOTS[LEARNED_LOAD]),
          patch.multiple(source.driver, KEY=KEY, STAGE=STAGE, PLAN=PLAN, REPORT=REPORT, ROLES=ROLES, collect=collect),
          patch.multiple(source.parent, config=source.window.base.configured, PLAN=PLAN, RecordedObserver=source.forward.RetryObserver),
          patch.object(source.comparison.feedback, 'components', source.driver.isolated_components)):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {'freeze': freeze, 'sample': source.driver.sample, 'score': score}[action]()
