"""Train and verify the matched original and solved-load roll PPO arms."""

from argparse import ArgumentParser
from contextlib import contextmanager
from datetime import datetime
import fcntl
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch
from zoneinfo import ZoneInfo

from roll_solved_load_progress import SolvedRollProgress
import run_nominal_low_friction_roll_native_load as preflight
import run_roll_post_getup_training as paired
import verify_roll_post_getup_training as verify


ROOT, PROJECT, read, rel, sha, write = paired.ROOT, paired.PROJECT, paired.read, paired.rel, paired.sha, paired.write
learner = paired.learner
KEY = 'nominal_low_friction_roll_load_pair'
STAGE = KEY.replace('_', '-')
PLAN = ROOT / 'configs/experiments/nominal_low_friction_roll_load_pair.json'
REPORT = preflight.REPORT / 'paired-learning'
ROLES = preflight.ROLES
ARCHIVED_ROLE = paired.ROLES[1]
original_configured = paired.configured
original_collect = paired.collect


@contextmanager
def configured(plan, role):
    # Both arms start from the same archive, friction draw and RNG. The new
    # progress term is selected after the common reset has been verified.
    with patch.object(paired, 'ROLES', ('standing', ARCHIVED_ROLE)):
        with original_configured(plan, ARCHIVED_ROLE):
            yield


def collect(plan, arm, record, observer, reset_source):
    initial_setup = learner.initial_setup
    original_step = learner.RslRlVecEnvWrapper.step
    enabled = arm['reward_role'] == ROLES[1]
    clock = None

    def setup(raw, wrapped, runner, parent, session, metadata, actual, destination):
        proof = initial_setup(raw, wrapped, runner, parent, session, metadata, actual, destination)
        original_update = runner.alg.update

        def guarded_update():
            assert clock is not None
            clock.check()
            return original_update()

        runner.alg.update = guarded_update
        return proof

    def step(wrapped, actions):
        nonlocal clock
        # The base learner blocks all physics methods during initialization.
        # Attach only when those original methods are available for sampling.
        if clock is None:
            raw = wrapped.unwrapped
            assert raw.common_step_counter == raw._sim_step_counter == 0
            clock = SolvedRollProgress(raw, plan['load_fraction'], enabled=enabled)
            write(record / 'reward-configuration.json', dict(term=clock.name, enabled=enabled,
                weight=clock.term.weight, rate_cap=clock.term.params['max_paid_rate'], force_threshold_n=clock.force_threshold,
                native_physics_dt=raw.physics_dt, control_dt=raw.step_dt, source_bank_sha256=sha(ROOT / plan['curriculum']['bank'])))
        return original_step(wrapped, actions)

    with patch.object(learner, 'initial_setup', setup), patch.object(learner.RslRlVecEnvWrapper, 'step', step):
        return original_collect(plan, arm, record, observer, reset_source)


def freeze():
    project = read(PROJECT)
    goals, task = project['goal_execution'], project['staged_training_request']
    state, gate = goals[KEY], goals[preflight.KEY]
    assert paired.user_allows(project) and task['current_stage'] == STAGE and state['status'] == 'preparing'
    assert not (task['learning_running'] or task['simulation_running'] or PLAN.exists() or REPORT.exists())
    assert gate['status'] == 'reviewed' and gate['eligible_for_equal_budget_ppo']
    receipt = read(ROOT / gate['result'], gate['result_sha256'])
    actual = read(preflight.PLAN, gate['protocol_sha256'])
    assert receipt['status'] == 'verified-fixed-actor-reward-preflight' and receipt['learning_updates'] == 0
    assert actual['independent_seed_reserved'] == 2246 and not receipt['reserved_seed_used']
    archive = ROOT / actual['startup']
    base = read(ROOT / 'configs/experiments/roll_post_getup_start_training.json')
    checks = dict(base['training_checks'], clip_start_controls=[0, 350])
    assert sha(ROOT / checks['drift_trace']) == checks['drift_trace_sha256']
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S')
    arms = {role: dict(arm, reward_role=role, run_id=f'duck-roll-ppo-{role}-e4608-s1261-{stamp}')
            for role, arm in actual['arms'].items()}
    for arm in arms.values():
        assert arm['updates'] == 30 and arm['transitions'] == 3317760 and arm['environments'] == 4608
    files = (preflight.PLAN, ROOT / gate['result'], archive, Path(__file__).resolve(),
             Path(paired.__file__).resolve(), Path(verify.__file__).resolve(),
             ROOT / checks['drift_trace'], ROOT / 'scripts/training/roll_friction_paired.py',
             ROOT / 'scripts/training/native_ppo_observation.py', ROOT / 'scripts/training/native_ppo_viewer_bounded.py')
    plan = dict(scope='formal-paired-training', stage=STAGE, recipe=actual['recipe'], arms=arms,
                training_checks=checks, curriculum=actual['curriculum'], load_fraction=actual['load_fraction'],
                development_seed=1257, independent_seed_reserved=2246, hardware_io=False,
                source_sha256=dict(actual['source_sha256'], **{rel(path): sha(path) for path in files}),
                installed_sha256=actual['installed_sha256'])
    REPORT.mkdir()
    for role in ROLES:
        reset = REPORT / role / 'zero'
        reset.mkdir(parents=True)
        copyfile(archive, reset / 'startup-inputs.npz')
        assert sha(reset / 'startup-inputs.npz') == sha(archive)
    reset = REPORT / 'matched-startup.json'
    write(reset, dict(status='reused-matched-cuda-bank-startup', preflight=gate['result'], preflight_sha256=gate['result_sha256'],
                      original_startup=rel(archive), startup_sha256_by_role={role: sha(archive) for role in ROLES},
                      learning_updates=0, new_physical_steps=0))
    write(PLAN, plan)
    state.update(status='training-ready', protocol=rel(PLAN), protocol_sha256=sha(PLAN), report=rel(REPORT),
                 matched_zero=rel(reset), matched_zero_sha256=sha(reset))
    task.update(current_protocol=rel(PLAN), current_protocol_frozen=True, current_evidence=rel(reset),
                current_protocol_execution=STAGE + '-frozen')
    project.update(current_protocol_execution=task['current_protocol_execution'], current_evidence=rel(reset))
    write(PROJECT, project)
    print('NATIVE_LOAD_FORMAL_PAIR_FROZEN', sha(PLAN), flush=True)


def verify_pair():
    with patch.multiple(verify, PLAN=PLAN, REPORT=REPORT, ROLES=ROLES):
        verify.main()
    project = read(PROJECT)
    task, state = project['staged_training_request'], project['goal_execution'][KEY]
    assert state['status'] == 'action-evaluation-ready'
    report = read(ROOT / state['training_results'], state['training_results_sha256'])
    for role, arm in report['results'].items():
        phase = ROOT / 'records/experiments' / arm['run_id'] / 'reward-configuration.json'
        assert read(phase)['enabled'] == (role == ROLES[1])
    task.update(current_protocol_execution=STAGE + '-training-verified', current_evidence=state['training_results'])
    project.update(current_protocol_execution=task['current_protocol_execution'], current_evidence=state['training_results'])
    write(PROJECT, project)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', *ROLES, 'verify'))
    args = parser.parse_args()
    with ((Path.home() / 'XGO-Duck/training.lock').open('a') as lock,
          patch.multiple(paired, KEY=KEY, STAGE=STAGE, PLAN=PLAN, REPORT=REPORT, ROLES=ROLES,
                         configured=configured, collect=collect)):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == 'freeze':
            freeze()
        elif args.action == 'verify':
            verify_pair()
        else:
            paired.train(args.action)
