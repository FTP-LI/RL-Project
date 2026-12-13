"""Freeze and measure the original and solved-load rewards with the actor fixed."""

from argparse import ArgumentParser
from dataclasses import asdict
from datetime import datetime
import fcntl
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import torch

from check_roll_friction_paired_reset import arrays
from native_roll_observation_bounded import NativeRollObservationBounded
from record_io import write
from roll_contact_clock_capture import ContactClock
from roll_solved_load_progress import SolvedRollProgress
import run_roll_post_getup_training as previous
from run_roll_ppo_capacity_bounded import read_status


ROOT, PROJECT, read, sha, rel = previous.ROOT, previous.PROJECT, previous.read, previous.sha, previous.rel
learner = previous.learner
KEY = 'nominal_low_friction_roll_native_load'
STAGE = KEY.replace('_', '-')
BASE = ROOT / 'configs/experiments/nominal_low_friction_roll_bank_reset.json'
PLAN = ROOT / 'configs/experiments/nominal_low_friction_roll_native_load.json'
REPORT = ROOT / 'records/reports/nominal-skill-composition/low-friction-roll-native-load'
ROLES = ('original-reward', 'solved-load-reward')


def freeze():
    project = read(PROJECT)
    goals, task = project['goal_execution'], project['staged_training_request']
    state, bank = goals[KEY], goals['nominal_low_friction_roll_bank_reset']
    assert previous.user_allows(project) and task['current_stage'] == STAGE and state['status'] == 'preparing'
    assert not (task['learning_running'] or task['simulation_running'] or PLAN.exists() or REPORT.exists())
    base = read(BASE, bank['protocol_sha256'])
    receipt = read(ROOT / bank['matched_zero'], bank['matched_zero_sha256'])
    n = receipt['worlds_per_arm']
    assert n == 4608 and receipt['distinct_archived_states'] == 881
    assert receipt['learning_updates'] == receipt['physics_substeps'] == 0
    reference = previous.ROLES[1]
    startup = ROOT / bank['matched_zero']
    startup = startup.parent / reference / 'zero' / 'startup-inputs.npz'
    assert sha(startup) == receipt['startup_sha256_by_role'][reference]
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S')
    arms = {role: dict(base['arms'][reference], run_id=f'duck-roll-native4ms-{role}-e{n}-s1261-{stamp}') for role in ROLES}
    files = (BASE, ROOT / bank['matched_zero'], startup, Path(__file__).resolve(),
             Path(__file__).with_name('verify_nominal_low_friction_roll_native_load.py').resolve(),
             ROOT / 'scripts/training/roll_solved_load_progress.py',
             ROOT / 'scripts/training/getup_support_credit_device.py',
             ROOT / 'scripts/training/native_roll_observation_bounded.py',
             ROOT / 'scripts/training/native_run_observer_bounded.py',
             ROOT / 'scripts/training/action_video.py', ROOT / 'scripts/training/training_watch.py',
             ROOT / 'scripts/validation/roll_contact_clock_capture.py', ROOT / 'scripts/validation/roll_metrics.py',
             ROOT / 'configs/environments/action_recording.json')
    source = dict(base['source_sha256'], **{rel(path): sha(path) for path in files})
    plan = dict(scope='fixed-actor-reward-preflight', stage=STAGE, arms=arms, recipe=base['recipe'],
                curriculum=base['curriculum'], startup=rel(startup), controls=351, natural_episode_controls=350,
                independent_force_controls=[1, 23, 24, 26, 29, 32, 35, 40, 60, 150, 350, 351],
                trace_worlds=(143 * np.arange(32)).tolist(), load_fraction=.02,
                original_progress_weight=8., original_rate_cap_rad_s=5.,
                minimum_headroom_mib=base['recipe']['reserve_mib'], development_seed=1257,
                independent_seed_reserved=2246, learning_updates=0, hardware_io=False,
                source_sha256=source, installed_sha256=base['installed_sha256'])
    REPORT.mkdir()
    write(PLAN, plan)
    state.update(status='original-ready', protocol=rel(PLAN), protocol_sha256=sha(PLAN), report=rel(REPORT))
    task.update(current_protocol=rel(PLAN), current_protocol_frozen=True,
                current_protocol_execution=STAGE + '-frozen', current_evidence=rel(PLAN))
    project.update(current_protocol_execution=task['current_protocol_execution'], current_evidence=rel(PLAN))
    write(PROJECT, project)
    print('NATIVE_LOAD_PREFLIGHT_FROZEN', sha(PLAN), flush=True)


def checked():
    project = read(PROJECT)
    state, task = project['goal_execution'][KEY], project['staged_training_request']
    assert previous.user_allows(project) and task['current_stage'] == STAGE and task['current_protocol'] == rel(PLAN)
    plan = read(PLAN, state['protocol_sha256'])
    for path, digest in plan['source_sha256'].items():
        assert sha(ROOT / path) == digest, path
    for path, digest in plan['installed_sha256'].items():
        assert sha(Path(path)) == digest, path
    return project, state, task, plan


class Readback:
    def __init__(self, env, plan, clock):
        subticks = plan['controls'] * env.cfg.decimation
        self.ids = torch.tensor(plan['trace_worlds'], device=env.device)
        self.samples = torch.empty((subticks, len(self.ids), 14), device=env.device)
        self.clock = clock
        self.expected_controls = frozenset(plan['independent_force_controls'])
        self.reference = ContactClock(env, dict(capture_seconds=(0., env.step_dt), maximum_batched_substeps=subticks,
                                                load_threshold_nominal_weight_fraction=plan['load_fraction']))
        self.force_errors = []

    def capture(self, before, after, force, moved, supported):
        step = self.clock.env._sim_step_counter
        self.samples[step - 1] = torch.cat((before[self.ids], after[self.ids], force[self.ids],
                                            moved[self.ids, None], supported[self.ids, None]), dim=1)
        control = (step - 1) // self.clock.env.cfg.decimation + 1
        if control in self.expected_controls:
            gpu = force.cpu().numpy()
            _, independent = self.reference.read_contacts()
            np.testing.assert_allclose(gpu, independent, rtol=3e-6, atol=2e-5)
            threshold = self.clock.force_threshold
            np.testing.assert_array_equal(gpu[:, 0] > threshold, independent[:, 0] > threshold)
            self.force_errors.append([step, float(np.max(np.abs(gpu - independent)))])


def rollout(raw, env, runner, plan, arm, record, observer, watch, *, enabled):
    clock = SolvedRollProgress(raw, plan['load_fraction'], enabled=enabled)
    readback = Readback(raw, plan, clock)
    clock.readback = readback.capture
    snapshot = learner.Snapshot(raw, record)
    video = learner.ActionVideo(snapshot, 'roll', record)
    ids = readback.ids
    latest = snapshot.capture()
    rows, steps = [], []
    observer.begin_collect()
    n = raw.num_envs
    episode = plan['natural_episode_controls']
    assert raw.max_episode_length == episode
    rewards = raw.reward_manager
    progress_index = rewards.active_terms.index(clock.name)
    unchanged = [(term, term.func, term.weight, dict(term.params)) for index, term in enumerate(rewards._term_cfgs)
                 if index != progress_index]
    trace = record / 'fixed-actor-trace.npz'
    archive = raw.roll_entry_states
    assert len(torch.unique(archive.last_case[archive.last_case >= 0])) == 881

    def publish(control):
        observer.publish(record, dict(run_id=arm['run_id'], status='running', controls=control,
            maximum_controls=plan['controls'], transitions=control*n, worlds=n, learning_updates=0,
            purpose='原生4ms滚翻承重核验', updates=rows, frame=latest['file'],
            latest_clip=video.clips[0]['file'] if video.clips else None))

    sampled_seconds = 0.
    reward = torch.zeros((), device=env.device)
    last_publish = 0
    try:
        video.sample()
        publish(0)
        observations = env.get_observations()
        initial_case = archive.last_case.cpu().numpy()
        initial_uses = archive.uses.cpu().numpy()
        for control in range(1, plan['controls'] + 1):
            watch.check()
            if not observer.check():
                raise RuntimeError('Native observer stopped: ' + str(observer.refusal))
            before_pose = raw.sim.data.qpos[ids, 3:7].clone()
            action = runner.alg.actor(observations)
            previous_action = observations['actor'][ids, 34:48].clone()
            start = perf_counter()
            observations, value, done, _ = env.step(action)
            sampled_seconds += perf_counter() - start
            steps.append(dict(before_pose=before_pose, after_pose=raw.sim.data.qpos[ids, 3:7].clone(),
                stock=clock.stock_rate[ids], solved=clock.solved_rate[ids], terms=raw.reward_manager._step_reward[ids],
                reward=value[ids], done=done[ids].bool(), previous_action=previous_action, action=action[ids],
                age=raw.episode_length_buf[ids], frontier=clock.frontier[ids], case=archive.last_case[ids]))
            if control == 1:
                np.savez_compressed(record / 'first-action.npz', action=action.cpu().numpy(),
                                    qpos=raw.sim.data.qpos.cpu().numpy(), qvel=raw.sim.data.qvel.cpu().numpy())
            if control == episode:
                assert bool(done.all() and (raw.episode_length_buf == 0).all())
                assert bool((clock.geometric == 0).all() and (clock.supported == 0).all() and (clock.frontier == 0).all())
                np.testing.assert_array_equal(archive.uses.cpu().numpy() - initial_uses, initial_case >= 0)
            if control == episode + 1:
                assert not bool(done.any()) and bool((raw.episode_length_buf == 1).all())
            reward.add_(value.mean())
            if control != episode:
                video.sample()
            if control in (24, 48, 96, 192, 336):
                latest = snapshot.capture()
            if control % 12 == 0 or control == plan['controls']:
                clock.check()
                rows.append(dict(control=control, environment_reward_mean=float(reward.item() / (control - last_publish)),
                                 transitions_per_second=control*n/sampled_seconds))
                reward.zero_()
                last_publish = control
                publish(control)
        assert len(video.clips) == 1 and video.clips[0]['full_action']
        assert raw._sim_step_counter == plan['controls'] * raw.cfg.decimation
        assert all(term.func is func and term.weight == weight and term.params == params
                   for term, func, weight, params in unchanged)
        np.savez_compressed(trace, substeps=readback.samples.cpu().numpy(), trace_worlds=np.asarray(plan['trace_worlds']),
                           **{name: torch.stack([row[name] for row in steps]).cpu().numpy() for name in steps[0]})
        proof = dict(controls=plan['controls'], physics_substeps=raw._sim_step_counter, transitions=n*plan['controls'],
            native_physics_dt=raw.physics_dt, control_dt=raw.step_dt, force_threshold_n=clock.force_threshold,
            case_coverage=881, reset_worlds=n, sampled_seconds=sampled_seconds,
            transitions_per_second=n*plan['controls']/sampled_seconds,
            terms=rewards.active_terms, measured_weight=clock.term.weight, unchanged_other_reward_configuration=True,
            first_action_sha256=sha(record / 'first-action.npz'),
            trace_sha256=sha(trace), video=dict(video.clips[0], sha256=sha(record / video.clips[0]['file'])),
            sampled_force_errors=readback.force_errors, progress_rows=rows)
        return proof
    finally:
        video.close()
        snapshot.close()
        clock.close()


def collect(role):
    project, state, task, plan = checked()
    assert state['status'] == ('original-ready' if role == ROLES[0] else 'candidate-ready')
    assert not (task['learning_running'] or task['simulation_running'])
    arm, recipe = plan['arms'][role], plan['recipe']
    report, record = REPORT / role, ROOT / 'records/evaluations' / arm['run_id']
    report.mkdir()
    record.mkdir()
    state.update(status='sampling', active_arm=role)
    task.update(simulation_running=True, current_protocol_execution=STAGE + '-sampling')
    write(PROJECT, project)

    def allowed():
        current = read_status(PROJECT, reader=read)
        request, node = current['staged_training_request'], current['goal_execution'][KEY]
        return (previous.user_allows(current) and request['current_stage'] == STAGE and request['simulation_running']
                and node['status'] == 'sampling' and node['active_arm'] == role
                and node['protocol_sha256'] == state['protocol_sha256'])

    observer = NativeRollObservationBounded(arm['run_id'], report, allowed)
    observer.state.update(purpose='原生4ms滚翻承重核验', maximum_controls=plan['controls'])
    watch = learner.MemoryWatch(recipe['hard_gpu_fraction'])
    result = dict(status='stopped-review-required', role=role, learning_updates=0, hardware_io=False,
                  protocol_sha256=state['protocol_sha256'])
    raw = None
    try:
        observer.start()
        learner.configure_torch_backends(allow_tf32=False)
        torch.set_num_threads(4)
        options = learner.ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = learner.ort.InferenceSession(str(ROOT / recipe['official_onnx']), sess_options=options,
                                               providers=['CPUExecutionProvider'])
        metadata = session.get_modelmeta().custom_metadata_map
        with previous.configured(plan, previous.ROLES[1]):
            cfg = learner.prepare(plan, arm, metadata)
        parent = torch.load(ROOT / recipe['parent_checkpoint'], map_location='cpu', weights_only=True)
        with watch.active():
            raw = learner.ManagerBasedRlEnv(cfg=cfg.env, device='cuda:0', render_mode=None)
            env = learner.RslRlVecEnvWrapper(raw, clip_actions=cfg.agent.clip_actions)
            env.seed(recipe['seed'])
            env.reset()
            runner = learner.MjlabOnPolicyRunner(env, asdict(cfg.agent), None, 'cuda:0')
            learner.initial_setup(raw, env, runner, parent, session, metadata, arm, record)
            expected, current = arrays(ROOT / plan['startup']), arrays(record / 'startup-inputs.npz')
            for name in expected:
                np.testing.assert_array_equal(current[name], expected[name], err_msg=name)
            with torch.inference_mode():
                proof = rollout(raw, env, runner, plan, arm, record, observer, watch, enabled=role == ROLES[1])
            learner.check_exact(runner.alg.actor.state_dict(), parent['actor_state_dict'], 'fixed actor')
            watch.check()
            resources = learner.resources(watch)
            assert min(x['total_mib'] - x['used_mib'] for x in resources['rows']) >= plan['minimum_headroom_mib']
            result.update(proof, status='collected', resources=resources, fixed_actor_exact=True,
                          startup_arrays_equal=True, reserved_seed_used=False)
    except BaseException as error:
        result.update(reason=f'{type(error).__name__}: {error}', controls=raw.common_step_counter if raw else 0,
                      physics_substeps=raw._sim_step_counter if raw else 0)
        raise
    finally:
        try:
            observer.close(result)
            if raw is not None:
                raw.close()
        finally:
            write(record / 'collection.json', result)
            project = read(PROJECT)
            node, request = project['goal_execution'][KEY], project['staged_training_request']
            status = 'candidate-ready' if role == ROLES[0] else 'verification-ready'
            node.update(status=status if result['status'] == 'collected' else result['status'], active_arm=None)
            request.update(simulation_running=False, current_evidence=rel(record / 'collection.json'))
            project.update(current_evidence=request['current_evidence'])
            write(PROJECT, project)
    print('NATIVE_LOAD_FIXED_ACTOR_COMPLETE', role, result['controls'], rel(record), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', *ROLES))
    action = parser.parse_args().action
    with (Path.home() / 'XGO-Duck/training.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if action == 'freeze':
            freeze()
        else:
            collect(action)
