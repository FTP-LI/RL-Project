"""Re-run the originally frozen forward comparison with a verified WSL observer read retry."""

from argparse import ArgumentParser
from datetime import datetime
import errno
import fcntl
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4
from zoneinfo import ZoneInfo

import torch

import native_roll_observation_bounded as bounded
import native_run_observer_enodata as child_adapter
import run_nominal_low_friction_forward_right_feedback as forward
import verify_forward_support_nominal_recovery as bridge


ROOT, PROJECT, read, rel, sha, write = forward.ROOT, forward.PROJECT, forward.read, forward.rel, forward.sha, forward.write
driver, parent, window, comparison = forward.driver, forward.parent, forward.window, forward.comparison
PREVIOUS_KEY, PREVIOUS_STAGE, PREVIOUS_REPORT = forward.KEY, forward.STAGE, forward.REPORT
KEY, STAGE = PREVIOUS_KEY+'_observer_recovery', PREVIOUS_STAGE+'-observer-recovery'
PLAN = forward.PLAN.with_stem(KEY)
REPORT = PREVIOUS_REPORT/'observer-recovery'
ADAPTER = Path(child_adapter.__file__).resolve()


class RetryObserver(bridge.RecordedObserver):
    def start(self):
        def launch(command, **kwargs):
            assert Path(command[1]).name=='native_run_observer_bounded.py'
            return subprocess.Popen([command[0], str(ADAPTER), *command[2:]], **kwargs)

        with patch.object(bounded, 'subprocess', SimpleNamespace(Popen=launch, STDOUT=subprocess.STDOUT)):
            return super().start()

    def check(self, *, force=False):
        reader = bridge.read_health
        with patch.object(bridge, 'read_health', lambda path: child_adapter.retry_empty_data(reader, path)):
            return super().check(force=force)


def preflight():
    missing = OSError(errno.ENODATA, 'No data available')
    transient = Mock(side_effect=[missing, 'actual-report'])
    assert child_adapter.retry_empty_data(transient)=='actual-report' and transient.call_count==2
    for error, calls in ((OSError(errno.EIO, 'persistent failure'), 1), (missing, None)):
        input_reader = Mock(side_effect=error)
        try:
            child_adapter.retry_empty_data(input_reader)
        except OSError as actual:
            assert actual is error
        else:
            raise AssertionError('A persistent observation failure passed')
        assert input_reader.call_count==calls if calls else input_reader.call_count>1
    archive = (ROOT/'records/reports').resolve()
    with TemporaryDirectory(prefix='observer-enodata-check-', dir=archive) as temporary:
        path = Path(temporary).resolve()
        assert path.is_relative_to(archive)
        observer = RetryObserver('observer-enodata-check-'+uuid4().hex[:12], path, lambda: True)
        try:
            observer.start()
            assert observer.check(force=True) and observer.child.poll() is None
            pid = observer.child.pid
        finally:
            observer.close(dict(status='checked', reason='preflight-finished'))
            assert observer.source.resolve().is_relative_to((ROOT/'records/evaluations').resolve())
            observer.source.unlink(missing_ok=True)
        assert observer.child.poll() is not None
    return dict(transient_enodata_retried=True, persistent_enodata_refused=True, other_oserror_refused=True,
                actual_observer_child_health_checked=True, observer_process_id=pid, child_stopped_after_check=True,
                retry_seconds=child_adapter.WAIT_SECONDS, original_guard=parent.preflight())


def freeze():
    project = read(PROJECT)
    goal, task = project['goal_execution'], project['staged_training_request']
    assert parent.allowed(project, PREVIOUS_STAGE) and not task['simulation_running']
    assert KEY not in goal and not PLAN.exists() and not REPORT.exists() and not torch.cuda.is_initialized()
    failed = goal[PREVIOUS_KEY]
    assert failed['status']=='review-required'
    collection = read(ROOT/failed['collection'], failed['collection_sha256'])
    refusal = PREVIOUS_REPORT/'observer-terminal-refusal.json'
    receipt = read(refusal)
    assert (receipt['reason'], receipt['health_before_close']['error_type'])==('observer-not-fresh','OSError')
    assert '[Errno 61]' in receipt['health_before_close']['error']
    assert forward.ENTRY<collection['controls']<forward.END and tuple(collection['branches'])==(forward.ROLES[0],)
    assert not (collection['learning_updates'] or collection['hardware_io'] or collection['reserved_seed_used'])
    plan = read(ROOT/failed['protocol'], failed['protocol_sha256'])
    assert plan['environment']['seed']==1257 and plan['composition']['existing_low_friction_reserved_seed']==2246
    observer = preflight()
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S')
    run = f'duck-forward-right-feedback-friction080-observer-recovery-s1257-{stamp}'
    plan['environment']['run_id'] = run
    plan.update(stage=STAGE, record=f'records/evaluations/{run}')
    for field in ('protocol','collection'):
        plan['references'][failed[field]] = failed[field+'_sha256']
    for file in (Path(__file__).resolve(), ADAPTER, refusal):
        plan['references'][rel(file)] = sha(file)
    parent.base.shared.assert_sources(plan)
    REPORT.mkdir()
    write(PLAN, plan)
    output = REPORT/'preflight.json'
    write(output, dict(protocol_sha256=sha(PLAN), observer=observer, failed_controls=collection['controls'],
        stopped_collection=failed['collection'], stopped_collection_sha256=failed['collection_sha256'],
        physical_substeps=0, learning_updates=0, changed_simulation_or_policy_parameters=False,
        maximum_scene_transitions=plan['maximum_control_transitions']))
    goal[KEY] = dict(status='sample-ready', protocol=rel(PLAN), protocol_sha256=sha(PLAN), preflight=rel(output),
                     run_id=run, hardware_io=False)
    goal['full_motion_training_plan'].update(status='low-friction-forward-comparison', active_stage=KEY)
    info = dict(current_protocol_execution=STAGE+'-frozen', current_evidence=rel(output))
    task.update(info, current_stage=STAGE, current_protocol=rel(PLAN), current_protocol_frozen=True,
                next_gate='Compare the original matched command branches with the verified observer read retry.')
    project.update(info)
    write(PROJECT, project)
    print('FORWARD_RIGHT_OBSERVER_RECOVERY_FROZEN', sha(PLAN), run, flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('freeze','sample','score'))
    action = cli.parse_args().action
    with ((Path.home()/'XGO-Duck/training.lock').open('a') as lock, torch.inference_mode(),
          patch.multiple(forward, KEY=KEY, STAGE=STAGE, PLAN=PLAN, REPORT=REPORT),
          patch.multiple(driver, KEY=KEY, STAGE=STAGE, PLAN=PLAN, REPORT=REPORT, ROLES=forward.ROLES, collect=forward.collect),
          patch.multiple(parent, config=window.base.configured, PLAN=PLAN, RecordedObserver=RetryObserver),
          patch.object(comparison.feedback, 'components', driver.isolated_components)):
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        {'freeze':freeze,'sample':driver.sample,'score':forward.score}[action]()
