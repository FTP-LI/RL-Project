"""Explain the measured difference between positive motion and the original net roll score."""

import numpy as np

from record_io import write
from review_nominal_skill_composition_contact_load import angle
from review_roll_supported_landing_extension import REPORT, ROOT, read, sha
from roll_metrics import progress
from roll_stand_walk_sequence import ROLL


KEY = 'nominal_low_friction_roll_landing_net_progress_readback'
REFS = ('original-first', 'original-repeat')
CANDIDATE = 'bilateral-forward-completion'


def read_window(folder, record, events, start, end, keys=('quaternion', 'ground_contact', 'roll_phase')):
    fields = {key: [] for key in keys}
    last = start - 1
    for directory, segment in (('shared', record['prefix']), (record['role'], record['branch'])):
        for part in segment['chunks']:
            begin, stop = max(start, part['first']), min(end, part['last'])
            if begin > stop:
                continue
            assert begin == last + 1
            last = stop
            path = folder / directory / part['file']
            assert sha(path) == part['sha256']
            with np.load(path, allow_pickle=False) as source:
                take = slice(begin - part['first'], stop - part['first'] + 1)
                np.testing.assert_array_equal(source['control'][take], np.arange(begin, stop + 1))
                for key in keys:
                    fields[key].append(source[key][take, events])
    assert last == end
    return {key: np.concatenate(rows) for key, rows in fields.items()}


def main():
    project_file = ROOT / 'project.json'
    project = read(project_file)
    goals, task = project['goal_execution'], project['staged_training_request']
    node = goals[KEY]
    stage = KEY.replace('_', '-')
    assert node['status'] == 'registered' and task['current_stage'] == stage
    assert not any(task[name] for name in ('simulation_running', 'learning_running', 'pause_requested', 'deployment_authorized_now'))
    plan, raw, scored = (read(ROOT / node[key], node[key + '_sha256']) for key in ('protocol', 'collection', 'source'))
    assert raw['status'] == 'collected' and not (scored['qualifies_for_route'] or raw['reserved_seed_used'])
    assert scored['collection_sha256'] == node['collection_sha256'] and scored['protocol_sha256'] == node['protocol_sha256']
    events = scored['events']
    assert len(events) == 12
    worlds = [event['world'] for event in events]
    folder = ROOT / plan['record']
    action = read(ROOT / raw['action_log'], raw['action_log_sha256'])
    supplied = [row['policy_difference_max_rad'] for row in action['applied_steps']]
    start, end = (plan['composition'][key] for key in ('roll_start_control', 'roll_deadline_control'))
    max_steps = plan['landing_extension']['maximum_apply_controls']
    by_role = {}
    for role, branch in raw['branches'].items():
        trace = read_window(folder, dict(prefix=raw['prefix'], role=role, branch=branch), worlds, start, end)
        geometric, support, _ = progress(trace)
        geometric, support = np.rad2deg(geometric), np.rad2deg(support)
        dg = np.diff(geometric, axis=0, prepend=geometric[:1])
        ds = np.diff(support, axis=0, prepend=support[:1])
        suppressed = np.maximum(dg, 0.) - np.maximum(ds, 0.)
        inclusion = np.vstack((np.zeros(len(worlds), dtype=bool), trace['roll_phase'][:-1] == ROLL))
        receipt = raw['landing_capture'][role]
        path = ROOT / receipt['path']
        assert sha(path) == receipt['sha256']
        with np.load(path, allow_pickle=False) as source:
            control = source['control']
            native_pose = np.concatenate((source['before'][:1, worlds], source['after'][:, worlds]))
            force = source['normal_force_n'][:, worlds]
        delta = np.rad2deg(np.diff(angle(native_pose), axis=0))
        threshold = raw['force_threshold_n']
        bilateral = (force[:, :, 2:] > threshold).all(axis=-1) & (force[:, :, 1] <= threshold)
        rows = by_role[role] = []
        for j, event in enumerate(events):
            c = event['control']
            i, stop = c - start, c - start + max_steps
            during = slice(i + 1, stop + 1)
            micro = (control >= c) & (control < c + max_steps)
            orig = support[inclusion[:, j], j].max(initial=0.)
            np.testing.assert_allclose(orig, event['original_peak_supported_deg'][role], atol=1e-7, rtol=0.)
            earlier = support[:i + 1, j].max(initial=0.)
            peak_control = start + int(np.argmax(support[:i + 1, j]))
            if role == CANDIDATE:
                np.testing.assert_allclose(support[i, j], event['supported_at_trigger_deg'], atol=1e-7, rtol=0.)
            positive = (np.maximum(delta[micro, j], 0.) * bilateral[micro, j]).sum()
            np.testing.assert_allclose(positive, event['bilateral_positive_deg'][role], atol=1e-7, rtol=0.)
            largest_loss = int(np.argmax(suppressed[:i+1, j]))
            rows.append(dict(original_peak_before_trigger_deg=float(earlier), before_peak_control=peak_control,
                original_at_trigger_deg=float(support[i, j]), original_at_window_end_deg=float(support[stop, j]),
                original_largest_20ms_credit_loss_before_trigger_deg=float(suppressed[largest_loss, j]),
                original_largest_credit_loss_control=start + largest_loss,
                original_post_trigger_window_peak_deg=float(support[i:stop+1, j].max()),
                original_positive_credit_deg=float(np.maximum(ds[during, j], 0.).sum()),
                original_reverse_debit_deg=float(-np.minimum(ds[during, j], 0.).sum()),
                original_uncredited_positive_deg=float(suppressed[during, j].sum()),
                original_net_credited_deg=float(support[stop, j] - support[i, j]),
                native_bilateral_positive_deg=float(positive), native_geometric_net_deg=float(delta[micro, j].sum())))
    cases = []
    for j, event in enumerate(events):
        values = {role: rows[j] for role, rows in by_role.items()}
        score = event['original_roll_pass']
        activation = values[CANDIDATE]
        native_gain = activation['native_bilateral_positive_deg'] - max(values[r]['native_bilateral_positive_deg'] for r in REFS)
        original_gain = event['original_peak_supported_deg'][CANDIDATE] - max(event['original_peak_supported_deg'][r] for r in REFS)
        both_insufficient = all(not score[role] and event['original_peak_supported_deg'][role] < 330. for role in REFS)
        cases.append(dict(world=event['world'], command=event['assigned_command'], trigger_control=event['control'],
            both_originals_insufficient=both_insufficient,
            actual_bilateral_gain_over_better_reference_deg=float(native_gain),
            original_peak_gain_over_better_reference_deg=float(original_gain), measured=values))
    losses = [row for row in cases if row['both_originals_insufficient']]
    path = REPORT / 'live-target-trial' / 'net-progress-readback.json'
    assert not path.exists()
    write(path, dict(status='verified-original-and-native-progress', result_sha256=node['source_sha256'],
        collection_sha256=node['collection_sha256'], seed=1257, foot_sliding_friction=.8, world_count=len(cases),
        actual_treatment_worlds=len(worlds), target_rows=len(supplied), maximum_applied_policy_offset_rad=max(supplied),
        shared_original_support_misses=len(losses), native_gain_both_references_in_misses=sum(
            row['actual_bilateral_gain_over_better_reference_deg'] > 0. for row in losses),
        misses_earlier_peak_at_least_1_deg_above_trigger=sum(
            row['measured'][CANDIDATE]['original_peak_before_trigger_deg'] -
            row['measured'][CANDIDATE]['original_at_trigger_deg'] >= 1. for row in losses),
        cases=cases, additional_physics_steps=0, learning_updates=0, independent_seed_reserved=2247))
    node.update(status='archived-progress-verified', result=path.relative_to(ROOT).as_posix(), result_sha256=sha(path))
    task.update(current_evidence=node['result'], current_protocol_execution=stage + '-reviewed',
                next_gate='Select an earlier load-transfer opportunity based on the original cumulative progress and native load.')
    project.update(current_evidence=node['result'], current_protocol_execution=task['current_protocol_execution'])
    write(project_file, project)
    print('ROLL_LANDING_NET_PROGRESS_VERIFIED', len(cases), len(losses), max(supplied), sha(path), flush=True)


if __name__ == '__main__':
    main()
