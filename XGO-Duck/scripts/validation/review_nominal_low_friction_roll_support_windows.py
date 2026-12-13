"""Locate the supported-angle deficit relative to the prior roll-clock change."""

from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from roll_metrics import progress
from roll_stand_walk_sequence import ROLL


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT/'records/reports/nominal-skill-composition/low-friction-full-roll-clock'
KEY = 'nominal_low_friction_full_roll_clock'


def digest(path):
    with path.open('rb') as source:
        return file_digest(source, 'sha256').hexdigest()


def read(path, expected=None):
    if expected:
        assert digest(path)==expected, path
    return json.loads(path.read_text(encoding='utf-8'))


def support_losses(prefix, folder, record, start, end, worlds):
    fields = ('quaternion', 'ground_contact', 'roll_phase')
    pieces = {name: [] for name in fields}
    controls = []
    for branch, chunks in ((prefix[0], prefix[1]), (folder, record['chunks'])):
        for piece in chunks:
            low, high = max(start, piece['first']), min(end, piece['last'])
            if high<low:
                continue
            path = branch/piece['file']
            assert digest(path)==piece['sha256']
            section = slice(low-piece['first'], high-piece['first']+1)
            with np.load(path, allow_pickle=False) as source:
                for name in fields:
                    pieces[name].append(source[name][section, worlds])
            controls.extend(range(low, high+1))
    np.testing.assert_array_equal(controls, np.arange(start, end+1))
    trace = {name: np.concatenate(parts) for name, parts in pieces.items()}
    geometric, supported, rotations = progress(trace)
    delta = np.diff(geometric, axis=0, prepend=geometric[:1])
    positive = np.maximum(delta, 0.)
    weight = np.clip((.866-np.abs(rotations[...,2,1]))/(.866-.5), 0., 1.)
    weight = weight**2*(3.-2.*weight)
    rolling = np.vstack((trace['roll_phase'][0]==ROLL, trace['roll_phase'][:-1]==ROLL))
    peak = np.argmax(np.where(rolling, supported, -np.inf), axis=0)
    missing_contact = positive*(~trace['ground_contact'])
    lateral = positive*trace['ground_contact']*(1.-weight)
    return controls, peak, np.rad2deg(geometric), np.rad2deg(supported), np.rad2deg(missing_contact), np.rad2deg(lateral)


def main():
    node = read(ROOT/'project.json')['goal_execution'][KEY]
    plan, raw, score = (read(ROOT/node[name], node[name+'_sha256']) for name in ('protocol','collection','result'))
    first = read(REPORT/'first-missed-stage.json', node['readback']['sha256'])
    assert first['analysis_sha256']==node['result_sha256'] and not first['reserved_seed_used']
    start,switch = plan['solver_comparison']['candidate_early_solver_interval']
    d = plan['composition']
    assert (start,switch,d['roll_deadline_control'],d['control_period_s'])==(600,660,1050,.02)
    folder = ROOT/plan['record']
    records = {}
    for role, configurations in first['roles'].items():
        affected = [(name, row) for name, command in configurations['by_command'].items() for row in command['rejected']
                    if row['first_miss']=='insufficient-ground-supported-rotation']
        assert len(affected)==score['results'][role]['roll_reasons']['insufficient-ground-supported-rotation']
        worlds = [row['scene'] for _,row in affected]
        controls, peaks, geometric, supported, air, lateral = support_losses(
            (folder/'shared', raw['prefix']['chunks']), folder/role, raw['branches'][role], start,
            d['roll_deadline_control'], worlds)
        frames = []
        count_to_switch = switch-start+1
        for j, (group, row) in enumerate(affected):
            peak = int(peaks[j])
            g, s = geometric[peak,j], supported[peak,j]
            expected = row['peak_supported_deg']
            np.testing.assert_allclose(s, expected, atol=1e-6, rtol=0)
            loss = (air+lateral)[:peak+1,j]
            np.testing.assert_allclose(g-s, loss.sum(), atol=1e-6, rtol=0)
            early = min(peak+1, count_to_switch)
            loss_controls = np.asarray(controls[:peak+1])[loss>0]
            frames.append(dict(scene=row['scene'], command=group, peak_control=controls[peak],
                geometric_deg=float(g), supported_deg=float(s), contact_loss_deg=float(air[:peak+1,j].sum()),
                lateral_loss_deg=float(lateral[:peak+1,j].sum()), loss_through_control_660_deg=float(loss[:early].sum()),
                loss_after_control_660_deg=float(loss[early:].sum()), first_loss_control=int(loss_controls[0]),
                last_loss_control=int(loss_controls[-1]), largest_loss_control=controls[int(loss.argmax())]))
        fraction = np.asarray([f['loss_through_control_660_deg']/(f['contact_loss_deg']+f['lateral_loss_deg']) for f in frames])
        records[role] = dict(scenes=frames, losses_before_switch_median_fraction=float(np.median(fraction)))
    result = dict(status='verified-roll-support-windows', seed=plan['environment']['seed'],
        collection_sha256=node['collection_sha256'], analysis_sha256=node['result_sha256'],
        original_supported_threshold_deg=360-plan['roll_route']['roll']['criteria']['completion_tolerance_deg'],
        shared_window_last_control=switch, roles=records, physical_steps_added=0)
    output = REPORT/'roll-support-window-readback.json'
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print('ROLL_SUPPORT_WINDOWS_VERIFIED', digest(output),
          {name:(len(row['scenes']), row['losses_before_switch_median_fraction']) for name,row in records.items()}, flush=True)


if __name__=='__main__':
    main()
