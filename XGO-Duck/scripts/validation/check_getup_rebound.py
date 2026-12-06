"""Measure time to regain the pre-rebound tilt, using only completed control frames."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FIXED = (152, 176, 223, 297, 404, 428, 439, 677)


def read_trace(folder, branch):
    angles = []
    last = 100
    for part in branch['chunks']:
        path = folder / part['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == part['sha256']
        with np.load(path) as z:
            controls = z['control']
            np.testing.assert_array_equal(controls, np.arange(last + 1, 1 + controls[-1]))
            last = controls[-1]
            q = z['quaternion'].astype(float)
            angles.append(np.degrees(np.arccos(np.clip(1 - 2*(q[...,1]**2 + q[...,2]**2), -1, 1))))
            entered = z['roll_phase'][-1] == 1
    assert last == 600
    return np.concatenate(angles), entered


def measure(angles, entered):
    rows = []
    for scene, tilt in enumerate(angles.T):
        best = np.minimum.accumulate(tilt[:100])
        hits = np.flatnonzero((best <= 35) & (best > 15) & (tilt[:100] >= best + 3))
        if not len(hits):
            continue
        start = hits[0]
        # Only count recovery inside the nine-second get-up window.
        recovery = np.flatnonzero(tilt[start+1:450] <= best[start])
        rows.append(dict(scene=scene, fixed=int(scene in FIXED), entered=int(entered[scene]),
                         onset_ms=20*(start+1), previous_min_deg=round(best[start],3),
                         regain_ms=int(20*(1+recovery[0])) if len(recovery) else None))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ledger = json.loads((ROOT/'project.json').read_bytes())['goal_execution']
    events = []
    summary = []
    for experiment in ('getup_neck_limit', 'getup_tilt_knee'):
        node = ledger[experiment]
        path = ROOT/node['collection']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == node['collection_sha256']
        collection = json.loads(path.read_bytes())
        result = json.loads((ROOT/node['result']).read_bytes())
        for role in ('original-first', 'original-repeat'):
            angles, entered = read_trace(path.parent/role, collection['branches'][role])
            assert entered.sum() == result['roles'][role]['entered']
            rows = measure(angles, entered)
            chunks = collection['branches'][role]['chunks'][:2]
            joint = json.loads((path.parent/'protocol.json').read_bytes())['walking']['joint_names'].index('neck_pitch')
            snapshots = []
            for part in chunks:
                with np.load(path.parent/role/part['file']) as z:
                    snapshots.append(np.dstack([z['head_contact'],z['foot_contact'][:,:,0],z['foot_contact'][:,:,1],
                                                z['joint_positions'][:,:,joint]]))
            snapshots=np.concatenate(snapshots)
            for r in rows:
                w = r['scene']
                step = (r['onset_ms']+600)//20-1
                head,left,right,neck=snapshots[step,w]
                r.update(tilt_after_600ms=round(angles[step,w],3),neck_after_600ms=round(float(neck),3),
                         head_after_600ms=int(head),left_after_600ms=int(left),right_after_600ms=int(right))
                events.append(dict(experiment=experiment, role=role, **r))
            for wait in (0, 100, 200, 300, 400, 600, 800, 1000):
                selected = [r for r in rows if r['regain_ms'] is None or r['regain_ms'] > wait]
                summary.append(dict(experiment=experiment, role=role, wait_ms=wait,
                                    fixed=sum(r['fixed'] for r in selected), selected=len(selected),
                                    would_enter=sum(r['entered'] for r in selected)))
    for name, rows in [('events',events), ('delays',summary)]:
        with (args.output/(name+'.csv')).open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


if __name__ == '__main__':
    main()
