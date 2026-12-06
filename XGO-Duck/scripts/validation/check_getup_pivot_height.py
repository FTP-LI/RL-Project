"""Screen a single additional trunk-height objective at the recorded physical pivot entry."""
import csv
import json
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.optimize import least_squares
import check_getup_planted_shift as geometry

OUT = geometry.ROOT / 'records/reports/getup-223-428-load-response'


def height_aware_path(model, data, ref, addresses, normals, *, height, **kwargs):
    # The existing solver fits an endpoint, then 25 successive waypoints.
    # A floating-base translation directly adds d[2] to the base height.
    calls = 0
    def constrained(residual, seed, **options):
        nonlocal calls
        fraction = 1.0 if calls == 0 else calls / 25
        calls += 1
        lower = ref[2] + fraction * (height - ref[2])
        def augmented(d):
            return np.append(residual(d), min(0., ref[2] + d[2] - lower) / .0008)
        return least_squares(augmented, seed, **options)
    with patch.object(geometry, "least_squares", constrained):
        result = geometry.solve_posture(model, data, ref, addresses, normals, **kwargs)
    assert calls in (1, 26)
    return result


def main():
    project = json.loads((geometry.ROOT/'project.json').read_bytes())
    stage = project['goal_execution']['neck_contact_full_route']
    src = geometry.checked(geometry.ROOT/stage['collection'], stage['collection_sha256'])
    col = json.loads(src.read_bytes())
    cfg = json.loads(geometry.checked(src.parent/'protocol.json', col['protocol_sha256']).read_bytes())
    model = geometry.Scene(geometry.configured(cfg).scene, device='cpu').compile()
    opts = cfg['left_hip']['pivot']
    rows = []
    for role, branch in col['branches'].items():
        piece = next(seg for seg in branch['chunks'] if seg['first'] <=175 <=seg['last'])
        with np.load(geometry.checked(src.parent/role/piece['file'],piece['sha256'])) as z:
            i = np.flatnonzero(z['control']==175).item()
            poses = z['qpos'][i, [223,428]].astype(float)
        for world, q in zip((223,428), poses):
            for name in ('original','nominal-height','minimum-height'):
                args = dict(pivot=True, full_range=True, generate_path=True)
                if name != 'original':
                    args['height'] = cfg['environment']['criteria']['nominal_height_m']
                    if name == 'minimum-height':
                        args['height'] -= cfg['environment']['criteria']['height_tolerance_m']
                solve = geometry.solve_posture if name == 'original' else height_aware_path
                row, _, path, qs = solve(model, mujoco.MjData(model), q, col['qpos_joint_addresses'],
                    np.array(opts['sole_normal_local']), **args)
                eligible = bool(path and max(r['foot_floor_delta_mm'] for r in path)<=.5 and
                    max(r['foot_position_error_mm'] for r in path)<=.5 and
                    path[0]['minimum_path_seconds']<=opts['max_motion_controls']*.02)
                rows.append(dict(role=role, world=world, variant=name, eligible=int(eligible),
                    planned_endpoint_height_mm=qs[-1,2]*1000 if path else '',
                    initial_height_mm=q[2]*1000, margin_mm=row['final_margin_mm'],
                    endpoint_foot_error_mm=row['foot_target_error_mm'], head_rise_mm=row['head_rise_mm'],
                    path_floor_error_mm=max(r['foot_floor_delta_mm'] for r in path) if path else '',
                    duration_s=path[0]['minimum_path_seconds'] if path else ''))
                print(rows[-1], flush=True)
    with (OUT/'geometry.csv').open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)

if __name__=='__main__':
    main()
