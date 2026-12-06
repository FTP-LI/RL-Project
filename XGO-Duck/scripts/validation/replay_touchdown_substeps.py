"""Replay seed 1003 using the same two resets and unchanged policy actions."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from replay_first_walk_comparison import ROOT, REFERENCE, ARCHIVE, sha

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--group', choices=['full','half','early','original'], help='Replay one archived control configuration')
    parser.add_argument('--fork-pitch',action='store_true')
    args = parser.parse_args()
    if args.fork_pitch and args.group!='original':
        parser.error('Select the original configuration for the pitch fork')
    report = ROOT / 'records/reports'
    protocol = Path('configs/experiments/formal_velocity_tracking.json')
    run = json.loads(REFERENCE.read_text())['runs']['baseline']
    model, = (ARCHIVE / 'checkpoints').glob('*' + run['run_name'] + '/model_4-walk.onnx')
    assert sha(model) == run['onnx_sha256']
    for name, plan in [('full','walk-sole-edge/plan.json'), ('half','walk-rear-inner/half-hip.json'),
                       ('early','walk-delay/early-end.json'), ('original',None)]:
        if args.group and name!=args.group:
            continue
        scene = args.output.resolve() / name
        scripts = scene / 'scripts/validation'
        scripts.mkdir(parents=True, exist_ok=False)
        for filename in ('evaluate_fixed_policy.py','evaluation_metrics.py','touchdown_substeps.py'):
            shutil.copy2(ROOT/'scripts/validation'/filename, scripts/filename)
        if args.fork_pitch:
            for filename in ('walk_pitch_fork.py','common_walk_forward_phase_snapshot.py',
                             'getup_release_fork_state.py','getup_release_scene_state.py'):
                shutil.copy2(ROOT/'scripts/validation'/filename,scripts/filename)
        (scene/protocol).parent.mkdir(parents=True)
        shutil.copy2(ROOT/'records/experiments/walk-load-transfer/candidate/1003-baseline'/protocol, scene/protocol)
        cmd = [sys.executable, str(scripts/'evaluate_fixed_policy.py'), '--onnx', str(model), '--preflight',
               '--record-foot-loads',('--fork-pitch' if args.fork_pitch else '--touchdown-substeps'),'--first-step-probe',str(report/'reference-step-020/probe-plan.json'),
               '--stance-load-plan',str(report/'walk-load-transfer/candidate-plan.json')]
        if plan:
            cmd += ['--sole-height-plan', str(report/plan)]
        subprocess.run(cmd, env={**os.environ, 'MUJOCO_GL':'egl'}, check=True)

if __name__ == '__main__':
    main()
