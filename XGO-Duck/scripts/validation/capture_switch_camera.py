"""Replay the parent seed with its original protocol, selecting the second camera."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from replay_first_walk_comparison import ROOT, ARCHIVE, REFERENCE, sha

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("destination",type=Path)
args=parser.parse_args()
scene=args.destination.resolve()
scene.mkdir(parents=True,exist_ok=False)
scripts=scene/"scripts/validation"
scripts.mkdir(parents=True)
for name in ("evaluate_fixed_policy.py","evaluation_metrics.py"):
    shutil.copy2(ROOT/"scripts/validation"/name,scripts/name)
protocol=Path("configs/experiments/formal_velocity_tracking.json")
(scene/protocol).parent.mkdir(parents=True)
shutil.copy2(ROOT/"records/experiments/walk-load-transfer/candidate/1003-baseline"/protocol,scene/protocol)
run=json.loads(REFERENCE.read_text())["runs"]["baseline"]
model,=(ARCHIVE/"checkpoints").glob("*"+run["run_name"]+"/model_4-walk.onnx")
assert sha(model)==run["onnx_sha256"]
subprocess.run([sys.executable,str(scripts/"evaluate_fixed_policy.py"),"--onnx",str(model),"--preflight",
    "--record-foot-loads","--camera-env","1","--first-step-probe",str(ROOT/"records/reports/reference-step-020/probe-plan.json"),
    "--stance-load-plan",str(ROOT/"records/reports/walk-load-transfer/candidate-plan.json")],check=True,
    env={**os.environ,"MUJOCO_GL":"egl"})
