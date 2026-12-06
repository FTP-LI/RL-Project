"""Replay published walking weights against the two local first-course exports in WSL."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "records/reports/pc-first-run/results.json"
ARCHIVE = ROOT / "records/experiments/pc-first-run-20261206"
OFFICIAL_HASH = "57cdebf36e7fa23116270dec96f013a6a64511f37311d322443f5297bdc3d6db"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the paired replay")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--official-forward-020", action="store_true", help="Replay official reference at 0.20 m/s")
    group.add_argument("--baseline-forward-020", action="store_true",
                        help="Compare the archived 0.15 m/s runs with the same baseline at 0.20 m/s")
    parser.add_argument("--first-step-probe",type=Path,help="Frozen target plan for baseline 0.20 replay")
    parser.add_argument("--record-foot-loads",action="store_true")
    parser.add_argument("--stance-load-plan",type=Path)
    parser.add_argument("--lateral-match-plan",type=Path)
    parser.add_argument("--sole-height-plan",type=Path)
    parser.add_argument('--swing-hip-pitch',action='store_true')
    args = parser.parse_args()
    if args.first_step_probe and not args.baseline_forward_020:
        parser.error("The one-joint probe requires --baseline-forward-020")
    output = args.output.resolve()
    runs = json.loads(REFERENCE.read_text())["runs"]
    models = {}
    if args.baseline_forward_020:
        runs = {"baseline": runs["baseline"]}
    else:
        models["official"] = ROOT / "official_resources/xgoduck_runtime_arduino/python/xgoduck_walk.onnx"
        assert sha(models["official"]) == OFFICIAL_HASH
    if args.official_forward_020:
        runs = {}
    for label, run in runs.items():
        model, = (ARCHIVE / "checkpoints").glob("*" + run["run_name"] + "/model_4-walk.onnx")
        assert sha(model) == run["onnx_sha256"]
        models[label] = model
    output.mkdir(parents=True, exist_ok=False)
    for seed in (1001, 1002, 1003):
        # Historical baseline and candidate already have the complete seed-1001 clips.
        labels = ("official",) if seed == 1001 else models
        if args.baseline_forward_020:
            labels = ("baseline",)
        elif args.official_forward_020:
            labels = ("official",)
        for label in labels:
            scene = output / f"{seed}-{label}"
            scripts = scene / "scripts/validation"
            scripts.mkdir(parents=True)
            for name in ("evaluate_fixed_policy.py", "evaluation_metrics.py"):
                shutil.copy2(ROOT / "scripts/validation" / name, scripts / name)
            protocol = json.loads((ROOT / "configs/experiments/formal_velocity_tracking.json").read_text())
            evaluation = protocol["evaluation"]
            evaluation["development_seed"] = seed
            # Keep the stop reset before forward exactly as in the archived evaluations.
            evaluation["commands"] = {key: evaluation["commands"][key] for key in ("stop", "forward")}
            if args.baseline_forward_020 or args.official_forward_020:
                assert evaluation["commands"]["forward"] == [0.15, 0, 0]
                evaluation["commands"]["forward"][0] = 0.20
            config = scene / "configs/experiments/formal_velocity_tracking.json"
            config.parent.mkdir(parents=True)
            config.write_text(json.dumps(protocol, indent=2))
            subprocess.run([sys.executable, str(scripts / "evaluate_fixed_policy.py"), "--preflight",
                            "--onnx", str(models[label]),
                            *(["--swing-hip-pitch"] if args.swing_hip_pitch else []),
                            *(["--sole-height-plan",str(args.sole_height_plan.resolve())] if args.sole_height_plan else []),
                            *(["--lateral-match-plan",str(args.lateral_match_plan.resolve())] if args.lateral_match_plan else []),
                            *(["--stance-load-plan",str(args.stance_load_plan.resolve())] if args.stance_load_plan else []),
                            *(["--record-foot-loads"] if args.record_foot_loads else []),
                            *(["--first-step-probe",str(args.first_step_probe.resolve())] if args.first_step_probe else [])], check=True,
                           env={**os.environ, "MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1"})
            result, = (scene / "records/evaluations").glob("*preflight*")
            subprocess.run([sys.executable, str(ROOT / "scripts/validation/verify_fixed_evaluation.py"),
                            str(result)], check=True)


if __name__ == "__main__":
    main()
