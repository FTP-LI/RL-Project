"""Extract first-episode evidence for the frozen forward-command replay."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from replay_first_walk_comparison import ARCHIVE, OFFICIAL_HASH, REFERENCE, ROOT, sha

LABELS = ("official", "baseline", "candidate")


def read(path):
    return json.loads(path.read_text())


def source(replay, runs, seed, label):
    if seed == 1001 and label != "official":
        return ARCHIVE / "evaluations" / runs[label]["evaluation_id"]
    folder, = (replay / f"{seed}-{label}/records/evaluations").glob("*preflight*")
    return folder


def tilt_degrees(quaternion):
    # MuJoCo stores body-to-world quaternion components as w, x, y, z.
    q = quaternion / np.linalg.norm(quaternion, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1]**2 + q[:, 2]**2), -1, 1)))


def first_three(flags):
    start = np.flatnonzero(flags[:-2] & flags[1:-1] & flags[2:])
    return int(start[0] + 1) if len(start) else None


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    runs = read(REFERENCE)["runs"]
    models = {"official": ROOT / "official_resources/xgoduck_runtime_arduino/python/xgoduck_walk.onnx"}
    for label, run in runs.items():
        models[label], = (ARCHIVE / "checkpoints").glob("*" + run["run_name"] + "/model_4-walk.onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sessions = {k: ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"]) for k,p in models.items()}
    samples, episodes, provenance, joints = [], [], [], []
    for seed in (1001, 1002, 1003):
        initial = {}
        tilts = {}
        baseline_joints = {}
        for label in LABELS:
            d = source(args.replay, runs, seed, label)
            report = read(d / "evaluation.json")
            check = read(d / "verification.json")
            forward = read(d / "forward.json")
            assert check["status"] == "passed" and check["report_sha256"] == sha(d / "evaluation.json")
            assert report["seed"] == seed and report["num_envs"] == 2 and report["step_dt"] == 0.02
            assert report["model_sha256"] == sha(models[label]) == (OFFICIAL_HASH if label == "official" else runs[label]["onnx_sha256"])
            assert forward["command"] == [0.15,0,0]
            data = np.load(d / "forward-trace.npz")
            initial[label] = np.hstack([data["initial_xy"],data["initial_joint_positions"],data["observations"][0,:,:6],data["observations"][0,:,20:34]])
            delta = np.max(np.abs(initial[label] - initial["official"]))
            provenance.append(dict(seed=seed, model=label, run=d.name, weight=report["model_sha256"],
                trace=sha(d / "forward-trace.npz"), video=sha(d / forward["video"]["path"]),
                initial_max_difference=float(delta),
                stop_falls=read(d/"stop.json")["fall_count_excluding_timeouts"],
                stop_steps=[e["steps"] for e in read(d/"stop.json")["episodes"]]))
            tilts[label] = []
            session = sessions[label]
            names = report["model_metadata"]["joint_names"].split(",")
            legs = [i for i,name in enumerate(names) if any(j in name for j in ("hip","knee","ankle"))]
            for env in range(2):
                active = data["active"][:,env]
                def col(key):
                    return data[key][active,env]
                angle = tilt_degrees(col("root_quaternion"))
                tilts[label].append(angle)
                contact = col("contact")
                both = contact.all(axis=1)
                left, right = contact.T
                vx = col("velocity")[:,0]
                obs = col("observations")
                np.testing.assert_allclose(obs[:,48], 0.15, atol=1e-6)
                # Change only the forward command in each saved observation.
                # Re-evaluate the exact network, without advancing physics.
                differences = []
                for x, actual in zip(obs,col("actions")):
                    y = x.copy()
                    y[48] = 0
                    def infer(row):
                        return session.run(None,{session.get_inputs()[0].name:row[None]})[0][0]
                    np.testing.assert_allclose(infer(x),actual,atol=1e-5)
                    differences.append(np.mean(np.abs(infer(y)[legs]-actual[legs])) * float(report["model_metadata"]["action_scale"]))
                qpos = col("joint_positions")
                w,x,y,z = col("root_quaternion").T
                pitch = np.degrees(np.arcsin(np.clip(2*(w*y-z*x),-1,1)))
                roll = np.degrees(np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)))
                dx = col("xy") - data["initial_xy"][env]
                count = len(angle)
                episode = forward["episodes"][env]
                assert count == episode["steps"]
                fall_flags = col("fell_over")
                falls = np.flatnonzero(fall_flags)
                drift = np.linalg.norm(dx[-1])
                off = np.flatnonzero(~both)
                event = None
                if label == "candidate":
                    base = tilts["baseline"][env]
                    common = min(count, len(base))
                    event = first_three(angle[:common]-base[:common] >= 3)
                targets = col("requested_joint_targets")
                if label == "baseline":
                    baseline_joints[env] = (targets, qpos)
                if label == "candidate" and event is not None:
                    b_target, b_pos = baseline_joints[env]
                    for j in legs:
                        joints.append(dict(seed=seed,env=env,joint=names[j],gap_step=event,
                            target_diff_step1_rad=float(targets[0,j]-b_target[0,j]),
                            measured_diff_step1_rad=float(qpos[0,j]-b_pos[0,j]),
                            measured_diff_at_gap_rad=float(qpos[event-1,j]-b_pos[event-1,j])))
                episodes.append(dict(seed=seed, model=label, env=env, steps=count,
                    fall_step=int(falls[0]+1) if len(falls) else None,
                    tilt_gap_3deg_3steps=event, tilt_over_10deg_3steps=first_three(angle>=10),
                    first_non_double_step=int(off[0]+1) if len(off) else None,
                    double_support_steps=int(both.sum()), mean_vx_m_s=float(vx.mean()),
                    displacement_mm=float(1000*drift), max_tilt_deg=float(angle.max()),
                    max_leg_excursion_rad=float(np.ptp(qpos[:,legs],axis=0).max()),
                    command_response_rad=float(np.mean(differences))))
                for i in range(count):
                    samples.append(dict(seed=seed,model=label,env=env,step=i+1,time_s=round((i+1)*0.02,2),
                        vx_m_s=round(float(vx[i]),6),tilt_deg=round(float(angle[i]),4),
                        pitch_deg=round(float(pitch[i]),3),roll_deg=round(float(roll[i]),3),
                        left_knee_rad=round(float(qpos[i,names.index("left_knee")]),5),
                        right_knee_rad=round(float(qpos[i,names.index("right_knee")]),5),
                        left_contact=int(left[i]),right_contact=int(right[i]),fell_over=int(fall_flags[i]),
                        distance_mm=round(float(1000*np.linalg.norm(dx[i])),3)))
    write_csv(args.output/"episodes.csv",episodes)
    write_csv(args.output/"steps.csv",samples)
    write_csv(args.output/"joint-pairs.csv",joints)
    (args.output/"sources.json").write_text(json.dumps(provenance,indent=2)+"\n")


if __name__ == "__main__":
    main()
