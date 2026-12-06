"""Audit matched baseline command replays and align videos to physics time."""
import argparse
from bisect import bisect_right
from itertools import groupby
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analyze_first_walk_comparison import read, source, tilt_degrees, write_csv
from replay_first_walk_comparison import REFERENCE, ROOT, sha


def swing_events(contacts):
    # A side identifies the swinging (noncontact) foot. Ignore both-air frames.
    sides = ["left" if r and not l else "right" if l and not r else "" for l, r in contacts]
    swings = []
    for side, items in groupby(enumerate(sides, 1), key=lambda pair: pair[1]):
        steps = [i for i, _ in items]
        if side:
            swings.append((side, steps[0], len(steps)))
    def switch(min_duration):
        valid = [s for s in swings if s[2] >= min_duration]
        return next((b[1] for a,b in zip(valid,valid[1:]) if a[0] != b[0]), None)
    return (swings[0][1] if swings else None), switch(1), switch(2)


def check_pair(old, new, model_hash, seed):
    reports = [read(folder/"evaluation.json") for folder in (old,new)]
    for folder,report in zip((old,new), reports):
        verified = read(folder/"verification.json")
        assert verified["status"] == "passed" and verified["report_sha256"] == sha(folder/"evaluation.json")
        assert report["model_sha256"] == model_hash and report["seed"] == seed
        assert report["num_envs"] == 2 and report["step_dt"] == 0.02 and report["episode_seconds"] == 2
    for key in ("packages","source_sha256","model_metadata","evaluator_sha256","metric_code_sha256"):
        assert reports[0][key] == reports[1][key], key
    # Seed 1001's historical five-command file has three commands AFTER forward.
    protocols = [read(folder/"protocol.json") for folder in (old,new)]
    for proto,speed in zip(protocols,(0.15,0.20)):
        ev = proto["evaluation"]
        commands = ev.pop("commands")
        assert list(commands)[:2] == ["stop","forward"]
        assert commands["stop"] == [0,0,0] and commands["forward"] == [speed,0,0]
        assert ev["development_seed"] == seed
    assert protocols[0] == protocols[1]
    stop = [np.load(folder/"stop-trace.npz") for folder in (old,new)]
    assert set(stop[0].files) == set(stop[1].files)
    # GPU contact dynamics can accumulate small round-off after matching resets.
    # Preserve actual discrepancies in the unchanged stop run as a repeatability check.
    stop_differences = {}
    for key in stop[0].files:
        a,b = stop[0][key],stop[1][key]
        if a.dtype == bool:
            np.testing.assert_array_equal(a,b,err_msg=key)
        else:
            stop_differences[key] = float(np.abs(a-b).max())
    stop_differences["mean_vx_by_env_delta"] = (
        stop[1]["velocity"][:,:,0].mean(axis=0) - stop[0]["velocity"][:,:,0].mean(axis=0)
    ).tolist()
    traces = [np.load(folder/"forward-trace.npz") for folder in (old,new)]
    for key in ("initial_xy","initial_joint_positions"):
        np.testing.assert_array_equal(traces[0][key],traces[1][key])
    obs = [trace["observations"][0] for trace in traces]
    np.testing.assert_array_equal(np.delete(obs[0],48,axis=1),np.delete(obs[1],48,axis=1))
    return traces, stop_differences


def video_panel(folder):
    info = read(folder/"forward.json")["video"]
    reader = imageio_ffmpeg.read_frames(str(folder/info["path"]), pix_fmt="rgb24")
    size = next(reader)["size"]
    frames = [Image.frombytes("RGB",size,frame).resize((320,240),Image.Resampling.LANCZOS) for frame in reader]
    times = info["frame_times_seconds"]
    assert len(frames) == len(times)
    return times, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay",type=Path,help="Output from --baseline-forward-020")
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    runs = read(REFERENCE)["runs"]
    model_hash = runs["baseline"]["onnx_sha256"]
    episodes, steps, checks, panels = [], [], [], []
    for seed in (1001,1002,1003):
        old = source(ROOT/"records/experiments/first-walk-analysis/replay",runs,seed,"baseline")
        new, = (args.replay/f"{seed}-baseline/records/evaluations").glob("*preflight*")
        traces, stop_differences = check_pair(old,new,model_hash,seed)
        checks.append(dict(seed=seed,weight_sha256=model_hash,stop_repeat_max_abs=stop_differences,
                           matched_reset_fields=["initial_xy","initial_joint_positions","60 nonintervention observation fields"],
                           traces_sha256=[sha(p/"forward-trace.npz") for p in (old,new)],
                           videos_sha256=[sha(p/"videos/forward_env0.mp4") for p in (old,new)],runs=[old.name,new.name]))
        for folder,trace,command in zip((old,new),traces,(0.15,0.20)):
            for env in range(2):
                mask = trace["active"][:,env]
                contact = trace["contact"][mask,env]
                velocity = trace["velocity"][mask,env,0]
                angle = tilt_degrees(trace["root_quaternion"][mask,env])
                np.testing.assert_allclose(trace["observations"][mask,env,48],command,atol=1e-7)
                first, switch, stable_switch = swing_events(contact)
                episode = read(folder/"forward.json")["episodes"][env]
                assert episode["steps"] == len(velocity)
                episodes.append(dict(seed=seed,env=env,command=command,steps=len(velocity),
                    outcome=episode["outcome"],double_steps=int(contact.all(axis=1).sum()),
                    first_swing_step=first,first_alternation_step=switch,confirmed_alternation_step=stable_switch,
                    mean_vx=float(velocity.mean()),max_tilt_deg=float(angle.max()),
                    displacement_mm=1000*episode["final_displacement_m"]))
                for i,(vx,(left,right),tilt) in enumerate(zip(velocity,contact,angle),1):
                    steps.append(dict(seed=seed,env=env,command=command,step=i,time_s=i/50,
                        left_contact=int(left),right_contact=int(right),vx_m_s=round(float(vx),7),tilt_deg=round(float(tilt),4)))
                if env == 0:
                    panels.append((seed,command,*video_panel(folder),velocity,contact))
    write_csv(args.output/"episodes.csv",episodes)
    write_csv(args.output/"steps.csv",steps)
    (args.output/"pair-checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
    clip = args.output/"paired-forward-slow.mp4"
    encoder = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-y","-f","rawvideo",
        "-pix_fmt","rgb24","-s","640x810","-r","12.5","-i","-","-c:v","libx264","-crf","23",
        "-pix_fmt","yuv420p","-movflags","+faststart",str(clip)],stdin=subprocess.PIPE)
    for step in range(101):
        canvas = Image.new("RGB",(640,810),(21,30,40))
        draw = ImageDraw.Draw(canvas)
        for j,(seed,cmd,times,images,v,c) in enumerate(panels):
            k = bisect_right(times,step/50+1e-7)-1
            n = round(times[k]*50)
            x,y = (j%2)*320,(j//2)*270
            canvas.paste(images[k],(x,y))
            value = "initial" if not n else f"v {v[n-1]:+.3f}  L/R {int(c[n-1,0])}/{int(c[n-1,1])}"
            draw.text((x+3,y+243),f"{seed}  {cmd:.2f}  #{n}  {value}",font=font)
        encoder.stdin.write(canvas.tobytes())
        if step == 100:
            canvas.save(args.output/"paired-end.jpg",quality=88)
    encoder.stdin.close()
    assert encoder.wait()==0


if __name__ == "__main__":
    main()
