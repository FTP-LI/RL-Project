"""Check that only the frozen target channel was overridden, score outcomes and render aligned replay."""
import argparse
from bisect import bisect_right
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from analyze_first_reference_step import BASE,BASE_HASH,OFFICIAL_HASH,load_run,matched_reset
from analyze_baseline_forward_amplitude import swing_events,video_panel
from analyze_first_walk_comparison import read,write_csv,tilt_degrees
from replay_first_walk_comparison import sha
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("probe",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    plan_path=args.output/"probe-plan.json"
    plan=read(plan_path)
    duration=plan["duration_steps"]
    episodes,panels,delivery=[],[],[]
    for seed in (1001,1002,1003):
        br,b,bd=load_run(BASE,seed,"baseline",BASE_HASH)
        rr,r,rd=load_run(args.reference,seed,"official",OFFICIAL_HASH)
        pr,p,pd=load_run(args.probe,seed,"baseline",BASE_HASH)
        assert pr["first_step_probe"]["plan_sha256"]==sha(plan_path)
        matched_reset(b,p,br,pr)
        names=pr["model_metadata"]["joint_names"].split(",")
        j=names.index(plan["joint"])
        target=p["requested_joint_targets"]
        raw=p["policy_joint_targets"]
        np.testing.assert_array_equal(np.delete(target,j,axis=2),np.delete(raw,j,axis=2))
        np.testing.assert_array_equal(target[duration:],raw[duration:])
        np.testing.assert_array_equal(target[:duration,:,j],r["requested_joint_targets"][:duration,:,j])
        stop=np.load(pd/"stop-trace.npz")
        np.testing.assert_array_equal(stop["requested_joint_targets"],stop["policy_joint_targets"])
        for env in range(2):
            mask = r["active"][:,env]
            lift,_,_ = swing_events(r["contact"][mask,env])
            # Without a reference toe-off, compare at release of the override.
            step = lift or duration
            i = step-1
            assert all(t["active"][i,env] for t in (r,b,p))
            row = dict(seed=seed,env=env,step=step,anchor="lift" if lift else "end_of_override",
                       override_active=int(step<=duration))
            for label,t in (("base",b),("ref",r),("probe",p)):
                row[label+"_target_rad"] = float(t["requested_joint_targets"][i,env,j])
                row[label+"_angle_rad"] = float(t["joint_positions"][i,env,j])
                z = t["foot_positions"][:,env,0,2]
                row[label+"_foot_rise_mm"] = float((z[i]-z[0])*1000)
                row[label+"_left_contact"] = int(t["contact"][i,env,0])
            row["base_knee_error_rad"] = abs(row["base_angle_rad"]-row["ref_angle_rad"])
            row["probe_knee_error_rad"] = abs(row["probe_angle_rad"]-row["ref_angle_rad"])
            delivery.append(row)
        for label,t,folder in (("baseline",b,bd),("reference",r,rd),("probe",p,pd)):
            for env in range(2):
                active=t["active"][:,env]
                c=t["contact"][active,env]
                lift,alt,confirmed=swing_events(c)
                result=read(folder/"forward.json")["episodes"][env]
                z=t["foot_positions"][active,env,:,2]
                height=None
                if lift:
                    foot=1 if c[lift-1,0] else 0
                    height=float(1000*(z[lift-1,foot]-z[0,foot]))
                episodes.append(dict(seed=seed,env=env,model=label,lift=lift,alternation=alt,confirmed_alternation=confirmed,
                    lift_height_change_mm=height,outcome=result["outcome"],steps=result["steps"],
                    mean_vx=float(t["velocity"][active,env,0].mean()),max_tilt_deg=float(tilt_degrees(t["root_quaternion"][active,env]).max())))
            if seed==1001:
                times,images=video_panel(folder)
                panels.append((label,times,images,t["contact"][:,0],t["joint_positions"][:,0,j]))
    write_csv(args.output/"knee-delivery.csv",delivery)
    write_csv(args.output/"outcomes.csv",episodes)
    anchor=next(e["lift"] for e in episodes if e["seed"]==1001 and e["env"]==0 and e["model"]=="reference")
    assert anchor
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
    clip=args.output/"first-lift-slow.mp4"
    enc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),"-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
        "-s","960x318","-r","12.5","-i","-","-c:v","libx264","-crf","21","-pix_fmt","yuv420p","-movflags","+faststart",str(clip)],stdin=subprocess.PIPE)
    sheet=Image.new("RGB",(960,3*318))
    milestones=[anchor-1,anchor,anchor+4]
    for step in range(101):
        canvas=Image.new("RGB",(960,318),(22,32,44))
        d=ImageDraw.Draw(canvas)
        for i,(label,times,imgs,c,angle) in enumerate(panels):
            k=bisect_right(times,step*.02+1e-7)-1
            x=i*320
            canvas.paste(imgs[k],(x,25))
            d.text((x+4,3),f"{label.upper()}  |  image #{round(times[k]*50)}",font=font)
            d.text((x+4,267),f"trace #{step}    lift clock {(step-anchor)*20:+d} ms",font=font)
            if 0<step<=len(angle):
                d.text((x+4,291),f"L/R {int(c[step-1,0])}/{int(c[step-1,1])}    knee {angle[step-1]:+.3f} rad",font=font)
        enc.stdin.write(canvas.tobytes())
        if step in milestones:
            sheet.paste(canvas,(0,318*milestones.index(step)))
    enc.stdin.close()
    assert enc.wait()==0
    sheet.save(args.output/"first-lift-keyframes.jpg",quality=89)
    reader=imageio_ffmpeg.read_frames(str(clip))
    info=next(reader)
    assert info["size"]==(960,318) and info["fps"]==12.5 and sum(1 for _ in reader)==101


if __name__=="__main__":
    main()
