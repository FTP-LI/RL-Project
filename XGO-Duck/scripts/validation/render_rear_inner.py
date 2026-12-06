"""Compare three historical events and the one-factor retest using their own clocks."""
import argparse
import bisect
import csv
import json
from pathlib import Path
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageDraw
from analyze_baseline_forward_amplitude import video_panel
from check_rear_inner import PARENT,HIP
from check_right_landing import touchdown
from replay_first_walk_comparison import ROOT,sha


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("probe",type=Path)
    args=ap.parse_args()
    with (args.out/"aligned.csv").open() as f:
        rows=list(csv.DictReader(f))
    cases=(("original","Original / state 0",PARENT,0),("hip","Full offset / state 0",HIP,0),
           ("success","Original / state 1",PARENT,1),("half","Half offset / state 0",args.probe,0))
    fig,axes=plt.subplots(3,2,figsize=(11,8),sharex=True,layout="constrained")
    for (key,title),ax in zip((("center_mm","Sole center (mm)"),("rear_rel_mm","Rear minus center (mm)"),
        ("left_hip_roll_actual","Measured left hip roll (rad)"),("roll_deg","Body roll (deg)"),
        ("left_ankle_actual","Measured left ankle (rad)"),("left_N","Left foot load (N)")),axes.flat):
        for (label,name,_,_),style in zip(cases,("-","--","-.",":")):
            rr=[r for r in rows if r["group"]==label and r["rel"] and -20<=int(r["rel"])<=8]
            ax.plot([20*int(r["rel"]) for r in rr],[float(r[key]) for r in rr],style,label=name,lw=1.8)
        ax.axvline(0,color=".6",lw=.8)
        ax.set_ylabel(title)
        ax.grid(axis="y",alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.supxlabel("Time from each right touchdown (ms)")
    fig.savefig(args.out/"rear-inner.png",dpi=145)
    plt.close(fig)
    with (args.out/"orientation.csv").open() as f:
        attribution=[r for r in csv.DictReader(f) if r["mode"]=="clock" and 57<=int(r["step_a"])<=75]
    fig,ax=plt.subplots(figsize=(8,3.6),layout="constrained")
    for key in ("hip_roll","ankle","trunk_roll","total"):
        ax.plot([int(r["step_a"]) for r in attribution],[float(r[key]) for r in attribution],label=key.replace("_"," "))
    ax.axhline(0,lw=.7,color=".4")
    ax.set(xlabel="Shared control step",ylabel="Change in rear height relative to center (mm)")
    ax.legend(ncol=4,fontsize=8)
    fig.savefig(args.out/"same-clock.png",dpi=145)
    plt.close(fig)
    panels=[]
    ks=range(-20,9)
    for label,name,root,e in cases:
        orig,=(root/"1003-baseline/records/evaluations").glob("*preflight*")
        folder=orig
        if e:
            folder,=(ROOT/"records/experiments/walk-second-switch/camera/records/evaluations").glob("*preflight*")
        trace=np.load(orig/"forward-trace.npz")
        a=touchdown(trace,e)
        assert a is not None
        camera=np.load(folder/"forward-trace.npz")
        idx=a+np.array(list(ks))
        np.testing.assert_array_equal(trace["contact"][idx,e],camera["contact"][idx,e])
        meta=json.loads((folder/"forward.json").read_text())["video"]
        assert meta["env_index"]==e and sha(folder/meta["path"])==meta["sha256"]
        panels.append((a,video_panel(folder),name,{int(r["step"]):r for r in rows if r["group"]==label}))
    dest=args.out/"aligned-touchdowns.mp4"
    enc=imageio_ffmpeg.write_frames(str(dest),(640,608),fps=12.5,codec="libx264",output_params=["-crf","18"])
    enc.send(None)
    for k in ks:
        im=Image.new("RGB",(640,608),"#192634")
        draw=ImageDraw.Draw(im)
        for panel,(a,(times,frames),name,data) in enumerate(panels):
            step=a+k+1
            r=data[step]
            frame=max(0,bisect.bisect_right(times,step*.02+1e-7)-1)
            x=320*(panel%2)
            y=304*(panel//2)
            im.paste(frames[frame].crop((72,40,248,172)).resize((320,224),Image.Resampling.LANCZOS),(x,y+20))
            draw.text((x+4,y+3),f"{name}    #{step}    {20*k:+d}ms",fill="white")
            draw.text((x+4,y+247),f'Center {float(r["center_mm"]):+.2f}  Rear-center {float(r["rear_rel_mm"]):+.2f} mm',fill="#ffda8a")
            draw.text((x+4,y+265),f'Rear {float(r["rear_abs_mm"]):+.2f} mm    Load {float(r["left_N"]):.2f} N',fill="white")
            draw.text((x+4,y+283),f"Camera {times[frame]:.2f}s / sensor {step*.02:.2f}s",fill="#b7cbd8")
        enc.send(im.tobytes())
        enc.send(im.tobytes())
    enc.close()
    stream=imageio_ffmpeg.read_frames(str(dest))
    assert next(stream)["fps"]==12.5 and sum(1 for _ in stream)==2*len(ks)


if __name__=="__main__":
    main()
