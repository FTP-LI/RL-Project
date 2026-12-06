"""Render archived event-aligned loads and camera footage for the two parent scenarios."""
import argparse
import bisect
import csv
import importlib.util
import json
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageDraw
from analyze_baseline_forward_amplitude import video_panel
from check_second_switch import PARENT,stages
from replay_first_walk_comparison import sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--style-module",type=Path)
    args=parser.parse_args()
    if args.style_module:
        spec=importlib.util.spec_from_file_location("figure_style",args.style_module)
        style=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(style)
        style.apply_figure_style(sizes=(11,10,9))
    original,=(PARENT/"1003-baseline/records/evaluations").glob("*preflight*")
    second,=(args.camera/"records/evaluations").glob("*preflight*")
    t=np.load(original/"forward-trace.npz")
    replay=np.load(second/"forward-trace.npz")
    names=json.loads((original/"evaluation.json").read_text())["model_metadata"]["joint_names"].split(",")
    j=names.index("right_knee")
    lift=[stages(t,e)[0] for e in (0,1)]
    assert stages(replay,1)==stages(t,1)
    ks=np.arange(-8,34)
    idx=ks+lift[1]
    # Validate the displayed frames against the original phase, even on a non-bitwise GPU replay.
    np.testing.assert_array_equal(t["contact"][idx,1],replay["contact"][idx,1])
    force_err=float(abs(t["foot_force_world"][idx,1,:,2]-replay["foot_force_world"][idx,1,:,2]).max())
    angle_err=float(abs(t["joint_positions"][idx,1]-replay["joint_positions"][idx,1]).max())
    receipts={"replay_max_vertical_force_delta_N":force_err,"replay_max_joint_angle_delta_rad":angle_err,
              "shown_contact_frames_match":True,"recordings":[]}
    fig,axs=plt.subplots(2,2,figsize=(10,6),layout="constrained",sharex=True,sharey="row")
    intervention=args.output/"intervention.csv"
    if intervention.exists():
        with intervention.open() as f:
            rows=[r for r in csv.DictReader(f) if r["env"]=="0"]
        comparison,ca=plt.subplots(2,1,figsize=(8,5),layout="constrained",sharex=True)
        for group,style in (("parent","--"),("probe","-")):
            data=[r for r in rows if r["group"]==group]
            x=[20*int(r["rel_step"]) for r in data]
            for col,color in (("left_N","#1175aa"),("right_N","#bd520a")):
                ca[0].plot(x,[float(r[col]) for r in data],style,color=color,label=f"{group}: {col.split('_')[0]}")
            ca[1].plot(x,[float(r["knee_actual"]) for r in data],style,label=group)
        for ax in ca:
            ax.axvspan(60,340,color=".85",alpha=.4)
            ax.grid(axis="y",alpha=.2)
            ax.legend(ncol=2)
        ca[0].set_ylabel("Foot load (N)")
        ca[1].set_ylabel("Measured right knee (rad)")
        ca[1].set_xlabel("Time from first left toe-off (ms)")
        comparison.savefig(args.output/"probe-effect.png",dpi=155)
        plt.close(comparison)
    panels=[]
    for e,folder in enumerate((original,second)):
        focus=ks+lift[e]
        forces=-t["foot_force_world"][focus,e,:,2]
        for side,label,color,sty in ((0,"Left","#1175aa","-"),(1,"Right","#bd520a","--")):
            axs[0,e].plot(ks*20,forces[:,side],sty,color=color,label=label)
        for key,label,style in (("requested_joint_targets","Target","--"),("joint_positions","Measured","-")):
            axs[1,e].plot(ks*20,t[key][focus,e,j],style,label=label)
        for ax in axs[:,e]:
            ax.axvline(0,color=".5",lw=1)
            ax.axvline(20,color=".5",lw=1,ls=":")
            ax.grid(axis="y",alpha=.2)
        axs[0,e].set_title(f"Initial state {e}")
        obj=json.loads((folder/"forward.json").read_text())["video"]
        assert obj["env_index"]==e and sha(folder/obj["path"])==obj["sha256"]
        panels.append(video_panel(folder))
        receipts["recordings"].append(obj["sha256"])
    axs[0,0].set_ylabel("Foot load (N)")
    axs[1,0].set_ylabel("Right knee angle (rad)")
    for ax in axs[:,0]:
        ax.legend()
    fig.supxlabel("Time from first left toe-off (ms)")
    fig.savefig(args.output/"loads-and-knee.png",dpi=155)
    plt.close(fig)
    path=args.output/"switch-slow.mp4"
    writer=imageio_ffmpeg.write_frames(str(path),(640,320),fps=12.5,codec="libx264",output_params=["-crf","18"])
    writer.send(None)
    for k in ks:
        canvas=Image.new("RGB",(640,320),"#192634")
        draw=ImageDraw.Draw(canvas)
        for e,(times,frames) in enumerate(panels):
            i=lift[e]+k
            step=i+1
            frame=max(0,bisect.bisect_right(times,step*.02+1e-7)-1)
            x=e*320
            zoom=frames[frame].crop((72,40,248,172)).resize((320,240),Image.Resampling.LANCZOS)
            canvas.paste(zoom,(x,22))
            l,r=-t["foot_force_world"][i,e,:,2]
            draw.text((x+6,4),f"State {e}    step {step}    {20*k:+d} ms",fill="white")
            draw.text((x+6,266),f"Left {l:.2f} N      Right {r:.2f} N",fill="#ffd188")
            draw.text((x+6,285),f'Right knee: target {t["requested_joint_targets"][i,e,j]:+.3f}  actual {t["joint_positions"][i,e,j]:+.3f}',fill="white")
            draw.text((x+6,302),f"Camera {times[frame]:.2f} s    sample {step*.02:.2f} s",fill="#b7cbd8")
        for _ in range(2):
            writer.send(canvas.tobytes())
    writer.close()
    stream=imageio_ffmpeg.read_frames(str(path))
    meta=next(stream)
    assert meta["fps"]==12.5 and sum(1 for _ in stream)==2*len(ks)
    (args.output/"camera-check.json").write_text(json.dumps(receipts,indent=2)+"\n")


if __name__=="__main__":
    main()
