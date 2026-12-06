"""Render sole geometry, ankle measurements and event-aligned camera frames."""
import argparse
import bisect
import csv
import json
import importlib.util
from pathlib import Path
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageDraw
from analyze_baseline_forward_amplitude import video_panel
from check_right_landing import PARENT,touchdown
from replay_first_walk_comparison import ROOT,sha


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--style-module",type=Path,help="Optional figure-style kernel")
    args=ap.parse_args()
    if args.style_module:
        spec=importlib.util.spec_from_file_location("figure_style",args.style_module)
        style=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(style)
        style.apply_figure_style(sizes=(11,10,9))
    out=args.out
    with (out/"effect.csv").open() as f:
        data=list(csv.DictReader(f))
    curves=(("ankle_target","Left ankle target (rad)"),("ankle_actual","Measured left ankle (rad)"),
            ("center_mm","Sole center (mm)"),("tilt_mm","Minimum minus center (mm)"),
            ("minimum_mm","Lowest vertex (mm)"),("left_N","Left foot load (N)"))
    fig,axes=plt.subplots(3,2,figsize=(11,8),layout="constrained",sharex=True)
    for ax,(key,label) in zip(axes.flat,curves):
        for group,e,name,style in (("parent",0,"State 0","-"),("parent",1,"State 1","--"),("probe",0,"State 0 + offset",":")):
            rows=[r for r in data if r["group"]==group and int(r["env"])==e and -30<=int(r["relative"])<=8]
            ax.plot([20*int(r["relative"]) for r in rows],[float(r[key]) for r in rows],style,label=name,lw=2)
        ax.axvspan(-300,0,color=".7",alpha=.15)
        ax.axvline(0,color=".4",lw=1)
        ax.set_ylabel(label)
        ax.grid(axis="y",alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.supxlabel("Time from original right touchdown (ms)")
    fig.savefig(out/"sole-and-ankle.png",dpi=145)
    plt.close(fig)
    orig,=(PARENT/"1003-baseline/records/evaluations").glob("*preflight*")
    cam,=(ROOT/"records/experiments/walk-second-switch/camera/records/evaluations").glob("*preflight*")
    traces=[np.load(f/"forward-trace.npz") for f in (orig,cam)]
    t=traces[0]
    anchors=[touchdown(t,e) for e in (0,1)]
    ks=np.arange(-30,9)
    idx=anchors[1]+ks
    np.testing.assert_array_equal(t["contact"][idx,1],traces[1]["contact"][idx,1])
    assert anchors[1]==touchdown(traces[1],1)
    panels=[]
    for e,f in enumerate((orig,cam)):
        meta=json.loads((f/"forward.json").read_text())["video"]
        assert meta["env_index"]==e and sha(f/meta["path"])==meta["sha256"]
        panels.append(video_panel(f))
    dest=out/"sole-edge-slow.mp4"
    writer=imageio_ffmpeg.write_frames(str(dest),(640,368),fps=12.5,codec="libx264",output_params=["-crf","18"])
    writer.send(None)
    for k in ks:
        img=Image.new("RGB",(640,368),"#192634")
        d=ImageDraw.Draw(img)
        for e,(times,frames) in enumerate(panels):
            i=anchors[e]+k
            r=next(r for r in data if r["group"]=="parent" and int(r["env"])==e and int(r["step"])==i+1)
            ix=max(0,bisect.bisect_right(times,(i+1)*.02+1e-7)-1)
            x=e*320
            img.paste(frames[ix].crop((72,40,248,172)).resize((320,240),Image.Resampling.LANCZOS),(x,22))
            d.text((x+5,3),f"State {e}   step {i+1}   {k*20:+d} ms",fill="white")
            d.text((x+5,264),f'Center {float(r["center_mm"]):+.2f} mm   Min {float(r["minimum_mm"]):+.2f} mm',fill="#ffda8a")
            d.text((x+5,282),f'Left ankle target {float(r["ankle_target"]):+.3f}',fill="white")
            d.text((x+5,299),f'Measured {float(r["ankle_actual"]):+.3f} rad',fill="white")
            d.text((x+5,316),f'Left load {float(r["left_N"]):.2f} N',fill="white")
            d.text((x+5,345),f"Camera {times[ix]:.2f}s   sample {(i+1)*.02:.2f}s",fill="#b7cbd8")
            cx,cy=x+251,307
            d.rectangle((cx-21,cy-28,cx+21,cy+28),outline="white")
            d.text((cx-12,cy-43),"Toe",fill="white")
            d.text((cx-44,cy-4),"Out",fill="white")
            px=cx-float(r["low_outer_mm"])
            py=cy-float(r["low_front_mm"])
            d.ellipse((px-3,py-3,px+3,py+3),fill="#ffad4b")
        for _ in range(2):
            writer.send(img.tobytes())
    writer.close()
    stream=imageio_ffmpeg.read_frames(str(dest))
    meta=next(stream)
    assert meta["fps"]==12.5 and sum(1 for _ in stream)==2*len(ks)


if __name__=="__main__":
    main()
