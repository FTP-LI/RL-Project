"""Render the same runs on a common step clock and on their own touchdown clock."""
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
from check_landing_delay import HIP,HALF,PARENT,ROOT,sha,touchdown


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("probe",type=Path)
    args=ap.parse_args()
    with (args.out/"motion.csv").open() as f:
        rows=list(csv.DictReader(f))
    cases=(("original","Original / 0",PARENT,0),("full","Full / 0",HIP,0),("half","Half / 0",HALF,0),
           ("success","Original / 1",PARENT,1),("early_end","Early end / 0",args.probe,0))
    fig,axs=plt.subplots(3,2,figsize=(11,8),layout="constrained",sharex="col")
    panels=[]
    for (label,name,root,e),style in zip(cases,("-","--","-.",":","-")):
        data={int(r["step"]):r for r in rows if r["group"]==label}
        orig,=(root/"1003-baseline/records/evaluations").glob("*preflight*")
        folder=orig
        if e:
            folder,=(ROOT/"records/experiments/walk-second-switch/camera/records/evaluations").glob("*preflight*")
        t=np.load(orig/"forward-trace.npz")
        a=touchdown(t,e)+1
        ids=np.unique(np.r_[np.arange(a-14,a+6),np.arange(56,81)])-1
        cam=np.load(folder/"forward-trace.npz")
        np.testing.assert_array_equal(t["contact"][ids,e],cam["contact"][ids,e])
        meta=json.loads((folder/"forward.json").read_text())["video"]
        assert meta["env_index"]==e and sha(folder/meta["path"])==meta["sha256"]
        panels.append((name,a,data,video_panel(folder)))
        for col in (0,1):
            win=range(56,81) if col==0 else range(a-14,a+6)
            for ax,(key,title) in zip(axs[:,col],(("right_mm","Right sole gap (mm)"),("right_N","Right foot load (N)"),("left_center_mm","Left sole center (mm)"))):
                ax.plot([k if col==0 else 20*(k-a) for k in win],[float(data[k][key]) for k in win],style,label=name,lw=1.8)
                ax.set_ylabel(title)
    for col in (0,1):
        for ax in axs[:,col]:
            ax.axvline(73 if col==0 else 0,color=".5",lw=.7)
            ax.grid(axis="y",alpha=.2)
    axs[0,0].legend(fontsize=7,ncol=2)
    axs[-1,0].set_xlabel("Shared control step")
    axs[-1,1].set_xlabel("Time from each right touchdown (ms)")
    fig.savefig(args.out/"two-clocks.png",dpi=150)
    plt.close(fig)
    for mode in ("step","event"):
        ks=range(56,81) if mode=="step" else range(-14,6)
        path=args.out/(mode+"-slow.mp4")
        enc=imageio_ffmpeg.write_frames(str(path),(960,576),fps=12.5,codec="libx264",output_params=["-crf","18"])
        enc.send(None)
        for k in ks:
            canvas=Image.new("RGB",(960,576),"#192634")
            draw=ImageDraw.Draw(canvas)
            for j,(name,a,data,(times,frames)) in enumerate(panels):
                s=k if mode=="step" else a+k
                ix=max(0,bisect.bisect_right(times,s*.02+1e-7)-1)
                x=320*(j%3);y=288*(j//3)
                canvas.paste(frames[ix].crop((72,40,248,172)).resize((288,216),Image.Resampling.LANCZOS),(x+16,y+16))
                r=data[s]
                draw.text((x+5,y+1),f"{name}   #{s}   {20*(s-a):+d}ms",fill="white")
                draw.text((x+5,y+235),f'Right gap {float(r["right_mm"]):+.2f} mm   Right {float(r["right_N"]):.2f} N',fill="#ffda8a")
                draw.text((x+5,y+253),f'Left center {float(r["left_center_mm"]):+.2f} mm',fill="white")
                draw.text((x+5,y+270),f'Camera {times[ix]:.2f}s   sensor {s*.02:.2f}s',fill="#b7cbd8")
            draw.text((655,360),"Shared step" if mode=="step" else "Aligned at right touchdown",fill="white")
            draw.text((655,382),"8x slow motion | 20 ms samples",fill="#b7cbd8")
            enc.send(canvas.tobytes());enc.send(canvas.tobytes())
        enc.close()
        stream=imageio_ffmpeg.read_frames(str(path))
        assert next(stream)["fps"]==12.5 and sum(1 for _ in stream)==2*len(ks)


if __name__=="__main__":
    main()
