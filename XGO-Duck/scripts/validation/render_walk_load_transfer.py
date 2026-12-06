"""Render synchronized forces and recorded camera frames for the first paired scenario."""
import argparse
import importlib.util
import bisect
import csv
import json
from pathlib import Path

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from analyze_walk_load_transfer import data_for
from analyze_baseline_forward_amplitude import video_panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--style-module",type=Path,help="Optional local figure-style kernel.py")
    parser.add_argument("--seed",type=int,choices=(1001,1003),default=1001,
                        help="Recorded environment 0 with an official left toe-off")
    args = parser.parse_args()
    suffix = "" if args.seed==1001 else f"-{args.seed}"
    if args.style_module:
        spec = importlib.util.spec_from_file_location("figure_style",args.style_module)
        style = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(style)
        style.apply_figure_style(sizes=(11,10,9))
    out = args.output
    rows = []
    for name in ("loads.csv", "candidate-loads.csv"):
        with (out/name).open() as f:
            rows.extend(row for row in csv.DictReader(f) if row["seed"]==str(args.seed) and row["env"]=="0")
    joint = json.loads((out/"candidate-plan.json").read_text())["joint"].replace("_"," ")
    labels = {"baseline":"Short-training baseline", "official":"Official reference",
              "knee":"Left knee probe", "candidate":"Left knee + "+joint}
    series = {role:[r for r in rows if r["model"]==role] for role in labels}
    fig, axes = plt.subplots(2, 2, figsize=(9,5.5), sharex=True, sharey=True, layout="constrained")
    for ax,(role,label) in zip(axes.flat, labels.items()):
        window = [r for r in series[role] if -14<=int(r["rel_step"])<=5]
        times = [int(r["rel_step"])*20 for r in window]
        for side,color,style in (("left","#0071ac","-"),("right","#ba4d00","--")):
            ax.plot(times,[float(r[side+"_N"]) for r in window],style,color=color,label=side.capitalize(),lw=2)
        ax.axvline(0,color="0.35",lw=1)
        ax.set_title(label)
        ax.grid(axis="y",alpha=.2)
    axes[0,0].legend()
    fig.supxlabel("Time relative to official left toe-off (ms)")
    fig.supylabel("Upward ground reaction force (N)")
    fig.savefig(out/f"foot-loads{suffix}.png",dpi=160)
    plt.close(fig)
    panels = {role:video_panel(data_for(args.root,args.seed,role)[2]) for role in labels}
    writer = imageio_ffmpeg.write_frames(str(out/f"synchronized-loads{suffix}.mp4"),(640,608),fps=12.5,
                                         codec="libx264",output_params=["-crf","20"])
    writer.send(None)
    anchor = next(int(r["step"]) for r in series["official"] if int(r["rel_step"])==0)
    for step in range(1,101):
        canvas = Image.new("RGB",(640,608),"#152231")
        draw = ImageDraw.Draw(canvas)
        for i,(role,label) in enumerate(labels.items()):
            x,y = (i%2)*320,(i//2)*304
            samples = series[role]
            row = samples[min(step,len(samples))-1]
            times,frames = panels[role]
            t = int(row["step"])*.02
            frame = max(0,bisect.bisect_right(times,t+1e-7)-1)
            canvas.paste(frames[frame],(x,y+20))
            draw.text((x+5,y+2),label,fill="white")
            draw.text((x+5,y+262),f'Step {step}   {20*(step-anchor):+d} ms   image {times[frame]:.2f} s',fill="white")
            status = " END" if step>len(samples) else ""
            draw.text((x+5,y+281),f'L {float(row["left_N"]):.2f} N    R {float(row["right_N"]):.2f} N'+status,fill="#ffda8a")
        writer.send(canvas.tobytes())
    writer.close()
    stream = imageio_ffmpeg.read_frames(str(out/f"synchronized-loads{suffix}.mp4"))
    meta = next(stream)
    assert sum(1 for _ in stream)==100 and meta["fps"]==12.5 and meta["size"]==(640,608)


if __name__=="__main__":
    main()
