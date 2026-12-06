"""Render measured sole geometry and the actual before/after evaluation videos."""
import argparse
import bisect
import csv
from pathlib import Path
import imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
from analyze_baseline_forward_amplitude import video_panel
from check_second_switch import PARENT


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('replay',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    with (args.out/'aligned.csv').open() as f:
        rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(2,2,figsize=(9,5.5),sharex=True,layout='constrained')
    for e,label in [('0','Reset 0'),('1','Reset 1')]:
        r=[v for v in rows if v['env']==e]
        for ax,(field,ylabel) in zip(axes.flat,[('center_mm','Sole center (mm)'),('lowest_mm','Sole minimum (mm)'),
                ('points','Ground contact points'),('ankle_rad','Measured left ankle (rad)')]):
            ax.plot([int(v['rel_ms']) for v in r],[float(v[field]) for v in r],'.-',label=label)
            ax.axvline(0,color='gray',linewidth=.6)
            ax.set_ylabel(ylabel)
    axes[0,0].legend()
    for ax in axes[1]:
        ax.set_xlabel('Time from right support (ms)')
    fig.savefig(args.out/'sole.png',dpi=160)
    with (args.out/'control.csv').open() as f:
        ctrl=list(csv.DictReader(f))
    panels=[]
    for label,scene in [('parent',PARENT),('pulse',args.replay)]:
        folder,=(scene/'1003-baseline/records/evaluations').glob('*preflight*')
        panels.append((label,video_panel(folder),{int(r['step']):r for r in ctrl if r['group']==label and r['env']=='0'}))
    dest=args.out/'hip-pitch-slow.mp4'
    enc=imageio_ffmpeg.write_frames(str(dest),(640,272),fps=12.5,codec='libx264')
    enc.send(None)
    for step in range(55,88):
        canvas=Image.new('RGB',(640,272),'#192634')
        draw=ImageDraw.Draw(canvas)
        for j,(label,(times,frames),data) in enumerate(panels):
            ix=max(0,bisect.bisect_right(times,step*.02+1e-7)-1)
            x=320*j
            canvas.paste(frames[ix].crop((72,40,248,172)).resize((288,216),Image.Resampling.LANCZOS),(x+16,18))
            draw.text((x+6,2),f'{label}  | seed 1003 / reset 0  | step {step}',fill='white')
            r=data[step]
            draw.text((x+6,236),f"Left {float(r['left_N']):.2f} N   Right {float(r['right_N']):.2f} N",fill='#ffda8a')
            draw.text((x+6,252),f"Left sole minimum {float(r['left_min_mm']):+.2f} mm",fill='white')
        enc.send(canvas.tobytes())
        enc.send(canvas.tobytes())
    enc.close()
    frames=imageio_ffmpeg.read_frames(str(dest))
    assert next(frames)['fps']==12.5 and sum(1 for _ in frames)==66

if __name__=='__main__':
    main()
