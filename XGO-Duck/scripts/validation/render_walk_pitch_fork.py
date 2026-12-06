"""Show two repeated controls and the single-joint pulse on the same clock."""
import argparse
import csv
from pathlib import Path
import numpy as np
import imageio_ffmpeg
from PIL import Image, ImageDraw


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('report',type=Path)
    args=parser.parse_args()
    folder,=[p.parent for p in args.run.rglob('entries.json')]
    branches=['original-a','original-b','pitch']
    frames=[np.load(folder/(name+'-frames.npz'))['frames'] for name in branches]
    with (args.report/'branches.csv').open() as stream:
        rows={(r['branch'],int(r['step'])):r for r in csv.DictReader(stream) if r['env']=='0'}
    out=args.report/'same-state-slow.mp4'
    enc=imageio_ffmpeg.write_frames(str(out),(960,304),fps=12.5,codec='libx264')
    enc.send(None)
    for step in range(70,90):
        canvas=Image.new('RGB',(960,304),'#192634')
        dr=ImageDraw.Draw(canvas)
        for j,name in enumerate(branches):
            r=rows[name,step]
            x=320*j
            pic=Image.fromarray(frames[j][(step-70)//2])
            canvas.paste(pic.crop((90,50,310,215)).resize((288,216)),(x+16,23))
            dr.text((x+6,5),f'{name}  |  control {step}',fill='white')
            dr.text((x+6,242),f"Left sole minimum: {float(r['left_min_mm']):+.2f} mm",fill='white')
            dr.text((x+6,260),f"Left load: {float(r['left_N']):.2f} N",fill='#ffda8a')
            dr.text((x+6,278),f"Hip angle: {float(r['hip_actual']):+.4f} rad",fill='white')
        enc.send(canvas.tobytes())
        enc.send(canvas.tobytes())
    enc.close()
    reader=imageio_ffmpeg.read_frames(str(out))
    assert next(reader)['fps']==12.5 and sum(1 for _ in reader)==40

if __name__=='__main__':
    main()
