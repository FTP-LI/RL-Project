"""Synchronize existing seed-1001 first-episode MP4s by their recorded physics timestamps."""
import argparse
import bisect
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analyze_first_walk_comparison import LABELS, REFERENCE, read, source, tilt_degrees


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    runs = read(REFERENCE)["runs"]
    frames, times, tilt, support = {}, {}, {}, {}
    for label in LABELS:
        root = source(args.replay, runs, 1001, label)
        video = read(root/"forward.json")["video"]
        reader = imageio_ffmpeg.read_frames(str(root/video["path"]), pix_fmt="rgb24")
        size = next(reader)["size"]
        frames[label] = [Image.frombytes("RGB",size,f).resize((384,288),Image.Resampling.LANCZOS) for f in reader]
        times[label] = video["frame_times_seconds"]
        assert len(frames[label]) == len(times[label])
        d = np.load(root/"forward-trace.npz")
        mask = d["active"][:,0]
        tilt[label] = tilt_degrees(d["root_quaternion"][mask,0])
        support[label] = d["contact"][mask,0]
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",18)
    def row(step):
        canvas = Image.new("RGB",(1152,342),(19,30,40))
        draw = ImageDraw.Draw(canvas)
        for j,label in enumerate(LABELS):
            t = step*0.02
            k = bisect.bisect_right(times[label],t+1e-7)-1
            stamp = times[label][k]
            n = round(stamp/0.02)
            canvas.paste(frames[label][k],(384*j,27))
            draw.text((384*j+7,3),f"{label.upper()}   |   t = {stamp:.2f}s",font=font)
            footer = "initial state" if not n else f"step {n}   tilt {tilt[label][n-1]:.1f} deg   L/R " + "/".join(str(int(v)) for v in support[label][n-1])
            if t>times[label][-1]+1e-7:
                footer += "   END"
            draw.text((384*j+7,318),footer,font=font)
        return canvas
    outfile = args.output/"s1001-env0-slow.mp4"
    proc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-y","-f","rawvideo",
        "-pix_fmt","rgb24","-s","1152x342","-r","12.5","-i","-","-c:v","libx264","-crf","23",
        "-pix_fmt","yuv420p","-movflags","+faststart",str(outfile)],stdin=subprocess.PIPE)
    for step in range(101):
        proc.stdin.write(row(step).tobytes())
    proc.stdin.close()
    assert proc.wait()==0
    sheet = Image.new("RGB",(1152,1026))
    for j,step in enumerate((10,42,len(tilt["candidate"]))):
        sheet.paste(row(step),(0,342*j))
    sheet.save(args.output/"s1001-env0-keyframes.jpg",quality=88)


if __name__=="__main__":
    main()
