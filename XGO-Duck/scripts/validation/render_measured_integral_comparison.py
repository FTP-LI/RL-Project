"""Show both repeated originals and their matched feedback candidate at the same native control."""
import argparse
import json
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from screen_getup_terminal_height_reserve import ROOT, checked, geometry

parser=argparse.ArgumentParser()
parser.add_argument("--standing-ankle",action="store_true")
parser.add_argument("--first-supported",action="store_true")
args=parser.parse_args();ankle=args.standing_ankle;first=args.first_supported
folder=ROOT/"records/reports"/("getup-training-first-supported" if first else "getup-training-standing-ankle" if ankle else "getup-measured-path-integral")
arms=("two-first","two-repeat","first-supported") if first else ("existing-first","existing-repeat","standing-ankle") if ankle else ("no-integral-first","no-integral-repeat","leg-integral")
node = json.loads((ROOT / "project.json").read_bytes())["goal_execution"]["getup_dwell_timing"]
cfg = json.loads(checked(ROOT / node["protocol"], node["protocol_sha256"]).read_bytes())
model = geometry.Scene(geometry.configured(cfg).scene, device="cpu").compile()
data = mujoco.MjData(model)
camera = mujoco.MjvCamera()
camera.distance, camera.elevation = .53, -15
panels = []
for row, seed in enumerate((1262, 1263)):
    for col, arm in enumerate(arms):
        with np.load(folder / f"seed-{seed}-{arm}.npz") as z:
            panels.append((row, col, seed, arm, z["qpos"][4::5], z["measurements"][4::5]))
writer = imageio_ffmpeg.write_frames(str(folder / "matched-feedback.mp4"), (960, 448), fps=18, codec="libx264")
writer.send(None)
try:
    with mujoco.Renderer(model, width=320, height=176) as ren:
        duration=max(len(p[-1]) for p in panels)
        frames=(*range(60),*range(60,duration,3),duration-1) if first else (*range(314,401),*range(401,551,3),550)
        for frame in frames:
            canvas = Image.new("RGB", (960, 448), "#17252e")
            draw = ImageDraw.Draw(canvas)
            for row, col, seed, arm, q, samples in panels:
                control=min(int(samples[-1,0]),int(samples[0,0])+frame) if first else frame
                index = control - int(samples[0, 0])
                a, pose = samples[index], q[index]
                assert int(a[0]) == control
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
                camera.lookat[:] = (pose[0], pose[1], .10)
                ren.update_scene(data, camera=camera)
                x, y = 320 * col, 224 * row
                canvas.paste(Image.fromarray(ren.render()), (x, y + 22))
                draw.text((x+4,y+4),f"{seed}  {arm}  control {control}",fill="white")
                draw.text((x+4,y+202),f"{a[6]:.1f} deg  Head {a[2]:.2f}  L {a[3]:.2f}  R {a[4]:.2f} BW",fill="white")
            writer.send(np.asarray(canvas))
finally:
    writer.close()
