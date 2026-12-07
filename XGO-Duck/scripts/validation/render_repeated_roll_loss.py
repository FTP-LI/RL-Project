"""Display the 553 roll and landing in all three replays on one physical clock."""
import csv
import json
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from render_getup_self_contact_physical import Scene, configured

ROOT = Path(__file__).resolve().parents[2]
STAGE = "roll-entry-repeated-loss"
ARMS = ("original-a", "original-b", "lateral-median")


def main():
    folder = ROOT / "records/reports" / STAGE
    plan = json.loads((ROOT / "configs/experiments/online_route_with_entry_receipts.json").read_bytes())
    model = Scene(configured(plan).scene, device="cpu").compile()
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation = .57, -12
    poses, metrics = [], []
    for arm in ARMS:
        source = ROOT / "records/evaluations" / STAGE / "selected-repeat" / arm / "paired-motion.npz"
        with np.load(source) as trace:
            poses.append(trace["qpos"][:, 0])
        with (folder / (arm + ".csv")).open() as stream:
            metrics.append({int(r["state"]): r for r in csv.DictReader(stream)})
    # Show the first turn frame by frame and the subsequent hold at a wider interval.
    end = max(max(rows) for rows in metrics)
    steps = sorted(set(range(601, 656)) | set(range(656, end+1, 5)) | {end})
    dest = folder / "world553-roll-and-hold.mp4"
    writer = imageio_ffmpeg.write_frames(str(dest), (960,224), fps=18, codec="libx264")
    writer.send(None)
    try:
        with mujoco.Renderer(model, width=320, height=144) as renderer:
            for step in steps:
                canvas = Image.new("RGB", (960,224), "#142431")
                draw = ImageDraw.Draw(canvas)
                for j, arm in enumerate(ARMS):
                    last = max(metrics[j])
                    row = metrics[j][min(step,last)]
                    pose = poses[j][step-601]
                    w,x,y,z = poses[j][0,3:7]
                    camera.azimuth = 90+np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
                    camera.lookat[:] = (pose[0],pose[1],.10)
                    data.qpos[:] = pose
                    mujoco.mj_forward(model,data)
                    renderer.update_scene(data,camera=camera)
                    col = 320*j
                    canvas.paste(Image.fromarray(renderer.render()),(col,25))
                    draw.text((col+5,5),f"553 | {arm} | step {step}",fill="white")
                    draw.text((col+5,173),f"t = {(step-600)*.02:.2f} s",fill="white")
                    draw.text((col+5,190),f"Score at {min(step,last)}: supported {float(row['supported_deg']):.1f} deg",fill="#ffe09c")
                    draw.text((col+5,206),f"Continuous hold: {row['stable_steps']} / 100",fill="white")
                writer.send(canvas.tobytes())
    finally:
        writer.close()
    reader = imageio_ffmpeg.read_frames(str(dest))
    meta = next(reader)
    assert meta["size"]==(960,224) and sum(1 for _ in reader)==len(steps)
    (folder/"clip.json").write_text(json.dumps(dict(states=steps,fps=18,world=553),indent=2))


if __name__=="__main__":
    main()
