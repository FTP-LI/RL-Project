"""Render measured entry replay poses and solved loads on the same 4-ms clock."""
import argparse
from pathlib import Path
import json

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image,ImageDraw

from screen_getup_terminal_height_reserve import ROOT, checked, geometry


def main(variant="actors"):
    folder=ROOT/"records/reports"/f"getup-training-standing-{variant}"
    last, candidate_label={"actors":("official","Official reference"),"history":("previous-target","Previous target history"),"blend":("twelve-control","12-control blend")}[variant]
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_dwell_timing"]
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    sim=mujoco.MjData(model)
    cam=mujoco.MjvCamera()
    cam.distance=.54
    cam.elevation=-14
    traces=[]
    for name in ("trained-first","trained-repeat",last):
        key=f"seed-1263-{name}"
        with np.load(folder/(key+".npz")) as z:
            poses=z["qpos"]
        samples=np.genfromtxt(folder/(key+".csv"),delimiter=",",names=True)
        assert len(poses)==len(samples)
        traces.append((poses,samples))
    for _,table in traces[1:]:
        np.testing.assert_array_equal(traces[0][1]["control"],table["control"])
    samples=traces[0][1]
    # Keep the full recovery, then slow down the change in support near the clearance intervention.
    step=np.arange(len(samples))
    indices=step[(step%10==0)|((samples["control"]>=425)&(samples["control"]<=455)&(step%3==0))]
    writer=imageio_ffmpeg.write_frames(str(folder/"scene852-handoff.mp4"),(1200,288),fps=20,codec="libx264")
    writer.send(None)
    try:
        with mujoco.Renderer(model,width=396,height=200) as renderer:
            for i in indices:
                canvas=Image.new("RGB",(1200,288),"#19212a")
                draw=ImageDraw.Draw(canvas)
                for side,((poses,table),label) in enumerate(zip(traces,("Original 1","Original 2",candidate_label))):
                    q=poses[i]
                    sim.qpos[:]=q
                    mujoco.mj_forward(model,sim)
                    cam.lookat[:]=(q[0],q[1],.09)
                    renderer.update_scene(sim,camera=cam)
                    x=400*side
                    canvas.paste(Image.fromarray(renderer.render()),(x,25))
                    draw.text((x+8,5),f"{label}   control {int(table['control'][i])}   t={(i+1)*.004:.3f} s",fill="white")
                    draw.text((x+8,232),f"Head {table['head_bw'][i]:.2f} BW   Left {table['left_bw'][i]:.2f} BW   Right {table['right_bw'][i]:.2f} BW",fill="white")
                    draw.text((x+8,254),f"Trunk tilt {table['tilt_deg'][i]:.1f} deg",fill="white")
                writer.send(np.asarray(canvas))
    finally:
        writer.close()
    print("frames",len(indices),"physics_steps",len(samples),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("variant",nargs="?",default="actors",choices=("actors","history","blend"))
    main(parser.parse_args().variant)
