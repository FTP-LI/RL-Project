"""Render planned and measured body poses at the same elapsed controls after native path selection."""
import json
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image,ImageDraw
from screen_getup_terminal_height_reserve import ROOT,checked,geometry

folder=ROOT/"records/reports/getup-measured-path-dynamics"
node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_dwell_timing"]
cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
data=mujoco.MjData(model)
camera=mujoco.MjvCamera();camera.distance=.53;camera.elevation=-15
runs=[]
for seed in (1262,1263):
    meta=json.loads((folder/f"seed-{seed}.json").read_bytes())
    with np.load(folder/f"seed-{seed}-plan.npz") as z:path=z["planned_qpos"]
    with np.load(folder/f"seed-{seed}-native.npz") as z:
        q=z["qpos"][4::5];a=z["measurements"][4::5]
    start=meta["entry_control"];choose=a[:,0]>=start
    runs.append((meta,path,q[choose],a[choose]))
length=min(len(run[2]) for run in runs)
steps=np.unique(np.r_[np.arange(0,45),np.arange(45,length,3),length-1])
writer=imageio_ffmpeg.write_frames(str(folder/"planned-and-measured.mp4"),(800,448),fps=18,codec="libx264")
writer.send(None)
try:
    with mujoco.Renderer(model,width=392,height=176) as ren:
        for i in steps:
            canvas=Image.new("RGB",(800,448),"#17252e");draw=ImageDraw.Draw(canvas)
            for row,(meta,path,q,trace) in enumerate(runs):
                for col,(label,state) in enumerate((("Planned pose",path[min(i,len(path)-1)]),("Native motors",q[i]))):
                    x,y=400*col,224*row
                    data.qpos[:]=state;mujoco.mj_forward(model,data)
                    camera.lookat[:]=(state[0],state[1],.09)
                    ren.update_scene(data,camera=camera);canvas.paste(Image.fromarray(ren.render()),(x,y+22))
                    draw.text((x+5,y+4),f"Scene {meta['training_world']}   {label}   control {int(trace[i,0])}",fill="white")
                    tilt=np.rad2deg(np.arccos(np.clip(1-2*(state[4]**2+state[5]**2),-1,1)))
                    suffix="" if not col else f"  H {trace[i,3]:.2f}  L {trace[i,4]:.2f}  R {trace[i,5]:.2f} BW"
                    draw.text((x+5,y+201),f"Tilt {tilt:.1f} deg"+suffix,fill="white")
            writer.send(np.asarray(canvas))
finally:
    writer.close()
print("frames",len(steps),flush=True)
