"""Render the archived head-support interval of world 244 with synchronized force readouts."""
import json
import numpy as np
import mujoco,imageio_ffmpeg
from PIL import Image,ImageDraw
from render_disk_roll_lateral_median import ROOT,Scene,configured

def main():
    stage="roll-midturn-neck-ablation-resume"
    out=ROOT/"records/reports"/stage
    cfg=json.loads((ROOT/"configs/experiments/online_route_with_entry_receipts.json").read_bytes())
    panels=[]
    for arm in ("original-a","original-b","zero-neck-offset"):
        source=stage if arm=="zero-neck-offset" else "roll-midturn-solved-loads"
        folder=ROOT/"records/evaluations"/source/"selected-repeat"/arm
        with np.load(folder/"world-244-poses.npz") as z:q=z["qpos"]
        with np.load(folder/"solver-window.npz") as z:
            force=z["normal_bw"][:,244,1];ms=z["elapsed_ms"]
        panels.append((arm,q,force))
    model=Scene(configured(cfg).scene,device="cpu").compile();data=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.elevation=-14;camera.distance=.48
    video=out/"world-244-head-force.mp4"
    encoder=imageio_ffmpeg.write_frames(str(video),(960,320),fps=15,codec="libx264");encoder.send(None)
    times=[*range(20,961,20),*range(500,681,20),*range(980,2001,40),*range(2040,10501,160),10500]
    cap=max(np.max(f) for _,_,f in panels)
    try:
        with mujoco.Renderer(model,width=320,height=160) as renderer:
            for t in times:
                im=Image.new("RGB",(960,320),"#13212e");draw=ImageDraw.Draw(im)
                for n,(arm,q,force) in enumerate(panels):
                    x=n*320;pose=q[t//20-1];w,a,b,c=q[0,3:7]
                    camera.azimuth=90+np.degrees(np.arctan2(2*(w*c+a*b),1-2*(b*b+c*c)))
                    data.qpos[:]=pose;mujoco.mj_forward(model,data)
                    camera.lookat[:]=(pose[0],pose[1],.095);renderer.update_scene(data,camera=camera)
                    im.paste(Image.fromarray(renderer.render()),(x,25));draw.text((x+5,5),f"244 / {arm} / {t} ms",fill="white")
                    draw.text((x+5,190),"Head load / body weight | 381-960 ms",fill="white")
                    points=[(x+8+i*300/(len(ms)-1),290-float(v)*75/cap) for i,v in enumerate(force)]
                    draw.line(points,fill="#70d4cc",width=2)
                    if ms[0]<=t<=ms[-1]:
                        xpos=x+8+(t-ms[0])*300/(len(ms)-1)
                        draw.line((xpos,212,xpos,292),fill="#ffe37b",width=2)
                        draw.text((x+5,298),f"Head load at cursor: {force[t-ms[0]]:.2f} BW",fill="#ffe37b")
                encoder.send(im.tobytes())
    finally:encoder.close()
    dec=imageio_ffmpeg.read_frames(str(video));m=next(dec);assert m["fps"]==15 and sum(1 for _ in dec)==len(times)
    (out/"clip.json").write_text(json.dumps(dict(world=244,frames=len(times),elapsed_ms=times)))
if __name__=="__main__":main()
