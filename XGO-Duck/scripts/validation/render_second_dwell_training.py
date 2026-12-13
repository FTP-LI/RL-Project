"""Render recorded, post-handoff states only. No extra simulation steps."""
import sys,json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import imageio_ffmpeg
import mujoco
from screen_getup_terminal_height_reserve import ROOT,geometry
STAGE="getup-second-dwell-training"
OUT=ROOT/"records/experiments"/STAGE
REPORT=ROOT/"records/reports"/STAGE

def movie(labels,names,title):
    cfg=json.loads((ROOT/"configs/experiments/getup_second_dwell.json").read_bytes())
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model)
    clips=[np.load(OUT/(name+".npz")) for name in labels]
    length=len(clips[0]["poses"])
    cam=mujoco.MjvCamera()
    cam.distance=.55
    cam.elevation=-13
    w,h=320*len(names),448
    file=REPORT/(title+".mp4")
    encoder=imageio_ffmpeg.write_frames(str(file),(w,h),fps=4 if title=="training-samples" else 20,codec="libx264")
    encoder.send(None)
    try:
        with mujoco.Renderer(model,width=304,height=160) as r:
            for t in range(length):
                frame=Image.new("RGB",(w,h),"#14273b")
                draw=ImageDraw.Draw(frame)
                for i,label in enumerate(names):
                    for j,idx in enumerate((0,4)):
                        q=clips[i]["poses"][t,idx]
                        data.qpos[:]=q
                        mujoco.mj_forward(model,data)
                        a,b,c,d=clips[0]["poses"][0,idx,3:7]
                        cam.azimuth=60+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                        cam.lookat[:]=(q[0],q[1],.095)
                        r.update_scene(data,camera=cam)
                        x,y=i*320+8,j*224
                        frame.paste(Image.fromarray(r.render()),(x,y+26))
                        draw.text((x,y+6),f"{label}  |  {['1262 / 109','1263 / 174'][j]}  |  +{20*t} ms",fill="white")
                        text="Full policy control"
                        if t:
                            s=clips[i]["speed"][t-1,idx]
                            ang=clips[i]["tilt"][t-1,idx]
                            text=f"{s:.2f} rad/s  |  tilt {ang:.1f} deg  |  stable {int(clips[i]['stable'][t-1,idx])}"
                        draw.text((x,y+195),text,fill="#ffdf91")
                if t==12:frame.save(REPORT/(title+".png"))
                encoder.send(frame.tobytes())
    finally:encoder.close()
    stream=imageio_ffmpeg.read_frames(str(file))
    meta=next(stream)
    assert meta["size"]==(w,h) and sum(1 for _ in stream)==length
    print(file,length,"decoded frames")
if __name__=="__main__":
    if sys.argv[1]=="pilot":movie(["pilot"],["Pilot"],"preview")
    elif sys.argv[1]=="samples":
        seeds=["6271","6272","6273"]
        movie(["sample-"+s for s in seeds],["Seed "+s for s in seeds],"training-samples")
    else:
        seed=sys.argv[1]
        movie(["parent","control-"+seed,"candidate-"+seed],["Parent","Control "+seed,"Candidate "+seed],"comparison-"+seed)
