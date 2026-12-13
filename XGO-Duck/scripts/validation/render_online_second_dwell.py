"""Read-only synchronized playback from physical states. No interpolation across contact events."""
import numpy as np
import mujoco,imageio_ffmpeg
from PIL import Image,ImageDraw
from review_online_second_dwell import STAGE,ROOT,OUT,rows,FOCUS,read
from screen_getup_terminal_height_reserve import geometry

def main():
    cfg=read(ROOT/"configs/experiments/online_second_dwell_route.json")
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    m.vis.quality.offsamples=1
    m.vis.quality.shadowsize=512
    data=mujoco.MjData(m)
    cam=mujoco.MjvCamera()
    cam.distance=.52;cam.elevation=-14
    a=np.load(ROOT/"records/experiments"/STAGE/"focus.npz")["poses"]
    traces=rows(OUT/"focus-trace.csv")
    cases=rows(OUT/"focus.csv")
    steps=[*range(101,161,6),*range(161,191,2),*range(191,311,10),*range(311,429,2),*range(429,550,6),550,560,570,580,590,600]
    assert steps==sorted(set(steps)) and {175,401,550,600}<=set(steps)
    dest=OUT/"focus.mp4"
    writer=imageio_ffmpeg.write_frames(str(dest),(960,448),fps=15,codec="libx264")
    writer.send(None)
    try:
        with mujoco.Renderer(m,width=304,height=160) as render:
            for k in steps:
                frame=Image.new("RGB",(960,448),"#15263a")
                draw=ImageDraw.Draw(frame)
                for j,n in enumerate(("Saved comparison","Live A","Live B")):
                    for i,w in enumerate(FOCUS):
                        case=cases[j*2+i]
                        row=traces[(j*2+i)*500+k-101]
                        assert int(row["control"])==k and int(row["world"])==w
                        q=a[j,k-101,i].copy()
                        q[:2]=0
                        data.qpos[:]=q
                        mujoco.mj_forward(m,data)
                        cam.lookat[:]=(0,0,.095)
                        b,c,d,e=a[j,449,i,3:7]
                        cam.azimuth=65+np.degrees(np.arctan2(2*(b*e+c*d),1-2*(d*d+e*e)))
                        render.update_scene(data,camera=cam)
                        x,y=8+j*320,i*224
                        frame.paste(Image.fromarray(render.render()),(x,y+24))
                        draw.text((x,y+5),f"{n}   |   case {w}   |   step {k}",fill="white")
                        draw.text((x,y+186),f"Tilt {float(row['tilt_deg']):.2f} deg   |   speed {float(row['speed_rad_s']):.2f} rad/s",fill="white")
                        label="Before screening" if k<175 else "No planned path" if case["selected"]=="0" else "Path selected"
                        if case["skip_control"] and k>=int(case["skip_control"]):label=f"Wait shortened {case['skip_ms']} ms"
                        draw.text((x,y+203),label+"   |   stable "+row["stable"],fill="#ffdc87")
                if k in (175,401):frame.save(OUT/f"step-{k}.png")
                writer.send(frame.tobytes())
    finally:writer.close()
    reader=imageio_ffmpeg.read_frames(str(dest));meta=next(reader)
    assert meta["size"]==(960,448) and sum(1 for f in reader)==len(steps)
    print(len(steps),"decoded frames")
if __name__=="__main__":main()
