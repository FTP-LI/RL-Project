"""Render the handoff motion from the logged physical states, with synchronized labels."""
import numpy as np
import mujoco,imageio_ffmpeg,json
from PIL import Image,ImageDraw
from review_standing_left_yaw import STAGE,ROOT,OUT,FOCUS,EXP,read
from review_online_second_dwell import rows
from screen_getup_terminal_height_reserve import geometry
from plot_roll_neck_ablation import apply_figure_style,plt
LABELS=["Original A","Original B","Hip yaw"]
def plot(rr,roles):
    apply_figure_style(sizes=(11,10,9))
    fig,ax=plt.subplots(4,3,figsize=(12,10),layout="constrained")
    for i,w in enumerate(FOCUS):
        for name,role,color,ls in zip(LABELS,roles,["#255e89","#b9562d","#007457"],["-","--","-."]):
            for j,field in enumerate(("lead","yaw_rate","tilt_deg")):
                ks=list(range(360,411 if j!=2 else 551))
                sub=[rr[role,w,k] for k in ks]
                y=[float(r["previous_target_rad"])-float(r["angle_rad"]) if j==0 else float(r[field]) for r in sub]
                ax[i,j].plot(ks,y,label=name,color=color,ls=ls,lw=1.5)
        for j,title in enumerate(("Prior target - hip yaw (rad)","Body yaw rate (rad/s)","Trunk tilt (deg)")):
            a=ax[i,j]
            if j==0:a.set_ylabel(f"Case {w}")
            a.axhline(15 if j==2 else 0,color="0.5",ls=":",lw=1)
            if j==2:a.axvline(401,color="0.5",ls=":",lw=1)
            if i==0:a.set_title(title)
            if i==3:a.set_xlabel("State step (20 ms)")
            a.margins(x=.03,y=.10)
            for axis in (a.xaxis,a.yaxis):
                lo,hi=axis.get_view_interval()
                axis.set_ticks([t for t in axis.get_ticklocs() if lo<=t<=hi])
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc="outside upper center",ncols=3)
    fig.set_dpi(145);fig.canvas.draw()
    from matplotlib.text import Text
    boxes=[t.get_window_extent(fig.canvas.get_renderer()) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    assert all(fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max) for b in boxes)
    assert not any(b.overlaps(c) for i,b in enumerate(boxes) for c in boxes[:i])
    fig.savefig(OUT/"response.png",dpi=145);plt.close(fig)

def main():
    cfg=read(ROOT/"configs/experiments/standing_left_yaw.json")
    roles=cfg["standing_pair"]["roles"]
    rr={(r["role"],int(r["world"]),int(r["step"])):r for r in rows(OUT/"trace.csv")}
    plot(rr,roles)
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    m.vis.quality.offsamples=1;m.vis.quality.shadowsize=512
    data=mujoco.MjData(m)
    cam=mujoco.MjvCamera();cam.distance=.53;cam.elevation=-14
    a=np.load(EXP/"poses.npz")["poses"]
    log={(r["role"],int(r["world"])):r for r in rows(OUT/"summary.csv")}
    held={(int(r["world"]),int(r["command"])) for r in rows(OUT/"delivery.csv") if int(r["applied"])}
    steps=[*range(330,360,3),*range(360,431),*range(431,550,4),550]
    dest=OUT/"handoff.mp4"
    writer=imageio_ffmpeg.write_frames(str(dest),(960,896),fps=12,codec="libx264")
    writer.send(None)
    try:
        with mujoco.Renderer(m,width=304,height=160) as render:
            for k in steps:
                frame=Image.new("RGB",(960,896),"#15263a");draw=ImageDraw.Draw(frame)
                for j,role in enumerate(roles):
                    for i,w in enumerate(FOCUS):
                        row=rr[role,w,k];case=log[role,w]
                        q=a[j,k-330,i].copy();q[:2]=0
                        data.qpos[:]=q;mujoco.mj_forward(m,data)
                        cam.lookat[:]=(0,0,.095)
                        b,c,d,e=a[0,0,i,3:7]
                        cam.azimuth=65+np.degrees(np.arctan2(2*(b*e+c*d),1-2*(d*d+e*e)))
                        render.update_scene(data,camera=cam)
                        render.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
                        x,y=8+j*320,i*224
                        frame.paste(Image.fromarray(render.render()),(x,y+24))
                        draw.text((x,y+5),f"{LABELS[j]}   |   case {w}   |   step {k}",fill="white")
                        lead=float(row["previous_target_rad"])-float(row["angle_rad"])
                        draw.text((x,y+186),f"Tilt {float(row['tilt_deg']):.1f} deg   |   yaw {float(row['yaw_rate']):+.2f} rad/s",fill="white")
                        label="Hip yaw correction" if j==2 and (w,k-1) in held else ("Standing policy" if case["entry"] and k>=int(case["entry"]) else "Rising")
                        draw.text((x,y+203),label+"  |  both feet "+row["feet"]+"  |  head "+row["head"],fill="#ffdc87")
                if k in (380,385,390,401):frame.save(OUT/f"step{k}.png")
                writer.send(frame.tobytes())
    finally:writer.close()
    reader=imageio_ffmpeg.read_frames(str(dest));meta=next(reader)
    assert meta["size"]==(960,896) and sum(1 for f in reader)==len(steps)
    (OUT/"clip.json").write_text(json.dumps(dict(sha256=__import__("hashlib").sha256(dest.read_bytes()).hexdigest(),frames=len(steps),fps=12,steps=steps,roles=roles,worlds=FOCUS)))
    print(len(steps),"decoded frames")
if __name__=="__main__":main()
