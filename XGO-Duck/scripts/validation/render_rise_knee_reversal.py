"""Render the handoff motion from the logged physical states, with synchronized labels."""
import numpy as np
import mujoco,imageio_ffmpeg,json
from PIL import Image,ImageDraw
from review_rise_knee_reversal import STAGE,ROOT,OUT,FOCUS,EXP,read
from review_online_second_dwell import rows
from screen_getup_terminal_height_reserve import geometry
from plot_roll_neck_ablation import apply_figure_style,plt
LABELS=["Original A","Original B","Left knee"]
def plot(rr,roles):
    apply_figure_style(sizes=(11,10,9))
    fig,axes=plt.subplots(2,2,figsize=(10,5.7),layout='constrained')
    for w,ax in zip(FOCUS,axes.flat):
        for j,role in enumerate(roles):
            ks=range(330,551)
            ax.plot(ks,[float(rr[role,w,k]["tilt"]) for k in ks],label=LABELS[j],color=["#2266a5","#c04320","#01866d"][j],ls=["-","--",":"][j])
        ax.axhline(15,color="k",lw=.7,ls=":")
        ax.axvspan(401,550,color="#ccd5dc",alpha=.3)
        ax.set(title=f"Case {w}",ylabel="Trunk tilt (deg)",xlabel="Control step")
        ax.legend(loc='best',fontsize=8)

    fig.savefig(OUT/'response.png',dpi=145)
    plt.close(fig)

def main():
    cfg=read(ROOT/"configs/experiments/rise_knee_reversal.json")
    roles=cfg["standing_pair"]["roles"]
    rr={(r["role"],int(r["world"]),int(r["k"])):r for r in rows(OUT/"timing.csv")}
    plot(rr,roles)
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    m.vis.quality.offsamples=1;m.vis.quality.shadowsize=512
    data=mujoco.MjData(m)
    cam=mujoco.MjvCamera();cam.distance=.53;cam.elevation=-14
    a=np.load(EXP/"poses.npz")["poses"]
    log={(r["role"],int(r["world"])):r for r in rows(OUT/"worlds.csv")}
    applied={(r['role'],int(r['world']),int(r['k'])) for r in rows(OUT/'delivery.csv') if int(r['adjusted'])}
    steps=[*range(330,431),*range(431,550,4),550]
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
                        draw.text((x,y+186),f"Tilt {float(row['tilt']):.1f} deg   |   Head contact {row['head']}",fill="white")
                        label=("After entry" if k>=int(case["entry"]) else "Before entry") if case["entry"] else "Outside planner"
                        if (role,w,k) in applied:label="Knee adjusted"
                        draw.text((x,y+203),label+"  |  Left "+row["left"]+"  |  Right "+row["right"],fill="#ffdc87")
                if k==401:frame.save(OUT/f"step{k}.png")
                writer.send(frame.tobytes())
    finally:writer.close()
    reader=imageio_ffmpeg.read_frames(str(dest));meta=next(reader)
    assert meta["size"]==(960,896) and sum(1 for f in reader)==len(steps)
    (OUT/"clip.json").write_text(json.dumps(dict(sha256=__import__("hashlib").sha256(dest.read_bytes()).hexdigest(),frames=len(steps),fps=12,steps=steps,roles=roles,worlds=FOCUS)))
    print(len(steps),"decoded frames")
if __name__=="__main__":main()
