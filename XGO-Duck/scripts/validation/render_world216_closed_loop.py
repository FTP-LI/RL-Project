from pathlib import Path
import numpy as np
import csv,json
import mujoco,imageio_ffmpeg
from PIL import Image, ImageDraw
from compare_world216_entry import REPORT,ROOT
from render_getup_self_contact_physical import Scene,configured,plt,apply_figure_style


def main():
    with (REPORT/"world216-closed-loop.csv").open() as f: data=list(csv.DictReader(f))
    if apply_figure_style:apply_figure_style(sizes=(10,9,8))
    fig,axes=plt.subplots(2,1,figsize=(8,5),sharex=True,layout="constrained")
    x=np.arange(1,321)
    for arm,style in (("original","-"),("reference-yaw","--")):
        rows=[r for r in data if r["arm"]==arm]
        for key,color in (("right_bw","#355d92"),("head_bw","#b34e26")):
            axes[0].plot(x,[float(r[key]) for r in rows],style,c=color,label=key.split("_")[0]+" / "+arm)
        axes[1].plot(x,[float(r["yaw_rad"]) for r in rows],style,label=arm)
    axes[0].set_ylabel("Load / body weight");axes[1].set_ylabel("Head yaw (rad)");axes[1].set_xlabel("Time since roll entry (ms)")
    for ax in axes:
        ax.axvline(280,color="0.5",lw=.7);ax.legend(fontsize=8,ncol=2)
    fig.savefig(REPORT/"world216-yaw-load.png",dpi=150);plt.close(fig)
    cfg=json.loads((ROOT/"records/evaluations/live-first-support-full-route/protocol.json").read_bytes())
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    q=np.load(REPORT/"world216-closed-loop-poses.npz")["qpos"]
    cam=mujoco.MjvCamera();cam.type=mujoco.mjtCamera.mjCAMERA_FREE;cam.distance=.52;cam.elevation=-12
    a,b,c,e=q[0,0,3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(a*e+b*c),1-2*(c*c+e*e)))
    path=REPORT/"world216-yaw-slow.mp4"
    movie=imageio_ffmpeg.write_frames(str(path),(640,224),fps=15,codec="libx264");movie.send(None)
    try:
        with mujoco.Renderer(model,width=320,height=160) as renderer:
            for t in range(3,320,4):
                im=Image.new("RGB",(640,224),"#14252f");draw=ImageDraw.Draw(im)
                for x,slot,name in ((0,0,"Original"),(320,2,"Reference yaw | first 20 ms")):
                    pose=q[slot,t];d.qpos[:]=pose;mujoco.mj_forward(model,d);cam.lookat[:]=(pose[0],pose[1],.085)
                    renderer.update_scene(d,camera=cam);im.paste(Image.fromarray(renderer.render()),(x,25))
                    draw.text((x+6,6),f"{name}   {t+1} ms",fill="white")
                    r=data[slot*320+t];draw.text((x+6,192),f"Right foot {float(r['right_bw']):.2f} BW   Head {float(r['head_bw']):.2f} BW",fill="white")
                movie.send(im.tobytes())
    finally:movie.close()
    dec=imageio_ffmpeg.read_frames(str(path));info=next(dec);assert info["fps"]==15 and sum(1 for _ in dec)==80


if __name__=="__main__":main()
