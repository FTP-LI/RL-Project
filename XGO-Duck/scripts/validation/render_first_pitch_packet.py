"""Render matched 4 ms samples; compare the change against both untouched repeats."""
import json
from pathlib import Path
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from render_getup_self_contact_physical import Scene,configured,plt,apply_figure_style


def main():
    root=Path.cwd()
    out=root/"records/reports/getup-first-pitch-packet"
    sources=[json.loads((out/f"world-{w}.json").read_bytes()) for w in (176,404)]
    cfg=json.loads((root/"configs/experiments/getup_first_pitch_packet.json").read_bytes())
    if apply_figure_style:
        apply_figure_style(sizes=(10,9,8))
    fig,axes=plt.subplots(2,2,figsize=(8.5,5.1),layout="constrained",sharex=True)
    colors=["#187093","#ad5b29","#537d42","#34354b"]
    for row,d in enumerate(sources):
        series=np.array([[s["qvel"][3:6] for s in arm["samples"]] for arm in d["trials"]])
        values=np.concatenate([series,np.linalg.norm(series,axis=2)[:,:,None]],axis=2)
        for col in (0,1):
            for i,(c,label) in enumerate(zip(colors,["Roll","Pitch","Yaw","Total"])):
                axes[row,col].plot(np.arange(1,6)*4,1000*(values[2,:,i]-values[col,:,i]),color=c,marker="o",ms=3,label=label)
            axes[row,col].axhline(0,color=".5",lw=.6)
            axes[row,col].set_title(f"World {d['world']} | candidate minus original {'AB'[col]}")
            axes[row,col].set_ylabel("Rate difference (mrad/s)")
            axes[row,col].set_xlabel("Time after command (ms)")
    axes[0,0].legend(ncol=2,fontsize=8)
    fig.savefig(out/"angular-response.png",dpi=160)
    plt.close(fig)
    model=Scene(configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model)
    cam=mujoco.MjvCamera();cam.distance=.49;cam.elevation=-16
    path=out/"matched-packet.mp4"
    enc=imageio_ffmpeg.write_frames(str(path),(960,432),fps=6,codec="libx264");enc.send(None)
    try:
        with mujoco.Renderer(model,height=144,width=304) as renderer:
            for j in range(5):
                frame=Image.new("RGB",(960,432),"#172832");draw=ImageDraw.Draw(frame)
                for row,d in enumerate(sources):
                    for col,arm in enumerate(d["trials"]):
                        sample=arm["samples"][j];q=np.asarray(sample["qpos"])
                        rates=np.asarray(sample["qvel"][3:6])
                        data.qpos[:]=q;mujoco.mj_forward(model,data)
                        a,b,c,e=q[3:7]
                        cam.azimuth=90+np.degrees(np.arctan2(2*(a*e+b*c),1-2*(c*c+e*e)))
                        cam.lookat[:]=(q[0],q[1],.085)
                        renderer.update_scene(data,camera=cam)
                        x=col*320+7;y=row*216
                        frame.paste(Image.fromarray(renderer.render()),(x,y+22))
                        draw.text((x,y+4),f"World {d['world']} | {arm['arm']} | +{4*(j+1)} ms",fill="white")
                        draw.text((x,y+169),f"Roll {rates[0]:+.3f}  Pitch {rates[1]:+.3f}  Yaw {rates[2]:+.3f}",fill="white")
                        draw.text((x,y+187),f"Total {np.linalg.norm(rates):.5f} rad/s",fill="white")
                for _ in range(5):
                    enc.send(frame.tobytes())
    finally:
        enc.close()
    dec=imageio_ffmpeg.read_frames(str(path));meta=next(dec)
    assert sum(1 for _ in dec)==25 and meta["fps"]==6


if __name__=="__main__":
    main()
