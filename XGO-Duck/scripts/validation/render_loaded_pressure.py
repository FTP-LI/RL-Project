"""Show the load-weighted pressure position against COM, aligned to each recording's first confirmed double support."""
import csv,json,hashlib
import numpy as np
import mujoco
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
from figure_style import apply_figure_style
from review_loaded_foot_pressure import OUT,ROOT,geometry,read


def main():
    with (OUT/"loaded-pressure.csv").open() as f:rows=list(csv.DictReader(f))
    with (OUT/"crossing-summary.csv").open() as f:events=list(csv.DictReader(f))
    ref=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/ref["protocol"],ref["protocol_sha256"])
    m=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(m)
    apply_figure_style(font="DejaVu Sans",sizes=(10,9,8))
    fig,axes=plt.subplots(2,2,figsize=(8.3,5.4),layout="constrained",sharex=True,sharey=True)
    tracks=[]
    for j,(w,role) in enumerate((("133","original-a"),("133","original-b"),("174","original-a"),("174","original-b"))):
        ax=axes.flat[j];ev=next(r for r in events if r["world"]==w and r["role"]==role)
        by_time={}
        for r in rows:
            if r["world"]==w and r["role"]==role:by_time.setdefault(int(r["ms"]),[]).append(r)
        samples=[]
        for t,entries in sorted(by_time.items()):
            c=float(entries[0]["com_m"]);bw=[float(r["load_bw"]) for r in entries]
            mean=1000*(np.average([float(r["cop_m"]) for r in entries],weights=bw)-c)
            foot={r["foot"]:1000*(float(r["cop_m"])-c) for r in entries}
            samples.append((t,mean,foot.get("left",np.nan),foot.get("right",np.nan)))
        table=np.asarray(samples)
        for i,label,color in ((2,"Left","#1574a0"),(3,"Right","#4a914a"),(1,"Both feet","#302f34")):
            ax.plot(table[:,0],table[:,i],label=label,lw=1.35,color=color)
        ax.axhline(0,color="#888",lw=.65);ax.axvline(float(ev["first_mesh_cross_ms"]),color="#ac532e",ls=":",lw=1.1)
        ax.set_title(f"Scene {w} / repeat {role[-1].upper()}")
        if j%2==0:ax.set_ylabel("Pressure ahead of COM (mm)")
        if j>=2:ax.set_xlabel("Time from double support (ms)")
        ax.set_xlim(0,660)
        case=OUT/role/f"seed-{ev['seed']}-world-{w}"
        with np.load(case/"transfer.npz") as z:q=z["qpos"];a=z["measurements"]
        valid=(a[:,0]>=300)&(a[:,3]<=.01)&(a[:,4:6].min(1)>=.1)&(abs(a[:,6]-.139158)<=.02)&(a[:,7]<=15)
        start=np.flatnonzero(np.convolve(valid.astype(int),np.ones(5,int),"valid")==5)[0]+4
        tracks.append((w,role[-1].upper(),q[start:],a[start:],dict((int(row[0]),row[1]) for row in samples)))
    axes[0,0].legend(fontsize=8);fig.savefig(OUT/"pressure-margin.png",dpi=240);plt.close(fig)
    path=OUT/"first-support-pressure.mp4"
    writer=imageio_ffmpeg.write_frames(str(path),(832,512),fps=15,codec="libx264");writer.send(None)
    camera=mujoco.MjvCamera();camera.distance=.49;camera.elevation=-12;camera.azimuth=85
    times=range(0,801,12)
    try:
        with mujoco.Renderer(m,height=174,width=400) as ren:
            for ms in times:
                im=Image.new("RGB",(832,512),"#18272d");draw=ImageDraw.Draw(im)
                for j,(w,repeat,q,a,values) in enumerate(tracks):
                    k=ms//4;d.qpos[:]=q[k];mujoco.mj_forward(m,d);camera.lookat[:]=[*q[k,:2],.10]
                    ren.update_scene(d,camera=camera);x=8+416*(j%2);y=6+256*(j//2)
                    draw.text((x,y),f"Scene {w} / repeat {repeat}    {ms} ms",fill="white")
                    im.paste(Image.fromarray(ren.render()),(x,y+20))
                    pressure=f"{values[ms]:+.1f} mm" if ms in values else "outside head-free interval"
                    draw.text((x,y+198),f"Pressure ahead of COM: {pressure}",fill="white")
                    draw.text((x,y+218),f"Head {a[k,3]:.2f}   Left {a[k,4]:.2f}   Right {a[k,5]:.2f} BW",fill="white")
                writer.send(im.tobytes())
    finally:writer.close()
    frames=imageio_ffmpeg.read_frames(str(path));meta=next(frames)
    assert meta["fps"]==15 and sum(1 for _ in frames)==len(times)
    (OUT/"video-check.json").write_text(json.dumps(dict(frames=len(times),fps=15,first_ms=0,last_ms=times[-1],sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":main()
