"""Draw and decode the synchronized motion for the archived run and both native replays."""
import csv,json
import numpy as np
import mujoco,imageio_ffmpeg
from PIL import Image,ImageDraw
from compare_world216_entry import ROOT,verified
from render_getup_self_contact_physical import Scene,configured,plt,apply_figure_style


def main():
    out=ROOT/"records/reports/recorded-entry-native-return"
    with (out/"world216-native-traces.csv").open() as f:rows=list(csv.DictReader(f))
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"];groups=[]
    for stage,role,title in (("live_first_support_full_route","selected-first","Archived return"),("recorded_entry_native_return","selected-first","Native replay A"),("recorded_entry_native_return","selected-repeat","Native replay B")):
        n=nodes[stage];f=verified(ROOT/n["collection"],n["collection_sha256"]);c=json.loads(f.read_bytes())
        if role not in c["branches"]:continue
        frames={}
        for p in c["branches"][role]["chunks"]:
            if p["last"]<600:continue
            with np.load(verified(f.parent/role/p["file"],p["sha256"])) as z:
                ticks=z["control"];poses=z["qpos"][:,216]
                frames.update((int(t),v.copy()) for t,v in zip(ticks,poses) if 600<=t<=709)
        trace={int(r["control"]):r for r in rows if r["source"]==stage and r["arm"]==role}
        if stage=="recorded_entry_native_return" and role=="selected-repeat" and 600 in frames:frames[600]=groups[1][1][600]
        if trace:groups.append((title,frames,trace))
    assert len(groups)>=2
    cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
    if apply_figure_style:apply_figure_style(sizes=(10,9,8))
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(7.5,5),layout="constrained")
    for title,_,series in groups:
        for ax,key in zip(axes,("angle_deg","supported_deg")):ax.plot(list(series),[float(r[key]) for r in series.values()],label=title)
    axes[0].set_ylabel("Geometric rotation (deg)");axes[1].set_ylabel("Supported rotation (deg)");axes[1].set_xlabel("Control step")
    axes[0].legend(fontsize=8);axes[1].axhline(330,color="0.5",lw=.7);fig.savefig(out/"native-turn.png",dpi=150);plt.close(fig)
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    cam=mujoco.MjvCamera();cam.distance=.5;cam.elevation=-12;cam.type=mujoco.mjtCamera.mjCAMERA_FREE
    steps=sorted(set.intersection(*(set(g[1]) for g in groups)))
    size=(320*len(groups),224);path=out/"native-roll-return.mp4"
    writer=imageio_ffmpeg.write_frames(str(path),size,fps=12,codec="libx264");writer.send(None)
    try:
        with mujoco.Renderer(model,width=320,height=160) as renderer:
            for k in steps:
                im=Image.new("RGB",size,"#152533");draw=ImageDraw.Draw(im)
                for j,(title,frames,series) in enumerate(groups):
                    q=frames[k];d.qpos[:]=q;mujoco.mj_forward(model,d)
                    w,x,y,z=frames[600][3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
                    cam.lookat[:]=(q[0],q[1],.08);renderer.update_scene(d,camera=cam)
                    im.paste(Image.fromarray(renderer.render()),(320*j,25));r=series[k]
                    draw.text((320*j+5,5),f"{title} | World 216 | Step {k}",fill="white")
                    draw.text((320*j+5,192),f"Rotation {float(r['angle_deg']):.1f} deg  Supported {float(r['supported_deg']):.1f} deg",fill="white")
                writer.send(im.tobytes())
    finally:writer.close()
    dec=imageio_ffmpeg.read_frames(str(path));info=next(dec);assert info["fps"]==12 and sum(1 for _ in dec)==len(steps)
    print(len(steps),size)


if __name__=="__main__":main()
