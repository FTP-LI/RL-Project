"""Align an actual standing handoff with the same-world opposite outcome and repeated misses."""
import csv,json
import numpy as np
import mujoco,imageio_ffmpeg
from PIL import Image,ImageDraw
from compare_world216_entry import ROOT,verified
from render_getup_self_contact_physical import Scene,configured,plt,apply_figure_style


def main():
    stage="online_route_with_entry_receipts";n=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage]
    file=verified(ROOT/n["collection"],n["collection_sha256"]);raw=json.loads(file.read_bytes())
    cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes());out=ROOT/"records/reports"/stage.replace("_","-")
    conditions=cfg["sequence"]["controller"];curves={};rows=[];poses={};summary=[]
    for role,b in raw["branches"].items():
        sub=file.parent/role
        events=json.loads(verified(sub/"pivot-journal/live-standing-handoffs.json",b["handoff_sha256"]).read_bytes())
        start={r["world"]:r["control"] for r in events}
        ids=[404,672,677]
        with np.load(verified(sub/"pre-roll-standing.npz",b["standing_sha256"])) as z:
            x=z["actor_input"][:,ids,:6];actual=z["actual_target"][:,ids];modes=z["mode"][450,ids]
        qpos={};contact={}
        for p in b["chunks"]:
            if p["last"]<350 or p["first"]>550:continue
            with np.load(verified(sub/p["file"],p["sha256"])) as z:
                for t,q,h,v in zip(z["control"],z["qpos"][:,ids],z["head_contact"][:,ids],z["foot_contact"][:,ids]):
                    qpos[int(t)]=q;contact[int(t)]=(h,v)
        for i,w in enumerate(ids):
            k0=start[w];series=[];qs=[]
            for k in range(k0-20,551):
                sample=x[k-100,i];tilt=np.degrees(np.arccos(np.clip(-sample[5]/np.linalg.norm(sample[3:6]),-1,1)))
                speed=float(np.linalg.norm(sample[:3]));q=qpos[k][i];h,v=contact[k]
                j=cfg["walking"]["joint_names"].index("head_pitch")
                r=dict(arm=role,world=w,step=k,relative_ms=(k-k0)*20,observed_tilt_deg=float(tilt),observed_speed_rad_s=speed,
                    left=int(v[i,0]),right=int(v[i,1]),head=int(h[i]),trunk_height_mm=float(1000*q[2]),head_pitch_target_rad=float(actual[k-100,i,j]))
                rows.append(r);series.append(r);qs.append(q)
            key=role,w;curves[key]=series;poses[key]=qs
            window=[r for r in series if r["relative_ms"]>=0]
            def first(test):return next((r["relative_ms"] for r in window if test(r)),"")
            summary.append(dict(arm=role,world=w,handoff_step=k0,standing_mode_at_550=int(modes[i]),
                first_speed_above_1_ms=first(lambda r:r["observed_speed_rad_s"]>conditions["observed_angular_speed_max_rad_s"]),
                first_tilt_above_15_ms=first(lambda r:r["observed_tilt_deg"]>conditions["observed_tilt_max_deg"]),
                first_head_contact_ms=first(lambda r:r["head"]==1),tilt_at_handoff_deg=window[0]["observed_tilt_deg"],tilt_at_550_deg=window[-1]["observed_tilt_deg"]))
    for name,items in (("handoff-alignment",rows),("handoff-events",summary)):
        with (out/(name+".csv")).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=items[0]);writer.writeheader();writer.writerows(items)
    if apply_figure_style:apply_figure_style(sizes=(10,9,8))
    fig,axs=plt.subplots(2,1,sharex=True,figsize=(8,5),layout="constrained")
    chosen=[("selected-first",404),("selected-repeat",404),("selected-repeat",677)]
    for role,w in chosen:
        s=curves[role,w]
        for ax,k in zip(axs,("observed_tilt_deg","observed_speed_rad_s")):ax.plot([r["relative_ms"] for r in s],[r[k] for r in s],label=f"{w} / {role}")
    for ax,line in zip(axs,(15,1)):ax.axhline(line,color="0.6",lw=.8);ax.axvline(0,color="0.6",lw=.8)
    axs[0].set_ylabel("Observed tilt (deg)");axs[1].set_ylabel("Angular speed (rad/s)");axs[1].set_xlabel("Time from blend entry (ms)");axs[0].legend(fontsize=8)
    fig.savefig(out/"handoff-alignment.png",dpi=150);plt.close(fig)
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    cam=mujoco.MjvCamera();cam.distance=.5;cam.elevation=-12;cam.type=mujoco.mjtCamera.mjCAMERA_FREE
    path=out/"handoff-alignment.mp4";writer=imageio_ffmpeg.write_frames(str(path),(960,224),fps=12,codec="libx264");writer.send(None)
    length=min(len(curves[k]) for k in chosen)
    try:
        with mujoco.Renderer(model,width=320,height=160) as renderer:
            for i in range(length):
                im=Image.new("RGB",(960,224),"#152533");draw=ImageDraw.Draw(im)
                for col,key in enumerate(chosen):
                    q=poses[key][i];d.qpos[:]=q;mujoco.mj_forward(model,d)
                    w,x,y,z=poses[key][20][3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)));cam.lookat[:]=(q[0],q[1],.08)
                    renderer.update_scene(d,camera=cam);im.paste(Image.fromarray(renderer.render()),(col*320,25));r=curves[key][i]
                    draw.text((col*320+5,5),f"{key[1]} {key[0]} | {r['relative_ms']:+d} ms",fill="white")
                    draw.text((col*320+5,191),f"Tilt {r['observed_tilt_deg']:.1f} deg | Speed {r['observed_speed_rad_s']:.2f} rad/s",fill="white")
                writer.send(im.tobytes())
    finally:writer.close()
    dec=imageio_ffmpeg.read_frames(str(path));meta=next(dec);assert meta["fps"]==12 and sum(1 for _ in dec)==length
    print(summary)


if __name__=="__main__":main()
