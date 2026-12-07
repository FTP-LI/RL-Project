"""Display the actual standing transfer on the same physical clock in three matched branches."""
from pathlib import Path
import csv
import json
import numpy as np
import mujoco
import imageio_ffmpeg
from PIL import Image,ImageDraw
from render_getup_self_contact_physical import configured,Scene,plt,apply_figure_style
from review_roll_landing_net_progress import read_window


def main():
    name="getup-blend-end-tilt"
    src=Path("records/evaluations")/name
    out=Path("records/reports")/name
    cfg=json.loads((src/"protocol.json").read_bytes())
    col=json.loads((src/"collection.json").read_bytes())
    decision=json.loads((out/"decision.json").read_bytes())
    roles=decision["role_order"][1:]
    with (out/"entry-timing.csv").open() as f:entries=list(csv.DictReader(f))
    by_role={(r["role"],int(r["world"])):r for r in entries}
    candidates=[r for r in entries if r["role"]==roles[-1] and int(r["withheld"])>0]
    candidates.sort(key=lambda r:(int(r["world"]) not in (176,223,677),-int(r["withheld"])))
    worlds=[int(r["world"]) for r in candidates[:2]]
    for w in (223,677):
        if len(worlds)<2 and w not in worlds:worlds.append(w)
    starts=[];traces={}
    for w in worlds:
        origin=min(int(r["first_eligible"]) for r in entries if int(r["world"])==w and r["first_eligible"])
        start=max(col["late_control"]+1,origin-8)
        starts.append(start)
        for role in roles:
            traces[role,w]=read_window(src,dict(prefix=col["prefix"],role=role,branch=col["branches"][role]),[w],start,start+60,
                                    ("qpos","angular_velocity","original_feet"))
    if apply_figure_style:apply_figure_style(sizes=(10,9,8))
    fig,axes=plt.subplots(2,2,figsize=(8.2,5.3),layout="constrained")
    colors=["#336e96","#92724e","#a82d44"]
    for i,(w,start) in enumerate(zip(worlds,starts)):
        for j,(role,color) in enumerate(zip(roles,colors)):
            tr=traces[role,w];q=tr["qpos"][:,0]
            tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
            speed=np.linalg.norm(tr["angular_velocity"][:,0],axis=1)
            label=("Original A","Original B","Candidate")[j]
            for axis,y in zip(axes[i],(tilt,speed)):
                axis.plot(np.arange(start,start+61),y,label=label,color=color,lw=1.3)
                handoff=by_role[role,w]["first_handoff"]
                if handoff and start<=int(handoff)<=start+60:axis.axvline(int(handoff),color=color,ls=":",lw=.8)
        for axis,title in zip(axes[i],("Tilt (degrees)","Speed (rad/s)")):
            axis.set_title(f"World {w} | {title}")
            axis.set_xlabel("Control state")
        axes[i,0].axhline(15,color=".35",ls="--",lw=.7);axes[i,1].axhline(1,color=".35",ls="--",lw=.7)
    axes[0,0].legend(fontsize=8)
    fig.savefig(out/"entry-response.png",dpi=160);plt.close(fig)
    model=Scene(configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model)
    cam=mujoco.MjvCamera();cam.distance=.49;cam.elevation=-16
    path=out/"handoff.mp4"
    writer=imageio_ffmpeg.write_frames(str(path),(960,432),fps=12,codec="libx264");writer.send(None)
    try:
        with mujoco.Renderer(model,height=144,width=304) as renderer:
            for j in range(61):
                frame=Image.new("RGB",(960,432),"#172832");draw=ImageDraw.Draw(frame)
                for i,(w,start) in enumerate(zip(worlds,starts)):
                    for m,role in enumerate(roles):
                        tr=traces[role,w];q=tr["qpos"][j,0]
                        data.qpos[:]=q;mujoco.mj_forward(model,data)
                        a,b,c,d=q[3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                        cam.lookat[:]=(q[0],q[1],.085);renderer.update_scene(data,camera=cam)
                        x,y=320*m+7,216*i
                        frame.paste(Image.fromarray(renderer.render()),(x,y+24))
                        label=("Original A","Original B","Candidate")[m]
                        k=start+j;r=by_role[role,w]
                        entered=bool(r["first_handoff"]) and int(r["first_handoff"])<=k
                        draw.text((x,y+5),f"{label} | World {w}  State {k}",fill="white")
                        draw.text((x,y+173),f"Standing handoff started: {int(entered)}   Feet: {int(tr['original_feet'][j,0].sum())}",fill="white")
                        draw.text((x,y+189),f"Trunk speed: {np.linalg.norm(tr['angular_velocity'][j,0]):.3f} rad/s",fill="white")
                writer.send(frame.tobytes())
    finally:writer.close()
    decoder=imageio_ffmpeg.read_frames(str(path));meta=next(decoder)
    assert sum(1 for _ in decoder)==61 and meta["fps"]==12
    (out/"video-index.json").write_text(json.dumps(dict(worlds=worlds,first_states=starts,frames=61,fps=12)))


if __name__=="__main__":
    main()
