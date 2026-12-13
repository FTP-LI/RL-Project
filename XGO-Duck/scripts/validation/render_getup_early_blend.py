"""Show the two unresolved supine cases with a common physical clock and the actual entry times."""
import csv
import json
from pathlib import Path
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from render_getup_self_contact_physical import Scene, configured, plt
from review_roll_landing_net_progress import read_window
from classify_online_roll_failures import ROOT, checked
from plot_roll_neck_ablation import apply_figure_style

STAGE = "getup-standing-early-blend"
WORLDS = [176, 677]
LABELS = ["Original A", "Original B", "Earlier blend"]
OUT = ROOT/"records/reports"/STAGE


def collect(first_plot=355):
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][STAGE.replace("-","_")]
    path=checked(ROOT/node["collection"],node["collection_sha256"])
    meta=json.loads(path.read_bytes())
    cfg=json.loads(checked(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    roles=cfg["standing_pair"]["roles"][1:]
    with (OUT/"first-packet.csv").open() as f:
        onset={(r["role"],int(r["world"])):int(r["start"]) for r in csv.DictReader(f)}
    journal=json.loads(checked(path.parent/"settled-leg-adjustment.json",meta["adjustment_sha256"]).read_bytes())
    loads={(r["role"],r["control"],r["world"]):r for r in journal}
    # The common trajectory ends at the restored state. The next state follows the first new command.
    def window(role,lo,hi):
        record=dict(prefix=meta["prefix"],role=role,branch=meta["branches"][role])
        return read_window(path.parent,record,WORLDS,lo,hi,("qpos","head_contact","angular_velocity","original_feet"))
    fork=meta["late_control"]
    common=window(roles[0],175,fork)
    traces={}
    rows=[]
    for role in roles:
        own=window(role,fork+1,600)
        tr={key:np.concatenate((common[key],own[key])) for key in common}
        traces[role]=tr
        for i,w in enumerate(WORLDS):
            q=tr["qpos"][:,i]
            tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
            for k in range(first_plot,550):
                packet=loads[roles[0] if k<fork else role,k,w]
                rows.append(dict(role=role,world=w,control=k,relative_ms=20*(k-fork),blend_start=onset.get((role,w)),
                                 tilt_deg=tilt[k-175],speed_rad_s=np.linalg.norm(tr["angular_velocity"][k-175,i]),
                                 head_bw=packet["head_bw"],left_bw=packet["foot_load_bw"][0],right_bw=packet["foot_load_bw"][1]))
    with (OUT/"blend-response.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    return cfg,roles,onset,traces,rows


def draw(roles,rows):
    apply_figure_style(sizes=(11,10,9))
    fig,axes=plt.subplots(2,2,figsize=(10,5.8),layout="constrained")
    for i,w in enumerate(WORLDS):
        for j,role in enumerate(roles):
            subset=[r for r in rows if r["world"]==w and r["role"]==role and r["control"]<=425]
            for ax,key,title,unit in zip(axes[i],("head_bw","speed_rad_s"),("Head support","Trunk angular speed"),("Force / body weight","Speed (rad/s)")):
                ax.plot([r["control"] for r in subset],[r[key] for r in subset],
                        color=("#276589","#c3741c","#743477")[j],ls=("-","--","-.")[j],label=LABELS[j])
                ax.set(title=f"World {w} | {title}",ylabel=unit)
                if i==1:ax.set_xlabel("Control step (20 ms)")
        axes[i,1].axhline(1.,color="#616161",lw=.9,ls=":",label="Hold limit")
        for ax in axes[i]:
            ax.axvline(401,color="#777777",ls=":",lw=1.)
            ax.set_ylim(bottom=0)
    axes[0,0].set_ylim(top=max(.2,axes[0,0].get_ylim()[1]*1.35))
    axes[0,0].legend(loc="upper center",ncol=3,fontsize=8)
    # Only visible ticks are drawn. Locators also create labels outside the view limits.
    for ax in axes.flat:
        for axis in (ax.xaxis,ax.yaxis):
            lo,hi=axis.get_view_interval()
            axis.set_ticks([t for t in axis.get_ticklocs() if lo<=t<=hi])
    fig.set_dpi(145)
    fig.canvas.draw()
    from matplotlib.text import Text
    boxes=[t.get_window_extent(fig.canvas.get_renderer()) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    assert all(fig.bbox.contains(*b.min) and fig.bbox.contains(*b.max) for b in boxes)
    assert not any(b.overlaps(c) for i,b in enumerate(boxes) for c in boxes[:i])
    fig.savefig(OUT/"blend-response.png",dpi=145)
    plt.close(fig)


def render(cfg,roles,onset,traces,delivery=None,slow_start=355):
    model=Scene(configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model)
    cam=mujoco.MjvCamera()
    cam.distance=.53
    cam.elevation=-15
    steps=[*range(175,slow_start,5),*range(slow_start,426),*range(426,550,4),*range(550,601,5)]
    path=OUT/"same-start.mp4"
    encoder=imageio_ffmpeg.write_frames(str(path),(960,416),fps=15,codec="libx264")
    encoder.send(None)
    try:
        with mujoco.Renderer(model,width=304,height=144) as renderer:
            for k in steps:
                frame=Image.new("RGB",(960,416),"#15232f")
                draw=ImageDraw.Draw(frame)
                for j,role in enumerate(roles):
                    tr=traces[role]
                    for i,w in enumerate(WORLDS):
                        q=tr["qpos"][k-175,i]
                        data.qpos[:]=q
                        mujoco.mj_forward(model,data)
                        a,b,c,d=tr["qpos"][365-175,i,3:7]
                        cam.azimuth=90+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                        cam.lookat[:]=(q[0],q[1],.085)
                        renderer.update_scene(data,camera=cam)
                        x,y=8+320*j,208*i
                        frame.paste(Image.fromarray(renderer.render()),(x,y+23))
                        draw.text((x,y+5),f"{w} | {LABELS[j]} | step {k}",fill="white")
                        speed=np.linalg.norm(tr["angular_velocity"][k-175,i])
                        head=int(tr["head_contact"][k-175,i])
                        feet=int(tr["original_feet"][k-175,i].sum())
                        draw.text((x,y+170),f"Head {head}  Feet {feet}  Speed {speed:.2f} rad/s",fill="white")
                        start=onset.get((role,w),601)
                        caption=f"Blend starts at {start}   {20*(k-start):+d} ms"
                        color="#ffda76" if k>=start else "#b5c7da"
                        if delivery is not None:
                            first=delivery.get(w)
                            caption="No changed packet" if first is None else f"First change {first}   {20*(k-first):+d} ms"
                            if j<2:
                                caption="Reference | "+caption
                            elif first is not None:
                                caption=("SENT | " if k in delivery[w,"ticks"] else "Test | ")+caption
                                color="#86ffb3" if k in delivery[w,"ticks"] else "#ffda76"
                        draw.text((x,y+187),caption,fill=color)
                encoder.send(frame.tobytes())
    finally:
        encoder.close()
    decoder=imageio_ffmpeg.read_frames(str(path))
    meta=next(decoder)
    assert meta["fps"]==15 and sum(1 for _ in decoder)==len(steps)
    (OUT/"clip.json").write_text(json.dumps(dict(worlds=WORLDS,frames=len(steps),fps=15,steps=steps)))


if __name__=="__main__":
    cfg,roles,onset,traces,rows=collect()
    draw(roles,rows)
    render(cfg,roles,onset,traces)
