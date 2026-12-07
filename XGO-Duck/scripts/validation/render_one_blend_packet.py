"""Align each fixed-world standing transition across both controls and the candidate."""
import csv
import json
import numpy as np
import mujoco
import imageio_ffmpeg
from PIL import Image,ImageDraw
from compare_world216_entry import ROOT, verified
from render_getup_self_contact_physical import Scene,configured,apply_figure_style,plt
from review_roll_landing_net_progress import read_window


def main():
    stage="getup-blend-one-packet"
    out=ROOT/"records/reports"/stage
    node=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]["getup_blend_one_packet"]
    src=verified(ROOT/node["collection"],node["collection_sha256"])
    col=json.loads(src.read_bytes())
    cfg=json.loads(verified(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
    roles=cfg["standing_pair"]["roles"][1:]
    transfers=json.loads(verified(src.parent/"standing-transfer.json",col["standing_transfer_sha256"]).read_bytes())
    packets=json.loads(verified(src.parent/"blend-pause.json",col["blend_pause_sha256"]).read_bytes())
    groups={}; witnesses={};rows=[]
    worlds=(176,677)
    for w in worlds:
        for role in roles:
            es=[e for e in transfers if e["world"]==w and e["role"]==role]
            first=es[0]["first"]
            begin=max(first-4,col["late_control"]+1)
            end=549
            roll=read_window(src.parent,dict(prefix=col["prefix"],role=role,branch=col["branches"][role]),[w],begin,end,("qpos","original_feet","head_contact"))
            groups[w,role]=(first,begin,roll)
            pause=next((e for e in packets if e["role"]==role and e["world"]==w),None)
            if pause and pause["applied"]:
                witnesses[w]=pause["control"]-first
            for e in es:
                rows.append(dict(world=w,role=role,ms=20*(e["control"]-first),control=e["control"],tilt_deg=e["observed_tilt_deg"],
                   left_bw=e["feet_bw"][0],right_bw=e["feet_bw"][1],head=int(e["head"]),
                   applied_pause=int(pause is not None and pause["applied"] and e["control"]==pause["control"])))
    with (out/"matched-support.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    if apply_figure_style:apply_figure_style(sizes=(10,9,8))
    fig,axes=plt.subplots(2,2,figsize=(9,5),layout="constrained")
    for i,w in enumerate(worlds):
        for j,role in enumerate(roles):
            s=[r for r in rows if r["world"]==w and r["role"]==role and r["ms"]<=1200]
            for ax,key in zip(axes[i],("left_bw","right_bw")):
                ax.plot([r["ms"] for r in s],[r[key] for r in s],label=("Original A","Original B","Candidate")[j],lw=1.2)
        for ax,side in zip(axes[i],("left","right")):
            ax.set_title(f"World {w}, {side} foot");ax.set_xlabel("Time from handoff (ms)");ax.set_ylabel("Body weights")
            ax.axhline(.1,color=".45",ls=":",lw=.7)
            if w in witnesses:ax.axvline(witnesses[w]*20,color=".4",ls="--",lw=.8)
    axes[0,0].legend(fontsize=8);fig.savefig(out/"foot-loads.png",dpi=150);plt.close(fig)
    model=Scene(configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model);cam=mujoco.MjvCamera();cam.elevation=-12;cam.distance=.5
    # Full sequence sampled every 40ms, followed by a slower single-packet detail.
    offsets=list(range(0,min(549-g[0] for g in groups.values())+1,2))
    detail=list(range(0,31))
    sequence=[(k,False) for k in offsets]+[(k,True) for k in detail]
    writer=imageio_ffmpeg.write_frames(str(out/"standing-blend.mp4"),(960,432),fps=15,codec="libx264");writer.send(None)
    try:
        with mujoco.Renderer(model,width=304,height=144) as ren:
            for offset,slow in sequence:
                im=Image.new("RGB",(960,432),"#18232e");draw=ImageDraw.Draw(im)
                for i,w in enumerate(worlds):
                    for j,role in enumerate(roles):
                        first,begin,tr=groups[w,role];k=first+offset;idx=k-begin;q=tr["qpos"][idx,0]
                        data.qpos[:]=q;mujoco.mj_forward(model,data)
                        a,b,c,d=tr["qpos"][first-begin,0,3:7]
                        cam.azimuth=90+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                        cam.lookat[:]=(q[0],q[1],.09);ren.update_scene(data,camera=cam)
                        x,y=j*320+5,i*216;im.paste(Image.fromarray(ren.render()),(x,y+22))
                        label=("Original A","Original B","Candidate")[j]
                        draw.text((x,y+4),f"{w}  {label}  {20*offset} ms",fill="white")
                        feet=tr["original_feet"][idx,0];head=tr["head_contact"][idx,0]
                        draw.text((x,y+172),f"L {int(feet[0])}  R {int(feet[1])}  Head {int(head)}   Step {k}",fill="white")
                        paused=role==roles[-1] and witnesses.get(w)==offset
                        draw.text((x,y+190),"Blend paused this packet" if paused else "Detail replay" if slow else "Full sequence",fill="#ffd478" if paused else "white")
                writer.send(im.tobytes())
    finally:writer.close()
    reader=imageio_ffmpeg.read_frames(str(out/"standing-blend.mp4"));metadata=next(reader)
    assert sum(1 for _ in reader)==len(sequence) and metadata["fps"]==15
    (out/"clip.json").write_text(json.dumps(dict(frames=len(sequence),fps=15,worlds=worlds,full_last_ms=20*offsets[-1],detail_last_ms=20*detail[-1])))
    print("Verified",len(sequence),"frames",flush=True)


if __name__=="__main__":main()
