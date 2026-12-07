"""Compare measured pitch, right hip tracking and standing completion for the three fixed misses."""
import csv
import json
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image,ImageDraw
from render_getup_self_contact_physical import configured, Scene, apply_figure_style, plt
from compare_world216_entry import ROOT,verified
from roll_metrics import rotation


def main(stage="getup-supported-pitch-damping"):
    out=ROOT/"records/reports"/stage
    n=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][stage.replace("-","_")]
    path=verified(ROOT/n["collection"],n["collection_sha256"]);col=json.loads(path.read_bytes())
    cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
    transfers=json.loads(verified(path.parent/"standing-transfer.json",col["standing_transfer_sha256"]).read_bytes())
    with (out/"corrected-targets.csv").open() as f:
        dose={(int(e["world"]),int(e["control"])):float(e["signed_right_hip_change_rad"]) for e in csv.DictReader(f)}
    worlds=[176,223,677];roles=cfg["standing_pair"]["roles"][1:];traces={};poses={}
    joint=cfg["walking"]["joint_names"].index("right_hip_pitch");address=col["qpos_joint_addresses"][joint]
    for role in roles:
        branch=col["branches"][role];sub=path.parent/role;archive={}
        for c in branch["chunks"]:
            if c["last"]<=365 or c["first"]>550:continue
            with np.load(verified(sub/c["file"],c["sha256"])) as z:
                archive.update((int(k),(q,omega)) for k,q,omega in zip(z["control"],z["qpos"][:,worlds],z["angular_velocity"][:,worlds]))
        with np.load(verified(sub/"pre-roll-standing.npz",branch["standing_sha256"])) as z:
            targets=z["actual_target"][:,worlds,joint];x=z["actor_input"][:,worlds]
            obs=(-x[:,:,5]*x[:,:,1]+x[:,:,4]*x[:,:,2])/np.maximum(np.linalg.norm(x[:,:,4:6],axis=-1),1e-6)
        for i,w in enumerate(worlds):
            ts=[e for e in transfers if e["role"]==role and e["world"]==w]
            first=ts[0]["first"];rows=[];qs=[]
            for e in ts:
                k=e["control"];q,omega=archive[k];signed=dose.get((w,k),0) if role==roles[-1] else 0
                R=rotation(q[i,3:7]);fwd=R[:2,0]/np.linalg.norm(R[:2,0])
                rate=np.r_[-fwd[1],fwd[0],0.]@(R@omega[i])
                rows.append(dict(role=role,world=w,control=k,ms=(k-first)*20,
                    horizontal_pitch_rad_s=rate,measured_pitch_rad_s=obs[k-100,i],right_target_rad=targets[k-100,i],
                    right_angle_rad=q[i,address],sent_offset_rad=signed,right_bw=e["feet_bw"][1],left_bw=e["feet_bw"][0]))
                qs.append(q[i])
            traces[w,role]=rows;poses[w,role]=qs
    rows=[r for section in traces.values() for r in section]
    with (out/"pitch-and-hip.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    if apply_figure_style:apply_figure_style(sizes=(10,9,8))
    fig,axes=plt.subplots(3,2,figsize=(9,7.2),layout="constrained");colors=["#1e688a","#9f7137","#7a3576"]
    for i,w in enumerate(worlds):
        for j,role in enumerate(roles):
            rs=[r for r in traces[w,role] if r["ms"]<=1200]
            for ax,field in zip(axes[i],("horizontal_pitch_rad_s","right_angle_rad")):
                ax.plot([r["ms"] for r in rs],[r[field] for r in rs],color=colors[j],label=("Original A","Original B","Candidate")[j])
        for ax,title,unit in zip(axes[i],("Horizontal pitch rate","Right hip pitch"),("rad/s","rad")):
            ax.set_title(f"World {w} | {title}");ax.set_ylabel(unit)
            if i==2:ax.set_xlabel("Time from handoff (ms)")
    axes[0,0].legend();fig.savefig(out/"pitch-and-hip.png",dpi=150);plt.close(fig)
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    cam=mujoco.MjvCamera();cam.distance=.52;cam.elevation=-15
    video=out/"matched-pitch.mp4";enc=imageio_ffmpeg.write_frames(str(video),(960,576),fps=15,codec="libx264");enc.send(None)
    common=min(len(rs) for rs in traces.values());offsets=list(range(0,common,2))+list(range(min(common,41)))
    try:
        with mujoco.Renderer(model,width=288,height=128) as ren:
            for idx in offsets:
                im=Image.new("RGB",(960,576),"#15232f");draw=ImageDraw.Draw(im)
                for i,w in enumerate(worlds):
                    for j,role in enumerate(roles):
                        r=traces[w,role][idx];q=poses[w,role][idx];d.qpos[:]=q;mujoco.mj_forward(model,d)
                        a,b,c,e=poses[w,role][0][3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(a*e+b*c),1-2*(c*c+e*e)))
                        cam.lookat[:]=(q[0],q[1],.08);ren.update_scene(d,camera=cam)
                        x,y=j*320+5,i*192;im.paste(Image.fromarray(ren.render()),(x,y+22))
                        draw.text((x,y+4),f"{w} | {('Original A','Original B','Candidate')[j]} | {r['ms']} ms",fill="white")
                        draw.text((x,y+156),f"Pitch {r['horizontal_pitch_rad_s']:+.2f} rad/s | hip {r['right_angle_rad']:+.3f} rad",fill="white")
                        draw.text((x,y+174),f"Right hip target change {r['sent_offset_rad']:+.4f} rad",fill="#ffd478" if abs(r["sent_offset_rad"])>.00003 else "white")
                enc.send(im.tobytes())
    finally:enc.close()
    dec=imageio_ffmpeg.read_frames(str(video));meta=next(dec);assert meta["fps"]==15 and sum(1 for _ in dec)==len(offsets)
    (out/"clip.json").write_text(json.dumps(dict(frames=len(offsets),fps=15,full_length_ms=20*max(offsets),slow_detail_ms=800)))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=("getup-supported-pitch-damping","getup-standing-foot-bearing"),default="getup-supported-pitch-damping")
    main(parser.parse_args().stage)
