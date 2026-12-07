"""Compare the observed return toward the floor with four earlier releases for the same world."""
import csv
import json
from pathlib import Path
import numpy as np
import mujoco
import imageio_ffmpeg
from PIL import Image,ImageDraw
from roll_landing_latch import RollLandingLatch
from render_getup_self_contact_physical import Scene,configured,plt,apply_figure_style
from trace_full_route_admission import checked,table


def main():
    root=Path.cwd();out=root/"records/reports/live-first-support-full-route"
    nodes=json.loads((root/"project.json").read_bytes())["goal_execution"]
    keys=("active","quaternion","head_quaternion","height","angular_velocity","ground_contact","head_contact","foot_contact","head_penetration_m","joint_envelope_ok","qpos")
    rows=[];curves={};frames={};summaries=[]
    for stage in ("getup_guidance_full_route","neck_contact_full_route","live_first_support_full_route"):
        node=nodes[stage];src=root/node["collection"];checked(src,node["collection_sha256"])
        cfg=json.loads((root/node["protocol"]).read_bytes());col=json.loads(src.read_bytes())
        for role,b in col["branches"].items():
            series=[]
            for part in b["chunks"]:
                if part["last"]<600 or part["first"]>709:continue
                file=src.parent/role/part["file"];checked(file,part["sha256"])
                with np.load(file) as z:
                    take=(z["control"]>=600)&(z["control"]<=709)
                    vals={k:z[k][take,216:217] for k in keys}
                    series.extend((int(tick),{k:v[i] for k,v in vals.items()}) for i,tick in enumerate(z["control"][take]))
            assert [k for k,_ in series]==list(range(600,710))
            latch=RollLandingLatch(cfg["roll_route"]["roll"]["criteria"],1)
            trace=[];poses=[]
            for k,state in series:
                latch.advance(state);q=state["qpos"][0];poses.append(q)
                feet=state["foot_contact"][0]
                r=dict(stage=stage,role=role,control=k,ms=20*(k-600),geometric_deg=float(np.rad2deg(latch.angle[0])),
                    supported_deg=float(np.rad2deg(latch.supported[0])),rotation_complete=int(latch.finished[0]),
                    dwell_ms=int(latch.dwell[0])*20,trunk_height_mm=float(1000*q[2]),tilt_deg=float(np.degrees(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))),
                    speed_rad_s=float(np.linalg.norm(state["angular_velocity"][0])),left_contact=int(feet[0]),
                    right_contact=int(feet[1]),head_contact=int(state["head_contact"][0]))
                rows.append(r);trace.append(r)
            key=stage,role;curves[key]=trace;frames[key]=poses
            crest=max(trace,key=lambda r:r["geometric_deg"])
            summaries.append(dict(stage=stage,role=role,peak_geometric_deg=crest["geometric_deg"],peak_at=crest["control"],
                                  peak_supported_deg=max(r["supported_deg"] for r in trace),peak_dwell_ms=max(r["dwell_ms"] for r in trace),
                                  at709_deg=trace[-1]["geometric_deg"],at709_speed=trace[-1]["speed_rad_s"]))
    table(out/"world216-trace.csv",rows);table(out/"world216-summary.csv",summaries)
    if apply_figure_style:apply_figure_style(sizes=(10,9,8))
    fig,axes=plt.subplots(2,1,figsize=(7,5.2),sharex=True,layout="constrained")
    for (stage,role),trace in curves.items():
        current=stage=="live_first_support_full_route"
        label="Live first support" if current else ("Guidance " if stage=="getup_guidance_full_route" else "Neck ")+role.split("-")[-1]
        for ax,field in zip(axes,("geometric_deg","speed_rad_s")):
            ax.plot([r["ms"] for r in trace],[r[field] for r in trace],label=label,lw=2 if current else 1)
    axes[0].set_ylabel("Geometric rotation (deg)");axes[1].set_ylabel("Trunk speed (rad/s)")
    axes[1].set_xlabel("Time since roll entry (ms)");axes[0].legend(ncol=2,fontsize=8)
    fig.savefig(out/"world216-roll.png",dpi=160);plt.close(fig)
    model=Scene(configured(cfg).scene,device="cpu").compile();data=mujoco.MjData(model)
    cam=mujoco.MjvCamera();cam.distance=.55;cam.elevation=-10
    chosen=[("live_first_support_full_route","selected-first"),("neck_contact_full_route","selected-first"),("neck_contact_full_route","selected-repeat")]
    path=out/"world216-return.mp4";writer=imageio_ffmpeg.write_frames(str(path),(960,224),fps=12,codec="libx264");writer.send(None)
    try:
        with mujoco.Renderer(model,width=304,height=144) as renderer:
            for k in range(110):
                frame=Image.new("RGB",(960,224),"#172832");draw=ImageDraw.Draw(frame)
                for j,(entry,label) in enumerate(zip(chosen,("Live first support","Earlier neck route A","Earlier neck route B"))):
                    q=frames[entry][k];data.qpos[:]=q;mujoco.mj_forward(model,data)
                    # Use the same release heading throughout. The robot can rotate through a full revolution.
                    a,b,c,d=frames[entry][0][3:7]
                    cam.azimuth=90+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)));cam.lookat[:]=(q[0],q[1],.08)
                    renderer.update_scene(data,camera=cam);x=j*320+7
                    frame.paste(Image.fromarray(renderer.render()),(x,26));r=curves[entry][k]
                    draw.text((x,5),f"{label} | World 216 | State {r['control']}",fill="white")
                    draw.text((x,174),f"Angle {r['geometric_deg']:.1f} deg   Supported {r['supported_deg']:.1f} deg",fill="white")
                    draw.text((x,193),f"Trunk {r['speed_rad_s']:.2f} rad/s   Feet {r['left_contact']+r['right_contact']}   Head {r['head_contact']}",fill="white")
                writer.send(frame.tobytes())
    finally:writer.close()
    dec=imageio_ffmpeg.read_frames(str(path));meta=next(dec)
    assert sum(1 for _ in dec)==110 and meta["fps"]==12
    print(summaries[-1])


if __name__=="__main__":main()
