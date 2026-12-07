"""Compare two recorded head-only events with their later trajectories."""
import csv,json
from pathlib import Path
import numpy as np
import mujoco,imageio_ffmpeg
from PIL import Image,ImageDraw
from compare_world216_entry import ROOT,verified
from roll_metrics import rotation
from render_getup_self_contact_physical import Scene,configured,plt,apply_figure_style


def angle(q):
    r=rotation(q[:,3:7])
    norm=np.maximum(np.linalg.norm(r[:,:2,1],axis=1),1e-6)
    forward=(r[:,0,0]*r[:,1,1]-r[:,1,0]*r[:,0,1])/norm
    ph=np.unwrap(np.arctan2(-r[:,2,0],forward))
    return np.degrees(ph-ph[0])


def main():
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    out=ROOT/"records/reports/online-route-with-entry-snapshots";groups=[]
    for stage in ("live_first_support_full_route","online_route_with_entry_snapshots"):
        n=nodes[stage];f=verified(ROOT/n["collection"],n["collection_sha256"]);c=json.loads(f.read_bytes())
        b=c["branches"]["selected-first"];cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
        first=[];contact=[]
        for p in b["chunks"]:
            if p["last"]<600 or p["first"]>709:continue
            with np.load(verified(f.parent/"selected-first"/p["file"],p["sha256"])) as z:
                take=(z["control"]>=600)&(z["control"]<=709)
                first.extend(z["qpos"][take,216])
                contact.extend(zip(z["foot_contact"][take,216,1].astype(int),z["head_contact"][take,216].astype(int)))
        if stage.startswith("online"):
            assert len(first)==1
            poses=np.load(out/"disk-world216-poses.npz")["qpos"]
            with (out/"disk-continuation.csv").open() as stream:records=list(csv.DictReader(stream))
            assert len(poses)==len(records)==525
            first.extend(poses);contact.extend((int(r["right"]),int(r["head"])) for r in records)
        groups.append((np.array(first),contact))
    with (out/"disk-roll-timeline.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["source","control","geometric_deg","right","head"])
        for name,(q,contact) in zip(("archived-return","online-disk"),groups):
            a=angle(q)
            for i,(value,(foot,head)) in enumerate(zip(a,contact)):w.writerow((name,600+i,float(value),foot,head))
            print(name,"615",contact[15],"709",a[109],"end",a[-1])
    if apply_figure_style:apply_figure_style(sizes=(10,9,8))
    fig,ax=plt.subplots(figsize=(7,3.3),layout="constrained")
    for label,(q,_) in zip(("Archived return","Online entry from disk"),groups):ax.plot(np.arange(600,710),angle(q)[:110],label=label)
    ax.set_xlabel("Control step");ax.set_ylabel("Geometric rotation (deg)");ax.legend();fig.savefig(out/"disk-roll-comparison.png",dpi=150);plt.close(fig)
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model);cam=mujoco.MjvCamera();cam.distance=.52;cam.elevation=-12;cam.type=mujoco.mjtCamera.mjCAMERA_FREE
    path=out/"disk-roll-comparison.mp4";writer=imageio_ffmpeg.write_frames(str(path),(640,224),fps=12,codec="libx264");writer.send(None)
    try:
        with mujoco.Renderer(model,width=320,height=160) as renderer:
            for i in range(110):
                im=Image.new("RGB",(640,224),"#152533");draw=ImageDraw.Draw(im)
                for col,((poses,contacts),name) in enumerate(zip(groups,("Archived return","Online entry from disk"))):
                    q=poses[i];d.qpos[:]=q;mujoco.mj_forward(model,d)
                    w,x,y,z=poses[0,3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)));cam.lookat[:]=(q[0],q[1],.08)
                    renderer.update_scene(d,camera=cam);im.paste(Image.fromarray(renderer.render()),(320*col,25))
                    draw.text((320*col+5,5),f"{name} | World 216 | Step {600+i}",fill="white")
                    draw.text((320*col+5,191),f"Right foot {contacts[i][0]} | Head {contacts[i][1]}",fill="white")
                writer.send(im.tobytes())
    finally:writer.close()
    dec=imageio_ffmpeg.read_frames(str(path));meta=next(dec);assert meta["fps"]==12 and sum(1 for _ in dec)==110


if __name__=="__main__":main()
