"""Render the measured roll-axis-independent vertical contact moments alongside the same robot poses."""
import csv
import json
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image,ImageDraw
from score_standing_yaw_wrench import STAGE,OUT,GROUPS,ROOT,verified
from render_getup_self_contact_physical import configured,Scene,apply_figure_style,plt


def main():
    with (OUT/"matched-before-miss.csv").open() as f:pairs=list(csv.DictReader(f))
    with (OUT/"impulses.csv").open() as f:rows=list(csv.DictReader(f))
    n=json.loads((ROOT/"project.json").read_bytes())["goal_execution"][STAGE.replace("-","_")]
    src=verified(ROOT/n["collection"],n["collection_sha256"]);col=json.loads(src.read_bytes())
    cfg=json.loads(verified(ROOT/n["protocol"],n["protocol_sha256"]).read_bytes())
    role="first-support-a"
    first={t["world"]:t["first"] for t in json.loads(verified(src.parent/"standing-transfer.json",col["standing_transfer_sha256"]).read_bytes()) if t["role"]==role}
    by={(int(r["world"]),int(r["control"])):r for r in rows if r["role"]==role}
    groups=[]
    for w in (176,223,677):
        selected=[r for r in pairs if r["role"]==role and int(r["reference"])==w and int(r["peer"])==w]
        if selected:
            stop=max(int(r["control"]) for r in selected)+1
            groups.append((w,stop-first[w]))
    if apply_figure_style:apply_figure_style(sizes=(10,9,8))
    fig,axes=plt.subplots(len(groups),3,figsize=(11,2.4*len(groups)),sharex=True,squeeze=False,layout="constrained")
    for i,(w,offset) in enumerate(groups):
        for j,peer in enumerate((w,404,428)):
            ax=axes[i,j];stop=first[peer]+offset
            s=[by[peer,k] for k in range(stop-7,stop+3) if (peer,k) in by]
            for name,color in (("left","#22618b"),("right","#a5532b"),("head","#67578a")):
                ax.plot([20*(int(r["control"])-stop) for r in s],[1e3*float(r[name+"_impulse_nms"]) for r in s],label=name,color=color)
            ax.axhline(0,c=".65",lw=.7);ax.axvline(0,c=".55",ls=":",lw=.7);ax.set_title(f"World {peer}, aligned to {w}")
            if j==0:ax.set_ylabel("Yaw impulse (mN m s)")
            if i==len(groups)-1:ax.set_xlabel("Time from first miss (ms)")
    axes[0,0].legend();fig.savefig(OUT/"aligned-impulses.png",dpi=150);plt.close(fig)
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    cam=mujoco.MjvCamera();cam.distance=.54;cam.elevation=-16
    b=col["branches"][role]
    with np.load(verified(src.parent/role/"standing-wrench.npz",b["standing_wrench_sha256"])) as z:
        controls=z["control"];poses=z["qpos"];ids=z["worlds"].tolist();forces=z["normal"]
    path=OUT/"aligned-support.mp4";enc=imageio_ffmpeg.write_frames(str(path),(960,224),fps=15,codec="libx264");enc.send(None);frames=0
    try:
        with mujoco.Renderer(model,width=304,height=144) as ren:
            for w,offset in groups:
                peers=(w,404,428)
                origin=[first[p]+offset for p in peers]
                lo=max(-12,int(controls.min())-min(origin));hi=min(5,int(controls.max())-max(origin))
                for k in range(lo,hi+1):
                    slices=[np.flatnonzero(controls==start+k) for start in origin]
                    assert len(set(map(len,slices)))==1
                    for tick in range(len(slices[0])):
                        im=Image.new("RGB",(960,224),"#15232f");draw=ImageDraw.Draw(im)
                        for j,(p,s) in enumerate(zip(peers,slices)):
                            t=s[tick];ii=ids.index(p);q=poses[t,ii];d.qpos[:]=q;mujoco.mj_forward(model,d)
                            a,b,c,e=poses[slices[j][0],ii,3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(a*e+b*c),1-2*(c*c+e*e)))
                            cam.lookat[:]=(q[0],q[1],.09);ren.update_scene(d,camera=cam)
                            x=320*j+5;im.paste(Image.fromarray(ren.render()),(x,28))
                            ms=k*20+(tick+1)*20/len(s)
                            draw.text((x,7),f"World {p} | reference {w} | {ms:+.0f} ms",fill="white")
                            draw.text((x,182),f"Vertical force: L {forces[t,ii,2]:.2f} N   R {forces[t,ii,3]:.2f} N",fill="white")
                        enc.send(im.tobytes());frames+=1
    finally:enc.close()
    reader=imageio_ffmpeg.read_frames(str(path));meta=next(reader)
    assert sum(1 for _ in reader)==frames and meta["fps"]==15
    (OUT/"clip.json").write_text(json.dumps(dict(frames=frames,fps=15,reference_worlds=[w for w,_ in groups],comparison_worlds=[404,428])))
    print("Verified",frames,"frames")


if __name__=="__main__":main()
