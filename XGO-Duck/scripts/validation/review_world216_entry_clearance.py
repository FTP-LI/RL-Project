"""Compare archived and reconstructed ground clearances at corresponding end-of-control poses."""
import csv,json
import numpy as np
import mujoco,imageio_ffmpeg
from PIL import Image,ImageDraw
from compare_world216_entry import ROOT, REPORT, STAGES, verified
from render_getup_self_contact_physical import Scene,configured,plt,apply_figure_style


def main():
    groups={}
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    for stage in STAGES:
        node=nodes[stage];src=verified(ROOT/node["collection"],node["collection_sha256"])
        cfg=json.loads(verified(ROOT/node["protocol"],node["protocol_sha256"]).read_bytes())
        for role,b in json.loads(src.read_bytes())["branches"].items():
            p,=[p for p in b["chunks"] if p["first"]<=601<=616<=p["last"]]
            with np.load(verified(src.parent/role/p["file"],p["sha256"])) as z:
                groups[stage+"/"+role]=z["qpos"][601-p["first"]:617-p["first"],216].copy()
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    q=np.load(REPORT/"world216-entry-state-poses.npz")["qpos"]
    for i,name in enumerate(("original","repeat","pose","velocity","pose-and-velocity","reference-native")):
        groups[name]=q[i,19::20]
    floor,=np.where(model.geom_type==mujoco.mjtGeom.mjGEOM_PLANE)[0]
    # Use the support function of the collision mesh in the ground-normal direction.
    geoms={}
    for name in ("right_foot","head"):
        g=model.geom("robot/"+name+"_collision").id
        assert model.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH
        mesh=model.geom_dataid[g];adr=model.mesh_vertadr[mesh]
        geoms[name]=(g,model.mesh_vert[adr:adr+model.mesh_vertnum[mesh]].copy())
    rows=[]; dist={}
    for name,series in groups.items():
        dist[name]=[]
        for t,pose in enumerate(series,601):
            d.qpos[:]=pose;mujoco.mj_kinematics(model,d)
            r=dict(source=name,control=t)
            for field,(g,v) in geoms.items():
                r[field+"_mm"]=1000*((v@d.geom_xmat[g].reshape(3,3)[2]).min()+d.geom_xpos[g,2]-d.geom_xpos[floor,2])
            rows.append(r);dist[name].append(r)
    with (REPORT/"world216-entry-clearance.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    keys=[STAGES[-1]+"/selected-first",STAGES[1]+"/selected-first","reference-native","pose"]
    labels=["Archived return","Archived success","Success reconstructed","Success pose only"]
    if apply_figure_style:apply_figure_style(sizes=(10,9,8))
    fig,axs=plt.subplots(2,1,figsize=(7.5,5),sharex=True,layout="constrained")
    for ax,field in zip(axs,("right_foot_mm","head_mm")):
        for key,label in zip(keys,labels):
            ax.plot(np.arange(608,617),[r[field] for r in dist[key][7:]],marker=".",label=label)
        ax.axhline(0,color="0.5",lw=.7);ax.set_ylabel(field.replace("_mm","")+" clearance (mm)")
    axs[0].legend(ncol=2,fontsize=8);axs[1].set_xlabel("Arrival control");fig.savefig(REPORT/"world216-entry-clearance.png",dpi=145);plt.close(fig)
    cam=mujoco.MjvCamera();cam.distance=.50;cam.elevation=-12;cam.type=mujoco.mjtCamera.mjCAMERA_FREE
    p=REPORT/"world216-entry-state-slow.mp4"
    movie=imageio_ffmpeg.write_frames(str(p),(960,224),fps=4,codec="libx264");movie.send(None)
    try:
        with mujoco.Renderer(model,width=320,height=160) as renderer:
            for i in range(16):
                im=Image.new("RGB",(960,224),"#142530");draw=ImageDraw.Draw(im)
                for slot,(key,label) in enumerate(zip(keys[:3],labels[:3])):
                    pose=groups[key][i];d.qpos[:]=pose;mujoco.mj_forward(model,d)
                    w,x,y,z=groups[key][0,3:7];cam.azimuth=90+np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
                    cam.lookat[:]=(pose[0],pose[1],.085);renderer.update_scene(d,camera=cam);im.paste(Image.fromarray(renderer.render()),(slot*320,25))
                    draw.text((slot*320+6,6),f"{label} | State {601+i}",fill="white")
                    row=dist[key][i];draw.text((slot*320+6,191),f"Foot {row['right_foot_mm']:.2f} mm | Head {row['head_mm']:.2f} mm",fill="white")
                movie.send(im.tobytes())
    finally:movie.close()
    dec=imageio_ffmpeg.read_frames(str(p));meta=next(dec);assert meta["fps"]==4 and sum(1 for _ in dec)==16
    for key in keys:print(key,dist[key][14])


if __name__=="__main__":main()
