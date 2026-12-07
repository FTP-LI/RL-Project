"""Replay four native trials on the same physical clock at their last head release before standing."""
import csv
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from review_ground_reaction import OUT, ROOT, geometry, read


def main():
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    model=geometry.Scene(geometry.configured(read(ROOT/node["protocol"],node["protocol_sha256"])).scene,device="cpu").compile()
    data=mujoco.MjData(model);camera=mujoco.MjvCamera()
    camera.distance=.52;camera.elevation=-14;camera.azimuth=88
    with (OUT/"head-release-impulse.csv").open() as f:
        rows={(int(r["world"]),int(r["ms"])):r for r in csv.DictReader(f) if r["role"]=="original-a"}
    tracks=[]
    for world in (133,174,109,121):
        folder=next((OUT/"original-a").glob(f"*-world-{world}"))
        receipt=read(folder/"receipt.json")
        with np.load(folder/"transfer.npz") as z:q=z["qpos"];a=z["measurements"]
        idx=np.flatnonzero((a[:,0]>=300)&(a[:,0]<receipt["standing_control"])&(a[:,3]>.01))[-1]+1
        assert int(a[idx,0])==int(rows[(world,4)]["release_control"])
        tracks.append((world,q,a,idx,receipt["standing_control"]))
    writer=imageio_ffmpeg.write_frames(str(OUT/"head-release-slow.mp4"),(800,464),fps=15,codec="libx264")
    writer.send(None)
    try:
        with mujoco.Renderer(model,height=176,width=390) as ren:
            for j in range(0,151,2):
                img=Image.new("RGB",(800,464),"#142530");draw=ImageDraw.Draw(img)
                for it,(world,q,a,idx,stand) in enumerate(tracks):
                    x,y=400*(it%2),232*(it//2)
                    data.qpos[:]=q[idx+j];mujoco.mj_forward(model,data)
                    camera.lookat[:]=[q[idx,0],q[idx,1],.11]
                    ren.update_scene(data,camera=camera)
                    img.paste(Image.fromarray(ren.render()),(x+5,y+23))
                    draw.text((x+8,y+5),f"Scene {world}  |  after head release {4*j:3d} ms",fill="white")
                    rec=rows[(world,max(4*j,4))]
                    speed=float(rec["final_m_s"] if j else rec["initial_m_s"])
                    stage="standing requested" if a[idx+j,0]>=stand else "rise controller"
                    draw.text((x+8,y+203),f"Forward {speed:+.3f} m/s  |  {stage}",fill="#afe2de")
                writer.send(np.ascontiguousarray(np.asarray(img)))
    finally:
        writer.close()


if __name__=="__main__":
    main()
