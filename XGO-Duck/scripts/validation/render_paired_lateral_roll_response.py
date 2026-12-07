"""Show the six targeted scenes in pairs, with original and modified actions on the same clock."""
import json
from pathlib import Path
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image,ImageDraw
from render_getup_self_contact_physical import Scene,configured

ROOT=Path(__file__).resolve().parents[2]
STAGE="roll-entry-lateral-response"
ARMS=("original-a","original-b","lateral-median")


def main():
    out=ROOT/"records/reports"/STAGE
    cfg=json.loads((ROOT/"configs/experiments/online_route_with_entry_receipts.json").read_bytes())
    traces=[]
    for arm in ARMS:
        folder=ROOT/"records/evaluations"/STAGE/"selected-repeat"/arm
        with np.load(folder/"paired-motion.npz") as z:
            traces.append(dict(z))
    model=Scene(configured(cfg).scene,device="cpu").compile()
    d=mujoco.MjData(model);cam=mujoco.MjvCamera();cam.distance=.53;cam.elevation=-12
    ids=traces[0]["worlds"].tolist()
    jaw_index=cfg["walking"]["joint_names"].index("head_yaw")
    col=json.loads((ROOT/"records/evaluations/online-route-with-entry-receipts/collection.json").read_bytes())
    address=col["qpos_joint_addresses"][jaw_index]
    dest=out/"matched-roll-response.mp4"
    writer=imageio_ffmpeg.write_frames(str(dest),(960,416),fps=15,codec="libx264");writer.send(None)
    indices=list(range(21))+list(range(21,71,2))+list(range(71,160,5))+[159]
    pairs=((244,82),(27,312),(448,766))
    try:
        with mujoco.Renderer(model,width=320,height=144) as ren:
            for pair in pairs:
                for i in indices:
                    image=Image.new("RGB",(960,416),"#152432");draw=ImageDraw.Draw(image)
                    for row,w in enumerate(pair):
                        j=ids.index(w)
                        for a,(label,t) in enumerate(zip(ARMS,traces)):
                            q=t["qpos"][i,j]
                            qw,qx,qy,qz=t["qpos"][0,j,3:7]
                            cam.azimuth=90+np.degrees(np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz)))
                            cam.lookat[:]=(q[0],q[1],.1)
                            d.qpos[:]=q;mujoco.mj_forward(model,d);ren.update_scene(d,camera=cam)
                            x,y=a*320,row*208;image.paste(Image.fromarray(ren.render()),(x,y+22))
                            draw.text((x+5,y+4),f"{w} | {label} | state {t['state'][i]}",fill="white")
                            h=t["head_contact"][i,j];l,r=t["foot_contact"][i,j]
                            draw.text((x+5,y+169),f"{20*(i+1)} ms  |  head yaw {q[address]:+.3f} rad",fill="white")
                            draw.text((x+5,y+187),f"Contact  head {int(h)}  left {int(l)}  right {int(r)}",fill="#fed672")
                    writer.send(image.tobytes())
    finally:writer.close()
    reader=imageio_ffmpeg.read_frames(str(dest));meta=next(reader)
    count=sum(1 for _ in reader)
    assert count==len(pairs)*len(indices) and meta["fps"]==15 and meta["size"]==(960,416)
    (out/"clip.json").write_text(json.dumps(dict(frames=count,fps=15,pairs=pairs,states=[601+i for i in indices]),indent=2))


if __name__=="__main__":
    main()
