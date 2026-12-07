"""Render six synchronized world-244 replays from the original native entry snapshots."""
import csv
import json
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from render_getup_self_contact_physical import Scene, configured

ROOT=Path(__file__).resolve().parents[2]
STAGE="roll-entry-lateral-median"


def main(stage=STAGE):
    spec=json.loads((ROOT/"configs/experiments/roll_entry_lateral_median.json").read_bytes())
    cfg=json.loads((ROOT/"configs/experiments/online_route_with_entry_receipts.json").read_bytes())
    out=ROOT/"records/reports"/stage
    out.mkdir(exist_ok=True)
    panels=[]
    for role in spec["role_order"]:
        for arm in spec["arms"]:
            folder=ROOT/"records/evaluations"/stage/role/arm
            with (folder/"disk-continuation.csv").open() as f:
                metrics=list(csv.DictReader(f))
            with np.load(folder/"world-244-poses.npz") as z:
                q=z["qpos"]
            assert len(q)==len(metrics) and all(int(r["step"])==601+i for i,r in enumerate(metrics))
            label = "head yaw only" if stage=="roll-entry-head-yaw-only" and arm=="lateral-median" else arm
            panels.append((role,label,metrics,q))
    stop=min(len(q) for _,_,_,q in panels)
    # Slow at take-off and first contact, then show landing and command admission.
    indices=list(range(min(stop,55)))+list(range(55,min(stop,190),2))+list(range(190,stop,8))
    if indices[-1]!=stop-1:
        indices.append(stop-1)
    model=Scene(configured(cfg).scene,device="cpu").compile()
    d=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.distance=.52;camera.elevation=-14
    dest=out/"world-244-synchronized.mp4"
    encoder=imageio_ffmpeg.write_frames(str(dest),(960,416),fps=15,codec="libx264")
    encoder.send(None)
    try:
        with mujoco.Renderer(model,width=320,height=144) as renderer:
            for i in indices:
                im=Image.new("RGB",(960,416),"#162836");draw=ImageDraw.Draw(im)
                for n,(role,arm,metrics,poses) in enumerate(panels):
                    q=poses[i];w,x,y,z=poses[0,3:7]
                    camera.azimuth=90+np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
                    camera.lookat[:]=(q[0],q[1],.095)
                    d.qpos[:]=q;mujoco.mj_forward(model,d)
                    renderer.update_scene(d,camera=camera)
                    xx,yy=(n%3)*320,(n//3)*208
                    im.paste(Image.fromarray(renderer.render()),(xx,yy+22))
                    m=metrics[i]
                    draw.text((xx+5,yy+4),f"{role} / {arm}",fill="white")
                    draw.text((xx+5,yy+170),f"Step {m['step']}   {20*(i+1)} ms from entry",fill="white")
                    draw.text((xx+5,yy+187),f"Head contact {m['head']} | right foot {m['right']}",fill="#fed668")
                encoder.send(im.tobytes())
    finally:
        encoder.close()
    reader=imageio_ffmpeg.read_frames(str(dest));meta=next(reader)
    assert meta["size"]==(960,416) and meta["fps"]==15 and sum(1 for _ in reader)==len(indices)
    (out/"clip.json").write_text(json.dumps(dict(frames=len(indices),fps=15,first=601,last=601+indices[-1],
                                                 worlds=[244],sample_steps=[601+i for i in indices]),indent=2))
    print("Decoded frames",len(indices),"through control",601+indices[-1])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",default=STAGE,choices=(STAGE,"roll-entry-head-yaw-only"))
    main(parser.parse_args().stage)
