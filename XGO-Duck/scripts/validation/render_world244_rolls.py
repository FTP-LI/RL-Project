"""Render world 244 on the same roll clock from two matched development runs."""
import csv
import json
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from compare_world216_entry import ROOT, verified
from render_getup_self_contact_physical import Scene, configured


def main():
    out=ROOT/"records/reports/standing-handoff-motion"
    timeline=list(csv.DictReader((out/"world-244-roll-timeline.csv").open()))
    stages=[("getup_guidance_full_route","selected-first","Earlier / reached landing"),
            ("online_route_with_entry_receipts","selected-first","Online / run 1"),
            ("online_route_with_entry_receipts","selected-repeat","Online / run 2")]
    nodes=json.loads((ROOT/"project.json").read_bytes())["goal_execution"]
    controls=np.arange(600, 712)
    panels=[]
    for stage, role, title in stages:
        n=nodes[stage]
        path=verified(ROOT/n["collection"], n["collection_sha256"])
        cfg=json.loads(verified(ROOT/n["protocol"], n["protocol_sha256"]).read_bytes())
        chunks=json.loads(path.read_bytes())["branches"][role]["chunks"]
        frames={}
        for part in chunks:
            if part["last"]<controls[0] or part["first"]>controls[-1]:
                continue
            with np.load(verified(path.parent/role/part["file"],part["sha256"])) as trace:
                frames.update(zip(trace["control"],trace["qpos"][:,244]))
        metrics={int(r["step"]):r for r in timeline if r["stage"]==stage and r["role"]==role}
        panels.append((title,frames,metrics))
    model=Scene(configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model)
    cam=mujoco.MjvCamera();cam.distance=.55;cam.elevation=-12
    path=out/"world-244-roll.mp4"
    encoder=imageio_ffmpeg.write_frames(str(path),(960,224),fps=12.5,codec="libx264")
    encoder.send(None)
    try:
        with mujoco.Renderer(model,width=320,height=160) as render:
            for k in controls:
                im=Image.new("RGB",(960,224),"#14232f"); draw=ImageDraw.Draw(im)
                for j,(label,frames,metrics) in enumerate(panels):
                    q=frames[k];w,x,y,z=frames[600][3:7]
                    cam.azimuth=90+np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
                    cam.lookat[:]=(q[0],q[1],.10)
                    data.qpos[:]=q;mujoco.mj_forward(model,data)
                    render.update_scene(data,camera=cam)
                    im.paste(Image.fromarray(render.render()),(j*320,28))
                    draw.text((j*320+5,7),label,fill="white")
                    draw.text((j*320+5,194),f"Step {k} | supported {float(metrics[k]['supported_deg']):.1f} deg",fill="white")
                encoder.send(im.tobytes())
    finally:
        encoder.close()
    decoder=imageio_ffmpeg.read_frames(str(path));meta=next(decoder)
    assert sum(1 for _ in decoder)==len(controls) and meta["size"]==(960,224) and meta["fps"]==12.5
    print("Verified",len(controls),"frames at",meta["fps"],"fps")


if __name__=="__main__":
    main()
