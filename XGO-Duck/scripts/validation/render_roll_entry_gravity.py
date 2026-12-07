"""Render the physical roll tracks of scene 94 from the same restored entrance."""
import numpy as np
import imageio_ffmpeg
import mujoco
from PIL import Image,ImageDraw
from mjlab.scene import Scene
from roll_metrics import progress
from preflight_nominal_timestep_low_friction import configured
from review_roll_landing_net_progress import read_window
from test_roll_entry_gravity import KEY,REPORT,ROLES,dev

def main():
    node=dev.read(dev.PROJECT)["goal_execution"][KEY];src=dev.ROOT/node["collection"]
    ledger=dev.read(src,node["collection_sha256"]);folder=src.parent
    p=dev.read(folder/"protocol.json",ledger["protocol_sha256"])
    model=Scene(configured(p).scene,device="cpu").compile();data=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.distance=.54;camera.azimuth=75;camera.elevation=-14
    tracks=[];cols=("qpos","quaternion","ground_contact","original_feet","head_contact")
    for role in ROLES:
        tr=read_window(folder,dict(prefix=ledger["prefix"],role=role,branch=ledger["branches"][role]),[94],600,1125,cols)
        if tracks:
            for key in cols:tr[key][0]=tracks[0][key][0]
        _,supported,_=progress(tr);tr["angle"]=np.rad2deg(supported[:,0]);tracks.append(tr)
    steps=np.r_[np.repeat(np.arange(0,11),4),np.arange(11,51),np.arange(51,151,2),np.arange(151,526,7),525]
    path=REPORT/"scene94.mp4";writer=imageio_ffmpeg.write_frames(str(path),(960,240),fps=18,codec="libx264");writer.send(None)
    try:
        with mujoco.Renderer(model,height=168,width=302) as renderer:
            for k in steps:
                canvas=Image.new("RGB",(960,240),"#13222b");draw=ImageDraw.Draw(canvas)
                for col,(label,tr) in enumerate(zip(("Original A","Original B","Mean gravity at entry"),tracks)):
                    q=tr["qpos"][k,0];data.qpos[:]=q;mujoco.mj_forward(model,data)
                    camera.lookat[:]=[q[0],q[1],.095];renderer.update_scene(data,camera=camera)
                    x=320*col+8;canvas.paste(Image.fromarray(renderer.render()),(x,30))
                    draw.text((x,7),f"{label}   +{20*k} ms",fill="white")
                    left,right=tr["original_feet"][k,0]
                    draw.text((x,201),f"Left {int(left)}  Right {int(right)}  Head {int(tr['head_contact'][k,0])}",fill="white")
                    draw.text((x,220),f"Supported rotation {tr['angle'][k]:.1f} deg",fill="white")
                writer.send(canvas.tobytes())
    finally:writer.close()
    decoder=imageio_ffmpeg.read_frames(str(path));meta=next(decoder)
    assert meta["fps"]==18 and sum(1 for _ in decoder)==len(steps)
    dev.write(REPORT/"video-check.json",dict(world=94,frames=len(steps),fps=18,columns=list(ROLES),
        slow_segment_ms=[0,200],elapsed_ms=[0,10500],sha256=dev.sha(path)))
if __name__=="__main__":main()
