"""Synchronize the two training-seed hip trials at the first native intervention opportunity."""
import numpy as np
from PIL import Image,ImageDraw
import mujoco
import imageio_ffmpeg
from screen_getup_terminal_height_reserve import geometry
from archive_front_edge_response import ROOT, OUT as ORIGINAL, read, sha
OUT=ORIGINAL.with_name('getup-front-edge-horizon-training')

def main():
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model);camera=mujoco.MjvCamera();camera.distance=.50;camera.elevation=-14;camera.azimuth=88
    tracks=[];folder=OUT/"seed-1262-world-47";k0=read(folder/"receipt.json")["fork_control"]
    for label,name in (("1.0x A","original-a"),("1.0x B","original-b"),("1.5x","front-hip")):
        with np.load(folder/(name+".npz")) as z:tracks.append((47,label,z["qpos"],z["measurements"]))
    for seed,w in ((1263,174),(1262,109),(1263,121)):
        folder=OUT/f"seed-{seed}-world-{w}"
        assert not read(folder/"receipt.json")["triggered"]
        with np.load(folder/"unmodified.npz") as z:
            arr=z["measurements"];mask=arr[:,0]>=k0
            tracks.append((w,"no trigger",z["qpos"][mask],arr[mask][:,[0,2,3,4,5,6,7]]))
    assert len({len(row[2]) for row in tracks})==1
    longest=max(len(t[2]) for t in tracks)
    ids=np.unique(np.r_[np.arange(0,40,2),np.arange(40,150,5),np.arange(150,longest,12),longest-1])
    path=OUT/"horizon-forks.mp4";writer=imageio_ffmpeg.write_frames(str(path),(960,448),fps=15,codec="libx264");writer.send(None)
    try:
        with mujoco.Renderer(model,height=164,width=302) as ren:
            for ix in ids:
                img=Image.new("RGB",(960,448),"#13222b");draw=ImageDraw.Draw(img)
                for j,(w,role,poses,a) in enumerate(tracks):
                    i=min(ix,len(poses)-1);q=poses[i];data.qpos[:]=q;mujoco.mj_forward(model,data)
                    camera.lookat[:]=[q[0],q[1],.10];ren.update_scene(data,camera=camera)
                    x=(j%3)*320+7;y=(j//3)*224;img.paste(Image.fromarray(ren.render()),(x,y+22))
                    label="final" if ix>=len(poses) else f"+{(i+1)*4} ms"
                    draw.text((x,y+4),f"{w}   {role}   {label}",fill="white")
                    draw.text((x,y+188),f"Head {a[i,2]:.2f}   Left {a[i,3]:.2f}   Right {a[i,4]:.2f} BW",fill="white")
                    draw.text((x,y+206),f"Tilt {a[i,-1]:.1f} deg",fill="white")
                writer.send(img.tobytes())
    finally:writer.close()
    frames=imageio_ffmpeg.read_frames(str(path));meta=next(frames);assert meta["fps"]==15 and sum(1 for _ in frames)==len(ids)
    import json
    (OUT/"video-check.json").write_text(json.dumps(dict(frames=len(ids),fps=15,sha256=sha(path),
        first_ms=4,elapsed_max_ms=longest*4,worlds=[47,174,109,121],origin_control=k0,columns_for_47=["original-a","original-b","front-hip"]),indent=2))
if __name__=="__main__":main()
