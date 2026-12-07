"""Synchronize first-standing-history trials at the first standing command."""
import numpy as np
from PIL import Image,ImageDraw
import mujoco
import imageio_ffmpeg
from screen_getup_terminal_height_reserve import geometry
from archive_front_edge_response import ROOT, OUT as ORIGINAL, read, sha
OUT=ORIGINAL.with_name('getup-stand-history-training')

def main(com_wait=False,neck_slew=False,capture_step=False,official=False,runtime=False,moving_edge=False,zero_speed=False,pressure_share=False,pressure_planar=False,pressure_patch=False,path_window=False,outward_force=False,counter_moment=False):
    pressure_planar=pressure_planar or pressure_patch
    capture_step=capture_step or official or runtime or moving_edge or zero_speed or pressure_share or pressure_planar
    output=OUT.with_name('getup-stand-forward-speed-training') if com_wait else OUT
    cases=((1262,47),(1262,133)) if com_wait else ((1262,47),(1263,406))
    candidate='wait-forward-speed' if com_wait else 'first-stand-history'
    candidate_label='Wait on forward speed' if com_wait else 'Carry previous target'
    if neck_slew:
        output=OUT.with_name("getup-supported-neck-slew-training")
        cases=((1262,47),(1262,109))
        candidate="supported-neck-slew"
        candidate_label="Neck slew limit"
    if capture_step:
        output=OUT.with_name("getup-capture-step-training")
        cases=((1262,47),(1262,133))
        candidate="forward-capture-step"
        candidate_label="Forward request"
    if official or runtime:
        output=OUT.with_name("getup-runtime-capture-step" if runtime else "getup-official-capture-step")
        candidate="runtime-forward-capture" if runtime else "official-forward-capture"
        candidate_label="Runtime walk" if runtime else "Official forward"
    if moving_edge:
        output=OUT.with_name("getup-moving-edge-capture");candidate="moving-front-preview";candidate_label="Moving front"
    if zero_speed:
        output=OUT.with_name("getup-walk-zero-request");candidate="zero-speed-walk";candidate_label="Zero speed"
    if pressure_share:
        output=OUT.with_name("getup-pressure-share");candidate="pressure-share";candidate_label="Pressure transfer"
    if pressure_planar:
        output=OUT.with_name("getup-pressure-planar");candidate="planar-pressure-share";candidate_label="Two-axis transfer"
    if pressure_patch:
        output=OUT.with_name("getup-pressure-patch");candidate="contact-patch-pressure";candidate_label="Within-foot pressure"
    if path_window:
        output=OUT.with_name("getup-path-window");candidate="path-window";candidate_label="Later handoff"
        cases=((1262,133),(1262,109))
    brake=outward_force or counter_moment
    if brake:
        output=OUT.with_name("getup-braking-moment" if counter_moment else "getup-outward-force")
        candidate="braking-moment" if counter_moment else "outward-force"
        candidate_label="Moment compensation" if counter_moment else "Horizontal braking"
        cases=((1262,133),(1262,47))
    align_event=neck_slew or capture_step or brake
    node=read(ROOT/"project.json")["goal_execution"]["getup_dwell_timing"]
    cfg=read(ROOT/node["protocol"],node["protocol_sha256"])
    model=geometry.Scene(geometry.configured(cfg).scene,device="cpu").compile()
    data=mujoco.MjData(model);camera=mujoco.MjvCamera();camera.distance=.50;camera.elevation=-14;camera.azimuth=88
    tracks=[]
    for seed,w in cases:
        folder=output/f"seed-{seed}-world-{w}"
        trim=0
        if align_event:
            with np.load(folder/(candidate+".npz")) as z:
                begin=int(z["measurements"][0,0]);trigger=None if pressure_planar or brake else int(z["changes"][0,0])
                if moving_edge or pressure_planar or brake:
                    import json
                    trigger=json.loads((folder/"receipt.json").read_bytes())["fork_control"]
                trim=(trigger-begin)*5-25
                assert trim>=0
        for role in ("original-a","original-b",candidate):
            with np.load(folder/(role+".npz")) as z:tracks.append((w,role,z["qpos"][trim:],z["measurements"][trim:],z["changes"]))
    longest=max(len(t[2]) for t in tracks)
    ids=np.unique(np.r_[np.arange(0,40,2),np.arange(40,150,5),np.arange(150,longest,8),longest-1])
    path=output/"first-standing-forks.mp4";writer=imageio_ffmpeg.write_frames(str(path),(960,448),fps=15,codec="libx264");writer.send(None)
    try:
        with mujoco.Renderer(model,height=164,width=302) as ren:
            for ix in ids:
                img=Image.new("RGB",(960,448),"#13222b");draw=ImageDraw.Draw(img)
                for j,(w,role,poses,a,changes) in enumerate(tracks):
                    i=min(ix,len(poses)-1);q=poses[i];data.qpos[:]=q;mujoco.mj_forward(model,data)
                    camera.lookat[:]=[q[0],q[1],.10];ren.update_scene(data,camera=camera)
                    x=(j%3)*320+7;y=(j//3)*224;img.paste(Image.fromarray(ren.render()),(x,y+22))
                    label="final" if ix>=len(poses) else f"{(i+1)*4-(100 if align_event else 0):+d} ms"
                    display={"original-a":"Original A","original-b":"Original B",candidate:candidate_label}[role]
                    draw.text((x,y+4),f"{w}   {display}   {label}",fill="white")
                    draw.text((x,y+188),f"Head {a[i,2]:.2f}   Left {a[i,3]:.2f}   Right {a[i,4]:.2f} BW",fill="white")
                    draw.text((x,y+206),f"Tilt {a[i,-1]:.1f} deg",fill="white")
                writer.send(img.tobytes())
    finally:writer.close()
    frames=imageio_ffmpeg.read_frames(str(path));meta=next(frames);assert meta["fps"]==15 and sum(1 for _ in frames)==len(ids)
    import json
    (output/"video-check.json").write_text(json.dumps(dict(frames=len(ids),fps=15,sha256=sha(path),
        first_ms=-96 if align_event else 4,elapsed_max_ms=longest*4-(100 if align_event else 0),worlds=[w for _,w in cases],roles=["Original A","Original B",candidate_label]),indent=2))
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--com-wait",action="store_true")
    parser.add_argument("--neck-slew",action="store_true")
    parser.add_argument("--capture-step",action="store_true")
    parser.add_argument("--official",action="store_true");parser.add_argument("--runtime",action="store_true")
    parser.add_argument("--moving-edge",action="store_true")
    parser.add_argument("--zero-speed",action="store_true")
    parser.add_argument("--pressure-share",action="store_true")
    parser.add_argument("--pressure-planar",action="store_true")
    parser.add_argument("--pressure-patch",action="store_true")
    parser.add_argument("--path-window",action="store_true")
    parser.add_argument("--outward-force",action="store_true");parser.add_argument("--counter-moment",action="store_true")
    args=parser.parse_args();main(args.com_wait,args.neck_slew,args.capture_step,args.official,args.runtime,args.moving_edge,args.zero_speed,args.pressure_share,args.pressure_planar,args.pressure_patch,args.path_window,args.outward_force,args.counter_moment)
