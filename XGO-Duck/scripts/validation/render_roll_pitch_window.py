"""Replay measured poses only. One panel per repetition, no mixing archived solver records."""
from plot_walk_speed_tracking import apply_figure_style,plt,mpl,FONT,FontProperties,np
from analyze_walk_speed_tracking import ROOT,dump,read,digest
import csv
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg,mujoco
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
out=ROOT/"records/reports/roll-pitch-window"
def rows(n):
    with (out/n).open(encoding="utf8") as f:return list(csv.DictReader(f))
def main():
    s={(z['arm'],int(z['world']),int(z['k'])):z for z in rows("controls.csv")}
    groups=[("original-a","原控制甲"),("original-b","原控制乙"),("candidate-a","延后触发甲"),("candidate-b","延后触发乙")]
    cfg=read(ROOT/"configs/experiments/walk_speed_route.json")
    model=Scene(configured(cfg).scene,device="cpu").compile();d=mujoco.MjData(model)
    camera=mujoco.MjvCamera();camera.distance=.50;camera.elevation=-10
    font=ImageFont.truetype(str(FONT),18);small=ImageFont.truetype(str(FONT),16)
    poses=dict(np.load(out/"poses.npz"))
    video=out/"window.mp4";fps=15
    steps=[]
    enc=imageio_ffmpeg.write_frames(str(video),(896,688),fps=fps,codec="libx264",quality=8);enc.send(None)
    try:
        with mujoco.Renderer(model,width=448,height=244) as viewer:
            for w,begin,end,keys in [(77,624,647,(628,629,632,642)),(196,624,647,(629,632,636)),(775,624,647,(629,632,643))]:
                u,b,c,e=poses["original-a_"+str(w)][0,3:7]
                camera.azimuth=90+np.degrees(np.arctan2(2*(u*e+b*c),1-2*(c*c+e*e)))
                for k in range(begin,end):
                    im=Image.new("RGB",(896,688),"#102331");p=ImageDraw.Draw(im)
                    for j,(arm,title) in enumerate(groups):
                        x=448*(j%2);y=344*(j//2)
                        a=s[arm,w,k];pos=poses[arm+"_"+str(w)][k-601]
                        p.text((x+12,y+6),f"{w}号  ·  {title}  ·  第{k}步",font=font,fill="white")
                        d.qpos[:]=pos;mujoco.mj_forward(model,d)
                        camera.lookat[:]=(pos[0],pos[1],.117);viewer.update_scene(d,camera=camera)
                        im.paste(Image.fromarray(viewer.render()),(x,y+35))
                        contact="、".join(label for field,label in [("head","头部"),("left","左脚"),("right","右脚")] if int(a[field])) or ("其他部位" if int(a["ground"]) else "未接地")
                        p.text((x+12,y+285),f"拍末接触   {contact}",font=small,fill="#81e4d2" if int(a["ground"]) else "#ffc277")
                        line=f"几何转角 {float(a['angle']):.2f}°      有效转角 {float(a['weighted']):.2f}°"
                        p.text((x+12,y+311),line,font=small,fill="#eee9dd")
                    for _ in range(11 if k in keys else 4):
                        enc.send(im.tobytes());steps.append([w,k])
                    if w==77 and k==632:im.save(out/"step-632.png")
    finally:enc.close()
    dec=imageio_ffmpeg.read_frames(str(video));meta=next(dec)
    assert meta["fps"]==fps and sum(1 for _ in dec)==len(steps)
    dump(out/"clip.json",dict(groups=groups,steps=steps,frames=len(steps),fps=fps,sha256=digest(video),poses=digest(out/"poses.npz")))
    print("VIDEO",len(steps),fps)
if __name__=="__main__":main()
