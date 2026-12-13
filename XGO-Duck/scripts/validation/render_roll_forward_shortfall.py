"""Use archived poses and native task geometry for each frame. Record pauses explicitly."""
from plot_walk_speed_tracking import FONT
from analyze_walk_speed_tracking import ROOT,dump,read,digest,ROLES
import numpy as np,csv
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg,mujoco
from mjlab.scene import Scene
from preflight_nominal_timestep_low_friction import configured
out=ROOT/"records/reports/roll-forward-shortfall"
def main():
    poses=dict(np.load(out/"cases.npz"))
    with (out/'steps.csv').open() as f:
        rows={(x["role"],int(x["world"]),int(x["k"])):x for x in csv.DictReader(f)}
    cfg=read(ROOT/"configs/experiments/walk_stance_route.json")
    m=Scene(configured(cfg).scene,device="cpu").compile();data=mujoco.MjData(m)
    m.vis.quality.offsamples=1;m.vis.quality.shadowsize=512
    cam=mujoco.MjvCamera();cam.distance=.51;cam.elevation=-8
    font=ImageFont.truetype(str(FONT),18);small=ImageFont.truetype(str(FONT),16)
    video=out/"matched.mp4";fps=15;steps=[]
    enc=imageio_ffmpeg.write_frames(str(video),(896,688),fps=fps,codec="libx264",quality=8);enc.send(None)
    try:
        with mujoco.Renderer(m,width=448,height=244) as viewer:
            for k in range(600,661):
                image=Image.new('RGB',(896,688),'#0f2537');pen=ImageDraw.Draw(image)
                for i,w in enumerate([94,461]):
                    assert poses['worlds'][i]==w
                    for j,role in enumerate(ROLES):
                        x,y=448*j,344*i
                        a,b,c,d=poses[role][0,i,3:7]
                        cam.azimuth=90+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                        q=poses[role][k-600,i];data.qpos[:]=q;mujoco.mj_forward(m,data)
                        cam.lookat[:]=(q[0],q[1],.118);viewer.update_scene(data,camera=cam)
                        image.paste(Image.fromarray(viewer.render()),(x,y+35))
                        title=['首遍','复遍'][j]
                        pen.text((x+12,y+6),f"{w}号   {title}   第{k}步",font=font,fill="white")
                        a=rows[role,w,k]
                        loss=float(a["ungrounded"])
                        support="、".join(s for z,s in [('head','头部'),('left','左脚'),('right','右脚')] if int(a[z])) or ('其他部位' if int(a['ground']) else '无接地')
                        pen.text((x+12,y+284),f"拍末  {support}    当拍未计入 {loss:.2f}°",font=small,fill="#ffc277" if loss>0 else "#9be6cc")
                        pen.text((x+12,y+310),f"几何 {float(a['angle']):.3f}°    有效 {float(a['effective']):.3f}°    要求 330°",font=small,fill="#ecf4ff")
                count=12 if k in [625,643,654,655] else (3 if 623<=k<=632 or 642<=k<=656 else 1)
                for _ in range(count):
                    enc.send(image.tobytes());steps.append(k)
                if k in [625,654,655]:image.save(out/f"step-{k}.png")
    finally:enc.close()
    dec=imageio_ffmpeg.read_frames(str(video));meta=next(dec)
    assert meta['fps']==fps and sum(1 for _ in dec)==len(steps)
    dump(out/'clip.json',dict(steps=steps,frames=len(steps),fps=fps,sha256=digest(video),poses=digest(out/'cases.npz')))
    print('VIDEO',len(steps),fps)
if __name__=='__main__':main()
