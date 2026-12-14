"""Synchronized recorded poses for fixed-world feedback replay."""
from pathlib import Path
import numpy as np,json,hashlib
from PIL import Image,ImageFont,ImageDraw
import mujoco as mj,imageio_ffmpeg
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-shift-feedback'
source=base/'records/evaluations/rise-pitch-only/selected-first/pivot-journal/native-planner.mjb'
assert hashlib.sha256(source.read_bytes()).hexdigest()==json.loads((base/'configs/experiments/rise_head_boundary.json').read_bytes())['model_sha256']
with np.load(out/'measurements.npz') as f:d=dict(f)
model=mj.MjModel.from_binary_path(str(source))
model.vis.quality.offsamples=1;model.vis.quality.shadowsize=512
data=mj.MjData(model)
cam=mj.MjvCamera();cam.distance=.55;cam.elevation=-13
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',16)
worlds=[297,439,677,223]
trials=[0,3,1,2];labels=['原位甲','原位乙','移近甲','移近乙']
steps=[*range(343,421),*range(421,550,3),550]
clip=out/'standing.mp4';size=(1152,896)
enc=imageio_ffmpeg.write_frames(str(clip),size,fps=12,codec='libx264',quality=7)
enc.send(None)
try:
    with mj.Renderer(model,width=288,height=168) as viewer:
        for k in steps:
            im=Image.new('RGB',size,'#0e2031');draw=ImageDraw.Draw(im)
            for i,w in enumerate(worlds):
                j=d['worlds'][0].tolist().index(w)
                a,b,c,h=d['initial'][0,j,3:7]
                cam.azimuth=70+np.degrees(np.arctan2(2*(a*h+b*c),1-2*(c*c+h*h)))
                for col,trial in enumerate(trials):
                    x,y=288*col,224*i
                    q=d['q'][trial,k-343,j].astype(float)
                    data.qpos[:]=q
                    mj.mj_forward(model,data)
                    cam.lookat[:]=[q[0],q[1],.11]
                    viewer.update_scene(data,camera=cam)
                    viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                    im.paste(Image.fromarray(viewer.render()),(x,y+28))
                    tilt=np.degrees(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))
                    rate=np.linalg.norm(d['v'][trial,k-343,j,3:6])
                    contact=''.join(t for t,on in zip('左右',d['feet'][trial,k-343,j]) if on) or '无'
                    draw.text((x+7,y+3),f'{w}号｜{labels[col]}｜第{k}步',font=font,fill='white' if col<2 else '#80ebcb')
                    draw.text((x+7,y+197),f'{tilt:.1f}°   {rate:.2f}rad/s   触地脚 {contact}',font=font,fill='#ffce80' if tilt>15 or rate>1 else '#cae2ed')
            if k in (350,375,401,550):im.save(out/f'step-{k}.png')
            enc.send(im.tobytes())
finally:enc.close()
dec=imageio_ffmpeg.read_frames(str(clip));meta=next(dec)
assert meta['fps']==12 and sum(1 for _ in dec)==len(steps)
(out/'clip.json').write_text(json.dumps(dict(steps=steps,worlds=worlds,trials=trials,fps=12,sha256=hashlib.sha256(clip.read_bytes()).hexdigest()))+'\n')
print('Verified',len(steps),'frames')
