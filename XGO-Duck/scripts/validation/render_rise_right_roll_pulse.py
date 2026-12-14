"""Synchronized recorded poses for fixed-world feedback replay."""
from pathlib import Path
import numpy as np,json,hashlib
from PIL import Image,ImageFont,ImageDraw
import mujoco as mj,imageio_ffmpeg
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-right-roll-pulse'
source=base/'records/evaluations/rise-pitch-only/selected-first/pivot-journal/native-planner.mjb'
assert hashlib.sha256(source.read_bytes()).hexdigest()==json.loads((base/'configs/experiments/rise_head_boundary.json').read_bytes())['model_sha256']

model=mj.MjModel.from_binary_path(str(source))
model.vis.quality.offsamples=1;model.vis.quality.shadowsize=512
data=mj.MjData(model)
cam=mj.MjvCamera();cam.distance=.49;cam.elevation=-27
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',16)
worlds=[439]
trials=['first','second'];labels=['原控制甲','原控制乙','右髋对照']
steps=[*range(0,60,2),*range(60,165,5)]
clip=out/'right-hip.mp4';size=(1008,560)
enc=imageio_ffmpeg.write_frames(str(clip),size,fps=8,codec='libx264',quality=8)
enc.send(None)
poses={}
for trial in trials:
    for role in 'ABC':
        with np.load(out/(trial+'-'+role+'-ground.npz')) as f:poses[trial,role]=dict(f)
try:
    with mj.Renderer(model,width=336,height=214) as viewer:
        for ix in steps:
            im=Image.new('RGB',size,'#0e2031');draw=ImageDraw.Draw(im)
            for i,trial in enumerate(trials):
                j=poses[trial,'A']['worlds'].tolist().index(439)
                a,b,c,h=poses[trial,'A']['q'][0,j,3:7]
                cam.azimuth=60+np.degrees(np.arctan2(2*(a*h+b*c),1-2*(c*c+h*h)))
                for col,role in enumerate('ABC'):
                    x,y=336*col,280*i
                    z=poses[trial,role]
                    q=z['q'][ix,j].astype(float)
                    data.qpos[:]=q
                    mj.mj_forward(model,data)
                    cam.lookat[:]=[q[0],q[1],.10]
                    viewer.update_scene(data,camera=cam)
                    viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                    im.paste(Image.fromarray(viewer.render()),(x,y+33))
                    rate=np.linalg.norm(z['v'][ix,j,3:6])
                    a,b,c,h=q[3:7]
                    vert=z['v'][ix,j,3:6]@np.array([2*(b*h-a*c),2*(c*h+a*b),1-2*(b*b+c*c)])
                    draw.text((x+6,y+4),f'439号 · 快照{i+1} · {labels[col]} · {391+ix//5}步+{4*(ix%5)}ms',font=font,fill='white' if col<2 else '#80ebcb')
                    draw.text((x+9,y+251),f'总角速度 {rate:.2f}    竖直分量 {vert:+.2f} rad/s',font=font,fill='#ffce80' if rate>1 else '#cae2ed')
            if ix in (0,50,100,160):im.save(out/f'step-{391+ix//5}.png')
            enc.send(im.tobytes())
finally:enc.close()
dec=imageio_ffmpeg.read_frames(str(clip));meta=next(dec)
assert meta['fps']==8 and sum(1 for _ in dec)==len(steps)
(out/'clip.json').write_text(json.dumps(dict(indices=steps,worlds=worlds,trials=trials,fps=8,sha256=hashlib.sha256(clip.read_bytes()).hexdigest()))+'\n')
print('Verified',len(steps),'frames')
