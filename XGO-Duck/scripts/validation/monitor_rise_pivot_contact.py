"""Render only complete, hash-checked result packets without reading live CUDA state."""
from pathlib import Path
import json,hashlib
import numpy as np
import mujoco as mj
from PIL import Image,ImageFont,ImageDraw
base=Path(__file__).resolve().parents[2]
stage='rise-pivot-contact'
raw=base/'records/evaluations'/stage
folder=base/'records/experiments'/stage
rec=json.loads((raw/'progress.json').read_bytes())
plan=json.loads((base/'configs/experiments/rise_pivot_contact.json').read_bytes())
model=base/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
assert hashlib.sha256(model.read_bytes()).hexdigest()==plan['model_hash']
m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m)
m.vis.quality.offsamples=1
cam=mj.MjvCamera();cam.distance=.42;cam.elevation=-14
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',16)
order=['original-a','original-b','alternate-a','alternate-b']
im=Image.new('RGB',(1120,752),'#112632');draw=ImageDraw.Draw(im)
draw.text((15,5),'第401步  |  评分开始时的真实仿真姿态     完成%d/16段'%len(rec['arms']),font=font,fill='white')
with mj.Renderer(m,width=280,height=148) as viewer:
    for i,tag in enumerate(plan['tags']):
        snap=rec['snapshots'][tag];h=rec['worlds'].index(int(tag))
        for j,arm in enumerate(order):
            key=tag+'-'+arm;x=280*j;y=i*178+37
            label=tag+'号 · '+['原甲','原乙','候选甲','候选乙'][j]
            if key not in rec['arms']:
                draw.text((x+9,y),label+'  待完成',font=font,fill='#8aa6ba')
                continue
            info=rec['arms'][key]
            path=raw/(key+'.npz')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256']
            with np.load(path) as z:
                k=int(np.flatnonzero(z['k']==401)[0]);q=z['q'][k,h];speed=np.linalg.norm(z['v'][k,h,3:6])
                a,b,c,u=z['q'][0,h,3:7]
            cam.azimuth=70+np.degrees(np.arctan2(2*(a*u+b*c),1-2*(c*c+u*u)))
            d.qpos[:]=q;mj.mj_forward(m,d);cam.lookat[:]=[q[0],q[1],.11]
            viewer.update_scene(d,camera=cam);viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
            im.paste(Image.fromarray(viewer.render()),(x,y+24))
            label+=(' · 保持' if info['applied'] else '')+'   %.2frad/s'%speed
            draw.text((x+9,y),label,font=font,fill='#85e6d0' if j<2 else '#ffca87')
im.save(folder/'preview-next.png')
(folder/'preview-next.png').replace(folder/'preview.png')
print('Previewed',len(rec['arms']),'completed trajectories.')
