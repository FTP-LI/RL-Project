"""Re-render stored poses. No physics advances and no frame interpolation."""
from pathlib import Path
import json,hashlib
from PIL import Image,ImageFont,ImageDraw
import numpy as np
import imageio_ffmpeg
import mujoco as mj
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/roll-nominal-hip'
raw=root/'records/evaluations'
model=mj.MjModel.from_binary_path(str(raw/'accepted-route-nominal/selected-first/pivot-journal/native-planner.mjb'))
data=mj.MjData(model)
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',17)
cam=mj.MjvCamera()
cam.distance=.54
cam.elevation=-10
groups=[('original-a','原控制甲'),('original-b','原控制乙'),('candidate-a','右髋对照甲'),('candidate-b','右髋对照乙')]
clip=out/'comparison.mp4'
steps=[]
frames={}
for arm,title in groups:
    folder=raw/('roll-nominal-hip' if arm.startswith('candidate') else 'roll-nominal-load')
    with np.load(folder/arm/'selected-first/entry/window.npz') as f:
        frames[arm]={k:f[k][:70,[85,649]] for k in ['qpos','ground_contact','head_contact','foot_contact','angle','weighted']}
np.savez_compressed(out/'replay.npz',**{a+'_'+k:v for a in frames for k,v in frames[a].items()})
enc=imageio_ffmpeg.write_frames(str(clip),(896,688),fps=15,codec='libx264',quality=8)
enc.send(None)
try:
    with mj.Renderer(model,width=448,height=244) as renderer:
        for idx,world in enumerate([85,649]):
            a,b,c,d=frames['original-a']['qpos'][0,idx,3:7]
            cam.azimuth=90+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
            for k in range(613,656):
                screen=Image.new('RGB',(896,688),'#102331')
                draw=ImageDraw.Draw(screen)
                for j,(arm,title) in enumerate(groups):
                    x,y=448*(j%2),344*(j//2)
                    frame={name:v[k-601,idx] for name,v in frames[arm].items()}
                    pose=frame['qpos']
                    data.qpos[:]=pose
                    mj.mj_forward(model,data)
                    cam.lookat[:]=(pose[0],pose[1],.117)
                    renderer.update_scene(data,camera=cam)
                    screen.paste(Image.fromarray(renderer.render()),(x,y+35))
                    draw.text((x+12,y+5),f'{world}号｜{title}｜第{k}步',fill='white',font=font)
                    contact='、'.join(s for flag,s in zip([frame['head_contact'],*frame['foot_contact']],['头部','左脚','右脚']) if flag)
                    contact=contact or ('其他部位' if frame['ground_contact'] else '未接地')
                    draw.text((x+12,y+284),'拍末接触　'+contact,font=font,fill='#81e4d2' if frame['ground_contact'] else '#ffc277')
                    angle=min(frame['angle'],frame['weighted'])
                    draw.text((x+12,y+310),f'右髋俯仰{pose[18]:.4f}rad　有效转角{angle:.2f}°',font=font,fill='white')
                if idx==0 and k==625:screen.save(out/'step-625.png')
                for _ in range(12 if k in [618,622,625,630,646] else 3):
                    enc.send(screen.tobytes())
                    steps.append([world,k])
finally:
    enc.close()
reader=imageio_ffmpeg.read_frames(str(clip))
meta=next(reader)
assert meta['fps']==15 and sum(1 for _ in reader)==len(steps)
(out/'clip.json').write_text(json.dumps(dict(steps=steps,fps=15,count=len(steps),sha256=hashlib.sha256(clip.read_bytes()).hexdigest()))+'\n')
print(len(steps),len(steps)/15,clip.stat().st_size)
