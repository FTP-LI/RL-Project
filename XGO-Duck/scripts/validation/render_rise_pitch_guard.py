"""Render the trajectory excerpt from measured states. The k175 fork has one shared prefix."""
import csv,json,hashlib
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import imageio_ffmpeg
import numpy as np
import mujoco as mj


base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-pitch-guard'
raw=base/'records/evaluations'/out.name
changed=json.loads((out/'comparison.json').read_bytes())['changed']
with (out/'motion.csv').open() as fp:
    rows={(r['role'],int(r['world']),int(r['k'])):r for r in csv.DictReader(fp)}
with (out/'handoff.csv').open() as fp:
    timing={(r['role'],int(r['world'])):r for r in csv.DictReader(fp)}
roles=['selected-first','selected-repeat','pitch-guard']
labels=['原控制甲','原控制乙','左髋单拍']
import sys
watch='--watch' in sys.argv
worlds=[346,167,465] if watch else [439,677,297]
prefix='watch-' if watch else ''
with np.load(base/'records/experiments'/out.name/'poses.npz') as z:
    ids=list(z['ids'])
    poses=np.stack([z[r][:,[ids.index(w) for w in worlds]] for r in roles])
np.savez_compressed(out/(prefix+'excerpt.npz'),qpos=poses,worlds=worlds,roles=roles,control=np.arange(101,601))
model=mj.MjModel.from_binary_path(str(raw/'selected-first/pivot-journal/native-planner.mjb'))
model.vis.quality.offsamples=1
model.vis.quality.shadowsize=512
data=mj.MjData(model)
cam=mj.MjvCamera()
cam.distance=.55
cam.elevation=-13
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',15)
steps=[*range(176,300,4),*range(300,431),*range(431,550,3),550]
clip=out/(prefix+'rise.mp4')
size=(1008,256*len(worlds))
enc=imageio_ffmpeg.write_frames(str(clip),size,fps=12,codec='libx264',quality=7)
enc.send(None)
try:
    with mj.Renderer(model,width=336,height=196) as viewer:
        for k in steps:
            im=Image.new('RGB',size,'#102331')
            draw=ImageDraw.Draw(im)
            for i,w in enumerate(worlds):
                a,b,c,d=poses[0,74,i,3:7]
                cam.azimuth=70+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                for j,role in enumerate(roles):
                    x,y=336*j,256*i
                    q=poses[j,k-101,i]
                    data.qpos[:]=q
                    mj.mj_forward(model,data)
                    cam.lookat[:]=[q[0],q[1],.11]
                    viewer.update_scene(data,camera=cam)
                    viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                    im.paste(Image.fromarray(viewer.render()),(x,y+28))
                    row=rows[role,w,k]
                    contact='、'.join(t for key,t in [('head','头'),('left','左脚'),('right','右脚')] if row[key+'_fresh']=='1') or '无头脚接触'
                    tilt=float(row['tilt_deg'])
                    gate=timing.get((role,w))
                    desc='起身'
                    if gate and k>=int(gate['eligible']):
                        desc='已交接' if gate['entry'] and k>=int(gate['entry']) else '等待'
                        if j==2 and w in changed and k==int(gate['test_k']):desc='左髋修正'
                    draw.text((x+8,y+3),f'{w}号｜{labels[j]}｜第{k}步｜{desc}',font=font,fill='#90f5dc' if j==2 else 'white')
                    draw.text((x+8,y+228),f'倾角{tilt:.1f}°　{float(row["speed_rad_s"]):.2f}rad/s　{contact}',font=font,fill='#85e6d0' if row['stable']=='1' else '#f9c077')
            if k==401:im.save(out/(prefix+'step-401.png'))
            enc.send(im.tobytes())
finally:
    enc.close()
dec=imageio_ffmpeg.read_frames(str(clip))
meta=next(dec)
assert meta['fps']==12 and sum(1 for _ in dec)==len(steps)
(out/(prefix+'clip.json')).write_text(json.dumps(dict(steps=steps,fps=12,worlds=worlds,sha256=hashlib.sha256(clip.read_bytes()).hexdigest()))+'\n')
print('verified frames',len(steps),worlds)
