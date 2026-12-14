"""Render the trajectory excerpt from measured states. The k341 fork has one shared prefix."""
import csv,json,hashlib
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import imageio_ffmpeg
import numpy as np
import mujoco as mj
from plot_roll_neck_ablation import apply_figure_style,plt

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-after-hold'
prior=out.parent/'rise-knee-balance'
raw=base/'records/evaluations'/prior.name

with (out/'events.csv').open() as h:
    starts={(r['role'],int(r['world'])):int(r['k']) for r in csv.DictReader(h)}
with np.load(prior/'handoff-traces.npz') as h:src=dict(h)
roles=list(src['roles']);worlds=[346,439,677]
labels=['原控制甲','原控制乙','双膝对照']
index=[]
with (prior/'gate.csv').open() as f:
    held={(r['role'],int(r['world']),int(r['k'])):int(r['held']) for r in csv.DictReader(f)}
model=mj.MjModel.from_binary_path(str(raw/'selected-first/pivot-journal/native-planner.mjb'))
model.vis.quality.offsamples=1
model.vis.quality.shadowsize=512
data=mj.MjData(model)
cam=mj.MjvCamera()
cam.distance=.36
cam.elevation=-7
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',15)

steps=list(range(51))
clip=out/'after.mp4'
size=(1008,256*len(worlds))
enc=imageio_ffmpeg.write_frames(str(clip),size,fps=5,codec='libx264',quality=8)
enc.send(None)
try:
    with mj.Renderer(model,width=336,height=196) as viewer:
        for offset in steps:
            im=Image.new('RGB',size,'#102331')
            draw=ImageDraw.Draw(im)
            for i,w in enumerate(worlds):
                n=list(src['worlds']).index(w)
                a,b,c,d=src['q'][0,0,n,3:7]
                cam.azimuth=70+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                for j,role in enumerate(roles):
                    x,y=336*j,256*i
                    k=starts[role,w]+offset
                    assert 341<=k<341+src['q'].shape[1] and 341<=k<341+src['bw'].shape[1]
                    head,left,right=src['bw'][j,k-341,n]
                    q=src['q'][j,k-341,n]
                    body=float(np.linalg.norm(src['v'][j,k-341,n,3:6]))
                    knee=held.get((role,w,k),0)
                    index.append([w,j,offset,k,float(head),float(left),float(right),body,knee])
                    data.qpos[:]=q
                    mj.mj_forward(model,data)
                    cam.lookat[:]=[q[0],q[1],.085]
                    viewer.update_scene(data,camera=cam)
                    viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                    im.paste(Image.fromarray(viewer.render()),(x,y+28))

                    draw.text((x+6,y+3),f'{w}号  {labels[j]}   第{k}步   {offset*20:+d}ms',font=font,fill='#ffdd7b' if knee else 'white')
                    draw.text((x+6,y+228),f'头{head:.2f}  左{left:.2f}  右{right:.2f}  转速{body:.2f}rad/s',font=font,fill='#ffbf62' if head>0 or min(left,right)<.10 else '#8de7cd')
            if offset in (26,34,44):im.save(out/f'after-{offset*20}ms.png')
            enc.send(im.tobytes())
finally:
    enc.close()
reader=imageio_ffmpeg.read_frames(str(clip))
meta=next(reader)
assert meta['fps']==5 and sum(1 for _ in reader)==51
(out/'after.json').write_text(json.dumps(dict(sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),frames=index,worlds=worlds,roles=roles))+'\n')
print('Verified 51 frames',len(index),'pose/load labels')
