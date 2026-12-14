"""Render the trajectory excerpt from measured states. The k342 fork has one shared prefix."""
import csv,json,hashlib
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import imageio_ffmpeg
import numpy as np
import mujoco as mj
from plot_roll_neck_ablation import apply_figure_style,plt

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-head-free-streak'
prior=out
raw=base/'records/evaluations'/prior.name

with (out/'timing.csv').open() as h:
    starts={(r['role'],int(r['world'])):int(r['first']) for r in csv.DictReader(h) if r['first']}
with np.load(prior/'handoff-traces.npz') as h:src=dict(h)
roles=list(src['roles']);worlds=[297,439,677]
labels=['原控制甲','原控制乙','连续离地']
index=[]
with (prior/'gate.csv').open() as f:
    held={(r['role'],int(r['world']),int(r['k'])):int(r['contact']) for r in csv.DictReader(f)}
model=mj.MjModel.from_binary_path(str(raw/'selected-first/pivot-journal/native-planner.mjb'))
model.vis.quality.offsamples=1
model.vis.quality.shadowsize=512
data=mj.MjData(model)
cam=mj.MjvCamera()
cam.distance=.36
cam.elevation=-7
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',15)

steps=list(range(0,61,4))+list(range(80,461,20))
with np.load(out/'intervals.npz') as a:sol=dict(a)
clip=out/'contact.mp4'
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
                    k=starts[role,w]
                    l=(k-342)*5+offset//4-1
                    assert 0<=l<440
                    head,left,right=sol['bw'][j,l,n]
                    q=np.r_[sol['q'][j,l,n],sol['joints'][j,l,i]]
                    speed=float(np.linalg.norm(sol['v'][j,l,n]))
                    flag=held[role,w,k+offset//20] if offset%20==0 else -1
                    index.append([w,j,offset,k,float(head),float(left),float(right),speed,flag,hashlib.sha256(q.tobytes()).hexdigest()])
                    data.qpos[:]=q
                    mj.mj_forward(model,data)
                    cam.lookat[:]=[q[0],q[1],.085]
                    viewer.update_scene(data,camera=cam)
                    viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                    im.paste(Image.fromarray(viewer.render()),(x,y+28))

                    flagname={0:'读数离地',1:'读数接触',-1:'拍间'}[flag]
                    draw.text((x+5,y+4),f'{w}号 {labels[j]}  +{offset}ms  {flagname}',font=font,fill='white' if flag<0 else '#ffdc77')
                    draw.text((x+6,y+228),f'头{head:.3f}  左{left:.2f}  右{right:.2f}  转速{speed:.2f}rad/s',font=font,fill='#ffb973' if head>0 else '#92e4d7')
            if offset in (0,8,20,40,60):im.save(out/f'contact-{offset}ms.png')
            enc.send(im.tobytes())
finally:
    enc.close()
reader=imageio_ffmpeg.read_frames(str(clip))
meta=next(reader)
assert meta['fps']==5 and sum(1 for _ in reader)==36
(out/'contact.json').write_text(json.dumps(dict(sha256=hashlib.sha256(clip.read_bytes()).hexdigest(),frames=index,worlds=worlds,roles=roles))+'\n')
print('Verified 36 frames',len(index),'pose/load labels')
