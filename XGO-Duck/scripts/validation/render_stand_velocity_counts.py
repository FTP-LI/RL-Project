"""Render the trajectory excerpt from measured states. The k341 fork has one shared prefix."""
import csv,json,hashlib
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import imageio_ffmpeg
import numpy as np
import mujoco as mj
from plot_roll_neck_ablation import apply_figure_style,plt

base=Path(__file__).resolve().parents[2]
out=base/'records/reports/stand-velocity-counts'
raw=base/'records/evaluations'/out.name
with (out/'gate.csv').open() as h:
    changes={(int(t['world']),int(t['k'])) for t in csv.DictReader(h) if t['role']=='velocity-counts' and float(t['delta'])>2e-5}

with (out/'motion.csv').open() as fp:
    rows={(r['role'],int(r['world']),int(r['k'])):r for r in csv.DictReader(fp)}
roles=['selected-first','selected-repeat','velocity-counts']
labels=['原控制甲','原控制乙','转速量化']
worlds=[297,439,346,167,677]
prefix=''
with np.load(base/'records/experiments'/out.name/'poses.npz') as z:
    ids=list(z['ids'])
    poses=np.stack([z[r][:,[ids.index(w) for w in worlds]] for r in roles])
np.savez_compressed(out/(prefix+'excerpt.npz'),qpos=poses,worlds=worlds,roles=roles,control=np.arange(101,601))
apply_figure_style(sizes=(11,10,9))
fig,axes=plt.subplots(len(worlds),1,figsize=(8.6,2.5*len(worlds)+.5),layout='constrained',squeeze=False)
for idx,w in enumerate(worlds):
    ax=axes[idx,0]
    for role,l,c,style in zip(roles,['Original A','Original B','Knee hold'],['#36569d','#df6129','#01796e','#7a3287'],['-','--','-.' ,':']):
        steps=range(176,551)
        ax.plot(steps,[float(rows[role,w,k]['tilt_deg']) for k in steps],c=c,label=l,ls=style)
    ax.axhline(15,color='k',ls=':',lw=1)
    ax.axvspan(401,550,color='#c3dacb',alpha=.3)
    ax.set(title=f'World {w}',ylabel='Tilt (deg)',xlim=(175,550))
    if idx==0:ax.legend(frameon=False,ncol=4,fontsize=9)
    if idx==len(worlds)-1:ax.set_xlabel('Control step')
fig.savefig(out/(prefix+'tilt.png'),dpi=135)
plt.close(fig)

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
                    active=j==2 and (w,k) in changes
                    draw.text((x+8,y+3),f'{w}号｜{labels[j]}｜第{k}步'+('  目标改变' if active else ''),font=font,fill='#ffe274' if active else 'white')
                    draw.text((x+8,y+228),f'倾角{tilt:.1f}°　{float(row["speed_rad_s"]):.2f}rad/s　{contact}',font=font,fill='#85e6d0' if row['stable']=='1' else '#f9c077')
            if k in (341,355,368,401):im.save(out/(prefix+f'step-{k}.png'))
            enc.send(im.tobytes())
finally:
    enc.close()
dec=imageio_ffmpeg.read_frames(str(clip))
meta=next(dec)
assert meta['fps']==12 and sum(1 for _ in dec)==len(steps)
(out/(prefix+'clip.json')).write_text(json.dumps(dict(steps=steps,fps=12,worlds=worlds,sha256=hashlib.sha256(clip.read_bytes()).hexdigest()))+'\n')
print('verified frames',len(steps),worlds)
