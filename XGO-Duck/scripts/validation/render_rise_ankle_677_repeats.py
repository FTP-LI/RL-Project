"""Measured poses at every 20ms tick. Only the playback time changes."""
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import csv,json,hashlib
import imageio_ffmpeg
import numpy as np
import mujoco as mj
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-ankle-677-repeats'
meta=json.loads((out/'receipt.json').read_bytes())
holds={350,401,550}|{v['fork'] for v in meta['arms'].values()}
tags=['run1','run2','run3','run4']
labels=['第1组','第2组','第3组','第4组']
with (out/'pairs.csv').open() as f:head={v['tag']:int(v['head350']) for v in csv.DictReader(f)}
series={}
order={}
for tag in tags:
    with np.load(out.parent/'rise-load-timing'/'677.npz') as earlier:
        prefix=earlier['pre_q']
        assert len(prefix)==meta['snapshots'][tag]['clock']-175
    with np.load(out/(tag+'.npz')) as z:
        series[tag]=np.stack([np.concatenate([prefix,q]) for q in z['q']])
        order[tag]=[meta['snapshots'][tag]['order'].index(x) for x in ['original-a','original-b','alternate-a','alternate-b']]
with (out/'motion.csv').open() as fp:
    rows={(r['tag'],r['arm'],int(r['k'])):r for r in csv.DictReader(fp)}
model=mj.MjModel.from_binary_path(str(base/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'))
model.vis.quality.offsamples=1
model.vis.quality.shadowsize=512
data=mj.MjData(model)
cam=mj.MjvCamera();cam.distance=.45;cam.elevation=-14
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',15)
size=(1280,960);fps=12
clip=out/'ankle.mp4'
enc=imageio_ffmpeg.write_frames(str(clip),size,fps=fps,codec='libx264',quality=7)
enc.send(None)
timeline=[];still=[]
try:
    with mj.Renderer(model,width=320,height=178) as viewer:
        for k in [*range(347,431),*range(431,550,3),550]:
            im=Image.new('RGB',size,'#112632')
            draw=ImageDraw.Draw(im)
            for i,tag in enumerate(tags):
                a,b,c,d=series[tag][0,0,3:7]
                cam.azimuth=70+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                snap=meta['snapshots'][tag]
                for j,h in enumerate(order[tag]):
                    x,y=320*j,240*i
                    q=series[tag][h,k-175]
                    arm=snap['order'][h]
                    row=rows.get((tag,arm,k))
                    data.qpos[:]=q
                    mj.mj_forward(model,data)
                    cam.lookat[:]=[q[0],q[1],.11]
                    viewer.update_scene(data,camera=cam)
                    viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                    im.paste(Image.fromarray(viewer.render()),(x,y+27))
                    info=meta['arms'][tag+'-'+arm]
                    group='右踝原样' if arm.startswith('original') else ('增量减半' if info['applied'] else '未触发')
                    title=f'{labels[i]}｜{"甲乙"[j%2]}（{group}）｜第{k}步'
                    color='#85e6d0' if j<2 else '#ffca87'
                    draw.text((x+8,y+2),title,font=font,fill=color)
                    desc='共同轨迹' if k<snap['first'] else '站立接手'
                    if k==350:desc='刷新后头部接触　'+('是' if head[tag] else '否')
                    if row:
                        desc='等待中' if not info['entry'] or k<info['entry'] else '接手' if k==info['entry'] else '已接手'
                        if k==info['fork']:
                            desc=f'第9拍　右踝目标变化{info["requested"]-info["prior"]:+.5f}rad'
                        elif k<384:desc+=f'　右脚承重为体重的{float(row["right"])*100:.1f}%'
                        else:desc+=f'　{float(row["speed"]):.4f}rad/s　倾角{float(row["tilt"]):.1f}°'
                        if k>=401:
                            desc+='　'+('合格' if row['good']=='1' else '失分')
                    draw.text((x+8,y+207),desc,font=font,fill='white')
                    draw.rectangle((x+10,y+231,x+309,y+235),fill='#465e6a')
                    for t in range(401,k+1):
                        dx=x+10+2*(t-401)
                        draw.rectangle((dx,y+231,dx+1,y+235),fill='#75dbaf' if rows[tag,arm,t]['good']=='1' else '#ff735f')
            if k in holds:
                name=f'step-{k}.png';im.save(out/name);still.append(name)
            for _ in range(9 if k in holds else 1):
                enc.send(im.tobytes());timeline.append(k)
            if k%50==0:print('Rendered',k,flush=True)
finally:enc.close()
dec=imageio_ffmpeg.read_frames(str(clip));props=next(dec)
assert props['fps']==fps and tuple(props['size'])==size and sum(1 for _ in dec)==len(timeline)
hashes={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in [clip.name]+still}
(out/'clip.json').write_text(json.dumps(dict(fps=fps,frames=timeline,hashes=hashes,sources=meta['traces'],order=order))+'\n')
print('verified frames',len(timeline))
