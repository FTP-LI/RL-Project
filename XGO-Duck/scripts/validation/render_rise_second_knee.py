"""Measured poses at every 20ms tick. Only the playback time changes."""
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import csv,json,hashlib
import imageio_ffmpeg
import numpy as np
import mujoco as mj
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-second-knee'
meta=json.loads((out/'receipt.json').read_bytes())
holds={401,550}|{v['first'] for v in meta['branches'].values()}
tags=['297','677','439','465']
labels=['297号','677号','439号','465号']
series={}
order={}
for tag in tags:
    with np.load(out.parent/'rise-load-timing'/(tag+'.npz')) as earlier:
        prefix=earlier['pre_q']
        assert len(prefix)==meta['snapshots'][tag]['clock']-175
    with np.load(out/(tag+'.npz')) as z:
        series[tag]=np.stack([np.concatenate([prefix,z['pre_q'][j],q]) for j,q in enumerate(z['q'])])
        order[tag]=[meta['snapshots'][tag]['order'].index(x) for x in ['baseline-a','baseline-b','probe-a','probe-b']]
with (out/'motion.csv').open() as fp:
    rows={(r['tag'],r['arm'],int(r['k'])):r for r in csv.DictReader(fp)}
model=mj.MjModel.from_binary_path(str(base/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'))
model.vis.quality.offsamples=1
model.vis.quality.shadowsize=512
data=mj.MjData(model)
cam=mj.MjvCamera();cam.distance=.45;cam.elevation=-14
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',15)
size=(1280,960);fps=12
clip=out/'phase.mp4'
enc=imageio_ffmpeg.write_frames(str(clip),size,fps=fps,codec='libx264',quality=7)
enc.send(None)
timeline=[];still=[]
try:
    with mj.Renderer(model,width=320,height=178) as viewer:
        for k in [*range(175,300,4),*range(300,431),*range(431,550,2),550]:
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
                    group='基准' if arm.startswith('baseline') else ('单拍减量' if meta['branches'][tag]['eligible'] else '未改令')
                    title=f'{labels[i]}｜{"甲乙"[j%2]}（{group}）｜第{k}步'
                    color='#85e6d0' if j<2 else '#ffca87'
                    draw.text((x+8,y+2),title,font=font,fill=color)
                    desc='共同轨迹' if k<info['entry'] else '交接首拍'
                    if row:
                        if k==info['first']:
                            desc=f'右膝本拍增量 {(info["changed"]-info["prev"])*1000:.2f}mrad'
                        elif k<info['first']+6:
                            desc=f'+{20*(k-info["first"])}ms   右膝实测 {float(row["knee"]):.5f}rad'
                        else:
                            desc=f'{float(row["speed"]):.2f}rad/s　倾角{float(row["tilt"]):.1f}°'
                        if k>=401:desc+='　'+('合格' if row['good']=='1' else '失分')
                    draw.text((x+8,y+207),desc,font=font,fill='white')
                    draw.rectangle((x+10,y+231,x+309,y+235),fill='#465e6a')
                    for t in range(401,k+1):
                        dx=x+10+2*(t-401)
                        draw.rectangle((dx,y+231,dx+1,y+235),fill='#75dbaf' if rows[tag,arm,t]['good']=='1' else '#ff735f')
            if k in (meta['branches']['677']['first'],401,550):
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
