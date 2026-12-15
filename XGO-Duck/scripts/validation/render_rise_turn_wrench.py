"""Recover a common view for every replay, keeping exact control numbers and timestamps."""
import csv,hashlib,json
from pathlib import Path
import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image,ImageFont,ImageDraw
root=Path(__file__).resolve().parents[2]
stage='rise-turn-wrench'
out=root/'records/reports'/stage
local=root/'records/experiments'/stage
roles=['alternate-a','alternate-b','phase-a','phase-b']
titles=['局部甲','局部乙','补录甲','补录乙']
ids=[297,677]
model_file=root/'records/evaluations'/stage/roles[2]/'pivot-journal/native-planner.mjb'
with np.load(local/'poses.npz') as f:
    indices=[f['ids'].tolist().index(w) for w in ids]
    qnew=np.stack([f[r][246:450,indices] for r in roles[2:]])
older=out.parent/'rise-knee-phase'
meta=json.loads((older/'receipt.json').read_bytes())
past=[]
for w in ids:
    snap=meta['snapshots'][str(w)]
    assert snap['clock']==347
    with np.load(older/(str(w)+'.npz')) as z:
        past.append(z['q'][[snap['order'].index(r) for r in roles[:2]]])
q=np.concatenate([np.stack(past,axis=2),qnew])
assert q.shape==(4,204,2,21) and np.isfinite(q).all()
np.savez_compressed(out/'poses.npz',q=q,worlds=ids,controls=np.arange(347,551),roles=roles)
def read(name):
    with (out/name).open() as f:return list(csv.DictReader(f))
motion={(r['role'],int(r['world']),int(r['k'])):r for r in read('motion.csv')}
focus={(r['role'],int(r['world'])):r for r in read('focus.csv')}
with (older/'motion.csv').open() as f:
    for r in csv.DictReader(f):
        side=r['arm'];w=int(r['tag'])
        if side in roles[:2] and w in ids:
            motion[side,w,int(r['k'])]=dict(speed_rad_s=r['speed'],tilt_deg=r['tilt'],stable=r['good'])
            focus[side,w]=dict(entry=r['entry'])
entries={int(v['entry']) for k,v in focus.items() if k[1] in ids and v['entry']}
rows=read('wrenches.csv')
def profile(r):
    data=[v for v in rows if v['role']==r and int(v['world'])==677 and 374<=int(v['k'])<402]
    assert len(data)==140
    return np.stack([np.cumsum([4*float(t[key+'_Nm']) for t in data]) for key in ('left','right')])
lines=[profile(r) for r in roles]
scale=52/np.max(np.abs(lines))
frames=[*range(347,412),*range(412,550,4),550]
holds=entries|{380,394,401,402,550}
model=mj.MjModel.from_binary_path(str(model_file))
model.vis.quality.offsamples=1
model.vis.quality.shadowsize=512
data=mj.MjData(model)
cam=mj.MjvCamera();cam.distance=.45;cam.elevation=-14
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',15)
size=(1280,640);fps=12
clip=out/'handoff.mp4'
enc=imageio_ffmpeg.write_frames(str(clip),size,fps=fps,codec='libx264',quality=7)
enc.send(None)
timeline=[];still=[]
try:
    with mj.Renderer(model,width=320,height=178) as viewer:
        for k in sorted(set(frames)|holds):
            im=Image.new('RGB',size,'#102535')
            draw=ImageDraw.Draw(im)
            for i,w in enumerate(ids):
                a,b,c,d=q[0,0,i,3:7]
                cam.azimuth=70+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                for j,arm in enumerate(roles):
                    x,y=320*j,240*i
                    pose=q[j,k-347,i]
                    row=motion[arm,w,k]
                    data.qpos[:]=pose
                    mj.mj_forward(model,data)
                    cam.lookat[:]=[pose[0],pose[1],.11]
                    viewer.update_scene(data,camera=cam)
                    viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                    im.paste(Image.fromarray(viewer.render()),(x,y+27))
                    entry=int(focus[arm,w]['entry'] or 999)
                    state='起身' if entry>k else '接手' if k==entry else '站立控制'
                    color='#85e6d0' if j<2 else '#ffca87'
                    draw.text((x+8,y+2),f'{w}号　{titles[j]}　第{k}步　{state}',font=font,fill=color)
                    score=('合格' if row['stable']=='1' else '失分') if k>=401 else ''
                    desc=f'倾角{float(row["tilt_deg"]):.1f}°　转速{float(row["speed_rad_s"]):.2f}rad/s　{score}'
                    draw.text((x+8,y+207),desc,font=font,fill='white')
                    draw.rectangle((x+10,y+231,x+309,y+235),fill='#465e6a')
                    for t in range(401,k+1):
                        dx=x+10+2*(t-401)
                        draw.rectangle((dx,y+231,dx+1,y+235),fill='#75dbaf' if motion[arm,w,t]['stable']=='1' else '#ff735f')
            for j,arr in enumerate(lines):
                x=320*j+14
                draw.text((x,488),'677号角冲量　左脚',font=font,fill='#75dbaf')
                draw.text((x+138,488),'右脚',font=font,fill='#ffb158')
                draw.text((x+185,488),'mN·m·s',font=font,fill='white')
                end=max(0,min(140,5*(k-374)))
                draw.line((x,569,x+280,569),fill='#6a7d85')
                for i,col in enumerate(('#75dbaf','#ffb158')):
                    path=[(x,569)]+[(x+2*(idx+1),569-val*scale) for idx,val in enumerate(arr[i,:end])]
                    if end:draw.line(path,fill=col,width=2)
                    value=arr[i,end-1] if end else 0
                    draw.text((x+115*i,615),('左' if i==0 else '右')+f'{value:+.3f}',font=font,fill=col)
                draw.text((x+210,615),'374至402步',font=font,fill='white')
            if k in (380,401,550):
                name=f'step-{k}.png';im.save(out/name);still.append(name)
            for _ in range(8 if k in holds else 1):
                enc.send(im.tobytes());timeline.append(k)
            if k in (176,330,350,390,401,550):print('Rendered',k,flush=True)
finally:enc.close()
dec=imageio_ffmpeg.read_frames(str(clip));props=next(dec)
assert props['fps']==fps and tuple(props['size'])==size and sum(1 for _ in dec)==len(timeline)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
hashes={name:sha(out/name) for name in [clip.name,'poses.npz','focus.csv','motion.csv','wrenches.csv']+still}
(out/'film.json').write_text(json.dumps(dict(fps=fps,frames=timeline,hashes=hashes,
    model=sha(model_file),roles=roles,worlds=ids),indent=2)+'\n')
print('verified frames',len(timeline))
