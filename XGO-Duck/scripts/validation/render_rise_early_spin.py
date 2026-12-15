"""Two separate clocks: 4ms focal solves then 20ms full-batch decision states."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
import numpy as np
import json,hashlib,mujoco as mj,csv
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-early-spin';batch=out.parent/'rise-knee-batch'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(file):
    with (out/file).open() as fh:return list(csv.DictReader(fh))
def load(f):
    with np.load(f) as z:return dict(z)
z=load(out/'batch.npz')
order=json.loads((out/'sources.json').read_bytes())['order']
trials=[('phase-b',297),('phase-a',439),('phase-b',439),('phase-a',677),('phase-b',677),('phase-b',167)]
events={(t['role'],int(t['world'])):t for t in rows('alerts.csv')}
trace={(t['role'],int(t['world']),int(t['k'])):t for t in rows('alignment.csv')}
model_file=root/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
assert sha(model_file)==json.loads((root/'configs/experiments/rise_second_spin.json').read_bytes())['model_hash']
model=mj.MjModel.from_binary_path(str(model_file));model.vis.quality.offsamples=1
data=mj.MjData(model);cam=mj.MjvCamera();cam.distance=.44;cam.elevation=-17
font=lambda n:ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',n)
large,small=font(22),font(17)
size=(1200,704);fps=12
clip=out/'aligned.mp4';enc=ff.write_frames(str(clip),size,fps=fps,codec='libx264',quality=7)
enc.send(None);frames=[];files=[clip]
def pose(x,y,q,ref,title,first,second):
    data.qpos[:]=q;mj.mj_forward(model,data)
    cam.lookat[:]=[q[0],q[1],.119]
    a,b,d,e=ref[3:7]
    cam.azimuth=77+np.degrees(np.arctan2(2*(a*e+b*d),1-2*(d*d+e*e)))
    view.update_scene(data,camera=cam)
    view.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
    im.paste(Image.fromarray(view.render()),(x,y+29))
    for off,txt,col in [(2,title,'#ffe2ae'),(236,first,'#b6f0e0'),(263,second,'white')]:
        draw.text((x+6,y+off),txt,font=small,fill=col)
try:
    with mj.Renderer(model,width=384,height=201) as view:
        for mode,start,stop in [('second',-7,7),('age',20,44),('step',386,405)]:
            for n in range(start,stop+1):
                im=Image.new('RGB',size,'#102338');draw=ImageDraw.Draw(im)
                heading={'second':f'第二次超速确认  {n*20:+d}ms','age':f'交接后  {n*20}ms','step':f'同一步号  第{n}步'}[mode]
                draw.text((14,7),heading+'    /    双膝反馈组    ·    每帧20ms，关键帧停留',font=large,fill='white')
                draw.text((14,43),'转速单位为rad/s。读数来自控制器，实际值来自仿真。双脚载荷按体重计。第401步开始评分。',font=small,fill='#bfdced')
                ticks=[]
                for j,(role,w) in enumerate(trials):
                    e=events[role,w];i=order.index(role);h=z['worlds'][i].tolist().index(w)
                    k=n+{'second':int(e['second']),'age':int(e['entry']),'step':0}[mode]
                    t=trace[role,w,k];q=z['qpos'][i,k-330,h];ticks.append(k)
                    label='首次提示' if t['trigger']=='1' else ('已提示' if e['hit'] and k>int(e['hit']) else '')
                    pose(8+j%3*400,84+j//3*305,q,z['qpos'][i,int(e['entry'])-330,h],
                         f"{w}号{'甲' if role=='phase-a' else '乙'}    第{k}步    {label}",
                         f"读数 {float(t['observed']):.2f}    实际 {float(t['actual']):.2f}    持稳 {e['stable']}/150",
                         f"左脚 {float(t['left']):.0%}    右脚 {float(t['right']):.0%}    观测倾角 {float(t['tilt']):.1f}°")
                hold=(mode,n) in [('second',0),('age',40),('step',395),('step',401)]
                if hold:
                    file=out/f'{mode}-{n}.png';im.save(file);files.append(file)
                for _ in range(18 if hold else 5 if n in [start,stop] else 2):
                    frames.append([mode,n,ticks]);enc.send(im.tobytes())
finally:enc.close()
reader=ff.read_frames(str(clip));props=next(reader)
assert tuple(props['size'])==size and props['fps']==fps and sum(1 for _ in reader)==len(frames)
(out/'film.json').write_text(json.dumps(dict(source=sha(out/'batch.npz'),images={f.name:sha(f) for f in files},
   frames=frames,fps=fps,order=trials,model=sha(model_file)))+'\n')
print('Verified movie',len(frames),'frames')
