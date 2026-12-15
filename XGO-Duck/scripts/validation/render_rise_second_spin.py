"""Two separate clocks: 4ms focal solves then 20ms full-batch decision states."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
import numpy as np
import json,hashlib,mujoco as mj,csv
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-second-spin';batch=out.parent/'rise-knee-batch'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(file):
    with (out/file).open() as fh:return list(csv.DictReader(fh))
def load(f):
    with np.load(f) as z:return dict(z)
order=[f'{i}-{s}' for i in (1,2) for s in ['baseline-a','probe-a','probe-b','baseline-b']]
poses=load(batch/'poses.npz')
readings={(r['role'],int(r['world']),int(r['k'])):r for r in rows('before.csv')}
sources={'batch':sha(batch/'poses.npz')}
samples={}
for tag,path in [('ABBA','rise-spin-steps'),('BAAB','rise-spin-order'),('ABAB','rise-second-spin')]:
    f=out.parent/path/'677.npz';sources[tag]=sha(f);samples[tag]=load(f)
    assert sources[tag]==json.loads((f.parent/'receipt.json').read_bytes())['trace']
cases=[r for r in rows('cases.csv') if r['second']]
cases.sort(key=lambda r:(r['kind']!='long',r['schedule']=='ABAB',r['second']))
assert len(cases)==5 and cases[-1]['schedule']=='ABAB'
labels=[('长中断'+c['zero_ms']+'ms') if c['kind']=='long' else
        (('新重放' if c['schedule']=='ABAB' else '原对照')+(c['zero_ms']+'ms' if c['zero_ms'] else '未卸力')) for c in cases]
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
        last=min(4*(len(samples[c['schedule']]['sub'][0])-1-5*(int(c['second'])-356)) for c in cases)
        assert last==216
        for phase,n in [('local',x) for x in range(-100,last+1,4)]+[('batch',x) for x in range(350,411)]:
            im=Image.new('RGB',size,'#102338');draw=ImageDraw.Draw(im)
            if phase=='local':
                draw.text((15,12),f'677号  /  对齐第二段转速提醒    {n:+d}ms',font=large,fill='white')
                draw.text((15,49),'上方两遍长中断与三遍对照。每帧4ms，左膝差值用最近一次发令前读数，左脚载荷取本次求解。',font=small,fill='#bbdaef')
                for j,c in enumerate(cases):
                    u=order.index(c['arm']);z=samples[c['schedule']];origin=int(c['second'])-356
                    t=5*origin+n//4;i=t//5
                    row=z['sub'][u,t];q=row[:21]
                    gap=float(z['obs'][u,i,9])-.005-float(z['prev'][u,i,3])
                    pose(j%3*400+8,j//3*305+87,q,z['q'][u,origin],labels[j]+f'    第{i+356}步  求解{t%5+1}/5',
                         f'左脚 {row[83]*100:5.1f}%   右脚 {row[84]*100:5.1f}%',f'左膝差 {gap:+.3f}rad   合格 {c["stable"]}/150拍')
                for k,text in enumerate(['读图','0ms为第二段提醒开始','只在0ms检查左膝差值','左膝差 = 观测角 − 上一拍目标','0.24rad仅用于离线试算']):
                    draw.text((824,420+42*k),text,font=small,fill='white')
            else:
                draw.text((15,12),f'原全批双膝反馈  /  对齐实际步号    第{n}步    距评分起点 {(n-401)*20:+d}ms',font=large,fill='white')
                draw.text((15,49),'每帧20ms。第401步开始逐拍评分，发令影响下一拍。读数是观测转速，评分使用实际转速。',font=small,fill='#bbdaef')
                for j,w in enumerate([297,439,677]):
                    i=poses['worlds'].tolist().index(w)
                    for h,role in enumerate(['phase-a','phase-b']):
                        r=readings[role,w,n];q=poses['q'][h+2,n-176,i]
                        tag=('评分前' if n<401 else '合格' if r['passed']=='1' else '失分')
                        pose(j*400+8,h*305+87,q,poses['q'][2,0,i],f"{w}号  {'甲乙'[h]}    {tag}",
                             f"读数 {float(r['observed']):.2f}   实际 {float(r['actual']):.2f} rad/s",
                             f"倾角 {float(r['tilt']):.1f}°    左脚 {100*float(r['left']):.1f}%")
            if (phase,n) in [('local',0),('local',180),('batch',393),('batch',401)]:
                f=out/f'{phase}-{n}.png';im.save(f);files.append(f)
            for _ in range(13 if n in (-100,0,152,204,350,380,393,401,402) else 1):
                frames.append([phase,n]);enc.send(im.tobytes())
finally:enc.close()
reader=ff.read_frames(str(clip));props=next(reader)
assert tuple(props['size'])==size and props['fps']==fps and sum(1 for _ in reader)==len(frames)
(out/'film.json').write_text(json.dumps(dict(sources=sources,images={f.name:sha(f) for f in files},frames=frames,fps=fps,
    labels=labels,order=[[r['schedule'],r['arm']] for r in cases]))+'\n')
print('Verified movie',len(frames),'frames')
