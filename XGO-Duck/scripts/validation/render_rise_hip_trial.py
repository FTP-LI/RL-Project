"""Film all 4 paired responses in a shared three-panel view from the exact archived positions."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
from PIL import Image,ImageFont,ImageDraw
import imageio_ffmpeg
import mujoco as mj
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-hip-trial'
proof=json.loads((out/'receipt.json').read_bytes())
idx=proof['worlds'].index(297)
with np.load(out/'states.npz') as z:
    poses={k[:-2]:z[k][:,idx] for k in z.files if k.endswith('_q') and '_sub_' not in k}

with (out/'motion.csv').open() as f:rows={(r['scene'],int(r['k'])):r for r in csv.DictReader(f)}
with (out/'summary.csv').open() as f:cross={x['scene']:x['crossed'] for x in csv.DictReader(f)}
model=mj.MjModel.from_binary_path(str(base/'records/evaluations/rise-pitch-guard/selected-first/pivot-journal/native-planner.mjb'))
model.vis.quality.offsamples=1
model.vis.quality.shadowsize=512
data=mj.MjData(model)
cam=mj.MjvCamera();cam.distance=.475;cam.elevation=-23
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',17)
big=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',20)
clip=out/'trial.mp4'
size=(1024,720)
enc=imageio_ffmpeg.write_frames(str(clip),size,fps=10,codec='libx264',quality=8)
enc.send(None);timeline=[]
try:
    with mj.Renderer(model,width=496,height=246) as viewer:
        for n in range(1,5):
            a,b,c,d=poses[f'p{n}-a'][0,3:7]
            cam.azimuth=65+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
            cam.lookat[:]=[*poses[f'p{n}-a'][0,:2],.11]
            for k in range(362,421):
                img=Image.new('RGB',size,'#102238');draw=ImageDraw.Draw(img)
                draw.text((13,7),f'297号   第{n}次恢复   第{k}步   '+('评分前' if k<401 else f'评分窗口  {k-400}/20'),font=big,fill='white')
                draw.text((575,11),'总转速上限1rad/s    橙色表示超限    局部回放',font=font,fill='#ffd38b')
                held=False
                for j,(arm,label) in enumerate([('a','对照A'),('b','对照B'),('cap','侧摆限幅')]):
                    x=8+512*(j%2);y=40+337*(j//2)
                    name=f'p{n}-'+arm
                    r=rows[name,k]
                    fired=r['trigger']=='1';held|=fired
                    draw.text((x+5,y),label,font=big,fill='#b7dbff' if j<2 else '#78e7c7')
                    if fired:draw.text((x+268,y),'侧摆增量限至0.02rad',font=font,fill='#ffce76')
                    data.qpos[:]=poses[name][k-362];mj.mj_forward(model,data)
                    viewer.update_scene(data,camera=cam)
                    viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                    img.paste(Image.fromarray(viewer.render()),(x,y+29))
                    sp=float(r['speed'])
                    draw.text((x+5,y+278),f"总转速 {sp:.3f}rad/s   绕竖直轴 {float(r['yaw']):+.3f}rad/s",font=font,fill='#ffce76' if sp>1 else '#e9f4ff')
                    mark='评分前' if k<401 else ('本拍合格' if r['ok']=='1' else '本拍未通过')
                    draw.text((x+5,y+302),f"左脚 {float(r['left_bw']):.0%}体重   右脚 {float(r['right_bw']):.0%}体重   {mark}",font=font,fill='#d8e7ef')
                # Fourth panel shows all traces up to the current recorded sample.
                x=528;y=394
                draw.text((x,y),'总转速随步号变化',font=big,fill='white')
                top=max(5,int(np.ceil(max(float(r['speed']) for r in rows.values()))));scale=208/top
                for val in range(top+1):
                    h=y+233-scale*val
                    draw.line((x+32,h,x+452,h),fill='#c59a5e' if val==1 else '#314459')
                    draw.text((x+3,h-9),str(val),font=font,fill='#dceafa')
                for u in [362,372,382,392,401,410,420]:
                    draw.text((x+17+7.2*(u-362),y+240),str(u),font=font,fill='#dceafa')
                for li,(arm,caption,color) in enumerate([('a','对照A','#8bbaff'),('b','对照B','#eddabe'),('cap','侧摆限幅','#48e5c2')]):
                    points=[(x+32+7.2*(u-362),y+233-scale*float(rows[f'p{n}-'+arm,u]['speed'])) for u in range(362,k+1)]
                    if len(points)>1:draw.line(points,fill=color,width=3)
                    draw.text((x+25+li*145,y+273),caption,font=font,fill=color)
                if k==369:img.save(out/f'window-{n}.png')
                for _ in range(6 if held or k in (362,365,369,401,420) else (2 if k<=373 or 401<=k<=410 else 1)):
                    enc.send(img.tobytes());timeline.append([n,k])
finally:enc.close()
dec=imageio_ffmpeg.read_frames(str(clip));info=next(dec)
assert info['fps']==10 and sum(1 for _ in dec)==len(timeline)
def sha(f):return hashlib.sha256((out/f).read_bytes()).hexdigest()
(out/'clip.json').write_text(json.dumps(dict(fps=10,timeline=timeline,hashes={f:sha(f) for f in ['trial.mp4','motion.csv','states.npz',*[f'window-{n}.png' for n in range(1,5)]]}),indent=2)+chr(10))
print('Verified',len(timeline),'frames')
