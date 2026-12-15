"""Compare the four measured paths on the same 20ms clock."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
import numpy as np
import json,hashlib,mujoco as mj,csv
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-before-unload';batch=out.parent/'rise-knee-batch'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(file):
    with (out/file).open() as fh:return list(csv.DictReader(fh))
def load(f):
    with np.load(f) as z:return dict(z)
order=['selected-first','selected-repeat','phase-a','phase-b']
names=['原控制甲','原控制乙','左髋对照甲','左髋对照乙']
data_pack=load(out/'poses.npz')
pose_hash=sha(out/'poses.npz')
assert json.loads((out/'packet.json').read_bytes())['pose_sha256']==pose_hash
events={(r['role'],int(r['world'])):r for r in rows('response.csv')}
trace={(r['role'],int(r['world']),int(r['k'])):r for r in rows('commands.csv')}
subjects=[297,439,677]
other=sorted({w for (role,w),r in events.items() if int(r['changed']) and w not in subjects})
subjects.extend(other)
# Keep every actual edit visible. Fill any last partial row from the same roster.
while len(subjects)%3:
    subjects.append(next(w for w in data_pack['worlds'].tolist() if w not in subjects))
model_file=root/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
assert sha(model_file)==json.loads((root/'configs/experiments/rise_second_spin.json').read_bytes())['model_hash']
model=mj.MjModel.from_binary_path(str(model_file));model.vis.quality.offsamples=1
data=mj.MjData(model);cam=mj.MjvCamera();cam.distance=.49;cam.elevation=-17
font=lambda n:ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',n)
large,small=font(22),font(16)
size=(1280,896);fps=12
clip=out/'trial.mp4';enc=ff.write_frames(str(clip),size,fps=fps,codec='libx264',quality=7)
enc.send(None);frames=[];files=[clip]
try:
    with mj.Renderer(model,width=306,height=168) as view:
        for group in range(0,len(subjects),3):
            ws=subjects[group:group+3]
            edits=[int(t['k']) for (role,w,k),t in trace.items() if w in ws and abs(float(t['received'])-float(t['normal']))>2e-5]
            focus=min(edits,default=395)
            hold={focus,401,395,*edits}
            for k in range(min(focus-10,365),416):
                im=Image.new('RGB',size,'#102338');draw=ImageDraw.Draw(im)
                draw.text((14,5),f'第{k}步    /    左髋转向单拍对照    ·    第401步起逐拍评分    ·    持稳成绩取最后150拍',font=large,fill='white')
                draw.text((14,40),'同一列使用同一遍控制。橙框表示这一拍实际改令。角度来自发令前观测，左脚载荷按体重计，每个采样间隔20ms。',font=small,fill='#bfdced')
                for i,role in enumerate(order):
                    x=320*i+7
                    draw.text((x+3,67),names[i],font=large,fill='#c4efff' if i<2 else '#ffe1a6')
                    for row,w in enumerate(ws):
                        y=105+row*262;j=data_pack['worlds'].tolist().index(w)
                        q=data_pack['q'][i,k-330,j];ref=data_pack['q'][i,30,j]
                        t=trace[role,w,k];score=events[role,w]['stable']
                        active=abs(float(t['received'])-float(t['normal']))>2e-5
                        if active:draw.rectangle((x-3,y-3,x+309,y+252),outline='#ff9e4a',width=3)
                        data.qpos[:]=q;mj.mj_forward(model,data)
                        cam.lookat[:]=[q[0],q[1],.117]
                        a,b,d,e=ref[3:7]
                        cam.azimuth=77+np.degrees(np.arctan2(2*(a*e+b*d),1-2*(d*d+e*e)))
                        view.update_scene(data,camera=cam)
                        view.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                        im.paste(Image.fromarray(view.render()),(x,y))
                        draw.text((x+4,y+172),f"{w}号   持稳 {score}/150    "+('实际改令' if active else '仅提示' if int(t['risk']) else '未改令'),font=small,fill='#ffe1a6' if active else 'white')
                        draw.text((x+4,y+198),f"前后 {float(t['pitch']):+.1f}°   左脚 {float(t['left']):.0%}",font=small,fill='#b6f0e0')
                        draw.text((x+4,y+223),f"左髋目标 {float(t['received']):+.3f}   实测 {float(t['angle']):+.3f} rad",font=small,fill='white')
                if k in hold:
                    f=out/f'group-{group//3+1}-step-{k}.png';im.save(f);files.append(f)
                for _ in range(20 if k in hold else 5 if k in edits else 2):
                    frames.append([ws,k]);enc.send(im.tobytes())
finally:enc.close()
reader=ff.read_frames(str(clip));props=next(reader)
assert tuple(props['size'])==size and props['fps']==fps and sum(1 for _ in reader)==len(frames)
(out/'trial-film.json').write_text(json.dumps(dict(source=pose_hash,images={f.name:sha(f) for f in files},
    frames=frames,fps=fps,order=order,model=sha(model_file)))+'\n')
print('Verified movie',len(frames),'frames')
