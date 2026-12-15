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

z=load(out/'sources.npz')
pose_hash=sha(out/'sources.npz')
assert json.loads((out/'sources.json').read_bytes())['hash']==pose_hash
order=[8,32,33]
table={(r['path'],int(r['k'])):r for r in rows('aligned.csv')}
model_file=root/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
assert sha(model_file)==json.loads((root/'configs/experiments/rise_second_spin.json').read_bytes())['model_hash']
model=mj.MjModel.from_binary_path(str(model_file));model.vis.quality.offsamples=1
data=mj.MjData(model);cam=mj.MjvCamera();cam.distance=.49;cam.elevation=-17
font=lambda n:ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',n)

large,small=font(24),font(18)
size=(1200,608);fps=12
clip=out/'matched.mp4';enc=ff.write_frames(str(clip),size,fps=fps,codec='libx264',quality=7)
enc.send(None);frames=[];files=[clip]
try:
    with mj.Renderer(model,width=376,height=260) as view:
        for mode,seq,marks in [('age',range(0,45),[11,21,31]),('step',range(380,401),[385,390,392,394])]:
            for tick in seq:
                im=Image.new('RGB',size,'#102338');draw=ImageDraw.Draw(im)
                title=f'按站立交接对齐    /    交接后 {tick*20}ms    /    第{tick}拍' if mode=='age' else f'按同一步号对齐    /    第{tick}步'
                draw.text((16,9),'677号    '+title,font=large,fill='white')
                draw.text((16,53),'三路均未实际改令。目标在本拍发出，实测角取发令前。脚底载荷以体重为单位。',font=small,fill='#c4edfe')
                for col,(i,label,name) in enumerate(zip(order,['reference','A','B'],['历史通过例','右踝对照甲','右踝对照乙'])):
                    x=400*col+12
                    k=int(z['entry'][i,8])+tick if mode=='age' else tick
                    t=table[label,k]
                    draw.text((x,93),f"{name}    步{k}    交接后{t['age']}拍",font=small,fill='white')
                    q=z['qpos'][i,k-342,8];data.qpos[:]=q;mj.mj_forward(model,data)
                    cam.lookat[:]=[q[0],q[1],.117]
                    a,b,d,e=z['qpos'][i,18,8,3:7]
                    cam.azimuth=77+np.degrees(np.arctan2(2*(a*e+b*d),1-2*(d*d+e*e)))
                    view.update_scene(data,camera=cam)
                    view.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                    im.paste(Image.fromarray(view.render()),(x,130))
                    left=float(t['left'])
                    for row,joint in enumerate(['left_ankle','left_hip_pitch']):
                        u=float(t[joint+'_target']);v=float(t[joint+'_angle']);p=float(t[joint+'_previous'])
                        draw.text((x,403+row*36),('左踝' if row==0 else '左髋')+f' 目标{u:+.3f}  实测{v:+.3f} rad',font=small,fill='#c9e5ff')
                    draw.text((x,475),f'左髋目标变化 {u-p:+.3f} rad',font=small,fill='#ffba75' if u<p else '#86e6bd')
                    draw.text((x,511),f"左脚 {left:.1%}    右脚 {float(t['right']):.1%}",font=small,fill='#ffba75' if left<.1 else 'white')
                    draw.text((x,549),f"绕竖直轴 {float(t['spin']):+.2f} rad/s    持稳 {t['stable']}/150",font=small,fill='#c4edfe')
                if tick in marks:
                    f=out/f'{mode}-{tick}.png';im.save(f);files.append(f)
                for _ in range(22 if tick in marks else 3):
                    frames.append([mode,tick]);enc.send(im.tobytes())
finally:enc.close()
reader=ff.read_frames(str(clip));props=next(reader)
assert tuple(props['size'])==size and props['fps']==fps and sum(1 for _ in reader)==len(frames)
(out/'film.json').write_text(json.dumps(dict(source=pose_hash,images={f.name:sha(f) for f in files},
    frames=frames,fps=fps,order=order,model=sha(model_file)))+'\n')
print('Verified movie',len(frames),'frames')
