"""Compare the three runs with a controller-visible left-foot contact interruption."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
import numpy as np
import json,hashlib,mujoco as mj,csv
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-spin-order'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):
    with (out/f).open() as fh:return list(csv.DictReader(fh))
model_file=root/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
assert sha(model_file)==json.loads((root/'configs/experiments/rise_spin_order.json').read_bytes())['model_hash']
model=mj.MjModel.from_binary_path(str(model_file));model.vis.quality.offsamples=1
data=mj.MjData(model);cam=mj.MjvCamera();cam.distance=.405;cam.elevation=-16
cases=rows('loss.csv');clip=out/'contact.mp4';arrays=[];sources={}
for c in cases:
    folder=out if c['schedule']=='BAAB' else out.parent/'rise-spin-steps'
    m=json.loads((folder/'receipt.json').read_bytes())
    f=folder/'677.npz';sources[c['schedule']]=sha(f);assert m['trace']==sources[c['schedule']]
    with np.load(f) as z:
        i=4*(int(c['arm'][0])-1)+m['order'].index(c['arm'][2:])
        arrays.append(z['sub'][i])
record={(r['schedule'],r['arm'],int(r['rel_ms'])):r for r in rows('aligned.csv')}
font=lambda n:ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',n)
large,small=font(21),font(17)
size=(1200,576);fps=12
enc=ff.write_frames(str(clip),size,fps=fps,codec='libx264',quality=7)
enc.send(None);frames=[];files=[clip]
try:
    with mj.Renderer(model,width=384,height=252) as view:
        for t in range(-120,101,4):
            im=Image.new('RGB',size,'#102338');draw=ImageDraw.Draw(im)
            draw.text((12,9),f'677号   /   左脚首次连续零载荷区间的起点为0ms       {t:+d}ms',font=large,fill='white')
            draw.text((12,43),'每帧相隔4ms。画面使用本次求解前姿态，载荷来自本次求解。下方横条记录左脚受力，橙色为零，绿色为正。',font=small,fill='#c1dae8')
            for j,(c,title) in enumerate(zip(cases,['原顺序第一组候选甲','原顺序第二组候选甲','交换顺序第一组候选乙'])):
                n=int(c['index'])+t//4;x=400*j+8;q=arrays[j][n,:21];r=record[c['schedule'],c['arm'],t]
                assert 356+n//5==int(r['k']) and int(r['sub'])==n%5+1
                data.qpos[:]=q;mj.mj_forward(model,data)
                cam.lookat[:]=[q[0],q[1],.122]
                a,b,d,e=arrays[j][int(c['index']),3:7]
                cam.azimuth=75+np.degrees(np.arctan2(2*(a*e+b*d),1-2*(d*d+e*e)))
                view.update_scene(data,camera=cam)
                view.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                im.paste(Image.fromarray(view.render()),(x,109))
                draw.text((x,77),title+'   '+c['zero_ms']+'ms',font=large,fill='#f6d78c')
                draw.text((x,369),f"第{r['k']}步  第{r['sub']}次求解     站稳 {c['stable']}/150拍",font=small,fill='white')
                draw.text((x,401),f"左脚 {float(r['left'])*100:5.1f}%      右脚 {float(r['right'])*100:5.1f}%",font=large,fill='#8fe7e2')
                draw.text((x,438),f"绕竖直轴 {float(r['spin']):+.2f}rad/s     上升 {float(r['vz'])*1000:+.1f}mm/s",font=small,fill='white')
                for h in range(-30,26):
                    dx=x+22+6*(h+30)
                    draw.rectangle((dx,487,dx+5,502),fill='#e58b4f' if arrays[j][int(c['index'])+h,83]==0 else '#308977')
                dx=x+22+6*(30+t//4)+2
                draw.line((dx,477,dx,511),width=3,fill='white')
                draw.text((x+7,516),'−120ms                  0ms                +100ms',font=small,fill='#c1dae8')
            if t in (-40,0,20):
                f=out/f'contact-{t:+d}.png';im.save(f);files.append(f)
            for _ in range(10 if t in (-40,0,20,72) else 1):
                frames.append(t);enc.send(im.tobytes())
finally:enc.close()
reader=ff.read_frames(str(clip));props=next(reader)
assert tuple(props['size'])==size and props['fps']==fps and sum(1 for _ in reader)==len(frames)
(out/'clip.json').write_text(json.dumps(dict(sources=sources,images={f.name:sha(f) for f in files},frames=frames,fps=fps))+'\n')
print('Verified contact movie decode',len(frames))
