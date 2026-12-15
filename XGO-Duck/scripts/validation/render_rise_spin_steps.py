"""Replay actual solver poses for the four knee probes. Force is from that solve, pose at its end."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
import numpy as np
import json,hashlib,mujoco as mj
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/rise-spin-steps'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads((out/'receipt.json').read_bytes())
assert sha(out/'677.npz')==m['trace']
indices=[1,2,5,6]
with np.load(out/'677.npz') as z:
    s=z['sub'][indices].astype(float)
    late=np.concatenate([z['q'][indices],z['v'][indices],z['loads'][indices]],axis=-1).astype(float)
    initial=z['q'][indices,0]
    y=z['v'][indices,45,3:6]
file=root/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
assert sha(file)==json.loads((root/'configs/experiments/rise_spin_steps.json').read_bytes())['model_hash']
model=mj.MjModel.from_binary_path(str(file));model.vis.quality.offsamples=1
data=mj.MjData(model);cam=mj.MjvCamera();cam.distance=.46;cam.elevation=-30
a,b,c,d=initial[0,3:7]
cam.azimuth=70+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
font=lambda n:ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',n)
large,small=font(22),font(17)
size=(1024,768);fps=20
film=out/'solves.mp4'
enc=ff.write_frames(str(film),size,fps=fps,codec='libx264',quality=7)
enc.send(None);frames=[];files=[film]
# First and second windows show every 4ms solve. Outside them step one control tick at a time.
try:
    with mj.Renderer(model,width=496,height=230) as view:
        for i in [*range(350),*range(359,970,10)]:
            k=356+i//5
            if not (363<=k<=371 or 390<=k<=402 or i%5==4):continue
            after=i>349
            if after:
                assert i%5==4 and k+1<=550
            im=Image.new('RGB',size,'#0d2033');draw=ImageDraw.Draw(im)
            draw.text((15,8),f'677号  /  右膝单拍减量的四次重放    第{k+1}步    评分阶段    +{4*(i+1)}ms' if after else f'677号  /  右膝单拍减量的四次重放    第{k}步    第{i%5+1}/5次求解    +{4*(i+1)}ms',font=large,fill='white')
            draw.text((15,41),'以下每两拍显示一次，载荷取自控制器发令前刷新的接触状态。白线标记单脚承担全部体重的位置。' if after else '脚底显示本次求解的载荷占体重比例。姿态和转速取求解结束时。第400步第5次结束时进入第401步评分。',font=small,fill='#c3d6e7')
            for j,name in enumerate(['第一组甲','第一组乙','第二组甲','第二组乙']):
                x=(j%2)*512+8;top=(j//2)*344+75
                state=late[j,k+1-356] if after else s[j,i,41:85]
                q=state[:21];w=state[24:27];rate=np.linalg.norm(w)
                data.qpos[:]=q;mj.mj_forward(model,data)
                cam.lookat[:]=[q[0],q[1],.11]
                view.update_scene(data,camera=cam)
                view.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                im.paste(Image.fromarray(view.render()),(x,top+29))
                draw.text((x+4,top),f'{name}    机身转速 {rate:.3f} rad/s',font=large,fill='#ffc680' if rate>1 else '#a0e9d8')
                for b,side in enumerate(['左脚','右脚']):
                    v=state[42+b];yy=top+265+b*30
                    draw.text((x+7,yy),f'{side}  {v*100:5.1f}%',font=small,fill='white')
                    draw.rectangle((x+137,yy+6,x+476,yy+16),fill='#344a5d')
                    if v>0:draw.rectangle((x+137,yy+6,x+137+min(339,int(225*v)),yy+16),fill=['#5ac5db','#ffc680'][b])
                    draw.line((x+362,yy+3,x+362,yy+19),fill='white',width=2)
            if i in (40,51,224,969):
                file=out/('solve-%03d.png'%(i+1));im.save(file);files.append(file)
            if i==224:np.testing.assert_array_equal(y,s[:,i,65:68])
            for _ in range(14 if i in (40,51,54,59,224,229,969) else 1):
                frames.append(i);enc.send(im.tobytes())
finally:enc.close()
reader=ff.read_frames(str(film));props=next(reader)
assert tuple(props['size'])==size and props['fps']==fps and sum(1 for _ in reader)==len(frames)
(out/'clip.json').write_text(json.dumps(dict(trace=m['trace'],images={f.name:sha(f) for f in files},frames=frames,indices=indices,fps=fps))+'\n')
print('Verified movie decode',len(frames))
