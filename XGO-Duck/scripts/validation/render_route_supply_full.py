"""Replay actual world poses with a fixed view per branch and joint timing preserved."""
from pathlib import Path
import hashlib,json
from PIL import Image,ImageFont,ImageDraw
import numpy as np,mujoco as mj,imageio_ffmpeg
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/route-supply-full'
test_label='7.4V'
model=mj.MjModel.from_binary_path(str(root/'records/evaluations'/out.name/'selected-first/pivot-journal/native-planner.mjb'))
model.vis.quality.offsamples=1
data=mj.MjData(model)
cam=mj.MjvCamera()
cam.distance=.62
cam.elevation=-17
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',17)
with np.load(out/'excerpt.npz') as z:world,steps,q=int(z['world']),z['steps'],z['qpos']
start=int(steps[0])
slow=(310,440) if start==175 else (610,710)
frames=[int(k) for k in steps if slow[0]<=k<=slow[1] or k%3==0 or k in (start,steps[-1])]
az=[]
for j in range(4):
    a,b,c,d=q[j,0,3:7]
    az.append(100+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d))))
clip=out/'comparison.mp4'
enc=imageio_ffmpeg.write_frames(str(clip),(896,512),fps=15,codec='libx264',quality=7)
enc.send(None)
try:
    with mj.Renderer(model,width=448,height=220) as viewer:
        for k in frames:
            im=Image.new('RGB',(896,512),'#14273b')
            draw=ImageDraw.Draw(im)
            for j,label in enumerate(['7.7V原组甲','7.7V原组乙',test_label+'对照甲',test_label+'对照乙']):
                x,y=(j%2)*448,(j//2)*256
                p=q[j,k-start]
                data.qpos[:]=p
                mj.mj_forward(model,data)
                cam.lookat[:]=[p[0],p[1],.11]
                cam.azimuth=az[j]
                viewer.update_scene(data,camera=cam)
                viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                im.paste(Image.fromarray(viewer.render()),(x,y+36))
                tilt=np.rad2deg(np.arccos(np.clip(1-2*(p[4]**2+p[5]**2),-1,1)))
                draw.text((x+9,y+6),f'{label}  ｜  {world}号  ｜  第{k}步  ｜  倾角{tilt:.1f}°',font=font,fill='white' if j<2 else '#fdcf93')
            if k==(401 if start==175 else 648):im.save(out/'keyframe.png')
            enc.send(im.tobytes())
finally:enc.close()
dec=imageio_ffmpeg.read_frames(str(clip))
meta=next(dec)
assert meta['fps']==15 and sum(1 for _ in dec)==len(frames)
(out/'clip.json').write_text(json.dumps(dict(frames=frames,fps=15,world=world,sha256=hashlib.sha256(clip.read_bytes()).hexdigest()))+'\n')
print('Verified',len(frames),'frames',world)
