"""Replay measured poses, annotate refreshed contacts and the mean yaw for each second."""
from pathlib import Path
import hashlib,json
from PIL import Image,ImageFont,ImageDraw
import numpy as np,mujoco as mj,imageio_ffmpeg
root=Path(__file__).resolve().parents[2]
out=root/'records/reports/route-drive-tracking'
model=mj.MjModel.from_binary_path(str(root/'records/evaluations/route-supply-full/selected-first/pivot-journal/native-planner.mjb'))
model.vis.quality.offsamples=1
data=mj.MjData(model)
cam=mj.MjvCamera()
cam.distance=.61
cam.elevation=-25
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',16)
with np.load(out/'poses325.npz') as z:q,feet,yaw=z['qpos'],z['feet'],z['rates']
rates=yaw.reshape(4,20,50).mean(2)
frames=[i for i in range(1000) if i<150 or 570<=i<630 or 910<=i<980 or i%4==0 or i==999]
az=[]
for j in range(4):
    a,b,c,d=q[j,0,3:7]
    az.append(115+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d))))
clip=out/'turn325.mp4'
enc=imageio_ffmpeg.write_frames(str(clip),(896,544),fps=20,codec='libx264',quality=7)
enc.send(None)
try:
    with mj.Renderer(model,width=448,height=220) as viewer:
        for i in frames:
            im=Image.new('RGB',(896,544),'#14273b')
            draw=ImageDraw.Draw(im)
            for j,label in enumerate(['7.7V甲','7.7V乙','7.4V甲','7.4V乙']):
                x,y=(j%2)*448,(j//2)*272
                p=q[j,i]
                data.qpos[:]=p
                mj.mj_forward(model,data)
                cam.lookat[:]=[p[0],p[1],.11]
                cam.azimuth=az[j]
                viewer.update_scene(data,camera=cam)
                viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                im.paste(Image.fromarray(viewer.render()),(x,y+52))
                contact=['双脚离地','右脚接触','左脚接触','双脚接触'][2*int(feet[j,i,0])+int(feet[j,i,1])]
                draw.text((x+11,y+3),f'{label} ｜ 325号 ｜ 左转{(i+1)/50:.2f}秒 ｜ {contact}',font=font,fill='white' if j<2 else '#fdcf93')
                draw.text((x+11,y+26),f'第{i+1126}步    本秒平均转速 {rates[j,i//50]:+.3f} rad/s',font=font,fill='#bde2ec')
            if i==91:im.save(out/'turn325.png')
            enc.send(im.tobytes())
finally:enc.close()
dec=imageio_ffmpeg.read_frames(str(clip))
meta=next(dec)
assert meta['fps']==20 and sum(1 for _ in dec)==len(frames)
(out/'clip.json').write_text(json.dumps(dict(frames=[i+1126 for i in frames],fps=20,world=325,sha256=hashlib.sha256(clip.read_bytes()).hexdigest()))+'\n')
print('Verified',len(frames),'frames')
