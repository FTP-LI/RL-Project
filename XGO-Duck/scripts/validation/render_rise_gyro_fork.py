"""Measured poses at every 20ms tick. Only the playback time changes."""
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import csv,json,hashlib
import imageio_ffmpeg
import numpy as np
import mujoco as mj
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-gyro-fork'
meta=json.loads((out/'receipt.json').read_bytes())
with np.load(out/'states.npz') as z:poses=z['q'][:,4:]
with (out/'motion.csv').open() as f:rows={(int(r['world']),r['role'],int(r['k'])):r for r in csv.DictReader(f)}
model=mj.MjModel.from_binary_path(str(base/'records/evaluations/rise-pitch-guard/selected-first/pivot-journal/native-planner.mjb'))
model.vis.quality.offsamples=1;model.vis.quality.shadowsize=512
data=mj.MjData(model)
cam=mj.MjvCamera();cam.distance=.62;cam.elevation=-13
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',16)
large=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',20)
size=(1280,912);fps=20
clip=out/'handoff.mp4'
enc=imageio_ffmpeg.write_frames(str(clip),size,fps=fps,codec='libx264',quality=8)
enc.send(None)
timeline=[];still=[]
def repeat(k):
    if k in (353,376,378,401,550):return 10
    if 350<=k<=400:return 3
    return 1
try:
    with mj.Renderer(model,width=320,height=180) as viewer:
        for k in range(353,551):
            im=Image.new('RGB',size,'#102331')
            draw=ImageDraw.Draw(im)
            draw.text((14,9),f'站立接管    第{k}步    快照后{(k-353)*20}ms',font=large,fill='white')
            draw.text((562,12),'绿色标记为本拍应用预测     底条显示第401步起各拍是否合格',font=font,fill='#c2d9ed')
            for m,w in enumerate([677,346,352]):
                i=meta['worlds'].index(w);y=46+m*287
                a,b,c,d=poses[0,0,i,3:7]
                cam.azimuth=70+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                for j,role in enumerate(meta['order']):
                    x=j*320;r=rows[w,role,k]
                    q=poses[j,k-353,i]
                    data.qpos[:]=q;mj.mj_forward(model,data)
                    cam.lookat[:]=[q[0],q[1],.11]
                    viewer.update_scene(data,camera=cam)
                    viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                    im.paste(Image.fromarray(viewer.render()),(x,y+30))
                    label=['原控制甲','原控制乙','双路条件','分路条件'][j]
                    draw.text((x+14,y),f'{w}号   {label}',font=large,fill=['#afceff','#f3d7a4','#98f2cf','#bdb6ff'][j])
                    if r['applied']=='1':draw.text((x+192,y+3),'● 应用预测',font=font,fill='#77fbc5')
                    mark='#ffb86c' if k>=401 and r['stable']=='0' else 'white'
                    draw.text((x+14,y+212),f"倾角 {float(r['tilt']):.1f}°    躯干转速 {float(r['speed']):.2f}rad/s",font=font,fill=mark)
                    draw.text((x+14,y+237),f"体重占比    左 {float(r['left_bw']):.0%}  右 {float(r['right_bw']):.0%}  头 {float(r['head_bw']):.0%}",font=font,fill='#d3e5ff')
                    draw.rectangle((x+10,y+264,x+309,y+272),fill='#466070')
                    for n in range(401,k+1):
                        draw.rectangle((x+10+2*(n-401),y+264,x+11+2*(n-401),y+272),fill='#66d1bc' if rows[w,role,n]['stable']=='1' else '#e89444')
            if k in (353,376,401,550):
                name=f'step-{k}.png';im.save(out/name);still.append(name)
            for _ in range(repeat(k)):
                enc.send(im.tobytes());timeline.append(k)
finally:enc.close()
dec=imageio_ffmpeg.read_frames(str(clip));props=next(dec)
assert props['fps']==fps and sum(1 for _ in dec)==len(timeline)
hashes={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in [clip.name]+still}
(out/'clip.json').write_text(json.dumps(dict(fps=fps,frames=timeline,hashes=hashes,source=meta['packet_hash']))+'\n')
print('verified frames',len(timeline))
