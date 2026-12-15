"""Measured poses at every 20ms tick. Only the playback time changes."""
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import csv,json,hashlib
import imageio_ffmpeg
import numpy as np
import mujoco as mj
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-switch-response'
meta=json.loads((out/'receipt.json').read_bytes())
with np.load(out/'states.npz') as z:poses=z['q'][:,4:]
with np.load(out/'substeps.npz') as z:sub=z['q']
with (out/'motion.csv').open() as f:rows={(int(r['world']),r['role'],int(r['k'])):r for r in csv.DictReader(f)}
model=mj.MjModel.from_binary_path(str(base/'records/evaluations/rise-pitch-guard/selected-first/pivot-journal/native-planner.mjb'))
model.vis.quality.offsamples=1;model.vis.quality.shadowsize=512
data=mj.MjData(model)
cam=mj.MjvCamera();cam.distance=.62;cam.elevation=-13
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',16)
large=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',20)
size=(1056,1120);fps=20
clip=out/'handoff.mp4'
enc=imageio_ffmpeg.write_frames(str(clip),size,fps=fps,codec='libx264',quality=8)
enc.send(None)
timeline=[];still=[]
high=[*range(353,366),*range(401,412)]
try:
    with mj.Renderer(model,width=352,height=172) as viewer:
        for k,p in [(k,p) for k in range(353,551) for p in range(5 if k in high else 1)]:
            im=Image.new('RGB',size,'#102331')
            draw=ImageDraw.Draw(im)
            draw.text((14,9),f'预测幅度    第{k}步 + {p*4}ms',font=large,fill='white')
            draw.text((395,12),'关节姿态按求解步更新，载荷与评分取当前控制拍。绿色底条表示合格。',font=font,fill='#c2d9ed')
            for m,w in enumerate([677,677,346,346]):
                i=meta['worlds'].index(w);y=48+m*268
                a,b,c,d=poses[0,0,i,3:7]
                cam.azimuth=70+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                for col,j in enumerate([0,1,2] if m%2==0 else [5,4,3]):
                    role=meta['order'][j]
                    x=352*col;r=rows[w,role,k]
                    q=sub[j,high.index(k)*5+p,m//2] if k in high else poses[j,k-353,i]
                    data.qpos[:]=q;mj.mj_forward(model,data)
                    cam.lookat[:]=[q[0],q[1],.11]
                    viewer.update_scene(data,camera=cam)
                    viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                    im.paste(Image.fromarray(viewer.render()),(x,y+30))
                    label=['原控制','分路','渐增'][col]
                    draw.text((x+14,y),f'{w}号  {["甲","乙"][m%2]}   {label}',font=large,fill=['#afceff','#f3d7a4','#98f2cf'][col])
                    if r['applied']=='1':draw.text((x+202,y+3),f"修正权重 {float(r['gain']):.0%}",font=font,fill='#77fbc5')
                    mark='#ffb86c' if k>=401 and r['stable']=='0' else 'white'
                    draw.text((x+14,y+204),f"倾角 {float(r['tilt']):.1f}°    躯干转速 {float(r['speed']):.2f}rad/s",font=font,fill=mark)
                    draw.text((x+14,y+226),f"体重占比    左 {float(r['left_bw']):.0%}  右 {float(r['right_bw']):.0%}  头 {float(r['head_bw']):.0%}",font=font,fill='#d3e5ff')
                    draw.rectangle((x+24,y+252,x+323,y+258),fill='#466070')
                    for n in range(401,k+1):
                        draw.rectangle((x+24+2*(n-401),y+252,x+25+2*(n-401),y+258),fill='#66d1bc' if rows[w,role,n]['stable']=='1' else '#e89444')
            if p==0 and k in (362,401,407):
                name=f'step-{k}.png';im.save(out/name);still.append(name)
            for _ in range(8 if p==0 and k in (353,362,401,407,550) else 1):
                enc.send(im.tobytes());timeline.append([k,p])
finally:enc.close()
dec=imageio_ffmpeg.read_frames(str(clip));props=next(dec)
assert props['fps']==fps and sum(1 for _ in dec)==len(timeline)
hashes={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in [clip.name]+still}
(out/'clip.json').write_text(json.dumps(dict(fps=fps,frames=timeline,hashes=hashes,source=meta['packet_hash'],substeps=meta['substeps_hash']))+'\n')
print('verified frames',len(timeline))
