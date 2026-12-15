"""Reconstruct the newly measured 4 ms events. The ground view stays fixed to the initial torso heading."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import csv,json,hashlib
import numpy as np
import imageio_ffmpeg,mujoco as mj
from recount_rise_pivot_contact import base,out,load,cfg,sha
meta=json.loads((out/'receipt.json').read_bytes())
z=load(out/'297.npz',meta['traces']['297'])
with (out/'solves.csv').open() as f:
    series={role:[] for role in meta['order']}
    for row in csv.DictReader(f):
        if row['tag']=='297':series[row['arm']].append(row)
model=base/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
assert sha(model)==cfg['model_hash']
m=mj.MjModel.from_binary_path(str(model));d=mj.MjData(m)
m.vis.quality.offsamples=1
cam=mj.MjvCamera();cam.distance=.50;cam.elevation=-32
a,b,c,e=z['q'][0,0,3:7]
theta=np.arctan2(2*(a*e+b*c),1-2*(c*c+e*e))
cam.azimuth=65+np.degrees(theta)
fnt=lambda n:ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',n)
font=fnt(16);bold=fnt(20);small=fnt(14)
fps=12;size=(1280,688)
clip=out/'pivot.mp4';enc=imageio_ffmpeg.write_frames(str(clip),size,fps=fps,codec='libx264',quality=7)
enc.send(None);timeline=[];still=[]
mint='#53e1c3';orange='#ffb573';white='#edf6ff';pale='#a8bfd2'
order=[0,3,1,2]
try:
    with mj.Renderer(m,width=320,height=218) as viewer:
        for t in [*range(0,120,5),*range(120,196),*range(200,320,5),319]:
            im=Image.new('RGB',size,'#0e1f2d');pen=ImageDraw.Draw(im)
            k=360+t//5;ms=4*(t%5)
            pen.text((14,9),'297号  |  相同快照重新求解     第%d步 + %dms     距第391步 %+dms'%(k,ms,4*(t-155)),font=bold,fill=white)
            pen.text((902,11),'青色  两踝连线     橙色  躯干绕竖直轴',font=font,fill=pale)
            for h,j in enumerate(order):
                x=320*h;role=meta['order'][j];rows=series[role];row=rows[t]
                assert int(row['k'])==k and int(row['ms'])==ms
                label=['原控制甲','原控制乙','左膝保持甲','左膝保持乙'][h]
                pen.text((x+12,48),label,font=bold,fill=white)
                pen.text((x+155,51),'%+.2f'%(float(row['line'])),font=font,fill=mint)
                pen.text((x+220,51),'%+.2frad/s'%float(row['spin']),font=font,fill=orange)
                q=z['sub'][j,t+50,:21]
                d.qpos[:]=q;mj.mj_forward(m,d)
                cam.lookat[:]=[q[0],q[1],.10]
                viewer.update_scene(d,camera=cam);viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                im.paste(Image.fromarray(viewer.render()),(x,80))
                pen.text((x+10,306),'左脚 %.2fN      右脚 %.2fN'%(float(row['L_N']),float(row['R_N'])),font=font,fill=white)
                # View from above, relative to instantaneous COM. Up = initial forward.
                origin=np.array([x+160,427])
                pen.line((x+12,427,x+308,427),fill='#344b5b')
                pen.line((x+160,344,x+160,510),fill='#344b5b')
                pts=z['contacts'][j,t,:int(z['count'][j,t])]
                center=z['com'][j,t,:2]
                transform=np.array([[np.sin(theta),-np.cos(theta)],[-np.cos(theta),-np.sin(theta)]])
                for pt in pts:
                    color={2:'#8bd4ff',3:'#fa93ae'}.get(int(pt[0]),white)
                    u,v=origin+950*transform@(pt[1:3]-center)
                    r=2+2.8*np.sqrt(pt[6])
                    pen.ellipse((u-r,v-r,u+r,v+r),fill=color)
                    end=np.array([u,v])+35*transform@pt[4:6]
                    pen.line((u,v,*end),fill='#ffdc7c',width=2)
                pen.text((x+9,338),'↑ 初始前方',font=small,fill=pale)
                pen.text((x+9,497),'合力矩 %+.1fmN·m'%(1000*float(row['torque'])),font=font,fill=white)
                X=lambda n:x+12+295*(n-100)/110
                Y=lambda a:575-13*np.clip(a,-3.7,3.7)
                pen.line((x+12,575,x+307,575),fill='#678595')
                for key,color in [('line',mint),('spin',orange)]:
                    pen.line([(X(u),Y(float(rows[u][key]))) for u in range(100,211)],fill=color,width=2)
                if 100<=t<=210:pen.line((X(t),522,X(t),627),fill=white,width=2)
                pen.text((x+10,624),'380                       391                       402步',font=small,fill=pale)
                pen.line((x,46,x,646),fill='#355066')
            pen.text((16,656),'俯视图以整机质心为原点。蓝点为左脚，粉点为右脚，黄线为切向力。下图显示第380至402步，白线标当前时刻。第384至398步逐次显示4ms求解。',fill=white,font=font)
            if t in (150,155,173):
                name='frame-%d.png'%t;im.save(out/name);still.append(name)
            for _ in range(8 if t in (150,155,173) else 1):
                timeline.append(t);enc.send(im.tobytes())
finally:enc.close()
dec=imageio_ffmpeg.read_frames(str(clip));props=next(dec)
assert tuple(props['size'])==size and props['fps']==fps and sum(1 for _ in dec)==len(timeline)
(out/'film.json').write_text(json.dumps(dict(frames=timeline,fps=fps,source=sha(out/'297.npz'),order=order,
    hashes={k:sha(out/k) for k in [clip.name,*still,'solves.csv']}))+'\n',newline='\n')
print('Read back',len(timeline),'frames.')
