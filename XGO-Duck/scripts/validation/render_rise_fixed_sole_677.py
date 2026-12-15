"""Play actual solver poses in chronological order, with matched 4ms contact readings."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import hashlib,json,csv
import imageio_ffmpeg
import numpy as np
import mujoco as mj
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-fixed-sole-677'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
model=base/'records/evaluations/rise-wait-floor/floor-a/pivot-journal/native-planner.mjb'
assert sha(model)==read(base/'configs/experiments/rise_fixed_sole_677.json')['model_hash']
m=mj.MjModel.from_binary_path(str(model))
m.vis.quality.offsamples=1
d=mj.MjData(m)
cam=mj.MjvCamera();cam.distance=.40;cam.elevation=-18
font=lambda n:ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',n)
small=font(16);title=font(24);medium=font(18)
size=(1280,768)
fps=12
file=out/'replay.mp4'
enc=imageio_ffmpeg.write_frames(str(file),size,fps=fps,codec='libx264',quality=7)
enc.send(None)
timeline=[];stills=[];sources={}
try:
    with mj.Renderer(m,width=310,height=172) as viewer:
        for phase,first in [('pulse',363),('exact',365)]:
            info=read(out/(phase+'.json'))
            assert info['order']==['base1','change1','change2','base2']
            z={}
            for t in ('run1a','run1b'):
                path=out/(phase+'-'+t+'.npz')
                sources[path.name]=sha(path)
                assert sources[path.name]==info['traces'][t]
                with np.load(path) as f:z[t]=dict(f)
            offset=20*(first-363)
            for ms in range(offset,160,4):
                j=(ms-offset)//4
                im=Image.new('RGB',size,'#102532');draw=ImageDraw.Draw(im)
                draw.text((16,9),f'677号第1组｜从第{first}步恢复　　距第363步发令 {ms}ms　　第{363+ms//20}步',font=title,fill='white')
                draw.text((16,47),'每格蓝线为左脚竖向力（0至8N）　红点标记零载荷　40ms时只将左踝目标减少0.001rad',font=medium,fill='#c9dfe9')
                for row,t in enumerate(z):
                    a=z[t]
                    for col,h in enumerate([0,3,1,2]):
                        x=320*col+5;y=86+338*row
                        q=a['sub'][h,j,:21]
                        w,u,v,b=a['sub'][0,0,3:7]
                        cam.azimuth=70+np.degrees(np.arctan2(2*(w*b+u*v),1-2*(v*v+b*b)))
                        cam.lookat[:]=[q[0],q[1],.1];d.qpos[:]=q
                        mj.mj_forward(m,d);viewer.update_scene(d,camera=cam)
                        viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                        im.paste(Image.fromarray(viewer.render()),(x,y+29))
                        color='#82e2cf' if col<2 else '#ffbf80'
                        name='甲乙'[row]+'序列　'+['原样一','原样二','左踝改动一','左踝改动二'][col]
                        draw.text((x+7,y),name,font=medium,fill=color)
                        left=a['load_newton'][h,:,2];right=a['load_newton'][h,:,3]
                        draw.text((x+7,y+207),f'左脚 {left[j]:.3f}N　右脚 {right[j]:.3f}N',font=small,fill='#ff7567' if left[j]==0 else 'white')
                        def xy(i):return (x+10+(offset+4*i)*1.85,y+313-left[i]*9)
                        draw.rectangle((x+8,y+237,x+302,y+313),fill='#1b3646')
                        draw.line((x+84,y+237,x+84,y+313),fill='#f4b263')
                        dots=[xy(i) for i in range(j+1)]
                        if j:draw.line(dots,fill='#67cafa',width=3)
                        for i,(a0,b0) in enumerate(dots):
                            if left[i]==0 or i==j:draw.ellipse((a0-4,b0-4,a0+4,b0+4),fill='#ff6453' if left[i]==0 else 'white')
                n=12 if ms in (40,68,156) else 3
                if ms==68:
                    name=phase+'-68.png';im.save(out/name);stills.append(name)
                for _ in range(n):
                    enc.send(im.tobytes());timeline.append([first,ms])
finally:enc.close()
frames=imageio_ffmpeg.read_frames(str(file));header=next(frames)
assert header['fps']==fps and tuple(header['size'])==size and sum(1 for _ in frames)==len(timeline)
(out/'clip.json').write_bytes((json.dumps(dict(fps=fps,frames=timeline,sources=sources,
    hashes={n:sha(out/n) for n in [file.name,*stills]}))+'\n').encode())
print('Decoded',len(timeline),'frames at',fps,'fps')
