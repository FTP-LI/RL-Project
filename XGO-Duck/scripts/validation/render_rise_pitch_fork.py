"""Render the trajectory excerpt from measured states. All three rows start at the pre-action fork."""
import csv,json,hashlib
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import imageio_ffmpeg
import numpy as np
import mujoco as mj


base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-pitch-fork'
raw=base/'records/evaluations'/out.name
roles=['original-a','original-b','pitch']
labels=['原控制甲','原控制乙','左髋单拍']
proof=json.loads((out/'receipt.json').read_bytes())
with np.load(out/'states.npz') as z:
    poses=z['q'][:,:,proof['worlds'].index(297)]
start=proof['snapshot']['clock']
with (out/'motion.csv').open() as f:rows={(r['role'],int(r['k'])):r for r in csv.DictReader(f)}
model=mj.MjModel.from_binary_path(str(raw.parent/'rise-pitch-guard/selected-first/pivot-journal/native-planner.mjb'))
model.vis.quality.offsamples=1
model.vis.quality.shadowsize=512
data=mj.MjData(model)
cam=mj.MjvCamera()
cam.distance=.55
cam.elevation=-13
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',15)
steps=list(range(start,551))
clip=out/'fork.mp4'
size=(1152,400)
enc=imageio_ffmpeg.write_frames(str(clip),size,fps=12,codec='libx264',quality=8)
enc.send(None)
try:
    with mj.Renderer(model,width=384,height=218) as viewer:
        a,b,c,d=poses[0,0,3:7]
        cam.azimuth=70+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
        for k in steps:
            im=Image.new('RGB',size,'#102331')
            draw=ImageDraw.Draw(im)
            draw.text((14,8),f'297号    第{k}步    快照后{(k-start)*20}ms    每拍20ms    约4.17倍慢放',font=font,fill='white')
            draw.text((776,8),'第401至550步评分    橙色表示当拍失分',font=font,fill='#f9c077')
            for j,role in enumerate(roles):
                x=384*j
                q=poses[j,k-start]
                data.qpos[:]=q
                mj.mj_forward(model,data)
                cam.lookat[:]=[q[0],q[1],.11]
                viewer.update_scene(data,camera=cam)
                viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                im.paste(Image.fromarray(viewer.render()),(x,70))
                row=rows[role,k]
                draw.text((x+14,40),labels[j]+('   本拍修正' if k==start and j==2 else ''),font=font,fill=['#95cfff','#ffe3b2','#90f5dc'][j])
                angle=float(row['angle'])
                goal=f"{float(row['received']):+.4f}" if k<550 else '结束'
                draw.text((x+14,294),f'左髋下发 {goal}    当前角 {angle:+.4f} rad',font=font,fill='white')
                mark='#f9c077' if k>=401 and row['stable']=='0' else 'white'
                draw.text((x+14,322),f"倾角 {float(row['tilt']):.1f}°    躯干转速 {float(row['speed']):.2f}rad/s",font=font,fill=mark)
                draw.text((x+14,349),f"体重占比    左脚 {float(row['left_bw']):.0%}    右脚 {float(row['right_bw']):.0%}    头 {float(row['head_bw']):.0%}",font=font,fill='white')
                for n in range(401,k+1):
                    draw.rectangle((x+15+2*(n-401),380,x+16+2*(n-401),388),fill='#66d1bc' if rows[role,n]['stable']=='1' else '#e89444')
            if k in (start,401,430):im.save(out/f'step-{k}.png')
            enc.send(im.tobytes())
finally:enc.close()
dec=imageio_ffmpeg.read_frames(str(clip))
meta=next(dec)
assert meta['fps']==12 and sum(1 for _ in dec)==len(steps)
(out/'clip.json').write_text(json.dumps(dict(steps=steps,fps=12,roles=roles,stills={str(k):hashlib.sha256((out/f'step-{k}.png').read_bytes()).hexdigest() for k in (start,401,430)},sha256=hashlib.sha256(clip.read_bytes()).hexdigest()))+'\n')
print('verified frames',len(steps))
