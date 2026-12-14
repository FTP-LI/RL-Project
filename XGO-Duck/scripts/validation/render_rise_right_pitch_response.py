"""Film all 4 paired responses as rows of three from the exact archived positions."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
from PIL import Image,ImageFont,ImageDraw
import imageio_ffmpeg
import mujoco as mj
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-right-pitch-response'
proof=json.loads((out/'receipt.json').read_bytes())
idx=proof['worlds'].index(297)
with np.load(out/'states.npz') as z:
    poses={k[:-2]:z[k][:,idx] for k in z.files if k.endswith('_q')}
with (out/'motion.csv').open() as f:
    rows={(r['tag'],r['arm'],int(r['ms'])):r for r in csv.DictReader(f)}
model=mj.MjModel.from_binary_path(str(base/'records/evaluations/rise-pitch-guard/selected-first/pivot-journal/native-planner.mjb'))
model.vis.quality.offsamples=1
model.vis.quality.shadowsize=512
data=mj.MjData(model)
cam=mj.MjvCamera()
cam.distance=.475;cam.elevation=-23
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',16)
clip=out/'response.mp4'
size=(1152,720)
enc=imageio_ffmpeg.write_frames(str(clip),size,fps=10,codec='libx264',quality=8)
enc.send(None)
timeline=[]
try:
    with mj.Renderer(model,width=384,height=214) as viewer:
        for n in (1,2,3,4):
            for t in range(11):
                im=Image.new('RGB',size,'#112339')
                draw=ImageDraw.Draw(im)
                draw.text((12,10),f'297号    第{n}次恢复    指令发出后 {20*t}ms    每行共享一个起点',font=font,fill='#ffffff')
                draw.text((750,10),'转速取绝对值，单位rad/s    载荷按体重计',font=font,fill='#cbd9e6')
                for phase in (1,2):
                    tag=f'p{n}-s{phase}'
                    y=43+336*(phase-1)
                    if tag+'-a' not in poses:
                        draw.text((10,y+40),'本次未触发',font=font,fill='white')
                        continue
                    a,b,c,d=poses[tag+'-a'][0,3:7]
                    cam.azimuth=65+np.degrees(np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d)))
                    cam.lookat[:]=[*poses[tag+'-a'][0,:2],.11]
                    for j,label in enumerate(['对照甲','对照乙','右髋减小0.02rad']):
                        x=384*j
                        arm=['a','b','minus'][j]
                        key=tag+'-'+arm
                        if key not in poses:
                            draw.text((x+10,y+20),'减小方向余量不足',font=font,fill='white')
                            continue
                        row=rows[tag,arm,t*20]
                        draw.text((x+12,y),f"触发{phase}    第{row['k']}步    {label}",font=font,fill=['#addaff','#f7cf9b','#85eddc'][j])
                        data.qpos[:]=poses[key][t];mj.mj_forward(model,data)
                        viewer.update_scene(data,camera=cam)
                        viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                        im.paste(Image.fromarray(viewer.render()),(x,y+26))
                        draw.text((x+12,y+247),f"绕竖直轴 {abs(float(row['yaw'])):.3f}    总转速 {float(row['speed']):.3f}",font=font,fill='#ffda91' if t==3 else '#eef6ff')
                        draw.text((x+12,y+274),f"右髋实测角 {float(row['angle']):+.4f}rad",font=font,fill='white')
                        draw.text((x+12,y+300),f"左脚 {float(row['left_bw']):.0%}    右脚 {float(row['right_bw']):.0%}    头 {float(row['head_bw']):.0%}",font=font,fill='white')
                if t==3:im.save(out/f'restore-{n}.png')
                for _ in range(10 if t==3 else 4):
                    enc.send(im.tobytes())
                    timeline.append([n,t*20])
finally:enc.close()
dec=imageio_ffmpeg.read_frames(str(clip));m=next(dec)
assert m['fps']==10 and sum(1 for _ in dec)==len(timeline)==200
def sha(name):return hashlib.sha256((out/name).read_bytes()).hexdigest()
(out/'clip.json').write_text(json.dumps(dict(fps=10,timeline=timeline,hashes={name:sha(name) for name in ['response.mp4','motion.csv','states.npz',*[f'restore-{n}.png' for n in range(1,5)]]}),indent=2)+'\n')
print('Verified',len(timeline),'frames')
