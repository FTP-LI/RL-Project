"""Render the measured starting paths with extra viewing time at the second loss of balance."""
from pathlib import Path
import numpy as np
import csv,json,hashlib
from preflight_nominal_timestep_low_friction import configured
from mjlab.scene import Scene
import mujoco,imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/accepted-route-nominal'
def main():
    plan=json.loads((ROOT/'configs/experiments/accepted_route_nominal.json').read_bytes())
    m=Scene(configured(plan).scene,device='cpu').compile()
    state=mujoco.MjData(m);cam=mujoco.MjvCamera();cam.elevation=-17;cam.distance=.61
    z=dict(np.load(OUT/'focus.npz'))
    with (OUT/'focus.csv').open() as f:rows={(int(x['world']),int(x['k'])):x for x in csv.DictReader(f)}
    font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',20)
    small=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',17)
    clip=OUT/'rise.mp4'
    writer=imageio_ffmpeg.write_frames(str(clip),(1152,408),fps=25,codec='libx264',quality=7,macro_block_size=1)
    writer.send(None);steps=[]
    try:
        with mujoco.Renderer(m,width=384,height=240) as viewer:
            for k in range(175,551):
                if not (390<=k<=490) and k%2==0 and k!=550:continue
                copies=3 if 390<=k<=490 else 1
                im=Image.new('RGB',(1152,408),'#10243b');draw=ImageDraw.Draw(im)
                speed='六分之一速度' if copies==3 else '原速'
                draw.text((18,10),f'起身过程     标称摩擦1.0   首遍       第{k}步     {k*.02:.2f}秒       {speed}',font=font,fill='#ffdc97')
                for j,w in enumerate(z['worlds']):
                    x=j*384
                    draw.text((x+16,49),f'{w}号    '+['保持倾斜','转正后失稳','持续站稳'][j],font=font,fill='white')
                    q=z['q'][k-175,j]
                    state.qpos[:]=q;mujoco.mj_forward(m,state)
                    cam.azimuth=125;cam.lookat[:]=(q[0],q[1],.105)
                    viewer.update_scene(state,camera=cam)
                    im.paste(Image.fromarray(viewer.render()),(x,84))
                    a=rows[w,k]
                    draw.text((x+16,335),f"倾角 {float(a['tilt']):.1f}°     角速度 {float(a['speed']):.2f}rad/s",font=small,fill='white')
                    contacts='、'.join(name for name,key in [('头部','head'),('左脚','left'),('右脚','right')] if int(a[key])) or '无'
                    draw.text((x+16,368),'接触部位  '+contacts,font=small,fill='#7ee3be' if int(a['stable']) else '#f7c582')
                for _ in range(copies):writer.send(im.tobytes());steps.append(k)
                if k in (401,475):im.save(OUT/f'k{k}.png')
    finally:writer.close()
    frames=imageio_ffmpeg.read_frames(str(clip));meta=next(frames)
    assert meta['fps']==25 and sum(1 for _ in frames)==len(steps)
    (OUT/'rise.json').write_text(json.dumps(dict(steps=steps,frames=len(steps),fps=25,source_sha256=hashlib.sha256((OUT/'focus.npz').read_bytes()).hexdigest(),sha256=hashlib.sha256(clip.read_bytes()).hexdigest()))+'\n')
    print('decoded frames',len(steps))
if __name__=='__main__':main()
