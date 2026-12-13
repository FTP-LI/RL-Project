"""Render actual states of world 439, from the identical initial file through the hold test."""
from pathlib import Path
from analyze_walk_speed_tracking import ROOT,read,dump,digest,ROLES
from preflight_nominal_timestep_low_friction import configured
from mjlab.scene import Scene
import mujoco,imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
import numpy as np
out=ROOT/'records/reports/walk-stance-route'
def main():
    plan=read(ROOT/'configs/experiments/walk_stance_route.json')
    m=Scene(configured(plan).scene,device='cpu').compile()
    state=mujoco.MjData(m);cam=mujoco.MjvCamera();cam.elevation=-19;cam.distance=.63
    z=dict(np.load(out/'rise-439.npz'));steps=[]
    labels=[('online_standing_transfer0','原方案甲'),('online_standing_transfer1','原方案乙'),('walk_stance_route0','整段复验甲'),('walk_stance_route1','整段复验乙')]
    font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',19)
    small=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',16)
    video=out/'rise-439.mp4'
    w,h=456,316
    encoder=imageio_ffmpeg.write_frames(str(video),(2*w,2*h+44),fps=25,codec="libx264",quality=8,macro_block_size=1)
    encoder.send(None)
    try:
        with mujoco.Renderer(m,width=w,height=222) as viewer:
            for i in range(0,550,2):
                im=Image.new('RGB',(2*w,2*h+44),'#0e2031');draw=ImageDraw.Draw(im)
                draw.text((16,9),f'439号仰卧起身     第{i+1}步     {(i+1)*.02:.2f}秒     '+('首次动作前' if i<100 else '起身过程' if i<400 else '末段持稳检查'),font=font,fill='#f6d493')
                for j,(arm,title) in enumerate(labels):
                    x=j%2*w;y=j//2*h+44
                    draw.text((x+16,y),title,font=font,fill='#f0f6fc')
                    q=z[arm][i];state.qpos[:]=q;mujoco.mj_forward(m,state)
                    cam.azimuth=125;cam.lookat[:]=(q[0],q[1],.105)
                    viewer.update_scene(state,camera=cam)
                    im.paste(Image.fromarray(viewer.render()),(x,y+31))
                    left,right=z[arm+'-feet'][i]
                    contact=('左脚接地' if left else '左脚离地')+'    '+('右脚接地' if right else '右脚离地')
                    draw.text((x+16,y+260),contact,font=small,fill='#8ee6cf' if left and right else '#ffc374')
                    tilt=np.rad2deg(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))
                    draw.text((x+16,y+285),f'躯干倾角 {tilt:5.1f}°    高度 {q[2]*1000:.1f}mm',font=small,fill='#e7effd')
                for _ in range(2 if 150<=i<325 else 1):
                    encoder.send(im.tobytes());steps.append(i+1)
                if i in (174,270,498):im.save(out/f"rise-{i+1}.png")
    finally:encoder.close()
    frames=imageio_ffmpeg.read_frames(str(video));meta=next(frames)
    assert meta['fps']==25 and sum(1 for _ in frames)==len(steps)
    dump(out/'rise-clip.json',dict(frames=len(steps),controls=steps,sha256=digest(video),source=digest(out/'rise-439.npz')))
    print('VIDEO',len(steps))
if __name__=="__main__":main()
