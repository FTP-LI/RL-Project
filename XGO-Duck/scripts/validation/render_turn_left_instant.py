"""Show the first three seconds of world 325 with exact recorded poses and contact flags."""
from pathlib import Path
from analyze_walk_speed_tracking import ROOT,read,dump,digest
from preflight_nominal_timestep_low_friction import configured
import numpy as np
from mjlab.scene import Scene
import mujoco,imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
out=ROOT/"records/reports/turn-left-instant"

def main():
    plan=read(ROOT/'configs/experiments/walk_speed_route.json')
    m=Scene(configured(plan).scene,device='cpu').compile()
    state=mujoco.MjData(m);cam=mujoco.MjvCamera();cam.elevation=-22;cam.distance=.55
    z=dict(np.load(out/'comparison.npz'));steps=[]
    labels=[('original-a','原控制甲'),('original-b','原控制乙'),('combined','合并调速'),('instant-cap','首次高输入限幅')]
    font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',19)
    small=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',16)
    video=out/'turn.mp4'
    w,h=456,316
    encoder=imageio_ffmpeg.write_frames(str(video),(2*w,2*h+44),fps=20,codec="libx264",quality=8,macro_block_size=1)
    encoder.send(None)
    try:
        with mujoco.Renderer(m,width=w,height=222) as viewer:
            for i in range(150):
                im=Image.new('RGB',(2*w,2*h+44),'#0e2031');draw=ImageDraw.Draw(im)
                draw.text((16,9),f'325号左转     第{1125+i}步     {(i+1)*.02:.2f}秒     指令目标0.40rad/s     转速取最近0.2秒均值',font=font,fill='#f6d493')
                for j,(arm,title) in enumerate(labels):
                    x=j%2*w;y=j//2*h+44;key=arm+'/'
                    draw.text((x+16,y),title,font=font,fill='#f0f6fc')
                    q=z[key+'qpos'][i];state.qpos[:]=q;mujoco.mj_forward(m,state)
                    qw,qx,qy,qz=z[key+'qpos'][0,3:7]
                    cam.azimuth=180+np.rad2deg(np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz)))
                    cam.lookat[:]=(q[0],q[1],.11)
                    viewer.update_scene(state,camera=cam)
                    im.paste(Image.fromarray(viewer.render()),(x,y+31))
                    left,right=z[key+'original_feet'][i]
                    contact=('左脚接地' if left else '左脚离地')+'    '+('右脚接地' if right else '右脚离地')
                    draw.text((x+16,y+260),contact,font=small,fill='#8ee6cf' if left and right else '#ffc374')
                    value=z[key+'actor_axes'][i,2];speed=z[key+'angular_velocity'][max(0,i-9):i+1,2].mean()
                    draw.text((x+16,y+285),f'策略输入 {value:.3f}    实际转速 {speed:+.3f}rad/s',font=small,fill='#e7effd')
                for _ in range(3 if 50<=i<100 else 1):
                    encoder.send(im.tobytes());steps.append(i+1125)
                if i in (74,100):im.save(out/f"step-{1125+i}.png")
    finally:encoder.close()
    frames=imageio_ffmpeg.read_frames(str(video));meta=next(frames)
    assert meta['fps']==20 and sum(1 for _ in frames)==len(steps)
    dump(out/'clip.json',dict(frames=len(steps),controls=steps,sha256=digest(video),source=digest(out/'comparison.npz')))
    print('VIDEO',len(steps))
if __name__=="__main__":main()
