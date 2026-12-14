"""Render archived qpos. Compare the original pair separately from the right roll fork."""
from pathlib import Path
import numpy as np
import json,hashlib
from PIL import Image,ImageFont,ImageDraw
import mujoco as mj
import imageio_ffmpeg
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-late-window'
model_path=base/'records/evaluations/rise-hip-slew/entry-wait/pivot-journal/native-planner.mjb'
assert hashlib.sha256(model_path.read_bytes()).hexdigest()==json.loads((base/'configs/experiments/rise_yaw_momentum.json').read_bytes())['model_sha256']
model=mj.MjModel.from_binary_path(str(model_path))
model.vis.quality.offsamples=1;model.vis.quality.shadowsize=512
d=mj.MjData(model)
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',18)
small=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',16)
def render(folder,poses,speeds,steps,names,fps,focus,roll=None):
    tilt=np.degrees(np.arccos(np.clip(1-2*(poses[:,:,4:6].astype(float)**2).sum(-1),-1,1)))
    cam=mj.MjvCamera()
    cam.distance=.57;cam.elevation=-18
    w,x,y,z=poses[0,0,3:7]
    cam.azimuth=67+np.degrees(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    size=(448*len(names),400)
    dest=folder/'comparison.mp4'
    enc=imageio_ffmpeg.write_frames(str(dest),size,fps=fps,codec='libx264',quality=8)
    enc.send(None)
    try:
        with mj.Renderer(model,width=448,height=256) as renderer:
            for j,k in enumerate(steps):
                im=Image.new('RGB',size,'#101c2c');pen=ImageDraw.Draw(im)
                label='第353步交接的两遍原控制' if roll is None else '第388步快照　右髋侧摆对照'
                window='末段评分中' if k>=401 else '进入末段评分前'
                pen.text((15,11),f'677号    {label}     第{k}步     {window}     {50/fps:.1f}倍慢放',font=font,fill='white')
                for i,name in enumerate(names):
                    col=448*i
                    d.qpos[:]=poses[i,j];mj.mj_forward(model,d)
                    cam.lookat[:]=[*poses[i,j,:2],.108]
                    renderer.update_scene(d,camera=cam)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                    im.paste(Image.fromarray(renderer.render()),(col,76))
                    pen.text((col+14,48),name,font=font,fill=['#9fe1f1','#ffda91','#edbbff'][i])
                    pen.text((col+14,338),f'倾角 {tilt[i,j]:.2f}°    躯干转速 {speeds[i,j]:.3f}rad/s',font=font,
                             fill='#ffbd72' if speeds[i,j]>1 or tilt[i,j]>15 else '#9be8c9')
                    msg=f'机身高度 {poses[i,j,2]*1000:.1f}mm' if roll is None else f'右髋目标 {roll[i,j]:+.4f}rad   动作前实测 {poses[i,j,17]:+.4f}rad'
                    pen.text((col+14,368),msg,font=small,fill='#d4e8f1')
                enc.send(im.tobytes())
                if k in focus:im.save(folder/f'step-{k}.png')
    finally:enc.close()
    dec=imageio_ffmpeg.read_frames(str(dest));meta=next(dec)
    assert meta['fps']==fps and meta['size']==size and sum(1 for x in dec)==len(steps)
    receipt=dict(first=int(steps[0]),last=int(steps[-1]),fps=fps,frames=len(steps),size=size,views=len(names),
             sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    (folder/'clip.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(folder.name,receipt,flush=True)
with np.load(out.parent/'rise-hip-slew/excerpt.npz') as ref,np.load(out/'fixed.npz') as z:
    assert ref['worlds'][2]==677 and ref['roles'][:2].tolist()==['selected-first','selected-repeat']
    np.testing.assert_array_equal(ref['qpos'][:2,:,2,3:7],z['quat'][-2:,:,7])
    np.testing.assert_array_equal(ref['qpos'][:2,:,2,2],z['height'][-2:,:,7])
    sl=slice(335-101,551-101)
    render(out,ref['qpos'][:2,sl,2],np.linalg.norm(z['rate'][-2:,sl,7],axis=-1),ref['control'][sl],['原控制甲','原控制乙'],12,[368,401,450])
folder=out.parent/'rise-right-roll'
with np.load(folder/'states.npz') as z:
    render(folder,z['q'],np.linalg.norm(z['v'][:,:,3:6],axis=-1),z['k'][0],['等待甲','等待乙','右髋侧摆限速'],6,[394,401],z['target'][:,:,10])
