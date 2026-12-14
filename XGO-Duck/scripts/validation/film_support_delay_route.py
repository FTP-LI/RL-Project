"""A single shared clock for the three recorded roll sequences."""
import mujoco as mj
from PIL import Image,ImageFont,ImageDraw
import imageio_ffmpeg as ff
from triptych_support_delay_route import np,json,out,src,ids,sha
with np.load(out/'roll-poses.npz') as z:pose=z['qpos'];values=z['values']
model=mj.MjModel.from_binary_path(str(src/'selected-first/pivot-journal/native-planner.mjb'))
model.vis.quality.offsamples=1
d=mj.MjData(model)
cam=mj.MjvCamera();cam.elevation=-11;cam.distance=.58
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',17)
film=out/'roll.mp4'
enc=ff.write_frames(str(film),(1152,320),fps=10,codec='libx264',quality=8)
enc.send(None)
try:
    with mj.Renderer(model,width=384,height=226) as viewer:
        for k in range(59):
            im=Image.new('RGB',(1152,320),'#102331')
            draw=ImageDraw.Draw(im)
            draw.text((10,3),f'首遍第{k+600}步　｜　按全身接地信号计算　｜　目标有效转角至少330°　｜　末段指令尚未发出',font=font,fill='white')
            for j,w in enumerate(ids):
                a,b,c,e=pose[0,j,3:7]
                cam.azimuth=85+np.degrees(np.arctan2(2*(a*e+b*c),1-2*(c*c+e*e)))
                q=pose[k,j];cam.lookat[:]=[q[0],q[1],.105];d.qpos[:]=q
                mj.mj_forward(model,d);viewer.update_scene(d,camera=cam)
                viewer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                x=j*384
                im.paste(Image.fromarray(viewer.render()),(x,31))
                contact,angle,eff,lost=values[j,k]
                text='接地' if contact else f'未接地　本拍未计{lost:.2f}°'
                draw.text((x+10,262),f'{w}号　{text}',font=font,fill='#84ecd7' if contact else '#ffbb77')
                draw.text((x+10,288),f'几何{angle:.2f}°　有效峰值{values[j,:k+1,2].max():.2f}°',font=font,fill='white')
            if k==32:im.save(out/'step-632.png')
            enc.send(im.tobytes())
finally:enc.close()
r=ff.read_frames(str(film));assert next(r)['fps']==10 and sum(1 for _ in r)==59
(out/'roll-film.json').write_text(json.dumps(dict(frames=59,fps=10,worlds=ids,source=sha(out/'roll-poses.npz'),sha256=sha(film)),indent=2)+'\n')
print('Verified 59 frames at 10 fps')
