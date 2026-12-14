"""Draw recorded 677 poses on a common camera and clock, with stance and timing overlays."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageFont,ImageDraw
import imageio_ffmpeg,hashlib,json
import mujoco as mj
base=Path(__file__).resolve().parents[2]
out=base/'records/reports/rise-yaw-fork'
with np.load(out.parent/'rise-slew-fork/states.npz') as f:a=dict(f)
with np.load(out/'states.npz') as f:b=dict(f)
z={k:np.concatenate((a[k],b[k]),axis=0) for k in a}
t=z['k'][0];assert all(np.array_equal(k,t) for k in z['k'])
for key in ('q','prev','v','loads','obs','policy','proposed'):
    for case in z[key]:np.testing.assert_array_equal(case[0],z[key][0,0])
rates=np.linalg.norm(z['v'][:,:,3:6],axis=-1)
tilt=np.degrees(np.arccos(np.clip(1-2*(z['q'][:,:,4:6]**2).sum(2),-1,1)))
fig,axes=plt.subplots(4,2,figsize=(11,9),layout='constrained',sharex=True)
colors=['#14677a','#c38319','#943682']
for j,joint in enumerate([1,0]):
    for row,(label,values) in enumerate([('Target (rad)',z['target'][:,:,joint]),('Joint angle (rad)',z['q'][:,:,7+joint]),('Right load (BW)',z['loads'][:,:,2]),('Trunk speed (rad/s)',rates)]):
        ax=axes[row,j]
        for i in range(3):
            ax.plot(t,values[j*3+i],color=colors[i],label=['Wait A','Wait B','Limited'][i],ls=['-','--','-'][i],lw=[2.2,1.4,1.5][i])
        ax.axvline(401,ls=':',lw=1,color='#202531')
        ax.axvspan(401,402,color='#ffdc9a',alpha=.28)
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylabel(label);ax.set_xlim(t[0],t[-1]);ax.set_xticks([388,395,401,410,419,430,437])
        if row==0:
            ax.set_title(['Left hip roll','Left hip yaw'][j],loc='left',fontsize=12,fontweight='bold')
            ax.legend(frameon=False,ncol=3,fontsize=9)
        if row==3:
            ax.set_ylim(0,max(4,rates.max()*1.05));ax.axhline(1,color='#222',lw=.9,ls='--')
            ax.set_xlabel('Control step (20 ms)')
fig.savefig(out/'comparison.png',dpi=126);plt.close(fig)
model=mj.MjModel.from_binary_path(str(base/'records/evaluations/rise-hip-slew/entry-wait/pivot-journal/native-planner.mjb'))
model.vis.quality.offsamples=1;model.vis.quality.shadowsize=512
data=mj.MjData(model);cam=mj.MjvCamera()
cam.distance=.49;cam.elevation=-16
w,x,y,u=z['q'][0,0,3:7]
cam.azimuth=70+np.degrees(np.arctan2(2*(w*u+x*y),1-2*(y*y+u*u)))
cam.lookat[:]=[*z['q'][0,0,:2],.117]
font=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',17)
small=ImageFont.truetype('/mnt/c/Windows/Fonts/msyh.ttc',15)
size=(1152,688)
clip=out/'comparison.mp4'
enc=imageio_ffmpeg.write_frames(str(clip),size,fps=6,codec='libx264',quality=8)
enc.send(None)
try:
    with mj.Renderer(model,width=384,height=216) as renderer:
        for j,k in enumerate(t):
            im=Image.new('RGB',size,'#101c2c');draw=ImageDraw.Draw(im)
            draw.text((11,9),f'677号    第{k}步    快照后{int(k-388)*20}ms    约8.3倍慢放',font=font,fill='white')
            draw.text((700,9),'橙色表示转速超过1rad/s    载荷按体重归一化',font=font,fill='#f5c27e')
            for i in range(6):
                x=384*(i%3);y=42+320*(i//3)
                data.qpos[:]=z['q'][i,j];mj.mj_forward(model,data)
                renderer.update_scene(data,camera=cam)
                renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
                im.paste(Image.fromarray(renderer.render()),(x,y+28))
                kind=['侧摆','偏航'][int(i>=3)]
                text=['单独等待甲','单独等待乙','限速'][i%3]
                draw.text((x+9,y+1),f'左髋{kind}对照   {text}',font=font,fill=['#9fe1f1','#ffda91','#edbbff'][i%3])
                left,right=z['loads'][i,j,1:]
                draw.text((x+9,y+249),f'左脚 {left:.3f}    右脚 {right:.3f}    倾角 {tilt[i,j]:.1f}°',font=small,fill='#c3d3e6')
                idx=int(i<3)
                draw.text((x+9,y+274),f'转速 {rates[i,j]:.3f}rad/s    目标 {z["target"][i,j,idx]:+.3f}rad',font=small,fill='#ffbe73' if rates[i,j]>1 else '#80dfc6')
                draw.rectangle((x+9,y+304,x+365,y+307),fill='#36475a')
                draw.rectangle((x+9,y+304,x+9+int(356*j/49),y+307),fill='#90c3e0')
            if k in (388,397,401):im.save(out/f'step-{k}.png')
            enc.send(im.tobytes())
finally:enc.close()
frames=imageio_ffmpeg.read_frames(str(clip));meta=next(frames)
assert meta['fps']==6 and meta['size']==size and sum(1 for x in frames)==50
(out/'clip.json').write_text(json.dumps(dict(steps=t.tolist(),fps=6,sha256=hashlib.sha256(clip.read_bytes()).hexdigest()),indent=2)+'\n')
print('Verified six views, 50 decoded frames and common pre-action input')
