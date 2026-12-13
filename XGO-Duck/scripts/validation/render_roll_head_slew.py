"""Render recorded states. Also align by each run's own first loss of foot contact."""
from pathlib import Path
import csv,hashlib,json,numpy as np
from PIL import Image,ImageDraw
import mujoco,imageio_ffmpeg
from screen_getup_terminal_height_reserve import geometry
from plot_roll_neck_ablation import apply_figure_style,plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/roll-head-slew'

def read(p):return list(csv.DictReader(p.open()))
def main():
    apply_figure_style(sizes=(11,10,9))
    arms=['timer-a','timer-b','head-slew']
    labels=['Timer A','Timer B','Head yaw limited']
    colors=['#234766','#bc571c','#017760']
    sig=read(OUT/'signals.csv')
    traces=read(OUT/'timing.csv')
    case=sig[0]['world']
    lookup={(s['arm'],int(s['k'])):s for s in sig}
    fig,ax=plt.subplots(3,1,figsize=(8,7),layout='constrained',sharex=True)
    for i,(field,title) in enumerate(zip(('jump50','speed50','gyro50'),('Target step (rad)','Head speed (rad/s)','Trunk speed (rad/s)'))):
        for a,color,label,style in zip(arms,colors,labels,['-','--','-.']):
            data=[float(row[field]) for row in traces if row['arm']==a][:65]
            ax[i].plot(range(686,751),data,label=label,c=color,ls=style,lw=1.7)
        ax[i].set_ylabel(title)
        ax[i].set_xlim(684,751)
    ax[-1].set_xlabel('Recorded state (20 ms per step)')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='outside upper center',ncols=3)
    fig.savefig(OUT/'medians.png',dpi=150);plt.close(fig)
    cfg=json.loads((ROOT/'configs/experiments/standing_load_alignment.json').read_bytes())
    m=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    m.vis.quality.offsamples=1;m.vis.quality.shadowsize=512
    data=mujoco.MjData(m)
    cam=mujoco.MjvCamera();cam.distance=.45;cam.elevation=-38
    poses=np.load(OUT/'poses.npz')['poses']
    b,c,d,e=poses[0,0,3:7]
    cam.azimuth=138+np.degrees(np.arctan2(2*(b*e+c*d),1-2*(d*d+e*e)))
    dest=OUT/'switch.mp4'
    writer=imageio_ffmpeg.write_frames(str(dest),(1008,384),fps=12,codec='libx264')
    writer.send(None)
    steps=[*range(686,725),*range(725,815,3),815]
    try:
        with mujoco.Renderer(m,width=320,height=240) as render:
            for k in steps:
                frame=Image.new('RGB',(1008,384),'#132235');draw=ImageDraw.Draw(frame)
                draw.text((12,8),f'Case {case}   |   state {k}   |   {(k-685)*20} ms since switch',fill='#fdcf76')
                for j,(a,label) in enumerate(zip(arms,labels)):
                    row=lookup[a,k]
                    q=poses[j,k-685].copy();q[:2]=0
                    data.qpos[:]=q;mujoco.mj_forward(m,data)
                    cam.lookat[:]=(0,0,.13)
                    render.update_scene(data,camera=cam)
                    render.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
                    x=8+j*336
                    draw.text((x,31),label,fill='white')
                    frame.paste(Image.fromarray(render.render()),(x,54))
                    draw.text((x,305),'Target %+.3f   |   angle %+.3f rad'%(float(row['actual']),float(row['angle'])),fill='#ffdc87')
                    draw.text((x,329),'Head yaw speed %+.2f rad/s'%float(row['speed']),fill='white')
                    draw.text((x,351),'Trunk %.2f rad/s   |   both feet '%float(row['gyro'])+('ON' if row['dual']=='1' else 'OFF'),fill='white')
                if k in (690,700):frame.save(OUT/f'step-{k}.png')
                writer.send(frame.tobytes())
    finally:writer.close()
    reader=imageio_ffmpeg.read_frames(str(dest));meta=next(reader)
    assert meta['size']==(1008,384) and sum(1 for f in reader)==len(steps)
    (OUT/'clip.json').write_text(json.dumps(dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),frames=len(steps),fps=12,steps=steps,world=case)))
    print(len(steps),'decoded frames')
if __name__=='__main__':main()
