"""Render recorded states. Also align by each run's own first loss of foot contact."""
from pathlib import Path
import csv,hashlib,json,numpy as np
from PIL import Image,ImageDraw
import mujoco,imageio_ffmpeg
from screen_getup_terminal_height_reserve import geometry
from plot_roll_neck_ablation import apply_figure_style,plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'records/reports/turn-left-launch'
HIP=OUT.parent/'standing-hip-tracking'
def read(p):return list(csv.DictReader(p.open()))
def main():
    apply_figure_style(sizes=(11,10,9))
    sig=read(OUT/'signals.csv');obs=read(HIP/'observations.csv')
    arms=('full','paired')
    colors=['#b74522','#107581']
    poses=np.load(OUT/'poses.npz')
    look={(r['arm'],int(r['k'])):r for r in sig}
    fig,ax=plt.subplots(3,1,figsize=(8,6.5),sharex=True,layout='constrained')
    for i,(key,title) in enumerate(zip(('right_knee','yaw',None),('Right knee (rad)','Body yaw (rad/s)','Feet in contact'))):
        for arm,color,label in zip(arms,colors,('Full route','Restored entry')):
            x=list(range(1125,1276));pts=[look[arm,k] for k in x]
            y=[float(r[key]) if key else int(r['left'])+int(r['right']) for r in pts]
            ax[i].plot(x,y,color=color,label=label,lw=1.6,drawstyle='default' if key else 'steps-post')
        ax[i].set_ylabel(title)
        for k in (1184,1197,1200):ax[i].axvline(k,color='0.55',ls=':',lw=.8)
    ax[2].set_yticks([0,1,2]);ax[2].set_xlabel('Command step k (response at k+1)')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='outside upper center',ncols=2)
    fig.savefig(OUT/'turn.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(3,1,figsize=(8,6.6),sharex=True,layout='constrained')
    for i,(key,title) in enumerate(zip(('lp_lead','lp_speed','yaw'),('Left hip gap (rad)','Hip speed (rad/s)','Body yaw (rad/s)'))):
        for w,color in zip(('677','439'),colors):
            pts=[z for z in obs if z['role']=='aligned' and z['world']==w and int(z['relative'])<=55]
            ax[i].plot(range(56),[float(z[key]) for z in pts],color=color,label='Case '+w,lw=1.6)
        ax[i].set_ylabel(title)
        for k in (9,19,29,35):ax[i].axvline(k,color='0.55',ls=':',lw=.8)
    ax[0].axhline(.16,ls='--',color='0.35')
    for lim in (-1,1):ax[-1].axhline(lim,ls='--',color='0.35')
    ax[2].set_xlabel('Steps since standing handoff (20 ms)')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='outside upper center',ncols=2)
    fig.savefig(HIP/'tracking.png',dpi=150);plt.close(fig)
    cfg=json.loads((ROOT/'configs/experiments/standing_load_alignment.json').read_bytes())
    m=geometry.Scene(geometry.configured(cfg).scene,device='cpu').compile()
    m.vis.quality.offsamples=1;m.vis.quality.shadowsize=512
    data=mujoco.MjData(m)
    cam=mujoco.MjvCamera();cam.distance=.52;cam.elevation=-18
    dest=OUT/'launch.mp4'
    writer=imageio_ffmpeg.write_frames(str(dest),(832,384),fps=12,codec='libx264')
    writer.send(None)
    timeline=[]
    for k in [*range(1125,1180,3),*range(1180,1225),*range(1225,1276,2)]:
        timeline.append(('Same command step',k,k))
    for key in ('right','left'):
        ev=[min(int(r['k']) for r in sig if r['arm']==a and r[key]=='0') for a in arms]
        for t in range(-12,21):
            timeline.append((f'First {key} foot off   |   {t*20:+} ms',ev[0]+t,ev[1]+t))
    try:
        with mujoco.Renderer(m,width=400,height=256) as render:
            for title,k1,k2 in timeline:
                frame=Image.new('RGB',(832,384),'#132235');draw=ImageDraw.Draw(frame)
                draw.text((12,8),'325   |   '+title,fill='#fdcf76')
                for j,(a,k,label) in enumerate(zip(arms,[k1,k2],['Full route','Restored entry'])):
                    row=look[a,k]
                    q=poses[a][k-1124].copy();q[:2]=0
                    data.qpos[:]=q;mujoco.mj_forward(m,data)
                    cam.lookat[:]=(0,0,.095)
                    b,c,d,e=poses[a][0,3:7]
                    cam.azimuth=62+np.degrees(np.arctan2(2*(b*e+c*d),1-2*(d*d+e*e)))
                    render.update_scene(data,camera=cam)
                    render.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
                    x=8+j*416
                    draw.text((x,31),f'{label}   |   k {k}   |   state {k+1}',fill='white')
                    frame.paste(Image.fromarray(render.render()),(x,54))
                    draw.text((x,319),'Left '+('ON' if int(row['left']) else 'OFF')+'    Right '+('ON' if int(row['right']) else 'OFF')+'    |    yaw %+.3f rad/s'%float(row['yaw']),fill='#ffdc87')
                    draw.text((x,344),'Right knee %+.3f rad    |    cap '%float(row['right_knee'])+('ON' if int(row['limited']) else 'OFF'),fill='white')
                if k1==1197:frame.save(OUT/'launch-1197.png')
                writer.send(frame.tobytes())
    finally:writer.close()
    reader=imageio_ffmpeg.read_frames(str(dest));meta=next(reader)
    assert meta['size']==(832,384) and sum(1 for f in reader)==len(timeline)
    (OUT/'clip.json').write_text(json.dumps(dict(sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),frames=len(timeline),fps=12,steps=timeline)))
    print(len(timeline),'decoded frames')
if __name__=='__main__':main()
